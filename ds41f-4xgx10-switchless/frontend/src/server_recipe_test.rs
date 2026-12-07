//! /v1/messages, /v1/messages/count_tokens and /v1/responses on the wire: the real router against the mock engine on a
//! local socket, with a real TCP client. The replies are recipe's protocol shapes built from what the engine sent; a
//! conversation renders the same prompt by /v1/messages as by /v1/chat/completions; the image path, the auth header and
//! the errors are each protocol's own.

use super::*;
use crate::mock::MockConfig;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct Rig {
    app: Arc<App>,
    seen: Arc<Mutex<Vec<crate::mock::Seen>>>,
    addr: std::net::SocketAddr,
    path: std::path::PathBuf,
    dumps: Option<std::path::PathBuf>,
    server: tokio::task::JoinHandle<()>,
    mock: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.abort();
        self.mock.abort();
        let _ = std::fs::remove_file(&self.path);
        if let Some(d) = &self.dumps {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// The served front-end's settings (1017 encoding, thinking on unless a request says off), the mock engine behind it.
async fn rig(tag: &str, key: Option<&str>, dump: bool) -> Rig {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = std::env::temp_dir().join(format!("dsfront-recipe-{}-{tag}.sock", std::process::id()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cfg = MockConfig {
        socket: path.clone(),
        tok: tok.clone(),
        delay: Duration::ZERO,
        prefill_tok_per_s: 0.0,
        max_context: 1 << 20,
        version: crate::protocol::VERSION_PREFIX,
        seen: Some(seen.clone()),
    };
    let mock = tokio::spawn(crate::mock::run(cfg));
    let engine = EngineClient::start_with(path.clone(), true);
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some(), "the front-end did not connect to the mock engine");
    let mut c = super::tests::cfg();
    c.encoding = Encoding::V41_1017;
    c.default_thinking = true;
    c.api_key = key.map(str::to_string);
    let dumps = dump.then(|| std::env::temp_dir().join(format!("dsfront-recipe-dumps-{}-{tag}", std::process::id())));
    if let Some(d) = &dumps {
        std::fs::create_dir_all(d).unwrap();
        c.dump_dir = Some(d.clone());
    }
    let app = App::new(c, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    Rig { app, seen, addr, path, dumps, server, mock }
}

/// The status code and body of a POST.
async fn post(addr: std::net::SocketAddr, path: &str, body: &Value, headers: &[(&str, &str)]) -> (u16, String) {
    let body = body.to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let extra: String = headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
    let head = format!(
        "POST {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\n{extra}content-length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), s.read_to_end(&mut got)).await.expect("no answer within 30 s").unwrap();
    let text = String::from_utf8_lossy(&got).to_string();
    let status = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    // a streamed body comes chunked: its JSON is read event by event below, not as one document
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") { dechunk(body) } else { body.to_string() };
    (status, body)
}

fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((size, rest)) = s.split_once("\r\n") {
        let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        s = rest[n..].trim_start_matches("\r\n");
    }
    out
}

async fn whole(addr: std::net::SocketAddr, path: &str, body: &Value) -> Value {
    let (status, text) = post(addr, path, body, &[]).await;
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"))
}

/// A stream's events: (event name, data), in order.
async fn events(addr: std::net::SocketAddr, path: &str, body: &Value) -> Vec<(String, Value)> {
    let (status, text) = post(addr, path, body, &[]).await;
    assert_eq!(status, 200, "{text}");
    let mut out = Vec::new();
    let mut name = String::new();
    for line in text.lines() {
        if let Some(n) = line.strip_prefix("event: ") {
            name = n.to_string();
        } else if let Some(d) = line.strip_prefix("data: ") {
            out.push((std::mem::take(&mut name), serde_json::from_str(d).unwrap_or_else(|e| panic!("{e}: {d}"))));
        }
    }
    out
}

fn tool() -> Value {
    json!([{"name": "write", "description": "Write", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}])
}

/// A whole Messages reply: thinking first, then the answer, end_turn, the usage of the prompt that ran.
#[tokio::test]
async fn messages_whole() {
    let r = rig("whole", None, false).await;
    let body = json!({"model": "anything", "max_tokens": 200, "temperature": 0.7, "top_p": 0.9,
                      "messages": [{"role": "user", "content": "Hello"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    assert_eq!((m["type"].as_str(), m["role"].as_str(), m["stop_reason"].as_str()), (Some("message"), Some("assistant"), Some("end_turn")), "{m}");
    assert_eq!(m["model"], "m", "the served name answers, as on the chat route");
    assert!(m["id"].as_str().unwrap().starts_with("msg_"), "{m}");
    let kinds: Vec<&str> = m["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["thinking", "text"], "{m}");
    assert!(m["content"][0]["thinking"].as_str().unwrap().starts_with("Mock reasoning"), "{m}");
    assert_eq!(m["content"][1]["text"], "Mock reply to: Hello", "{m}");
    assert!(m["usage"]["input_tokens"].as_u64().unwrap() > 0 && m["usage"]["output_tokens"].as_u64().unwrap() > 0, "{m}");
}

/// A streamed Messages reply: Anthropic's events in their order, the thinking and the text as deltas.
#[tokio::test]
async fn messages_streamed() {
    let r = rig("stream", None, false).await;
    let body = json!({"model": "m", "max_tokens": 200, "stream": true, "thinking": {"type": "enabled", "budget_tokens": 1024},
                      "messages": [{"role": "user", "content": "Hello"}]});
    let ev = events(r.addr, "/v1/messages", &body).await;
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"), "{names:?}");
    assert_eq!(names.last(), Some(&"message_stop"), "{names:?}");
    assert!(names.contains(&"message_delta") && names.contains(&"content_block_start") && names.contains(&"content_block_stop"), "{names:?}");
    let delta = |kind: &str, field: &str| -> String {
        ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == kind).map(|(_, d)| d["delta"][field].as_str().unwrap()).collect()
    };
    assert!(delta("thinking_delta", "thinking").starts_with("Mock reasoning"), "{ev:?}");
    assert_eq!(delta("text_delta", "text"), "Mock reply to: Hello");
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap();
    assert_eq!(md.1["delta"]["stop_reason"], "end_turn", "{md:?}");
}

/// A tool call comes back as a tool_use block with its input whole, stop_reason tool_use; its result goes back in.
#[tokio::test]
async fn messages_tool_use() {
    let r = rig("tool", None, false).await;
    let ask = json!({"model": "m", "max_tokens": 4000, "tools": tool(),
                     "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\"}"}]});
    let full = whole(r.addr, "/v1/messages", &ask).await["usage"]["output_tokens"].as_u64().unwrap();
    // cut by max_tokens inside the parameter's value: Anthropic's max_tokens, never tool_use (the client must not run a half
    // call). The call's three closing tags are 37 tokens in the test tokenizer (bytes; ｜DSML｜ one token), so 40 before the
    // end is inside "a.txt".
    let mut cut = ask.clone();
    cut["max_tokens"] = json!(full - 40);
    let m = whole(r.addr, "/v1/messages", &cut).await;
    assert_eq!((m["stop_reason"].as_str(), m["usage"]["output_tokens"].as_u64()), (Some("max_tokens"), Some(full - 40)), "{m}");
    let mut cs = cut.clone();
    cs["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &cs).await;
    let part: String = ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "input_json_delta")
        .map(|(_, d)| d["delta"]["partial_json"].as_str().unwrap()).collect();
    assert!(part.contains("\"path\"") && !part.contains("a.txt\""), "the cut is inside the value: {part}");
    let m = whole(r.addr, "/v1/messages", &ask).await;
    assert_eq!(m["stop_reason"], "tool_use", "{m}");
    let call = m["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("{m}")).clone();
    assert_eq!((call["name"].as_str(), &call["input"]), (Some("write"), &json!({"path": "a.txt"})), "{m}");
    // streamed: the same call, its input as JSON deltas
    let mut s = ask.clone();
    s["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &s).await;
    let args: String = ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "input_json_delta")
        .map(|(_, d)| d["delta"]["partial_json"].as_str().unwrap()).collect();
    assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"path": "a.txt"}), "{ev:?}");
    // the result back
    let back = json!({"model": "m", "max_tokens": 4000, "tools": tool(), "messages": [
        {"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\"}"},
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "written 3 bytes"}]}]});
    let m = whole(r.addr, "/v1/messages", &back).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").map(|b| b["text"].as_str().unwrap()).collect();
    assert!(text.contains("written 3 bytes"), "the mock quotes the tool result it was given: {m}");
}

/// The Responses API: a whole response and a streamed one, the answer and a function call.
#[tokio::test]
async fn responses() {
    let r = rig("resp", None, false).await;
    let m = whole(r.addr, "/v1/responses", &json!({"model": "m", "input": "Hello"})).await;
    assert!(m["id"].as_str().unwrap().starts_with("resp_"), "{m}");
    assert_eq!(m["status"], "completed", "{m}");
    let text: String = m["output"].as_array().unwrap().iter().filter(|o| o["type"] == "message")
        .flat_map(|o| o["content"].as_array().unwrap().iter()).filter_map(|c| c["text"].as_str()).collect();
    assert_eq!(text, "Mock reply to: Hello", "{m}");
    let tools = json!([{"type": "function", "name": "write", "description": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]);
    let m = whole(r.addr, "/v1/responses", &json!({"model": "m", "input": "MOCK_TOOL write {\"path\": \"b\"}", "tools": tools})).await;
    let call = m["output"].as_array().unwrap().iter().find(|o| o["type"] == "function_call").unwrap_or_else(|| panic!("{m}"));
    assert_eq!(call["name"], "write", "{m}");
    assert_eq!(serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(), json!({"path": "b"}), "{m}");
    let ev = events(r.addr, "/v1/responses", &json!({"model": "m", "input": "Hello", "stream": true})).await;
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!((names.first(), names.last()), (Some(&"response.created"), Some(&"response.completed")), "{names:?}");
    let text: String = ev.iter().filter(|(n, _)| n == "response.output_text.delta").map(|(_, d)| d["delta"].as_str().unwrap()).collect();
    assert_eq!(text, "Mock reply to: Hello");
}

/// The same conversation by /v1/messages and by /v1/chat/completions renders the same prompt (so it finds the same
/// cached prefix whichever route it comes by): a multi-turn chat, and a turn with a tool call and its result.
#[tokio::test]
async fn messages_render_as_chat_does() {
    let r = rig("parity", None, true).await;
    let pairs = [
        (
            json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "system": "Be brief.", "messages": [
                {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Tides?"}]}),
            json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "messages": [
                {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "Tides?"}]}),
        ),
        (
            json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "system": "S", "tools": tool(), "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "write", "input": {"path": "a"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]}),
            json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "messages": [
                {"role": "system", "content": "S"}, {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "write", "arguments": "{\"path\": \"a\"}"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "ok"}],
                "tools": [{"type": "function", "function": {"name": "write", "description": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]}),
        ),
    ];
    let prompt_of = |dir: &std::path::Path, id: u64| -> String {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{id:06}.json"))).unwrap()).unwrap();
        v["prompt"].as_str().unwrap().to_string()
    };
    let dir = r.dumps.clone().unwrap();
    let mut id = 0;
    for (messages, chat) in pairs {
        whole(r.addr, "/v1/messages", &messages).await;
        whole(r.addr, "/v1/chat/completions", &chat).await;
        id += 2;
        let (a, b) = (prompt_of(&dir, id - 1), prompt_of(&dir, id));
        assert_eq!(a, b, "the two routes render one conversation differently");
    }
}

/// x-api-key is taken as Authorization: Bearer is; a missing key is Anthropic's 401.
#[tokio::test]
async fn messages_auth() {
    let r = rig("auth", Some("sekret"), false).await;
    let body = json!({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "Hello"}]});
    let (status, text) = post(r.addr, "/v1/messages", &body, &[]).await;
    assert_eq!(status, 401, "{text}");
    let e: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((e["type"].as_str(), e["error"]["type"].as_str()), (Some("error"), Some("authentication_error")), "{e}");
    assert_eq!(post(r.addr, "/v1/messages", &body, &[("x-api-key", "sekret")]).await.0, 200);
    assert_eq!(post(r.addr, "/v1/messages", &body, &[("authorization", "Bearer sekret")]).await.0, 200);
    assert_eq!(post(r.addr, "/v1/messages", &body, &[("x-api-key", "wrong")]).await.0, 401);
}

/// count_tokens counts the prompt the request would run: the input_tokens of the same request answered.
#[tokio::test]
async fn count_tokens_is_the_prompt() {
    let r = rig("count", None, false).await;
    let body = json!({"model": "m", "max_tokens": 50, "system": "Be brief.", "tools": tool(), "messages": [{"role": "user", "content": "Hello there"}]});
    let c = whole(r.addr, "/v1/messages/count_tokens", &body).await;
    let m = whole(r.addr, "/v1/messages", &body).await;
    assert_eq!(c["input_tokens"], m["usage"]["input_tokens"], "{c} {m}");
}

/// An image goes the chat route's way (no media worker here: refused, in Anthropic's error shape); a request that
/// cannot be read is Anthropic's invalid_request_error.
#[tokio::test]
async fn messages_errors() {
    let r = rig("err", None, false).await;
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgAAAAAgABSKJPXQAAAABJRU5ErkJggg==";
    let body = json!({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Look"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}]}]});
    let (status, text) = post(r.addr, "/v1/messages", &body, &[]).await;
    assert_eq!(status, 400, "{text}");
    let e: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(e["error"]["type"], "invalid_request_error", "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("not supported"), "{e}");
    let (status, text) = post(r.addr, "/v1/messages", &json!({"model": "m", "messages": "not a list"}), &[]).await;
    assert_eq!(status, 400, "{text}");
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["type"], "error", "{text}");
}

/// recipe's image token becomes the server's placeholder; the placeholder typed in a message's text does not.
#[test]
fn respell_images() {
    let ph = crate::encoding::IMAGE_PLACEHOLDER;
    let prompt = format!("<｜User｜>see {ph} and {RECIPE_IMAGE}");
    let user = "<｜User｜>".len();
    let at = prompt.find(RECIPE_IMAGE).unwrap();
    let got = super::recipe_routes::respell(&prompt, &[0..user, at..at + RECIPE_IMAGE.len()]).unwrap();
    assert_eq!(got, format!("<｜User｜>see <|deepseek_image|> and {ph}"));
    assert_eq!(got.matches(ph).count(), 1, "one placeholder: the one image");
    assert!(super::recipe_routes::respell(&prompt, &[0..2]).is_err(), "a range off a character boundary is refused");
}

const RECIPE_IMAGE: &str = "<｜image｜>";


/// The engine drops every session the mock was sent (as an engine restart or an eviction would): the next turn's planned
/// prefix is gone.
fn engine_forgets(r: &Rig) {
    let ids: Vec<u64> = r.seen.lock().unwrap().iter().filter_map(|s| if let crate::mock::Seen::Submit { session, .. } = s { Some(*session) } else { None }).collect();
    for id in ids {
        r.app.engine.release(id);
    }
}

/// The usage a client and the gateway bill by is what the engine reused, not what the session table planned: the second turn
/// of a conversation the engine does not hold any more plans the first turn as cached, the engine reads it all again. recipe reports
/// the usage of its first Ready only (the plan); the bridge writes the engine's over it, streamed and whole, on both routes.
#[tokio::test]
async fn the_usage_is_what_the_engine_reused() {
    let r = rig("usage", None, false).await;
    let q1 = "Tell me about the build and the tests of this project, please, in a few words";
    let m1 = whole(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": q1}]})).await;
    let answer: String = m1["content"].as_array().unwrap().iter().filter_map(|b| b["text"].as_str()).collect();
    let turn2 = |stream: bool| json!({"model": "m", "max_tokens": 200, "stream": stream, "messages": [
        {"role": "user", "content": q1}, {"role": "assistant", "content": answer}, {"role": "user", "content": "and the second question"}]});
    // streamed: message_start carries the plan, message_delta the engine's
    tokio::time::sleep(Duration::from_millis(200)).await;
    engine_forgets(&r);
    let ev = events(r.addr, "/v1/messages", &turn2(true)).await;
    let start = &ev.iter().find(|(n, _)| n == "message_start").unwrap().1["message"]["usage"];
    assert!(start["cache_read_input_tokens"].as_u64().unwrap() > 0, "the table planned the first turn as cached: {start}");
    let delta = &ev.iter().find(|(n, _)| n == "message_delta").unwrap().1["usage"];
    assert_eq!(delta["cache_read_input_tokens"], 0, "the engine read it all again: {delta}");
    assert_eq!(delta["input_tokens"], start["input_tokens"].as_u64().unwrap() + start["cache_read_input_tokens"].as_u64().unwrap(), "{delta}");
    // whole
    engine_forgets(&r);
    let m2 = whole(r.addr, "/v1/messages", &turn2(false)).await;
    assert_eq!(m2["usage"]["cache_read_input_tokens"], 0, "{m2}");
    // Responses, whole and streamed
    let input = json!([{"role": "user", "content": q1}, {"role": "assistant", "content": answer}, {"role": "user", "content": "and the second question"}]);
    engine_forgets(&r);
    let m3 = whole(r.addr, "/v1/responses", &json!({"model": "m", "input": input})).await;
    assert_eq!(m3["usage"]["input_tokens_details"]["cached_tokens"], 0, "{m3}");
    engine_forgets(&r);
    let ev = events(r.addr, "/v1/responses", &json!({"model": "m", "input": input, "stream": true})).await;
    let done = &ev.iter().find(|(n, _)| n == "response.completed").unwrap().1["response"]["usage"];
    assert_eq!(done["input_tokens_details"]["cached_tokens"], 0, "{done}");
    // a turn the engine holds: its cached count comes through (the engine computes the prompt's last id again, so it can be one
    // under the plan), Anthropic's input is the rest of the same prompt, Responses' total is input and output
    tokio::time::sleep(Duration::from_millis(200)).await;
    let ev = events(r.addr, "/v1/messages", &turn2(true)).await;
    let start = &ev.iter().find(|(n, _)| n == "message_start").unwrap().1["message"]["usage"];
    let delta = &ev.iter().find(|(n, _)| n == "message_delta").unwrap().1["usage"];
    assert!(delta["cache_read_input_tokens"].as_u64().unwrap() > 0, "the engine held the first turn: {delta}");
    let sum = |u: &Value| u["cache_read_input_tokens"].as_u64().unwrap() + u["input_tokens"].as_u64().unwrap();
    assert_eq!(sum(delta), sum(start), "the same prompt: {start} {delta}");
    tokio::time::sleep(Duration::from_millis(200)).await;
    let m4 = whole(r.addr, "/v1/responses", &json!({"model": "m", "input": input})).await;
    let u = &m4["usage"];
    let (inp, cached, out) = (u["input_tokens"].as_u64().unwrap(), u["input_tokens_details"]["cached_tokens"].as_u64().unwrap(), u["output_tokens"].as_u64().unwrap());
    assert!(cached > 0 && cached < inp, "{u}");
    assert_eq!(u["total_tokens"].as_u64(), Some(inp + out), "{u}");
    assert!(u["output_tokens_details"]["reasoning_tokens"].as_u64().unwrap() <= out, "{u}");
}

/// A reply that quotes a tool-call block as text (its markers spelled in plain tokens, as when the model explains the template)
/// stays text: recipe decodes the reply's ids, and only the model's own tokens open a tool call. Read as text, the spelled opener
/// would put recipe's parser in its tool-call stage and lose the rest of the reply (deepseek-recipe #67's answer: feed ids).
#[tokio::test]
async fn a_reply_that_spells_a_tool_call_stays_text() {
    let r = rig("spelled", None, false).await;
    let body = json!({"model": "m", "max_tokens": 400, "tools": tool(), "messages": [{"role": "user", "content": "MOCK_SPELLED"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    assert!(text.contains("And the answer goes on after it."), "the rest of the reply is there: {m}");
    assert!(text.contains("invoke name="), "the quoted block is text: {m}");
    assert!(!m["content"].as_array().unwrap().iter().any(|b| b["type"] == "tool_use"), "no tool call was made: {m}");
    let ev = events(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 400, "stream": true, "tools": tool(),
        "messages": [{"role": "user", "content": "MOCK_SPELLED"}]})).await;
    let streamed: String = ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap()).collect();
    assert!(streamed.contains("And the answer goes on after it."), "streamed too: {streamed}");
    assert!(!ev.iter().any(|(n, d)| n == "content_block_start" && d["content_block"]["type"] == "tool_use"), "no tool call streamed: {ev:?}");
}


/// A real call (the model's own tokens) whose string value spells a parameter's closer, as a file holding the template does: the
/// call is whole, with its value as written, and the reply ends tool_use / completed, streamed or whole, never cut (max_tokens) at the
/// spelled closer as a reading of the reply as text would have it.
#[tokio::test]
async fn a_real_call_whose_value_spells_a_closer_is_whole() {
    let r = rig("closer", None, false).await;
    let value = "a</｜DSML｜ parameter>b";
    let body = json!({"model": "m", "max_tokens": 400, "tools": tool(), "messages": [{"role": "user", "content": "MOCK_VALUE_SPELLS_CLOSER"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let call = m["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("{m}")).clone();
    assert_eq!((m["stop_reason"].as_str(), &call["input"]), (Some("tool_use"), &json!({"content": value})), "{m}");
    let mut s = body.clone();
    s["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &s).await;
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!(md.1["delta"]["stop_reason"], "tool_use", "{md:?}");
    let tools = json!([{"type": "function", "name": "write", "description": "Write", "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}}]);
    let m = whole(r.addr, "/v1/responses", &json!({"model": "m", "input": "MOCK_VALUE_SPELLS_CLOSER", "tools": tools})).await;
    assert_eq!(m["status"], "completed", "{m}");
    let call = m["output"].as_array().unwrap().iter().find(|o| o["type"] == "function_call").unwrap_or_else(|| panic!("{m}"));
    assert_eq!(serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(), json!({"content": value}), "{m}");
}

/// A reply cut by max_tokens after its last invoke closed, inside the block's own closer: the limit ended it, so max_tokens /
/// incomplete as Anthropic and OpenAI answer, never tool_use / completed (a client must not take a cut block for a finished one).
#[tokio::test]
async fn a_cut_after_the_last_invoke_is_max_tokens() {
    let r = rig("cutend", None, false).await;
    let ask = json!({"model": "m", "max_tokens": 4000, "tools": tool(), "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\"}"}]});
    let full = whole(r.addr, "/v1/messages", &ask).await["usage"]["output_tokens"].as_u64().unwrap();
    // the block's closer `</｜DSML｜ calls>` is 10 tokens in the test tokenizer (bytes; ｜DSML｜ one token): 3 before the end is inside it
    let mut cut = ask.clone();
    cut["max_tokens"] = json!(full - 3);
    let m = whole(r.addr, "/v1/messages", &cut).await;
    assert_eq!((m["stop_reason"].as_str(), m["usage"]["output_tokens"].as_u64()), (Some("max_tokens"), Some(full - 3)), "{m}");
    cut["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &cut).await;
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!(md.1["delta"]["stop_reason"], "max_tokens", "{md:?}");
    let tools = json!([{"type": "function", "name": "write", "description": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]);
    let ask = json!({"model": "m", "input": "MOCK_TOOL write {\"path\": \"a.txt\"}", "tools": tools, "max_output_tokens": 4000});
    let full = whole(r.addr, "/v1/responses", &ask).await["usage"]["output_tokens"].as_u64().unwrap();
    let mut cut = ask.clone();
    cut["max_output_tokens"] = json!(full - 3);
    let m = whole(r.addr, "/v1/responses", &cut).await;
    assert_eq!((m["status"].as_str(), m["incomplete_details"]["reason"].as_str()), (Some("incomplete"), Some("max_output_tokens")), "{m}");
}

/// A reply cut by max_tokens inside a character (here `€`, three byte tokens in the test tokenizer): the ids recipe still holds for
/// it when the reply ends are part of the reply, its text (a replacement character) and its count, so
/// output_tokens is the count of the ids the engine ran.
#[tokio::test]
async fn a_cut_inside_a_character_keeps_its_last_ids() {
    let r = rig("utf8cut", None, false).await;
    let ask = json!({"model": "m", "max_tokens": 400, "messages": [{"role": "user", "content": "MOCK_RAW xy€"}]});
    let full = whole(r.addr, "/v1/messages", &ask).await["usage"]["output_tokens"].as_u64().unwrap();
    let mut cut = ask.clone();
    cut["max_tokens"] = json!(full - 1);
    let m = whole(r.addr, "/v1/messages", &cut).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    assert_eq!((m["stop_reason"].as_str(), m["usage"]["output_tokens"].as_u64()), (Some("max_tokens"), Some(full - 1)), "{m}");
    assert!(text.ends_with("xy\u{FFFD}"), "{m}");
}

/// With stop strings too the reply reaches recipe as ids: a reply that quotes a tool-call block stays text when the request names a
/// stop string that never comes, so the spelled opener starts no tool call and the rest of the reply is
/// kept.
#[tokio::test]
async fn a_spelled_block_stays_text_with_stop_strings() {
    let r = rig("spellstop", None, false).await;
    let body = json!({"model": "m", "max_tokens": 400, "tools": tool(), "stop_sequences": ["ZZZ"],
                      "messages": [{"role": "user", "content": "MOCK_SPELLED"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    assert!(text.contains("And the answer goes on after it."), "the rest of the reply is there: {m}");
    assert!(!m["content"].as_array().unwrap().iter().any(|b| b["type"] == "tool_use"), "no tool call was made: {m}");
}

/// A stop string that comes still ends the reply where it starts, its text not part of the answer, streamed or whole, and the
/// reply says so as Anthropic does: stop_reason stop_sequence with the stop that came.
#[tokio::test]
async fn a_stop_string_still_ends_the_reply() {
    let r = rig("stopends", None, false).await;
    let body = json!({"model": "m", "max_tokens": 400, "stop_sequences": ["STOP"],
                      "messages": [{"role": "user", "content": "MOCK_RAW hello world STOP more"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    assert_eq!(text, "hello world ", "{m}");
    assert_eq!((m["stop_reason"].as_str(), m["stop_sequence"].as_str()), (Some("stop_sequence"), Some("STOP")), "{m}");
    let mut s = body.clone();
    s["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &s).await;
    let streamed: String = ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap()).collect();
    assert_eq!(streamed, "hello world ", "{ev:?}");
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!((md.1["delta"]["stop_reason"].as_str(), md.1["delta"]["stop_sequence"].as_str()), (Some("stop_sequence"), Some("STOP")), "{md:?}");
}

/// The ids wait behind the stop matcher: an id goes once all of its text has passed; a stop string that ends inside an id's text
/// sends what passed of it as text with the count of the ids it ends (that id and the stop's own). The test tokenizer's ids are
/// one byte each, so the engine tests cannot cut inside an id: this one does.
#[test]
fn ids_wait_behind_the_stop_matcher() {
    let mut r = super::RawOut::default();
    r.hold(7, 2); // "ab"
    r.pass("a", false);
    assert!(r.ids.is_empty(), "half of its text is out: the id waits");
    r.pass("b", false);
    assert_eq!(r.ids, vec![7]);
    r.hold(8, 3); // "cST": the stop "STP" starts inside it
    r.hold(9, 1); // "P"
    r.pass("c", true);
    assert_eq!((r.ids.clone(), r.tail.clone()), (vec![7], Some(("c".to_string(), 2))));
    assert!(r.held.is_empty() && r.passed.is_empty());
    // ids with no text of their own (bytes of a character a later id completes) wait for that id
    let mut r = super::RawOut::default();
    r.hold(1, 0);
    r.hold(2, 0);
    r.pass("", false);
    assert!(r.ids.is_empty(), "no text has passed for the character yet");
    r.hold(3, 3); // "€"
    r.pass("€", false);
    assert_eq!(r.ids, vec![1, 2, 3]);
    r.hold(4, 0);
    r.release_all();
    assert_eq!(r.ids, vec![1, 2, 3, 4]);
}

/// The engine failing part way through a streamed reply ends the stream with the protocol's error event, and nothing before it
/// says the reply finished: no message_delta / message_stop (Anthropic), no response.completed / incomplete (Responses). The
/// finish events came first, a client taking the half reply for a whole one before the error arrived.
#[tokio::test]
async fn an_engine_failure_mid_stream_ends_with_the_error_alone() {
    let r = rig("midfail", None, false).await;
    let ev = events(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 400, "stream": true, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "MOCK_FAIL_AFTER 10"}]})).await;
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"content_block_delta"), "the reply had begun: {names:?}");
    assert_eq!(names.last(), Some(&"error"), "{names:?}");
    assert!(!names.iter().any(|n| *n == "message_delta" || *n == "message_stop"), "{names:?}");
    let ev = events(r.addr, "/v1/responses", &json!({"model": "m", "input": "MOCK_FAIL_AFTER 10", "stream": true})).await;
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.last(), Some(&"error"), "{names:?}");
    assert!(!names.iter().any(|n| *n == "response.completed" || *n == "response.incomplete"), "{names:?}");
}

/// A tool call whose block the model wrote in the given form (the mock sends it as the model's own tokens): the call recipe makes of
/// it on /v1/messages, whole.
async fn call_of(r: &Rig, tool: &str, block: &str) -> Value {
    let tools = json!([{"name": tool, "description": tool, "input_schema": {"type": "object", "properties": {}}}]);
    let m = whole(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 400, "tools": tools,
        "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n{block}")}]})).await;
    let call = m["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("{m}")).clone();
    assert_eq!(m["stop_reason"], "tool_use", "{m}");
    call["input"].clone()
}

/// A self-closing parameter (`<｜DSML｜parameter name="x" string="true"/>`) is an empty value: "" for a string, null otherwise
/// (deepseek-recipe issue #61, PR #71). It left the arguments as `{"path": ` with the call ended as a whole one.
#[tokio::test]
async fn a_self_closing_parameter_is_an_empty_value() {
    let r = rig("selfclose", None, false).await;
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"path\" string=\"true\"/>\n\
                 <｜DSML｜parameter name=\"mode\" string=\"false\"/>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    assert_eq!(call_of(&r, "write", block).await, json!({"path": "", "mode": null}));
}

/// Text that really holds U+FFFD streams as it comes: the decoder asks the tokenizer whether the bytes end inside a character
/// (a character cut between two ids also decodes to U+FFFD), so a run of them is neither held back to its end nor decoded again
/// at every id; the text comes out intact either way.
#[tokio::test]
async fn a_run_of_replacement_characters_streams() {
    let r = rig("fffd", None, false).await;
    let run = "\u{FFFD}".repeat(200);
    let ev = events(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 1000, "stream": true, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": format!("MOCK_RAW ab{run}cd")}]})).await;
    let deltas: Vec<&str> = ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap()).collect();
    assert_eq!(deltas.concat(), format!("ab{run}cd"), "intact");
    assert!(deltas.iter().filter(|d| d.contains('\u{FFFD}')).count() > 10, "the run streams in pieces: {} deltas", deltas.len());
}

/// A stop string that ends inside a character the ids split: the ids before the character's last byte carry no text of their own,
/// so they wait for the id that completes their character and are counted with the stop; recipe's decoder never holds them at the
/// stop, so no stray U+FFFD follows it.
#[tokio::test]
async fn a_stop_inside_a_split_character_leaves_no_stray_bytes() {
    let r = rig("stopsplit", None, false).await;
    let body = json!({"model": "m", "max_tokens": 400, "stop_sequences": ["€"], "thinking": {"type": "disabled"},
                      "messages": [{"role": "user", "content": "MOCK_RAW xy€z"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    // x, y and the three ids of `€` (one byte each in the test tokenizer) ran
    assert_eq!((text.as_str(), m["usage"]["output_tokens"].as_u64()), ("xy", Some(5)), "{m}");
    let mut s = body.clone();
    s["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &s).await;
    let streamed: String = ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap()).collect();
    assert_eq!(streamed, "xy", "{ev:?}");
}

/// The front end alone matches stop strings and the reply says which came, also where recipe's parser would restart a match: at
/// the start of an answer it strips leading newlines, so recipe alone would send "\n\nHuman:" as answer text "Human:" with end_turn.
#[tokio::test]
async fn a_stop_is_reported_where_recipe_would_lose_it() {
    let r = rig("stoplost", None, false).await;
    let body = json!({"model": "m", "max_tokens": 400, "stop_sequences": ["\n\nHuman:"], "thinking": {"type": "disabled"},
                      "messages": [{"role": "user", "content": "MOCK_RAW \n\nHuman: hi"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    assert_eq!((text.as_str(), m["stop_reason"].as_str(), m["stop_sequence"].as_str()), ("", Some("stop_sequence"), Some("\n\nHuman:")), "{m}");
    let mut s = body.clone();
    s["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &s).await;
    let streamed: String = ev.iter().filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap()).collect();
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!((streamed.as_str(), md.1["delta"]["stop_reason"].as_str()), ("", Some("stop_sequence")), "{ev:?}");
    // a stop after a finished tool-call block: the call is the reply's end, tool_use
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter>\n\
                 </｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let m = whole(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 400, "stop_sequences": ["STOP"], "tools": tool(),
        "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n{block}\nafter STOP")}]})).await;
    assert_eq!(m["stop_reason"], "tool_use", "{m}");
}

/// A streamed reply that a stop string ends still reports the usage the engine ran (cached 0 on a turn the engine forgot), not the
/// plan: recipe finished on the stop before the engine's numbers arrived.
#[tokio::test]
async fn a_stopped_stream_reports_the_engines_usage() {
    let r = rig("stopusage", None, false).await;
    let q1 = "Tell me about the build and the tests of this project, please, in a few words";
    let m1 = whole(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": q1}]})).await;
    let answer: String = m1["content"].as_array().unwrap().iter().filter_map(|b| b["text"].as_str()).collect();
    tokio::time::sleep(Duration::from_millis(200)).await;
    engine_forgets(&r);
    let ev = events(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 200, "stream": true, "stop_sequences": ["STOP"], "messages": [
        {"role": "user", "content": q1}, {"role": "assistant", "content": answer}, {"role": "user", "content": "MOCK_RAW hello STOP more"}]})).await;
    let start = &ev.iter().find(|(n, _)| n == "message_start").unwrap().1["message"]["usage"];
    assert!(start["cache_read_input_tokens"].as_u64().unwrap() > 0, "the table planned the first turn as cached: {start}");
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!(md.1["usage"]["cache_read_input_tokens"], 0, "the engine read it all again: {md:?}");
}

/// A tool call whose arguments cannot be read (here a parameter name with a space, which recipe's parser ends at the space)
/// answers an error, as Anthropic's SDK throws on one: it came back tool_use with input {}, a call with no arguments a client
/// could run. A call cut by max_tokens is not this: it stays max_tokens with the call as cut (as Anthropic answers).
#[tokio::test]
async fn an_unreadable_tool_call_is_an_error() {
    let r = rig("unreadable", None, false).await;
    let tools = json!([{"name": "f", "description": "f", "input_schema": {"type": "object", "properties": {}}}]);
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n<｜DSML｜parameter name=\"start date\" string=\"true\">x</｜DSML｜parameter>\n\
                 </｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let body = json!({"model": "m", "max_tokens": 400, "tools": tools, "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n{block}")}]});
    let (status, text) = post(r.addr, "/v1/messages", &body, &[]).await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_eq!((status, v["type"].as_str(), v["error"]["type"].as_str()), (500, Some("error"), Some("api_error")), "{text}");
    let ask = json!({"model": "m", "max_tokens": 4000, "tools": tool(), "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\"}"}]});
    let full = whole(r.addr, "/v1/messages", &ask).await["usage"]["output_tokens"].as_u64().unwrap();
    let mut cut = ask.clone();
    cut["max_tokens"] = json!(full - 40);
    let m = whole(r.addr, "/v1/messages", &cut).await;
    assert_eq!(m["stop_reason"], "max_tokens", "a cut call is not an error: {m}");
}

/// A self-closing parameter written with a space before "/>" is an empty value like the closed form, and the next parameter keeps
/// its own name, never the next parameter's value read as this one's ({"path": "hello"}: valid arguments with "content" gone,
/// which no client can tell from a real call).
#[tokio::test]
async fn a_spaced_self_closing_parameter_keeps_the_next_one() {
    let r = rig("spacedclose", None, false).await;
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"path\" string=\"true\" />\n\
                 <｜DSML｜parameter name=\"content\" string=\"true\">hello</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    assert_eq!(call_of(&r, "write", block).await, json!({"path": "", "content": "hello"}));
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"mode\" string=\"false\" />\n\
                 <｜DSML｜parameter name=\"content\" string=\"true\">hi</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    assert_eq!(call_of(&r, "write", block).await, json!({"mode": null, "content": "hi"}));
}

/// A stop string the front end matched ends the reply as stop_sequence even when the engine, before the cancel reached it, ran
/// on to the length limit: the stop came first.
#[tokio::test]
async fn a_stop_at_the_length_limit_is_still_the_stop() {
    let r = rig("stoplimit", None, false).await;
    // the 7th id completes "STOP": the mock's next turn ends the request at the limit before the cancel lands
    let body = json!({"model": "m", "max_tokens": 7, "stop_sequences": ["STOP"], "thinking": {"type": "disabled"},
                      "messages": [{"role": "user", "content": "MOCK_RAW hi STOP more"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    assert_eq!((text.as_str(), m["stop_reason"].as_str(), m["stop_sequence"].as_str()), ("hi ", Some("stop_sequence"), Some("STOP")), "{m}");
    let mut s = body.clone();
    s["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &s).await;
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!((md.1["delta"]["stop_reason"].as_str(), md.1["delta"]["stop_sequence"].as_str()), (Some("stop_sequence"), Some("STOP")), "{md:?}");
}

/// Stop strings apply to the answer only, as deepseek-recipe matches them: one that occurs in the reasoning leaves the reasoning
/// whole and the answer to come. Matched in the reasoning, it ended the reply there, with no answer.
#[tokio::test]
async fn a_stop_in_the_reasoning_leaves_the_answer() {
    let r = rig("stopreason", None, false).await;
    // the mock reasons "Mock reasoning: the last turn has 14 characters." and answers "Hello"
    let body = json!({"model": "m", "max_tokens": 2048, "stop_sequences": ["characters"], "thinking": {"type": "enabled", "budget_tokens": 1024},
                      "messages": [{"role": "user", "content": "MOCK_RAW Hello"}]});
    let m = whole(r.addr, "/v1/messages", &body).await;
    let part = |kind: &str, field: &str| -> String { m["content"].as_array().unwrap().iter().filter(|b| b["type"] == kind).filter_map(|b| b[field].as_str()).collect() };
    assert_eq!((part("thinking", "thinking").as_str(), part("text", "text").as_str(), m["stop_reason"].as_str()),
               ("Mock reasoning: the last turn has 14 characters.", "Hello", Some("end_turn")), "{m}");
}

/// The model's own ｜DSML｜ opens a tool-call block only where recipe opens one, `<` + the token in a request with tools: anywhere
/// else it is answer text and stop strings still apply after it. Any ｜DSML｜ in the answer turned stop matching off for the rest
/// of the reply, so a later stop went unmatched and the reply ran on past it.
#[tokio::test]
async fn a_dsml_token_outside_a_tool_block_keeps_stops() {
    let r = rig("dsmlstop", None, false).await;
    let check = |m: &Value, want: &str| {
        let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
        assert_eq!((text.as_str(), m["stop_reason"].as_str(), m["stop_sequence"].as_str()), (want, Some("stop_sequence"), Some("STOP")), "{m}");
    };
    // no tools: recipe opens no block, the token is text
    let body = json!({"model": "m", "max_tokens": 400, "stop_sequences": ["STOP"], "thinking": {"type": "disabled"},
                      "messages": [{"role": "user", "content": "MOCK_RAW x <｜DSML｜tool_calls></｜DSML｜tool_calls> y STOP z"}]});
    check(&whole(r.addr, "/v1/messages", &body).await, "x <｜DSML｜tool_calls></｜DSML｜tool_calls> y ");
    let mut s = body.clone();
    s["stream"] = json!(true);
    let ev = events(r.addr, "/v1/messages", &s).await;
    let md = ev.iter().find(|(n, _)| n == "message_delta").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!((md.1["delta"]["stop_reason"].as_str(), md.1["delta"]["stop_sequence"].as_str()), (Some("stop_sequence"), Some("STOP")), "{md:?}");
    // tools: a stray closer opens nothing either
    let body = json!({"model": "m", "max_tokens": 400, "stop_sequences": ["STOP"], "thinking": {"type": "disabled"}, "tools": tool(),
                      "messages": [{"role": "user", "content": "MOCK_RAW see </｜DSML｜invoke> then STOP more"}]});
    check(&whole(r.addr, "/v1/messages", &body).await, "see </｜DSML｜invoke> then ");
}

//! /v1/messages, /v1/messages/count_tokens and /v1/responses on the wire: the real router against the mock engine on a
//! local socket, with a real TCP client. The replies are recipe's protocol shapes built from what the engine sent; a
//! conversation renders the same prompt by /v1/messages as by /v1/chat/completions; the image path, the auth header and
//! the errors are each protocol's own.

use super::*;
use crate::mock::MockConfig;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct Rig {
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
    let cfg = MockConfig {
        socket: path.clone(),
        tok: tok.clone(),
        delay: Duration::ZERO,
        prefill_tok_per_s: 0.0,
        max_context: 1 << 20,
        version: crate::protocol::VERSION_PREFIX,
        seen: None,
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
    Rig { addr, path, dumps, server, mock }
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
    // cut by max_tokens inside the call: Anthropic's max_tokens, never tool_use (the client must not run a half call)
    let mut cut = json!({"model": "m", "max_tokens": 200, "tools": tool(),
                         "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\"}"}]});
    let m = whole(r.addr, "/v1/messages", &cut).await;
    assert_eq!((m["stop_reason"].as_str(), m["usage"]["output_tokens"].as_u64()), (Some("max_tokens"), Some(200)), "{m}");
    cut["max_tokens"] = json!(4000);
    let ask = cut;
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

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
    rig_with(tag, key, dump, |_| {}).await
}

/// `rig` with its settings changed by `f` first.
async fn rig_with(tag: &str, key: Option<&str>, dump: bool, f: impl FnOnce(&mut ServerConfig)) -> Rig {
    rig_window(tag, key, dump, f, 1 << 20).await
}

/// `rig_with` with the mock engine's context window `max_context` tokens.
async fn rig_window(tag: &str, key: Option<&str>, dump: bool, f: impl FnOnce(&mut ServerConfig), max_context: u32) -> Rig {
    rig_tok(tag, key, dump, f, max_context, crate::tokenizer::synthetic::tokenizer()).await
}

/// `rig_window` with the tokenizer `tok` (the front-end's and the mock engine's).
async fn rig_tok(tag: &str, key: Option<&str>, dump: bool, f: impl FnOnce(&mut ServerConfig), max_context: u32, tok: crate::tokenizer::Tokenizer) -> Rig {
    rig_full(tag, key, dump, f, max_context, tok, Duration::ZERO).await
}

/// `rig` with the mock engine sending an id every `delay`, as a real engine does: a request it is still running can be cancelled.
async fn rig_slow(tag: &str, delay: Duration) -> Rig {
    rig_full(tag, None, false, |_| {}, 1 << 20, crate::tokenizer::synthetic::tokenizer(), delay).await
}

/// `rig_tok` with the mock's delay between ids.
async fn rig_full(tag: &str, key: Option<&str>, dump: bool, f: impl FnOnce(&mut ServerConfig), max_context: u32, tok: crate::tokenizer::Tokenizer, delay: Duration) -> Rig {
    rig_versioned(tag, key, dump, f, max_context, tok, delay, crate::protocol::VERSION_PREFIX).await
}

/// `rig` with the mock engine speaking up to protocol version `version`.
async fn rig_version(tag: &str, version: u32) -> Rig {
    rig_versioned(tag, None, false, |_| {}, 1 << 20, crate::tokenizer::synthetic::tokenizer(), Duration::ZERO, version).await
}

/// `rig_full` with the mock engine speaking up to protocol version `version`.
#[allow(clippy::too_many_arguments)]
async fn rig_versioned(
    tag: &str,
    key: Option<&str>,
    dump: bool,
    f: impl FnOnce(&mut ServerConfig),
    max_context: u32,
    tok: crate::tokenizer::Tokenizer,
    delay: Duration,
    version: u32,
) -> Rig {
    rig_mock(tag, key, dump, f, max_context, tok, delay, version, 0.0).await
}

/// `rig` with the mock engine computing `prefill_tok_per_s` prompt tokens a second (its first id comes after the prompt's time).
async fn rig_prefill(tag: &str, prefill_tok_per_s: f64) -> Rig {
    let tok = crate::tokenizer::synthetic::tokenizer();
    rig_mock(tag, None, false, |_| {}, 1 << 20, tok, Duration::ZERO, crate::protocol::VERSION_REFUSE, prefill_tok_per_s).await
}

/// `rig_versioned` with the mock's prefill speed (0: no time).
#[allow(clippy::too_many_arguments)]
async fn rig_mock(
    tag: &str,
    key: Option<&str>,
    dump: bool,
    f: impl FnOnce(&mut ServerConfig),
    max_context: u32,
    tok: crate::tokenizer::Tokenizer,
    delay: Duration,
    version: u32,
    prefill_tok_per_s: f64,
) -> Rig {
    let tok = Arc::new(tok);
    let path = std::env::temp_dir().join(format!("dsfront-recipe-{}-{tag}.sock", std::process::id()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cfg = MockConfig {
        socket: path.clone(),
        tok: tok.clone(),
        delay,
        prefill_tok_per_s,
        max_context,
        version,
        seen: Some(seen.clone()),
    };
    let mock = tokio::spawn(crate::mock::run(cfg));
    let engine = EngineClient::start_with(path.clone(), true);
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some(), "the front-end did not connect to the mock engine");
    let mut c = super::tests::cfg();
    c.default_thinking = true;
    c.api_key = key.map(str::to_string);
    f(&mut c);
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
    let (status, _, body) = post_head(addr, path, body, headers).await;
    (status, body)
}

/// `post`, with the answer's head (status line and headers) as well.
async fn post_head(addr: std::net::SocketAddr, path: &str, body: &Value, headers: &[(&str, &str)]) -> (u16, String, String) {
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
    (status, head.to_string(), body)
}

/// `post_head`, timed: the status, the seconds until the answer's head had come (a stream's headers go before its first event),
/// the seconds until the whole answer had, and the body.
async fn post_timed(addr: std::net::SocketAddr, path: &str, body: &Value) -> (u16, f64, f64, String) {
    let body = body.to_string();
    let t0 = std::time::Instant::now();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let (mut got, mut buf, mut t_head) = (Vec::new(), [0u8; 4096], None);
    loop {
        let n = tokio::time::timeout(Duration::from_secs(30), s.read(&mut buf)).await.expect("no answer within 30 s").unwrap();
        if n == 0 {
            break;
        }
        got.extend_from_slice(&buf[..n]);
        if t_head.is_none() && got.windows(4).any(|w| w == b"\r\n\r\n") {
            t_head = Some(t0.elapsed().as_secs_f64());
        }
    }
    let total = t0.elapsed().as_secs_f64();
    let text = String::from_utf8_lossy(&got).to_string();
    let status = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") { dechunk(body) } else { body.to_string() };
    (status, t_head.unwrap_or(total), total, body)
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

/// A reply cut by max_tokens between the last call's `</｜DSML｜` and its `invoke>` (and one token later), in V4's spelling and
/// V4.1's, through /v1/messages whole: max_tokens, with the call as cut, never an error. The call is closed only at
/// `invoke>` (PATCHES.md, "a closing tag inside an `invoke`"), so here it is still open, its arguments `{"path": "a.txt"` with no `}`, which recipe's Messages
/// response turns into the input `{}` (schema.rs, as for every cut call).
#[tokio::test]
async fn a_cut_between_the_invoke_closers_dsml_and_its_name_is_max_tokens_with_the_call_as_cut() {
    let r = rig("cutinvoke", None, false).await;
    let tok = crate::tokenizer::synthetic::tokenizer();
    for (d, calls) in [("｜DSML｜", "tool_calls"), ("｜DSML｜ ", "calls")] {
        let tail = format!("{}invoke>\n</{d}{calls}>", if d.ends_with(' ') { " " } else { "" });
        let dsml = d.trim_end();
        let block = format!("<{d}{calls}>\n<{d}invoke name=\"write\">\n<{d}parameter name=\"path\" string=\"true\">a.txt</{d}parameter>\n</{dsml}{tail}");
        let ask = json!({"model": "m", "max_tokens": 4000, "tools": tool(), "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n{block}")}]});
        let m = whole(r.addr, "/v1/messages", &ask).await;
        assert_eq!(m["stop_reason"], "tool_use", "the whole block is a call: {m}");
        let full = m["usage"]["output_tokens"].as_u64().unwrap();
        // the reply's ids end with the tail's (one a byte in the test tokenizer, `｜DSML｜` one token) and the end-of-sequence id
        let after_dsml = full - 1 - tok.encode(&tail).len() as u64;
        for cut in [after_dsml, after_dsml + 1] {
            let mut c = ask.clone();
            c["max_tokens"] = json!(cut);
            let m = whole(r.addr, "/v1/messages", &c).await;
            let call = m["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("{d:?} {cut}: {m}")).clone();
            assert_eq!((m["stop_reason"].as_str(), m["usage"]["output_tokens"].as_u64()), (Some("max_tokens"), Some(cut)), "{d:?}: {m}");
            assert_eq!((&call["name"], &call["input"]), (&json!("write"), &json!({})), "{d:?} {cut}: the call as cut: {m}");
        }
    }
}

/// An image request refused for the image work in flight (here the front-end over its memory limit) answers 429 in its route's
/// own error shape, with Retry-After 5: /v1/messages Anthropic's `{"type": "error", "error": {"type": "rate_limit_error",
/// "message"}}` (docs.claude.com/en/api/errors, "429 - rate_limit_error" and "Error shapes"), /v1/responses OpenAI's with its code
/// a string (the kind, as every /v1/responses error writes it), chat as the chat route's errors are (code 429). Nothing
/// reaches the engine.
#[tokio::test]
async fn an_image_request_refused_for_rows_in_flight_answers_in_its_routes_error_shape() {
    let r = rig_with("rows429", None, false, |c| {
        c.vision_addr = Some("127.0.0.1:1".into());
        c.media_addr = Some("127.0.0.1:1".into());
    })
    .await;
    r.app.image_rows.set_refusing(true);
    let png = "data:image/png;base64,AAAA";
    let ask = "What is in the image?";
    let routes = [
        ("/v1/messages", json!({"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}, {"type": "text", "text": ask}]}]})),
        ("/v1/responses", json!({"model": "m", "max_output_tokens": 20, "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": png, "detail": "auto"}, {"type": "input_text", "text": ask}]}]})),
        ("/v1/chat/completions", json!({"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png}}, {"type": "text", "text": ask}]}]})),
    ];
    let mut wrong = Vec::new();
    for (path, body) in routes {
        let (status, head, text) = post_head(r.addr, path, &body, &[]).await;
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let retry = head.lines().any(|l| l.eq_ignore_ascii_case("retry-after: 5"));
        let said = v["error"]["message"].as_str().is_some_and(|m| m.starts_with("the front-end is over its memory limit (--front-mib)"));
        let shape = match path {
            "/v1/messages" => v["type"] == "error" && v["error"]["type"] == "rate_limit_error" && v["error"].get("code").is_none(),
            "/v1/responses" => v["error"]["type"] == "rate_limit_error" && v["error"]["code"] == "rate_limit_error",
            _ => v["error"]["type"] == "rate_limit_error" && v["error"]["code"] == 429,
        };
        if !(status == 429 && retry && said && shape) {
            wrong.push(format!("{path}: {status}, Retry-After 5 {retry}: {text}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(!r.seen.lock().unwrap().iter().any(|s| matches!(s, crate::mock::Seen::Submit { .. })), "nothing reached the engine");
}

/// The bytes of a list of token log-probabilities, joined.
fn logprob_bytes(list: &Value) -> Vec<u8> {
    list.as_array().into_iter().flatten().flat_map(|t| t["bytes"].as_array().unwrap_or_else(|| panic!("{t}")).iter().map(|b| b.as_u64().unwrap() as u8)).collect()
}

/// A streamed chat reply: its chunks' first choices, in order.
async fn chat_choices(addr: std::net::SocketAddr, body: &Value) -> Vec<Value> {
    let (status, text) = post(addr, "/v1/chat/completions", body, &[]).await;
    assert_eq!(status, 200, "{text}");
    text.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| serde_json::from_str::<Value>(d).ok()).map(|c| c["choices"][0].clone()).collect()
}

/// Chat log-probabilities as OpenAI's reference defines them (https://platform.openai.com/docs/api-reference/chat/object: `logprobs`
/// true with `top_logprobs` 0 to 20 gives `choices[].logprobs.content[]`, each {token, logprob, bytes, top_logprobs[]}), whole and
/// streamed, and the reasoning's in `logprobs.reasoning_content` (DeepSeek's: https://api-docs.deepseek.com/api/create-chat-completion).
/// Their bytes joined are the text; a byte of a character is a token of its own (here `€`, three), its text escaped; a place the
/// engine has no alternative for is left out; a stop string's tokens are not listed. The engine is asked for them only then: a request
/// without them, or with `logprobs` false, gets `null`.
#[tokio::test]
async fn chat_logprobs_are_openais() {
    let r = rig("chatlogprobs", None, false).await;
    let ask = |thinking: &str, extra: Value| {
        let mut b = json!({"model": "m", "max_tokens": 400, "thinking": {"type": thinking}, "messages": [{"role": "user", "content": "MOCK_RAW Hi €!"}]});
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    };
    let asked = |r: &Rig| r.seen.lock().unwrap().iter().rev().find_map(|s| match s {
        crate::mock::Seen::Submit { flags, .. } => Some(flags & crate::protocol::FLAG_LOGPROBS != 0),
        _ => None,
    });
    // whole
    let m = whole(r.addr, "/v1/chat/completions", &ask("disabled", json!({"logprobs": true, "top_logprobs": 4}))).await;
    let (c, list) = (&m["choices"][0], &m["choices"][0]["logprobs"]["content"]);
    assert_eq!(c["message"]["content"], "Hi €!", "{m}");
    assert_eq!((logprob_bytes(list), list.as_array().map(Vec::len)), ("Hi €!".as_bytes().to_vec(), Some(7)), "{m}");
    assert_eq!(list[0], json!({"token": "H", "logprob": -0.5, "bytes": [72], "top_logprobs": [
        {"token": "H", "logprob": -0.5, "bytes": [72]}, {"token": "a", "logprob": -1.5, "bytes": [97]}, {"token": "b", "logprob": -2.5, "bytes": [98]}]}), "{m}");
    assert_eq!((list[3]["token"].as_str(), &list[3]["bytes"]), (Some("\\xe2"), &json!([226])), "{m}");
    assert_eq!(asked(&r), Some(true));
    // streamed: the same list, over the chunks of the text they belong to; none on the chunk that ends it
    let ch = chat_choices(r.addr, &ask("disabled", json!({"logprobs": true, "top_logprobs": 4, "stream": true}))).await;
    let streamed: Vec<Value> = ch.iter().flat_map(|c| c["logprobs"]["content"].as_array().cloned().unwrap_or_default()).collect();
    assert_eq!(Value::Array(streamed), *list, "{ch:?}");
    assert_eq!(ch.iter().filter_map(|c| c["delta"]["content"].as_str()).collect::<String>(), "Hi €!", "{ch:?}");
    let end = ch.iter().find(|c| !c["finish_reason"].is_null()).unwrap_or_else(|| panic!("{ch:?}"));
    assert!(end["logprobs"].is_null(), "{end}");
    // no alternatives asked for
    let m = whole(r.addr, "/v1/chat/completions", &ask("disabled", json!({"logprobs": true}))).await;
    assert_eq!(m["choices"][0]["logprobs"]["content"][0], json!({"token": "H", "logprob": -0.5, "bytes": [72], "top_logprobs": []}), "{m}");
    // the reasoning's in their own list
    let m = whole(r.addr, "/v1/chat/completions", &ask("enabled", json!({"logprobs": true, "top_logprobs": 20}))).await;
    let (msg, lp) = (&m["choices"][0]["message"], &m["choices"][0]["logprobs"]);
    assert!(msg["reasoning_content"].as_str().is_some_and(|t| t.starts_with("Mock reasoning")), "{m}");
    assert_eq!(logprob_bytes(&lp["reasoning_content"]), msg["reasoning_content"].as_str().unwrap().as_bytes(), "{m}");
    assert_eq!(logprob_bytes(&lp["content"]), "Hi €!".as_bytes(), "{m}");
    // a stop string
    let m = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "thinking": {"type": "disabled"}, "logprobs": true, "stop": ["STOP"],
        "messages": [{"role": "user", "content": "MOCK_RAW hello STOP more"}]})).await;
    assert_eq!((m["choices"][0]["message"]["content"].as_str(), logprob_bytes(&m["choices"][0]["logprobs"]["content"])), (Some("hello "), b"hello ".to_vec()), "{m}");
    // not asked for
    for extra in [json!({}), json!({"logprobs": false}), json!({"logprobs": null, "top_logprobs": null})] {
        let m = whole(r.addr, "/v1/chat/completions", &ask("disabled", extra.clone())).await;
        assert!(m["choices"][0]["logprobs"].is_null(), "{extra}: {m}");
        assert_eq!(asked(&r), Some(false), "{extra}");
    }
}

/// OpenAI's and DeepSeek's documented refusals: `top_logprobs` over 20, and `top_logprobs` without `logprobs` true, are 400.
#[tokio::test]
async fn chat_logprobs_out_of_range_are_refused() {
    let r = rig("logprobs400", None, false).await;
    let mut wrong = Vec::new();
    for extra in [json!({"logprobs": true, "top_logprobs": 21}), json!({"top_logprobs": 5}), json!({"logprobs": false, "top_logprobs": 5})] {
        let mut b = json!({"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]});
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
        if status != 400 || !text.contains("top_logprobs") {
            wrong.push(format!("{extra}: {status} {text}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert_eq!(post(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 20, "logprobs": true, "top_logprobs": 20.0,
        "messages": [{"role": "user", "content": "hi"}]}), &[]).await.0, 200, "20 is in range, an integral float too");
}

/// A token's log-probabilities are listed once, however many pieces recipe cuts its text into: with json_object recipe writes the text
/// around the JSON as a space, and here the stop matcher lets `x{"` out at once (the stop `x{Q` could still have come), so one decoded
/// text becomes a space, `{` and `"`. recipe gives every piece the whole text's log-probabilities (its `OutputChunk`
/// documentation says so), which would list those tokens once a piece.
#[tokio::test]
async fn a_tokens_logprobs_are_listed_once() {
    let r = rig("logprobsonce", None, false).await;
    let body = json!({"model": "m", "max_tokens": 400, "thinking": {"type": "disabled"}, "logprobs": true, "stop": ["x{Q"], "stream": true,
        "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "Answer in json. MOCK_RAW x{\"a\": 1}"}]});
    let ch = chat_choices(r.addr, &body).await;
    let pieces: Vec<(&str, usize)> = ch.iter().filter_map(|c| Some((c["delta"]["content"].as_str()?, c["logprobs"]["content"].as_array().map_or(0, Vec::len)))).collect();
    assert_eq!(pieces.iter().map(|p| p.0).collect::<String>(), " {\"a\": 1}", "{ch:?}");
    // the premise: the text of three tokens, `x{"`, came as three pieces, the first with all three tokens' log-probabilities
    let first = pieces.iter().position(|p| *p == (" ", 3)).unwrap_or_else(|| panic!("the space stands for the first of three tokens: {pieces:?}"));
    assert_eq!(pieces[first + 1..first + 3], [("{", 0), ("\"", 0)], "{pieces:?}");
    let all: Vec<Value> = ch.iter().flat_map(|c| c["logprobs"]["content"].as_array().cloned().unwrap_or_default()).collect();
    assert_eq!(logprob_bytes(&Value::Array(all)), b"x{\"a\": 1}", "each token once: {pieces:?}");
}

/// Responses log-probabilities as OpenAI's reference defines them (https://developers.openai.com/api/reference/resources/responses:
/// `include` "message.output_text.logprobs", `top_logprobs` 0 to 20): on the output text's part, its deltas and its done event.
/// `top_logprobs` over 0 asks for them too (recipe's rule, DeepSeek's); 0 alone, OpenAI's default, does not.
#[tokio::test]
async fn responses_logprobs_are_openais() {
    let r = rig("resplogprobs", None, false).await;
    let ask = |extra: Value| {
        let mut b = json!({"model": "m", "max_output_tokens": 400, "input": "MOCK_RAW Hi €!"});
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    };
    let part = |m: &Value| m["output"].as_array().unwrap().iter().find(|o| o["type"] == "message").unwrap_or_else(|| panic!("{m}"))["content"][0].clone();
    let include = json!(["message.output_text.logprobs"]);
    let m = part(&whole(r.addr, "/v1/responses", &ask(json!({"include": include, "top_logprobs": 2}))).await);
    assert_eq!((m["text"].as_str(), logprob_bytes(&m["logprobs"])), (Some("Hi €!"), "Hi €!".as_bytes().to_vec()), "{m}");
    assert_eq!(m["logprobs"][0], json!({"token": "H", "logprob": -0.5, "bytes": [72], "top_logprobs": [
        {"token": "H", "logprob": -0.5, "bytes": [72]}, {"token": "a", "logprob": -1.5, "bytes": [97]}]}), "{m}");
    let ev = events(r.addr, "/v1/responses", &ask(json!({"include": include, "top_logprobs": 2, "stream": true}))).await;
    let deltas: Vec<Value> = ev.iter().filter(|(n, _)| n == "response.output_text.delta").flat_map(|(_, d)| d["logprobs"].as_array().cloned().unwrap_or_default()).collect();
    assert_eq!(Value::Array(deltas), m["logprobs"], "{ev:?}");
    let done = &ev.iter().find(|(n, _)| n == "response.output_text.done").unwrap_or_else(|| panic!("{ev:?}")).1;
    assert_eq!(done["logprobs"], m["logprobs"], "{done}");
    // include alone: no alternatives; alternatives alone: both
    let m = part(&whole(r.addr, "/v1/responses", &ask(json!({"include": include}))).await);
    assert_eq!((logprob_bytes(&m["logprobs"]), &m["logprobs"][0]["top_logprobs"]), ("Hi €!".as_bytes().to_vec(), &json!([])), "{m}");
    let m = part(&whole(r.addr, "/v1/responses", &ask(json!({"top_logprobs": 2}))).await);
    assert_eq!(m["logprobs"][0]["top_logprobs"].as_array().map(Vec::len), Some(2), "{m}");
    // not asked for
    for extra in [json!({}), json!({"top_logprobs": 0}), json!({"include": ["reasoning.encrypted_content"]})] {
        let m = part(&whole(r.addr, "/v1/responses", &ask(extra.clone())).await);
        assert_eq!(m["logprobs"], json!([]), "{extra}: {m}");
    }
}

/// A reply cut by max_tokens inside a character (here `€`, three byte tokens in the test tokenizer; the full count includes the
/// end-of-sequence id, so `full - 2` stops one byte short of the character's end): the ids recipe still holds for
/// it when the reply ends are part of the reply, its text (a replacement character) and its count, so
/// output_tokens is the count of the ids the engine ran.
#[tokio::test]
async fn a_cut_inside_a_character_keeps_its_last_ids() {
    let r = rig("utf8cut", None, false).await;
    let ask = json!({"model": "m", "max_tokens": 400, "messages": [{"role": "user", "content": "MOCK_RAW xy€"}]});
    let full = whole(r.addr, "/v1/messages", &ask).await["usage"]["output_tokens"].as_u64().unwrap();
    let mut cut = ask.clone();
    cut["max_tokens"] = json!(full - 2);
    let m = whole(r.addr, "/v1/messages", &cut).await;
    let text: String = m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    assert_eq!((m["stop_reason"].as_str(), m["usage"]["output_tokens"].as_u64()), (Some("max_tokens"), Some(full - 2)), "{m}");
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
    r.hold(7, 2, b"ab", false); // "ab"
    r.pass("a", false);
    assert!(r.ids.is_empty(), "half of its text is out: the id waits");
    r.pass("b", false);
    assert_eq!(r.ids, vec![7]);
    r.hold(8, 3, b"cST", false); // "cST": the stop "STP" starts inside it
    r.hold(9, 1, b"P", false); // "P"
    r.pass("c", true);
    assert_eq!((r.ids.clone(), r.tail.clone()), (vec![7], Some(("c".to_string(), 2))));
    assert!(r.held.is_empty() && r.passed.is_empty());
    // ids with no text of their own (bytes of a character a later id completes) wait for that id
    let mut r = super::RawOut::default();
    r.hold(1, 0, &[0xE2], false);
    r.hold(2, 0, &[0x82], false);
    r.pass("", false);
    assert!(r.ids.is_empty(), "no text has passed for the character yet");
    r.hold(3, 3, &[0xAC], false); // "€"
    r.pass("€", false);
    assert_eq!(r.ids, vec![1, 2, 3]);
    r.hold(4, 0, &[0xE2], false);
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

/// A tool call whose arguments cannot be read (here a value marked as JSON, string="false", that is not JSON) answers an error, as Anthropic's SDK throws on one: it came back tool_use with input {}, a call with no arguments a client
/// could run. A call cut by max_tokens is not this: it stays max_tokens with the call as cut (as Anthropic answers).
#[tokio::test]
async fn an_unreadable_tool_call_is_an_error() {
    let r = rig("unreadable", None, false).await;
    let tools = json!([{"name": "f", "description": "f", "input_schema": {"type": "object", "properties": {}}}]);
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n<｜DSML｜parameter name=\"n\" string=\"false\">not json</｜DSML｜parameter>\n\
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

/// What a tool-call block the model wrote (the mock sends it as the model's own tokens) comes back as, whole, on both routes:
/// /v1/messages as each tool_use's (name, input), or the status of its error reply (api_error); /v1/chat/completions as each
/// call's (name, arguments as sent), finish tool_calls.
async fn calls_both(r: &Rig, names: &[&str], block: &str) -> (Result<Vec<(String, Value)>, u16>, Vec<(String, String)>) {
    let content = format!("MOCK_RAW Calling.\n\n{block}");
    let tools: Vec<Value> =
        names.iter().map(|n| json!({"name": n, "description": n, "input_schema": {"type": "object", "properties": {}}})).collect();
    let (status, text) = post(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 400, "tools": tools,
        "messages": [{"role": "user", "content": content}]}), &[]).await;
    let messages = if status == 200 {
        let m: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
        assert_eq!(m["stop_reason"], "tool_use", "{m}");
        Ok(m["content"].as_array().unwrap().iter().filter(|b| b["type"] == "tool_use")
            .map(|b| (b["name"].as_str().unwrap().to_string(), b["input"].clone())).collect())
    } else {
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        assert_eq!(v["error"]["type"], "api_error", "{status} {text}");
        Err(status)
    };
    let tools: Vec<Value> = names.iter()
        .map(|n| json!({"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}))
        .collect();
    let m = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "tools": tools,
        "messages": [{"role": "user", "content": content}]})).await;
    assert_eq!(m["choices"][0]["finish_reason"], "tool_calls", "{m}");
    let chat = m["choices"][0]["message"]["tool_calls"].as_array().unwrap_or_else(|| panic!("{m}")).iter()
        .map(|c| (c["function"]["name"].as_str().unwrap().to_string(), c["function"]["arguments"].as_str().unwrap().to_string()))
        .collect();
    (messages, chat)
}

/// `calls_both` for a block whose every call can be read: its calls with their arguments, the same on both routes.
async fn readable_calls(r: &Rig, names: &[&str], block: &str) -> Vec<(String, Value)> {
    let (messages, chat) = calls_both(r, names, block).await;
    let messages = messages.unwrap_or_else(|status| panic!("/v1/messages answered {status}; chat sent {chat:?}"));
    let chat: Vec<(String, Value)> = chat.into_iter()
        .map(|(n, a)| { let v = serde_json::from_str(&a).unwrap_or_else(|e| panic!("chat arguments {a:?}: {e}")); (n, v) }).collect();
    assert_eq!(messages, chat, "both routes");
    messages
}

/// The events of a streamed /v1/messages reply to a tool-call block the model wrote.
async fn streamed_block(r: &Rig, names: &[&str], block: &str) -> Vec<(String, Value)> {
    let tools: Vec<Value> =
        names.iter().map(|n| json!({"name": n, "description": n, "input_schema": {"type": "object", "properties": {}}})).collect();
    events(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 400, "stream": true, "tools": tools,
        "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n{block}")}]})).await
}

/// A stream's tool_use blocks: (name, its input_json_delta pieces joined).
fn tool_inputs(ev: &[(String, Value)]) -> Vec<(String, String)> {
    let mut calls: Vec<(u64, String, String)> = Vec::new();
    for (n, d) in ev {
        if n == "content_block_start" && d["content_block"]["type"] == "tool_use" {
            calls.push((d["index"].as_u64().unwrap(), d["content_block"]["name"].as_str().unwrap().to_string(), String::new()));
        } else if n == "content_block_delta" && d["delta"]["type"] == "input_json_delta" {
            let i = d["index"].as_u64().unwrap();
            let call = calls.iter_mut().find(|c| c.0 == i).unwrap_or_else(|| panic!("a delta of no tool_use block: {ev:?}"));
            call.2.push_str(d["delta"]["partial_json"].as_str().unwrap());
        }
    }
    calls.into_iter().map(|(_, n, i)| (n, i)).collect()
}

/// A stream that an unreadable tool call ends: its last event is the error, and no message_delta or message_stop came (the reply is no reply a client
/// may take as finished).
fn ends_with_the_error(ev: &[(String, Value)]) -> bool {
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    names.last() == Some(&"error") && !names.iter().any(|n| *n == "message_delta" || *n == "message_stop")
}

/// A self-closing parameter is an empty value whatever whitespace comes before its "/>" or between "/" and ">", and the next
/// parameter keeps its own name, with a newline, a tab or two spaces too, never the next tag's value read as this one's
/// ({"path": "hello"}: valid arguments with "content" gone).
#[tokio::test]
async fn a_self_closing_parameter_takes_any_whitespace_before_its_end() {
    let r = rig("selfclosews", None, false).await;
    let block = |head: &str, end: &str| {
        format!("<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter {head}{end}\n\
                 <｜DSML｜parameter name=\"content\" string=\"true\">hello</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>")
    };
    let mut wrong = Vec::new();
    for end in ["\n/>", "  />", "\t/>", "/ >", " /\n>"] {
        let calls = readable_calls(&r, &["write"], &block("name=\"path\" string=\"true\"", end)).await;
        if calls != vec![("write".to_string(), json!({"path": "", "content": "hello"}))] {
            wrong.push(format!("{end:?}: {calls:?}"));
        }
    }
    let calls = readable_calls(&r, &["write"], &block("name=\"mode\" string=\"false\"", "\n/>")).await;
    if calls != vec![("write".to_string(), json!({"mode": null, "content": "hello"}))] {
        wrong.push(format!("string=false \"\\n/>\": {calls:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Two calls, call a's tag written as `tag`, call b whole.
fn two_calls(tag: &str) -> String {
    format!("<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"a\">\n{tag}\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"b\">\n\
             <｜DSML｜parameter name=\"q\" string=\"true\">v</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>")
}

/// A self-closing tag with a newline before its "/>", then a second call: two calls, each with its own arguments: the tag is
/// never read on past its own end, which would give call a call b's value, {"p": "v"}, and lose call b.
#[tokio::test]
async fn a_spelled_self_closing_tag_leaves_the_next_call_whole() {
    let r = rig("tagnext", None, false).await;
    assert_eq!(readable_calls(&r, &["a", "b"], &two_calls("<｜DSML｜parameter name=\"p\" string=\"true\"\n/>")).await,
        vec![("a".to_string(), json!({"p": ""})), ("b".to_string(), json!({"q": "v"}))]);
}

/// A parameter tag that cannot be read (a string flag neither true nor false; an attribute after it) ends its own call, as
/// arguments no JSON reader takes, and the call after it comes whole: whole /v1/messages answers the error and its stream ends
/// with the error event at call a; chat sends call a unreadable and call b whole (OpenAI: the client validates). The tag is
/// never read on past its own end, which would give call a call b's value, {"p": "v"}, valid arguments, and lose call b.
#[tokio::test]
async fn a_parameter_tag_that_cannot_be_read_ends_its_call_alone() {
    let r = rig("tagunread", None, false).await;
    let mut wrong = Vec::new();
    for tag in ["<｜DSML｜parameter name=\"p\" string=\"yes\"/>", "<｜DSML｜parameter name=\"p\" string=\"true\" default=\"\"/>"] {
        let (messages, chat) = calls_both(&r, &["a", "b"], &two_calls(tag)).await;
        let ev = streamed_block(&r, &["a", "b"], &two_calls(tag)).await;
        let streamed = tool_inputs(&ev);
        let whole_ok = messages == Err(500);
        let ends_alone = |calls: &[(String, String)]| {
            calls.len() == 2 && calls[0].0 == "a" && calls[1].0 == "b" && serde_json::from_str::<Value>(&calls[0].1).is_err()
                && serde_json::from_str::<Value>(&calls[1].1).ok() == Some(json!({"q": "v"}))
        };
        let stream_stops_at_a = streamed.len() == 1 && streamed[0].0 == "a" && serde_json::from_str::<Value>(&streamed[0].1).is_err()
            && ends_with_the_error(&ev);
        if !(whole_ok && ends_alone(&chat) && stream_stops_at_a) {
            wrong.push(format!("{tag}: messages {messages:?}; chat {chat:?}; streamed {streamed:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same tag as the last of the reply, streamed: the input is closed and still does not parse, and the stream ends with the
/// error event, no message_delta, no message_stop; never `{"p": ` left unclosed, which the Anthropic SDK's partial reader takes
/// for {}, a call it would run.
#[tokio::test]
async fn a_last_tag_that_cannot_be_read_streams_closed_and_unreadable() {
    let r = rig("tagunreadlast", None, false).await;
    let last = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"a\">\n<｜DSML｜parameter name=\"p\" string=\"yes\"/>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let ev = streamed_block(&r, &["a"], last).await;
    let streamed = tool_inputs(&ev);
    assert_eq!(streamed.len(), 1, "{streamed:?}");
    let input = &streamed[0].1;
    assert!(input.ends_with('}') && serde_json::from_str::<Value>(input).is_err(), "closed and unreadable: {input:?}");
    assert!(ends_with_the_error(&ev), "{ev:?}");
}

/// A stream that recipe cannot read (an unreadable call) is ended by the front: its end line names the front, never the client, which
/// is still there and gets the error event (not "the client went away").
#[tokio::test]
async fn an_unreadable_call_ends_the_stream_by_the_front() {
    // the engine's DONE arrives with the last chunk at once (no delay): the end must still be the front's, recorded after recipe's verdict
    let r = rig("unreadend", None, false).await;
    let last = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"a\">\n<｜DSML｜parameter name=\"p\" string=\"yes\"/>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let read = || -> [u64; 4] { std::array::from_fn(|i| r.app.ends[i].load(std::sync::atomic::Ordering::Relaxed)) };
    let before = read();
    let ev = streamed_block(&r, &["a"], last).await;
    assert!(ends_with_the_error(&ev), "{ev:?}");
    let mut now = read();
    for _ in 0..100 {
        if now != before {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        now = read();
    }
    assert_eq!(now[Ender::Front as usize] - before[Ender::Front as usize], 1, "the front ended it: {before:?} -> {now:?}");
    assert_eq!(now[Ender::Client as usize], before[Ender::Client as usize], "red: not the client, which got the error: {before:?} -> {now:?}");
}

/// A whole (not streamed) /v1/messages reply with an unreadable call is answered 500 by the front: its end line names the front, not the
/// engine, though the engine's DONE came first.
#[tokio::test]
async fn an_unreadable_call_in_a_whole_reply_is_ended_by_the_front() {
    let r = rig("unreadwhole", None, false).await;
    let last = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"a\">\n<｜DSML｜parameter name=\"p\" string=\"yes\"/>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let read = || -> [u64; 4] { std::array::from_fn(|i| r.app.ends[i].load(std::sync::atomic::Ordering::Relaxed)) };
    let before = read();
    let (messages, _) = calls_both(&r, &["a"], last).await;
    assert_eq!(messages, Err(500), "the whole reply is the protocol's error");
    let now = read();  // the whole reply's end is recorded before it is answered: no wait
    assert_eq!(now[Ender::Front as usize], before[Ender::Front as usize] + 1, "red: the front ended the whole reply, once: {before:?} -> {now:?}");
    assert_eq!(now[Ender::Client as usize], before[Ender::Client as usize], "no client went away: {before:?} -> {now:?}");
}

/// A value written as an attribute (`<｜DSML｜parameter data="[1,2,3]" string="false" />`, the form deepseek-recipe issue #61
/// captured from V4; the reference encoder writes `name="data"` and the value inside the tag) cannot be read: the call comes as
/// arguments no JSON reader takes, never {} or a call without that argument, which a client would run.
#[tokio::test]
async fn a_value_written_as_an_attribute_is_unreadable() {
    let r = rig("attrvalue", None, false).await;
    let tag = "<｜DSML｜parameter data=\"[1,2,3]\" string=\"false\" />";
    let mut wrong = Vec::new();
    for params in [tag.to_string(), format!("<｜DSML｜parameter name=\"n\" string=\"false\">1</｜DSML｜parameter>\n{tag}")] {
        let block = format!("<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"capture_data\">\n{params}\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>");
        let (messages, chat) = calls_both(&r, &["capture_data"], &block).await;
        if !(messages == Err(500) && chat.len() == 1 && serde_json::from_str::<Value>(&chat[0].1).is_err()) {
            wrong.push(format!("{params}: messages {messages:?}; chat {chat:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// An empty value of a parameter that is not a string is null, as a self-closing one is, never `"x": ` with no value, which
/// would leave the call unreadable with every argument of it.
#[tokio::test]
async fn an_empty_value_that_is_not_a_string_is_null() {
    let r = rig("emptyraw", None, false).await;
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"x\" string=\"false\"></｜DSML｜parameter>\n\
                 <｜DSML｜parameter name=\"y\" string=\"true\">v</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    assert_eq!(readable_calls(&r, &["write"], block).await, vec![("write".to_string(), json!({"x": null, "y": "v"}))]);
}

/// A parameter name is read up to its closing quote (deepseek-recipe PR #3): a space in it is kept, and a '>' with it. The name
/// ended at the first space, so `name="start date"` became the key `"start` and the call could not be read.
#[tokio::test]
async fn a_parameter_name_keeps_its_spaces() {
    let r = rig("namespace", None, false).await;
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"book\">\n\
                 <｜DSML｜parameter name=\"start date\" string=\"true\">2026-10-22</｜DSML｜parameter>\n\
                 <｜DSML｜parameter name=\"a>b\" string=\"false\">1</｜DSML｜parameter>\n\
                 <｜DSML｜parameter name=\"party size\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    assert_eq!(readable_calls(&r, &["book"], block).await,
        vec![("book".to_string(), json!({"start date": "2026-10-22", "a>b": 1, "party size": 2}))]);
}

/// A parameter name holding a quote or a backslash is the tool's own key on both routes, as DeepSeek's reference reads it (the
/// name runs up to `" string="`, the key written `to_json(key)`): a tool whose schema has `a"b` or `C:\temp` gets them back.
/// Never a name cut at its first quote (`{"a": "v", ...}`, the tool run without its `a"b` argument), and never `C:\temp` written
/// into the JSON key unescaped (the key `C:<TAB>emp`).
#[tokio::test]
async fn a_parameter_name_with_a_quote_or_a_backslash_is_the_tools_key() {
    let r = rig("namequote", None, false).await;
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n\
                 <｜DSML｜parameter name=\"a\"b\" string=\"true\">v</｜DSML｜parameter>\n\
                 <｜DSML｜parameter name=\"C:\\temp\" string=\"true\">w</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    assert_eq!(readable_calls(&r, &["f"], block).await, vec![("f".to_string(), json!({"a\"b": "v", "C:\\temp": "w"}))]);
}

/// A closing tag inside an `invoke` that is not the invoke's closer (a `</｜DSML｜parameter>` after a self-closing parameter) is
/// an unreadable call, as DeepSeek's reference raises "Parameter format error": whole /v1/messages answers 500 api_error, chat
/// sends arguments that do not parse, ending in the unreadable marker; never `{"a": ""}`, valid arguments with b dropped.
#[tokio::test]
async fn a_stray_closer_inside_an_invoke_is_an_unreadable_call() {
    let r = rig("strayclose", None, false).await;
    let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n<｜DSML｜parameter name=\"a\" string=\"true\"/></｜DSML｜parameter>\n\
                 <｜DSML｜parameter name=\"b\" string=\"true\">x</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let (messages, chat) = calls_both(&r, &["f"], block).await;
    let chat_unreadable = chat.len() == 1 && chat[0].0 == "f" && chat[0].1.ends_with("!}") && serde_json::from_str::<Value>(&chat[0].1).is_err();
    assert!(messages == Err(500) && chat_unreadable, "messages {messages:?}; chat {chat:?}");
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

fn chat_tool() -> Value {
    json!([{"type": "function", "function": {"name": "write", "description": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}])
}

/// The chat route reads the reply as recipe does, as ids: a reply quoting a tool-call block stays text, the rest of it whole. Our
/// chat parser read text, so the quoted block became a call.
#[tokio::test]
async fn chat_a_spelled_block_stays_text() {
    let r = rig("chatspelled", None, false).await;
    let m = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "tools": chat_tool(),
        "messages": [{"role": "user", "content": "MOCK_SPELLED"}]})).await;
    let msg = &m["choices"][0]["message"];
    assert!(msg["content"].as_str().unwrap_or("").contains("And the answer goes on after it."), "{m}");
    assert!(msg["tool_calls"].as_array().is_none_or(|a| a.is_empty()), "no tool call: {m}");
    assert_eq!(m["choices"][0]["finish_reason"], "stop", "{m}");
}

/// A stop string on the chat route ends the answer where it starts, finish_reason stop (OpenAI reports no stop string); one that
/// comes in the reasoning leaves the answer. Whole here; streamed in chat_endings_streamed_and_whole.
#[tokio::test]
async fn chat_stop_strings() {
    let r = rig("chatstop", None, false).await;
    let body = json!({"model": "m", "max_tokens": 400, "stop": ["STOP"], "messages": [{"role": "user", "content": "MOCK_RAW hello world STOP more"}]});
    let m = whole(r.addr, "/v1/chat/completions", &body).await;
    assert_eq!((m["choices"][0]["message"]["content"].as_str(), m["choices"][0]["finish_reason"].as_str()), (Some("hello world "), Some("stop")), "{m}");
    let m = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "stop": ["characters"],
        "messages": [{"role": "user", "content": "MOCK_RAW Hello"}]})).await;
    assert_eq!(m["choices"][0]["message"]["content"], "Hello", "a stop in the reasoning leaves the answer: {m}");
}

/// Usage on the chat route is the engine's: a turn the engine forgot reports cached 0 (OpenAI's cached_tokens and DeepSeek's
/// prompt_cache_hit_tokens), not the planned hit.
#[tokio::test]
async fn chat_usage_is_the_engines() {
    let r = rig("chatusage", None, false).await;
    let q1 = "Tell me about the build and the tests of this project, please, in a few words";
    let m1 = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": q1}]})).await;
    let answer = m1["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
    tokio::time::sleep(Duration::from_millis(200)).await;
    engine_forgets(&r);
    let m = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 200, "messages": [
        {"role": "user", "content": q1}, {"role": "assistant", "content": answer}, {"role": "user", "content": "and the second question"}]})).await;
    let u = &m["usage"];
    assert_eq!((u["prompt_tokens_details"]["cached_tokens"].as_u64(), u["prompt_cache_hit_tokens"].as_u64()), (Some(0), Some(0)), "{m}");
    assert_eq!(u["prompt_cache_miss_tokens"].as_u64(), u["prompt_tokens"].as_u64(), "{m}");
    assert_eq!(u["total_tokens"].as_u64(), Some(u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap()), "{m}");
    // the next turn finds the engine's prefix: hit = cached > 0, miss = prompt - hit; whole, streamed with and without include_usage
    let answer2 = m["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
    let next = |n: usize| json!({"model": "m", "max_tokens": 200, "messages": [
        {"role": "user", "content": q1}, {"role": "assistant", "content": answer.clone()}, {"role": "user", "content": "and the second question"},
        {"role": "assistant", "content": answer2.clone()}, {"role": "user", "content": format!("and question number {n}")}]});
    tokio::time::sleep(Duration::from_millis(200)).await;
    let w = whole(r.addr, "/v1/chat/completions", &next(3)).await;
    let mut seen = vec![w["usage"].clone()];
    for opts in [json!({"include_usage": true}), Value::Null] {
        let mut b = next(3);
        b["stream"] = json!(true);
        if !opts.is_null() {
            b["stream_options"] = opts;
        }
        let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
        assert_eq!(status, 200, "{text}");
        let us: Vec<Value> = text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok()).filter(|v| v["usage"].is_object()).map(|v| v["usage"].clone()).collect();
        assert_eq!(us.len(), 1, "usage once, on the last chunk: {text}");
        seen.push(us[0].clone());
    }
    for u in &seen {
        let (prompt, hit) = (u["prompt_tokens"].as_u64().unwrap(), u["prompt_cache_hit_tokens"].as_u64().unwrap());
        assert!(hit > 0, "{u}");
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(hit), "{u}");
        assert_eq!(u["prompt_cache_miss_tokens"].as_u64(), Some(prompt - hit), "{u}");
        assert_eq!(u["completion_tokens"].as_u64(), seen[0]["completion_tokens"].as_u64(), "{u}");
    }
}

/// Chat: every thinking switch clients send keeps its meaning on recipe's route (the chat route's rule): OpenRouter's
/// `reasoning: {enabled: false}`, chat_template_kwargs' `enable_thinking` / `thinking`, a plain boolean, and any off-switch or
/// effort `none` winning over an on-switch; an effort in any of its spellings switches thinking on.
#[tokio::test]
async fn chat_thinking_switches_are_kept() {
    let r = rig("chatthink", None, false).await;
    let ask = |extra: Value| {
        let mut b = json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "hello"}]});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    let thinks = |m: &Value| m["choices"][0]["message"]["reasoning_content"].as_str().is_some_and(|s| !s.is_empty());
    for off in [json!({"reasoning": {"enabled": false}}), json!({"chat_template_kwargs": {"enable_thinking": false}}), json!({"chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": false}), json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}), json!({"thinking": true, "reasoning": {"enabled": false}})] {
        let m = whole(r.addr, "/v1/chat/completions", &ask(off.clone())).await;
        assert!(!thinks(&m), "{off}: {m}");
    }
    for on in [json!({"thinking": true}), json!({"reasoning_effort": " High "}), json!({"reasoning": {"effort": "max"}}), json!({"reasoning_effort": 40}),
               json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "ultra"}})] {
        let m = whole(r.addr, "/v1/chat/completions", &ask(on.clone())).await;
        assert!(thinks(&m), "{on}: {m}");
    }
    // a forced tool choice in thinking mode (the served default) is DeepSeek's 400; with thinking off it is served
    let tools = json!([{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
                       {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]);
    let (status, text) = post(r.addr, "/v1/chat/completions", &ask(json!({"tools": tools, "tool_choice": "required"})), &[]).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("tool_choice"), "{text}");
    let (status, text) = post(r.addr, "/v1/chat/completions", &ask(json!({"tools": tools, "tool_choice": "required", "thinking": {"type": "disabled"}})), &[]).await;
    assert_eq!(status, 200, "{text}");
    // OpenAI's allowed_tools in mode auto forces nothing: the request thinks as the default says
    let m = whole(r.addr, "/v1/chat/completions", &ask(json!({"tools": tools,
        "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "write"}}]}}}))).await;
    assert!(thinks(&m), "{m}");
}

/// `json_object` with messages that never say "json" is DeepSeek's (and OpenAI's) 400 for every client but claude-mem (named in
/// `user`), whose response_format is taken out.
#[tokio::test]
async fn chat_json_object_without_json_is_refused_but_for_the_observer() {
    let r = rig("chatjson", None, false).await;
    let ask = |user: Option<&str>| {
        let mut b = json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hello"}],
            "response_format": {"type": "json_object"}});
        if let Some(u) = user {
            b["user"] = json!(u);
        }
        b
    };
    let (status, text) = post(r.addr, "/v1/chat/completions", &ask(Some("claude-mem")), &[]).await;
    assert_eq!(status, 200, "{text}");
    for user in [None, Some("Kilo Code")] {
        let (status, text) = post(r.addr, "/v1/chat/completions", &ask(user), &[]).await;
        assert_eq!(status, 400, "{user:?}: {text}");
        assert!(text.contains("json"), "{text}");
    }
    // messages that say JSON: DeepSeek's JSON handling for any client
    let mut b = ask(Some("Kilo Code"));
    b["messages"] = json!([{"role": "user", "content": "Answer in JSON: hello"}]);
    let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
    assert_eq!(status, 200, "{text}");
}

/// Chat: the engine failing part way through a streamed reply ends the stream as the chat route does: no finish chunk, a
/// data-only error chunk (OpenAI's stream has no event names), then `[DONE]`; with include_usage too (every chunk carries a usage
/// field, null until the last).
#[tokio::test]
async fn chat_an_engine_failure_mid_stream_ends_with_the_error_then_done() {
    let r = rig("chatfail", None, false).await;
    for opts in [json!(null), json!({"include_usage": true})] {
        let mut b = json!({"model": "m", "max_tokens": 400, "stream": true, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "MOCK_FAIL_AFTER 10"}]});
        if !opts.is_null() {
            b["stream_options"] = opts.clone();
        }
        let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
        assert_eq!(status, 200, "{text}");
        assert!(!text.contains("event: "), "{text}");
        let data: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(data.last(), Some(&"[DONE]"), "{opts}: {text}");
        let err: Value = serde_json::from_str(data[data.len() - 2]).unwrap_or_else(|e| panic!("{e}: {text}"));
        assert!(err["error"]["message"].is_string(), "{text}");
        let content: String = data.iter().filter(|d| **d != "[DONE]").filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string)).collect();
        assert!(content.len() >= 5, "the ids before the failure reached the client: {content:?} {text}");
        if !opts.is_null() {
            // include_usage: every chunk carries usage, null; no usage came, the reply having failed
            assert!(data.iter().filter(|d| **d != "[DONE]").filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter(|v| v.get("choices").is_some()).all(|v| v["usage"].is_null()), "{text}");
        }
        assert!(!data.iter().any(|d| d.contains("\"finish_reason\":\"")), "no finish before the error: {text}");
    }
}

/// Chat's endings, each streamed and whole: the stream's pieces add up to the whole reply (content, reasoning, calls and their
/// arguments, finish), and the whole set equals its golden.
#[tokio::test]
async fn chat_endings_streamed_and_whole() {
    // the served settings: the loop guard on (main.rs), Loop Repair off (a reply loop in the answer is never repaired)
    let r = rig_with("chatends", None, false, |c| c.loop_guard = Some(Default::default())).await;
    let tools = json!([{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}]);
    let rows: Vec<(&str, Value)> = vec![
        ("eos, no thinking", json!({"thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hello"}]})),
        ("eos, thinking", json!({"thinking": {"type": "enabled"}, "messages": [{"role": "user", "content": "hello"}]})),
        ("a call", json!({"thinking": {"type": "disabled"}, "tools": tools, "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\", \"content\": \"hi\"}"}]})),
        ("a call, thinking", json!({"thinking": {"type": "enabled"}, "tools": tools, "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"t.txt\"}"}]})),
        ("two calls", json!({"thinking": {"type": "disabled"}, "tools": tools, "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a\"} MOCK_TOOL write {\"path\": \"b\"}"}]})),
        ("limit in the reasoning", json!({"thinking": {"type": "enabled"}, "max_tokens": 4, "messages": [{"role": "user", "content": "hello"}]})),
        ("limit in the answer", json!({"thinking": {"type": "disabled"}, "max_tokens": 12, "messages": [{"role": "user", "content": "MOCK_LONG 200"}]})),
        ("limit in a call", json!({"thinking": {"type": "disabled"}, "max_tokens": 30, "tools": tools, "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\", \"content\": \"one two three four five six seven eight nine ten eleven twelve\"}"}]})),
        ("stop string", json!({"thinking": {"type": "disabled"}, "stop": ["STOPHERE"], "messages": [{"role": "user", "content": "MOCK_RAW hello world STOPHERE more"}]})),
        ("loop in the answer", json!({"thinking": {"type": "disabled"}, "max_tokens": 2000, "messages": [{"role": "user", "content": "MOCK_LOOP"}]})),
        ("a quoted call block", json!({"thinking": {"type": "disabled"}, "tools": tools, "messages": [{"role": "user", "content": "MOCK_SPELLED"}]})),
    ];
    let mut got = Vec::new();
    for (name, body) in &rows {
        let mut b = body.clone();
        b["model"] = json!("m");
        if b.get("max_tokens").is_none() {
            b["max_tokens"] = json!(400);
        }
        let w = whole(r.addr, "/v1/chat/completions", &b).await;
        let c = &w["choices"][0];
        let m = &c["message"];
        let calls: Vec<Value> = m["tool_calls"].as_array().into_iter().flatten().map(|t| json!([t["function"]["name"], t["function"]["arguments"]])).collect();
        let row = json!({"row": name, "finish": c["finish_reason"], "content": m["content"], "reasoning": m["reasoning_content"], "calls": calls,
            "completion": w["usage"]["completion_tokens"]});
        b["stream"] = json!(true);
        b["stream_options"] = json!({"include_usage": true});
        let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
        assert_eq!(status, 200, "{name}: {text}");
        assert_eq!(text.lines().filter_map(|l| l.strip_prefix("data: ")).last(), Some("[DONE]"), "{name}: the stream ends with [DONE]: {text}");
        let (mut content, mut reasoning, mut finish, mut usage) = (String::new(), String::new(), Value::Null, Value::Null);
        let mut scalls: Vec<(String, String)> = Vec::new();
        for d in text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]") {
            let v: Value = serde_json::from_str(d).unwrap_or_else(|e| panic!("{name}: {e}: {d}"));
            if v["usage"].is_object() {
                usage = v["usage"]["completion_tokens"].clone();
            }
            for ch in v["choices"].as_array().into_iter().flatten() {
                let d = &ch["delta"];
                content += d["content"].as_str().unwrap_or("");
                reasoning += d["reasoning_content"].as_str().unwrap_or("");
                for t in d["tool_calls"].as_array().into_iter().flatten() {
                    let i = t["index"].as_u64().unwrap_or(0) as usize;
                    if scalls.len() <= i {
                        scalls.resize(i + 1, (String::new(), String::new()));
                    }
                    scalls[i].0 += t["function"]["name"].as_str().unwrap_or("");
                    scalls[i].1 += t["function"]["arguments"].as_str().unwrap_or("");
                }
                if !ch["finish_reason"].is_null() {
                    finish = ch["finish_reason"].clone();
                }
            }
        }
        assert_eq!(finish, row["finish"], "{name}: streamed and whole end alike: {text}");
        assert_eq!(content, row["content"].as_str().unwrap_or(""), "{name}: {text}");
        assert_eq!(reasoning, row["reasoning"].as_str().unwrap_or(""), "{name}: {text}");
        assert_eq!(scalls.iter().map(|(n, a)| json!([n, a])).collect::<Vec<_>>(), calls, "{name}: {text}");
        assert_eq!(usage, row["completion"], "{name}: {text}");
        got.push(row);
    }
    let actual = serde_json::to_string_pretty(&Value::Array(got)).unwrap();
    let golden = include_str!("server_chat_endings_golden.json");
    assert_eq!(actual.trim(), golden.trim(), "the answers now:\n{actual}");
}

/// DeepSeek's prefix continuation with content (its guide's example: the assistant's reply begun with a code fence, a stop at the
/// closing fence): the reply is the answer from its first id, so the stop string ends it there, no reasoning is counted, and the
/// loop guard's repair (for reasoning) never runs on it. With thinking on and off, streamed and whole. The reply's start comes from
/// recipe's parsing stage, never guessed from the prompt's last characters.
#[tokio::test]
async fn chat_a_continued_answer_is_the_answer() {
    let r = rig("chatprefix", None, false).await;
    for thinking in ["enabled", "disabled"] {
        let b = json!({"model": "m", "max_tokens": 400, "thinking": {"type": thinking}, "stop": ["```"], "messages": [
            {"role": "user", "content": "MOCK_RAW def f():\n    pass\n```\nThis explains the code."},
            {"role": "assistant", "content": "```python\n", "prefix": true}]});
        let w = whole(r.addr, "/v1/chat/completions", &b).await;
        let m = &w["choices"][0]["message"];
        assert_eq!((w["choices"][0]["finish_reason"].as_str(), m["content"].as_str()), (Some("stop"), Some("def f():\n    pass\n")), "{thinking}: {w}");
        assert!(m["reasoning_content"].as_str().unwrap_or("").is_empty(), "{thinking}: {w}");
        assert_eq!(w["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0), 0, "{thinking}: {w}");
        let mut s = b.clone();
        s["stream"] = json!(true);
        let (status, text) = post(r.addr, "/v1/chat/completions", &s, &[]).await;
        assert_eq!(status, 200, "{text}");
        let content: String = text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string)).collect();
        assert_eq!(content, "def f():\n    pass\n", "{thinking}: {text}");
    }
}

/// The limit fields: OpenAI's max_completion_tokens over the deprecated max_tokens when both come; a limit above the server's cap
/// is the cap, also given as a float.
#[tokio::test]
async fn chat_limits_as_the_chat_route_read_them() {
    let r = rig("chatlimits", None, false).await;
    let ask = |extra: Value| {
        let mut b = json!({"model": "m", "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "MOCK_LONG 300"}]});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    let w = whole(r.addr, "/v1/chat/completions", &ask(json!({"max_tokens": 5, "max_completion_tokens": 40}))).await;
    assert_eq!(w["usage"]["completion_tokens"].as_u64(), Some(40), "{w}");
    for big in [json!(2_000_000), json!(1e10), json!(4096.0)] {
        let (status, text) = post(r.addr, "/v1/chat/completions", &ask(json!({"max_tokens": big})), &[]).await;
        assert_eq!(status, 200, "{big}: {text}");
    }
}

/// Sampling fields as the chat route took them: a negative seed is an int64's bits, top_k must be a number.
#[tokio::test]
async fn chat_sampling_fields_as_before() {
    let r = rig("chatsampling", None, false).await;
    let ask = |extra: Value| {
        let mut b = json!({"model": "m", "max_tokens": 20, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hello"}]});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    for ok in [json!({"seed": -1}), json!({"top_k": 40}), json!({"top_k": null})] {
        let (status, text) = post(r.addr, "/v1/chat/completions", &ask(ok.clone()), &[]).await;
        assert_eq!(status, 200, "{ok}: {text}");
    }
    let (status, text) = post(r.addr, "/v1/chat/completions", &ask(json!({"top_k": "40"})), &[]).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("top_k must be a number"), "{text}");
}

/// Legacy `functions` with `function_call: "none"`: the client wants no call, so a reply that would call gives none.
#[tokio::test]
async fn chat_legacy_function_call_none_calls_nothing() {
    let r = rig("chatfncall", None, false).await;
    let b = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "disabled"},
        "functions": [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}], "function_call": "none",
        "messages": [{"role": "user", "content": "MOCK_TOOL write {\"path\": \"a\"}"}]});
    let w = whole(r.addr, "/v1/chat/completions", &b).await;
    assert!(w["choices"][0]["message"]["tool_calls"].as_array().is_none_or(Vec::is_empty), "{w}");
    assert_ne!(w["choices"][0]["finish_reason"], "tool_calls", "{w}");
}

/// close_reasoning with nothing reasoned yet (Loop Repair's probe): the reply is the answer.
#[tokio::test]
async fn chat_close_reasoning_with_no_reasoning_yet() {
    let r = rig("chatclose0", None, false).await;
    let b = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "enabled"}, "messages": [
        {"role": "user", "content": "MOCK_RAW Hello there."},
        {"role": "assistant", "content": "", "reasoning_content": "", "prefix": true, "close_reasoning": true}]});
    let w = whole(r.addr, "/v1/chat/completions", &b).await;
    assert_eq!(w["choices"][0]["message"]["content"].as_str(), Some("Hello there."), "{w}");
}

/// close_reasoning closes a continued reasoning only: with content, or in chat mode, there is no reasoning to close, and the request
/// is refused (400) rather than answered some other way.
#[tokio::test]
async fn chat_close_reasoning_without_a_reasoning_is_refused() {
    let r = rig("chatclosebad", None, false).await;
    for (thinking, content) in [("enabled", "Restarting."), ("disabled", "")] {
        let b = json!({"model": "m", "max_tokens": 200, "thinking": {"type": thinking}, "messages": [
            {"role": "user", "content": "MOCK_RAW Hello there."},
            {"role": "assistant", "content": content, "reasoning_content": "I checked it.", "prefix": true, "close_reasoning": true}]});
        let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
        assert_eq!(status, 400, "{thinking} {content:?}: {text}");
        assert!(text.contains("close_reasoning closes a continued reasoning"), "{thinking} {content:?}: {text}");
    }
}

/// Under a server that does not think by default, an effort inside chat_template_kwargs alone says how much, not whether: the
/// request is answered without thinking, as the chat route answered it.
#[tokio::test]
async fn chat_a_template_effort_alone_does_not_switch_thinking_on() {
    let r = rig_with("chatnothink", None, false, |c| c.default_thinking = false).await;
    let m = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"reasoning_effort": "high"}})).await;
    assert!(m["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or("").is_empty(), "{m}");
    let m = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "high"})).await;
    assert!(!m["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or("").is_empty(), "a top-level effort switches it on: {m}");
}

/// The effort a chat request names reaches the prompt as recipe renders it: the low name and a budget near it render low's line,
/// max and ultra render max's, high, xhigh and a budget near 75 render what a silent request renders (the served default).
#[tokio::test]
async fn chat_effort_reaches_the_prompt() {
    let r = rig("chateffort", None, true).await;
    let dir = r.dumps.clone().unwrap();
    // the newest dump is the request just answered (a request sent again whole takes a new number)
    let line = |_: u64| -> String {
        let last = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
            .filter(|p| p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_digit())))
            .max().unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(last).unwrap()).unwrap();
        let p = v["prompt"].as_str().unwrap();
        p.split("Reasoning Effort: ").nth(1).map_or("(none)".to_string(), |t| t.chars().take_while(char::is_ascii_digit).collect())
    };
    let cases = [json!(null), json!("low"), json!(40), json!("max"), json!("ultra"), json!("high"), json!("xhigh"), json!(75), json!("medium")];
    let mut lines = Vec::new();
    for (i, e) in cases.iter().enumerate() {
        let mut b = json!({"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": "hello"}]});
        if !e.is_null() {
            b["reasoning_effort"] = e.clone();
        }
        whole(r.addr, "/v1/chat/completions", &b).await;
        lines.push(line(i as u64 + 1));
    }
    let (silent, low, n40, max, ultra, high, xhigh, n75, medium) =
        (&lines[0], &lines[1], &lines[2], &lines[3], &lines[4], &lines[5], &lines[6], &lines[7], &lines[8]);
    assert_eq!(low, n40, "{lines:?}");
    assert_eq!(max, ultra, "{lines:?}");
    assert_ne!(low, max, "{lines:?}");
    for same in [high, xhigh, n75, medium] {
        assert_eq!(same, silent, "{lines:?}");
    }
    assert_eq!((low.as_str(), silent.as_str(), max.as_str()), ("50", "75", "100"), "{lines:?}");
}

/// The request shapes OpenAI's and DeepSeek's APIs refuse are a 400 on the chat route too, each with a message that names
/// its rule (recipe's own words, OpenAI's where recipe copies them).
#[tokio::test]
async fn chat_refuses_what_the_official_apis_refuse() {
    let r = rig("chatrefuse", None, false).await;
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}});
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "write", "arguments": "{}"}});
    let user = json!({"role": "user", "content": "hello"});
    let cases: Vec<(&str, &str, Value)> = vec![
        ("duplicate tool names", "Tool names must be unique", json!({"tools": [tool("write"), tool("write")], "messages": [user]})),
        ("a tool name outside the pattern", "does not match pattern", json!({"tools": [tool("bad name!")], "messages": [user]})),
        ("an unknown named tool", "no function named 'nope'", json!({"thinking": {"type": "disabled"}, "tools": [tool("write")],
            "tool_choice": {"type": "function", "function": {"name": "nope"}}, "messages": [user]})),
        ("prefix with tools", "should not be used with prefix", json!({"tools": [tool("write")], "messages": [user, {"role": "assistant", "content": "Sure", "prefix": true}]})),
        ("an orphan tool result", "must be a response to a preceding message with 'tool_calls'", json!({"messages": [user, {"role": "tool", "tool_call_id": "call_x", "content": "done"}]})),
        ("a call without its result", "must be followed by tool messages", json!({"tools": [tool("write")], "messages": [user,
            {"role": "assistant", "content": "", "tool_calls": [call("call_1")]}, {"role": "user", "content": "go on"}]})),
        ("duplicate call ids", "Duplicate value for 'tool_call_id'", json!({"tools": [tool("write")], "messages": [user,
            {"role": "assistant", "content": "", "tool_calls": [call("call_1"), call("call_1")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a"}, {"role": "tool", "tool_call_id": "call_1", "content": "b"}]})),
        ("a non-image file", "unsupported file", json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "read"},
            {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}}]}]})),
        ("a non-image file, flat", "unsupported file", json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "read"},
            {"type": "file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}]}]})),
        ("audio output", "audio output is not supported", json!({"modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "wav"}, "messages": [user]})),
    ];
    let mut wrong = Vec::new();
    for (name, rule, extra) in cases {
        let mut b = extra.clone();
        b["model"] = json!("m");
        b["max_tokens"] = json!(50);
        let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
        let msg = serde_json::from_str::<Value>(text.split("\r\n\r\n").last().unwrap_or("")).ok()
            .and_then(|v| v["error"]["message"].as_str().map(str::to_string)).unwrap_or_default();
        if status != 400 || !msg.contains(rule) {
            wrong.push(format!("{name}: {status} {msg:?} (wants {rule:?}) {}", &text[..text.len().min(300)]));
        }
    }
    assert!(wrong.is_empty(), "not refused with the message naming its rule:\n{}", wrong.join("\n"));
}

/// Structured output as the OpenAI SDKs send it (`.parse()` with a pydantic model: json_schema, strict, an enum, a nullable list, a
/// nested model by $ref): recipe takes the schema (DeepSeek's JSON handling) and the reply is the JSON the model wrote.
#[tokio::test]
async fn chat_json_schema_as_the_sdks_send_it() {
    let r = rig("chatschema", None, false).await;
    let schema = json!({"type": "object", "additionalProperties": false, "required": ["colour", "sizes", "owner"], "properties": {
        "colour": {"type": "string", "enum": ["red", "blue"]},
        "sizes": {"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}]},
        "owner": {"$ref": "#/$defs/Owner"}},
        "$defs": {"Owner": {"type": "object", "additionalProperties": false, "required": ["name"], "properties": {"name": {"type": "string"}}}}});
    let reply = r#"{"colour": "red", "sizes": [1, 2], "owner": {"name": "Ann"}}"#;
    let b = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "disabled"},
        "response_format": {"type": "json_schema", "json_schema": {"name": "Thing", "strict": true, "schema": schema}},
        "messages": [{"role": "user", "content": format!("MOCK_RAW {reply}")}]});
    let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let content: Value = serde_json::from_str(v["choices"][0]["message"]["content"].as_str().unwrap_or("")).unwrap_or_else(|e| panic!("{e}: {text}"));
    assert_eq!(content["owner"]["name"], "Ann", "{text}");
}

/// A required tool choice (thinking off): the prompt opens the tool-call block and the reply starts at its first `<｜DSML｜ invoke`,
/// which opens the call markup as any `<` + the model's DSML token does, so a stop string inside the call's value does not cut it
/// (stops act on answer text, recipe's rule).
#[tokio::test]
async fn chat_a_forced_call_is_markup_from_its_first_id() {
    let r = rig("chatforced", None, false).await;
    let tools = json!([{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]);
    let body = "\n<\u{ff5c}DSML\u{ff5c} invoke name=\"write\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"path\" string=\"true\">a STOP b</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c} invoke>\n</\u{ff5c}DSML\u{ff5c} calls>";
    let b = json!({"model": "m", "max_tokens": 300, "thinking": {"type": "disabled"}, "tools": tools, "tool_choice": "required", "stop": ["STOP"],
        "messages": [{"role": "user", "content": format!("MOCK_RAW {body}")}]});
    let w = whole(r.addr, "/v1/chat/completions", &b).await;
    let c = &w["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls", "{w}");
    assert_eq!(c["message"]["tool_calls"][0]["function"]["arguments"].as_str(), Some("{\"path\": \"a STOP b\"}"), "{w}");
}

/// A temperature outside DeepSeek's range, 0 to 2, is refused with recipe's 400 on every route, thinking on or off: the check comes
/// before thinking mode sets the temperature (deepseek-recipe validation.rs), so an ignored value must still be a valid one.
#[tokio::test]
async fn a_temperature_outside_deepseeks_range_is_refused() {
    for route in SAMPLING_ROUTES {
        let r = rig(&format!("temp3-{route}"), None, false).await;
        for thinking in [false, true] {
            let (path, b) = sampling_ask(route, thinking, &json!({"temperature": 3}));
            let (status, text) = post(r.addr, path, &b, &[]).await;
            assert_eq!(status, 400, "{route} thinking {thinking}: {text}");
            assert!(text.contains("the valid range of temperature is [0, 2]"), "{route}: {text}");
        }
    }
}

/// A history `reasoning` that is not a string is not taken as reasoning_content (the chat route used only a string).
#[tokio::test]
async fn chat_a_history_reasoning_that_is_not_text_is_left_out() {
    let r = rig("chatreasonobj", None, false).await;
    let (status, text) = post(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 20, "thinking": {"type": "disabled"}, "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok", "reasoning": {"text": "step 1"}}, {"role": "user", "content": "hello"}]}), &[]).await;
    assert_eq!(status, 200, "{text}");
}

/// The dump keeps the chat body as the client sent it, the fields the pass takes out included.
#[tokio::test]
async fn chat_the_dump_is_the_body_as_received() {
    let r = rig("chatdump", None, true).await;
    let b = json!({"model": "m", "max_tokens": 20, "seed": -1, "top_k": 5, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hello"}]});
    let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
    assert_eq!(status, 200, "{text}");
    let dir = r.dumps.clone().unwrap();
    let last = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_digit())))
        .max().unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(last).unwrap()).unwrap();
    assert_eq!((v["request"]["seed"].as_i64(), v["request"]["top_k"].as_i64()), (Some(-1), Some(5)), "{}", v["request"]);
}

/// A reply the loop guard ends: the reply's text is exactly the ids the engine ran (its count), for loop texts with multi-byte
/// characters and a stop string's possible start at different offsets of the guard's cut. The mock's tokens never end
/// inside a character the way the checkpoint's byte ids can, so the held-bytes case of a guard cut is not shown here.
#[tokio::test]
async fn a_reply_the_guard_ends_keeps_its_held_text() {
    let r = rig_with("guardheld", None, false, |c| c.loop_guard = Some(Default::default())).await;
    let mut wrong = Vec::new();
    for (unit, stop) in [("y\u{20ac} ", None), ("\u{42c}y\u{20ac}y ", None), ("and the end EN ", Some("END")), ("one \u{20ac}\u{20ac} two ", None), ("abc EN\u{20ac} ", Some("END"))] {
        let text: String = unit.repeat(400);
        let mut b = json!({"model": "m", "max_tokens": 12000, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": format!("MOCK_RAW {text}")}]});
        if let Some(s) = stop {
            b["stop"] = json!([s]);
        }
        let w = whole(r.addr, "/v1/chat/completions", &b).await;
        let content = w["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
        let n = w["usage"]["completion_tokens"].as_u64().unwrap() as usize;
        let ids = r.app.tok.encode(&content).len();
        // the guard cut the loop (the reply is shorter than what the model would have written)
        assert!(content.len() < text.len() && w["choices"][0]["finish_reason"] == "stop", "{unit:?}: the guard did not end it: {w}");
        if ids != n {
            wrong.push(format!("{unit:?}: content re-encodes to {ids} ids, the engine ran {n}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A tool call whose arguments cannot be read (here a non-string value the model wrote as broken JSON) is an error on /v1/messages
/// streamed as whole: the stream ends with the error event, no message_delta, no message_stop. Only the last call, when the
/// engine's limit cut it, stays max_tokens with the call as cut: an unreadable call before a cut one, or a block the model left
/// open at its end of sequence, is the error too.
#[tokio::test]
async fn an_unreadable_call_is_an_error_streamed_and_before_a_cut() {
    let r = rig("unreadable2", None, false).await;
    let tools = json!([{"name": "f", "description": "f", "input_schema": {"type": "object", "properties": {}}}]);
    let broken = "<\u{ff5c}DSML\u{ff5c}invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"n\" string=\"false\">[1, 2</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n";
    let good = "<\u{ff5c}DSML\u{ff5c}invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"p\" string=\"true\">a long value that the limit will cut somewhere inside</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n";
    let ask = |text: String, max: u64, stream: bool| json!({"model": "m", "max_tokens": max, "stream": stream, "tools": tools,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n<\u{ff5c}DSML\u{ff5c}tool_calls>\n{text}")}]});
    // streamed, the unreadable call whole
    let one = format!("{broken}</\u{ff5c}DSML\u{ff5c}tool_calls>");
    let (status, text) = post(r.addr, "/v1/messages", &ask(one.clone(), 400, true), &[]).await;
    assert_eq!(status, 200, "{text}");
    let names: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
    assert_eq!(names.last(), Some(&"error"), "{text}");
    assert!(!names.contains(&"message_delta") && !names.contains(&"message_stop"), "{text}");
    // an unreadable call, then a call the limit cuts inside its value: max_tokens is the count of the reply's ids up to "will cut"
    // (the mock sends the text's own ids, thinking off), and chat, which sends both calls as they came, shows where the cut fell
    let two = format!("{broken}{good}</\u{ff5c}DSML\u{ff5c}tool_calls>");
    let head = format!("Calling.\n\n<\u{ff5c}DSML\u{ff5c}tool_calls>\n{broken}{}", &good[..good.find("will cut").unwrap()]);
    let n = r.app.tok.encode(&head).len() as u64;
    let chat_tools = json!([{"type": "function", "function": {"name": "f", "description": "f", "parameters": {"type": "object", "properties": {}}}}]);
    let c = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": n, "tools": chat_tools, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n<\u{ff5c}DSML\u{ff5c}tool_calls>\n{two}")}]})).await;
    assert_eq!(c["choices"][0]["finish_reason"], "length", "{c}");
    assert_eq!(c["choices"][0]["message"]["tool_calls"][1]["function"]["arguments"], "{\"p\": \"a long value that the limit ", "the cut is inside the value: {c}");
    let (status, text) = post(r.addr, "/v1/messages", &ask(two.clone(), n, false), &[]).await;
    assert_eq!(status, 500, "an unreadable call before the cut one: {text}");
    // streamed: the error event ends it, no message_delta
    let ev = events(r.addr, "/v1/messages", &ask(two, n, true)).await;
    assert!(ends_with_the_error(&ev), "an unreadable call before the cut one, streamed: {ev:?}");
    // whole: a block the model left open at its end of sequence (not the limit)
    let open = "<\u{ff5c}DSML\u{ff5c}invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"p\" string=\"true\">abc".to_string();
    let (status, text) = post(r.addr, "/v1/messages", &ask(open, 400, false), &[]).await;
    assert_eq!(status, 500, "open at end of sequence: {text}");
}

/// A named legacy function_call under the served thinking default is DeepSeek's refusal of a forced choice in thinking mode, said
/// in the field the client sent (function_call), not tool_choice which it never sent; with thinking off it is the forced call.
#[tokio::test]
async fn chat_a_named_function_call_in_thinking_mode_names_function_call() {
    let r = rig("chatnamedfc", None, false).await;
    let b = json!({"model": "m", "max_tokens": 200, "functions": [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}],
        "function_call": {"name": "write"}, "messages": [{"role": "user", "content": "hello"}]});
    let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("function_call"), "{text}");
    let mut off = b.clone();
    off["thinking"] = json!({"type": "disabled"});
    let (status, text) = post(r.addr, "/v1/chat/completions", &off, &[]).await;
    assert_eq!(status, 200, "{text}");
}

/// A forced tool choice with thinking off (/v1/responses, effort none): the reply is the call, none of it counted as reasoning
/// (the reply's start comes from recipe's parsing stage, which starts in the tool-call block).
#[tokio::test]
async fn responses_a_forced_call_without_thinking_counts_no_reasoning() {
    let r = rig("respforced", None, false).await;
    let tools = json!([{"type": "function", "name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]);
    let body = "\n<\u{ff5c}DSML\u{ff5c}invoke name=\"write\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"path\" string=\"true\">a.txt</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>";
    let v = whole(r.addr, "/v1/responses", &json!({"model": "m", "max_output_tokens": 300, "reasoning": {"effort": "none"}, "tools": tools,
        "tool_choice": "required", "input": format!("MOCK_RAW {body}")})).await;
    assert_eq!(v["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0), 0, "{v}");
    assert!(v["output"].as_array().unwrap().iter().any(|o| o["type"] == "function_call"), "{v}");
}

/// An id with text of its own whose bytes end inside a character (the checkpoint's id 663 is `20 E2 80`: a space, then the first
/// two bytes of "—") waits for the id that completes the character, as recipe's decoder holds it: at a stop string on that
/// character both go as the tail with the space as its text. Released alone, recipe's decoder held its bytes and wrote " \u{FFFD}"
/// after the cut. A byte that cannot lead a character (FF) is a boundary, not a character's start.
#[test]
fn an_id_ending_inside_a_character_waits_for_the_one_that_completes_it() {
    let mut r = super::RawOut::default();
    r.hold(663, 1, &[0x20, 0xE2, 0x80], false); // " " and half of "—"
    r.pass(" ", false);
    assert!(r.ids.is_empty(), "the space passed, but the id's bytes end inside a character");
    r.hold(0x94, 3, &[0x94], false); // "—" completed
    r.pass("", true); // the stop "—" matched at its start
    assert_eq!((r.ids.clone(), r.tail.clone()), (vec![], Some((" ".to_string(), 2))));
    let mut r = super::RawOut::default();
    r.hold(5, 1, &[0x41, 0xFF], false);
    r.pass("A", false);
    assert_eq!(r.ids, vec![5], "FF leads no character: the id goes");
    assert!(!super::ends_inside_a_character(&[0x41, 0xFF]) && super::ends_inside_a_character(&[0x20, 0xE2, 0x80]));
}

/// The values the client sent reach the engine's sampler as the client meant them: a negative seed as its int64 bits
/// (OpenAI's seed is an int64), the temperature as given; top_p is 1.0 with thinking off, DeepSeek's rule for this model (mock's
/// SUBMIT record, in thousandths).
#[tokio::test]
async fn chat_sampling_values_reach_the_engine() {
    let r = rig("chatsampled", None, false).await;
    whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 20, "seed": -1, "temperature": 0.7, "top_p": 0.9,
        "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hello"}]})).await;
    let sent: Vec<(u64, u32, u32)> = r.seen.lock().unwrap().iter()
        .filter_map(|s| if let crate::mock::Seen::Submit { seed, temperature_milli, top_p_milli, .. } = s { Some((*seed, *temperature_milli, *top_p_milli)) } else { None }).collect();
    assert_eq!(sent, vec![(u64::MAX, 700, 1000)], "{sent:?}");
}

/// A loop the guard ends in the answer reports the protocol's own "the reply ended here" on every route: chat stop, Anthropic
/// end_turn, Responses completed; never the length limit's (the engine's reason after the cancel is not the finish).
#[tokio::test]
async fn a_guarded_loop_ends_as_a_stop_on_every_route() {
    let r = rig_with("guardroutes", None, false, |c| c.loop_guard = Some(Default::default())).await;
    let w = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 2000, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "MOCK_LOOP"}]})).await;
    assert_eq!(w["choices"][0]["finish_reason"], "stop", "{w}");
    let m = whole(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 2000, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "MOCK_LOOP"}]})).await;
    assert_eq!(m["stop_reason"], "end_turn", "{m}");
    let v = whole(r.addr, "/v1/responses", &json!({"model": "m", "max_output_tokens": 2000, "reasoning": {"effort": "none"}, "input": "MOCK_LOOP"})).await;
    assert_eq!(v["status"], "completed", "{v}");
}

/// The next turn of a tool conversation finds what the engine computed for this one: the assistant turn sent back with its call
/// and its reasoning (as reasoning_content, as ai-sdk sends it, or as reasoning, as the Bun client does), then the tool's result,
/// is read from cache up to the end of the earlier prompt at least (the mock reports the longest common prefix), and the SUBMIT names
/// the engine's entry up to the reply's last id.
#[tokio::test]
async fn chat_a_tool_turn_sent_back_is_read_from_cache() {
    let r = rig("chatreuse", None, false).await;
    let tools = json!([{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]);
    for field in ["reasoning_content", "reasoning"] {
        let user = json!({"role": "user", "content": format!("MOCK_TOOL write {{\"path\": \"{field}.txt\"}}")});
        let w1 = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "thinking": {"type": "enabled"}, "tools": tools, "messages": [user]})).await;
        let m = &w1["choices"][0]["message"];
        let call = m["tool_calls"][0].clone();
        assert_eq!(w1["choices"][0]["finish_reason"], "tool_calls", "{w1}");
        let mut back = json!({"role": "assistant", "content": m["content"].clone(), "tool_calls": [call.clone()]});
        back[field] = m["reasoning_content"].clone();
        tokio::time::sleep(Duration::from_millis(200)).await;
        let w2 = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "thinking": {"type": "enabled"}, "tools": tools, "messages": [
            user, back, {"role": "tool", "tool_call_id": call["id"], "content": "written"}]})).await;
        let (p1, c2) = (w1["usage"]["prompt_tokens"].as_u64().unwrap(), w2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap());
        assert!(c2 >= p1, "{field}: turn 2 read {c2} from cache, turn 1's prompt was {p1}: {w2}");
        // the front end named the entry up to the reply's last id (its `</think>` and DSML tokens matched as tokens), not the earlier
        // prompt's end
        let c1 = w1["usage"]["completion_tokens"].as_u64().unwrap();
        let named = submitted(&r).last().and_then(|(p, _, _)| *p).map(|(_, n)| n as u64);
        assert_eq!(named, Some(p1 + c1 - 1), "{field}: the cut is before the reply's EOS");
    }
}

/// Two chat streams at once on one engine connection: each gets its own reply whole.
#[tokio::test]
async fn chat_two_streams_at_once_each_get_their_reply() {
    let r = rig("chattwo", None, false).await;
    let ask = |n: u32| json!({"model": "m", "max_tokens": 4000, "stream": true, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": format!("MOCK_LONG {n}")}]});
    let (qa, qb) = (ask(45), ask(30));
    let (a, b) = tokio::join!(post(r.addr, "/v1/chat/completions", &qa, &[]), post(r.addr, "/v1/chat/completions", &qb, &[]));
    let text = |t: &str| -> String { t.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok()).filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string)).collect() };
    let (ta, tb) = (text(&a.1), text(&b.1));
    assert_eq!((ta.split_whitespace().count(), tb.split_whitespace().count()), (45, 30), "{ta} | {tb}");
}

/// A turn the engine does not hold any more, streamed: the usage on the last chunk is the engine's (cached 0, all of the prompt a miss),
/// with include_usage and without it (DeepSeek puts usage on the last chunk either way), as whole replies report it.
#[tokio::test]
async fn chat_a_forgotten_turn_streamed_reports_the_engines_usage() {
    let r = rig("chatforgot", None, false).await;
    let q1 = "Tell me about the build and the tests of this project, please, in a few words";
    let m1 = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": q1}]})).await;
    let answer = m1["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
    for opts in [json!({"include_usage": true}), Value::Null] {
        tokio::time::sleep(Duration::from_millis(200)).await;
        engine_forgets(&r);
        let mut b = json!({"model": "m", "max_tokens": 200, "stream": true, "messages": [
            {"role": "user", "content": q1}, {"role": "assistant", "content": answer}, {"role": "user", "content": "and the second question"}]});
        if !opts.is_null() {
            b["stream_options"] = opts;
        }
        let (status, text) = post(r.addr, "/v1/chat/completions", &b, &[]).await;
        assert_eq!(status, 200, "{text}");
        let u = text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .filter_map(|v| v["usage"].as_object().cloned()).last().unwrap_or_else(|| panic!("no usage: {text}"));
        assert_eq!((u["prompt_cache_hit_tokens"].as_u64(), u["prompt_tokens_details"]["cached_tokens"].as_u64()), (Some(0), Some(0)), "{u:?}");
        assert_eq!(u["prompt_cache_miss_tokens"].as_u64(), u["prompt_tokens"].as_u64(), "{u:?}");
    }
}

/// A history reasoning sent as `reasoning` (the Bun client's name) is the turn's reasoning: with tools the template keeps earlier
/// reasoning, and it is in the prompt the engine got.
#[tokio::test]
async fn chat_a_history_reasoning_by_its_other_name_is_rendered() {
    let r = rig("chatreasonname", None, true).await;
    let tools = json!([{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]);
    let b = json!({"model": "m", "max_tokens": 50, "thinking": {"type": "enabled"}, "tools": tools, "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "reasoning": "THE-EARLIER-REASONING", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "write", "arguments": "{\"path\": \"a\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "done"}]});
    whole(r.addr, "/v1/chat/completions", &b).await;
    let dir = r.dumps.clone().unwrap();
    let last = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_digit())))
        .max().unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(last).unwrap()).unwrap();
    assert!(v["prompt"].as_str().unwrap().contains("THE-EARLIER-REASONING"), "{}", v["prompt"]);
}

/// response_format json_object as DeepSeek's API handles it: the reply's JSON, written by the model inside a fenced block with
/// prose around it, is the content (recipe's JSON output parsing).
#[tokio::test]
async fn chat_json_object_takes_the_replys_json() {
    let r = rig("chatjsonout", None, false).await;
    let reply = "Here it is:\n```json\n{\"city\": \"Paris\"}\n```\nHope that helps.";
    let w = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 200, "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": format!("MOCK_RAW {reply}")}, ]})).await;
    let content = w["choices"][0]["message"]["content"].as_str().unwrap_or("");
    let v: Value = serde_json::from_str(content.trim()).unwrap_or_else(|e| panic!("{e}: {content:?}"));
    assert_eq!(v["city"], "Paris", "{w}");
}

/// A streamed request whose error is known before its first byte (here its prompt is past the engine's window) is answered with
/// the protocol's HTTP error, as a request that is not streamed is, not a 200 stream carrying an error event: clients retry and
/// report by status.
#[tokio::test]
async fn a_streamed_request_past_the_window_is_an_http_error() {
    let r = rig_window("streamwin", None, false, |_| {}, 64).await;
    let long: String = (0..200).map(|i| format!("w{i} ")).collect();
    let (status, text) = post(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 50, "stream": true, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": long}]}), &[]).await;
    assert_eq!(status, 400, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    assert_eq!((v["type"].as_str(), v["error"]["type"].as_str()), (Some("error"), Some("invalid_request_error")), "{v}");
    // Anthropic's wording, which clients that compact a conversation match
    assert!(v["error"]["message"].as_str().unwrap_or("").starts_with("prompt is too long"), "{v}");
    let (status, text) = post(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 50, "stream": true, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": long}]}), &[]).await;
    assert_eq!(status, 400, "{text}");
    let (status, text) = post(r.addr, "/v1/responses", &json!({"model": "m", "max_output_tokens": 50, "stream": true, "input": long}), &[]).await;
    assert_eq!(status, 400, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    // OpenAI's code for it, which clients that compact a conversation look for
    assert_eq!((v["error"]["type"].as_str(), v["error"]["code"].as_str()), (Some("invalid_request_error"), Some("context_length_exceeded")), "{v}");
}

/// A request without the key is answered at its headers (401), before its body is read: a large body never sent is not waited
/// for, so no one without the key can hold the server's memory or a connection with a body. The answer is in the route's own
/// error shape: Anthropic's on /v1/messages, OpenAI's on the others, its code a string on /v1/responses.
#[tokio::test]
async fn a_request_without_the_key_is_refused_before_its_body() {
    let r = rig("keyfirst", Some("sekret"), false).await;
    for path in ["/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/v1/responses"] {
        let mut s = TcpStream::connect(r.addr).await.unwrap();
        let head = format!("POST {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: 33554432\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        let mut got = vec![0u8; 2048];
        let n = tokio::time::timeout(Duration::from_secs(3), s.read(&mut got)).await.unwrap_or_else(|_| panic!("{path}: no answer without the body")).unwrap();
        let text = String::from_utf8_lossy(&got[..n]).to_string();
        assert!(text.starts_with("HTTP/1.1 401"), "{path}: {text}");
        let v: Value = text.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str(b).ok()).unwrap_or_else(|| panic!("{path}: {text}"));
        let shape = match path {
            "/v1/responses" => v["error"]["code"] == "authentication_error",
            "/v1/chat/completions" => v["error"]["code"] == 401,
            _ => v["type"] == "error" && v["error"].get("code").is_none(),
        };
        assert!(shape && v["error"]["type"] == "authentication_error", "{path}: {v}");
    }
}

/// Streamed /v1/messages tool calls end as the protocol says, and an unreadable-call check does not touch them: a call with no
/// arguments (a tool without parameters) ends tool_use with input {} as the whole reply has it; the last call the engine's limit
/// cut ends max_tokens with the call as cut, never the error event.
#[tokio::test]
async fn streamed_calls_with_no_arguments_or_cut_by_the_limit_end_as_the_protocol_says() {
    let r = rig("streamcalls", None, false).await;
    let tools = json!([{"name": "ping", "description": "ping", "input_schema": {"type": "object", "properties": {}}},
                       {"name": "write", "description": "write", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]);
    let ask = |content: &str, max: u64| json!({"model": "m", "max_tokens": max, "stream": true, "thinking": {"type": "disabled"}, "tools": tools,
        "messages": [{"role": "user", "content": content}]});
    let ends = |ev: &[(String, Value)]| -> (Vec<String>, Option<String>) {
        let names: Vec<String> = ev.iter().map(|(n, _)| n.clone()).collect();
        let stop = ev.iter().find(|(n, _)| n == "message_delta").and_then(|(_, d)| d["delta"]["stop_reason"].as_str().map(str::to_string));
        (names, stop)
    };
    let (names, stop) = ends(&events(r.addr, "/v1/messages", &ask("MOCK_TOOL ping {}", 400)).await);
    assert!(!names.contains(&"error".to_string()) && names.last().map(String::as_str) == Some("message_stop"), "{names:?}");
    assert_eq!(stop.as_deref(), Some("tool_use"), "{names:?}");
    let long = "x".repeat(400);
    let full = whole(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 4000, "thinking": {"type": "disabled"}, "tools": tools,
        "messages": [{"role": "user", "content": format!("MOCK_TOOL write {{\"path\": \"{long}\"}}")}]})).await["usage"]["output_tokens"].as_u64().unwrap();
    let (names, stop) = ends(&events(r.addr, "/v1/messages", &ask(&format!("MOCK_TOOL write {{\"path\": \"{long}\"}}"), full / 2)).await);
    assert!(!names.contains(&"error".to_string()) && names.last().map(String::as_str) == Some("message_stop"), "{names:?}");
    assert_eq!(stop.as_deref(), Some("max_tokens"), "{names:?}");
}

/// A call the parser ended unreadable ends a streamed reply at once, with the error event, and the generation is cancelled on the
/// engine (as when the client leaves): the rest of the reply (here ~4,000 ids of the next call, one a millisecond) is not waited for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unreadable_call_ends_the_stream_without_waiting_for_the_next() {
    unreadable_ends_the_stream("unreadablefast", "<｜DSML｜parameter name=\"p\" string=\"yes\"/>").await;
}

/// The same for a parameter tag with no `string` attribute, whose end comes at the next DSML marker, the value's closer (PATCHES.md,
/// "a parameter tag that cannot be read"): its value goes out as key text, then the error ends the stream and the generation is
/// cancelled, call b not waited for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tag_with_no_string_attribute_ends_the_stream_at_its_closer() {
    let value = "the value ".repeat(20);
    let ev = unreadable_ends_the_stream("unreadablenoattr", &format!("<｜DSML｜parameter name=\"p\">{value}</｜DSML｜parameter>")).await;
    let sent: String = ev.iter().filter_map(|(_, d)| d["delta"]["partial_json"].as_str()).collect();
    assert!(sent.contains(&value), "the value went out as key text: {sent}");
}

/// A streamed /v1/messages reply whose call a holds `tag`, then a long call b: the error event ends it and the engine sees the cancel,
/// call b not waited for. Its events.
async fn unreadable_ends_the_stream(tag_name: &str, tag: &str) -> Vec<(String, Value)> {
    let r = rig_slow(tag_name, Duration::from_millis(1)).await;
    let long = "x ".repeat(2000);
    let block = format!("<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"a\">\n{tag}\n</｜DSML｜invoke>\n\
                         <｜DSML｜invoke name=\"b\">\n<｜DSML｜parameter name=\"q\" string=\"true\">{long}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>");
    let tools = json!([{"name": "a", "description": "a", "input_schema": {"type": "object", "properties": {}}},
                       {"name": "b", "description": "b", "input_schema": {"type": "object", "properties": {}}}]);
    let t0 = std::time::Instant::now();
    let ev = events(r.addr, "/v1/messages", &json!({"model": "m", "max_tokens": 8000, "stream": true, "thinking": {"type": "disabled"}, "tools": tools,
        "messages": [{"role": "user", "content": format!("MOCK_RAW Calling.\n\n{block}")}]})).await;
    let took = t0.elapsed();
    assert!(ends_with_the_error(&ev), "{ev:?}");
    assert!(tool_inputs(&ev).iter().all(|(n, _)| n == "a"), "nothing of call b went out: {ev:?}");
    // the mock saw the request's cancel (it comes as the generation is dropped; a moment for the frame to arrive)
    let mut cancelled = false;
    for _ in 0..40 {
        cancelled = r.seen.lock().unwrap().iter().any(|s| matches!(s, crate::mock::Seen::Cancel(_)));
        if cancelled {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(cancelled, "the generation was not cancelled on the engine (the reply took {took:?})");
    assert!(took < Duration::from_secs(2), "the error waited for call b's ~4,000 ids: {took:?}");
    ev
}

/// An unreadable call the parser ended, then a cut by max_tokens before the next call is named (inside its `invoke name="`):
/// an error, whole (500) and streamed (the error event), never max_tokens with the unreadable call as the last block. A cut
/// excuses only a call it cut, one the parser never ended.
#[tokio::test]
async fn an_unreadable_call_before_a_cut_in_the_next_name_is_an_error() {
    let r = rig("unreadablename", None, false).await;
    let tools = json!([{"name": "a", "description": "a", "input_schema": {"type": "object", "properties": {}}},
                       {"name": "write", "description": "write", "input_schema": {"type": "object", "properties": {}}}]);
    let text = "Calling.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"a\">\n<｜DSML｜parameter name=\"p\" string=\"yes\"/>\n</｜DSML｜invoke>\n\
                <｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"path\" string=\"true\">a.txt</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let ask = |max: u64, stream: bool| json!({"model": "m", "max_tokens": max, "stream": stream, "thinking": {"type": "disabled"}, "tools": tools,
        "messages": [{"role": "user", "content": format!("MOCK_RAW {text}")}]});
    // the cut: the reply's ids up to `name="wri` of the second invoke (the mock sends the text's own ids, then EOS)
    let n = r.app.tok.encode(&text[..text.find("name=\"write").unwrap() + "name=\"wri".len()]).len() as u64;
    let (status, body) = post(r.addr, "/v1/messages", &ask(n, false), &[]).await;
    let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
    assert_eq!((status, v["error"]["type"].as_str()), (500, Some("api_error")), "whole: {body}");
    let ev = events(r.addr, "/v1/messages", &ask(n, true)).await;
    assert!(ends_with_the_error(&ev), "streamed: {ev:?}");
    // the control (the instrument: the same cut lands after call a and before call b is named): after a readable first call it is
    // max_tokens with that call whole and no second block, both forms
    let readable = text.replace("<｜DSML｜parameter name=\"p\" string=\"yes\"/>", "<｜DSML｜parameter name=\"p\" string=\"true\">v</｜DSML｜parameter>");
    let m = readable.find("name=\"write").unwrap() + "name=\"wri".len();
    let ask2 = |stream: bool| json!({"model": "m", "max_tokens": r.app.tok.encode(&readable[..m]).len(), "stream": stream, "thinking": {"type": "disabled"},
        "tools": tools, "messages": [{"role": "user", "content": format!("MOCK_RAW {readable}")}]});
    let w = whole(r.addr, "/v1/messages", &ask2(false)).await;
    assert_eq!(w["stop_reason"], "max_tokens", "{w}");
    assert_eq!(w["content"].as_array().unwrap().iter().filter(|b| b["type"] == "tool_use").map(|b| b["input"].clone()).collect::<Vec<_>>(), vec![json!({"p": "v"})], "{w}");
    let ev = events(r.addr, "/v1/messages", &ask2(true)).await;
    assert!(!ends_with_the_error(&ev) && ev.iter().any(|(n, d)| n == "message_delta" && d["delta"]["stop_reason"] == "max_tokens"), "{ev:?}");
}

/// On /v1/responses a call whose arguments cannot be read (a custom tool, Codex's apply_patch, or a function) is an error as on
/// /v1/messages: whole a 500 in OpenAI's error shape, streamed the Responses `error` event with the stream's next
/// sequence_number (OpenAI's Responses streaming reference), never a call with the parser's marker as its input, status completed.
/// A call the limit cut stays as cut: the response incomplete.
#[tokio::test]
async fn an_unreadable_call_on_responses_is_an_error() {
    let r = rig("respunread", None, false).await;
    let patch = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"apply_patch\">\n<｜DSML｜parameter name=\"input\" string=\"yes\">*** Begin Patch\n*** End Patch</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let func = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"path\" string=\"yes\">a.txt</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let tools = json!([{"type": "custom", "name": "apply_patch"},
                       {"type": "function", "name": "write", "description": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]);
    let ask = |block: &str, stream: bool| json!({"model": "m", "stream": stream, "tools": tools, "input": format!("MOCK_RAW Calling.\n\n{block}")});
    let mut wrong = Vec::new();
    for (what, block) in [("custom", patch), ("function", func)] {
        let (status, body) = post(r.addr, "/v1/responses", &ask(block, false), &[]).await;
        let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
        if (status, v["error"]["type"].as_str()) != (500, Some("server_error")) {
            wrong.push(format!("{what} whole: {status} {body}"));
        }
        let ev = events(r.addr, "/v1/responses", &ask(block, true)).await;
        let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
        // nothing that finishes the call or the response (the answer's message item before the call is done as it should be)
        let finished = ev.iter().any(|(n, d)| matches!(n.as_str(), "response.completed" | "response.incomplete" | "response.custom_tool_call_input.done" | "response.function_call_arguments.done")
            || (n == "response.output_item.done" && matches!(d["item"]["type"].as_str(), Some("custom_tool_call" | "function_call"))));
        let (last, before) = (ev.last().map(|e| &e.1), ev.len().checked_sub(2).and_then(|i| ev[i].1["sequence_number"].as_u64()));
        let seq_ok = last.and_then(|l| l["sequence_number"].as_u64()).zip(before).is_some_and(|(l, b)| l == b + 1);
        if names.last() != Some(&"error") || finished || !seq_ok || last.map(|l| &l["type"]) != Some(&json!("error")) {
            wrong.push(format!("{what} streamed: {ev:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    // a function call the limit cut inside its value is the call as cut, status incomplete, never the error
    let long = "y".repeat(400);
    let cut = format!("<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n<｜DSML｜parameter name=\"path\" string=\"true\">{long}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>");
    let full = whole(r.addr, "/v1/responses", &ask(&cut, false)).await["usage"]["output_tokens"].as_u64().unwrap();
    let mut limited = ask(&cut, false);
    limited["max_output_tokens"] = json!(full - 100);
    let m = whole(r.addr, "/v1/responses", &limited).await;
    assert_eq!(m["status"], "incomplete", "{m}");
    let call = m["output"].as_array().unwrap().iter().find(|o| o["type"] == "function_call").unwrap_or_else(|| panic!("{m}"));
    assert!(call["arguments"].as_str().unwrap().starts_with("{\"path\": \"yyy") && !call["arguments"].as_str().unwrap().ends_with('}'), "cut inside the value: {m}");
    limited["stream"] = json!(true);
    let ev = events(r.addr, "/v1/responses", &limited).await;
    assert_eq!(ev.last().map(|e| e.0.as_str()), Some("response.incomplete"), "{ev:?}");
}

/// On the route: a prefix that continues a reasoning with nothing before it is a 400 in the chat protocol's shape: recipe renders
/// the first message without its reasoning, closed, and the model's answer would come back as reasoning_content.
#[tokio::test]
async fn chat_a_continued_reasoning_with_nothing_before_it_is_refused() {
    let r = rig("lonecont", None, false).await;
    let (status, text) = post(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 50, "thinking": {"type": "enabled"},
        "messages": [{"role": "assistant", "content": "", "reasoning_content": "The worker stopped.", "prefix": true}]}), &[]).await;
    assert_eq!(status, 400, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    assert!(v["error"]["message"].as_str().unwrap_or("").contains("needs a message before it"), "{v}");
}

// ------------------------------------------------- a template token's spelling in a client's text stays text

/// The spellings the tests below quote in a client's text: the turn token, the reasoning's end, EOS, the DSML marker and a grounding
/// token.
const QUOTED: [&str; 5] = ["<｜User｜>", "</think>", "<｜end▁of▁sentence｜>", "｜DSML｜", "<｜ref｜>"];

/// A text that quotes every spelling of `QUOTED` (`grounding` false: all but the grounding token), or, `neutral`, the same text with
/// each spelling replaced by as many `N` as it has bytes: a text no tokenizer can read a control token in.
fn quote(neutral: bool, grounding: bool) -> String {
    let mut s = String::from("q");
    for (i, t) in QUOTED.iter().enumerate() {
        if *t == "<｜ref｜>" && !grounding {
            continue;
        }
        s.push_str(&if neutral { "N".repeat(t.len()) } else { t.to_string() });
        s.push((b'a' + i as u8) as char);
    }
    s
}

/// The record --dump-dir wrote for the one request a fresh rig answered (nothing came before it, so its ids are the whole prompt's).
async fn first_dump(tag: &str, path: &str, body: &Value) -> Value {
    let r = rig(tag, None, true).await;
    let (status, text) = post(r.addr, path, body, &[]).await;
    assert_eq!(status, 200, "{tag}: {text}");
    let dir = r.dumps.clone().unwrap();
    let f = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.ends_with(".json") && !s.ends_with(".out.json")))
        .min().unwrap_or_else(|| panic!("{tag}: no dump"));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
    assert_eq!(v["prefix_ids"], 0, "{tag}: the first request carries its whole prompt");
    v
}

fn ids_of(v: &Value) -> Vec<u32> {
    v["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

/// The added-token ids among `ids`, sorted: the control tokens the engine reads.
fn added_of(tok: &crate::tokenizer::Tokenizer, ids: &[u32]) -> Vec<u32> {
    let mut a: Vec<u32> = ids.iter().copied().filter(|&x| tok.is_added(x)).collect();
    a.sort_unstable();
    a
}

/// The spellings of a dump's special ranges, in order; None when the dump has none.
fn range_spellings(v: &Value) -> Option<Vec<String>> {
    let p = v["prompt"].as_str()?;
    v["special_ranges"].as_array().map(|rs| rs.iter().map(|r| p[r[0].as_u64().unwrap() as usize..r[1].as_u64().unwrap() as usize].to_string()).collect())
}

/// A user text, a tool result, an earlier answer, a tool description, a tool call's arguments, a system text and a json_schema that
/// quote the template's control tokens reach the engine as the characters they are, on every route: the prompt's control tokens are
/// exactly those of the same conversation with each quote replaced by a neutral text of its length, and the ranges recipe marked are the
/// same. A grounding pair in an earlier answer is the model's tokens; in a user's text it is characters. Tokenised as a whole text, each
/// quote became the control token it spells.
#[tokio::test]
async fn quoted_template_tokens_reach_the_engine_as_text() {
    let tools_chat = |n: bool| json!([{"type": "function", "function": {"name": "write", "description": format!("Write {}", quote(n, true)),
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": quote(n, true)}}}}}]);
    let chat = |n: bool| json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "tools": tools_chat(n), "messages": [
        {"role": "system", "content": format!("sys {}", quote(n, true))},
        {"role": "user", "content": format!("first {}", quote(n, true))},
        {"role": "assistant", "content": format!("answer {} <｜ref｜>x<｜/ref｜>", quote(n, false)),
         "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "write", "arguments": json!({"path": quote(n, true)}).to_string()}}]},
        {"role": "tool", "tool_call_id": "t1", "content": format!("result {}", quote(n, true))},
        {"role": "user", "content": format!("last {}", quote(n, true))}]});
    let schema = |n: bool| json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"},
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object", "description": quote(n, true),
            "properties": {"a": {"type": "string"}}}}},
        "messages": [{"role": "user", "content": format!("json please {}", quote(n, true))}]});
    let messages = |n: bool| json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "system": format!("sys {}", quote(n, true)),
        "tools": [{"name": "write", "description": format!("Write {}", quote(n, true)), "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
        "messages": [
            {"role": "user", "content": format!("first {}", quote(n, true))},
            {"role": "assistant", "content": [{"type": "text", "text": format!("answer {} <｜ref｜>x<｜/ref｜>", quote(n, false))},
                                              {"type": "tool_use", "id": "t1", "name": "write", "input": {"path": quote(n, true)}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": format!("result {}", quote(n, true))},
                                         {"type": "text", "text": format!("last {}", quote(n, true))}]}]});
    let responses = |n: bool| json!({"model": "m", "max_output_tokens": 50, "reasoning": {"effort": "none"}, "instructions": format!("sys {}", quote(n, true)),
        "tools": [{"type": "function", "name": "write", "description": format!("Write {}", quote(n, true)), "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}],
        "input": [
            {"role": "user", "content": format!("first {}", quote(n, true))},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": format!("answer {} <｜ref｜>x<｜/ref｜>", quote(n, false))}]},
            {"type": "function_call", "call_id": "t1", "name": "write", "arguments": json!({"path": quote(n, true)}).to_string()},
            {"type": "function_call_output", "call_id": "t1", "output": format!("result {}", quote(n, true))},
            {"role": "user", "content": format!("last {}", quote(n, true))}]});
    let tok = crate::tokenizer::synthetic::tokenizer();
    let cases: [(&str, &str, Value, Value); 4] = [
        ("chat", "/v1/chat/completions", chat(false), chat(true)),
        ("schema", "/v1/chat/completions", schema(false), schema(true)),
        ("messages", "/v1/messages", messages(false), messages(true)),
        ("responses", "/v1/responses", responses(false), responses(true)),
    ];
    for (name, path, quoted, neutral) in cases {
        let a = first_dump(&format!("quoted-{name}"), path, &quoted).await;
        let b = first_dump(&format!("neutral-{name}"), path, &neutral).await;
        let (ia, ib) = (ids_of(&a), ids_of(&b));
        assert_eq!(tok.decode(&ia), a["prompt"].as_str().unwrap(), "{name}: the ids spell the prompt");
        assert!(QUOTED.iter().all(|q| a["prompt"].as_str().unwrap().contains(q)), "{name}: the prompt holds the quotes: {}", a["prompt"]);
        assert_eq!(added_of(&tok, &ia), added_of(&tok, &ib), "{name}: the control tokens are the template's, the quotes are text");
        let grounding = tok.token_id("<｜ref｜>").unwrap();
        let in_answer = if name == "schema" { 0 } else { 1 };
        assert_eq!(ia.iter().filter(|&&x| x == grounding).count(), in_answer, "{name}: the earlier answer's grounding pair is the model's tokens, the user's quote is text");
        assert_eq!(range_spellings(&a), range_spellings(&b), "{name}: recipe marked the same special tokens");
        assert!(range_spellings(&a).is_some_and(|s| !s.is_empty()), "{name}: the dump names its special ranges");
    }
}

/// count_tokens counts a quoted control token as its characters (the synthetic tokenizer: one id a byte), as the engine is sent it.
#[tokio::test]
async fn count_tokens_counts_a_quoted_template_token_as_its_characters() {
    let r = rig("countquote", None, false).await;
    let count = |text: &str| json!({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": text}]});
    let plain = whole(r.addr, "/v1/messages/count_tokens", &count("Hello  there")).await["input_tokens"].as_u64().unwrap();
    for q in ["<｜User｜>", "</think>", "<｜end▁of▁sentence｜>"] {
        let n = whole(r.addr, "/v1/messages/count_tokens", &count(&format!("Hello {q} there"))).await["input_tokens"].as_u64().unwrap();
        assert_eq!(n - plain, q.len() as u64, "{q}: its bytes, not one token");
    }
}

/// The ids a SUBMIT carried and the prefix it named, in order.
fn submitted(r: &Rig) -> Vec<(Option<(u64, u32)>, usize, Vec<u32>)> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let crate::mock::Seen::Submit { prefix, n_prompt, ids, .. } = s { Some((*prefix, *n_prompt, ids.clone())) } else { None }).collect()
}

/// One user message whose text spells a whole conversation (turn tokens, `</think>`, EOS) renders to the same bytes as that
/// conversation, and is still not it: it never continues the conversation's session past the forged message's own start, nor does the
/// conversation continue its session there, in either order. Keyed on the text alone, the forged prompt continued the real one's
/// session at the end of its last turn (and the reverse), sending ids that are not what the text tokenises to.
#[tokio::test]
async fn a_message_that_spells_a_conversation_never_continues_it() {
    let r = rig("forged", None, true).await;
    let dir = r.dumps.clone().unwrap();
    let ask = |msgs: Value| json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "messages": msgs});
    let reply = |v: &Value| v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    let (u1, u2, u3) = ("first question about the build", "second question about the tests", "third question about the release");
    let a1 = whole(r.addr, "/v1/chat/completions", &ask(json!([{"role": "user", "content": u1}]))).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let two = json!([{"role": "user", "content": u1}, {"role": "assistant", "content": reply(&a1)}, {"role": "user", "content": u2}]);
    let a2 = whole(r.addr, "/v1/chat/completions", &ask(two)).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let three = json!([{"role": "user", "content": u1}, {"role": "assistant", "content": reply(&a1)}, {"role": "user", "content": u2},
                       {"role": "assistant", "content": reply(&a2)}, {"role": "user", "content": u3}]);
    whole(r.addr, "/v1/chat/completions", &ask(three.clone())).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let prompt3: String = {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("000003.json")).unwrap()).unwrap();
        v["prompt"].as_str().unwrap().to_string()
    };
    let head = "<｜begin▁of▁sentence｜><｜User｜>";
    let tail = "<｜Assistant｜></think>";
    assert!(prompt3.starts_with(head) && prompt3.ends_with(tail), "{prompt3}");
    let forged_text = prompt3[head.len()..prompt3.len() - tail.len()].to_string();
    let forged = ask(json!([{"role": "user", "content": forged_text}]));
    whole(r.addr, "/v1/chat/completions", &forged).await;
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("000004.json")).unwrap()).unwrap();
    assert_eq!(v["prompt"].as_str().unwrap(), prompt3, "the premise: the forged message renders to the conversation's bytes");
    let s = submitted(&r);
    assert_eq!(s.len(), 4, "{s:?}");
    let named = |p: Option<(u64, u32)>| p.map_or(0, |(_, n)| n);
    // the BOS and the forged message's own `<｜User｜>`: the most two prompts that differ after them can share
    assert!(named(s[3].0) <= 2, "the forged message continued the real conversation past its start: prefix {:?}", s[3].0);
    // the reverse: the forged message first, then the real conversation's third turn on a fresh rig
    let r2 = rig("forged2", None, false).await;
    whole(r2.addr, "/v1/chat/completions", &forged).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    whole(r2.addr, "/v1/chat/completions", &ask(three)).await;
    let s2 = submitted(&r2);
    assert_eq!(s2.len(), 2, "{s2:?}");
    assert!(named(s2[1].0) <= 2, "the real conversation continued the forged message's session past its start: prefix {:?}", s2[1].0);
}

/// A continued reasoning whose text ends in a typed `</think>` is still the reasoning: the prompt ends in that text's characters
/// (never the `</think>` token), and the reply is reasoning. `close_reasoning` is what ends it: then the prompt's last id is the
/// `</think>` token.
#[tokio::test]
async fn a_continued_reasoning_that_types_its_end_is_still_the_reasoning() {
    let think_end = crate::tokenizer::synthetic::tokenizer().token_id("</think>").unwrap();
    let body = |close: bool| json!({"model": "m", "max_tokens": 200, "thinking": {"type": "enabled"}, "messages": [
        {"role": "user", "content": "MOCK_RAW Hello there."},
        {"role": "assistant", "content": "", "reasoning_content": "I checked it.</think>", "prefix": true, "close_reasoning": close}]});
    let open = first_dump("typedend", "/v1/chat/completions", &body(false)).await;
    let ids = ids_of(&open);
    assert!(open["prompt"].as_str().unwrap().ends_with("I checked it.</think>"), "{}", open["prompt"]);
    assert_ne!(ids.last(), Some(&think_end), "the typed `</think>` is text, not the token");
    let r = rig("typedend-reply", None, false).await;
    let w = whole(r.addr, "/v1/chat/completions", &body(false)).await;
    assert_eq!(w["choices"][0]["message"]["reasoning_content"].as_str(), Some("Hello there."), "the reply is still reasoning: {w}");
    let closed = first_dump("typedend-closed", "/v1/chat/completions", &body(true)).await;
    assert_eq!(ids_of(&closed).last(), Some(&think_end), "close_reasoning ends the reasoning with the token");
}

/// The next turn of a tool conversation names the engine's own entry up to the reply's last id: the reply's `</think>` and DSML tokens
/// (and its EOS) are tokens again when the turn is sent back, so the cut falls right before the reply's EOS on every route, never back
/// at the end of the earlier prompt. A grounding pair the model wrote is the same: its tokens come back as tokens.
#[tokio::test]
async fn a_tool_turn_sent_back_continues_up_to_the_replys_last_id() {
    let r = rig("toolcut", None, false).await;
    // the whole prompt of the last SUBMIT: the ids of the entry it named (a fork's base, sharing the tool prompt) and those it carried
    let first = |r: &Rig| submitted(r).last().map(|(p, n, _)| p.map_or(0, |(_, k)| k as usize) + n).unwrap();
    let named = |r: &Rig| submitted(r).last().and_then(|(p, _, _)| *p).map(|(_, n)| n as u64);
    // chat
    let tools = json!([{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]);
    let user = json!({"role": "user", "content": "MOCK_TOOL write {\"path\": \"a.txt\"}"});
    let w1 = whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "thinking": {"type": "enabled"}, "tools": tools, "messages": [user]})).await;
    let n1 = first(&r) as u64;
    let m = &w1["choices"][0]["message"];
    let call = m["tool_calls"][0].clone();
    let back = json!({"role": "assistant", "content": m["content"].clone(), "reasoning_content": m["reasoning_content"].clone(), "tool_calls": [call.clone()]});
    tokio::time::sleep(Duration::from_millis(200)).await;
    whole(r.addr, "/v1/chat/completions", &json!({"model": "m", "max_tokens": 400, "thinking": {"type": "enabled"}, "tools": tools, "messages": [
        user, back, {"role": "tool", "tool_call_id": call["id"], "content": "written"}]})).await;
    let c1 = w1["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(named(&r), Some(n1 + c1 - 1), "chat: the cut is before the reply's EOS: {:?}", submitted(&r).last().map(|s| s.0));
    // messages
    let tools = tool();
    let user = json!({"role": "user", "content": "MOCK_TOOL write {\"path\": \"b.txt\"}"});
    let ask = json!({"model": "m", "max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 1024}, "tools": tools, "messages": [user]});
    let m1 = whole(r.addr, "/v1/messages", &ask).await;
    let n1 = first(&r) as u64;
    let call = m1["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("{m1}")).clone();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut next = ask.clone();
    next["messages"] = json!([user, {"role": "assistant", "content": m1["content"].clone()},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "written"}]}]);
    whole(r.addr, "/v1/messages", &next).await;
    let c1 = m1["usage"]["output_tokens"].as_u64().unwrap();
    assert_eq!(named(&r), Some(n1 + c1 - 1), "messages: the cut is before the reply's EOS: {:?}", submitted(&r).last().map(|s| s.0));
    // responses
    let tools = json!([{"type": "function", "name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]);
    let user = json!({"role": "user", "content": "MOCK_TOOL write {\"path\": \"c.txt\"}"});
    let v1 = whole(r.addr, "/v1/responses", &json!({"model": "m", "max_output_tokens": 4000, "tools": tools, "input": [user]})).await;
    let n1 = first(&r) as u64;
    let out = v1["output"].as_array().unwrap().clone();
    let call = out.iter().find(|o| o["type"] == "function_call").unwrap_or_else(|| panic!("{v1}")).clone();
    let mut input = vec![user];
    input.extend(out);
    input.push(json!({"type": "function_call_output", "call_id": call["call_id"], "output": "written"}));
    tokio::time::sleep(Duration::from_millis(200)).await;
    whole(r.addr, "/v1/responses", &json!({"model": "m", "max_output_tokens": 4000, "tools": tools, "input": input})).await;
    let c1 = v1["usage"]["output_tokens"].as_u64().unwrap();
    assert_eq!(named(&r), Some(n1 + c1 - 1), "responses: the cut is before the reply's EOS: {:?}", submitted(&r).last().map(|s| s.0));
    // a grounding pair the model wrote
    let ask = |msgs: Value| json!({"model": "m", "max_tokens": 200, "thinking": {"type": "disabled"}, "messages": msgs});
    let user = json!({"role": "user", "content": "MOCK_RAW see <｜ref｜>the tower<｜/ref｜> there"});
    let g1 = whole(r.addr, "/v1/chat/completions", &ask(json!([user]))).await;
    let n1 = first(&r) as u64;
    let said = g1["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    assert!(said.contains("<｜ref｜>the tower<｜/ref｜>"), "{g1}");
    tokio::time::sleep(Duration::from_millis(200)).await;
    whole(r.addr, "/v1/chat/completions", &ask(json!([user, {"role": "assistant", "content": said}, {"role": "user", "content": "and then?"}]))).await;
    let c1 = g1["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(named(&r), Some(n1 + c1 - 1), "grounding: the cut is before the reply's EOS: {:?}", submitted(&r).last().map(|s| s.0));
}

/// A render whose special ranges the tokenizer cannot encode (a template token it has no added token for: here `<｜User｜>`, taken out
/// of the synthetic tokenizer) is the server's fault, never the client's: every route answers 500 `server_error` in its protocol's
/// error body (Anthropic's `api_error` on /v1/messages and count_tokens), and nothing reaches the engine.
#[tokio::test]
async fn a_render_the_tokenizer_cannot_encode_is_a_server_error_on_every_route() {
    let mut j: Value = serde_json::from_str(&crate::tokenizer::synthetic::json()).unwrap();
    j["added_tokens"].as_array_mut().unwrap().retain(|t| t["content"] != "<｜User｜>");
    let tok = crate::tokenizer::Tokenizer::from_json(&j.to_string()).unwrap();
    assert_eq!(tok.token_id("<｜User｜>"), None, "the premise: no added token for <｜User｜>");
    let r = rig_tok("render500", None, false, |_| {}, 1 << 20, tok).await;
    let lacks = "the rendered prompt names a token the tokenizer lacks: \"<｜User｜>\"";
    let msgs = json!([{"role": "user", "content": "hello"}]);
    for (path, body) in [
        ("/v1/chat/completions", json!({"model": "m", "max_tokens": 20, "messages": msgs})),
        ("/v1/chat/completions", json!({"model": "m", "max_tokens": 20, "stream": true, "messages": msgs})),
        ("/v1/responses", json!({"model": "m", "max_output_tokens": 20, "input": "hello"})),
    ] {
        let (status, text) = post(r.addr, path, &body, &[]).await;
        assert_eq!(status, 500, "{path}: {text}");
        let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}: {text}"));
        // chat's code is the status, as the chat route's errors are; a whole /v1/responses error's is the kind, as its streamed error
        // event's is
        let code = if path == "/v1/responses" { json!("server_error") } else { json!(500) };
        assert_eq!((v["error"]["type"].as_str(), &v["error"]["code"]), (Some("server_error"), &code), "{path}: {v}");
        assert_eq!(v["error"]["message"].as_str(), Some(lacks), "{path}: {v}");
    }
    for (path, body) in [
        ("/v1/messages", json!({"model": "m", "max_tokens": 20, "messages": msgs})),
        ("/v1/messages", json!({"model": "m", "max_tokens": 20, "stream": true, "messages": msgs})),
        ("/v1/messages/count_tokens", json!({"model": "m", "messages": msgs})),
    ] {
        let (status, text) = post(r.addr, path, &body, &[]).await;
        assert_eq!(status, 500, "{path}: {text}");
        let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}: {text}"));
        assert_eq!((v["type"].as_str(), v["error"]["type"].as_str()), (Some("error"), Some("api_error")), "{path}: {v}");
        assert_eq!(v["error"]["message"].as_str(), Some(lacks), "{path}: {v}");
    }
    assert!(!r.seen.lock().unwrap().iter().any(|s| matches!(s, crate::mock::Seen::Submit { .. })), "nothing reached the engine");
}

/// --dump-dir on a request that continued the engine's entry (a prefix): `sent`'s text after its `prefix_bytes` bytes, with its special
/// ranges from there, encodes to exactly the ids the request carried, and the bytes before it stand for the engine's `prefix_ids` ids
/// (the first turn's prompt and its reply but the reply's last id, the history the engine reported).
#[tokio::test]
async fn the_dump_of_a_prefix_request_says_which_text_its_ids_are() {
    let r = rig("prefixdump", None, true).await;
    let ask = |msgs: Value| json!({"model": "m", "max_tokens": 200, "thinking": {"type": "disabled"}, "messages": msgs});
    let user = json!({"role": "user", "content": "MOCK_RAW The first answer."});
    let w1 = whole(r.addr, "/v1/chat/completions", &ask(json!([user]))).await;
    let said = w1["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    tokio::time::sleep(Duration::from_millis(200)).await;
    whole(r.addr, "/v1/chat/completions", &ask(json!([user, {"role": "assistant", "content": said}, {"role": "user", "content": "and then? (quoting </think> and <｜User｜> as text)"}]))).await;
    let dir = r.dumps.clone().unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.ends_with(".json") && !s.ends_with(".out.json")))
        .collect();
    files.sort();
    assert_eq!(files.len(), 2, "{files:?}");
    let d: Vec<Value> = files.iter().map(|f| serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap()).collect();
    let tok = crate::tokenizer::synthetic::tokenizer();
    let sent = |v: &Value| -> (crate::tokenizer::Rendered, usize) {
        let s = &v["sent"];
        let ranges = s["special_ranges"].as_array().unwrap().iter().map(|r| r[0].as_u64().unwrap() as usize..r[1].as_u64().unwrap() as usize).collect();
        (crate::tokenizer::Rendered { text: s["prompt"].as_str().unwrap().to_string(), ranges }, s["prefix_bytes"].as_u64().unwrap() as usize)
    };
    // the first request carried its whole prompt
    let (p1, b1) = sent(&d[0]);
    assert_eq!((b1, d[0]["prefix_ids"].as_u64()), (0, Some(0)), "{}", d[0]);
    assert_eq!(ids_of(&d[0]), tok.encode_ids(&p1.text, &p1.ranges).unwrap());
    // the second continued the engine's entry: its ids are the text after prefix_bytes, ranges and all
    let (p2, b2) = sent(&d[1]);
    let n = d[1]["prefix_ids"].as_u64().unwrap() as usize;
    assert!(n > 0 && b2 > 0, "the second request names a prefix: {}", d[1]);
    assert_eq!(ids_of(&d[1]), tok.encode_ids(&p2.text[b2..], &p2.ranges_from(b2)).unwrap(), "the ids are sent's text after prefix_bytes");
    // and the bytes before it are the first prompt and the reply the engine holds, the reply's last id (its EOS) left out
    let c1 = w1["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(n, ids_of(&d[0]).len() + c1 - 1, "the prefix is the engine's history: {}", d[1]);
    assert!(p2.text[..b2].starts_with(&p1.text) && p2.text[b2..].starts_with("<｜end▁of▁sentence｜>"), "{:?} | {:?}", &p2.text[..b2], &p2.text[b2..]);
}

/// A request the engine will not run (the mock ends it before its prefill as rank 0 does: `MOCK_REFUSE <why>`) on each route, whole and
/// streamed. `body` is the route's request with `stream` set and `text` as the user's turn.
fn refusal_body(path: &str, text: &str, stream: bool) -> Value {
    match path {
        "/v1/responses" => json!({"model": "m", "max_output_tokens": 50, "stream": stream, "input": text}),
        _ => json!({"model": "m", "max_tokens": 50, "stream": stream, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": text}]}),
    }
}

/// The error object of a whole answer (also a streamed request's, answered before its stream opened), or of a stream's error event
/// (chat: the data chunk before `[DONE]`), and the answer's status.
async fn refusal_answer(r: &Rig, path: &str, text: &str, stream: bool) -> (u16, String, Value) {
    let (status, head, body) = post_head(r.addr, path, &refusal_body(path, text, stream), &[]).await;
    if !stream || status != 200 {
        return (status, head, serde_json::from_str(&body).unwrap_or_else(|e| panic!("{path}: {e}: {body}")));
    }
    let data: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    let err = match path {
        "/v1/chat/completions" => {
            assert_eq!(data.last(), Some(&"[DONE]"), "{body}");
            data[data.len() - 2]
        }
        _ => {
            let ev: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
            assert_eq!(ev.last(), Some(&"error"), "{path}: the stream ends with the error event: {body}");
            data.last().copied().unwrap_or("")
        }
    };
    (status, head, serde_json::from_str(err).unwrap_or_else(|e| panic!("{path}: {e}: {err}")))
}

/// The type and code of an error object as each route writes it: Anthropic's `{"type": "error", "error": {"type", "message"}}`,
/// OpenAI's `{"error": {"message", "type", "param", "code"}}`, the Responses stream's error event `{"type": "error", "code", "message"}`.
fn type_code_message(path: &str, stream: bool, v: &Value) -> (String, Value, String) {
    let e = if path == "/v1/responses" && stream { v } else { &v["error"] };
    if path == "/v1/messages" {
        assert_eq!(v["type"], "error", "{v}");
    }
    let kind = if path == "/v1/responses" && stream { "".to_string() } else { e["type"].as_str().unwrap_or("").to_string() };
    (kind, e["code"].clone(), e["message"].as_str().unwrap_or("").to_string())
}

const ROUTES: [&str; 3] = ["/v1/messages", "/v1/chat/completions", "/v1/responses"];

/// A prompt past what the engine can hold (its context, or its pool: the engine's own limits, below the window it says at HELLO) is
/// the client's to shorten: 400 `invalid_request_error` on every route, Anthropic's "prompt is too long" wording that clients compacting a
/// conversation match (the engine's context in Anthropic's whole form, "N tokens > M maximum", as the front's own check), and OpenAI's
/// `context_length_exceeded` on chat and Responses. Streamed the same: the engine's answer comes before the stream's headers. Never 500,
/// which clients retry.
#[tokio::test]
async fn a_prompt_past_what_the_engine_holds_is_400_prompt_too_long_on_every_route() {
    let r = rig_version("refuse-long", crate::protocol::VERSION_REFUSE).await;
    for why in ["too_long", "memory"] {
        for path in ROUTES {
            for stream in [false, true] {
                let (status, _, v) = refusal_answer(&r, path, &format!("MOCK_REFUSE {why}"), stream).await;
                assert_eq!(status, 400, "{why} {path} stream {stream}: {v}");
                let (kind, code, msg) = type_code_message(path, false, &v);
                assert!(msg.starts_with("prompt is too long:"), "{why} {path} stream {stream}: {v}");
                if why == "too_long" {
                    let n: Vec<&str> = msg["prompt is too long: ".len()..].split(' ').collect();
                    assert!(n.len() == 5 && n[0].parse::<u32>().is_ok() && n[1] == "tokens" && n[2] == ">" && n[3].parse::<u32>().is_ok() && n[4] == "maximum", "{msg}");
                }
                assert_eq!(kind, "invalid_request_error", "{why} {path} stream {stream}: {v}");
                if path != "/v1/messages" {
                    assert_eq!(code, json!("context_length_exceeded"), "{why} {path} stream {stream}: {v}");
                }
            }
        }
    }
}

/// A request the engine will never run as sent (here a sampling value out of its range) is 400 `invalid_request_error` on every route
/// with the engine's reason, streamed or not.
#[tokio::test]
async fn a_request_the_engine_refuses_for_good_is_400_on_every_route() {
    let r = rig_version("refuse-input", crate::protocol::VERSION_REFUSE).await;
    for path in ROUTES {
        for stream in [false, true] {
            let (status, _, v) = refusal_answer(&r, path, "MOCK_REFUSE input", stream).await;
            assert_eq!(status, 400, "{path} stream {stream}: {v}");
            let (kind, code, msg) = type_code_message(path, false, &v);
            assert_eq!(msg, "bad sampling parameters", "{path} stream {stream}: {v}");
            match path {
                "/v1/responses" => assert_eq!((kind.as_str(), code), ("invalid_request_error", json!("invalid_request_error")), "{v}"),
                "/v1/chat/completions" => assert_eq!((kind.as_str(), code), ("invalid_request_error", json!(400)), "{v}"),
                _ => assert_eq!(kind, "invalid_request_error", "{v}"),
            }
        }
    }
}

/// A request the engine cannot run now (it is stopping) may run later: 503 with Retry-After, Anthropic's `overloaded_error` on
/// /v1/messages, `server_error` on the OpenAI routes, streamed or not (SDKs retry a 503; an error event inside a 200 they do not).
#[tokio::test]
async fn a_request_the_engine_cannot_run_now_is_503_with_retry_after() {
    let r = rig_version("refuse-stop", crate::protocol::VERSION_REFUSE).await;
    for path in ROUTES {
        for stream in [false, true] {
            let (status, head, v) = refusal_answer(&r, path, "MOCK_REFUSE stopping", stream).await;
            assert_eq!(status, 503, "{path} stream {stream}: {v}");
            assert!(head.to_ascii_lowercase().contains("retry-after:"), "{path} stream {stream}: {head}");
            let (kind, _, msg) = type_code_message(path, false, &v);
            assert_eq!(msg, "the server is stopping", "{path} stream {stream}: {v}");
            match path {
                "/v1/messages" => assert_eq!(kind, "overloaded_error", "{v}"),
                _ => assert_eq!(kind, "server_error", "{path}: {v}"),
            }
        }
    }
}

/// A reply the engine's stop cut after it had begun (DONE `Cancelled` with its tail, a cancel the front never sent) is no whole reply:
/// the client may send the request again. Whole: 503 with Retry-After on every route. Streamed: what was sent went out under the 200,
/// and the stream ends with the error event. Never a finished reply ("stop", "end_turn") holding a cut answer.
#[tokio::test]
async fn a_reply_the_engines_stop_cut_is_503_never_a_finished_reply() {
    let r = rig_version("stop-cut", crate::protocol::VERSION_REFUSE).await;
    for path in ROUTES {
        let (status, head, v) = refusal_answer(&r, path, "MOCK_STOP_AFTER 3", false).await;
        assert_eq!(status, 503, "{path}: {v}");
        assert!(head.to_ascii_lowercase().contains("retry-after:"), "{path}: {head}");
        let (kind, _, msg) = type_code_message(path, false, &v);
        assert!(msg.starts_with("the engine stopped before the end of the reply"), "{path}: {v}");
        assert_eq!(kind, if path == "/v1/messages" { "overloaded_error" } else { "server_error" }, "{path}: {v}");
        let (status, _, v) = refusal_answer(&r, path, "MOCK_STOP_AFTER 3", true).await;
        assert_eq!(status, 200, "{path}: the first ids opened the stream: {v}");
        assert!(type_code_message(path, true, &v).2.starts_with("the engine stopped before the end of the reply"), "{path}: {v}");
    }
}

/// The end of a whole stream on each route: Anthropic's `message_stop`, the Responses API's `response.completed` (or `incomplete`, at
/// max_output_tokens), chat's `[DONE]` after its finish.
fn stream_ended(path: &str, body: &str) -> bool {
    match path {
        "/v1/messages" => body.contains("event: message_stop"),
        "/v1/responses" => body.contains("event: response.completed") || body.contains("event: response.incomplete"),
        _ => body.trim_end().ends_with("data: [DONE]") && body.contains("\"finish_reason\":\"stop\""),
    }
}

/// A streamed reply that runs opens its stream at its first ids, not at FIRST_EVENT_WAIT: the mock sends its first id at once, then one
/// every 60 ms; the headers come long before the reply ends, and well inside the bound.
#[tokio::test]
async fn a_stream_opens_at_its_first_ids_not_at_the_bound() {
    let r = rig_slow("first-ids", Duration::from_millis(60)).await;
    for path in ROUTES {
        let (status, head_s, total_s, body) = post_timed(r.addr, path, &refusal_body(path, "MOCK_LONG 3", true)).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert!(stream_ended(path, &body), "{path}: the whole reply streamed: {body}");
        assert!(head_s < 0.5 && total_s > 1.0, "{path}: headers at {head_s:.3} s, the reply's end at {total_s:.3} s");
    }
}

/// A request whose first event comes after FIRST_EVENT_WAIT (here a prefill of about 3 s) still streams: the headers go at the bound,
/// before its first id, and the whole reply follows in the stream.
#[tokio::test]
async fn a_stream_that_waits_past_the_bound_opens_at_the_bound_and_streams() {
    // the prompt's size on this route, from a mock without prefill time; then a mock that takes about 3 s for it
    let fast = rig_prefill("wait-size", 0.0).await;
    let (status, body) = post(fast.addr, "/v1/chat/completions", &refusal_body("/v1/chat/completions", "MOCK_LONG 4", false), &[]).await;
    assert_eq!(status, 200, "{body}");
    let n = serde_json::from_str::<Value>(&body).unwrap()["usage"]["prompt_tokens"].as_f64().unwrap();
    drop(fast);
    let r = rig_prefill("wait", n / 3.0).await;
    let (status, head_s, total_s, body) = post_timed(r.addr, "/v1/chat/completions", &refusal_body("/v1/chat/completions", "MOCK_LONG 4", true)).await;
    assert_eq!(status, 200, "{body}");
    assert!(stream_ended("/v1/chat/completions", &body), "the whole reply streamed: {body}");
    let bound = super::recipe_routes::FIRST_EVENT_WAIT.as_secs_f64();
    assert!(head_s >= bound - 0.05 && head_s < bound + 1.0 && total_s > 2.5, "headers at {head_s:.3} s (the bound {bound} s), the reply's end at {total_s:.3} s");
}

/// An engine of the older protocol (version 6) says `Error` for every request it will not run: the front-end cannot tell a refusal from a
/// failure there and answers 500 as before, with the engine's text.
#[tokio::test]
async fn an_engine_of_version_6_ends_a_refused_request_as_an_error() {
    let r = rig_version("refuse-v6", crate::protocol::VERSION_WAIT).await;
    assert_eq!(r.app.engine.info().unwrap().version, crate::protocol::VERSION_WAIT);
    for path in ROUTES {
        let (status, _, v) = refusal_answer(&r, path, "MOCK_REFUSE input", false).await;
        assert_eq!(status, 500, "{path}: {v}");
        assert_eq!(type_code_message(path, false, &v).2, "bad sampling parameters", "{path}: {v}");
    }
}

/// One request on `route` (chat, messages or responses) with thinking on or off and the sampling fields of `extra`, in each
/// protocol's own spelling of the thinking switch.
fn sampling_ask(route: &str, thinking: bool, extra: &Value) -> (&'static str, Value) {
    let (path, mut b) = match route {
        "chat" => ("/v1/chat/completions", json!({"model": "m", "max_tokens": 20, "thinking": {"type": if thinking { "enabled" } else { "disabled" }},
            "messages": [{"role": "user", "content": "hello"}]})),
        "messages" => ("/v1/messages", json!({"model": "m", "max_tokens": 2000,
            "thinking": if thinking { json!({"type": "enabled", "budget_tokens": 1024}) } else { json!({"type": "disabled"}) },
            "messages": [{"role": "user", "content": "hello"}]})),
        _ => ("/v1/responses", json!({"model": "m", "max_output_tokens": 20, "reasoning": {"effort": if thinking { "high" } else { "none" }}, "input": "hello"})),
    };
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    (path, b)
}

/// The engine's (temperature, top_p) of every request the mock was sent, in thousandths.
fn sampled(r: &Rig) -> Vec<(u32, u32)> {
    r.seen.lock().unwrap().iter()
        .filter_map(|s| if let crate::mock::Seen::Submit { temperature_milli, top_p_milli, .. } = s { Some((*temperature_milli, *top_p_milli)) } else { None })
        .collect()
}

const SAMPLING_ROUTES: [&str; 3] = ["chat", "messages", "responses"];

/// DeepSeek's thinking mode takes no temperature (api-docs.deepseek.com/guides/thinking_mode: "setting these parameters will not
/// trigger an error but will also have no effect"; deepseek-recipe validation.rs: "The temperature is 1.0 in thinking mode"): a
/// request with thinking on samples at 1.0 whatever temperature it names, on every route, and is not refused.
#[tokio::test]
async fn thinking_samples_at_temperature_one_on_every_route() {
    for route in SAMPLING_ROUTES {
        let r = rig(&format!("think-t-{route}"), None, false).await;
        let (path, b) = sampling_ask(route, true, &json!({"temperature": 0.3}));
        whole(r.addr, path, &b).await;
        assert_eq!(sampled(&r), vec![(1000, 1000)], "{route}: top_p the server's default, DeepSeek's 1.0");
    }
}

/// deepseek-flash's top_p in thinking mode: "the effective range is 0.95 – 1.0; values below 0.95 are treated as 0.95" (the
/// thinking-mode guide; deepseek-recipe's `ModelVersion::resolve_top_p`). On every route; the Responses object echoes the
/// values the request named (OpenAI's Response.temperature / top_p, deepseek-recipe's echo), not the sampled ones.
#[tokio::test]
async fn thinking_raises_top_p_to_its_floor_on_every_route() {
    for route in SAMPLING_ROUTES {
        let r = rig(&format!("think-p-{route}"), None, false).await;
        let (path, b) = sampling_ask(route, true, &json!({"top_p": 0.5, "temperature": 0.3}));
        let v = whole(r.addr, path, &b).await;
        assert_eq!(sampled(&r), vec![(1000, 950)], "{route}");
        if route == "responses" {
            assert_eq!((v["temperature"].as_f64(), v["top_p"].as_f64()), (Some(0.3), Some(0.5)), "{v}");
        }
        let (path, b) = sampling_ask(route, true, &json!({"top_p": 0.97}));
        whole(r.addr, path, &b).await;
        assert_eq!(sampled(&r)[1], (1000, 970), "{route}: a top_p inside the range is the request's");
    }
}

/// deepseek-flash outside thinking mode: top_p "is fixed at 1.0 and your value is ignored", the temperature is the request's (0 is
/// greedy, the reference sampler's T == 0), and a request that names none gets the server's default temperature.
#[tokio::test]
async fn without_thinking_top_p_is_one_and_the_temperature_is_the_requests() {
    for route in SAMPLING_ROUTES {
        let r = rig_with(&format!("nothink-{route}"), None, false, |c| c.default_temperature = 0.6).await;
        for extra in [json!({"top_p": 0.5, "temperature": 0.3}), json!({"temperature": 0}), json!({})] {
            let (path, b) = sampling_ask(route, false, &extra);
            whole(r.addr, path, &b).await;
        }
        assert_eq!(sampled(&r), vec![(300, 1000), (0, 1000), (600, 1000)], "{route}");
    }
}

/// top_p 0 is outside DeepSeek's range, "> 0 and <= 1" (api-docs.deepseek.com/api/create-chat-completion; deepseek-recipe
/// validation.rs "the valid range of top_p is (0, 1.0]"): refused with that 400 on every route, thinking on or off, never a
/// switch to greedy sampling (temperature 0 is that switch); nothing reaches the engine.
#[tokio::test]
async fn top_p_zero_is_refused_on_every_route() {
    for route in SAMPLING_ROUTES {
        let r = rig(&format!("topp0-{route}"), None, false).await;
        for thinking in [false, true] {
            let (path, b) = sampling_ask(route, thinking, &json!({"top_p": 0}));
            let (status, text) = post(r.addr, path, &b, &[]).await;
            assert_eq!(status, 400, "{route} thinking {thinking}: {text}");
            assert!(text.contains("Invalid top_p value, the valid range of top_p is (0, 1.0]"), "{route}: {text}");
        }
        assert!(sampled(&r).is_empty(), "{route}");
    }
}

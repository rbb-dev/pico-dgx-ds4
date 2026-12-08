//! Loop Repair (repair.rs): the real router against the mock engine, with the loop guard on. The mock's `MOCK_THINK_LOOP` loops inside
//! a thinking reply's reasoning and answers once the prompt ends the reasoning; `MOCK_THINK_LOOP_TWICE` loops in that answer too;
//! `MOCK_THINK_LOOP_GONE` drops the conversation once the looping run is cancelled. Every path a reply can take is here: the three
//! routes, streamed and whole, text and images (rows and pixels), a request that continued an entry or carried its whole prompt, an
//! engine of the older protocol, the entry gone before the follow-up, a seed and the ablated weights.

use super::*;
use crate::mock::{MockConfig, Seen};
use crate::protocol::{FLAG_IMAGES, FLAG_PIXELS, VERSION_PREFIX, VERSION_REFUSE};
use crate::vision::VisionKind;
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const ANSWER: &str = "Mock answer after the closed reasoning.";

struct Rig {
    app: Arc<App>,
    addr: std::net::SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    path: PathBuf,
    server: tokio::task::JoinHandle<()>,
    mock: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.abort();
        self.mock.abort();
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The front-end with the loop guard on and Loop Repair `repair`, over a local TCP port, connected to the mock engine (text only),
/// which sends an id a millisecond: as a real engine does, it sees the guard's cancel a few ids later.
async fn rig(tag: &str, repair: bool) -> Rig {
    rig_with(tag, repair, true, None, TOKEN_DELAY).await
}

const TOKEN_DELAY: Duration = Duration::from_millis(1);

/// `rig` with the protocol choice (`prefix` false: `--no-prefix`, version 4), with `vision` a stand-in encoder (the media worker
/// for `VisionKind::Engine`'s pixels, the container for its rows) and the tokenizer with the image placeholder, and the mock's delay
/// between ids (zero: it runs on long past the guard's cancel).
async fn rig_with(tag: &str, repair: bool, prefix: bool, vision: Option<VisionKind>, delay: Duration) -> Rig {
    rig_full(tag, repair, prefix, vision, delay, 1 << 20).await
}

/// `rig_with` with the mock engine's context window `max_context` tokens.
async fn rig_full(tag: &str, repair: bool, prefix: bool, vision: Option<VisionKind>, delay: Duration, max_context: u32) -> Rig {
    rig_versioned(tag, repair, prefix, vision, delay, max_context, VERSION_PREFIX).await
}

/// `rig_full` with the mock engine speaking up to protocol version `version`.
async fn rig_versioned(tag: &str, repair: bool, prefix: bool, vision: Option<VisionKind>, delay: Duration, max_context: u32, version: u32) -> Rig {
    let tok = if vision.is_some() { super::pixels_test::tokenizer() } else { Arc::new(crate::tokenizer::synthetic::tokenizer()) };
    let path = std::env::temp_dir().join(format!("dsfront-repair-{}-{tag}.sock", std::process::id()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mcfg = MockConfig {
        socket: path.clone(),
        tok: tok.clone(),
        delay,
        prefill_tok_per_s: 0.0,
        max_context,
        version,
        seen: Some(seen.clone()),
    };
    let mock = tokio::spawn(crate::mock::run(mcfg));
    let engine = EngineClient::start_with(path.clone(), prefix);
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some(), "the front-end did not connect to the mock engine");
    let mut cfg = ServerConfig { loop_guard: Some(Default::default()), loop_repair: repair, ..super::tests::cfg() };
    if let Some(kind) = vision {
        let (waddr, _) = super::pixels_test::worker(kind == VisionKind::Engine).await;
        cfg.vision = kind;
        match kind {
            VisionKind::Engine => cfg.media_addr = Some(waddr),
            VisionKind::Container => cfg.vision_addr = Some(waddr),
        }
    }
    let app = App::new(cfg, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    Rig { app, addr, seen, path, server, mock }
}

/// POST `path` with `body`; the answer's status line and body text.
async fn post(addr: std::net::SocketAddr, path: &str, body: Value) -> (String, String) {
    let body = body.to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), s.read_to_end(&mut got)).await.expect("no answer within 30 s").unwrap();
    let text = String::from_utf8_lossy(&got).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    (head.lines().next().unwrap_or("").to_string(), body.to_string())
}

fn chat_body(user: &str, stream: bool) -> Value {
    json!({"messages": [{"role": "user", "content": user}], "thinking": {"type": "enabled"}, "max_tokens": 2000, "stream": stream})
}

/// The `data:` payloads of a streamed answer (chunked transfer framing between them is skipped: only JSON lines are kept).
fn sse(body: &str) -> Vec<Value> {
    body.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| serde_json::from_str(d).ok()).collect()
}

fn reasoning_and_answer(v: &Value) -> (String, String) {
    let m = &v["choices"][0]["message"];
    (m["reasoning_content"].as_str().unwrap_or("").to_string(), m["content"].as_str().unwrap_or("").to_string())
}

/// The stream ends so far by who ended them: [client, front, loop guard, engine] (App::ends, the "stream ended by" lines). The count
/// comes a moment after the answer (the request's task writes it after its last frame): read until it stops at `want` or 2 s pass.
async fn ends_reach(r: &Rig, want: [u64; 4]) -> [u64; 4] {
    let read = || -> [u64; 4] { std::array::from_fn(|i| r.app.ends[i].load(Ordering::Relaxed)) };
    for _ in 0..100 {
        if read() == want {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    read()
}

/// The prompt lengths the mock engine saw, in order.
fn prompt_lens(r: &Rig) -> Vec<usize> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Submit { n_prompt, .. } = s { Some(*n_prompt) } else { None }).collect()
}

/// Every SUBMIT the mock engine saw, in order.
fn submits(r: &Rig) -> Vec<Seen> {
    r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Submit { .. })).cloned().collect()
}

/// The image parts the mock engine saw, in order.
fn image_parts(r: &Rig) -> Vec<Vec<u8>> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Images { part, .. } = s { Some(part.clone()) } else { None }).collect()
}

/// A user turn with `text` and an image (the stand-in workers read its size from the URL).
fn user_with_image(text: &str) -> Value {
    json!({"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": super::pixels_test::image_url(5, 7, 3)}}]})
}

/// The streamed chat answer's reasoning, answer and finish reasons.
fn streamed(body: &str) -> (String, String, Vec<String>) {
    let (mut reasoning, mut answer, mut finishes) = (String::new(), String::new(), Vec::new());
    for ev in sse(body) {
        for c in ev["choices"].as_array().into_iter().flatten() {
            let d = &c["delta"];
            reasoning.push_str(d["reasoning_content"].as_str().unwrap_or(""));
            answer.push_str(d["content"].as_str().unwrap_or(""));
            if let Some(f) = c["finish_reason"].as_str() {
                finishes.push(f.to_string());
            }
        }
    }
    (reasoning, answer, finishes)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn off_a_reasoning_loop_ends_the_reply_as_before() {
    let r = rig("off", false).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP", false)).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let (reasoning, answer) = reasoning_and_answer(&v);
    assert!(reasoning.contains("The final answer."), "{v}");
    assert!(answer.is_empty(), "no answer without Loop Repair: {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(r.app.repair.json()["repaired"], 0);
    // the end is the loop guard's, not the engine's "cancelled" (which is what the engine reports after the guard's cancel)
    assert_eq!(ends_reach(&r, [0, 0, 1, 0]).await, [0, 0, 1, 0], "one end, by the loop guard");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn on_a_reasoning_loop_ends_the_reasoning_and_the_model_answers() {
    let r = rig("on", true).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP", false)).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let (reasoning, answer) = reasoning_and_answer(&v);
    assert!(reasoning.contains("The final answer."), "what was streamed stays: {v}");
    assert_eq!(answer, ANSWER, "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let u = &v["usage"];
    let (completion, reasoning_tokens) = (u["completion_tokens"].as_u64().unwrap(), u["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap());
    assert!(completion > reasoning_tokens && reasoning_tokens > 0, "both parts counted: {u}");
    assert_eq!(r.app.repair.json()["repaired"], 1);
    // a repaired reply ends once, by the engine's own end of the follow-up: the guard's cut and the follow-up are not ends
    assert_eq!(ends_reach(&r, [0, 0, 0, 1]).await, [0, 0, 0, 1], "one end, by the engine");
    // the follow-up continues the conversation the engine holds: it names that entry and carries only what follows it, </think>
    // (and the last reasoning id when the engine held none past it), on the same session, at top_p 1.0; the prompt it makes is the
    // request's, the reasoning the client got, </think>
    let s = submits(&r);
    assert_eq!(s.len(), 2, "{s:?}");
    let (Seen::Submit { session: s0, n_prompt: n0, top_p_milli: p0, .. }, Seen::Submit { session: s1, prefix, n_prompt: n1, base, top_p_milli: p1, .. }) = (&s[0], &s[1]) else { unreachable!() };
    assert_eq!((s0, base), (s1, &0), "the same session, no fork: {s:?}");
    let (_, n_prefix) = prefix.expect("the follow-up names the entry the engine holds");
    assert!(*n1 <= 2, "{s:?}");
    assert_eq!(n_prefix as usize + n1, n0 + reasoning_tokens as usize + 1, "the prompt, the reasoning the client got, </think>: {s:?}");
    assert_eq!((*p0, *p1), (1000, 1000), "the request's top_p (1.0 by default) and the follow-up's: {s:?}");
}

/// A repaired reply with log-probabilities: the model's own tokens have theirs, the reasoning's before the repair and the answer's of
/// the follow-up (which asks for them too); the `</think>` written in between has none, and breaks neither list.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_repaired_reply_keeps_its_logprobs() {
    let r = rig("onlogprobs", true).await;
    let mut b = chat_body("MOCK_THINK_LOOP", false);
    b["logprobs"] = json!(true);
    b["top_logprobs"] = json!(2);
    let (status, body) = post(r.addr, "/v1/chat/completions", b).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let (reasoning, answer) = reasoning_and_answer(&v);
    assert_eq!((answer.as_str(), &r.app.repair.json()["repaired"]), (ANSWER, &json!(1)), "{v}");
    let bytes = |k: &str| -> Vec<u8> {
        v["choices"][0]["logprobs"][k].as_array().into_iter().flatten().flat_map(|t| t["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8)).collect()
    };
    assert_eq!(String::from_utf8_lossy(&bytes("content")), answer, "the answer's");
    assert_eq!(String::from_utf8_lossy(&bytes("reasoning_content")), reasoning, "the reasoning's");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn on_a_streamed_reply_goes_from_reasoning_to_the_answer() {
    let r = rig("stream", true).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP", true)).await;
    assert!(status.contains("200"), "{status} {body}");
    let (reasoning, answer, finishes) = streamed(&body);
    assert!(reasoning.contains("The final answer."), "{body}");
    assert_eq!(answer, ANSWER, "{body}");
    assert!(!answer.contains("</think>") && !reasoning.contains("</think>"), "the marker is never text");
    assert_eq!(finishes, vec!["stop"], "one finish: {body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn on_the_anthropic_and_responses_routes_answer_too() {
    let r = rig("raw", true).await;
    let (status, body) = post(r.addr, "/v1/messages", json!({"model": "m", "max_tokens": 2000, "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "MOCK_THINK_LOOP"}]})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let blocks = v["content"].as_array().unwrap();
    let text: String = blocks.iter().filter(|b| b["type"] == "text").map(|b| b["text"].as_str().unwrap_or("")).collect();
    let thinking: String = blocks.iter().filter(|b| b["type"] == "thinking").map(|b| b["thinking"].as_str().unwrap_or("")).collect();
    assert_eq!(text, ANSWER, "{v}");
    assert!(thinking.contains("The final answer."), "{v}");
    let (status, body) = post(r.addr, "/v1/responses", json!({"model": "m", "input": "MOCK_THINK_LOOP", "reasoning": {"effort": "high"}, "max_output_tokens": 2000})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let out: String = v["output"].as_array().unwrap().iter().filter(|o| o["type"] == "message")
        .flat_map(|o| o["content"].as_array().cloned().unwrap_or_default()).map(|c| c["text"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(out, ANSWER, "{v}");
    assert_eq!(r.app.repair.json()["repaired"], 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_that_loops_ends_as_before_and_a_loop_in_the_answer_is_not_repaired() {
    let r = rig("twice", true).await;
    let (_, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP_TWICE", false)).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    let (_, answer) = reasoning_and_answer(&v);
    assert!(answer.starts_with("Again and again."), "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(r.app.repair.json()["repaired"], 1, "one repair at most");
    assert_eq!(r.app.repair.json()["still_looped"], 1);
    // looped again after the repair: the loop guard ended it
    assert_eq!(ends_reach(&r, [0, 0, 1, 0]).await, [0, 0, 1, 0], "one end, by the loop guard");
    // MOCK_LOOP loops after its reasoning ended: the answer phase, never repaired
    let (_, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_LOOP", false)).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(reasoning_and_answer(&v).1.contains("Let me think about this again."), "{v}");
    assert_eq!(r.app.repair.json()["repaired"], 1);
    assert_eq!(ends_reach(&r, [0, 0, 2, 0]).await, [0, 0, 2, 0], "a loop in the answer: the loop guard again");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_looped_span_in_the_history_is_cut_before_the_engine_reads_it() {
    let looped = format!("I checked the worker. {}", "The final answer. ".repeat(40));
    let body = |user: &str| json!({"messages": [
        {"role": "user", "content": "check the worker"},
        {"role": "assistant", "content": "Done.", "reasoning_content": looped},
        {"role": "user", "content": user}], "thinking": {"type": "enabled"}, "max_tokens": 50,
        // with tools every earlier turn's reasoning is rendered (encoding.rs: drop_thinking only without tools), as in Kilo's requests
        "tools": [{"type": "function", "function": {"name": "run", "description": "Run", "parameters": {"type": "object", "properties": {}}}}]});
    let off = rig("clean-off", false).await;
    post(off.addr, "/v1/chat/completions", body("MOCK_RAW ok")).await;
    let on = rig("clean-on", true).await;
    post(on.addr, "/v1/chat/completions", body("MOCK_RAW ok")).await;
    let (a, b) = (prompt_lens(&off), prompt_lens(&on));
    assert!(b[0] < a[0], "the loop's lines were not sent: {a:?} vs {b:?}");
    assert_eq!(on.app.repair.json()["cleaned"], 1);
    assert_eq!(off.app.repair.json()["cleaned"], 0);
}

/// A request with an image goes through the encoder; its follow-up carries its whole prompt (+ the reasoning + </think>) and the
/// same images, byte for byte, as every request with images does: what the engine may compute again can be an image's. Both encoders,
/// whole and streamed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_with_images_is_repaired_with_its_images() {
    for (kind, tag) in [(VisionKind::Container, "img-rows"), (VisionKind::Engine, "img-pixels")] {
        let r = rig_with(tag, true, true, Some(kind), TOKEN_DELAY).await;
        let body = |stream: bool| json!({"messages": [user_with_image("MOCK_THINK_LOOP")], "thinking": {"type": "enabled"}, "max_tokens": 2000, "stream": stream});
        let (status, b) = post(r.addr, "/v1/chat/completions", body(false)).await;
        assert!(status.contains("200"), "{tag}: {status} {b}");
        let v: Value = serde_json::from_str(&b).unwrap();
        let (reasoning, answer) = reasoning_and_answer(&v);
        assert!(reasoning.contains("The final answer."), "{tag}: {v}");
        assert_eq!(answer, ANSWER, "{tag}: {v}");
        let reasoning_tokens = v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap() as usize;
        let s = submits(&r);
        assert_eq!(s.len(), 2, "{tag}: {s:?}");
        let (Seen::Submit { session: s0, n_prompt: n0, images: i0, flags: f0, .. }, Seen::Submit { session: s1, prefix, n_prompt: n1, images: i1, flags: f1, .. }) = (&s[0], &s[1]) else { unreachable!() };
        assert_eq!(s0, s1, "{tag}: the same session");
        assert_eq!((prefix, i0, i1), (&None, &true, &true), "{tag}: whole, with its images: {s:?}");
        assert_eq!(*n1, n0 + reasoning_tokens + 1, "{tag}: the prompt, the reasoning the client got, </think>: {s:?}");
        let kind_flag = if kind == VisionKind::Engine { FLAG_PIXELS } else { FLAG_IMAGES };
        assert!(f0 & kind_flag != 0 && f1 & kind_flag != 0, "{tag}: {s:?}");
        let parts = image_parts(&r);
        assert_eq!(parts.len(), 2, "{tag}");
        assert_eq!(parts[0], parts[1], "{tag}: the same images, byte for byte");
        assert_eq!(r.app.repair.json()["repaired"], 1, "{tag}");
        // streamed
        let (status, b) = post(r.addr, "/v1/chat/completions", body(true)).await;
        assert!(status.contains("200"), "{tag}: {status} {b}");
        let (reasoning, answer, finishes) = streamed(&b);
        assert!(reasoning.contains("The final answer."), "{tag}: {b}");
        assert_eq!(answer, ANSWER, "{tag}: {b}");
        assert_eq!(finishes, vec!["stop"], "{tag}: {b}");
        assert_eq!(r.app.repair.json()["repaired"], 2, "{tag}");
    }
}

/// The raw routes take the same path for an image: /v1/messages streamed and /v1/responses whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_image_request_on_the_raw_routes_is_repaired() {
    let r = rig_with("img-raw", true, true, Some(VisionKind::Engine), TOKEN_DELAY).await;
    // the raw routes decode the base64: a valid one the stand-in worker still reads as a 5 x 7 image (tag 300)
    let url = super::pixels_test::image_url(5, 7, 300);
    let data = url.rsplit_once("base64,").unwrap().1.to_string();
    assert_eq!(data.len() % 4, 0, "{data}");
    let (status, body) = post(r.addr, "/v1/messages", json!({"model": "m", "max_tokens": 2000, "stream": true, "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "MOCK_THINK_LOOP"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]}]})).await;
    assert!(status.contains("200"), "{status} {body}");
    let text: String = body.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter(|e| e["type"] == "content_block_delta" && e["delta"]["type"] == "text_delta").map(|e| e["delta"]["text"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(text, ANSWER, "{body}");
    let (status, body) = post(r.addr, "/v1/responses", json!({"model": "m", "reasoning": {"effort": "high"}, "max_output_tokens": 2000,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "MOCK_THINK_LOOP"}, {"type": "input_image", "image_url": url}]}]})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let out: String = v["output"].as_array().unwrap().iter().filter(|o| o["type"] == "message")
        .flat_map(|o| o["content"].as_array().cloned().unwrap_or_default()).map(|c| c["text"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(out, ANSWER, "{v}");
    assert_eq!(r.app.repair.json()["repaired"], 2);
    assert!(submits(&r).iter().all(|s| matches!(s, Seen::Submit { images: true, prefix: None, .. })), "every request and follow-up with its images");
}

/// `--no-prefix` (the front-end says version 4; DONEs carry no entry): the follow-up carries its whole prompt, the ids it generated
/// as they were sampled (never their text tokenised again) and </think>.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_no_prefix_the_follow_up_carries_the_whole_prompt() {
    let r = rig_with("v4", true, false, None, TOKEN_DELAY).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP", false)).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reasoning_and_answer(&v).1, ANSWER, "{v}");
    let reasoning_tokens = v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap() as usize;
    let s = submits(&r);
    assert_eq!(s.len(), 2, "{s:?}");
    let (Seen::Submit { n_prompt: n0, .. }, Seen::Submit { prefix, n_prompt: n1, .. }) = (&s[0], &s[1]) else { unreachable!() };
    assert_eq!((prefix, *n1), (&None, n0 + reasoning_tokens + 1), "{s:?}");
}

/// A later turn continues its entry (a prefix); the engine drops the conversation after the looping run's DONE, so the follow-up that
/// names it is answered `PrefixGone`, and it goes again whole: the prompt tokenised, the generated ids as sampled, </think>. The
/// client gets one reply with its answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn when_the_engine_lost_the_conversation_the_follow_up_goes_whole() {
    let r = rig("gone", true).await;
    let turn = |msgs: Value| json!({"messages": msgs, "thinking": {"type": "enabled"}, "max_tokens": 2000});
    let (_, body) = post(r.addr, "/v1/chat/completions", turn(json!([{"role": "user", "content": "MOCK_RAW hello"}]))).await;
    let first: Value = serde_json::from_str(&body).unwrap();
    let said = reasoning_and_answer(&first).1;
    let (status, body) = post(r.addr, "/v1/chat/completions", turn(json!([{"role": "user", "content": "MOCK_RAW hello"},
        {"role": "assistant", "content": said}, {"role": "user", "content": "MOCK_THINK_LOOP_GONE"}]))).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let (reasoning, answer) = reasoning_and_answer(&v);
    assert!(reasoning.contains("The final answer."), "{v}");
    assert_eq!(answer, ANSWER, "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let s = submits(&r);
    assert_eq!(s.len(), 4, "the first turn, the second (a prefix), the follow-up (a prefix: gone), the follow-up whole: {s:?}");
    assert!(matches!(s[1], Seen::Submit { prefix: Some(_), .. }), "the second turn continued its entry: {s:?}");
    assert!(matches!(s[2], Seen::Submit { prefix: Some(_), n_prompt: 1..=2, .. }), "{s:?}");
    assert!(matches!(s[3], Seen::Submit { prefix: None, .. }), "{s:?}");
    assert_eq!(r.app.repair.json()["repaired"], 1);
}

/// A seeded request on the ablated weights: the follow-up keeps the weights path and the seed flag, with a seed derived from the
/// client's (the same every time), and samples at top_p 1.0 whatever the request asked (the request itself, thinking on, at 0.95:
/// its 0.9 is below DeepSeek's floor for thinking mode).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_follow_up_keeps_the_seed_and_the_weights_path() {
    let r = rig("seed-ablit", true).await;
    let body = json!({"model": "m-ablit", "messages": [{"role": "user", "content": "MOCK_THINK_LOOP"}], "thinking": {"type": "enabled"},
        "max_tokens": 2000, "seed": 7, "top_p": 0.9});
    let (status, a) = post(r.addr, "/v1/chat/completions", body.clone()).await;
    assert!(status.contains("200"), "{status} {a}");
    let va: Value = serde_json::from_str(&a).unwrap();
    assert_eq!(reasoning_and_answer(&va).1, format!("[ablit] {ANSWER}"), "{va}");
    let (_, b) = post(r.addr, "/v1/chat/completions", body).await;
    let vb: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(reasoning_and_answer(&va), reasoning_and_answer(&vb), "the same seed, the same repaired reply");
    let s = submits(&r);
    let (Seen::Submit { flags: f0, seed: s0, top_p_milli: p0, .. }, Seen::Submit { flags: f1, seed: s1, top_p_milli: p1, .. }) = (&s[0], &s[1]) else { unreachable!() };
    assert!(f0 & FLAG_ABLIT != 0 && f1 & FLAG_ABLIT != 0 && f1 & FLAG_SEED != 0, "{s:?}");
    assert_eq!((*s0, *p0, *p1), (7, 950, 1000), "{s:?}");
    assert_ne!(s1, s0, "a derived seed: {s:?}");
    let Seen::Submit { seed: s3, .. } = &s[3] else { unreachable!() };
    assert_eq!(s3, s1, "derived the same way every time: {s:?}");
}

/// An engine that ran on far past the guard's cut before the cancel took (the mock with no delay sends up to its max_tokens): the
/// follow-up continues after everything it holds, so nothing is computed again, and still carries only the last id and </think>.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_that_ran_on_is_continued_after_all_it_holds() {
    let r = rig_with("ran-on", true, true, None, Duration::ZERO).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP", false)).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reasoning_and_answer(&v).1, ANSWER, "{v}");
    let reasoning_tokens = v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap() as usize;
    let s = submits(&r);
    let (Seen::Submit { n_prompt: n0, .. }, Seen::Submit { prefix: Some((_, n_prefix)), n_prompt: 2, .. }) = (&s[0], &s[1]) else { panic!("{s:?}") };
    assert!(*n_prefix as usize > n0 + reasoning_tokens + super::RESUME_SLACK, "the ids the engine sent past the cut are continued: {s:?}");
}

/// A reasoning loop cut where the request's max_tokens is already used up gets no follow-up: the reply never counts more completion
/// tokens than max_tokens asked for (a follow-up of at least one token went one over), and it ends at its length.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_loop_at_the_end_of_max_tokens_never_goes_over_it() {
    let r = rig("budget", true).await;
    for max_tokens in 150..=200u64 {
        let body = json!({"messages": [{"role": "user", "content": "MOCK_THINK_LOOP"}], "thinking": {"type": "enabled"}, "max_tokens": max_tokens});
        let (status, body) = post(r.addr, "/v1/chat/completions", body).await;
        assert!(status.contains("200"), "{status} {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let completion = v["usage"]["completion_tokens"].as_u64().unwrap();
        assert!(completion <= max_tokens, "max_tokens {max_tokens}: {completion} completion tokens: {v}");
    }
}


/// On the recipe routes the reasoning ends at the model's own `</think>`, not at its spelling: a reasoning loop that writes
/// `</think>` out in plain tokens is still in the reasoning, so Loop Repair closes it and the model answers. Read from the text,
/// the spelling ended the reasoning, Loop Repair refused, and the guard ended the reply in the loop.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reasoning_that_spells_its_end_is_still_repaired() {
    let r = rig("spelledend", true).await;
    let (status, body) = post(r.addr, "/v1/messages", json!({"model": "m", "max_tokens": 2000, "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "MOCK_THINK_LOOP_SPELLED"}]})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let text: String = v["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").map(|b| b["text"].as_str().unwrap_or("")).collect();
    assert_eq!((text.as_str(), &r.app.repair.json()["repaired"]), (ANSWER, &json!(1)), "{v}");
}

/// Loop Repair's follow-up refused by the engine as past what it holds (`MOCK_THINK_LOOP_REFUSED`): the follow-up is the front's own
/// request (the client's prompt, the reasoning it got, `</think>`), so the reply ends as when the follow-up has no room: at its length,
/// with the reasoning the client got, streamed and whole, on every route. Never the client's error "prompt is too long" for a prompt it
/// sent within the limits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_follow_up_the_engine_refuses_ends_the_reply_at_its_length() {
    let r = rig_versioned("refused", true, true, None, TOKEN_DELAY, 1 << 20, VERSION_REFUSE).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP_REFUSED", false)).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let (reasoning, answer) = reasoning_and_answer(&v);
    assert!(reasoning.contains("The final answer.") && answer.is_empty(), "the reasoning the client got, no answer: {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
    let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP_REFUSED", true)).await;
    assert!(status.contains("200") && !body.contains("prompt is too long"), "{status} {body}");
    let (reasoning, answer, finishes) = streamed(&body);
    assert!(reasoning.contains("The final answer.") && answer.is_empty(), "{body}");
    assert_eq!(finishes, vec!["length"], "{body}");
    let (status, body) = post(r.addr, "/v1/messages", json!({"model": "m", "max_tokens": 2000, "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "MOCK_THINK_LOOP_REFUSED"}]})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let thinking: String = v["content"].as_array().unwrap().iter().filter(|b| b["type"] == "thinking").map(|b| b["thinking"].as_str().unwrap_or("")).collect();
    assert!(thinking.contains("The final answer."), "{v}");
    assert_eq!(v["stop_reason"], "max_tokens", "{v}");
    let (status, body) = post(r.addr, "/v1/responses", json!({"model": "m", "input": "MOCK_THINK_LOOP_REFUSED", "reasoning": {"effort": "high"}, "max_output_tokens": 2000, "stream": true})).await;
    assert!(status.contains("200") && !body.contains("prompt is too long") && !body.contains("event: error"), "{status} {body}");
    assert_eq!(r.app.repair.json()["repaired"], 4, "each reply was repaired once; its follow-up refused");
    assert_eq!(prompt_lens(&r).len(), 8, "the looping run and its follow-up, four times");
}

/// A reasoning loop that fills the context window: Loop Repair has no room left for an answer, so the reply ends at its length
/// (as when max_tokens is used up), never "stop" with no answer. The loop's length comes from a wide window; windows around it
/// put the guard's turn on the window's last ids (the mock cannot say which id the guard fired on, so several are tried).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reasoning_loop_that_fills_the_window_ends_at_its_length() {
    let wide = rig("fill-wide", true).await;
    let (_, body) = post(wide.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP", false)).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    let p = v["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    let reasoned = v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap() as usize;
    assert!(reasoned > 0, "the wide window repaired the loop: {v}");
    let mut seen = Vec::new();
    for extra in 0..4 {
        let r = rig_full(&format!("fill-{extra}"), true, true, None, TOKEN_DELAY, (p + reasoned + extra) as u32).await;
        let (status, body) = post(r.addr, "/v1/chat/completions", chat_body("MOCK_THINK_LOOP", false)).await;
        assert!(status.contains("200"), "{status} {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let (_, answer) = reasoning_and_answer(&v);
        let finish = v["choices"][0]["finish_reason"].as_str().unwrap_or("").to_string();
        assert!(finish != "stop" || !answer.is_empty(), "window {}: a stop with no answer: {v}", p + reasoned + extra);
        seen.push((extra, finish, answer.is_empty()));
    }
    assert!(seen.iter().any(|(_, f, empty)| f == "length" && *empty), "{seen:?}");
}

/// A continued answer (DeepSeek's prefix with content) that loops is answer, not reasoning: the guard ends it (stop) and Loop
/// Repair, which closes a looping reasoning, never runs on it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_continued_answer_that_loops_is_not_repaired() {
    let r = rig("contloop", true).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "MOCK_LOOP"},
        {"role": "assistant", "content": "Sure: ", "prefix": true}], "thinking": {"type": "enabled"}, "max_tokens": 2000})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    assert_eq!(r.app.repair.json()["repaired"], 0, "{v}");
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0), 0, "{v}");
}

/// The follow-up that goes whole after the engine lost the conversation tokenises the prompt again: a quoted `</think>` in the user's
/// text stays its characters there, so the follow-up holds as many `</think>` tokens as the same conversation with a neutral text in
/// the quote's place (the template's and the one the repair appends). Tokenised as a whole text, the quote became one more.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_follow_up_sent_whole_keeps_a_quoted_template_token_as_text() {
    let tok = crate::tokenizer::synthetic::tokenizer();
    let think_end = tok.token_id("</think>").unwrap();
    let mut counts = Vec::new();
    for (tag, quote) in [("gone-quoted", "</think>"), ("gone-neutral", "NNNNNNNN")] {
        let r = rig(tag, true).await;
        let turn = |msgs: Value| json!({"messages": msgs, "thinking": {"type": "enabled"}, "max_tokens": 2000});
        let (_, body) = post(r.addr, "/v1/chat/completions", turn(json!([{"role": "user", "content": "MOCK_RAW hello"}]))).await;
        let first: Value = serde_json::from_str(&body).unwrap();
        let said = reasoning_and_answer(&first).1;
        let (status, body) = post(r.addr, "/v1/chat/completions", turn(json!([{"role": "user", "content": "MOCK_RAW hello"},
            {"role": "assistant", "content": said}, {"role": "user", "content": format!("MOCK_THINK_LOOP_GONE {quote} x")}]))).await;
        assert!(status.contains("200"), "{tag}: {status} {body}");
        assert_eq!(r.app.repair.json()["repaired"], 1, "{tag}: {body}");
        let s = submits(&r);
        assert_eq!(s.len(), 4, "{tag}: {s:?}");
        let Seen::Submit { prefix: None, ids, .. } = &s[3] else { panic!("{tag}: the follow-up goes whole: {s:?}") };
        counts.push(ids.iter().filter(|&&x| x == think_end).count());
        if quote == "</think>" {
            assert!(tok.decode(ids).contains("MOCK_THINK_LOOP_GONE </think> x"), "{tag}");
        }
    }
    assert_eq!(counts[0], counts[1], "the quote is its characters in the follow-up: {counts:?}");
}

/// A continued reasoning whose text ends in a typed `</think>` is still the reasoning: its loop is a reasoning loop, which Loop Repair
/// closes, and the model answers. The typed `</think>` is text, never the control token that would close the reasoning at once.
/// The image hold is covered by the image twin below.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_continued_reasoning_that_types_its_end_is_repaired() {
    let r = rig("typedend", true).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "MOCK_THINK_LOOP"},
        {"role": "assistant", "content": "", "reasoning_content": "Checking the worker. </think>", "prefix": true}],
        "thinking": {"type": "enabled"}, "max_tokens": 2000})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(r.app.repair.json()["repaired"], 1, "{v}");
    let (reasoning, answer) = reasoning_and_answer(&v);
    assert!(reasoning.contains("The final answer."), "{v}");
    assert_eq!(answer, ANSWER, "{v}");
}

/// A continued reasoning with an image whose text ends in a typed `</think>` (the image hold): the reply starts in the reasoning
/// (recipe's stage), so the request keeps its images for Loop Repair; the loop is repaired and the follow-up carries the same images,
/// byte for byte. A start read from the prompt's text would put the typed `</think>` in the answer: the images would not be held,
/// the follow-up could not be sent ("the request's images are no longer held"), and the reply would end unrepaired.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_continued_reasoning_with_an_image_that_types_its_end_is_repaired_with_its_images() {
    for (kind, tag) in [(VisionKind::Engine, "typedend-pixels"), (VisionKind::Container, "typedend-rows")] {
        let r = rig_with(tag, true, true, Some(kind), TOKEN_DELAY).await;
        let (status, body) = post(r.addr, "/v1/chat/completions", json!({"messages": [user_with_image("MOCK_THINK_LOOP"),
            {"role": "assistant", "content": "", "reasoning_content": "Checking the worker. </think>", "prefix": true}],
            "thinking": {"type": "enabled"}, "max_tokens": 2000})).await;
        assert!(status.contains("200"), "{tag}: {status} {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(r.app.repair.json()["repaired"], 1, "{tag}: {v}");
        let (reasoning, answer) = reasoning_and_answer(&v);
        assert!(reasoning.contains("The final answer."), "{tag}: {v}");
        assert_eq!(answer, ANSWER, "{tag}: {v}");
        let s = submits(&r);
        assert_eq!(s.len(), 2, "{tag}: the request and its follow-up: {s:?}");
        let (Seen::Submit { session: s0, images: i0, .. }, Seen::Submit { session: s1, prefix, images: i1, .. }) = (&s[0], &s[1]) else { unreachable!() };
        assert_eq!((s0, prefix, i0, i1), (s1, &None, &true, &true), "{tag}: the follow-up goes whole, with its images: {s:?}");
        let parts = image_parts(&r);
        assert_eq!(parts.len(), 2, "{tag}");
        assert_eq!(parts[0], parts[1], "{tag}: the same images, byte for byte");
    }
}

/// A continued answer with an image in thinking mode: its reply is the answer from its first id, so a loop in it is ended by
/// the guard and never repaired, as for text; the request keeps no copy of its images for a repair that cannot come.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_continued_answer_with_an_image_that_loops_is_not_repaired() {
    let r = rig_with("contloop-image", true, true, Some(VisionKind::Engine), TOKEN_DELAY).await;
    let (status, body) = post(r.addr, "/v1/chat/completions", json!({"messages": [user_with_image("MOCK_LOOP"),
        {"role": "assistant", "content": "Sure: ", "prefix": true}], "thinking": {"type": "enabled"}, "max_tokens": 2000})).await;
    assert!(status.contains("200"), "{status} {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    assert_eq!(r.app.repair.json()["repaired"], 0, "{v}");
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0), 0, "{v}");
}

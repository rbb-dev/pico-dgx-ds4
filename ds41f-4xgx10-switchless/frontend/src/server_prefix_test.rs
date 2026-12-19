//! A request that carries only its suffix: the real router against the mock engine on a local socket, with a real TCP client. What
//! the engine saw of each request is the mock's record (`mock::Seen`); what the client got is the HTTP answer.

use super::*;
use crate::mock::{MockConfig, Seen};
use crate::protocol::{read_frame, Frame, HelloEngine, VERSION, VERSION_KEYS, VERSION_LEASE, VERSION_PREFIX, VERSION_PULL, VERSION_REFUSE, VERSION_WAIT};
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpStream, UnixListener};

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

/// The front-end over a local TCP port, connected to a mock engine whose newest protocol version is `mock_version`.
async fn rig(tag: &str, mock_version: u32) -> Rig {
    rig_with(tag, mock_version, true).await
}

/// `rig`, with `prefix` false as `--no-prefix` is: the front-end says version 4 whatever the engine speaks.
async fn rig_with(tag: &str, mock_version: u32, prefix: bool) -> Rig {
    rig_full(tag, mock_version, prefix, 1 << 20).await
}

/// `rig_with`, the mock engine's window `max_context` tokens.
async fn rig_full(tag: &str, mock_version: u32, prefix: bool, max_context: u32) -> Rig {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = std::env::temp_dir().join(format!("dsfront-prefix-{}-{tag}.sock", std::process::id()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cfg = MockConfig {
        socket: path.clone(),
        tok: tok.clone(),
        delay: Duration::ZERO,
        prefill_tok_per_s: 0.0,
        max_context,
        version: mock_version,
        seen: Some(seen.clone()),
        lease_max: crate::mock::MOCK_LEASES,
    };
    let mock = tokio::spawn(crate::mock::run(cfg));
    let engine = EngineClient::start_with(path.clone(), prefix);
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some(), "the front-end did not connect to the mock engine");
    let app = App::new(super::tests::cfg(), tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    Rig { app, addr, seen, path, server, mock }
}

/// One non-streaming chat request; the answer's JSON.
async fn chat(addr: std::net::SocketAddr, messages: Value) -> Value {
    post(addr, json!({"messages": messages, "max_tokens": 300})).await
}

/// A whole chat request body, answered whole (not streamed).
async fn post(addr: std::net::SocketAddr, body: Value) -> Value {
    let body = body.to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(20), s.read_to_end(&mut got)).await.expect("no answer within 20 s").unwrap();
    let text = String::from_utf8_lossy(&got).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    assert!(head.starts_with("HTTP/1.1 200"), "{text}");
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
}

/// A whole chat request body; the answer's status line and body, whatever the status.
async fn post_any(addr: std::net::SocketAddr, body: Value) -> (String, String) {
    let body = body.to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(20), s.read_to_end(&mut got)).await.expect("no answer within 20 s").unwrap();
    let text = String::from_utf8_lossy(&got).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    (head.lines().next().unwrap_or_default().to_string(), body.to_string())
}

fn reply_of(v: &Value) -> String {
    v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string()
}

fn n(v: &Value, path: &[&str]) -> u64 {
    path.iter().fold(v, |v, k| &v[*k]).as_u64().unwrap_or_else(|| panic!("no {path:?} in {v}"))
}

/// One SUBMIT the mock saw: its session, base, prefix (entry and cut) and prompt length.
type SeenSubmit = (u64, u64, Option<(u64, u32)>, usize);

/// The SUBMITs the mock saw, in order.
fn submits(r: &Rig) -> Vec<SeenSubmit> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Submit { session, base, prefix, n_prompt, .. } = s { Some((*session, *base, *prefix, *n_prompt)) } else { None }).collect()
}

/// The front-end never holds two connections to the engine: each one is closed before the next opens.
fn never_two_open(seen: &[Seen]) -> bool {
    let mut open = 0i32;
    for s in seen {
        match s {
            Seen::Open => open += 1,
            Seen::Closed => open -= 1,
            _ => {}
        }
        if open > 1 {
            return false;
        }
    }
    true
}

const U1: &str = "please tell me about the build and the tests of this project, in a few words";
const U2: &str = "and the second question about it";
const U3: &str = "one more turn on the same conversation";
const U4: &str = "and a third question after the second answer";

fn turn_two(reply1: &str) -> Value {
    json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply1}, {"role": "user", "content": U2}])
}

/// Against an engine that speaks version 5 the front-end reads its second HELLO, and from the second turn on a request carries the text
/// after the cut and names the entry, so the engine's output is made from the right prompt.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_second_turn_of_a_conversation_carries_only_its_suffix() {
    let r = rig("suffix", VERSION_PREFIX).await;
    assert_eq!(r.app.engine.info().unwrap().version, VERSION_PREFIX, "the second HELLO answered version 5");
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    assert_eq!(reply_of(&a), format!("Mock reply to: {U1}"));
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"), "the engine built the right prompt from the prefix and the suffix");
    let s = submits(&r);
    assert_eq!(s.len(), 2);
    assert!(s[0].2.is_none() && s[0].3 as u64 == n(&a, &["usage", "prompt_tokens"]), "a first turn carries its whole prompt");
    let (epoch, n_prefix) = s[1].2.expect("the second turn names its prefix");
    assert_ne!(epoch, 0);
    assert_eq!(n_prefix as u64, n(&a, &["usage", "prompt_tokens"]) + n(&a, &["usage", "completion_tokens"]) - 1, "the cut is before the reply's last id");
    assert_eq!((s[1].0, s[1].1), (s[0].0, 0), "the same session, in place");
    assert!((s[1].3 as u32) < n_prefix, "the frame carries the suffix, not the prompt: {} ids after {n_prefix}", s[1].3);
    assert_eq!(n(&b, &["usage", "prompt_tokens"]), n_prefix as u64 + s[1].3 as u64, "the usage counts the whole prompt");
    assert_eq!(n(&b, &["usage", "prompt_tokens_details", "cached_tokens"]), n_prefix as u64);
    // a third turn goes on from the second's DONE
    let c = chat(r.addr, json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)}, {"role": "user", "content": U2},
                                 {"role": "assistant", "content": reply_of(&b)}, {"role": "user", "content": U3}])).await;
    assert_eq!(reply_of(&c), format!("Mock reply to: {U3}"));
    let s = submits(&r);
    let (e3, n3) = s[2].2.expect("the third turn names its prefix");
    assert_eq!(n3 as u64, n(&b, &["usage", "prompt_tokens"]) + n(&b, &["usage", "completion_tokens"]) - 1);
    assert_eq!(e3, epoch, "the epoch stays while the history only grows");
    assert!(never_two_open(&r.seen.lock().unwrap()));
}

/// The engine no longer holds the entry (its session was released between the turns): DONE says so, the front-end forgets the entry,
/// finds no other that shares the prompt, tokenises the whole prompt and sends it with no prefix on a new session, and the answer is the
/// one a cold request gives. The session's cuts come from that request, so the turn after it names a prefix again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_prefix_the_engine_no_longer_holds_is_sent_again_whole() {
    let r = rig("gone", VERSION_PREFIX).await;
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let sid = submits(&r)[0].0;
    r.app.engine.release(sid);
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"), "the answer is the cold one");
    let s = submits(&r);
    assert_eq!(s.len(), 3, "the prefix request, then the whole one: {s:?}");
    assert!(s[1].2.is_some(), "the second request named a prefix");
    assert!(s[2].2.is_none() && s[2].0 != s[1].0 && s[2].1 == 0, "the third is whole, on a new session that names no base: {s:?}");
    assert_eq!(s[2].3 as u64, n(&b, &["usage", "prompt_tokens"]), "it carries the whole prompt");
    assert!(s[2].3 > s[1].3, "the whole prompt is longer than the suffix");
    let c = chat(r.addr, json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)}, {"role": "user", "content": U2},
                                 {"role": "assistant", "content": reply_of(&b)}, {"role": "user", "content": U3}])).await;
    assert_eq!(reply_of(&c), format!("Mock reply to: {U3}"));
    let s = submits(&r);
    assert_eq!(s.len(), 4);
    let (_, n4) = s[3].2.expect("after the whole request the next turn names a prefix again");
    assert_eq!(n4 as u64, n(&b, &["usage", "prompt_tokens"]) + n(&b, &["usage", "completion_tokens"]) - 1);
}

/// The table names an entry the engine no longer holds (a table kept over an engine start that came back without it, or one the
/// engine let go) and a shorter one the engine holds: the prompt continues the one the engine holds instead of going cold. Conversation
/// one has two turns on session A; a branch from its first turn forks B from A; the engine then loses A. Conversation one's third
/// turn shares most with A, and its first turn with B.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_entry_gives_way_to_the_next_one_the_engine_holds() {
    let r = rig("stale", VERSION_PREFIX).await;
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    let c = chat(r.addr, json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)}, {"role": "user", "content": U3}])).await;
    assert_eq!(reply_of(&c), format!("Mock reply to: {U3}"));
    let s = submits(&r);
    let (sa, sb) = (s[0].0, s[2].0);
    assert_eq!((s[1].0, s[2].1), (sa, sa), "fixture: turn two continues A in place, the branch forks B from A: {s:?}");
    assert_ne!(sa, sb);
    r.app.engine.release(sa); // the engine loses A; the table still names it
    let d = chat(r.addr, json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)}, {"role": "user", "content": U2},
                                 {"role": "assistant", "content": reply_of(&b)}, {"role": "user", "content": U4}])).await;
    assert_eq!(reply_of(&d), format!("Mock reply to: {U4}"));
    let s = submits(&r);
    let last = *s.last().unwrap();
    assert_eq!(last.1, sb, "the request that went after A was lost continues B, which the engine holds: {s:?}");
    let shared = n(&c, &["usage", "prompt_tokens"]) / 2;
    assert!(n(&d, &["usage", "prompt_tokens_details", "cached_tokens"]) >= shared,
            "it reuses at least the first turn B holds, not 0 (cold): {}", d["usage"]);
}

/// The engine starts again without its sessions (a new binary) and says so at its connect (version 9: the sessions it holds, none):
/// the table forgets every session the engine does not hold, so the conversation's next turn goes whole at once, on a new session,
/// and no request is sent naming a prefix the engine lost (seen as bursts of five "no such conversation" before the whole prompt).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_the_engine_lost_its_sessions_no_lost_prefix_is_tried() {
    let r = rig("held-text", VERSION_LEASE).await;
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert!(submits(&r)[1].2.is_some(), "fixture: the second turn names its prefix");
    let before = submits(&r).len();
    assert!(crate::mock::restart(&r.path), "the mock restarts");
    let t0 = std::time::Instant::now();
    while !(r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Open)).count() >= 2 && r.app.engine.info().is_some()) {
        assert!(t0.elapsed() < Duration::from_secs(10), "the front-end did not connect again");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let c = chat(r.addr, json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)}, {"role": "user", "content": U2},
                                 {"role": "assistant", "content": reply_of(&b)}, {"role": "user", "content": U3}])).await;
    assert_eq!(reply_of(&c), format!("Mock reply to: {U3}"));
    let s = submits(&r);
    let after = &s[before..];
    assert_eq!(after.len(), 1, "one request after the restart, sent whole at once, never a lost prefix first: {after:?}");
    assert!(after[0].2.is_none() && after[0].1 == 0, "whole, on a session that names no base: {after:?}");
    assert!(never_two_open(&r.seen.lock().unwrap()));
}

/// After a mock restart: the moment the mock sees the front-end connect again.
async fn reconnected(r: &Rig) -> std::time::Instant {
    let t0 = std::time::Instant::now();
    loop {
        if r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Open)).count() >= 2 {
            return std::time::Instant::now();
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "the front-end did not connect again");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// An engine whose CAPS says HELD follows is waited for, however long its kept sessions take to load (here 1.5 s, past the 300 ms
/// the front-end once waited): a turn sent while it loads is planned only after HELD, so it names no prefix the engine lost.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_that_comes_late_is_waited_for_before_any_request_is_planned() {
    let r = rig("held-late", VERSION_LEASE).await;
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    let before = submits(&r).len();
    crate::mock::control(&r.path, crate::mock::MockCtl { held_delay: Duration::from_millis(1500), ..Default::default() });
    assert!(crate::mock::restart(&r.path));
    reconnected(&r).await;
    let c = chat(r.addr, json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)}, {"role": "user", "content": U2},
                                 {"role": "assistant", "content": reply_of(&b)}, {"role": "user", "content": U3}])).await;
    assert_eq!(reply_of(&c), format!("Mock reply to: {U3}"));
    let after = submits(&r)[before..].to_vec();
    assert_eq!(after.len(), 1, "planned before HELD came: a lost prefix tried first: {after:?}");
    assert!(after[0].2.is_none() && after[0].1 == 0, "whole, on a session that names no base: {after:?}");
}

/// An engine of version 9 whose CAPS does not say HELD follows (one from before HELD) is served at once: nothing is waited for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_that_sends_no_held_is_served_at_once() {
    let r = rig("held-none", VERSION_LEASE).await;
    crate::mock::control(&r.path, crate::mock::MockCtl { no_held: true, ..Default::default() });
    assert!(crate::mock::restart(&r.path));
    let open = reconnected(&r).await;
    while r.app.engine.info().is_none() {
        assert!(open.elapsed() < Duration::from_secs(5));
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    // published at CAPS (a few ms); an engine waited for a HELD would hold it 300 ms at least: 150 ms keeps both sides far apart
    assert!(open.elapsed() < Duration::from_millis(150), "the connection was held back {:?} for a HELD that never comes", open.elapsed());
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    assert_eq!(reply_of(&a), format!("Mock reply to: {U1}"));
}

/// A frame type this front-end does not know (an engine newer than it) is skipped by its length: the connection stays and serves.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unknown_frame_from_a_newer_engine_is_skipped_and_the_connection_serves() {
    let r = rig("unknown-frame", VERSION_KEYS).await;
    let mut f = 7u32.to_le_bytes().to_vec();
    f.extend_from_slice(&0x9fu16.to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(b"newer!!");
    assert_eq!(crate::mock::inject(&r.path, &f), 1, "one connection got the frame");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    assert_eq!(reply_of(&a), format!("Mock reply to: {U1}"));
    let opens = r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Open)).count();
    assert_eq!(opens, 1, "the connection was dropped and made again for an unknown frame");
}

/// An unknown frame type is skipped only up to a small size (`UNKNOWN_FRAME_MAX`): a header of an unknown type naming more (a stream
/// that lost its framing) closes the connection at once instead of waiting for bytes that never come, and the front-end connects again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unknown_frame_over_the_cap_closes_the_connection() {
    let r = rig("unknown-big", VERSION_LEASE).await;
    let mut f = ((2u32 << 20) + 1).to_le_bytes().to_vec();
    f.extend_from_slice(&0x9fu16.to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(b"only a few bytes of it");
    assert_eq!(crate::mock::inject(&r.path, &f), 1);
    let t0 = std::time::Instant::now();
    while r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Open)).count() < 2 {
        assert!(t0.elapsed() < Duration::from_secs(5), "an unknown frame of 2 MiB held the connection waiting for its bytes");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_front_end_asks_for_drops_in_its_hello() {
    let r = rig("drop-hello", VERSION_LEASE).await;
    let flags = crate::mock::hello_flags(&r.path);
    assert!(flags.last().is_some_and(|f| f & crate::protocol::HELLO_DROPPED != 0), "its HELLO's flags: {flags:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_conversation_dropped_right_after_its_answer_is_not_tried_again() {
    let r = rig("drop-after", VERSION_LEASE).await;
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let sid = submits(&r)[0].0;
    assert_eq!(crate::mock::drop_sessions(&r.path, &[sid]), 1, "the mock told the front-end");
    let t0 = std::time::Instant::now();
    while r.app.sessions.lock().unwrap().len() > 0 && t0.elapsed() < Duration::from_secs(2) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let before = submits(&r).len();
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    let after = submits(&r)[before..].to_vec();
    assert_eq!(after.len(), 1, "one request, whole at once, never the dropped prefix first: {after:?}");
    assert!(after[0].2.is_none() && after[0].1 == 0 && after[0].0 != sid, "whole, on a new session that names no base: {after:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dropped_that_follows_its_done_on_the_wire_forgets_the_session() {
    let r = rig("drop-done-order", VERSION_LEASE).await;
    crate::mock::control(&r.path, crate::mock::MockCtl { drop_after_done: true, ..Default::default() });
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let t0 = std::time::Instant::now();
    while r.app.sessions.lock().unwrap().len() > 0 && t0.elapsed() < Duration::from_secs(2) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(r.app.sessions.lock().unwrap().len(), 0, "the session the engine dropped after its DONE stayed in the table");
    let before = submits(&r).len();
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    let after = submits(&r)[before..].to_vec();
    assert_eq!(after.len(), 1, "one request, whole at once, never the dropped prefix first: {after:?}");
    assert!(after[0].2.is_none() && after[0].1 == 0, "whole, naming no base: {after:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn twenty_sessions_dropped_right_after_their_done_all_leave_the_table() {
    let r = rig("drop-done-twenty", VERSION_LEASE).await;
    crate::mock::control(&r.path, crate::mock::MockCtl { drop_after_done: true, ..Default::default() });
    for i in 0..20 {
        let a = chat(r.addr, json!([{"role": "user", "content": format!("{U1} number {i}")}])).await;
        let _ = reply_of(&a);
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let s = submits(&r);
    assert_eq!(s.len(), 20, "{} SUBMITs for 20 conversations: dropped sessions were tried and planned again: {s:?}", s.len());
    let kept = s.iter().filter(|(sid, ..)| r.app.sessions.lock().unwrap().contains(*sid)).count();
    assert_eq!(kept, 0, "{kept} of 20 sessions the engine dropped right after their DONE are still in the table");
}

/// Against an engine of version 4 the connection says 5, is closed, and the next one says 4: every request carries its whole
/// prompt and no prefix, and the engine is never held by two connections.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn against_an_engine_of_the_older_version_it_keeps_the_older_frames() {
    let r = rig("older", VERSION).await;
    assert_eq!(r.app.engine.info().unwrap().version, VERSION);
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    let s = submits(&r);
    assert_eq!(s.len(), 2);
    assert!(s.iter().all(|x| x.2.is_none()), "no prefix on a connection of version 4: {s:?}");
    assert_eq!(s[1].3 as u64, n(&b, &["usage", "prompt_tokens"]), "the whole prompt");
    let seen = r.seen.lock().unwrap().clone();
    assert_eq!(
        &seen[..20],
        &[
            Seen::Open, Seen::Hello(VERSION_KEYS), Seen::Closed, Seen::Open,
            Seen::Hello(VERSION_LEASE),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_PULL),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_REFUSE),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_WAIT),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_PREFIX),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION)
        ],
        "{seen:?}"
    );
    assert!(never_two_open(&seen));
}

/// Against an engine of version 5 the connection says 8, is closed, the next says 7, is closed, the next says 6, is closed, and the next
/// one says 5: the prefix frames work as before and the engine is never held by two connections.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn against_an_engine_of_version_5_it_says_8_7_and_6_once_then_5() {
    let r = rig("v5", VERSION_PREFIX).await;
    assert_eq!(r.app.engine.info().unwrap().version, VERSION_PREFIX);
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    assert!(submits(&r)[1].2.is_some(), "the second turn names its prefix: version 5's frames");
    let seen = r.seen.lock().unwrap().clone();
    assert_eq!(
        &seen[..17],
        &[
            Seen::Open, Seen::Hello(VERSION_KEYS), Seen::Closed, Seen::Open,
            Seen::Hello(VERSION_LEASE),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_PULL),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_REFUSE),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_WAIT),
            Seen::Closed,
            Seen::Open,
            Seen::Hello(VERSION_PREFIX)
        ],
        "{seen:?}"
    );
    assert!(never_two_open(&seen));
}

/// Against an engine of version 6 the front-end says 8, is closed, says 7, is closed, and says 6 on its next connection and keeps it:
/// the second HELLO answers version 6.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn against_an_engine_of_version_6_it_says_8_and_7_once_then_6() {
    let r = rig("v6", VERSION_WAIT).await;
    assert_eq!(r.app.engine.info().unwrap().version, VERSION_WAIT, "the second HELLO answered version 6");
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    assert!(submits(&r)[1].2.is_some(), "version 6 carries the prefix frames too");
    let seen = r.seen.lock().unwrap().clone();
    assert_eq!(
        &seen[..14],
        &[Seen::Open, Seen::Hello(VERSION_KEYS), Seen::Closed, Seen::Open, Seen::Hello(VERSION_LEASE), Seen::Closed, Seen::Open, Seen::Hello(VERSION_PULL), Seen::Closed, Seen::Open, Seen::Hello(VERSION_REFUSE), Seen::Closed, Seen::Open, Seen::Hello(VERSION_WAIT)],
        "{seen:?}"
    );
    assert!(never_two_open(&seen));
}

/// Against an engine of version 7 the front-end says 8, is closed, and says 7 on its next connection and keeps it: the second HELLO
/// answers version 7, and no CAPS comes (the images of a request go whole).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn against_an_engine_of_version_7_it_says_8_once_then_7() {
    let r = rig("v7", VERSION_REFUSE).await;
    assert_eq!(r.app.engine.info().unwrap().version, VERSION_REFUSE, "the second HELLO answered version 7");
    assert!(r.app.engine.caps().is_none(), "no CAPS from a version-7 engine");
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    assert!(submits(&r)[1].2.is_some(), "version 7 carries the prefix frames too");
    let seen = r.seen.lock().unwrap().clone();
    assert_eq!(&seen[..11], &[Seen::Open, Seen::Hello(VERSION_KEYS), Seen::Closed, Seen::Open, Seen::Hello(VERSION_LEASE), Seen::Closed, Seen::Open, Seen::Hello(VERSION_PULL), Seen::Closed, Seen::Open, Seen::Hello(VERSION_REFUSE)], "{seen:?}");
    assert!(never_two_open(&seen));
}

/// Against an engine of version 8 the front-end says 8 on its first connection and keeps it: the second HELLO answers version 8 and is
/// published with the engine's CAPS (no request sees the version without the caps).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn against_an_engine_of_version_8_it_says_8_and_reads_its_caps() {
    let r = rig("v8", VERSION_PULL).await;
    assert_eq!(r.app.engine.info().unwrap().version, VERSION_PULL, "the second HELLO answered version 8");
    let caps = r.app.engine.caps().expect("CAPS with the version");
    assert_eq!((caps.max_images, caps.max_image_rows), (600, crate::mock::MOCK_MAX_IMAGE_ROWS));
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    assert!(submits(&r)[1].2.is_some(), "version 8 carries the prefix frames too");
    assert_eq!(&r.seen.lock().unwrap()[..8], &[Seen::Open, Seen::Hello(VERSION_KEYS), Seen::Closed, Seen::Open, Seen::Hello(VERSION_LEASE), Seen::Closed, Seen::Open, Seen::Hello(VERSION_PULL)]);
}

/// An engine that ignores a HELLO it does not know (it neither closes nor answers) is served with the version-4 frames once the second
/// HELLO has not come within its wait.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_that_never_answers_version_5_is_served_with_version_4() {
    let path = std::env::temp_dir().join(format!("dsfront-prefix-{}-ignore.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    let hellos = Arc::new(Mutex::new(Vec::new()));
    let h2 = hellos.clone();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else { return };
            let (mut rd, mut wr) = stream.into_split();
            let hello = HelloEngine { version: VERSION, max_context: 1 << 20, vocab_size: 300, eos_id: 1, max_sessions: 4, keep_positions: 1 << 20, name: "ignores".into() };
            let _ = wr.write_all(&Frame::HelloEngine(hello).encode()).await;
            while let Ok(Some((ty, p))) = read_frame(&mut rd).await {
                if let Ok(Frame::Hello { version, .. }) = Frame::decode(ty, &p, |_| 0) {
                    h2.lock().unwrap().push(version);
                }
            }
        }
    });
    let engine = EngineClient::start(path.clone());
    let t = Instant::now();
    let info = engine.wait_connected(Duration::from_secs(10)).await.expect("connected");
    assert_eq!(info.version, VERSION);
    assert!(t.elapsed() >= Duration::from_millis(250), "it waited for the second HELLO: {:?}", t.elapsed());
    assert_eq!(*hellos.lock().unwrap(), vec![VERSION_KEYS], "it said version 10 once and did not reconnect");
    let _ = std::fs::remove_file(&path);
}

/// `--no-prefix` (the switch-off arm of a timing run): against an engine that speaks version 5, the front-end says version 4, one
/// connection, and every request carries its whole prompt.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_no_prefix_every_request_carries_its_whole_prompt() {
    let r = rig_with("noprefix", VERSION_PREFIX, false).await;
    assert_eq!(r.app.engine.info().unwrap().version, VERSION);
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    let s = submits(&r);
    assert!(s.iter().all(|x| x.2.is_none()) && s[1].3 as u64 == n(&b, &["usage", "prompt_tokens"]), "{s:?}");
    assert_eq!(&r.seen.lock().unwrap()[..2], &[Seen::Open, Seen::Hello(VERSION)]);
}

/// A saved table of `n` conversations, written by a front-end that served them: the directory and the file.
async fn saved_table(tag: &str, n: usize) -> PathBuf {
    let r = rig(tag, VERSION_PREFIX).await;
    for i in 0..n {
        chat(r.addr, json!([{"role": "user", "content": format!("conversation number {i}: {U1}")}])).await;
    }
    let dir = std::env::temp_dir().join(format!("dsfront-limits-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let file = dir.join("table");
    let said = r.app.save_sessions(&file, 3600);
    assert!(said.contains(&format!("{n} sessions saved")), "{said}");
    file
}

/// More sessions than the table's floor of 256 are saved; a restart loads them and the engine's HELLO is known: all are kept, with
/// no request after the start.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_saved_table_over_256_sessions_survives_a_restart_with_no_request() {
    let file = saved_table("limits-a", 300).await;
    let r = rig("limits-a2", VERSION_PREFIX).await;
    let said = r.app.load_sessions(&file, 3600);
    assert!(said.contains("300 sessions"), "{said}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    r.app.govern(0);
    assert_eq!(r.app.sessions.lock().unwrap().len(), 300, "the periodic passes trimmed the table below the engine's limits");
    let _ = std::fs::remove_dir_all(file.parent().unwrap());
}

/// The start's log line for a table an older build saved (layout `DSFT0004`): refused, the table starts empty, and the line says it is
/// an earlier layout of this table, not a damaged or foreign file (which reads "not a saved table").
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_of_an_older_layout_is_logged_as_such() {
    let file = saved_table("oldlayout", 2).await;
    let mut bytes = std::fs::read(&file).unwrap();
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = std::env::temp_dir().join(format!("dsfront-prefix-{}-oldlayout2.sock", std::process::id()));
    let app = App::new(super::tests::cfg(), tok, EngineClient::start_with(path, true));
    bytes[..8].copy_from_slice(b"DSFT0004");
    crate::session::write_table(&file, &bytes).unwrap();
    assert_eq!(app.load_sessions(&file, 3600), "session table: none taken (an older table layout (DSFT0004): not loaded; this build starts clean)");
    assert_eq!(app.sessions.lock().unwrap().len(), 0);
    bytes[..8].copy_from_slice(b"GARBAGE!");
    crate::session::write_table(&file, &bytes).unwrap();
    assert_eq!(app.load_sessions(&file, 3600), "session table: none taken (not a saved table)");
    assert_eq!(app.sessions.lock().unwrap().len(), 0);
    let _ = std::fs::remove_dir_all(file.parent().unwrap());
}

/// The same, with the table loaded before the engine connects (the order of the start): the HELLO that comes later sets the limits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_loaded_before_the_engines_hello_keeps_every_session() {
    let file = saved_table("limits-b", 300).await;
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = std::env::temp_dir().join(format!("dsfront-prefix-{}-limits-b2.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let engine = EngineClient::start_with(path.clone(), true);
    let app = App::new(super::tests::cfg(), tok.clone(), engine);
    let said = app.load_sessions(&file, 3600);
    assert!(said.contains("300 sessions"), "{said}");
    assert_eq!(app.sessions.lock().unwrap().len(), 300, "the load trimmed the table before any limit was known");
    let cfg = MockConfig { socket: path.clone(), tok, delay: Duration::ZERO, prefill_tok_per_s: 0.0, max_context: 1 << 20, version: VERSION_PREFIX, seen: None, lease_max: crate::mock::MOCK_LEASES };
    let mock = tokio::spawn(crate::mock::run(cfg));
    assert!(app.engine.wait_connected(Duration::from_secs(10)).await.is_some());
    tokio::time::sleep(Duration::from_millis(500)).await;
    app.govern(0);
    assert_eq!(app.sessions.lock().unwrap().len(), 300, "the engine's HELLO trimmed the table below its limits");
    mock.abort();
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(file.parent().unwrap());
}

/// One GET to the front-end's port: the status line and head, lower-cased.
async fn get_head(addr: std::net::SocketAddr, path: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(format!("GET {path} HTTP/1.1\r\nhost: 127.0.0.1\r\nconnection: close\r\n\r\n").as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), s.read_to_end(&mut got)).await.expect("no answer within 10 s").unwrap();
    String::from_utf8_lossy(&got).split("\r\n\r\n").next().unwrap_or("").to_lowercase()
}

/// The dashboard page and its API answer with the framing headers and set no script policy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_dashboard_cannot_be_framed() {
    let r = rig("frame", VERSION_PREFIX).await;
    for path in ["/dashboard", "/dashboard/", "/dashboard/api/v1/status"] {
        let head = get_head(r.addr, path).await;
        assert!(head.starts_with("http/1.1 200"), "{path}: {head}");
        assert!(head.contains("x-frame-options: deny"), "{path}: {head}");
        assert!(head.contains("content-security-policy: frame-ancestors 'none'"), "{path}: {head}");
        assert!(!head.contains("script-src"), "{path}: {head}");
    }
}

/// A continued reasoning with `close_reasoning: true` ends the thinking where it stands: what the model writes next is the answer, so
/// the client gets it as `content`, not as reasoning (the parser starts where the prompt ends: after `</think>`, as chat mode's does).
/// Without `close_reasoning` the same continuation is reasoning, as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closed_reasoning_streams_the_answer_as_content() {
    let r = rig("close", VERSION_PREFIX).await;
    let conv = |close: bool| {
        json!({"messages": [
            {"role": "user", "content": "MOCK_RAW Hello there."},
            {"role": "assistant", "content": "", "reasoning_content": "I checked it. The final answer. The final answer.", "prefix": true,
             "close_reasoning": close}],
            "thinking": {"type": "enabled"}, "max_tokens": 300})
    };
    let v = post(r.addr, conv(true)).await;
    let m = &v["choices"][0]["message"];
    assert_eq!(m["content"].as_str(), Some("Hello there."), "closed: the reply is the answer: {v}");
    assert!(m["reasoning_content"].as_str().unwrap_or("").is_empty(), "closed: no reasoning: {v}");
    let v = post(r.addr, conv(false)).await;
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"].as_str(), Some("Hello there."), "continued: the reply is still reasoning: {v}");
}

/// A turn refused before it reaches the engine (its prompt does not fit the window) changes nothing the engine holds, so the
/// conversation is kept: the next turn that fits continues it in place, its prefix named, not read again from the start.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_refused_before_the_engine_keeps_the_conversation() {
    let r = rig_full("refused", VERSION_PREFIX, true, 2_000).await;
    let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
    let long: String = (0..4_000).map(|i| format!("w{i} ")).collect();
    let (status, body) = post_any(r.addr, json!({"max_tokens": 300, "messages":
        [{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)}, {"role": "user", "content": long}]})).await;
    assert!(status.starts_with("HTTP/1.1 400"), "a prompt over the window is the client's error: {status} {body}");
    assert_eq!(submits(&r).len(), 1, "the refused turn never reached the engine");
    let b = chat(r.addr, turn_two(&reply_of(&a))).await;
    assert_eq!(reply_of(&b), format!("Mock reply to: {U2}"));
    let s = submits(&r);
    assert_eq!(s.len(), 2, "{s:?}");
    assert_eq!(s[1].0, s[0].0, "the same session as the first turn");
    assert!(s[1].2.is_some(), "the next turn continues the kept conversation, its prefix named: {s:?}");
}

/// A request dropped while its plan is made (a client that leaves while its prompt is tokenised: hyper drops the handler) leaves no
/// session in a request, whether the request was gone before the plan was put in the channel or after (the pair is dropped unread).
/// Without the give-up (control: plan_shared awaited directly) the session stays in a request: never evicted, never continued in
/// place. A plan left unread in the channel is given up too, not only a plan whose send failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plan_whose_request_was_dropped_is_given_up() {
    let r = rig("dropped", VERSION_PREFIX).await;
    let mut text = Rendered::default();
    text.push_special("<｜begin▁of▁sentence｜>");
    text.push_special("<｜User｜>");
    text.push_plain(U1);
    text.push_special("<｜Assistant｜>");
    text.push_special("</think>");
    // polled once (the plan starts on its blocking thread), then dropped before the plan comes back
    let _ = tokio::time::timeout(Duration::ZERO, plan_owned(&r.app, text.clone(), 0, Vec::new())).await;
    tokio::time::sleep(Duration::from_millis(500)).await; // the plan of a short prompt is made in milliseconds
    assert_eq!(r.app.sessions.lock().unwrap().busy_count(), 0, "no session is left in a request");
    // the same for a plan dropped after it came back, before its SUBMIT (the guard)
    let (_plan, planned) = plan_owned(&r.app, text, 0, Vec::new()).await.ok().expect("the plan is made");
    assert_eq!(r.app.sessions.lock().unwrap().busy_count(), 1);
    drop(planned);
    assert_eq!(r.app.sessions.lock().unwrap().busy_count(), 0, "the guard gave the session up");
}

/// End to end: a non-streaming client that hangs up while its (long) prompt is planned leaves no session in a request. hyper drops
/// the handler when the client leaves, and the guard gives up the session the plan marked busy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_leaves_during_planning_leaves_no_session_busy() {
    let r = rig("leaves", VERSION_PREFIX).await;
    let long: String = (0..400_000).map(|i| format!("w{i} ")).collect(); // planning (tokenising) takes a while
    let body = json!({"messages": [{"role": "user", "content": long}], "max_tokens": 5}).to_string();
    let mut s = TcpStream::connect(r.addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await; // the request is being planned
    drop(s); // the client leaves
    tokio::time::sleep(Duration::from_secs(8)).await; // the plan ends; nothing is waiting for it
    assert_eq!(r.app.sessions.lock().unwrap().busy_count(), 0, "no session is left in a request");
}


/// A prompt sent again whole after `PrefixGone` carries a quoted `</think>` as its characters: the same control tokens and the same
/// length as the conversation with the quote replaced by a neutral text of its length. Tokenised again as a whole text, the quote
/// became the `</think>` token in the resent prompt.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_prompt_sent_again_whole_keeps_a_quoted_template_token_as_text() {
    let mut resent = Vec::new();
    for (tag, quote) in [("gone-quoted", "</think>"), ("gone-neutral", "NNNNNNNN")] {
        let r = rig(tag, VERSION_PREFIX).await;
        let a = chat(r.addr, json!([{"role": "user", "content": U1}])).await;
        let sid = submits(&r)[0].0;
        r.app.engine.release(sid);
        chat(r.addr, json!([{"role": "user", "content": U1}, {"role": "assistant", "content": reply_of(&a)},
                             {"role": "user", "content": format!("and the second {quote} question")}])).await;
        let seen = r.seen.lock().unwrap().clone();
        let ids: Vec<Vec<u32>> = seen.into_iter().filter_map(|s| if let Seen::Submit { ids, .. } = s { Some(ids) } else { None }).collect();
        assert_eq!(ids.len(), 3, "{tag}: the first turn, the prefix request, the whole one");
        resent.push(ids[2].clone());
    }
    let tok = crate::tokenizer::synthetic::tokenizer();
    let think_end = tok.token_id("</think>").unwrap();
    let count = |v: &[u32]| v.iter().filter(|&&x| x == think_end).count();
    assert_eq!((count(&resent[0]), resent[0].len()), (count(&resent[1]), resent[1].len()), "the quote is its characters in the resent prompt");
    assert!(tok.decode(&resent[0]).contains("and the second </think> question"));
}

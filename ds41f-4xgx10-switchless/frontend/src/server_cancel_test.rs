//! A client that leaves ends its request on the engine: the real router (`stream()` and `chat()`) against a
//! fake engine on a local socket, a real TCP client that is closed while the engine says nothing, and the
//! cancel frame the engine side must then receive.

use super::*;
use crate::protocol::{read_frame, Done, DoneReason, Frame, HelloEngine, VERSION};
use tokio::io::AsyncReadExt;
use std::path::PathBuf;
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpStream, UnixListener};

/// How long a streaming request may take to be cancelled after its client closed. hyper sees the closed
/// connection at once; the fallback is the keep-alive write failing (KEEP_ALIVE, twice: the first write to a
/// closed peer is answered with a reset, the second fails), plus slack.
const STREAM_BOUND: Duration = Duration::from_secs(12);
/// A non-streaming request is dropped with its handler future when hyper sees the connection close.
const CHAT_BOUND: Duration = Duration::from_secs(3);

/// A rank-0 stand-in that never answers a request: it reports the req_id of every SUBMIT and CANCEL it reads.
struct FakeEngine {
    path: PathBuf,
    submits: mpsc::UnboundedReceiver<u64>,
    cancels: mpsc::UnboundedReceiver<u64>,
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// With `answer`, the stand-in ends every SUBMIT at once with a DONE of that reason and text (the engine's refusal of a frame over its limit).
fn fake_engine_with(tag: &str, vocab: usize, answer: Option<(DoneReason, String)>) -> FakeEngine {
    let path = std::env::temp_dir().join(format!("dsfront-cancel-{}-{tag}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    let (stx, submits) = mpsc::unbounded_channel();
    let (ctx, cancels) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else { return };
            let (mut rd, mut wr) = stream.into_split();
            let hello = HelloEngine {
                version: VERSION,
                max_context: 1 << 20,
                vocab_size: vocab as u32,
                eos_id: 1,
                max_sessions: 64,
                keep_positions: 1 << 20,
                name: "fake".into(),
            };
            if wr.write_all(&Frame::HelloEngine(hello).encode()).await.is_err() {
                continue;
            }
            // `wr` stays open until the front-end closes: dropping it would end the connection
            while let Ok(Some((ty, p))) = read_frame(&mut rd).await {
                match Frame::decode(ty, &p, |_| 0) {
                    Ok(Frame::Submit(s)) => {
                        let _ = stx.send(s.req_id);
                        if let Some((reason, text)) = &answer {
                            let done = Done { req_id: s.req_id, reason: *reason, prompt_tokens: 0, cached_tokens: 0, completion_tokens: 0, queue_us: 0,
                                              prefill_us: 0, decode_us: 0, error: text.clone(), tail: None };
                            if wr.write_all(&Frame::Done(done).encode()).await.is_err() {
                                break;
                            }
                        }
                    }
                    Ok(Frame::Cancel { req_id }) => {
                        let _ = ctx.send(req_id);
                    }
                    _ => {}
                }
            }
        }
    });
    FakeEngine { path, submits, cancels }
}

/// The front-end over a local TCP port, connected to a fresh fake engine.
async fn rig(tag: &str) -> (Arc<App>, std::net::SocketAddr, FakeEngine, tokio::task::JoinHandle<()>) {
    rig_with(tag, None, super::tests::cfg()).await
}

async fn rig_with(tag: &str, answer: Option<(DoneReason, String)>, cfg: ServerConfig) -> (Arc<App>, std::net::SocketAddr, FakeEngine, tokio::task::JoinHandle<()>) {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let fake = fake_engine_with(tag, tok.vocab_size(), answer);
    let engine = EngineClient::start(fake.path.clone());
    assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some(), "the front-end did not connect to the fake engine");
    let app = App::new(cfg, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    (app, addr, fake, server)
}

async fn post(addr: std::net::SocketAddr, stream: bool) -> TcpStream {
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "stream": stream}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    s
}

async fn next_id(rx: &mut mpsc::UnboundedReceiver<u64>, within: Duration, what: &str) -> u64 {
    tokio::time::timeout(within, rx.recv()).await.unwrap_or_else(|_| panic!("{what}: nothing within {within:?}")).expect("fake engine ended")
}

/// Open a request, wait until the engine has it, close the client, and require the engine to be sent the
/// cancel for that very request id within `bound`; then the gate must count the request out.
async fn client_leaves(tag: &str, stream: bool, bound: Duration) {
    let (app, addr, mut fake, server) = rig(tag).await;
    let client = post(addr, stream).await;
    let req_id = next_id(&mut fake.submits, Duration::from_secs(5), "submit").await;
    assert!(app.gate.status(true).contains("in_flight 1"), "{}", app.gate.status(true));
    drop(client);
    let t = Instant::now();
    let got = next_id(&mut fake.cancels, bound, "cancel after the client closed").await;
    assert_eq!(got, req_id, "the cancel names another request");
    eprintln!("{tag}: cancel after {:?}", t.elapsed());
    for _ in 0..50 {
        if app.gate.status(true).contains("in_flight 0") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(app.gate.status(true).contains("in_flight 0"), "the request stays counted: {}", app.gate.status(true));
    // the end is named the client's (the engine's run is then cancelled by the front, which the engine reports as
    // "cancelled": the line tells the two apart)
    let mut ends = [0u64; 4];
    for _ in 0..100 {
        ends = std::array::from_fn(|i| app.ends[i].load(Ordering::Relaxed));
        if ends.iter().sum::<u64>() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(ends, [1, 0, 0, 0], "one end, by the client");
    server.abort();
}

/// Control: a cancel sent by the front-end's engine client reaches the fake engine's channel, so a
/// silent channel in the tests below means no cancel was sent.
#[tokio::test]
async fn the_fake_engine_sees_a_cancel() {
    let (app, _addr, mut fake, server) = rig("null").await;
    app.engine.cancel(4242);
    assert_eq!(next_id(&mut fake.cancels, Duration::from_secs(2), "direct cancel").await, 4242);
    server.abort();
}

/// A streaming request whose engine says nothing: the client closing must cancel it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn closed_streaming_client_cancels_its_request() {
    client_leaves("stream", true, STREAM_BOUND).await;
}

/// The same for a non-streaming request, which lives in the handler future.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn closed_non_streaming_client_cancels_its_request() {
    client_leaves("chat", false, CHAT_BOUND).await;
}

/// The engine answers a request whose frame went over its limit with DONE too-large: the front-end answers 413 with the engine's text (the limit),
/// whether or not the client streams; any other engine error stays 500. Control: the same rig with DONE error answers 500.
async fn answer_of(tag: &str, stream: bool, reason: DoneReason) -> String {
    let (_app, addr, _fake, server) = rig_with(tag, Some((reason, "the request is 500 MiB, over the 400 MiB the engine reads in one frame (--frame-stage-mib)".into())),
                                                 super::tests::cfg()).await;
    let mut client = post(addr, stream).await;
    let mut got = Vec::new();
    let mut buf = [0u8; 4096];
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match client.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&got);
                    if text.contains("[DONE]") || (text.contains("\r\n\r\n") && !stream && text.contains("}}")) {
                        break;
                    }
                }
            }
        }
    })
    .await;
    server.abort();
    String::from_utf8_lossy(&got).to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_frame_over_the_engines_limit_is_413() {
    let plain = answer_of("big-chat", false, DoneReason::TooLarge).await;
    assert!(plain.starts_with("HTTP/1.1 413"), "{plain}");
    assert!(plain.contains("--frame-stage-mib") && plain.contains("400 MiB"), "the limit is in the text: {plain}");
    let sse = answer_of("big-stream", true, DoneReason::TooLarge).await;
    assert!(sse.contains("\"code\":413") && sse.contains("400 MiB"), "{sse}");
    let control = answer_of("err-chat", false, DoneReason::Error).await;
    assert!(control.starts_with("HTTP/1.1 500"), "an engine error stays 500: {control}");
}

/// An end the engine makes by itself is named the engine's, with its reason, and the line says who ended a stream in
/// each of the four cases (the words the logs are read by).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_the_engine_makes_is_named_the_engines() {
    let (app, addr, _fake, server) = rig_with("end-engine", Some((DoneReason::Error, "a fault".into())), super::tests::cfg()).await;
    let mut client = post(addr, false).await;
    let mut buf = [0u8; 4096];
    let _ = tokio::time::timeout(Duration::from_secs(5), client.read(&mut buf)).await;
    let mut ends = [0u64; 4];
    for _ in 0..100 {
        ends = std::array::from_fn(|i| app.ends[i].load(Ordering::Relaxed));
        if ends.iter().sum::<u64>() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(ends, [0, 0, 0, 1], "one end, by the engine");
    server.abort();
    let l = end_line(7, 9, Ender::LoopGuard, "a repetition loop", Some(DoneReason::Cancelled));
    assert_eq!(l, "req 7 session 9: stream ended by the loop guard (a repetition loop; the engine's reason: cancelled)");
    assert!(end_line(1, 2, Ender::Client, "it went away", None).contains("stream ended by the client (it went away; the engine's reason: none"));
    assert!(end_line(1, 2, Ender::Front, "a stop string in the answer", Some(DoneReason::Cancelled)).contains("stream ended by the front"));
    assert!(end_line(1, 2, Ender::Engine, "its own end of the run", Some(DoneReason::Stop)).contains("stream ended by the engine (its own end of the run; the engine's reason: stop)"));
}

/// The front-end's governor is switched on by --front-mib and by nothing else: with the flag a process over its limit refuses image
/// requests within a tick; with 0 (no flag) it never runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_governor_runs_when_front_mib_is_set() {
    let mut on = super::tests::cfg();
    on.front_mib = 1; // 1 MiB: this process is over it
    let (app, _addr, _fake, server) = rig_with("gov-on", None, on).await;
    app.spawn_front_governor(Duration::from_millis(50));
    for _ in 0..100 {
        if app.image_rows.refusing() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(app.image_rows.refusing(), "front-end over --front-mib: image requests are refused");
    server.abort();
    let (off, _addr, _fake, server) = rig_with("gov-off", None, super::tests::cfg()).await;
    assert_eq!(off.cfg.front_mib, 0, "the default is off");
    off.spawn_front_governor(Duration::from_millis(50));
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!off.image_rows.refusing(), "without the flag the governor never runs");
    server.abort();
}

/// With no engine connected, a settings change is refused (503) and nothing changes, so the page never shows a change that went
/// nowhere as applied.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn settings_with_no_engine_are_refused_not_sent() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = std::env::temp_dir().join(format!("dsfront-noengine-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut cfg = super::tests::cfg();
    cfg.dashboard_hosts = vec!["localhost".into()];
    let app = App::new(cfg, tok, EngineClient::start(path));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    let body = json!({"share": 40}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /dashboard/api/v1/settings HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), s.read_to_end(&mut got)).await.expect("an answer").unwrap();
    let text = String::from_utf8_lossy(&got);
    assert!(text.starts_with("HTTP/1.1 503"), "{text}");
    server.abort();
}

/// A settings request refused for one field changes none of them: `{"loop_repair": false, "share": 5}` answers 400 and leaves
/// Loop Repair on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_settings_request_refused_for_one_field_changes_nothing() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = std::env::temp_dir().join(format!("dsfront-refused-settings-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut cfg = super::tests::cfg();
    cfg.loop_repair = true;
    let app = App::new(cfg, tok, EngineClient::start(path));
    assert!(app.repair.on(), "Loop Repair starts on");
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    let body = json!({"loop_repair": false, "share": 5}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /dashboard/api/v1/settings HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), s.read_to_end(&mut got)).await.expect("an answer").unwrap();
    let text = String::from_utf8_lossy(&got);
    assert!(text.starts_with("HTTP/1.1 400"), "share 5 is out of bounds: {text}");
    assert!(app.repair.on(), "the refused request left Loop Repair as it was");
    server.abort();
}


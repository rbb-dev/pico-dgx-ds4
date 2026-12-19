//! A rank-0 stand-in for testing the front-end end to end: speaks the protocol, keeps sessions
//! (reporting cached_tokens from the longest common prefix), and streams scripted text.
//!
//! PROGRESS goes out after each prefill chunk of 4096 tokens, and STATS answers a STATS_REQ with plausible
//! numbers (a disk tier, 32 lines) that move with the requests served.
//!
//! A request with the ABLIT flag gets `[ablit] ` before its answer, so a test sees the flag arrive.
//!
//! Script, from the prompt's ids: reasoning if the prompt ends in the `<think>` token; then, for the last user turn (the text
//! after the last `<｜User｜>` token, up to the next `<｜Assistant｜>` token: a spelling of either in a message is text), `MOCK_TOOL <name> <json args>` → that tool call, one call for each such word in the turn (if tools are in the prompt),
//! `MOCK_RAW <text>` → exactly that text, then EOS (a malformed or hand-made reply), `MOCK_LOOP` → a repeating sentence, `MOCK_THINK_LOOP` → a reply that loops in its reasoning while the prompt is inside one (its
//! last `<think>` token has no `</think>` token after it: a new thinking turn or a continued reasoning) and answers once the prompt ends
//! the reasoning (`MOCK_THINK_LOOP_TWICE`: the answer loops too; `MOCK_THINK_LOOP_GONE`: the cancelled run's
//! conversation is dropped after its DONE; `MOCK_THINK_LOOP_SPELLED`: the loop writes `</think>` out in plain tokens), `MOCK_LONG <n>` → n numbered filler words, `MOCK_SPELLED` → an answer quoting a
//! tool-call block in plain tokens, `MOCK_VALUE_SPELLS_CLOSER` → a real `write` call whose string value spells a parameter's closer
//! in plain tokens (if tools are in the prompt), a tool result → a reply quoting it, anything else → a reply quoting the user;
//! `MOCK_FAIL_AFTER <n>` anywhere in the turn: the engine fails the request after n ids; `MOCK_REFUSE <why>` anywhere in the turn: the
//! engine will not run it, as rank 0 ends such a request before its prefill (`too_long`: its context, `memory`: its pool, `input`: a
//! value out of range, `stopping`: the engine stops); `MOCK_STOP_AFTER <n>` (n >= 1): the engine's stop cuts the request after n ids
//! (DONE `Cancelled` with its tail, as rank 0 ends a request that sent tokens; one that sent none is `MOCK_REFUSE stopping`);
//! `MOCK_THINK_LOOP_REFUSED`: as `MOCK_THINK_LOOP`, and the follow-up that ends the reasoning is refused as past the context.

use crate::encoding::{render_tool_calls, ASSISTANT_SP, THINK_END, THINK_START, USER_SP};
use crate::protocol::{read_frame, Caps, ConfigFrame, Done, DoneReason, DoneTail, EngineStats, Frame, HelloEngine, Stage, Staged, Submit, Tokens, FLAG_KEEP, FLAG_LOGPROBS, FLAG_PIXELS, FLAG_PIXELS_PULL, STAGED_CLOSED, STAGED_GRANTED, STAGED_MAY_READ_AGAIN, STAGED_READ_ENDED, STAGED_REFUSED, STAGE_FINAL, VERSION, VERSION_KEYS, VERSION_LEASE, VERSION_PREFIX, VERSION_PULL, VERSION_REFUSE};
use crate::tokenizer::Tokenizer;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;

#[derive(Clone)]
pub struct MockConfig {
    pub socket: PathBuf,
    pub tok: Arc<Tokenizer>,
    /// per generated token
    pub delay: Duration,
    /// simulated prefill speed for uncached prompt tokens
    pub prefill_tok_per_s: f64,
    pub max_context: u32,
    /// The newest protocol version it speaks: from `VERSION_PREFIX` on it answers a front-end of that version or an older one from 5 on
    /// with a second HELLO, takes requests that carry only their suffix and ends every request that ran with the tail; from
    /// `VERSION_REFUSE` on, on a connection of that version, a request it will not run ends `Refused`, `TooLong` or `Unavailable` (an older
    /// connection reads `Error`). `VERSION` is an engine of the older version, which closes the connection of a front-end that says another.
    /// From `VERSION_PULL` on it sends its CAPS after the second HELLO and pulls a pulling request's images one at a time, each PULL
    /// answered by a PIXELS frame before the next (`Seen::Pixels`).
    pub version: u32,
    /// What it saw, in order (a test's view of the front-end); None: not recorded.
    pub seen: Option<Arc<Mutex<Vec<Seen>>>>,
    /// Version 9: the largest lease its CAPS names, and the largest it grants (above it: kStagedRefused); `MOCK_LEASES` for both at
    /// MOCK_LEASE_MAX. A test sets the second lower to see the front-end meet a refusal it did not foresee.
    pub lease_max: (u64, u64),
}

/// One thing the mock engine saw a front-end do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Seen {
    /// a connection opened, and closed
    Open,
    Closed,
    /// the version a front-end's HELLO said
    Hello(u32),
    /// a SUBMIT: the session and its base, the prefix it named (epoch, ids), how many ids it carried and the ids themselves, whether it
    /// had images, its flags, seed, top_p and temperature (in thousandths)
    Submit { session: u64, base: u64, prefix: Option<(u64, u32)>, n_prompt: usize, ids: Vec<u32>, images: bool, flags: u32, seed: u64, top_p_milli: u32, temperature_milli: u32 },
    /// the image part of a SUBMIT that had one, byte for byte, and whether it was pixels (FLAG_PIXELS) or rows
    Images { pixels: bool, part: Vec<u8> },
    /// a CANCEL, and the request it named
    Cancel(u64),
    /// a PIXELS frame (version 8): the request, the image, its byte count and its first byte
    Pixels { req_id: u64, image: u32, len: usize, first: u8 },
    /// a STAGE frame (version 9)
    Stage(Stage),
    /// a PIXELS frame with no bytes (version 9): the front-end let that image go
    PixelsGone { req_id: u64, image: u32 },
    /// a kReconcile (version 9): the leases the front-end listed open
    Reconcile(Vec<u64>),
}

/// The largest lease the mock grants (its CAPS' lease_max_bytes): 4 GiB.
pub const MOCK_LEASE_MAX: u64 = 4 << 30;
/// The mock's CAPS and grant limits as most tests take them.
pub const MOCK_LEASES: (u64, u64) = (MOCK_LEASE_MAX, MOCK_LEASE_MAX);
/// A lease asked with this F is granted, then dropped from the mock's book with no frame (a terminal frame lost on the way).
pub const MOCK_FORGET: u64 = 777;
/// A lease asked with this F is granted 500 ms late (a grant on its way while the front-end ends the lease).
pub const MOCK_SLOW_GRANT: u64 = 778;

/// The image rows the mock says it takes in its CAPS (the engine's default --max-image-rows: 600 images of 1,024 rows).
pub const MOCK_MAX_IMAGE_ROWS: u64 = 614_400;

fn note(cfg: &MockConfig, what: Seen) {
    if let Some(s) = &cfg.seen {
        s.lock().unwrap().push(what);
    }
}

/// Requests finished and prompt tokens computed by every mock engine in the process: the STATS counters.
static FINISHED: AtomicU64 = AtomicU64::new(0);
static COMPUTED: AtomicU64 = AtomicU64::new(0);
/// Prefill chunk of the mock: PROGRESS goes out after each.
const CHUNK: usize = 4096;
/// Bytes of KV the mock claims per position.
const BYTES_PER_POSITION: u64 = 890;

/// What the mock keeps of a session as the engine does: its history, the weights path it was made on, the epoch a request that
/// continues it must name (new when the history loses or rewrites a position below `n_reported`) and how many ids the last DONE reported.
struct Entry {
    hist: Vec<u32>,
    ablit: u8,
    epoch: u64,
    n_reported: usize,
}

/// session id -> its entry
type Sessions = Arc<Mutex<HashMap<u64, Entry>>>;

/// The epochs handed out: never 0.
static EPOCHS: AtomicU64 = AtomicU64::new(1000);

/// A test's settings of the mock on a socket (`control`): how long its HELD waits after CAPS (a start still loading its kept
/// sessions), or an engine of version 9 from before HELD (no CAPS flag, no HELD).
#[derive(Clone, Copy, Debug, Default)]
pub struct MockCtl {
    pub held_delay: Duration,
    pub no_held: bool,
    /// How late every grant of a lease that is not closing comes (the store making room).
    pub grant_delay: Duration,
    /// After each DONE that kept its session, the mock drops it and says so (DROPPED, same connection).
    pub drop_after_done: bool,
}
static CTL: std::sync::LazyLock<Mutex<HashMap<PathBuf, MockCtl>>> = std::sync::LazyLock::new(Default::default);
/// Each connection's frame sender, by its socket (`inject`): weak, so a connection that ends still closes its socket.
static CONNS: std::sync::LazyLock<Mutex<HashMap<PathBuf, Vec<mpsc::WeakUnboundedSender<Vec<u8>>>>>> = std::sync::LazyLock::new(Default::default);

/// The settings the mock on `socket` greets its next connections with.
pub fn control(socket: &std::path::Path, ctl: MockCtl) {
    CTL.lock().unwrap().insert(socket.to_path_buf(), ctl);
}

/// Bytes sent as they are on every open connection of the mock on `socket` (a frame a newer engine might send); how many got them.
pub fn inject(socket: &std::path::Path, bytes: &[u8]) -> usize {
    let mut conns = CONNS.lock().unwrap();
    let list = conns.entry(socket.to_path_buf()).or_default();
    list.retain(|t| t.upgrade().is_some());
    list.iter().filter_map(|t| t.upgrade()).filter(|t| t.send(bytes.to_vec()).is_ok()).count()
}

/// Each running mock's sessions and its DROPPED senders, by socket (`drop_sessions`).
static SESSIONS: std::sync::LazyLock<Mutex<HashMap<PathBuf, Sessions>>> = std::sync::LazyLock::new(Default::default);
/// The flags of every HELLO the mock on a socket was sent, in order (`hello_flags`).
static HELLO_FLAGS: std::sync::LazyLock<Mutex<HashMap<PathBuf, Vec<u32>>>> = std::sync::LazyLock::new(Default::default);

pub fn hello_flags(socket: &std::path::Path) -> Vec<u32> {
    HELLO_FLAGS.lock().unwrap().get(socket).cloned().unwrap_or_default()
}
static DROPPERS: std::sync::LazyLock<Mutex<HashMap<PathBuf, Vec<mpsc::WeakUnboundedSender<Vec<u8>>>>>> = std::sync::LazyLock::new(Default::default);

/// Drops sessions in the mock on `socket`: they are forgotten and every connection that asked for DROPPED
/// frames is sent one; returns how many were told.
pub fn drop_sessions(socket: &std::path::Path, ids: &[u64]) -> usize {
    if let Some(s) = SESSIONS.lock().unwrap().get(socket) {
        let mut s = s.lock().unwrap();
        for id in ids {
            s.remove(id);
        }
    }
    let mut d = DROPPERS.lock().unwrap();
    let list = d.entry(socket.to_path_buf()).or_default();
    list.retain(|t| t.upgrade().is_some());
    list.iter().filter_map(|t| t.upgrade()).filter(|t| t.send(Frame::Dropped(ids.to_vec()).encode()).is_ok()).count()
}

/// Each running mock's restart signal, by its socket (`restart`).
static RESTARTS: std::sync::LazyLock<Mutex<HashMap<PathBuf, tokio::sync::watch::Sender<u64>>>> = std::sync::LazyLock::new(Default::default);

/// A test's engine restart: the mock on `socket` forgets every session it holds (an engine that starts without its kept sessions, a new
/// binary) and closes its connections, so the front-end connects again. False: no mock runs there.
pub fn restart(socket: &std::path::Path) -> bool {
    RESTARTS.lock().unwrap().get(socket).map(|t| t.send_modify(|n| *n += 1)).is_some()
}

pub async fn run(cfg: MockConfig) -> std::io::Result<()> {
    // a socket something answers on is a live engine's (a mock started without --socket takes the default path): never removed
    if std::os::unix::net::UnixStream::connect(&cfg.socket).is_ok() {
        return Err(std::io::Error::new(std::io::ErrorKind::AddrInUse, format!("{} is in use (a running engine?): the mock does not take it", cfg.socket.display())));
    }
    let _ = std::fs::remove_file(&cfg.socket);
    let listener = UnixListener::bind(&cfg.socket)?;
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cfg.socket, std::fs::Permissions::from_mode(0o600))?;
    }
    eprintln!("mock engine: listening on {}", cfg.socket.display());
    let sessions: Sessions = Arc::new(Mutex::new(HashMap::new()));
    SESSIONS.lock().unwrap().insert(cfg.socket.clone(), sessions.clone());
    let (restart_tx, restart_rx) = tokio::sync::watch::channel(0u64);
    RESTARTS.lock().unwrap().insert(cfg.socket.clone(), restart_tx);
    loop {
        let (stream, _) = listener.accept().await?;
        eprintln!("mock engine: front-end connected");
        tokio::spawn(connection(stream, cfg.clone(), sessions.clone(), restart_rx.clone()));
    }
}

async fn connection(stream: UnixStream, cfg: MockConfig, sessions: Sessions, mut restart: tokio::sync::watch::Receiver<u64>) {
    restart.borrow_and_update();
    note(&cfg, Seen::Open);
    let (mut rd, mut wr) = stream.into_split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    CONNS.lock().unwrap().entry(cfg.socket.clone()).or_default().push(tx.downgrade());
    tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            if wr.write_all(&b).await.is_err() {
                break;
            }
        }
    });
    let hello = HelloEngine {
        version: VERSION,
        max_context: cfg.max_context,
        vocab_size: cfg.tok.vocab_size() as u32,
        eos_id: 1,
        max_sessions: 64,
        keep_positions: 8913 * 16384 / 5,
        name: "mock".into(),
    };
    let _ = tx.send(Frame::HelloEngine(hello.clone()).encode());
    let mut ver = VERSION;
    let cancels: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>> = Arc::new(Mutex::new(HashMap::new()));
    // a pulling request's PIXELS frames, to its task
    type PixelsTx = mpsc::UnboundedSender<(u32, Vec<u8>)>;
    let pulls: Arc<Mutex<HashMap<u64, PixelsTx>>> = Arc::new(Mutex::new(HashMap::new()));
    // version 9: the leases staged on this connection (the last STAGE of each)
    let leases: Arc<Mutex<HashMap<u64, Stage>>> = Arc::new(Mutex::new(HashMap::new()));
    let mut greeted = false;
    let mut il = MockIl::default();
    loop {
        let read = tokio::select! {
            r = read_frame(&mut rd) => r,
            _ = restart.changed() => {
                // a restart (`restart`): every session forgotten, the connection closed
                sessions.lock().unwrap().clear();
                break;
            }
        };
        let (ty, p) = match read {
            Ok(Some(f)) => f,
            _ => break,
        };
        let frame = match Frame::decode(ty, &p, |_| 0) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("mock engine: bad frame: {e}");
                break;
            }
        };
        match frame {
            Frame::Hello { version, flags } => {
                note(&cfg, Seen::Hello(version));
                HELLO_FLAGS.lock().unwrap().entry(cfg.socket.clone()).or_default().push(flags);
                if version != VERSION && !((VERSION_PREFIX..=VERSION_KEYS).contains(&version) && cfg.version >= version) {
                    eprintln!("mock engine: front-end speaks version {version}");
                    break;
                }
                ver = version;
                if version >= VERSION_PREFIX {
                    let _ = tx.send(Frame::HelloEngine(HelloEngine { version, ..hello.clone() }).encode());
                }
                let ctl = CTL.lock().unwrap().get(&cfg.socket).copied().unwrap_or_default();
                let held_follows = version >= VERSION_LEASE && !ctl.no_held;
                if version >= VERSION_PULL {
                    let mut c = Caps { max_images: crate::vision::MAX_IMAGES as u32, max_image_rows: MOCK_MAX_IMAGE_ROWS, ..Caps::default() };
                    if version >= VERSION_LEASE {
                        (c.lease_max_bytes, c.lease_unit_bytes, c.pull_window_bytes, c.text_frame_max_bytes, c.linger_ms) =
                            (cfg.lease_max.0, 2_916_352, 2 * 9216 * 588, 32 << 20, 30_000);
                    }
                    if held_follows {
                        c.flags |= crate::protocol::CAPS_HELD_FOLLOWS;
                    }
                    if version >= VERSION_LEASE && flags & crate::protocol::HELLO_DROPPED != 0 {
                        c.flags |= crate::protocol::CAPS_DROPPED_FOLLOWS;
                        DROPPERS.lock().unwrap().entry(cfg.socket.clone()).or_default().push(tx.downgrade());
                    }
                    let _ = tx.send(Frame::Caps(c).encode());
                }
                if held_follows {
                    // the sessions it holds, as the engine says them at every connect, once its kept sessions are loaded (`held_delay`):
                    // nothing of the connection is read meanwhile, as the engine's reader waits
                    tokio::time::sleep(ctl.held_delay).await;
                    let mut held: Vec<u64> = sessions.lock().unwrap().keys().copied().collect();
                    held.sort_unstable();
                    let _ = tx.send(Frame::Held(held).encode());
                }
                greeted = true;
            }
            _ if !greeted => {
                eprintln!("mock engine: frame before HELLO");
                break;
            }
            Frame::Submit(s) => {
                note(&cfg, Seen::Submit {
                    session: s.session_id,
                    base: s.base_session_id,
                    prefix: s.prefix,
                    n_prompt: s.prompt.len(),
                    ids: s.prompt.clone(),
                    images: s.images.is_some(),
                    flags: s.flags,
                    seed: s.seed,
                    top_p_milli: (s.top_p * 1000.0).round() as u32,
                    temperature_milli: (s.temperature * 1000.0).round() as u32,
                });
                if let (Some(part), true) = (&s.images, cfg.seen.is_some()) {
                    note(&cfg, Seen::Images { pixels: s.flags & FLAG_PIXELS != 0, part: part.clone() });
                }
                if s.flags & FLAG_PIXELS_PULL != 0 && ver < VERSION_PULL {
                    eprintln!("mock engine: a pulling SUBMIT on a connection of version {ver}");
                    break;
                }
                // version 9: an image request runs only under its final lease (the engine refuses it without one); its prompt read's
                // end says "may read again" when its last user turn has MOCK_MAY_READ_AGAIN
                let leased = ver >= VERSION_LEASE && s.flags & (FLAG_PIXELS | FLAG_PIXELS_PULL) != 0;
                if leased && !leases.lock().unwrap().get(&s.req_id).is_some_and(|l| l.flags & STAGE_FINAL != 0) {
                    let d = Done { req_id: s.req_id, reason: DoneReason::Refused, prompt_tokens: s.prompt.len() as u32, cached_tokens: 0, completion_tokens: 0,
                                   queue_us: 0, prefill_us: 0, decode_us: 0, error: "no lease: an image request runs under its final STAGE".into(), tail: None };
                    let _ = tx.send(Frame::Done(d).encode());
                    continue;
                }
                let lease = leased.then(|| cfg.tok.decode(&s.prompt).contains("MOCK_MAY_READ_AGAIN"));
                let flag = Arc::new(AtomicBool::new(false));
                cancels.lock().unwrap().insert(s.req_id, flag.clone());
                let pixels = (s.flags & FLAG_PIXELS_PULL != 0).then(|| {
                    let (ptx, prx) = mpsc::unbounded_channel();
                    pulls.lock().unwrap().insert(s.req_id, ptx);
                    prx
                });
                let (tx, cfg, sessions, cancels, pulls, leases) = (tx.clone(), cfg.clone(), sessions.clone(), cancels.clone(), pulls.clone(), leases.clone());
                tokio::spawn(async move {
                    let req_id = s.req_id;
                    generate(s, flag, &tx, &cfg, &sessions, ver, pixels, lease).await;
                    cancels.lock().unwrap().remove(&req_id);
                    pulls.lock().unwrap().remove(&req_id);
                    if lease.is_some() && leases.lock().unwrap().remove(&req_id).is_some() {
                        let _ = tx.send(Frame::Staged(Staged { req_id, state: STAGED_CLOSED, ..Staged::default() }).encode());
                    }
                });
            }
            Frame::Cancel { req_id } => {
                note(&cfg, Seen::Cancel(req_id));
                if let Some(f) = cancels.lock().unwrap().get(&req_id) {
                    f.store(true, Ordering::Relaxed);
                }
            }
            Frame::Release { session_id } => {
                sessions.lock().unwrap().remove(&session_id);
            }
            Frame::Stage(st) if ver >= VERSION_LEASE => {
                // a lease (version 9): granted at once up to MOCK_LEASE_MAX (the engine waits for room; the mock always has it); all 0 closes
                note(&cfg, Seen::Stage(st));
                let total = st.f.saturating_add(st.e).saturating_add(st.w);
                // a refusal is terminal: the lease ends; past the CAPS' largest: no flag (413); past what it
                // grants (a test's lower limit, as a helper that cannot raise the workers' limits): STAGED_REFUSED_UNAVAILABLE (503)
                let (state, flags) = if total == 0 {
                    leases.lock().unwrap().remove(&st.req_id);
                    (STAGED_CLOSED, 0)
                } else if total > cfg.lease_max.0 || total > cfg.lease_max.1 {
                    leases.lock().unwrap().remove(&st.req_id);
                    (STAGED_REFUSED, if total > cfg.lease_max.0 { 0 } else { crate::protocol::STAGED_REFUSED_UNAVAILABLE })
                } else {
                    if st.f != MOCK_FORGET {
                        leases.lock().unwrap().insert(st.req_id, st);
                    }
                    (STAGED_GRANTED, 0)
                };
                let held = if state == STAGED_GRANTED { st } else { Stage::default() };
                let frame = Frame::Staged(Staged { req_id: st.req_id, f: held.f, e: held.e, w: held.w, state, flags }).encode();
                let late = if st.f == MOCK_SLOW_GRANT {
                    Duration::from_millis(500)
                } else {
                    CTL.lock().unwrap().get(&cfg.socket).map_or(Duration::ZERO, |c| c.grant_delay)
                };
                if state == STAGED_GRANTED && !late.is_zero() {
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(late).await;
                        let _ = tx.send(frame);
                    });
                } else {
                    let _ = tx.send(frame);
                }
            }
            Frame::Reconcile(ids) if ver >= VERSION_LEASE => {
                note(&cfg, Seen::Reconcile(ids.clone()));
                // Every lease not in the front-end's list ends (kStagedClosed), then the leases held are the answer
                let mut l = leases.lock().unwrap();
                let gone: Vec<u64> = l.keys().copied().filter(|id| !ids.contains(id)).collect();
                for id in gone {
                    l.remove(&id);
                    let _ = tx.send(Frame::Staged(Staged { req_id: id, f: 0, e: 0, w: 0, state: STAGED_CLOSED, flags: 0 }).encode());
                }
                let mut held: Vec<u64> = l.keys().copied().collect();
                held.sort_unstable();
                let _ = tx.send(Frame::Reconciled(held).encode());
            }
            Frame::PixelsGone { req_id, image } if ver >= VERSION_LEASE => {
                note(&cfg, Seen::PixelsGone { req_id, image });
                if let Some(p) = pulls.lock().unwrap().get(&req_id) {
                    let _ = p.send((image, Vec::new()));
                }
            }
            Frame::Pixels { req_id, image, data } if ver >= VERSION_PULL => {
                note(&cfg, Seen::Pixels { req_id, image, len: data.len(), first: data.first().copied().unwrap_or(0) });
                // a request that ended, or an image not asked for: dropped, as the engine drops it
                if let Some(p) = pulls.lock().unwrap().get(&req_id) {
                    let _ = p.send((image, data));
                }
            }
            Frame::StatsReq => {
                let _ = tx.send(Frame::Stats(stats(&cfg, &sessions, &il)).encode());
            }
            Frame::Config(c) => il.apply(&c, cfg.max_context as i64),
            f => {
                eprintln!("mock engine: unexpected frame {f:?}");
                break;
            }
        }
    }
    for f in cancels.lock().unwrap().values() {
        f.store(true, Ordering::Relaxed);
    }
    eprintln!("mock engine: front-end disconnected");
    note(&cfg, Seen::Closed);
}

/// Interleaved prefill's settings as the engine keeps them: its flags' defaults, then CONFIG frames in its flags' ranges.
#[derive(Clone, Copy, Debug)]
struct MockIl {
    on: u64,
    whole_rows: u64,
    push_rows: u64,
    gap_ms: u64,
    share: u64,
    burst_max_ms: u64,
    ssd_gib: u64,
    keep_days: u64,
    extend: u64,
    engram_mib: u64,
    lossy: u64,  // the lossy MoE re-route: the mock has nothing in flight, so it is in force at once
}

impl Default for MockIl {
    fn default() -> Self {
        MockIl { on: 1, whole_rows: 32768, push_rows: 131072, gap_ms: 600, share: 40, burst_max_ms: 1000, ssd_gib: 256, keep_days: 30, extend: 1, engram_mib: 2032, lossy: 0 }
    }
}

impl MockIl {
    fn apply(&mut self, c: &ConfigFrame, max_ctx: i64) {
        if c.on == 0 || c.on == 1 {
            self.on = c.on as u64;
        }
        if (8192..=max_ctx).contains(&c.whole_rows) {
            self.whole_rows = c.whole_rows as u64;
        }
        if (0..=max_ctx).contains(&c.push_rows) {
            self.push_rows = c.push_rows as u64;
        }
        if (100..=60000).contains(&c.gap_ms) {
            self.gap_ms = c.gap_ms as u64;
        }
        if (1..=256).contains(&c.ssd_gib) {  // at most the file made at the start (256 GiB)
            self.ssd_gib = c.ssd_gib as u64;
        }
        if (1..=3650).contains(&c.keep_days) {
            self.keep_days = c.keep_days as u64;
        }
        if c.extend == 0 || c.extend == 1 {
            self.extend = c.extend as u64;
        }
        if c.lossy == 0 || c.lossy == 1 {
            self.lossy = c.lossy as u64;
        }
        if c.engram_mib >= 0 {  // the engine clamps to its --engram-cache-max-mib (16,384 by default)
            self.engram_mib = (c.engram_mib as u64).min(16384);
        }
        if (10..=90).contains(&c.share) {
            self.share = c.share as u64;
        }
        if (50..=60000).contains(&c.burst_max_ms) {
            self.burst_max_ms = c.burst_max_ms as u64;
        }
    }
}

/// Plausible numbers: 32 lines and a pool of 8,913 numbers; a disk tier of the configured size holding half the
/// conversations; a quarter of the other half (those in memory) sharing a beginning.
fn stats(cfg: &MockConfig, sessions: &Sessions, il: &MockIl) -> EngineStats {
    let (n, held) = {
        let ss = sessions.lock().unwrap();
        (ss.len() as u64, ss.values().map(|h| h.hist.len() as u64).sum::<u64>())
    };
    let (finished, computed) = (FINISHED.load(Ordering::Relaxed), COMPUTED.load(Ordering::Relaxed));
    let _ = cfg;
    let numbers = 8913u64;
    let used = (held * 5 / 16384).min(numbers);
    EngineStats {
        pool_numbers: numbers,
        pool_free: numbers - used,
        pool_held: used,
        pool_shared: used / 8,
        pool_reserved: 0,
        number_bytes: 2_916_352,
        pool_positions: numbers * 16384 / 5,
        conv_on_lines: 0,
        conv_in_memory: n - n / 2,
        conv_on_disk: n / 2,
        conv_written: n - n / 4,
        conv_partly_written: n / 4,
        tier_cut_pieces_total: 0,
        tier_cut_bookmarks_total: 0,
        tier_freed_total: 0,
        tier_copies_given_total: 0,
        tier_none_freed_total: 0,
        image_results_loaded_total: 0,
        conv_sharing: (n - n / 2) / 4,
        lines: 32,
        disk_cap_bytes: il.ssd_gib << 30,
        disk_used_bytes: (n / 2) * (100 << 20),
        spills_total: finished,
        spill_bytes_total: computed * BYTES_PER_POSITION,
        spills_pending: 0,
        restores_total: finished / 4,
        restore_bytes_total: computed / 4 * BYTES_PER_POSITION,
        restored_tokens_total: computed / 4,
        restore_wait_ns_total: finished / 4 * 12_000_000,
        restore_wait_max_ns: if finished >= 4 { 35_000_000 } else { 0 },
        il_on: il.on,
        il_whole_rows: il.whole_rows,
        il_push_rows: il.push_rows,
        il_gap_ms: il.gap_ms,
        il_share: il.share,
        il_burst_max_ms: il.burst_max_ms,
        il_reading: 0,
        il_queued: 0,
        keep_days: il.keep_days,
        extend: il.extend,
        lossy: il.lossy,
        lossy_want: il.lossy,
        // as the engine: the start window with extend on, at most 1,048,576 with it off; four ranks
        ctx_limit: if il.extend == 1 { cfg.max_context as u64 } else { (cfg.max_context as u64).min(1_048_576) },
        ranks: 4,
        image_numbers: 0,
        engram_cache_bytes: il.engram_mib << 20,
        engram_groups: il.engram_mib / 145,
        engram_pending_mib: 0,
        engram_lookups: finished * 1000,
        engram_hits: finished * 900,
        engram_lend_ok_total: 0,
        engram_lend_failed_total: 0,
        lent_owed_groups: 0,
        engram_huge_pct: 100,
        engram_evictions: finished * 10,
        store_numbers: numbers,
        mem_avail_min_bytes: 0,
        mem_avail_low_count: 0,
        ids_host_bytes: 5 << 20,
        ids_file_sessions: n,
        mem_avail_bytes: [11 << 30, 15 << 30, 15 << 30, 16 << 30],
        tenant_groups: [0, il.engram_mib / 145, 0, 2, 0, 0, 0, 0],
        tenant_models_groups: 0,
        kv_split: 0,
        conv_split: 0,
        quarter_slots: 0,
        quarter_numbers: 0,
        ghost_numbers: 0,
        split_pieces_total: 0,
        split_deferred_total: 0,
        revives_total: 0,
        joins_total: 0,
        join_bytes_total: 0,
        join_ns_total: 0,
        join_max_ns: 0,
        lend_busy_total: 0,
        join_short_total: 0,
        ..Default::default()
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

async fn generate(
    mut s: Submit,
    cancel: Arc<AtomicBool>,
    tx: &mpsc::UnboundedSender<Vec<u8>>,
    cfg: &MockConfig,
    sessions: &Sessions,
    ver: u32,
    pixels: Option<mpsc::UnboundedReceiver<(u32, Vec<u8>)>>,
    lease: Option<bool>,
) {
    let t0 = Instant::now();
    let mut done = Done {
        req_id: s.req_id,
        reason: DoneReason::Error,
        prompt_tokens: s.prompt.len() as u32,
        cached_tokens: 0,
        completion_tokens: 0,
        queue_us: 0,
        prefill_us: 0,
        decode_us: 0,
        error: String::new(),
        tail: None,
    };
    // a request that carries only its suffix: its prompt is the entry's history up to `n_prefix`, then the suffix
    if let Some((epoch, n_prefix)) = s.prefix {
        if ver < VERSION_PREFIX {
            done.error = "a prefix on a connection that did not say the version".into();
            let _ = tx.send(Frame::Done(done).encode());
            return;
        }
        let built = {
            let ss = sessions.lock().unwrap();
            let entry = ss.get(&(if s.base_session_id != 0 { s.base_session_id } else { s.session_id }));
            match entry {
                None => Err(crate::protocol::GONE_NO_ENTRY.to_string()),
                Some(e) if e.epoch != epoch => Err("the entry's epoch is another".to_string()),
                Some(e) if n_prefix as usize > e.n_reported => Err("n_prefix is past what the entry reported".to_string()),
                Some(e) => {
                    let mut p = e.hist[..n_prefix as usize].to_vec();
                    p.extend_from_slice(&s.prompt);
                    Ok(p)
                }
            }
        };
        match built {
            Ok(p) => {
                s.prompt = p;
                s.prefix = None;
                done.prompt_tokens = s.prompt.len() as u32;
            }
            Err(why) => {
                done.reason = DoneReason::PrefixGone;
                done.prompt_tokens = 0;
                done.error = why;
                let _ = tx.send(Frame::Done(done).encode());
                return;
            }
        }
    }
    // what a request rank 0 will not run ends with: the reason itself on a connection of VERSION_REFUSE, else Error (frames.h done_reason)
    let refusal = |r: DoneReason| if ver >= VERSION_REFUSE { r } else { DoneReason::Error };
    if s.prompt.len() >= cfg.max_context as usize {
        done.reason = refusal(DoneReason::TooLong);
        done.error = format!("{} tokens > {} maximum", s.prompt.len(), cfg.max_context);
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    if s.prompt.is_empty() || s.max_new_tokens == 0 || s.session_id == 0 {
        done.reason = refusal(DoneReason::Refused);
        done.error = format!("bad request: {} prompt tokens, max_new_tokens {}, session {}", s.prompt.len(), s.max_new_tokens, s.session_id);
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    // vision: a request with images is taken when its image part is what rank 0 takes (the frame was
    // checked when it was decoded; here, that the spans sit on the prompt's image placeholders). The
    // rows themselves are not used: the mock's answer does not depend on them.
    if let Err(e) = s.image_spans() {
        done.reason = refusal(DoneReason::Refused);
        done.error = format!("bad request: {e}");
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    // pixels: a well-formed frame the engine will not run (a grid that does not make its span's rows) is answered with its refusal
    if let Err(e) = s.pixel_grids() {
        done.reason = refusal(DoneReason::Refused);
        done.error = format!("bad request: {e}");
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    // a pulling request (version 8): each image asked for in turn with a PULL, its PIXELS waited for; a frame of the wrong length ends
    // the request in an error, as the engine's does; a cancel ends the wait
    if let Some(mut rx) = pixels {
        let grids = s.pixel_grids().unwrap_or_default();
        for (k, &(h, w)) in grids.iter().enumerate() {
            let _ = tx.send(Frame::Pull { req_id: s.req_id, image: k as u32 }.encode());
            loop {
                if cancel.load(Ordering::Relaxed) {
                    done.reason = DoneReason::Cancelled;
                    let _ = tx.send(Frame::Done(done).encode());
                    return;
                }
                match tokio::time::timeout(Duration::from_millis(20), rx.recv()).await {
                    Ok(Some((img, data))) if img == k as u32 => {
                        if data.is_empty() && lease.is_some() {
                            // the front-end let that image go (PIXELS with its gone flag): the request ends at once, never waiting
                            done.error = "its images were let go".into();
                            let _ = tx.send(Frame::Done(done).encode());
                            return;
                        }
                        if data.len() != crate::vision::PATCH_BYTES * h as usize * w as usize {
                            done.error = format!("image {}'s pixels came as {} bytes, its grid takes {}", k + 1, data.len(), crate::vision::PATCH_BYTES * h as usize * w as usize);
                            let _ = tx.send(Frame::Done(done).encode());
                            return;
                        }
                        break;
                    }
                    Ok(Some(_)) | Err(_) => continue,
                    Ok(None) => return,
                }
            }
        }
    }
    if let Some(again) = lease {
        // the prompt read ended (the engine's release_read_images): the front-end may let the images go unless they may be read again
        let st = Staged { req_id: s.req_id, state: STAGED_READ_ENDED, flags: if again { STAGED_MAY_READ_AGAIN } else { 0 }, ..Staged::default() };
        let _ = tx.send(Frame::Staged(st).encode());
    }
    let mut script = script(&s.prompt, &cfg.tok);
    if let Some((why, text)) = script.refuse.take() {
        done.reason = refusal(why);
        done.error = text;
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    let ablit = crate::protocol::ablit_slot(s.flags);
    let cached = {
        let ss = sessions.lock().unwrap();
        let hist = ss.get(&s.session_id).or_else(|| if s.base_session_id != 0 { ss.get(&s.base_session_id) } else { None });
        if hist.is_some_and(|h| h.ablit != ablit) {
            // rank 0 never continues or forks a session across two weights paths
            drop(ss);
            done.error = "session was made on the other weights path".into();
            let _ = tx.send(Frame::Done(done).encode());
            return;
        }
        hist.map_or(0, |h| lcp(&h.hist, &s.prompt)).min(s.prompt.len() - 1)
    };
    done.cached_tokens = cached as u32;
    let todo = s.prompt.len() - cached;
    let mut computed = 0usize;
    while computed < todo {
        let n = (todo - computed).min(CHUNK);
        if cfg.prefill_tok_per_s > 0.0 {
            tokio::time::sleep(Duration::from_secs_f64(n as f64 / cfg.prefill_tok_per_s)).await;
        }
        computed += n;
        let _ = tx.send(Frame::Progress { req_id: s.req_id, computed: computed as u32, total: todo as u32 }.encode());
        if cancel.load(Ordering::Relaxed) {
            break;
        }
    }
    COMPUTED.fetch_add(computed as u64, Ordering::Relaxed);
    let t_first = Instant::now();
    done.prefill_us = (t_first - t0).as_micros() as u64;

    if ablit > 0 && !script.endless {
        let tag = if ablit == 1 { "[ablit] ".to_string() } else { format!("[ablit{ablit}] ") };
        script.body.insert_str(0, &tag);
    }
    let pre = cfg.tok.encode(&script.prefix);
    let plain = |t: &str| -> Vec<u32> { t.chars().flat_map(|c| cfg.tok.encode(c.encode_utf8(&mut [0; 4]))).collect() };
    let mut body = match script.plain.as_deref().and_then(|p| script.body.find(p).map(|at| (at, at + p.len()))) {
        Some((a, b)) => {
            let mut v = cfg.tok.encode(&script.body[..a]);
            v.extend(plain(&script.body[a..b]));
            v.extend(cfg.tok.encode(&script.body[b..]));
            v
        }
        None => cfg.tok.encode(&script.body),
    };
    if !script.endless {
        body.push(1);
    }
    let mut generated: Vec<u32> = Vec::new();
    let mut i = 0;
    done.reason = loop {
        if cancel.load(Ordering::Relaxed) {
            break DoneReason::Cancelled;
        }
        if generated.len() >= s.max_new_tokens as usize {
            break DoneReason::Length;
        }
        if script.stop_after.is_some_and(|n| generated.len() >= n) {
            break DoneReason::Cancelled; // the engine's stop: rank 0 ends a request that sent tokens with Cancelled and its tail
        }
        if script.fail_after.is_some_and(|n| generated.len() >= n) {
            done.error = "mock: the engine failed mid-reply".into();
            break DoneReason::Error;
        }
        if s.prompt.len() + generated.len() >= cfg.max_context as usize {
            break DoneReason::Context;
        }
        let id = if i < pre.len() { pre[i] } else { body[(i - pre.len()) % body.len()] };
        i += 1;
        generated.push(id);
        // LOGPROBS: -0.5 for every id; its alternatives the id itself, then the ids of the alphabet, each 1 less likely. From 4 on the last
        // place is empty, as the engine leaves one it has no candidate for (id -1 at -infinity: sample.cu)
        let logprobs = (s.flags & FLAG_LOGPROBS != 0).then(|| vec![-0.5f32]);
        let n_top = if logprobs.is_some() { s.n_top_logprobs as usize } else { 0 };
        let alt = if n_top > 1 { cfg.tok.encode("abcdefghijklmnopqrstuvwxyz") } else { Vec::new() };
        let top = (n_top > 0).then(|| {
            (0..n_top)
                .map(|k| match k {
                    0 => (id, -0.5),
                    k if k + 1 == n_top && n_top >= 4 => (u32::MAX, f32::NEG_INFINITY),
                    k => alt.get(k - 1).map_or((u32::MAX, f32::NEG_INFINITY), |&a| (a, -0.5 - k as f32)),
                })
                .collect()
        });
        let _ = tx.send(Frame::Tokens(Tokens { req_id: s.req_id, ids: vec![id], logprobs, top }).encode());
        if s.stop_ids.contains(&id) {
            break DoneReason::Stop;
        }
        if !script.endless && i >= pre.len() + body.len() {
            break DoneReason::Length; // the script ran out without a stop id (ignore_eos)
        }
        if !cfg.delay.is_zero() {
            tokio::time::sleep(cfg.delay).await;
        }
    };
    done.completion_tokens = generated.len() as u32;
    done.decode_us = t_first.elapsed().as_micros() as u64;
    if s.flags & FLAG_KEEP != 0 {
        // the last sampled id has no KV yet
        let mut hist = s.prompt.clone();
        hist.extend_from_slice(&generated[..generated.len().saturating_sub(1)]);
        let mut ss = sessions.lock().unwrap();
        // the epoch changes when the run starts below what the last DONE reported; appends keep it
        let epoch = match ss.get(&s.session_id) {
            Some(old) if lcp(&old.hist, &s.prompt) >= old.n_reported => old.epoch,
            _ => EPOCHS.fetch_add(1, Ordering::Relaxed),
        };
        done.tail = (ver >= VERSION_PREFIX).then_some(DoneTail { epoch, n_hist: hist.len() as u32 });
        let n_reported = hist.len();
        if script.forget {
            ss.remove(&s.session_id);
        } else {
            ss.insert(s.session_id, Entry { hist, ablit, epoch, n_reported });
        }
    } else {
        sessions.lock().unwrap().remove(&s.session_id);
        done.tail = (ver >= VERSION_PREFIX).then_some(DoneTail { epoch: 0, n_hist: 0 });
    }
    FINISHED.fetch_add(1, Ordering::Relaxed);
    let kept = done.tail.is_some_and(|t| t.n_hist > 0);
    let _ = tx.send(Frame::Done(done).encode());
    if kept && CTL.lock().unwrap().get(&cfg.socket).is_some_and(|c| c.drop_after_done) {
        sessions.lock().unwrap().remove(&s.session_id);
        let _ = tx.send(Frame::Dropped(vec![s.session_id]).encode());
    }
}

struct Script {
    /// reasoning (and `</think>`), sent once
    prefix: String,
    /// the answer, then EOS; repeated without EOS if endless
    body: String,
    endless: bool,
    /// `MOCK_THINK_LOOP_GONE`: a cancelled run's conversation is dropped right after its DONE (as an entry that left both the store
    /// and the disk tier is), so a request that names it is answered `PrefixGone`
    forget: bool,
    /// The part of the body encoded one character at a time, so control-token spellings in it are plain tokens: `MOCK_SPELLED`'s
    /// whole answer (a reply that writes about the template, not one that uses it), `MOCK_VALUE_SPELLS_CLOSER`'s string value
    plain: Option<String>,
    /// `MOCK_FAIL_AFTER <n>`: the engine fails the request after n ids (DONE error, mid-reply)
    fail_after: Option<usize>,
    /// `MOCK_REFUSE <why>`: the request ends before its prefill with this reason and rank 0's text for it
    refuse: Option<(DoneReason, String)>,
    /// `MOCK_STOP_AFTER <n>`: the engine's stop cuts the request after n ids (DONE `Cancelled`, with its tail)
    stop_after: Option<usize>,
}

fn snippet(s: &str, n: usize) -> String {
    let t: String = s.trim().chars().take(n).collect();
    t.replace('\n', " ")
}

fn script(ids: &[u32], tok: &Tokenizer) -> Script {
    let prompt = tok.decode(ids);
    let id = |s: &str| tok.token_id(s);
    let (think_start, think_end) = (id(THINK_START), id(THINK_END));
    let thinking = think_start.is_some() && ids.last().copied() == think_start;
    let in_reasoning = match ids.iter().rposition(|&x| Some(x) == think_start) {
        Some(p) => !ids[p..].iter().any(|&x| Some(x) == think_end),
        None => false,
    };
    let has_tools = prompt.contains("## Tools\n\nYou have access to a set of tools");
    let last_user = match ids.iter().rposition(|&x| Some(x) == id(USER_SP)) {
        Some(p) => {
            let seg = &ids[p + 1..];
            let end = seg.iter().position(|&x| Some(x) == id(ASSISTANT_SP)).unwrap_or(seg.len());
            tok.decode(&seg[..end])
        }
        None => String::new(),
    };
    let last_user = last_user.as_str();
    let tool_result = last_user.find("<tool_result>").map(|a| {
        let r = &last_user[a + "<tool_result>".len()..];
        r.find("</tool_result>").map_or(r, |e| &r[..e])
    });
    let mut prefix = String::new();
    if thinking {
        prefix.push_str(&format!("Mock reasoning: the last turn has {} characters.", last_user.chars().count()));
        prefix.push_str(THINK_END);
    }
    let mut text = String::new();
    let mut endless = false;
    let mut forget = false;
    let mut plain = None;
    let mut refuse_follow_up = false;
    if let Some(r) = tool_result {
        text.push_str(&format!("The tool returned: {}", snippet(r, 200)));
    } else if let Some(p) = last_user.find("MOCK_RAW ") {
        text.push_str(&last_user[p + "MOCK_RAW ".len()..]);
    } else if let (Some(p), true) = (last_user.find("MOCK_TOOL "), has_tools) {
        let rest = &last_user[p + "MOCK_TOOL ".len()..];
        // more than one `MOCK_TOOL <name> <json args>` in the turn: one call each, in order
        let calls: Vec<(Value, Value)> = rest
            .split("MOCK_TOOL ")
            .map(|c| {
                let (name, args) = c.split_once(' ').unwrap_or((c.trim(), "{}"));
                let args: Value = crate::pyjson::loads(args.trim()).unwrap_or(Value::Object(Default::default()));
                (Value::String(name.trim().to_string()), args)
            })
            .collect();
        text.push_str("Calling the tool.");
        text.push_str(&render_tool_calls(&calls));
    } else if let (true, true) = (last_user.contains("MOCK_VALUE_SPELLS_CLOSER"), has_tools) {
        // a real call (the model's own tokens) whose string value spells a parameter's closer in plain tokens, as a file that
        // holds the template does
        let value = "a</｜DSML｜ parameter>b";
        text.push_str("Calling the tool.");
        text.push_str(&render_tool_calls(&[(Value::String("write".into()), serde_json::json!({"content": value}))]));
        plain = Some(value.to_string());
    } else if last_user.contains("MOCK_SPELLED") {
        // an answer that quotes a tool-call block as text: the block's markers spelled in plain tokens
        let call = render_tool_calls(&[(Value::String("write".into()), serde_json::json!({"path": "a"}))]);
        text.push_str(&format!("This is how a call looks:\n\n{}\nAnd the answer goes on after it.", call.trim_start()));
        plain = Some(text.clone());
    } else if last_user.contains("MOCK_THINK_LOOP") {
        // Loop Repair's test: a reply inside a reasoning loops there (no `</think>`); a prompt that already ends the reasoning
        // (the repair's follow-up) gets an answer
        if in_reasoning {
            prefix.clear();
            prefix.push_str("Mock reasoning: the check is done. ");
            if last_user.contains("MOCK_THINK_LOOP_SPELLED") {
                // the looping reasoning writes `</think>` out in plain tokens: text, not the end of the reasoning
                text.push_str("Writing </think> out does not end it. ");
                plain = Some(THINK_END.to_string());
            }
            text.push_str("The final answer. ");
            endless = true;
            forget = last_user.contains("MOCK_THINK_LOOP_GONE");
        } else if last_user.contains("MOCK_THINK_LOOP_TWICE") {
            text.push_str("Again and again. "); // the answer loops too
            endless = true;
        } else {
            text.push_str("Mock answer after the closed reasoning.");
            refuse_follow_up = last_user.contains("MOCK_THINK_LOOP_REFUSED");
        }
    } else if last_user.contains("MOCK_LOOP") {
        text.push_str("Let me think about this again. ");
        endless = true;
    } else if let Some(p) = last_user.find("MOCK_LONG") {
        let n: usize = last_user[p + 9..].split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(1000);
        for k in 0..n {
            text.push_str(&format!("word{k} ")); // not periodic, so the loop guard leaves it alone
        }
    } else {
        text.push_str(&format!("Mock reply to: {}", snippet(last_user, 200)));
    }
    let fail_after = last_user.find("MOCK_FAIL_AFTER ").and_then(|p| last_user[p + "MOCK_FAIL_AFTER ".len()..].split_whitespace().next()?.parse().ok());
    let refuse = last_user.find("MOCK_REFUSE ").and_then(|p| match last_user[p + "MOCK_REFUSE ".len()..].split_whitespace().next()? {
        "too_long" => Some((DoneReason::TooLong, format!("{n} tokens > {n} maximum", n = ids.len()))),
        "memory" => Some((DoneReason::TooLong, "the pool of 8913 numbers cannot hold this request: 2100000 positions need 641 numbers".to_string())),
        "input" => Some((DoneReason::Refused, "bad sampling parameters".to_string())),
        "stopping" => Some((DoneReason::Unavailable, "the server is stopping".to_string())),
        _ => None,
    });
    let refuse = refuse.or_else(|| refuse_follow_up.then(|| (DoneReason::TooLong, format!("{n} tokens > {n} maximum", n = ids.len()))));
    let stop_after = last_user.find("MOCK_STOP_AFTER ").and_then(|p| last_user[p + "MOCK_STOP_AFTER ".len()..].split_whitespace().next()?.parse().ok()).filter(|&n: &usize| n >= 1);
    Script { prefix, body: text, endless, forget, plain, fail_after, refuse, stop_after }
}

#[cfg(test)]
mod socket_tests {
    use super::*;

    /// A mock started on a path a live engine listens on (the default path, a mock started without --socket) refuses it and
    /// leaves the socket in place, so the live front end's next reconnect still reaches the engine.
    #[tokio::test]
    async fn a_mock_never_takes_a_live_engines_socket() {
        let path = std::env::temp_dir().join(format!("dsfront-mock-live-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let live = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let cfg = MockConfig {
            socket: path.clone(),
            tok: Arc::new(crate::tokenizer::synthetic::tokenizer()),
            delay: Duration::ZERO,
            prefill_tok_per_s: 0.0,
            max_context: 1 << 20,
            version: crate::protocol::VERSION_PREFIX,
            seen: None,
            lease_max: crate::mock::MOCK_LEASES,
        };
        let r = tokio::time::timeout(Duration::from_secs(2), run(cfg)).await;
        assert!(matches!(r, Ok(Err(ref e)) if e.kind() == std::io::ErrorKind::AddrInUse), "the mock refuses the live socket: {r:?}");
        assert!(std::os::unix::net::UnixStream::connect(&path).is_ok(), "the live engine's socket is still there");
        drop(live);
        let _ = std::fs::remove_file(&path);
    }
}


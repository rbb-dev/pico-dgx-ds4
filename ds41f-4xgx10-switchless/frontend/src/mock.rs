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
use crate::protocol::{read_frame, ConfigFrame, Done, DoneReason, DoneTail, EngineStats, Frame, HelloEngine, Submit, Tokens, FLAG_ABLIT, FLAG_KEEP, FLAG_LOGPROBS, FLAG_PIXELS, VERSION, VERSION_PREFIX, VERSION_REFUSE};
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
    pub version: u32,
    /// What it saw, in order (a test's view of the front-end); None: not recorded.
    pub seen: Option<Arc<Mutex<Vec<Seen>>>>,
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
}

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
    ablit: bool,
    epoch: u64,
    n_reported: usize,
}

/// session id -> its entry
type Sessions = Arc<Mutex<HashMap<u64, Entry>>>;

/// The epochs handed out: never 0.
static EPOCHS: AtomicU64 = AtomicU64::new(1000);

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
    loop {
        let (stream, _) = listener.accept().await?;
        eprintln!("mock engine: front-end connected");
        tokio::spawn(connection(stream, cfg.clone(), sessions.clone()));
    }
}

async fn connection(stream: UnixStream, cfg: MockConfig, sessions: Sessions) {
    note(&cfg, Seen::Open);
    let (mut rd, mut wr) = stream.into_split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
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
    let mut greeted = false;
    let mut il = MockIl::default();
    loop {
        let (ty, p) = match read_frame(&mut rd).await {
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
            Frame::Hello { version } => {
                note(&cfg, Seen::Hello(version));
                if version != VERSION && !((VERSION_PREFIX..=VERSION_REFUSE).contains(&version) && cfg.version >= version) {
                    eprintln!("mock engine: front-end speaks version {version}");
                    break;
                }
                ver = version;
                if version >= VERSION_PREFIX {
                    let _ = tx.send(Frame::HelloEngine(HelloEngine { version, ..hello.clone() }).encode());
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
                let flag = Arc::new(AtomicBool::new(false));
                cancels.lock().unwrap().insert(s.req_id, flag.clone());
                let (tx, cfg, sessions, cancels) = (tx.clone(), cfg.clone(), sessions.clone(), cancels.clone());
                tokio::spawn(async move {
                    let req_id = s.req_id;
                    generate(s, flag, &tx, &cfg, &sessions, ver).await;
                    cancels.lock().unwrap().remove(&req_id);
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

async fn generate(mut s: Submit, cancel: Arc<AtomicBool>, tx: &mpsc::UnboundedSender<Vec<u8>>, cfg: &MockConfig, sessions: &Sessions, ver: u32) {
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
    let mut script = script(&s.prompt, &cfg.tok);
    if let Some((why, text)) = script.refuse.take() {
        done.reason = refusal(why);
        done.error = text;
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    let ablit = s.flags & FLAG_ABLIT != 0;
    let cached = {
        let ss = sessions.lock().unwrap();
        let hist = ss.get(&s.session_id).or_else(|| if s.base_session_id != 0 { ss.get(&s.base_session_id) } else { None });
        if hist.is_some_and(|h| h.ablit != ablit) {
            // rank 0 never continues or forks a session across the two weights paths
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

    if ablit && !script.endless {
        script.body.insert_str(0, "[ablit] ");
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
    let _ = tx.send(Frame::Done(done).encode());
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
        };
        let r = tokio::time::timeout(Duration::from_secs(2), run(cfg)).await;
        assert!(matches!(r, Ok(Err(ref e)) if e.kind() == std::io::ErrorKind::AddrInUse), "the mock refuses the live socket: {r:?}");
        assert!(std::os::unix::net::UnixStream::connect(&path).is_ok(), "the live engine's socket is still there");
        drop(live);
        let _ = std::fs::remove_file(&path);
    }
}


//! OpenAI-compatible HTTP server: /v1/models, /v1/chat/completions (streaming and not), /health; and
//! Anthropic's /v1/messages (+ count_tokens) and OpenAI's /v1/responses through DeepSeek's deepseek-recipe
//! (recipe_routes.rs).
//!
//! Requests are rendered with the publisher's chat encoding the way the kit's SGLang does it (tools
//! hosted on a leading system message, effort tiers from chat_template_kwargs or reasoning_effort),
//! matched to a session for prefix reuse, sent to rank 0, and the streamed ids are decoded, checked
//! for stop strings and loops, and parsed into reasoning, content and tool calls.

use crate::encoding::{api_tool_name, encode_messages, Delta, EncodeOptions, Encoding, StreamCollect, StreamParser, ThinkingMode};
use crate::dashboard::ReqMeta;
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{DoneReason, Submit, FLAG_ABLIT, FLAG_KEEP, FLAG_SEED};
use crate::pyjson::truthy;
use crate::session::{Cut, ImageKey, Resume, SessionTable, Turn};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[path = "recipe_routes.rs"]
mod recipe_routes;

/// What the dashboard shows as a request's endpoint and priority: there is one endpoint and the engine has no priorities.
const ENDPOINT: &str = "/v1/chat/completions";
const PRIORITY: &str = "normal";

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    /// Also serve `{model_name}-ablit`: a request naming it runs on the ablated weights path.
    pub ablit_alias: bool,
    /// The host names the dashboard answers (its requests' Host): the listen addresses, localhost, and --dashboard-host's.
    /// A request naming another host is refused, so a page that rebinds a name of its own to this address gets nothing.
    pub dashboard_hosts: Vec<String>,
    pub api_key: Option<String>,
    /// Default and cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS).
    pub max_tokens_cap: u32,
    /// Reasoning effort budget when the request names none.
    pub default_effort: i64,
    /// The chat encoding: the weights' own encoding.py (V4.1, or 1017's).
    pub encoding: Encoding,
    pub default_thinking: bool,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub loop_guard: Option<LoopGuard>,
    /// Loop Repair (repair.rs): when the guard sees a loop in the reasoning, the reasoning ends there and the model answers in the same
    /// reply. The default, and the file that keeps a dashboard change across restarts (None: not kept).
    pub loop_repair: bool,
    pub loop_repair_file: Option<std::path::PathBuf>,
    pub tokenize_threads: usize,
    /// Write each request, its prompt and its ids here, and at its end the output's ids (debugging and
    /// bench traces; holds conversation text).
    pub dump_dir: Option<std::path::PathBuf>,
    /// How long a request waits while the engine is down (the ring lent, or a restart) before it is
    /// answered 503 with Retry-After.
    pub hold: Duration,
    /// vision: the encoder container's address (host:port, --vision-addr), used with `VisionKind::Container`
    pub vision_addr: Option<String>,
    /// vision: where images are encoded (--vision): `Container` asks `vision_addr` for rows; `Engine` asks the media worker at
    /// `media_addr` for padded pixels and sends them in the SUBMIT
    pub vision: crate::vision::VisionKind,
    /// vision: the media worker's address (--media-addr), used with `VisionKind::Engine`
    pub media_addr: Option<String>,
    /// vision: the most rows (image tokens) the images of one request may take together
    /// (--max-image-rows); memory on rank 0's box follows rows, not the number of images
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// vision: the most rows the image requests being answered may take together
    /// (--max-image-rows-in-flight); a request that does not fit is answered 429 with Retry-After
    pub max_image_rows_in_flight: usize,
    /// The fan tool (`--fan-tool`, src/fans.rs): None, and the dashboard has no COOLING AND CLOCK box
    pub fan_tool: Option<std::path::PathBuf>,
    /// The most memory the session table may hold, in MiB, counted by what its buffers allocate (--front-table-mib;
    /// 0, the default: no limit); the oldest idle sessions go first.
    pub front_table_mib: usize,
    /// The most memory the process may hold, in MiB, as the kernel counts it (--front-mib; 0, the default: not watched): over it, idle
    /// sessions are dropped and no image request is taken.
    pub front_mib: usize,
    /// The most memory the image rows in flight count for against `front_table_mib` (--front-image-mib). With `VisionKind::Engine`
    /// it is also what one request's pixels may take, counted as the media worker's frames arrive: past it the request is refused (413).
    pub front_image_mib: usize,
}

impl ServerConfig {
    /// The address image and video requests go to: the container's, or with `VisionKind::Engine` the media worker's.
    pub fn image_addr(&self) -> Option<&str> {
        match self.vision {
            crate::vision::VisionKind::Container => self.vision_addr.as_deref(),
            crate::vision::VisionKind::Engine => self.media_addr.as_deref(),
        }
    }
}

pub const DEFAULT_FRONT_TABLE_MIB: usize = 0;
pub const DEFAULT_FRONT_MIB: usize = 0;
pub const DEFAULT_FRONT_IMAGE_MIB: usize = 400;
/// What the process holds besides its session table and its image rows, in MiB (tokenizer, request bodies, allocator); the memory
/// cap adds a margin of 10 % over the sum of the three.
pub const FRONT_BASE_MIB: usize = 107;

/// The session table's bound that follows from the one memory cap `--front-mib`: the cap is (base + table) x 1.1, and the
/// table's bound holds the image rows in flight too (counted up to `--front-image-mib`, `SessionTable::set_image_bytes`), so the
/// table is the cap over 1.1 less the base: with every image byte in flight the sessions keep the bound less `image_mib`. 0 (no
/// cap): 0 (no bound). Never less than 16 MiB more than the image rows, so that a small cap bounds the table instead of switching
/// its bound off.
pub fn table_mib_from_front(front_mib: usize, image_mib: usize) -> usize {
    if front_mib == 0 {
        return 0;
    }
    (front_mib * 10 / 11).saturating_sub(FRONT_BASE_MIB).max(image_mib + 16)
}
/// How often the process's memory is read against `front_mib`.
pub const FRONT_WATCH_EVERY: Duration = Duration::from_secs(10);

/// The default body limit: 64 MiB, which holds a 1M-token prompt several times over. Image and video
/// requests may need more (--max-body-mb); see docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    /// vision: the rows held by the image requests in flight (text requests never touch it)
    pub image_rows: Arc<crate::vision::RowsInFlight>,
    /// The Sparks' fan profile, through the fan tool (none without `--fan-tool`)
    pub fans: crate::fans::Fans,
    sessions: Mutex<SessionTable>,
    governor: Mutex<crate::session::Governor>,
    think_end_id: Option<u32>,
    /// `｜DSML｜`, the model's own token in every tool-call marker (a reply read as ids tells a call from its spelling by it)
    dsml_id: Option<u32>,
    counter: AtomicU64,
    /// Loop Repair's switch and counts (repair.rs)
    pub repair: crate::repair::LoopRepair,
}

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id("</think>");
        let dsml_id = tok.token_id(crate::encoding::DSML);
        let repair = crate::repair::LoopRepair::new(cfg.loop_repair, cfg.loop_repair_file.clone());
        let gate = Gate::new(cfg.hold);
        let image_rows = crate::vision::RowsInFlight::new(cfg.max_image_rows_in_flight);
        image_rows.set_pixels(cfg.vision == crate::vision::VisionKind::Engine);
        let fans = crate::fans::Fans::new(cfg.fan_tool.clone());
        let mut table = SessionTable::new(256, 16 << 20);
        table.set_byte_limits(cfg.front_table_mib << 20, cfg.front_image_mib << 20);
        table.defer_limits();
        let app = Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            image_rows,
            fans,
            sessions: Mutex::new(table),
            governor: Mutex::new(Default::default()),
            think_end_id,
            dsml_id,
            counter: AtomicU64::new(0),
            repair,
        });
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            let (weak, mut rx) = (Arc::downgrade(&app), app.engine.watch_info());
            rt.spawn(async move {
                loop {
                    let hello = rx.borrow_and_update().clone();
                    if let Some(info) = hello {
                        let Some(app) = weak.upgrade() else { return };
                        app.apply_engine_limits(&info);
                    }
                    if rx.changed().await.is_err() {
                        return;
                    }
                }
            });
        }
        app
    }

    /// The table's limits from the engine's HELLO, as soon as it is known (before any request) and at every reconnect: the
    /// saved table loaded at start keeps all its sessions up to what the engine can keep.
    fn apply_engine_limits(&self, info: &crate::protocol::HelloEngine) {
        let released = {
            let mut t = self.sessions.lock().unwrap();
            t.keep_for(info.keep_positions, info.max_context);
            t.trim_to_limits()
        };
        for s in released {
            self.engine.release(s);
        }
    }

    /// The served name that asks for the ablated path, when it is served.
    pub fn ablit_name(&self) -> Option<String> {
        self.cfg.ablit_alias.then(|| format!("{}-ablit", self.cfg.model_name))
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().load(path, &self.tok, max_age_s) {
            Ok(n) => format!("session table: {n} sessions from {}", path.display()),
            Err(e) if e.is_empty() => format!("session table: none saved at {}", path.display()),
            Err(e) => format!("session table: none taken ({e})"),
        }
    }

    /// The session table for the next start (session.rs `save`): what happened, for the log.
    pub fn save_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match crate::session::save_table(&self.sessions, path, max_age_s).map(|(n, _)| n) {
            Ok(n) => format!("session table: {n} sessions saved to {}", path.display()),
            Err(e) => format!("session table: NOT saved: {e}"),
        }
    }

    /// While serving, saves the session table every `every` when it changed (session.rs `save_if_changed`): copied under
    /// the lock, written after it on a blocking thread, so requests never wait for the disk. A failed save logs one line
    /// and is tried again at the next interval; `every` of zero starts nothing.
    pub fn spawn_table_saver(self: &Arc<Self>, path: std::path::PathBuf, max_age_s: u64, every: Duration) {
        if every.is_zero() {
            return;
        }
        let app = self.clone();
        tokio::spawn(async move {
            let mut saved = app.sessions.lock().unwrap().changes();
            let mut failing = false;
            let mut tick = tokio::time::interval(every);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            tick.tick().await;
            loop {
                tick.tick().await;
                let (a, p) = (app.clone(), path.clone());
                let Ok((back, r)) = tokio::task::spawn_blocking(move || {
                    let mut s = saved;
                    let r = crate::session::save_if_changed(&a.sessions, &mut s, &p, max_age_s);
                    (s, r)
                })
                .await
                else {
                    continue;
                };
                saved = back;
                match r {
                    Some(Err(e)) if !failing => {
                        eprintln!("session table: NOT saved: {e} (tried again every {} s)", every.as_secs());
                        failing = true;
                    }
                    Some(Ok(_)) => {
                        failing = false;
                        eprintln!("{}", app.status_line());
                    }
                    _ => {}
                }
            }
        });
    }

    /// What the table and the process hold now, as one log line (`session::front_status`).
    pub fn status_line(&self) -> String {
        let (bytes, sessions, tokens) = self.sessions.lock().unwrap().stats();
        crate::session::front_status(bytes, sessions, tokens, crate::session::vm_rss_bytes(), crate::session::vm_hwm_bytes())
    }

    /// Logs `status_line` every `every` while the table has changed since the last line.
    pub fn spawn_front_status(self: &Arc<Self>, every: Duration) {
        let app = self.clone();
        tokio::spawn(async move {
            let mut seen = u64::MAX;
            let mut tick = tokio::time::interval(every);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            tick.tick().await;
            loop {
                tick.tick().await;
                let changes = app.sessions.lock().unwrap().changes();
                if changes != seen {
                    seen = changes;
                    let a = app.clone();
                    if let Ok(line) = tokio::task::spawn_blocking(move || a.status_line()).await {
                        eprintln!("{line}");
                    }
                }
            }
        });
    }

    /// Every `every`, reads the process's memory against `--front-mib` (`govern_once`); zero starts nothing.
    pub fn spawn_front_governor(self: &Arc<Self>, every: Duration) {
        if every.is_zero() || self.cfg.front_mib == 0 {
            return;
        }
        let app = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(every);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let a = app.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    if let Some(rss) = crate::session::vm_rss_bytes() {
                        a.govern(rss);
                    }
                })
                .await;
            }
        });
    }

    /// The process holds `rss` bytes: over `--front-mib`, idle sessions are dropped (and released on the engine; see
    /// `session::Governor` for when it stops), the allocator gives back what it can, and image requests are refused until a
    /// later reading is under the limit.
    pub(crate) fn govern(&self, rss: usize) {
        let limit = self.cfg.front_mib << 20;
        let g = self.governor.lock().unwrap().step(&mut self.sessions.lock().unwrap(), rss, limit);
        self.image_rows.set_refusing(g.over);
        for s in &g.released {
            self.engine.release(*s);
        }
        if !g.released.is_empty() {
            crate::session::trim_heap();
            eprintln!("front-end memory {} MiB over its limit of {} MiB: {} idle sessions dropped", rss >> 20, self.cfg.front_mib, g.released.len());
        }
        if let Some(line) = g.held_elsewhere {
            eprintln!("{line}");
        }
    }

    fn random_hex(&self, n: usize) -> String {
        // splitmix64 over time and a counter: ids only need to be unique
        let mut x = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
            ^ self.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
        let mut s = String::new();
        while s.len() < n {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            s.push_str(&format!("{z:016x}"));
        }
        s.truncate(n);
        s
    }
}

pub fn router(app: Arc<App>) -> Router {
    let max_body = app.cfg.max_body_bytes;
    let routes = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/messages", post(recipe_routes::messages))
        .route("/v1/messages/count_tokens", post(recipe_routes::count_tokens))
        .route("/v1/responses", post(recipe_routes::responses))
        .merge(crate::dashboard::routes());
    body_limit(routes, max_body).with_state(app)
}

/// Bodies over `max` bytes are answered 413 before a handler runs.
fn body_limit<S: Clone + Send + Sync + 'static>(routes: Router<S>, max: usize) -> Router<S> {
    routes.layer(axum::extract::DefaultBodyLimit::max(max))
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    ApiError(status, kind.to_string(), msg.into()).response()
}

/// A request's failure: its status, error type and message. The answer, or once a stream has started
/// (a stream that waited at the gate), its error event.
struct ApiError(StatusCode, String, String);

impl ApiError {
    fn json(&self) -> Value {
        json!({"error": {"message": self.2, "type": self.1, "param": null, "code": self.0.as_u16()}})
    }
    fn response(&self) -> Response {
        (self.0, [("content-type", "application/json")], self.json().to_string()).into_response()
    }
}

/// Refused at the gate: 503, with Retry-After as an answer.
fn refused(r: Refused) -> ApiError {
    let msg = match r {
        Refused::Held(t) => format!("the engine has been down for the {} s this request waited (the ring is lent to a development job, or the engine restarts); try again later", t.as_secs()),
        Refused::Closing => "the server is shutting down".into(),
    };
    ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg)
}

/// What a request refused for the image rows in flight is told to wait before it tries again: image
/// requests take seconds (about half a second per full-size image to encode, then the prefill).
const IMAGE_RETRY_AFTER_S: u64 = 5;

/// The limit on image work in flight (--max-image-rows-in-flight). The cap on one request's rows
/// (--max-image-rows) bounds one request; several at once multiply it, on a box where running out of
/// memory hangs rank 0. So a request with images takes its share of a budget of rows before anything
/// is done for it (before the encoder, the read of the rows and the engine), and gives it back when
/// it ends: answered, failed or abandoned by its client. What it will take is not known until the
/// encoder has answered, so it first holds the most its images can take (1100 rows each, at most the
/// request cap), and from the encoder's answer on what they do take. A clip's frames are image parts
/// by the time a request gets here (video.rs), so they are counted like any other image; the decoding
/// before that is one clip at a time in the encoder.
///
/// A request that does not fit is refused at once: 429 with Retry-After. It is not queued, because a
/// waiting request is its body held in memory (megabytes of inline images each) for as long as the
/// ones ahead of it take, and that queue would need a bound and a time limit of its own; the clients'
/// SDKs retry a 429 after Retry-After by themselves. A text request has no images and is never
/// counted, delayed or refused here.
pub(crate) fn hold_image_rows(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), Response> {
    if p.images.is_empty() {
        return Ok(());
    }
    if budget.refusing() {
        eprintln!("front-end memory is over its limit (--front-mib): a request with {} images and video frames is answered 429", p.images.len());
        let msg = "the front-end is over its memory limit (--front-mib) and takes no image requests until it is under; try again in a few seconds";
        let mut resp = error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg);
        resp.headers_mut().insert("retry-after", IMAGE_RETRY_AFTER_S.into());
        return Err(resp);
    }
    let rows = crate::vision::rows_estimate(p.images.len(), cfg.max_image_rows);
    match budget.reserve(rows) {
        Ok(held) => {
            p.rows_held = Some(held);
            Ok(())
        }
        Err(in_flight) => {
            eprintln!("image rows in flight: {in_flight} of {}; a request with {} images and video frames (up to {rows} rows) is answered 429", budget.max(), p.images.len());
            let msg = format!(
                "too much image work in flight: the image requests being answered hold {in_flight} of {} image tokens (--max-image-rows-in-flight) and this request's {} images and video frames may take up to {rows}; try again in a few seconds",
                budget.max(),
                p.images.len()
            );
            let mut resp = error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg);
            resp.headers_mut().insert("retry-after", IMAGE_RETRY_AFTER_S.into());
            Err(resp)
        }
    }
}

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
const KEEP_ALIVE: Duration = Duration::from_secs(5);

fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

pub(crate) fn check_auth(app: &App, headers: &HeaderMap) -> Result<(), Box<Response>> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    // `Authorization: Bearer KEY`, or Anthropic's `x-api-key: KEY` (its SDKs and Claude Code with ANTHROPIC_API_KEY)
    let got = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(str::trim)
        .unwrap_or("");
    // constant-time comparison
    let ok = got.len() == key.len() && got.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
    if ok {
        Ok(())
    } else {
        Err(Box::new(error(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key")))
    }
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.gate.held() {
        let msg = format!("the ring is lent to a development job: requests wait up to {} s\n", app.gate.hold_limit().as_secs());
        (StatusCode::SERVICE_UNAVAILABLE, msg).into_response()
    } else if app.engine.info().is_some() {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "engine not connected\n").into_response()
    }
}

/// The /v1/models body: `max_model_len` is the window the engine reported in its HELLO (null while none is connected).
fn models_body(names: &[String], max_len: Option<u32>) -> Value {
    let data: Vec<Value> = names
        .iter()
        .map(|id| json!({"id": id, "object": "model", "created": 0, "owned_by": "dsgb10", "root": id, "max_model_len": max_len}))
        .collect();
    json!({"object": "list", "data": data})
}

/// Loop Repair's follow-up not sent because the request's max_tokens is used up (its reply ends at its length).
const NO_BUDGET: &str = "the request's max_tokens is used up";

/// A request refused before its SUBMIT reached the engine: the engine's copy of the conversation is as it was, so the session is
/// given up (out of the request, kept if it has finished a turn), never abandoned (abandoning forgets a conversation the engine still
/// holds, so its next turn would be read again from the start). A session that never finished a turn (a fork, a new conversation) is
/// dropped by `give_up`; the engine never had it, so nothing is released.
fn unsent(app: &App, session_id: u64) {
    app.sessions.lock().unwrap().give_up(session_id);
}

/// The session a request planned, from its plan to its SUBMIT. A request that ends in between (an error, or a client that leaves
/// while its prompt is tokenised: hyper drops the handler) gives the session up when this is dropped, once (`unsent`); it never stays
/// in a request forever (never evicted, never continued in place, a fork's base pinned). `sent` hands the session to the request.
/// Made on the planning thread and sent with the plan, so a plan nobody reads (the request gone before or after the plan was put in
/// the channel) is given up when the channel drops it.
struct Planned {
    app: Arc<App>,
    session_id: u64,
    armed: bool,
}

impl Planned {
    fn sent(mut self) {
        self.armed = false;
    }
}

impl Drop for Planned {
    fn drop(&mut self) {
        if self.armed {
            unsent(&self.app, self.session_id);
        }
    }
}

/// `plan_shared` on a blocking thread, the sessions it evicts released on the engine there; the plan comes with its `Planned`.
async fn plan_owned(app: &Arc<App>, text: String, ablit: bool, keys: Vec<ImageKey>) -> Result<(crate::session::Plan, Planned), ApiError> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let app2 = app.clone();
    tokio::task::spawn_blocking(move || {
        let (plan, released) = crate::session::plan_shared(&app2.sessions, &text, &app2.tok, app2.cfg.tokenize_threads, ablit, &keys);
        for s in released {
            app2.engine.release(s);
        }
        let planned = Planned { app: app2.clone(), session_id: plan.session_id, armed: true };
        let _ = tx.send((plan, planned)); // a request already gone: the pair is dropped here, and `planned` gives the session up
    });
    rx.await.map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), format!("the plan was not made: {e}")))
}

/// The room left for output of a prompt of `prompt_len` ids in a window of `ctx` (the engine's HELLO value), under the
/// request's `max_tokens`; None when the prompt leaves none.
fn reply_room(ctx: usize, prompt_len: usize, max_tokens: u32) -> Option<u32> {
    (prompt_len < ctx).then(|| (max_tokens as usize).min(ctx - prompt_len) as u32)
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return *r;
    }
    let names: Vec<String> = std::iter::once(app.cfg.model_name.clone()).chain(app.ablit_name()).collect();
    let body = models_body(&names, app.engine.info().map(|i| i.max_context));
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub struct Prepared {
    pub prompt: String,
    pub mode: ThinkingMode,
    pub tools: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text
    pub images: Vec<Value>,
    /// vision: this request's share of the image rows in flight (`hold_image_rows`), given back when
    /// the request ends, however it ends; None for text
    pub rows_held: Option<crate::vision::RowsHeld>,
    /// The served name the request asked for, which the response's `model` echoes.
    pub model: String,
    /// What the dashboard calls the request's key: the request's `user` field, else `api`.
    pub key_label: String,
    /// `Some(true)`: the request named the ablit name; None: it follows the default.
    pub ablit: Option<bool>,
    /// The reply also goes out as its ids (`Gen::take_raw_ids`), for the routes whose replies deepseek-recipe writes
    /// (/v1/messages, /v1/responses); the chat route's parser runs either way.
    pub raw: bool,
}

/// The served name and weights path a request's `model` asks for: `{name}-ablit` (when served) is the
/// ablated path under that name; anything else, a missing `model` included, is `name` on the default path.
pub fn resolve_model(cfg: &ServerConfig, model: Option<&Value>) -> (String, Option<bool>) {
    match model.and_then(Value::as_str) {
        Some(m) if cfg.ablit_alias && m == format!("{}-ablit", cfg.model_name) => (m.to_string(), Some(true)),
        _ => (cfg.model_name.clone(), None),
    }
}

/// The `user` field as the dashboard's key label: printable characters, at most 32; `api` when there is none.
fn key_label(user: Option<&Value>) -> String {
    let u: String = user.and_then(Value::as_str).unwrap_or("").chars().filter(|c| !c.is_control()).take(32).collect();
    if u.trim().is_empty() {
        "api".into()
    } else {
        u
    }
}

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

/// API effort names mapped to the publisher's 1-100 prompt hint. Zero selects chat mode; None is the
/// server's default effort (--effort, 75). These hints guide reasoning; they do not impose a
/// reasoning-token limit.
///
/// A name this server already took keeps the value it had, so a client that sends it gets the same
/// prompt as before: low 50, high and xhigh 75, max 100 (the publisher's tiers), and medium the
/// default effort. `none`, `minimal` and `ultra` are the new names.
const EFFORT_LEVELS: &[(&str, Option<i64>)] = &[
    ("none", Some(0)), ("minimal", Some(1)), ("low", Some(50)), ("medium", None),
    ("high", Some(75)), ("xhigh", Some(75)), ("ultra", Some(95)), ("max", Some(100)),
];

fn invalid_effort(v: &Value) -> String {
    format!("invalid reasoning_effort {v}; allowed values: none, minimal, low, medium, high, xhigh, ultra, max, or a number from 1 to 100")
}

/// A request's own `thinking` field, the on/off switch other OpenAI-compatible servers take:
/// `{"type": "enabled"}` or `{"type": "disabled"}` (other keys, such as budget_tokens, are ignored), or
/// a plain boolean. `auto` and `adaptive` leave the choice to the server default. Anything else is an
/// error rather than a switch that is silently ignored.
fn thinking_switch(v: &Value) -> Result<Option<bool>, String> {
    let kind = match v {
        Value::Bool(b) => return Ok(Some(*b)),
        Value::Object(o) => match o.get("type") {
            None | Some(Value::Null) => return Ok(None),
            Some(t) => t,
        },
        other => other,
    };
    match kind.as_str() {
        Some("enabled") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some("auto" | "adaptive") => Ok(None),
        _ => Err(format!("invalid thinking type {kind}; allowed values: enabled, disabled, auto")),
    }
}

/// The effort a request names, wherever it names it (the top-level field or an alias): one of the
/// names above (case and surrounding spaces do not matter, as before), an integer 1-100 as it is, an
/// OpenAI fraction in [0, 1] times 100, or such a number in a string ("40"). Anything else is an error:
/// a typo no longer falls back to the default silently.
pub fn effort_budget(v: Option<&Value>, default: i64) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if let Some((_, budget)) = EFFORT_LEVELS.iter().find(|(name, _)| *name == t) {
                return Ok(budget.unwrap_or(default));
            }
            // a number in a string is read the way it always was, as a float: "40" is 40, "0.5" is 50
            // and "1" is the fraction 1.0, so 100
            match t.parse::<f64>() {
                Ok(f) if f.is_finite() && f != 0.0 => effort_budget(Some(&json!(f)), default).map_err(|_| invalid_effort(v.unwrap())),
                _ => Err(invalid_effort(v.unwrap())),
            }
        }
        Some(n @ Value::Number(_)) => {
            let s = n.as_number().unwrap().to_string();
            let f = num_f64(n).unwrap_or(f64::NAN);
            if !s.contains(['.', 'e', 'E']) && (1.0..=100.0).contains(&f) {
                Ok(f as i64)
            } else if s.contains(['.', 'e', 'E']) && (0.0..=1.0).contains(&f) {
                Ok(((f * 100.0).round() as i64).clamp(1, 100))
            } else if (1.0..=100.0).contains(&f) {
                Ok(f.round() as i64)
            } else {
                Err(invalid_effort(n))
            }
        }
        Some(v) => Err(invalid_effort(v)),
    }
}

/// The tool payload the kit's SGLang renders: the function's name, description, parameters and
/// strict, in that order, and only those the client sent.
fn tool_payload(t: &Value) -> Result<Value, String> {
    let f = t.get("function").and_then(Value::as_object).ok_or("each tool needs a function object")?;
    if !f.get("name").map_or(false, Value::is_string) {
        return Err("each tool function needs a name".into());
    }
    let mut out = Map::new();
    for k in ["name", "description", "parameters", "strict"] {
        if let Some(v) = f.get(k) {
            if !v.is_null() {
                out.insert(k.into(), v.clone());
            }
        }
    }
    let mut tool = json!({"type": "function", "function": Value::Object(out)});
    if let Some(ns) = t.get("namespace").filter(|v| !v.is_null()) {
        tool["namespace"] = ns.clone(); // 1017's encoding qualifies the name with it; V4.1's ignores it
    }
    Ok(tool)
}

/// A tool call for the API, as 1017's tool_calls_to_openai_format makes it: a `namespace::name` the
/// model wrote is the bare name, with the namespace beside the function (api_tool_name).
fn tool_call_json(enc: Encoding, index: Option<usize>, id_hex: String, name: &str, args: String) -> Value {
    let (ns, name) = api_tool_name(enc, name);
    let mut call = json!({"id": format!("call_{id_hex}"), "type": "function", "function": {"name": name, "arguments": args}});
    if let Some(i) = index {
        call["index"] = json!(i);
    }
    if let Some(ns) = ns {
        call["namespace"] = json!(ns);
    }
    call
}

/// Messages for the encoder: OpenAI fields only, developer → system, null content → "".
fn convert_messages(msgs: &[Value], vision: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
        let role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] has no role"))?;
        let role = match role {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(format!("messages[{i}]: unsupported role {r:?}")),
        };
        let mut n = Map::new();
        n.insert("role".into(), json!(role));
        let content = match o.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::Array(parts)) => {
                for p in parts {
                    match p.get("type").and_then(Value::as_str) {
                        Some("image_url" | "image") if vision => {}
                        Some("input_image" | "video_url" | "input_audio" | "audio_url") if vision => {
                            return Err("audio and video input are not supported; images go in image_url parts".into())
                        }
                        Some("image_url" | "image" | "input_image" | "video_url" | "input_audio" | "audio_url") => {
                            return Err("image, audio and video input are not supported".into())
                        }
                        _ => {}
                    }
                }
                Value::Array(parts.clone())
            }
            Some(c) => c.clone(),
        };
        n.insert("content".into(), content);
        for k in ["name", "tool_calls", "tool_call_id", "reasoning_content"] {
            if let Some(v) = o.get(k) {
                if !v.is_null() {
                    n.insert(k.into(), v.clone());
                }
            }
        }
        if !n.contains_key("reasoning_content") {
            if let Some(Value::String(r)) = o.get("reasoning") {
                n.insert("reasoning_content".into(), json!(r));
            }
        }
        out.push(Value::Object(n));
    }
    Ok(out)
}

pub fn prepare(cfg: &ServerConfig, req: &Value) -> Result<Prepared, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    // DeepSeek's prefix continuation (its API's `prefix: true` with the partial `reasoning_content` of the last assistant message): that
    // message is continued, not closed. The rest renders as any request, whose generation prompt ends in `<think>`, and the reasoning
    // so far follows it, as deepseek-recipe renders a continuation. Only the reasoning is continued here.
    let continued = msgs.last().filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant") && truthy(m.get("prefix")));
    let msgs: &[Value] = if continued.is_some() { &msgs[..msgs.len() - 1] } else { msgs };
    if msgs.is_empty() {
        return Err("a continued assistant message needs the conversation before it".into());
    }
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
    }
    let mut messages = convert_messages(msgs, cfg.image_addr().is_some())?;
    messages.iter_mut().for_each(crate::encoding::neutralize_image_placeholder);

    // tools, hosted on a leading system message
    let tool_choice_none = r.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools: Vec<Value> = match r.get("tools") {
        Some(Value::Array(ts)) if !ts.is_empty() && !tool_choice_none => ts.iter().map(tool_payload).collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    if !tools.is_empty() {
        if messages[0]["role"] != "system" {
            messages.insert(0, json!({"role": "system", "content": ""}));
        }
        messages[0].as_object_mut().unwrap().insert("tools".into(), Value::Array(tools.clone()));
    }

    // Thinking and effort. A request that sends what it sent before is answered as before:
    //   - on: `chat_template_kwargs.thinking` / `.enable_thinking`, a top-level `reasoning_effort`,
    //     `reasoning.effort` or `reasoning.enabled`; otherwise the server default (--thinking). An
    //     effort inside chat_template_kwargs only says how much: alone it does not switch thinking on.
    //   - how much: the effort in chat_template_kwargs, else the top-level one, else `reasoning`'s.
    // Two things are new. The request's own `thinking` field is a switch too. And every explicit
    // off-switch wins: any of the switches set to off, or any effort field saying `none`, gives chat
    // mode whatever else the request carries, so a request never thinks against an off-switch it sent.
    // Every effort field is validated, also one that another field shadows.
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(r.get("reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for effort in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(effort), cfg.default_effort)? == 0;
    }
    let switch = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        r.get("thinking").filter(|v| !v.is_null()).map(thinking_switch).transpose()?.flatten(),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let off = effort_off || switches.contains(&Some(false));
    let asked = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    let thinking = !off && (asked || cfg.default_thinking);
    // `reasoning.effort`, when the key is there at all, hides `reasoning.reasoning_effort` (as before)
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = effort_budget(template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()), cfg.default_effort)?;
    // The encoder accepts 1-100 even in chat mode, where it omits the effort prefix.
    let budget = json!(if effort == 0 { cfg.default_effort } else { effort });
    let mode = if thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let mut o = EncodeOptions::new(mode);
    o.reasoning_effort = Some(&budget);
    o.encoding = cfg.encoding;
    let (mut prompt, images) = encode_messages(&messages, &o).map_err(|e| format!("cannot encode messages: {e}"))?;
    if let Some(m) = continued {
        let empty = |k: &str| m.get(k).map_or(true, |v| v.is_null() || v.as_str() == Some("") || v.as_array().is_some_and(Vec::is_empty));
        if mode != ThinkingMode::Thinking || !empty("content") || !empty("tool_calls") {
            return Err("prefix continuation continues the reasoning only: thinking on, content and tool_calls empty".into());
        }
        if !prompt.ends_with(crate::encoding::THINK_START) {
            return Err("the conversation before a continued assistant message must end with a user, tool or system turn".into());
        }
        let so_far = m.get("reasoning_content").and_then(Value::as_str).unwrap_or("");
        prompt.push_str(&so_far.replace(crate::encoding::IMAGE_PLACEHOLDER, "<|deepseek_image|>"));
        // `close_reasoning: true`: the reasoning ends where it stands and the reply is the answer (the prompt ends in `</think>`, where
        // the reply's parser starts in the content)
        if truthy(m.get("close_reasoning")) {
            prompt.push_str(crate::encoding::THINK_END);
        }
    }
    if images.len() > crate::vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", crate::vision::MAX_IMAGES));
    }

    // sampling and limits
    let max_tokens = match r.get("max_completion_tokens").filter(|v| !v.is_null()).or(r.get("max_tokens").filter(|v| !v.is_null())) {
        None => cfg.max_tokens_cap,
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => (n as u64).min(cfg.max_tokens_cap as u64) as u32,
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    };
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).ok_or(format!("{k} must be a number"))).transpose();
    let mut temperature = fnum("temperature")?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p")?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be >= 0 and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = fnum("top_k")?.map_or(0, |k| if k > 0.0 { k as u32 } else { 0 });
    let seed = r.get("seed").filter(|v| !v.is_null()).map(|v| num_i64(v).map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    let stop_ids: Vec<u32> = match r.get("stop_token_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|v| num_i64(v).map(|x| x as u32)).collect(),
        _ => Vec::new(),
    };
    let ignore_eos = truthy(r.get("ignore_eos"));
    let stream = truthy(r.get("stream"));
    let (model, ablit) = resolve_model(cfg, r.get("model"));
    let key_label = key_label(r.get("user"));
    let include_usage = truthy(r.get("stream_options").and_then(|s| s.get("include_usage")));
    Ok(Prepared {
        prompt,
        mode,
        tools: !tools.is_empty(),
        stream,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stops,
        stop_ids,
        ignore_eos,
        images,
        rows_held: None,
        model,
        key_label,
        ablit,
        raw: false,
    })
}

// ------------------------------------------------------------------ generation

#[derive(Clone, Copy, PartialEq, Debug)]
enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

#[derive(Clone, Copy)]
struct Usage {
    prompt: usize,
    cached: u32,
    completion: usize,
    reasoning: usize,
}

impl Usage {
    fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion,
               "total_tokens": self.prompt + self.completion,
               "prompt_tokens_details": {"cached_tokens": self.cached},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

/// One request in flight on the engine: decodes, stops, guards and parses its token stream.
struct Gen {
    app: Arc<App>,
    /// counts the request in flight at the gate until it ends (or its client goes away)
    _pass: Pass,
    req_id: u64,
    session_id: u64,
    prompt_text: String,
    /// The prompt's images, for the session table (empty for text).
    images: Vec<ImageKey>,
    /// Where the ids this request carries begin in the prompt (`Cut::START`: they are the whole prompt's), and the ids.
    from: Cut,
    state: Resume,
    suffix: Vec<u32>,
    /// The prompt's size in ids.
    n_prompt: usize,
    /// Whether the connection's DONEs carry the tail (a DONE without one then did not run the request).
    expects_tail: bool,
    /// What a request that went with a prefix needs to go again whole if the engine no longer holds it.
    retry: Option<Retry>,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    parser: StreamParser,
    dec: StreamDecoder,
    /// every id the engine sent (the session holds these)
    ids: Vec<u32>,
    /// ids that count as output (up to a stop string, a loop or a stop id)
    kept: usize,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    /// The stop string that ended the answer, on the recipe routes (the bridge reports it: stop_reason stop_sequence)
    stop_seq: Option<String>,
    /// The model's own `</think>` came (`in_answer`)
    past_reasoning: bool,
    /// The model's own `｜DSML｜` after `<` came in the answer of a request with tools: a tool-call block (`in_answer`)
    in_calls: bool,
    /// The request has tools, so recipe opens tool-call blocks (`Prepared::tools`)
    parse_calls: bool,
    done: bool,
    t0: Instant,
    first_token: Option<Instant>,
    /// Loop Repair: the request as it went without its ids (and images), the stop strings, whether the reply is between the guard's
    /// cancel and the follow-up (the ids the engine sends meanwhile are in its history, not output), whether it was repaired (once at
    /// most), the output ids and cached prompt ids of the run before the repair (counted in the usage beside the follow-up's), what the
    /// follow-up continues after the prompt (every id generated up to the guard's cut, then `</think>`), and, for a request with images
    /// whose reply starts in its reasoning, the images as they went (a whole prompt goes with its images), until the reasoning ends
    repair: Option<Retry>,
    stops: Vec<String>,
    repairing: bool,
    repaired: bool,
    completion_before: usize,
    cached_before: Option<u32>,
    held: Vec<u32>,
    repair_images: Option<Vec<u8>>,
    /// With `Prepared::raw`: the reply's text as the stop matcher passed it, not yet taken, and how many output ids it
    /// stands for (every id `kept` counts, a stop id included, so the counts add up to the usage's completion tokens).
    raw: Option<RawOut>,
}

/// The reply as recipe's decoder takes it: its ids, recipe telling the model's control tokens from the same text spelled in plain
/// tokens. An id goes once the stop matcher has passed all of its text; a stop string that ends inside an id's text sends what
/// passed of it as text, with the count of the ids the stop ends.
#[derive(Default)]
struct RawOut {
    /// The ids not taken yet (`Gen::take_raw_ids`)
    ids: Vec<u32>,
    /// Ids whose text the stop matcher still holds, each with its text's length in bytes
    held: std::collections::VecDeque<(u32, usize)>,
    /// Text the stop matcher passed that is not matched with a held id yet
    passed: String,
    /// At a stop string: the text passed of the id it ends inside and the count of the ids it ends (`Gen::take_raw_tail`)
    tail: Option<(String, usize)>,
}

impl RawOut {
    /// An id whose text (`n` bytes) went into the stop matcher.
    fn hold(&mut self, id: u32, n: usize) {
        self.held.push_back((id, n));
    }

    /// Text the stop matcher passed; `stop`: a stop string ends the reply right after it. The ids go whose text has all passed, up
    /// to the last one that has text of its own: an id with none holds bytes of a character a later id completes, and goes with it.
    fn pass(&mut self, text: &str, stop: bool) {
        self.passed.push_str(text);
        let (mut take, mut bytes, mut sum) = (0, 0, 0);
        for (k, &(_, n)) in self.held.iter().enumerate() {
            sum += n;
            if sum > self.passed.len() {
                break;
            }
            if n > 0 {
                (take, bytes) = (k + 1, sum);
            }
        }
        self.passed.drain(..bytes);
        self.ids.extend(self.held.drain(..take).map(|(id, _)| id));
        if stop {
            self.tail = Some((std::mem::take(&mut self.passed), self.held.len()));
            self.held.clear();
        }
    }

    /// The reply ended without a stop string: every id still held goes.
    fn release_all(&mut self) {
        self.ids.extend(self.held.drain(..).map(|(id, _)| id));
        self.passed.clear();
    }
}

/// What it takes to send a request again with its whole prompt: the request as it went (without its ids), what the dashboard shows
/// of it, and the room for its output.
struct Retry {
    submit: Submit,
    meta: ReqMeta,
    ctx: usize,
    max_tokens: u32,
}

/// A generation that ended in failure: the HTTP status it is answered with, the error type and the text.
#[derive(Debug, PartialEq)]
pub(crate) struct GenError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub msg: String,
}

impl GenError {
    fn server(msg: String) -> GenError {
        GenError { status: StatusCode::INTERNAL_SERVER_ERROR, kind: "server_error", msg }
    }
    fn too_large(msg: String) -> GenError {
        GenError { status: StatusCode::PAYLOAD_TOO_LARGE, kind: "invalid_request_error", msg }
    }
}

impl Gen {
    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    async fn next(&mut self, out: &mut Vec<Delta>) -> Option<Result<(Finish, Usage), GenError>> {
        loop {
            let ev = match self.rx.recv().await {
                Some(ev) => ev,
                None => return Some(Err(GenError::server("engine stream ended".into()))),
            };
            match ev {
                EngineEvent::Tokens(t) => {
                    self.first_token.get_or_insert_with(Instant::now);
                    for &id in &t.ids {
                        self.ids.push(id);
                        // after a stop, or after the guard's cancel: in the session's history, not output
                        if self.stopped.is_some() || self.repairing {
                            continue;
                        }
                        self.kept = self.ids.len();
                        let tb = self.app.tok.token_bytes(id);
                        self.gen_bytes.extend_from_slice(tb);
                        self.gen_ends.push(self.gen_bytes.len());
                        if self.stop_ids.contains(&id) {
                            // a stop id ends the output; its text is not part of the answer
                            self.flush(out);
                            self.stopped = Some(Finish::Stop);
                            continue;
                        }
                        let mut text = String::new();
                        self.dec.push(&self.app.tok, id, &mut text);
                        if let Some(r) = self.raw.as_mut() {
                            r.hold(id, text.len());
                        }
                        // on the recipe routes stop strings apply to the answer only, as recipe matches them: the reasoning, the
                        // model's own tokens and a tool-call block (recipe reads nothing of the answer after one) pass the matcher by
                        let (pass, hit) = if self.raw.is_none() || self.in_answer(id) {
                            self.stopper.push(&text)
                        } else {
                            let mut t = self.stopper.finish();
                            t.push_str(&text);
                            (t, false)
                        };
                        // a stop in the answer is the reply's stop sequence (the bridge reports it as Anthropic does)
                        if hit && self.raw.is_some() {
                            self.stop_seq = self.stopper.matched().map(str::to_string);
                        }
                        if let Some(r) = self.raw.as_mut() {
                            r.pass(&pass, hit);
                        }
                        self.feed(&pass, out);
                        if hit {
                            self.stopped = Some(Finish::Stop);
                            self.app.engine.cancel(self.req_id);
                        }
                    }
                    if self.stopped.is_none() && !self.repairing {
                        if let Some(g) = &self.app.cfg.loop_guard {
                            let out_ids = &self.ids[..self.kept];
                            let from = out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                            let start = if from == 0 { 0 } else { self.gen_ends[from - 1] };
                            let tail = String::from_utf8_lossy(&self.gen_bytes[start..]);
                            if let Some(keep) = g.check(out_ids, &tail) {
                                // Loop Repair: a loop in the reasoning ends the reasoning, not the reply (once)
                                let repair = self.app.repair.on() && !self.repaired && self.repair.is_some() && self.in_reasoning();
                                eprintln!(
                                    "req {}: repetition loop after {} tokens; {}",
                                    self.req_id,
                                    out_ids.len(),
                                    if repair { "reasoning closed (loop repair)".to_string() } else { format!("keeping {keep}") }
                                );
                                if repair {
                                    self.repairing = true;
                                } else {
                                    if self.repaired {
                                        self.app.repair.still_looped.fetch_add(1, Ordering::Relaxed);
                                    }
                                    self.stopped = Some(Finish::Stop);
                                }
                                self.app.engine.cancel(self.req_id);
                            }
                        }
                    }
                    // the images go with a follow-up only while the reasoning can still loop
                    if self.repair_images.is_some() && !self.repairing && (self.stopped.is_some() || !self.in_reasoning()) {
                        self.repair_images = None;
                    }
                    if !out.is_empty() || self.raw.as_ref().is_some_and(|r| !r.ids.is_empty() || r.tail.is_some()) {
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    if self.repairing {
                        self.repairing = false;
                        let ran = !matches!(d.reason, DoneReason::Error | DoneReason::TooLarge | DoneReason::PrefixGone);
                        let started = if ran { self.start_repair(d.tail, d.cached_tokens, out).await } else { Err(format!("the run ended {:?}", d.reason)) };
                        match started {
                            Ok(()) => {
                                if !out.is_empty() {
                                    return None;
                                }
                                continue;
                            }
                            // nothing was sent again: the reply ends as without Loop Repair (at its length when max_tokens was used up)
                            Err(e) => {
                                eprintln!("req {} session {}: loop repair not started ({e}); the reply ends here", self.req_id, self.session_id);
                                self.stopped = Some(if e == NO_BUDGET { Finish::Length } else { Finish::Stop });
                            }
                        }
                    }
                    if d.reason == DoneReason::PrefixGone {
                        if self.repaired {
                            // the follow-up named an entry the engine no longer holds: it goes again with its whole prompt
                            match self.submit_follow_up(None).await {
                                Ok(req_id) => {
                                    eprintln!("req {} session {}: loop repair: the engine does not hold the conversation ({}); sent whole as req {req_id}", d.req_id, self.session_id, d.error);
                                    continue;
                                }
                                Err(e) => {
                                    eprintln!("req {} session {}: loop repair: the engine does not hold the conversation ({}) and it cannot go whole ({e}); the reply ends here", d.req_id, self.session_id, d.error);
                                    self.stopped = Some(Finish::Stop);
                                }
                            }
                        } else {
                            if let Err(e) = self.resend(&d.error).await {
                                self.done = true;
                                self.give_up();
                                return Some(Err(e));
                            }
                            continue;
                        }
                    }
                    self.done = true;
                    if d.reason == DoneReason::Error || d.reason == DoneReason::TooLarge {
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        // a frame over the engine's limit is the client's request that is too large: 413 with the limit in the text
                        return Some(Err(if d.reason == DoneReason::TooLarge {
                            GenError::too_large(if d.error.is_empty() { "the request is larger than the engine reads in one frame".into() } else { d.error })
                        } else {
                            GenError::server(if d.error.is_empty() { "engine error".into() } else { d.error })
                        }));
                    }
                    if self.stopped.is_none() {
                        self.flush(out);
                    }
                    self.parser.finish(out);
                    // a reply read as ids (the recipe routes): recipe's parser tells a call from its spelling by the
                    // model's own tokens, the text parser reads text and cannot, so the finish comes from the engine and the ids:
                    // a tool-call block left open is length whatever ended it; a stop string in the answer is the stop,
                    // whatever the engine ran on to; otherwise the engine's limit is length (as Anthropic and OpenAI
                    // answer), and recipe decides between a call and a stop
                    let finish = if self.raw.is_some() {
                        let ended = matches!(d.reason, DoneReason::Stop | DoneReason::Cancelled);
                        if self.calls_open() {
                            Finish::Length
                        } else if self.stop_seq.is_some() {
                            // a stop string in the answer came first, whatever the engine ran on to before the cancel reached it
                            Finish::Stop
                        } else if !ended {
                            Finish::Length
                        } else {
                            self.stopped.unwrap_or(Finish::Stop)
                        }
                    // a call closed without its end marker is incomplete whatever ended the reply (the length
                    // limit, an EOS after a malformed call, a stop string, the loop guard): the client must not
                    // take it for a finished one
                    } else if self.parser.calls_truncated() {
                        Finish::Length
                    } else if self.parser.tool_calls_seen() > 0 {
                        Finish::ToolCalls
                    } else if let Some(f) = self.stopped {
                        f
                    } else {
                        match d.reason {
                            DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                            _ => Finish::Length,
                        }
                    };
                    let kept = &self.ids[..self.kept];
                    // a repaired reply: the ids before the repair were all reasoning; the follow-up's are answer
                    let reasoning = match self.app.think_end_id {
                        Some(te) if !self.repaired && self.parser_was_thinking() => kept.iter().position(|&x| x == te).unwrap_or(kept.len()),
                        _ => 0,
                    };
                    if self.expects_tail && d.tail.is_none() {
                        // the engine did not run it (cancelled in its queue): the session is as it was
                        self.give_up();
                    } else {
                        // a repaired reply is one turn: the prompt, the ids before the repair, `</think>`, the answer's ids
                        let generated: Vec<u32> = if self.repaired { self.held.iter().chain(&self.ids).copied().collect() } else { Vec::new() };
                        let generated = if self.repaired { &generated } else { &self.ids };
                        let turn = Turn { text: &self.prompt_text, from: self.from, state: &self.state, suffix: &self.suffix, images: &self.images };
                        self.app.sessions.lock().unwrap().finish(self.session_id, &turn, generated, d.tail, &self.app.tok);
                    }
                    let cached = self.cached_before.unwrap_or(d.cached_tokens);
                    let usage = Usage { prompt: self.n_prompt, cached, completion: self.completion_before + self.kept, reasoning: self.completion_before + reasoning };
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    if let Some(dir) = &self.app.cfg.dump_dir {
                        // the output's ids: the first `kept` count as output, the rest came after a stop
                        let rec = json!({"req_id": self.req_id, "ids": self.ids, "kept": self.kept, "finish": finish.as_str(),
                            "usage": usage.json(), "ttft_s": ttft, "total_s": total});
                        if let Err(e) = std::fs::write(dir.join(format!("{:06}.out.json", self.req_id)), rec.to_string()) {
                            eprintln!("dump: {e}");
                        }
                    }
                    eprintln!(
                        "req {} session {}: prompt {} (cached {}), completion {}, {}; ttft {:.3} s, {:.1} tok/s",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        ttft,
                        if total > ttft { usage.completion as f64 / (total - ttft) } else { 0.0 }
                    );
                    return Some(Ok((finish, usage)));
                }
            }
        }
    }

    /// Pass on the text still held by the decoder and the stop matcher.
    fn flush(&mut self, out: &mut Vec<Delta>) {
        let mut rest = String::new();
        self.dec.finish(&mut rest);
        let (pass, hit) = self.stopper.push(&rest);
        if let Some(r) = self.raw.as_mut() {
            r.pass(&pass, hit);
        }
        self.feed(&pass, out);
        if !hit {
            let tail = self.stopper.finish();
            if let Some(r) = self.raw.as_mut() {
                r.pass(&tail, false);
                r.release_all();
            }
            self.feed(&tail, out);
        }
    }

    /// Whether the reply's ids leave a tool-call block open: a block was opened (`in_calls`) and the model's last `｜DSML｜` token
    /// is not the one of the block's closer (`</｜DSML｜tool_calls>` or `</｜DSML｜ calls>`, the two recipe's parser takes). A
    /// spelling of the markers in plain tokens is text and opens nothing.
    fn calls_open(&self) -> bool {
        // no block was opened (`in_calls`: recipe's opener, `<` + the model's ｜DSML｜ in a request with tools): a stray closer
        // or a ｜DSML｜ elsewhere is answer text
        let Some(dsml) = self.app.dsml_id.filter(|_| self.in_calls) else { return false };
        let ids = &self.ids[..self.kept];
        let from = self.app.think_end_id.and_then(|te| ids.iter().position(|&x| x == te)).map_or(0, |p| p + 1);
        let Some(i) = ids[from..].iter().rposition(|&x| x == dsml).map(|i| from + i) else { return false };
        let tok = &self.app.tok;
        let before = tok.decode(&ids[i.saturating_sub(4)..i]);
        let after = tok.decode(&ids[i + 1..(i + 16).min(ids.len())]);
        !(before.ends_with("</") && (after.starts_with("tool_calls>") || after.starts_with(" calls>")))
    }

    /// Text the stop matcher passed: to the parser, and to the raw text when the reply also goes out raw.
    fn feed(&mut self, text: &str, out: &mut Vec<Delta>) {
        self.parser.push(text, out);
    }

    /// The reply's ids since the last call (`RawOut`); None without `Prepared::raw`.
    fn take_raw_ids(&mut self) -> Option<Vec<u32>> {
        self.raw.as_mut().map(|r| std::mem::take(&mut r.ids))
    }

    /// After a stop string: the text that passed of the id it ended inside and the count of the ids it ended.
    fn take_raw_tail(&mut self) -> Option<(String, usize)> {
        self.raw.as_mut().and_then(|r| r.tail.take())
    }

    /// The engine does not hold the prefix this request continued (`why`: its reason): the whole prompt is tokenised and sent again,
    /// and the session's cuts come from that request. Nothing of the request had run, so nothing it sent is lost.
    async fn resend(&mut self, why: &str) -> Result<(), GenError> {
        let Some(r) = self.retry.take() else {
            return Err(GenError::server("the engine lost a prefix this request did not name".into()));
        };
        let (app, text) = (self.app.clone(), self.prompt_text.clone());
        let ids = tokio::task::spawn_blocking(move || app.tok.encode_parallel(&text, app.cfg.tokenize_threads))
            .await
            .map_err(|e| GenError::server(e.to_string()))?;
        let Some(max_new) = reply_room(r.ctx, ids.len(), r.max_tokens) else {
            return Err(GenError::server(format!("the prompt is {} tokens; the context window is {}", ids.len(), r.ctx)));
        };
        let mut submit = r.submit;
        submit.prompt = ids.clone();
        submit.prefix = None;
        submit.max_new_tokens = max_new;
        let meta = ReqMeta { prompt_tokens: ids.len() as u32, ..r.meta };
        let (req_id, rx) = self.app.engine.submit(submit, meta).map_err(GenError::server)?;
        eprintln!("req {} session {}: the engine does not hold the prefix ({why}); sent whole as req {req_id}", self.req_id, self.session_id);
        self.req_id = req_id;
        self.rx = rx;
        self.from = Cut::START;
        self.state = Resume::start();
        self.n_prompt = ids.len();
        self.suffix = ids;
        Ok(())
    }

    /// Loop Repair (repair.rs): the guard saw a loop in the reasoning and the engine's job has ended (`tail`, `cached`: its DONE's). The
    /// reply goes on as the answer: everything generated + `</think>` follows the prompt in one more request on the same session
    /// (`submit_follow_up`), and its output reaches the client as the answer. Nothing streamed is taken back. Err: nothing was sent
    /// (the caller ends the reply as without Loop Repair).
    async fn start_repair(&mut self, tail: Option<crate::protocol::DoneTail>, cached: u32, out: &mut Vec<Delta>) -> Result<(), String> {
        let te = self.app.think_end_id.ok_or("the tokenizer has no </think>")?;
        // `</think>` goes right after the reasoning the client got, where the engine resumes exactly when it sent at most
        // RESUME_SLACK ids past it before the cancel took (they are its history too); an engine that ran further is continued after
        // all it sent, so nothing is computed again; never past an id that would have ended the reasoning or the reply
        let past = self.ids.len() - self.kept;
        let upto = if past <= RESUME_SLACK { self.kept } else { self.ids.len() };
        let end = self.kept + self.ids[self.kept..upto].iter().position(|id| *id == te || self.stop_ids.contains(id)).unwrap_or(upto - self.kept);
        self.held = self.ids[..end].to_vec();
        self.held.push(te);
        self.flush(out);
        let (old, kept) = (self.req_id, self.kept);
        self.completion_before = kept;
        self.kept = 0;
        let req_id = match self.submit_follow_up(tail).await {
            Ok(id) => id,
            Err(e) => {
                (self.kept, self.completion_before) = (kept, 0);
                self.held.clear();
                return Err(e);
            }
        };
        eprintln!("req {old} session {}: loop repair: the reasoning ended after {kept} tokens; the answer comes as req {req_id}", self.session_id);
        // the client: the end of the reasoning, so what follows is the answer (on the raw routes deepseek-recipe's parser sees it too)
        self.feed(crate::encoding::THINK_END, out);
        // the reasoning's end as the model's token when the reply goes out as ids; what the stop matcher held goes with its text
        if let Some(r) = self.raw.as_mut() {
            r.ids.extend(self.app.think_end_id);
            r.held.clear();
            r.passed.clear();
        }
        self.cached_before = Some(cached);
        self.ids.clear();
        self.gen_bytes.clear();
        self.gen_ends.clear();
        self.dec = StreamDecoder::default();
        self.stopper = StopMatcher::new(self.stops.clone());
        self.repaired = true;
        self.app.repair.repaired.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Loop Repair's follow-up: the prompt, then `held`, on the same session, as the request went (its weights path, stop ids,
    /// temperature; a client's seed becomes a derived one) but at top_p 1.0 and with what is left of its max_tokens. It goes the way the
    /// request went: a text request continues the entry the engine reported (`tail`: its epoch and the ids it holds, the prompt and all
    /// but the last id it sent) and carries only the ids after them; without one (an engine of the older protocol, or `PrefixGone`) it
    /// carries its whole prompt, and a request with images always does, with its images (what the engine computes again may be an
    /// image's). Returns the follow-up's request id; Err: nothing was sent.
    async fn submit_follow_up(&mut self, tail: Option<crate::protocol::DoneTail>) -> Result<u64, String> {
        let tpl = self.repair.as_ref().ok_or("no request to repeat")?;
        let (mut submit, meta, ctx) = (tpl.submit.clone(), tpl.meta.clone(), tpl.ctx);
        let left = (tpl.max_tokens as usize).saturating_sub(self.completion_before + self.kept) as u32;
        if left == 0 {
            return Err(NO_BUDGET.into()); // the request's max_tokens is used up: no follow-up, the reply ends at its length
        }
        let with_images = !self.images.is_empty();
        let n_prompt = self.n_prompt;
        let continues = tail.filter(|t| !with_images && t.epoch != 0 && t.n_hist as usize >= n_prompt);
        let mut whole_prompt = None;
        let ids = match continues {
            Some(t) => {
                let cut = (t.n_hist as usize).min(n_prompt + self.held.len() - 1);
                submit.prefix = Some((t.epoch, cut as u32));
                submit.prefix_hint = cut as u32;
                self.held[cut - n_prompt..].to_vec()
            }
            None => {
                let prompt = if self.from == Cut::START {
                    self.suffix.clone()
                } else {
                    // a request that continued an entry holds only its suffix: the whole prompt is tokenised, as `resend` does
                    let (app, text) = (self.app.clone(), self.prompt_text.clone());
                    let w = tokio::task::spawn_blocking(move || app.tok.encode_parallel(&text, app.cfg.tokenize_threads)).await.map_err(|e| e.to_string())?;
                    whole_prompt = Some(w.clone());
                    w
                };
                if with_images {
                    submit.images = Some(self.repair_images.take().ok_or("the request's images are no longer held")?);
                }
                submit.prefix = None;
                submit.prefix_hint = (prompt.len() + self.held.len() - 1) as u32;
                let mut ids = prompt;
                ids.extend_from_slice(&self.held);
                ids
            }
        };
        let n_total = submit.prefix.map_or(0, |(_, n)| n as usize) + ids.len();
        submit.max_new_tokens = reply_room(ctx, n_total, left).ok_or("no room left in the window for an answer")?;
        submit.prompt = ids;
        submit.base_session_id = 0; // the session's own entry, never a fork's base
        submit.top_p = 1.0;
        if submit.flags & FLAG_SEED != 0 {
            submit.seed = submit.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        }
        let meta = ReqMeta { prompt_tokens: n_total as u32, ..meta };
        let (req_id, rx) = self.app.engine.submit(submit, meta)?;
        if let Some(w) = whole_prompt {
            // the session's cuts come from the whole prompt that went
            self.from = Cut::START;
            self.state = Resume::start();
            self.n_prompt = w.len();
            self.suffix = w;
        }
        self.req_id = req_id;
        self.rx = rx;
        Ok(req_id)
    }

    /// The request ended without the session's state being known: the session is as it was before it, or gone if it never had one.
    fn give_up(&self) {
        if self.app.sessions.lock().unwrap().give_up(self.session_id) {
            self.app.engine.release(self.session_id);
        }
    }

    /// Whether the reply is still in its reasoning. On the recipe routes by the ids, as recipe reads them: the reply started in the
    /// reasoning, was not repaired, and the model's own `</think>` has not come (its spelling in plain tokens is text). On the chat
    /// route by its parser.
    fn in_reasoning(&self) -> bool {
        match (&self.raw, self.app.think_end_id) {
            (Some(_), Some(te)) => !self.repaired && self.parser_was_thinking() && !self.ids[..self.kept].contains(&te),
            _ => self.parser.in_reasoning(),
        }
    }

    /// Whether this id's text is the answer's, for the stop matcher on the recipe routes; notes, by the model's own tokens, where the
    /// reasoning ends and a tool-call block begins.
    fn in_answer(&mut self, id: u32) -> bool {
        let reasoning = self.parser_was_thinking() && !self.past_reasoning && !self.repaired;
        if Some(id) == self.app.think_end_id {
            self.past_reasoning = true;
        }
        // recipe opens a block only at `<` + the model's ｜DSML｜, and only with tools: anywhere else the token is answer text
        if !reasoning && self.parse_calls && Some(id) == self.app.dsml_id {
            let before = self.gen_bytes.len().saturating_sub(self.app.tok.token_bytes(id).len());
            self.in_calls |= self.gen_bytes[..before].ends_with(b"<");
        }
        !reasoning && !self.in_calls && !self.app.tok.is_added(id)
    }

    /// The reply starts in the reasoning: the prompt ends in `<think>`, or in the reasoning a continuation carries (chat mode's prompt
    /// ends in `</think>`).
    fn parser_was_thinking(&self) -> bool {
        !self.prompt_text.ends_with(crate::encoding::THINK_END)
    }
}

/// Loop Repair: how many ids the engine may have sent past the reasoning the client got (before the guard's cancel took) for the
/// follow-up to still start right after that reasoning. The engine restarts a held conversation exactly within the last 128 positions
/// anything wrote (docs/engine.md, "Exact reuse": q - 128 >= w - 256), and the drafts and a step queued ahead write past the history's
/// end; further back it would compute again from a snapshot, or from 0.
const RESUME_SLACK: usize = 64;

/// Where a reply's parser starts: in the answer when the prompt already ends the reasoning (`</think>`: chat mode, or a continued
/// reasoning closed with `close_reasoning`), else where the request's mode starts it.
fn parser_start(prompt: &str, mode: ThinkingMode) -> ThinkingMode {
    if prompt.ends_with(crate::encoding::THINK_END) { ThinkingMode::Chat } else { mode }
}

impl Drop for Gen {
    fn drop(&mut self) {
        if !self.done {
            // The client went away mid-request: the session stays as it was. If the engine cut its history meanwhile, the
            // conversation's next request is answered `PrefixGone` and goes whole.
            self.app.engine.cancel(self.req_id);
            self.give_up();
        }
    }
}

async fn start(app: &Arc<App>, p: &Prepared, pass: Pass) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    if !p.images.is_empty() {
        return start_images(app, p, pass, info).await;
    }
    let ablit = p.ablit.unwrap_or(false);
    {
        let mut t = app.sessions.lock().unwrap();
        t.keep_for(info.keep_positions, info.max_context);
        t.set_image_bytes(app.image_rows.image_bytes());
    }
    let (plan, planned) = plan_owned(app, p.prompt.clone(), ablit, Vec::new()).await?;
    let ctx = info.max_context as usize;
    let describe = plan.describe(p.prompt.len());
    let (session_id, base_session_id, epoch, hint) = (plan.session_id, plan.base_session_id, plan.epoch, plan.from.ids);
    // A request that continues an entry the engine holds carries only the text after it; any other carries its whole prompt.
    let prefix = plan.prefix_mode(info.version, false);
    let (from, state, ids) = if prefix || plan.from == Cut::START { (plan.from, plan.state, plan.suffix) } else { (Cut::START, Resume::start(), whole_ids(app, &p.prompt).await?) };
    let n_prompt = from.ids as usize + ids.len();
    let Some(max_new) = reply_room(ctx, n_prompt, p.max_tokens) else {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "invalid_request_error".into(),
            format!("the prompt is {n_prompt} tokens; the context window is {ctx}"),
        ));
    };
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    // what is sent again whole if the engine no longer holds the prefix: the request without its ids
    let template = Submit {
        req_id: 0,
        session_id,
        base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if ablit { FLAG_ABLIT } else { 0 },
        n_top_logprobs: 0,
        prefix_hint: hint,
        stop_ids: stop_ids.clone(),
        prompt: Vec::new(),
        images: None,
        prefix: None,
    };
    let meta = ReqMeta { key_label: p.key_label.clone(), ablit, prompt_tokens: n_prompt as u32, endpoint: ENDPOINT, priority: PRIORITY };
    let retry = prefix.then(|| Retry { submit: template.clone(), meta: meta.clone(), ctx, max_tokens: p.max_tokens });
    let repair = Some(Retry { submit: template.clone(), meta: meta.clone(), ctx, max_tokens: p.max_tokens });
    let submit = Submit { prompt: ids.clone(), prefix: prefix.then_some((epoch, from.ids)), ..template };
    let (req_id, rx) = match app.engine.submit(submit, meta) {
        Ok(x) => {
            planned.sent();
            x
        }
        Err(e) => return Err(unavailable(e)), // `planned` gives the session up
    };
    // where it starts (counts only); rank 0's "serve: req N restart:" line says what the engine found
    eprintln!("req {req_id} plan: {describe}");
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id,
        prompt_text: p.prompt.clone(),
        images: Vec::new(),
        from,
        state,
        suffix: ids,
        n_prompt,
        expects_tail: info.version >= crate::protocol::VERSION_PREFIX,
        retry,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser: StreamParser::with_tools(parser_start(&p.prompt, p.mode), p.tools),
        repair,
        stops: p.stops.clone(),
        repairing: false,
        repaired: false,
        completion_before: 0,
        cached_before: None,
        held: Vec::new(),
        repair_images: None,
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        stop_seq: None,
        past_reasoning: false,
        in_calls: false,
        parse_calls: p.tools,
        done: false,
        t0: Instant::now(),
        first_token: None,
        raw: p.raw.then(RawOut::default),
    })
}

/// The whole prompt's ids, tokenised outside the table's lock.
async fn whole_ids(app: &Arc<App>, text: &str) -> Result<Vec<u32>, ApiError> {
    let (app, text) = (app.clone(), text.to_string());
    tokio::task::spawn_blocking(move || app.tok.encode_parallel(&text, app.cfg.tokenize_threads))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), e.to_string()))
}

/// A request with images (docs/vision.md): its images through the encoder, the placeholders expanded into
/// their spans (in the text as well as in the ids), and then the same session table as a text request, with
/// each image's content hash in what a session must match (session.rs): a conversation that re-sends its
/// images continues its session or forks from it, and a changed image is never carried over.
async fn start_images(app: &Arc<App>, p: &Prepared, pass: Pass, info: crate::protocol::HelloEngine) -> Result<Gen, ApiError> {
    let bad = |msg: String| ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), msg);
    let Some(addr) = app.cfg.image_addr().map(str::to_string) else {
        return Err(bad("image, audio and video input are not supported".into()));
    };
    // Each URL fetch can take 20 s; allow a full 100-image request to finish encoding.
    let image_timeout = Duration::from_secs(90 + 20 * p.images.len().saturating_sub(1) as u64);
    let pixels = app.cfg.vision == crate::vision::VisionKind::Engine;
    let enc = if pixels {
        crate::vision::encode_pixels_counted(&addr, &p.images, image_timeout, app.cfg.max_image_rows, if app.cfg.front_image_mib == 0 { usize::MAX } else { app.cfg.front_image_mib << 20 }, p.rows_held.as_ref()).await
    } else {
        crate::vision::encode(&addr, &p.images, image_timeout, app.cfg.max_image_rows).await
    }
    .map_err(|e| {
        if pixels && crate::vision::is_too_large(&e) {
            ApiError(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error".into(), e)
        } else if crate::vision::is_request_error(&e) {
            bad(e)
        } else {
            ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), e)
        }
    })?;
    let (text, ats) = crate::vision::expand_text(&p.prompt, &enc.rows).map_err(bad)?;
    let keys: Vec<ImageKey> = (0..ats.len()).map(|i| ImageKey { at: ats[i], rows: enc.rows[i], hash: enc.hashes[i] }).collect();
    let ablit = p.ablit.unwrap_or(false);
    {
        let mut t = app.sessions.lock().unwrap();
        t.keep_for(info.keep_positions, info.max_context);
        t.set_image_bytes(app.image_rows.image_bytes());
    }
    let (plan, planned) = plan_owned(app, text.clone(), ablit, keys.clone()).await?;
    let (n_images, n_rows, encoder_ms) = (enc.rows.len(), enc.rows.iter().sum::<u32>(), enc.ms);
    // the encoder has said what the images really take: hold that, not the estimate
    if let Some(held) = &p.rows_held {
        held.shrink_to(n_rows as usize);
        if enc.pixels {
            held.set_pixel_bytes(enc.data.len());
        }
    }
    {
        // the table's cap sees the pixels now held
        app.sessions.lock().unwrap().set_image_bytes(app.image_rows.image_bytes());
    }
    let ctx = info.max_context as usize;
    let describe = plan.describe(text.len());
    let (session_id, base_session_id, hint) = (plan.session_id, plan.base_session_id, plan.from.ids);
    // The image spans are positions in the whole prompt, so a request with images carries its whole prompt.
    let ids = if plan.from == Cut::START { plan.suffix } else { whole_ids(app, &text).await? };
    let Some(max_new) = reply_room(ctx, ids.len(), p.max_tokens) else {
        return Err(bad(format!("the prompt is {} tokens with its images; the context window is {ctx}", ids.len())));
    };
    let starts = crate::vision::span_starts(&ids, &enc.rows).map_err(bad)?;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    // The images' rows go with every request that has them, the reused part's too: the engine restarts
    // from the latest state it can rebuild at or before the shared prefix, which may lie inside an image.
    let template = Submit {
        req_id: 0,
        session_id,
        base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP
            | if enc.pixels { crate::protocol::FLAG_PIXELS } else { crate::protocol::FLAG_IMAGES }
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if ablit { FLAG_ABLIT } else { 0 },
        n_top_logprobs: 0,
        prefix_hint: hint,
        stop_ids: stop_ids.clone(),
        prompt: Vec::new(),
        images: None,
        prefix: None,
    };
    let meta = ReqMeta { key_label: p.key_label.clone(), ablit, prompt_tokens: ids.len() as u32, endpoint: ENDPOINT, priority: PRIORITY };
    let repair = Some(Retry { submit: template.clone(), meta: meta.clone(), ctx, max_tokens: p.max_tokens });
    let payload = crate::vision::payload(&starts, enc); // the encoder's buffer itself, not a copy
    let start = parser_start(&text, p.mode);
    // Loop Repair: a reply that starts in its reasoning keeps its images until the reasoning ends, for a follow-up (which carries them)
    let repair_images = (app.repair.on() && start == ThinkingMode::Thinking).then(|| payload.clone());
    let submit = Submit { prompt: ids.clone(), images: Some(payload), ..template };
    let (req_id, rx) = match app.engine.submit(submit, meta) {
        Ok(x) => {
            planned.sent();
            x
        }
        Err(e) => return Err(ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), e)), // `planned` gives the session up
    };
    eprintln!("req {req_id} images: {n_images} ({n_rows} rows), encoder {encoder_ms:.0} ms; plan: {describe}");
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id,
        prompt_text: text,
        images: keys,
        from: Cut::START,
        state: Resume::start(),
        n_prompt: ids.len(),
        suffix: ids,
        expects_tail: info.version >= crate::protocol::VERSION_PREFIX,
        retry: None,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser: StreamParser::with_tools(start, p.tools),
        repair,
        stops: p.stops.clone(),
        repairing: false,
        repaired: false,
        completion_before: 0,
        cached_before: None,
        held: Vec::new(),
        repair_images,
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        stop_seq: None,
        past_reasoning: false,
        in_calls: false,
        parse_calls: p.tools,
        done: false,
        t0: Instant::now(),
        first_token: None,
        raw: p.raw.then(RawOut::default),
    })
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return *r;
    }
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    // A request with inline images is megabytes: each copy is freed when its last reader is done,
    // rather than held until the answer ends. The body's bytes are not needed once parsed.
    drop(body);
    if let Err(e) = crate::video::expand(&mut req, app.cfg.image_addr()).await {
        return if e.starts_with("cannot read") { bad_request(e) } else { error(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) };
    }
    // Loop Repair: looped spans of earlier turns' reasoning are cut before the model reads them (the client's copy is not touched)
    app.repair.clean(&mut req);
    let mut p = match prepare(&app.cfg, &req) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    // The parsed request is only read again by --dump-dir's record.
    let req = if app.cfg.dump_dir.is_some() { req } else { Value::Null };
    // While the engine is down (the ring lent to a job, or a restart) a request waits at the gate. A
    // stream that has to wait starts at once and carries comments meanwhile, so that its client's
    // timeout sees bytes; refused, it ends with an error event. Anything else waits here, refused with
    // 503 and Retry-After.
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream(app, p, req, None);
    }
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let mut resp = refused(r).response();
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };
    if p.stream {
        return stream(app, p, req, Some(pass));
    }
    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req, &p, &gen);
    let id = format!("chatcmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = p.model.clone();
    // non-streaming
    // a reply that is sent whole carries its calls whole: an incomplete call stays text, as it always was
    gen.parser.hold_calls();
    let mut acc = StreamCollect::default();
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        acc.drain(&mut out);
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return error(e.status, e.kind, e.msg),
        }
    };
    let calls: Vec<Value> = acc
        .calls
        .iter()
        .map(|(name, args)| tool_call_json(app.cfg.encoding, None, app.random_hex(24), name, args.clone()))
        .collect();
    let (reasoning, content) = (acc.reasoning, acc.content);
    let mut message = json!({"role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
    if p.mode == ThinkingMode::Thinking {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": null, "finish_reason": finish.as_str()}],
        "usage": usage.json()});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// The request's record, with --dump-dir.
fn dump(app: &App, req: &Value, p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        // the ids the request carried: with a prefix, the text after the engine's own `prefix_ids` ids
        let rec = json!({"request": req, "prompt": p.prompt, "ids": gen.suffix, "prefix_ids": gen.from.ids, "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}

/// A streamed answer. Without a pass it waits at the gate first: the stream starts at once with a
/// comment saying why, and a refusal (the hold limit, a shutdown) is its error event. Any stream gets
/// a comment after KEEP_ALIVE without an event (waiting at the gate, or for a long prefill).
fn stream(app: Arc<App>, p: Prepared, req: Value, pass: Option<Pass>) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let last = |e: ApiError| {
            let tx = tx.clone();
            async move {
                let _ = tx.send(Event::default().data(e.json().to_string())).await;
                let _ = tx.send(Event::default().data("[DONE]")).await;
            }
        };
        let pass = match pass {
            Some(pass) => pass,
            None => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => return last(refused(r)).await,
                    },
                    _ = tx.closed() => return, // the client went away: counted out at the gate
                }
            }
        };
        let mut gen = match start(&app, &p, pass).await {
            Ok(g) => g,
            Err(e) => return last(e).await,
        };
        dump(&app, &req, &p, &gen);
        let id = format!("chatcmpl-{}", app.random_hex(24));
        let created = now_secs();
        let model = p.model.clone();
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]})
        };
        let send = |v: Value| tx.send(Event::default().data(v.to_string()));
        if send(chunk(json!({"role": "assistant", "content": ""}), None)).await.is_err() {
            return;
        }
        // The streamed tool calls' ids, one per index: every fragment of a call carries the same
        // one, so a client assembles one call in the OpenAI shape.
        let mut call_ids: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
        let mut out = Vec::new();
        loop {
            // The engine may send nothing for a long time (queued, waiting for memory, a long prefill): the client leaving must end the
            // request then too, not only at the next failed send. Dropping `gen` cancels it; `Gen::next` awaits only the engine's
            // channel and keeps its state in `gen`, so dropping it at that await loses nothing.
            let end = tokio::select! {
                e = gen.next(&mut out) => e,
                _ = tx.closed() => return,
            };
            for d in out.drain(..) {
                let delta = match d {
                    Delta::Reasoning(s) => json!({"reasoning_content": s}),
                    Delta::Content(s) => json!({"content": s}),
                    Delta::ToolCallStart { index, name } => {
                        let id = call_ids.entry(index).or_insert_with(|| app.random_hex(24)).clone();
                        json!({"tool_calls": [tool_call_json(app.cfg.encoding, Some(index), id, &name, String::new())]})
                    }
                    Delta::ToolCallArgs { index, fragment } => {
                        json!({"tool_calls": [{"index": index, "function": {"arguments": fragment}}]})
                    }
                    Delta::ToolCallEnd { .. } => continue,
                };
                if send(chunk(delta, None)).await.is_err() {
                    return; // client gone; dropping gen cancels the request
                }
            }
            match end {
                None => continue,
                Some(Ok((finish, usage))) => {
                    let _ = send(chunk(json!({}), Some(finish.as_str()))).await;
                    if p.include_usage {
                        let _ = send(json!({"id": id, "object": "chat.completion.chunk", "created": created,
                                            "model": model, "choices": [], "usage": usage.json()}))
                        .await;
                    }
                    break;
                }
                Some(Err(e)) => {
                    let _ = send(json!({"error": {"message": e.msg, "type": e.kind, "param": null, "code": e.status.as_u16()}})).await;
                    break;
                }
            }
        }
        let _ = tx.send(Event::default().data("[DONE]")).await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            ablit_alias: true,
            dashboard_hosts: vec!["localhost".into(), "127.0.0.1".into()],
            api_key: None,
            max_tokens_cap: 32768,
            default_effort: 75,
            encoding: Encoding::V41,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 0.95,
            loop_guard: None,
            loop_repair: false,
            loop_repair_file: None,
            tokenize_threads: 1,
            dump_dir: None,
            hold: Duration::from_secs(600),
            vision_addr: None,
            vision: crate::vision::VisionKind::Container,
            media_addr: None,
            max_image_rows: crate::vision::DEFAULT_MAX_IMAGE_ROWS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_image_rows_in_flight: crate::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
            fan_tool: None,
            front_table_mib: DEFAULT_FRONT_TABLE_MIB,
            front_mib: DEFAULT_FRONT_MIB,
            front_image_mib: DEFAULT_FRONT_IMAGE_MIB,
        }
    }

    #[test]
    fn the_window_comes_from_the_engines_hello() {
        let names = vec!["m".to_string(), "m-ablit".to_string()];
        let body = models_body(&names, Some(4_194_304));
        assert_eq!(body["data"][0]["max_model_len"], 4_194_304);
        assert_eq!(body["data"][1]["max_model_len"], 4_194_304);
        assert!(models_body(&names, None)["data"][0]["max_model_len"].is_null(), "no engine, no window");
        // the prompt and response caps follow the same value: a 3M-token prompt fits a 4M window, not a 1M one
        assert_eq!(reply_room(4_194_304, 3_000_000, 32768), Some(32768));
        assert_eq!(reply_room(4_194_304, 4_194_300, 32768), Some(4));
        assert_eq!(reply_room(4_194_304, 4_194_304, 32768), None);
        assert_eq!(reply_room(1_048_576, 3_000_000, 32768), None);
    }

    #[test]
    fn efforts() {
        for &(name, budget) in EFFORT_LEVELS {
            assert_eq!(effort_budget(Some(&json!(name)), 75).unwrap(), budget.unwrap_or(75));
        }
        for (v, want) in [(json!(30), 30), (json!(0.5), 50), (json!(80.0), 80)] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want);
        }
        for v in [json!("banana"), json!("4o"), json!(""), json!("0"), json!("101"), json!(true), json!(0), json!(101), json!(-5), json!(1.5e3)] {
            let e = effort_budget(Some(&v), 75).expect_err(&v.to_string());
            assert!(e.contains(&format!("invalid reasoning_effort {v};")), "the message quotes what was sent: {e}");
        }
    }

    /// DeepSeek's prefix continuation: a last assistant message with `prefix: true` is continued from its reasoning (the prompt
    /// is the conversation's own generation prompt, `<｜Assistant｜><think>`, then that reasoning: deepseek-recipe's rendering),
    /// with tools in the request too; anything else about it is refused, and an unmarked last assistant message is unchanged.
    #[test]
    fn prefix_continues_the_reasoning() {
        let cfg = ServerConfig { encoding: Encoding::V41_1017, ..cfg() };
        let tools = json!([{"type": "function", "function": {"name": "run", "description": "Run", "parameters": {"type": "object", "properties": {}}}}]);
        let conv = json!([{"role": "user", "content": "Check the worker."}]);
        let body = |extra: Option<Value>| {
            let mut m = conv.as_array().unwrap().clone();
            m.extend(extra);
            json!({"messages": m, "tools": tools, "thinking": {"type": "enabled"}})
        };
        let open = prepare(&cfg, &body(None)).unwrap().prompt;
        assert!(open.ends_with("<｜Assistant｜><think>"), "{open}");
        let part = "The worker stopped. I should restart it.\n\nHmm, OK. Let me step back.";
        let cont = json!({"role": "assistant", "content": "", "reasoning_content": part, "prefix": true});
        let p = prepare(&cfg, &body(Some(cont.clone()))).unwrap();
        assert_eq!(p.prompt, format!("{open}{part}"), "continued, not closed");
        assert_eq!(p.mode, ThinkingMode::Thinking);
        // content, tool calls or chat mode with a continuation: refused, never rendered some other way
        let mut with_content = cont.clone();
        with_content["content"] = json!("Restarting.");
        assert!(prepare(&cfg, &body(Some(with_content))).is_err());
        let mut with_calls = cont.clone();
        with_calls["tool_calls"] = json!([{"id": "c", "type": "function", "function": {"name": "run", "arguments": "{}"}}]);
        assert!(prepare(&cfg, &body(Some(with_calls))).is_err());
        let mut chat = body(Some(cont.clone()));
        chat["thinking"] = json!({"type": "disabled"});
        assert!(prepare(&cfg, &chat).is_err());
        assert!(prepare(&cfg, &json!({"messages": [cont], "thinking": {"type": "enabled"}})).is_err(), "nothing before it");
        // without `prefix` a last assistant message renders as it always did (closed)
        let mut closed = cont.clone();
        closed.as_object_mut().unwrap().remove("prefix");
        assert_ne!(prepare(&cfg, &body(Some(closed))).unwrap().prompt, format!("{open}{part}"));
        // `close_reasoning: true`: the reasoning ends where it stands and the reply starts in the answer (the prompt ends in `</think>`,
        // where the reply's parser starts in the content, as chat mode's prompt does); still refused with content, calls or chat mode
        let mut close = cont.clone();
        close["close_reasoning"] = json!(true);
        let p = prepare(&cfg, &body(Some(close.clone()))).unwrap();
        assert_eq!(p.prompt, format!("{open}{part}</think>"), "the reasoning closed, the answer next");
        assert_eq!(p.mode, ThinkingMode::Thinking);
        let mut close_content = close.clone();
        close_content["content"] = json!("Restarting.");
        assert!(prepare(&cfg, &body(Some(close_content))).is_err());
        let mut close_off = cont.clone();
        close_off["close_reasoning"] = json!(false);
        assert_eq!(prepare(&cfg, &body(Some(close_off))).unwrap().prompt, format!("{open}{part}"), "false: continued as before");
    }

    /// What this server answered before the validation, for every input it took: the same budget now.
    #[test]
    fn efforts_keep_their_earlier_values() {
        for (v, want) in [
            (json!("low"), 50),
            (json!("medium"), 75),
            (json!("high"), 75),
            (json!("xhigh"), 75),
            (json!("max"), 100),
            (json!("HIGH"), 75),
            (json!(" Max "), 100),
            (json!(40), 40),
            (json!("40"), 40),
            (json!(1), 1),
            (json!(100), 100),
            (json!(0.5), 50),
            (json!(80.0), 80),
            (json!("0.5"), 50),
            (json!("1"), 100),
            (json!(1.0), 100),
        ] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want, "{v}");
        }
        // medium is the server's default effort (--effort), as before
        assert_eq!(effort_budget(Some(&json!("medium")), 60).unwrap(), 60);
        assert_eq!(effort_budget(None, 60).unwrap(), 60);
        // the new names
        assert_eq!(effort_budget(Some(&json!("none")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!("minimal")), 75).unwrap(), 1);
        assert_eq!(effort_budget(Some(&json!("ultra")), 75).unwrap(), 95);
        // through a request, at the top level and through the aliases, in the prompt the model sees
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            for (v, want) in [(json!("low"), 50), (json!("medium"), 75), (json!("xhigh"), 75), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30)] {
                for field in ["top", "template", "reasoning"] {
                    let mut r = request();
                    match field {
                        "top" => r["reasoning_effort"] = v.clone(),
                        "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                        _ => r["reasoning"] = json!({"effort": v}),
                    }
                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
                    assert_eq!(p.mode, ThinkingMode::Thinking, "{field} {v}");
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {want} ")), "{field} {v}");
                }
            }
        }
    }

    fn request() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}]})
    }

    /// A server started with --thinking.
    fn cfg_thinking() -> ServerConfig {
        ServerConfig { default_thinking: true, ..cfg() }
    }

    #[test]
    fn thinking_is_off_unless_asked() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            // the server default: a request with no thinking field is answered in chat mode
            let cfg = ServerConfig { encoding, ..cfg() };
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Chat);
            assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"));
            // a request can still ask for it
            let mut r = request();
            r["reasoning_effort"] = json!("high");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["chat_template_kwargs"] = json!({"thinking": true});
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            // --thinking makes it the server-wide default, and a request can still switch it off
            let cfg = ServerConfig { encoding, ..cfg_thinking() };
            assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["reasoning_effort"] = json!("none");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Chat);
        }
    }

    #[test]
    fn default_thinking_and_named_efforts() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let mut cfg = cfg_thinking();
            cfg.encoding = encoding;
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Thinking);
            assert!(p.prompt.contains("Reasoning Effort: 75 "));
            assert!(p.prompt.ends_with("<think>"));
            for &(name, budget) in EFFORT_LEVELS {
                let mut r = request();
                r["reasoning_effort"] = json!(name);
                let p = prepare(&cfg, &r).unwrap();
                if name == "none" {
                    assert_eq!(p.mode, ThinkingMode::Chat);
                    assert!(!p.prompt.contains("Reasoning Effort:"));
                    assert!(!p.prompt.ends_with("<think>"));
                } else {
                    let budget = budget.unwrap_or(cfg.default_effort);
                    assert_eq!(p.mode, ThinkingMode::Thinking);
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")), "{name}");
                }
            }
        }
    }

    #[test]
    fn effort_validation_and_precedence() {
        for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
            let mut r = request();
            r["reasoning_effort"] = bad;
            r["chat_template_kwargs"] = json!({"thinking": false});
            let error = prepare(&cfg(), &r).err().expect("invalid API effort must fail even with thinking off");
            assert!(error.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"));
        }
        let mut r = request();
        r["reasoning_effort"] = json!("none");
        r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": "max"});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        // an explicit off-switch wins over an effort, as it always did
        r["reasoning_effort"] = json!("minimal");
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
        r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
        assert!(prepare(&cfg(), &r).is_err());
    }

    #[test]
    fn thinking_field_is_honoured() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        for cfg in [cfg(), cfg_thinking()] {
            // disabled switches thinking off whatever the server default, and whatever else asks for it
            for off in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": false}),
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
                json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
                json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
                // and so does every other off-switch, against the request's own "enabled"
                json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
                json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
                json!({"thinking": true, "reasoning": {"enabled": false}}),
            ] {
                let p = with(&cfg, off.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Chat, "{off}");
                assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{off}");
            }
            // enabled switches it on, at the default effort or the one the request names
            for (on, budget) in [
                (json!({"thinking": {"type": "enabled"}}), 75),
                (json!({"thinking": true}), 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75),
                (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100),
                (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40),
            ] {
                let p = with(&cfg, on.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Thinking, "{on}");
                assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{on}");
            }
            // no opinion: the server default
            for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
                let want = if cfg.default_thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
                assert_eq!(with(&cfg, auto.clone()).unwrap().mode, want, "{auto}");
            }
            // a typo fails loudly instead of being ignored
            for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
                let e = with(&cfg, bad.clone()).err().unwrap_or_else(|| panic!("{bad} must fail"));
                assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
            }
        }
    }

    /// main's rule before this branch (f211791), copied as it was: whether a request thinks and the
    /// effort written into its prompt. It never refused a value, and it did not read `thinking`.
    fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
        fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
            match v {
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "low" => 50,
                    "high" | "xhigh" => 75,
                    "max" => 100,
                    t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
                },
                Some(n @ Value::Number(_)) => {
                    let s = n.as_number().unwrap().to_string();
                    let f = num_f64(n).unwrap_or(f64::NAN);
                    if !s.contains(['.', 'e', 'E']) {
                        let i = f as i64;
                        if (1..=100).contains(&i) {
                            i
                        } else {
                            default
                        }
                    } else if (0.0..=1.0).contains(&f) {
                        ((f * 100.0).round() as i64).clamp(1, 100)
                    } else if (1.0..=100.0).contains(&f) {
                        f.round() as i64
                    } else {
                        default
                    }
                }
                _ => default,
            }
        }
        let r = req.as_object().unwrap();
        let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning = r.get("reasoning").and_then(Value::as_object);
        let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
        let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
            e.as_str() != Some("none")
        } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else {
            cfg.default_thinking
        };
        let effort_src = ctk
            .and_then(|c| c.get("reasoning_effort"))
            .filter(|v| !v.is_null())
            .or(top_effort)
            .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
        (thinking, effort_budget(effort_src, cfg.default_effort))
    }

    /// Every combination of the fields that say whether and how much to think, each with the values main
    /// took, under each server default: the answer is main's (same mode, same effort in the prompt),
    /// with the two rules that are new and nothing else:
    ///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
    ///   2. the request's own `thinking` field, which main did not read, is a switch.
    /// In particular a request that main answered without thinking is still answered without thinking,
    /// unless it carries `thinking` enabled, and a request without an off-switch and without the
    /// `thinking` field is answered exactly as on main.
    #[test]
    fn thinking_and_effort_as_on_main_for_every_combination() {
        let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
        let flags = [None, Some(true), Some(false)];
        let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
        let top_efforts = [
            None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
            Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
            Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
        ];
        let reasonings = [
            None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
            Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
            Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
        ];
        let is_none = |v: &Value| v.as_str() == Some("none");
        let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat) = (0, 0, 0, 0, 0);
        for (default_thinking, default_effort) in [(false, 75), (true, 75), (false, 60), (true, 60)] {
            let cfg = ServerConfig { default_thinking, default_effort, ..cfg() };
            for f in &field {
                for t in flags {
                    for e in flags {
                        for te in &template_efforts {
                            for top in &top_efforts {
                                for re in &reasonings {
                                    let mut r = request();
                                    let mut ctk = serde_json::Map::new();
                                    if let Some(t) = t {
                                        ctk.insert("thinking".into(), json!(t));
                                    }
                                    if let Some(e) = e {
                                        ctk.insert("enable_thinking".into(), json!(e));
                                    }
                                    if let Some(te) = te {
                                        ctk.insert("reasoning_effort".into(), te.clone());
                                    }
                                    if !ctk.is_empty() {
                                        r["chat_template_kwargs"] = Value::Object(ctk);
                                    }
                                    if let Some(top) = top {
                                        r["reasoning_effort"] = top.clone();
                                    }
                                    if let Some(re) = re {
                                        r["reasoning"] = re.clone();
                                    }
                                    // what main answered: it saw everything but the `thinking` field
                                    let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                    if let Some(f) = f {
                                        r["thinking"] = f.clone();
                                    }
                                    // the request's explicit off-switches, read off the request itself
                                    let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                        || t == Some(false)
                                        || e == Some(false)
                                        || te.as_ref().is_some_and(is_none)
                                        || top.as_ref().is_some_and(is_none)
                                        || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                    let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                    let want = !off && (main_thinks || on_by_field);
                                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                    assert_eq!(p.mode == ThinkingMode::Thinking, want, "{r} (server default {default_thinking}); main thinking: {main_thinks}");
                                    if want {
                                        assert!(p.prompt.contains(&format!("Reasoning Effort: {main_effort} ")) && p.prompt.ends_with("<think>"), "{r}: main's effort is {main_effort}");
                                    } else {
                                        assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{r}");
                                    }
                                    // the guarantees, spelled out
                                    if !main_thinks && !on_by_field {
                                        assert_eq!(p.mode, ThinkingMode::Chat, "main answered {r} without thinking");
                                        main_chat += 1;
                                    }
                                    if want == main_thinks {
                                        same_as_main += 1;
                                    } else if main_thinks {
                                        assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                        off_won += 1;
                                    } else {
                                        assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                        field_on += 1;
                                    }
                                    if f.is_none() && !off {
                                        assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                    }
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4 * 6 * 3 * 3 * 4 * 17 * 10);
        assert_eq!(cases, same_as_main + off_won + field_on);
        assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat}");
    }

    /// The intended differences from main for values, apart from the two rules above: a value that is
    /// not an effort returns 400 wherever it is sent (main fell back to the default silently), and the
    /// new names have their own value (main read `minimal` and `ultra` as unknown: the default, 75).
    #[test]
    fn what_differs_from_main_is_a_400_or_a_new_name() {
        let cfg = cfg();
        for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
            for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
                // also next to an off-switch, and where another field's effort is the one used
                for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                    let mut r = request();
                    r["chat_template_kwargs"] = extra.clone();
                    match place {
                        "top" => r["reasoning_effort"] = bad.clone(),
                        "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                        "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                        _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                    }
                    if place == "template" && extra.get("reasoning_effort").is_some() {
                        continue;
                    }
                    let _ = main_rule(&cfg, &r); // main answered it
                    let e = prepare(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                    assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
                }
            }
        }
        for (name, now) in [("minimal", 1), ("ultra", 95)] {
            let mut r = request();
            r["reasoning_effort"] = json!(name);
            assert_eq!(main_rule(&cfg, &r), (true, 75));
            let p = prepare(&cfg, &r).unwrap();
            assert!(p.mode == ThinkingMode::Thinking && p.prompt.contains(&format!("Reasoning Effort: {now} ")), "{name}");
        }
        // `none` switches off in any case and with spaces (main: only the exact lower-case word)
        let mut r = request();
        r["reasoning_effort"] = json!(" None ");
        assert_eq!(main_rule(&cfg_thinking(), &r).0, true);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn thinking_aliases_remain_supported() {
        for alias in [
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"reasoning_effort": "none"}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(alias.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat, "{r}");
        }
        let mut r = request();
        r["reasoning_effort"] = Value::Null;
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Thinking);
        let cfg = cfg();
        assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Chat);
        r["reasoning"] = json!({"effort": "low"});
        assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
    }

    #[test]
    fn the_table_bound_follows_the_one_memory_cap() {
        // the bound holds the image rows in flight (set_image_bytes counts them against it): with all 400 MiB of them in flight the
        // sessions keep 256, the formula's example (30M tokens at 8.8 B a token); taking the rows out here as well counted them twice
        assert_eq!(table_mib_from_front(840, 400), 656, "840 MiB: 256 for the sessions with every image byte in flight");
        assert_eq!(table_mib_from_front(0, 400), 0, "no cap, no derived bound");
        assert_eq!(table_mib_from_front(300, 400), 416, "a cap under the base and the image rows still leaves the sessions 16 MiB");
        assert_eq!(table_mib_from_front(1100, 400), 893);
    }

    #[test]
    fn images_in_flight_do_not_push_out_sessions_the_cap_leaves_room_for() {
        // the live flags (--front-mib 840, the default 400 MiB of image rows): 250 MiB of sessions and 250 MiB of images in
        // flight fit (107 + 500) x 1.1 = 668 MiB < 840, so nothing may be evicted
        let mut t = crate::session::SessionTable::new(1 << 20, 1 << 40);
        t.set_byte_limits(table_mib_from_front(840, 400) << 20, 400 << 20);
        t.set_image_bytes(250 << 20);
        assert!(t.bytes() + (250 << 20) <= table_mib_from_front(840, 400) << 20, "room for 250 MiB of sessions beside the images");
    }

    #[test]
    fn image_count_boundary() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r["messages"][0]["content"] = json!(vec![image.clone(); 100]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), 100);
        r["messages"][0]["content"] = json!(vec![image; 101]);
        assert_eq!(prepare(&cfg, &r).err().unwrap(), "at most 100 images per request");
    }

    #[test]
    fn prepare_like_the_kit() {
        let req: Value = serde_json::from_str(
            r#"{"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
                "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
        )
        .unwrap();
        let p = prepare(&cfg(), &req).unwrap();
        assert!(p.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"));
        assert!(p.prompt.contains("be brief\n\n## Tools"));
        assert!(p.prompt.contains("{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(p.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert_eq!((p.max_tokens, p.tools, p.mode), (32768, true, ThinkingMode::Thinking));
        assert_eq!(p.stops, vec!["x".to_string()]);
    }

    fn image_request(n: usize) -> Value {
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        json!({"messages": [{"role": "user", "content": vec![image; n]}]})
    }

    #[test]
    fn image_requests_are_refused_while_the_process_is_over_its_memory_limit() {
        use crate::vision::{RowsInFlight, DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT};
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = RowsInFlight::new(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT);
        budget.set_refusing(true);
        let mut img = prepare(&cfg, &image_request(1)).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut img).unwrap_err();
        assert_eq!(refusal.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(refusal.headers()["retry-after"], "5");
        assert_eq!(budget.in_flight(), 0, "it holds nothing");
        let mut text = prepare(&cfg, &serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap()).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut text).is_ok(), "text is never refused here");
        budget.set_refusing(false);
        assert!(hold_image_rows(&cfg, &budget, &mut img).is_ok());
    }

    #[test]
    fn image_rows_in_flight_are_limited() {
        use crate::vision::{RowsInFlight, DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, MAX_IMAGE_ROWS};
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        assert_eq!(cfg.max_image_rows_in_flight, 80_000, "the default: two requests at the default request cap");
        let budget = RowsInFlight::new(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT);
        // a request with images holds the most they can take: 1100 rows each, at most the request cap
        let mut one = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut one).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS);
        let mut a = prepare(&cfg, &image_request(100)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS + 40_000);
        drop(one);
        // two full requests fit; the third is refused at once: 429, Retry-After, and it holds nothing
        let mut b = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut b).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 80_000);
        for n in [1, 40, 100] {
            let mut c = prepare(&cfg, &image_request(n)).unwrap();
            let refusal = hold_image_rows(&cfg, &budget, &mut c).unwrap_err();
            assert_eq!(refusal.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(refusal.headers()["retry-after"], "5");
            assert!(c.rows_held.is_none());
        }
        assert_eq!(budget.in_flight(), 80_000);
        // a text request is never counted or refused, however full the budget is
        let mut text = prepare(&cfg, &json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut text).is_ok() && text.rows_held.is_none());
        assert_eq!(budget.in_flight(), 80_000);
        // once the encoder has answered, a request holds what its images take, and others fit again
        a.rows_held.as_ref().unwrap().shrink_to(38_300);
        assert_eq!(budget.in_flight(), 78_300);
        let mut d = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut d).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 79_400);
        // a request that ends (answered, failed, or its client gone: the request is dropped) gives its rows back
        drop(a);
        drop(b);
        drop(d);
        assert_eq!(budget.in_flight(), 0);
    }

    #[tokio::test]
    async fn the_refusal_for_rows_in_flight_reads_as_an_api_error() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = crate::vision::RowsInFlight::new(40_000);
        let mut a = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        let mut b = prepare(&cfg, &image_request(3)).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut b).unwrap_err();
        let body = axum::body::to_bytes(refusal.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], 429);
        assert_eq!(v["error"]["type"], "rate_limit_error");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("hold 40000 of 40000 image tokens (--max-image-rows-in-flight)") && msg.contains("3 images and video frames may take up to 3300"), "{msg}");
    }

    /// POST a body of `len` bytes to a route that takes its body the way the chat route does, behind
    /// the body limit `max`: the HTTP status.
    async fn post_status(max: usize, len: usize) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = body_limit(Router::new().route("/v1/chat/completions", post(|body: Bytes| async move { body.len().to_string() })), max);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        // over the limit, one byte past it is sent and no more: the server answers 413 at that byte and closes, and bytes it never read
        // would turn its close into a reset, which can discard the answer before it is read
        let _ = s.write_all(&vec![b' '; if len > max { max + 1 } else { len }]).await;
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let reply = String::from_utf8_lossy(&reply);
        reply.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or_else(|| panic!("no status in {reply:?}"))
    }

    #[tokio::test]
    async fn body_over_the_limit_is_413() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 << 20, "the default stays at 64 MiB; --max-body-mb raises it");
        assert_eq!(cfg().max_body_bytes, DEFAULT_MAX_BODY_BYTES);
        // a small limit, so the test moves kilobytes: at the limit passes, one byte over is refused
        assert_eq!(post_status(4096, 4096).await, 200);
        assert_eq!(post_status(4096, 4097).await, 413);
        assert_eq!(post_status(4096, 1 << 20).await, 413);
        // the limit follows the setting
        assert_eq!(post_status(2 << 20, 1 << 20).await, 200);
    }

    #[test]
    fn model_names_resolve_to_a_weights_path() {
        let c = cfg();
        let r = |m: Option<Value>| resolve_model(&c, m.as_ref());
        assert_eq!(r(Some(json!("m-ablit"))), ("m-ablit".to_string(), Some(true)));
        assert_eq!(r(Some(json!("m"))), ("m".to_string(), None));
        assert_eq!(r(Some(json!("gpt-4"))), ("m".to_string(), None));
        assert_eq!(r(Some(json!(null))), ("m".to_string(), None));
        assert_eq!(r(None), ("m".to_string(), None));
        assert_eq!(r(Some(json!("M-ablit"))), ("m".to_string(), None), "names are exact");
        let off = ServerConfig { ablit_alias: false, ..cfg() };
        assert_eq!(resolve_model(&off, Some(&json!("m-ablit"))), ("m".to_string(), None));
        // prepare carries it
        let req = json!({"model": "m-ablit", "messages": [{"role": "user", "content": "hi"}]});
        let p = prepare(&c, &req).unwrap();
        assert_eq!((p.model.as_str(), p.ablit), ("m-ablit", Some(true)));
        let req = json!({"model": "other", "messages": [{"role": "user", "content": "hi"}]});
        let p = prepare(&c, &req).unwrap();
        assert_eq!((p.model.as_str(), p.ablit), ("m", None));
    }

}

#[cfg(test)]
#[path = "server_cancel_test.rs"]
mod cancel_test;

#[cfg(test)]
#[path = "server_prefix_test.rs"]
mod prefix_test;
#[cfg(test)]
#[path = "server_repair_test.rs"]
mod repair_test;

#[cfg(test)]
#[path = "server_pixels_test.rs"]
mod pixels_test;

#[cfg(test)]
#[path = "server_toolstream_test.rs"]
mod toolstream_test;

#[cfg(test)]
#[path = "server_recipe_test.rs"]
mod recipe_test;

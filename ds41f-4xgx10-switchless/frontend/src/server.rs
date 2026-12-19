//! OpenAI-compatible HTTP server: /v1/models, /health, and the three generation routes, OpenAI's /v1/chat/completions and
//! /v1/responses and Anthropic's /v1/messages (+ count_tokens), all through DeepSeek's deepseek-recipe (recipe_routes.rs).
//!
//! A request is rendered by recipe, matched to a session for prefix reuse, sent to rank 0, and the streamed ids are checked for
//! stop strings and loops here and handed to recipe as ids, which parses them into reasoning, content and tool calls.

use crate::encoding::{Delta, StreamParser, ThinkingMode};
use crate::dashboard::ReqMeta;
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{ablit_flags, ablit_slot, DoneReason, Submit, FLAG_ABLIT, FLAG_KEEP, FLAG_LOGPROBS, FLAG_SEED};
use deepseek_recipe::stream::InferenceTokenLogprob;
use crate::pyjson::truthy;
use crate::session::{Cut, ImageKey, Resume, SessionTable, Turn};
use crate::tokenizer::{Rendered, StreamDecoder, Tokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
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
    /// Also serve `{model_name}-ablit`: a request naming it runs on the ablated weights path (slot 1),
    /// when `ablit_aliases` is empty.
    pub ablit_alias: bool,
    /// Explicit ordered variant suffixes (`--ablit-alias NAME`, repeatable up to 4): index `i` maps
    /// `{model_name}-{NAME}` to engine slot `i + 1`. Empty falls back to `ablit_alias` (`["ablit"]` or `[]`).
    pub ablit_aliases: Vec<String>,
    /// The host names the dashboard answers (its requests' Host): the listen addresses, localhost, and --dashboard-host's.
    /// A request naming another host is refused, so a page that rebinds a name of its own to this address gets nothing.
    pub dashboard_hosts: Vec<String>,
    pub api_key: Option<String>,
    /// Default and cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS).
    pub max_tokens_cap: u32,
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
    /// vision: where images are encoded (--vision): `Container` asks `vision_addr` for rows; `Engine` asks the media workers at
    /// `media_addr` for padded pixels: an engine of protocol version 8 pulls them image by image, an older one gets them in the SUBMIT
    pub vision: crate::vision::VisionKind,
    /// vision: the media workers' addresses (--media-addr, comma separated: one on each Spark), used with `VisionKind::Engine`; the
    /// first takes the calls that are not spread (a whole request's pixels for an engine of version 7, video)
    pub media_addr: Option<String>,
    /// vision: the most rows (image tokens) the images of one request sent whole may take together (--max-image-rows: an engine of
    /// protocol version 7, or the encoder container); an engine of version 8 says its own cap (CAPS) and the front-end keeps none. Not
    /// the engine's --max-image-rows, which is what a pulled request may take there (614,400 by default)
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb, DeepSeek's 48 MiB by default); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// With image leases (protocol 9), how long any request body may send nothing (--body-idle-s): past it the request ends 408
    /// and its lease, if any, closes.
    pub body_idle: Duration,
    /// With image leases, the least any body must send a second, measured over each `body_idle` from its start and again after
    /// every wait for a lease's grant (bytes; 0: no minimum).
    pub body_min_rate: u64,
    /// vision: the most rows the image requests in flight on the whole-frame paths may hold together (--max-image-rows-in-flight;
    /// an engine of version 7, the encoder container); a request that does not fit waits for room, first come first served. A pulled
    /// request is never counted (its images are not held whole)
    pub max_image_rows_in_flight: usize,
    /// The fan tool (`--fan-tool`, src/fans.rs): None, and the dashboard has no COOLING AND CLOCK box
    pub fan_tool: Option<std::path::PathBuf>,
    /// The most memory the session table may hold, in MiB, counted by what its buffers allocate (--front-table-mib;
    /// 0, the default: no limit); the oldest idle sessions go first.
    pub front_table_mib: usize,
    /// The most memory the process may hold, in MiB, as the kernel counts it (--front-mib; 0, the default: not watched): over it, idle
    /// sessions are dropped and no image request is taken.
    pub front_mib: usize,
}

impl ServerConfig {
    /// Effective ordered runtime-abliteration suffixes (slot 1, 2, ...).
    pub fn effective_ablit_aliases(&self) -> Vec<&str> {
        if !self.ablit_aliases.is_empty() {
            self.ablit_aliases.iter().map(String::as_str).collect()
        } else if self.ablit_alias {
            vec!["ablit"]
        } else {
            Vec::new()
        }
    }

    /// The address image and video requests go to: the container's, or with `VisionKind::Engine` the media worker's.
    pub fn image_addr(&self) -> Option<&str> {
        match self.vision {
            crate::vision::VisionKind::Container => self.vision_addr.as_deref(),
            crate::vision::VisionKind::Engine => self.media_addr.as_deref().and_then(|l| l.split(',').map(str::trim).find(|a| !a.is_empty())),
        }
    }
}

pub const DEFAULT_FRONT_TABLE_MIB: usize = 0;
pub const DEFAULT_FRONT_MIB: usize = 0;
/// What the process holds besides its session table and its image rows, in MiB (tokenizer, request bodies, allocator); the memory
/// cap adds a margin of 10 % over the sum of the three.
pub const FRONT_BASE_MIB: usize = 107;

/// The session table's bound that follows from the one memory cap `--front-mib`: the cap is (base + table) x 1.1. The images are not in
/// it: on an engine of protocol 9 their memory is lent per request (the memory lend), and the governor reads the process apart from
/// them. 0 (no cap): 0 (no bound). Never less than 16 MiB, so that a small cap bounds the table instead of switching its bound off.
pub fn table_mib_from_front(front_mib: usize) -> usize {
    if front_mib == 0 {
        return 0;
    }
    (front_mib * 10 / 11).saturating_sub(FRONT_BASE_MIB).max(16)
}
/// How often the process's memory is read against `front_mib`.
pub const FRONT_WATCH_EVERY: Duration = Duration::from_secs(10);

/// The default body limit: DeepSeek's 48 MiB (api-docs.deepseek.com/guides/vision, "Request body size"), which holds a 1M-token
/// prompt several times over; a larger body is answered 413 (DeepSeek's "Request Too Large"). --max-body-mb raises it; see
/// docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 48 << 20;
/// How long a body read under a lease may send nothing (--body-idle-s): DeepSeek answers a too slow upload 408.
pub const BODY_IDLE_S: u64 = 30;
/// `--body-min-kib-s`'s default: 16 KiB/s (128 kbit/s; a 48 MiB body takes at most 51 minutes at it).
pub const BODY_MIN_KIB_S: u64 = 16;

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    /// vision: what the image requests in flight hold, and whether image requests are taken (text requests never touch it)
    pub image_mem: Arc<crate::vision::ImageMemory>,
    /// vision: the media workers (--media-addr), which a pulled request's PLAN and PIXELS calls are spread over
    pub workers: Arc<crate::vision::Workers>,
    /// vision: the rows held by the image requests in flight on the whole-frame paths (--max-image-rows-in-flight)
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
    /// The replies' stream ends by who ended them (Ender's order): every end is counted once and logged once
    pub ends: [AtomicU64; 4],
}

/// Who ended a reply's stream. Every end writes one line, "req N session S: stream ended by WHO (why; the engine's reason R)", and
/// counts in App::ends. Client: the client went away before the end (the front then cancels the engine's run, which reports
/// "cancelled"). Front: the front's own stop rule (a stop string in the answer, or Loop Repair's follow-up that could not go). LoopGuard:
/// the guard saw a repetition loop and ended the reply (Loop Repair off, already used, or the loop outside the reasoning). Engine: the
/// engine ended the run by itself (a stop, the length or window limit, an error, or its own cancel) or its stream closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ender {
    Client = 0,
    Front = 1,
    LoopGuard = 2,
    Engine = 3,
}

impl Ender {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Ender::Client => "the client",
            Ender::Front => "the front",
            Ender::LoopGuard => "the loop guard",
            Ender::Engine => "the engine",
        }
    }
}

/// The stream-end line (one a reply; `reason`: the engine's Done reason when one came).
pub(crate) fn end_line(req: u64, session: u64, who: Ender, why: &str, reason: Option<DoneReason>) -> String {
    format!(
        "req {req} session {session}: stream ended by {} ({why}; the engine's reason: {})",
        who.as_str(),
        reason.map_or("none: no DONE came".to_string(), |r| format!("{r:?}").to_lowercase())
    )
}

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id("</think>");
        let dsml_id = tok.token_id(crate::encoding::DSML);
        let repair = crate::repair::LoopRepair::new(cfg.loop_repair, cfg.loop_repair_file.clone());
        let gate = Gate::new(cfg.hold);
        let image_mem = crate::vision::ImageMemory::new();
        let workers = Arc::new(crate::vision::Workers::new(if cfg.vision == crate::vision::VisionKind::Engine { cfg.media_addr.as_deref() } else { None }));
        let image_rows = crate::vision::RowsInFlight::new(cfg.max_image_rows_in_flight);
        let fans = crate::fans::Fans::new(cfg.fan_tool.clone());
        let mut table = SessionTable::new(256, 16 << 20);
        table.set_byte_limits(cfg.front_table_mib << 20, usize::MAX);
        table.defer_limits();
        let app = Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            image_mem,
            workers,
            image_rows,
            fans,
            sessions: Mutex::new(table),
            governor: Mutex::new(Default::default()),
            think_end_id,
            dsml_id,
            counter: AtomicU64::new(0),
            repair,
            ends: Default::default(),
        });
        {
            // version 9: at every connect the engine says the sessions it holds; the table forgets the others before any request
            // is planned (an engine that started without its kept sessions would read a session it lost cold)
            let weak = Arc::downgrade(&app);
            app.engine.on_held(Arc::new(move |held: &[u64]| {
                if let Some(app) = weak.upgrade() {
                    app.engine_holds(held);
                }
            }));
            let weak = Arc::downgrade(&app);
            app.engine.on_kept(Arc::new(move |ids: &[u64]| {
                if let Some(app) = weak.upgrade() {
                    app.sessions.lock().unwrap().engine_kept(ids);
                }
            }));
            let weak = Arc::downgrade(&app);
            app.engine.on_dropped(Arc::new(move |ids: &[u64]| {
                if let Some(app) = weak.upgrade() {
                    let now = app.sessions.lock().unwrap().engine_dropped(ids);
                    eprintln!("session table: {now} of the {} sessions the engine dropped forgotten now (the others when their requests end)", ids.len());
                }
            }));
        }
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            // protocol 9: every LEASES_EVERY each media worker gets the leases this front-end holds open,
            // and drops a record the list left out twice running (a lease whose end call was lost)
            let weak = Arc::downgrade(&app);
            rt.spawn(async move {
                let mut every = tokio::time::interval_at(tokio::time::Instant::now() + crate::vision::LEASES_EVERY, crate::vision::LEASES_EVERY);
                every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    every.tick().await;
                    let Some(app) = weak.upgrade() else { return };
                    if app.engine.speaks_lease() && !app.workers.is_empty() {
                        crate::vision::send_open_leases(&app.workers, &app.engine.open_lease_ids());
                    }
                }
            });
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

    /// The first served ablit name, when any variant is served (kept for dashboard compatibility).
    pub fn ablit_name(&self) -> Option<String> {
        self.ablit_names().into_iter().next()
    }

    /// All served variant names in slot order (slot 1, 2, ...).
    pub fn ablit_names(&self) -> Vec<String> {
        self.cfg.effective_ablit_aliases().into_iter().map(|s| format!("{}-{s}", self.cfg.model_name)).collect()
    }

    /// The table forgets every session the engine does not hold (`held`: the sessions it said it holds at its connect).
    pub fn engine_holds(&self, held: &[u64]) {
        let gone = self.sessions.lock().unwrap().engine_holds(held);
        if gone > 0 {
            eprintln!("session table: {gone} sessions the engine does not hold forgotten (it holds {})", held.len());
        }
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log. Of an engine already connected that said the sessions it holds, only those stay.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        let loaded = self.sessions.lock().unwrap().load(path, max_age_s);
        if let (Ok(_), Some(held)) = (&loaded, self.engine.held()) {
            self.engine_holds(&held);
        }
        match loaded {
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

    /// The process holds `rss` bytes: over the sessions' share of `--front-mib` (read without the images in flight, which have their
    /// own budget: `sessions_reading`), idle sessions are dropped (and released on the engine; see `session::Governor` for when it
    /// stops) and the allocator gives back what it can. Image requests are never refused here: they wait for room in their own
    /// budget.
    pub(crate) fn govern(&self, rss: usize) {
        let (rss, limit) = sessions_reading(rss, self.image_mem.image_bytes(), self.cfg.front_mib << 20, 0);
        let g = self.governor.lock().unwrap().step(&mut self.sessions.lock().unwrap(), rss, limit);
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
    // the key is checked before a body is read: a request without one is answered at its headers, never held while its body comes
    let generation = Router::new()
        .route("/v1/chat/completions", post(recipe_routes::chat))
        .route("/v1/messages", post(recipe_routes::messages))
        .route("/v1/messages/count_tokens", post(recipe_routes::count_tokens))
        .route("/v1/responses", post(recipe_routes::responses))
        .route_layer(axum::middleware::from_fn_with_state(app.clone(), recipe_routes::key_first));
    let routes = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .merge(generation)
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

/// The CAPS of the engine when a request with images goes the pulled way now (`--vision engine`, media workers, an engine of protocol
/// version 8 that said its CAPS); None: it goes whole (an engine of version 7, the encoder container).

pub(crate) fn pull_caps(app: &App, info: &crate::protocol::HelloEngine) -> Option<crate::protocol::Caps> {
    if !configured_to_pull(app) || info.version < crate::protocol::VERSION_PULL {
        return None;
    }
    app.engine.caps()
}

/// Whether the configuration sends images the pulled way (`--vision engine` with media workers), whatever engine is connected now.
pub(crate) fn configured_to_pull(app: &App) -> bool {
    app.cfg.vision == crate::vision::VisionKind::Engine && !app.workers.is_empty()
}

/// The images and video frames a request may carry on the way it would go now: the engine's CAPS up to DeepSeek's 600 when it pulls,
/// the whole frame's 100 when it goes whole. While no engine is connected (a restart, a reconnect) the configuration's way: 600 when
/// it is set to pull; `start_images` checks again with the engine's own version once the request has passed the gate.
pub(crate) fn image_limit(app: &App) -> usize {
    match app.engine.info() {
        Some(i) => crate::vision::image_limit(pull_caps(app, &i)),
        None if configured_to_pull(app) => crate::vision::MAX_IMAGES,
        None => crate::vision::MAX_FRAME_IMAGES,
    }
}

/// The refusal of a request with `n` images and video frames over `image_limit`, naming why the limit is what it is.
pub(crate) fn too_many_images(app: &App, n: usize) -> Option<String> {
    let limit = image_limit(app);
    if n <= limit {
        return None;
    }
    let info = app.engine.info();
    Some(if limit >= crate::vision::MAX_IMAGES {
        format!("at most {limit} images per request")
    } else if info.as_ref().is_some_and(|i| pull_caps(app, i).is_some()) {
        format!("at most {limit} images and video frames per request (the engine's limit)")
    } else {
        format!(
            "at most {} images and video frames per request with this engine (protocol version {}; {} take an engine of version {})",
            limit,
            info.map_or(0, |i| i.version),
            crate::vision::MAX_IMAGES,
            crate::protocol::VERSION_PULL
        )
    })
}

/// What the --front-mib governor reads: the process's memory without the images in flight (`image_bytes`), against the line less
/// the images' own budget (`image_budget`): the sessions and the rest of the process have their share, the images theirs, so one
/// user's images never make the governor drop another user's conversation.
pub(crate) fn sessions_reading(rss: usize, image_bytes: usize, front: usize, image_budget: usize) -> (usize, usize) {
    (rss.saturating_sub(image_bytes), front.saturating_sub(image_budget))
}

/// A request with images takes its share of the image memory (`ImageMemory`) before anything is done for it, and gives it back when it
/// ends: answered, failed or abandoned by its client. Nothing is refused here: DeepSeek's limits bound each request (600 images, 32
/// MiB an image, 64 MiB a request), the request waits at its start for room in the images' own budget (`start_images`,
/// `ImageHeld::admit`), and the engine's admission decides what runs and when. Text requests are never counted or delayed here.
pub(crate) fn hold_images(mem: &Arc<crate::vision::ImageMemory>, p: &mut Prepared) {
    if !p.images.is_empty() {
        p.image_held = Some(mem.hold());
    }
}

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
const KEEP_ALIVE: Duration = Duration::from_secs(5);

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

/// How many times a request is planned again when the engine does not hold the entry it continued (`Gen::replan`).
const MAX_REPLANS: u32 = 4;
/// Loop Repair's follow-up not sent because the request's max_tokens is used up (its reply ends at its length).
const NO_BUDGET: &str = "the request's max_tokens is used up";
/// Loop Repair's follow-up has no room in the context window: like NO_BUDGET, the reply ends at its length.
const NO_ROOM: &str = "no room left in the window for an answer";

/// Whether a DONE of Loop Repair's follow-up refuses it as a request its client would have to change (400, 413): the follow-up is the
/// front's own, so the reply ends at its length (as on `NO_ROOM`), never with a client error. `Unavailable` stays the 503 a client may
/// send again, and `Error` the failure it is.
fn follow_up_refused(reason: DoneReason) -> bool {
    matches!(reason, DoneReason::Refused | DoneReason::TooLong | DoneReason::TooLarge)
}

/// The error of a reply the engine cut short on its own (its stop): not whole, so the client may send the request again.
const ENGINE_CUT: &str = "the engine stopped before the end of the reply; send the request again";

/// How a reply ends when Loop Repair's follow-up cannot go (`submit_follow_up`'s error `e`), on both paths that send one: the first
/// follow-up (`resend` false) and the one sent whole after the engine lost the conversation (`PrefixGone`, `resend` true). Out of
/// max_tokens or of the window, the reply ends at its length. Any other failure: the first follow-up was never sent, so the reply
/// ends as without Loop Repair (a stop); a whole re-send that fails is the protocol's error, never a stop with an empty answer.
fn repair_not_sent(e: &str, resend: bool) -> Result<Finish, GenError> {
    if e == NO_BUDGET || e == NO_ROOM {
        Ok(Finish::Length)
    } else if resend {
        Err(GenError::server(e.to_string()))
    } else {
        Ok(Finish::Stop)
    }
}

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
async fn plan_owned(app: &Arc<App>, prompt: Rendered, ablit: u8, keys: Vec<ImageKey>) -> Result<(crate::session::Plan, Planned), ApiError> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let app2 = app.clone();
    tokio::task::spawn_blocking(move || {
        let (plan, released) = crate::session::plan_shared(&app2.sessions, &prompt, &app2.tok, app2.cfg.tokenize_threads, ablit, &keys);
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
    let names: Vec<String> = std::iter::once(app.cfg.model_name.clone()).chain(app.ablit_names()).collect();
    let body = models_body(&names, app.engine.info().map(|i| i.max_context));
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub struct Prepared {
    /// The prompt as recipe rendered it: its text and its special ranges (the rest of the text is plain, a control token's spelling
    /// in it is its characters).
    pub prompt: Rendered,
    pub mode: ThinkingMode,
    pub tools: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// The reply's log-probabilities, with this many alternatives a token (0 to 20); None: not asked for.
    pub logprobs: Option<u32>,
    pub seed: Option<u64>,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text. Shared: a pulled request's
    /// images (vision::PulledImages) read them for the request's life.
    pub images: Arc<Vec<Value>>,
    /// vision: this request's share of the image memory (`hold_images`), given back when the request ends, however it ends; None for text
    pub image_held: Option<crate::vision::ImageHeld>,
    /// protocol 9: the request's memory lease (staged after its body's scan found image parts, or before its read for a body over
    /// T_read); None for text, and on an engine that lends nothing
    pub lease: Option<Arc<crate::lease::Lease>>,
    /// The served name the request asked for, which the response's `model` echoes.
    pub model: String,
    /// What the dashboard calls the request's key: the request's `user` field, else `api`.
    pub key_label: String,
    /// `Some(slot)` (1..=4): the request named a variant alias; None: stock (slot 0).
    pub ablit: Option<u8>,
    /// The reply also goes out as its ids (`Gen::take_raw_ids`), for the routes whose replies deepseek-recipe writes
    /// (/v1/messages, /v1/responses); the chat route's parser runs either way.
    pub raw: bool,
    /// The reply starts in the reasoning: a new thinking turn or a continued reasoning. Not a chat-mode turn, a continued
    /// answer (DeepSeek's prefix with content) or a closed reasoning: there the reply is the answer from its first id.
    pub reasoning_first: bool,
}

/// The served name and weights path slot a request's `model` asks for: `{name}-{alias}` (when served)
/// selects slot 1..=N under that name; the 1017 engine's two names (`served::legacy_names`) are the plain
/// and slot-1 paths under the name sent; anything else is `name` on the default stock path.
pub fn resolve_model(cfg: &ServerConfig, model: Option<&Value>) -> (String, Option<u8>) {
    let aliases = cfg.effective_ablit_aliases();
    match model.and_then(Value::as_str) {
        Some(m) => {
            for (idx, suffix) in aliases.iter().enumerate() {
                if m == format!("{}-{suffix}", cfg.model_name) {
                    return (m.to_string(), Some((idx + 1) as u8));
                }
            }
            let has_ablit = aliases.iter().any(|&s| s == "ablit");
            match crate::served::legacy_names(&cfg.model_name, has_ablit).into_iter().find(|(n, _)| n == m) {
                Some((name, ablit)) => {
                    let slot = if ablit {
                        aliases.iter().position(|&s| s == "ablit").map(|i| (i + 1) as u8)
                    } else {
                        None
                    };
                    (name, slot)
                }
                None => (cfg.model_name.clone(), None),
            }
        }
        None => (cfg.model_name.clone(), None),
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
/// server's default effort. These hints guide reasoning; they do not impose a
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
    /// a whole image request's share of the rows in flight on the whole paths, given back when it ends (None: text, pulled)
    _rows: Option<crate::vision::RowsHeld>,
    req_id: u64,
    session_id: u64,
    /// The prompt as it went (a request with images: its placeholders expanded, one per row), for the session table and for
    /// tokenising it whole again.
    prompt: Rendered,
    /// `Prepared::reasoning_first`
    reasoning_first: bool,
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
    /// Times the request was planned again because the engine did not hold the entry it continued (`replan`).
    replans: u32,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    /// The engine's first event, read before a stream's headers (`refused_at_start`) and not handled there: `next` takes it first.
    first: Option<EngineEvent>,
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
    /// The engine ended the reply at its limit (max_tokens or the window): a call it cut is a cut call, not an unreadable one
    pub(crate) cut_by_limit: bool,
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
    repair_images: Option<RepairImages>,
    /// protocol 9: the lease's final F, E and W, for a Loop Repair follow-up's own lease (it pulls the same images again)
    lease_final: Option<(u64, u64, u64)>,
    /// For the log line: how long this request held the session table's lock, its plan's turns and its finish.
    lock_held: Duration,
    /// Who cut the reply short, when the front did (a stop string, the loop guard, a follow-up that could not go), and why; None: the
    /// engine's own end, or the client's when the reply is dropped unfinished. `ended`: the end line is written (once).
    ender: Option<(Ender, &'static str)>,
    hold_end: bool,             // a route that reads the reply itself (recipe) records the engine's end only once it has its verdict
    held_done: Option<DoneReason>, // the engine's end held meanwhile (finish_end)
    ended: bool,
    /// With `Prepared::raw`: the reply's text as the stop matcher passed it, not yet taken, and how many output ids it
    /// stands for (every id `kept` counts, a stop id included, so the counts add up to the usage's completion tokens).
    raw: Option<RawOut>,
}

/// The reply as recipe's decoder takes it: its ids, recipe telling the model's control tokens from the same text spelled in plain
/// tokens. An id goes once the stop matcher has passed all of its text; a stop string that ends inside an id's text sends what
/// passed of it as text, with the count of the ids the stop ends.
/// Whether `b` ends inside a UTF-8 character: a lead byte at most three bytes back whose character is longer than what follows it.
/// recipe's decoder holds ids while this is true (`RecipeTokens::ends_inside_a_character`), and `RawOut` releases ids to recipe only
/// where it is false, by this one function, so the two agree. A byte that cannot lead a character (F8-FF) ends nothing.
pub(crate) fn ends_inside_a_character(b: &[u8]) -> bool {
    for back in 1..=b.len().min(3) {
        let c = b[b.len() - back];
        if c & 0xC0 == 0x80 {
            continue; // a continuation byte: its lead is further back
        }
        let need = match c {
            0xF8.. => 1,
            0xF0.. => 4,
            0xE0.. => 3,
            0xC0.. => 2,
            _ => 1,
        };
        return back < need;
    }
    false
}

#[derive(Default)]
struct RawOut {
    /// The ids not taken yet (`Gen::take_raw_ids`)
    ids: Vec<u32>,
    /// Ids whose text the stop matcher still holds, each with its text's length in bytes and whether it ends where recipe's
    /// decoder lets text out (an added token, or the bytes since the last such id end on a whole character)
    held: std::collections::VecDeque<(u32, usize, bool)>,
    /// The bytes of the ids held since the last boundary (what recipe's decoder holds for them)
    open_bytes: Vec<u8>,
    /// Text the stop matcher passed that is not matched with a held id yet
    passed: String,
    /// At a stop string: the text passed of the id it ends inside and the count of the ids it ends (`Gen::take_raw_tail`)
    tail: Option<(String, usize)>,
    /// With log-probabilities asked for: one entry for each id of `ids` and then of `held`, None for an id the engine did not
    /// sample (Loop Repair's `</think>`)
    logprobs: Option<std::collections::VecDeque<Option<InferenceTokenLogprob>>>,
}

/// Ids for recipe's decoder, with their log-probabilities (one each) or none.
type RawRun = (Vec<u32>, Option<Vec<InferenceTokenLogprob>>);

/// The log-probabilities of the `k`th id of a TOKENS frame; None when it carries none. The engine fills the places of alternatives it
/// does not have with id -1 at -infinity: they are left out. -9999 is OpenAI's value for a token too unlikely to have one.
fn engine_logprob(t: &crate::protocol::Tokens, k: usize, tok: &crate::tokenizer::Tokenizer) -> Option<InferenceTokenLogprob> {
    let logprob = *t.logprobs.as_ref()?.get(k)?;
    let top: &[(u32, f32)] = t.top.as_deref().unwrap_or(&[]);
    let per = top.len() / t.ids.len().max(1);
    Some(InferenceTokenLogprob {
        logprob: if logprob.is_finite() { logprob } else { -9999.0 },
        top_logprobs: top[k * per..(k + 1) * per].iter().copied().filter(|&(id, l)| l.is_finite() && !tok.token_bytes(id).is_empty()).collect(),
    })
}

impl RawOut {
    fn new(logprobs: bool) -> Self {
        RawOut { logprobs: logprobs.then(Default::default), ..Default::default() }
    }

    /// The ids not taken yet, in runs that all have log-probabilities or all have none (one run without any when they were not asked
    /// for).
    fn take(&mut self) -> Vec<RawRun> {
        let ids = std::mem::take(&mut self.ids);
        let Some(queue) = self.logprobs.as_mut() else {
            return if ids.is_empty() { Vec::new() } else { vec![(ids, None)] };
        };
        let mut runs: Vec<RawRun> = Vec::new();
        for id in ids {
            let lp = queue.pop_front().flatten();
            if !runs.last().is_some_and(|(_, l)| l.is_some() == lp.is_some()) {
                runs.push((Vec::new(), lp.is_some().then(Vec::new)));
            }
            let (ids, lps) = runs.last_mut().expect("a run");
            ids.push(id);
            if let (Some(lps), Some(lp)) = (lps.as_mut(), lp) {
                lps.push(lp);
            }
        }
        runs
    }

    /// An id whose text (`n` bytes) went into the stop matcher; `bytes` its token's bytes, `added` whether it is an added token.
    fn hold(&mut self, id: u32, n: usize, bytes: &[u8], added: bool) {
        self.open_bytes.extend_from_slice(bytes);
        let boundary = added || !ends_inside_a_character(&self.open_bytes);
        if boundary {
            self.open_bytes.clear();
        }
        self.held.push_back((id, n, boundary));
    }

    /// Text the stop matcher passed; `stop`: a stop string ends the reply right after it. The ids go whose text has all passed, up
    /// to the last one that ends on a boundary: an id that ends inside a character (with text of its own before it, or none) goes
    /// with the id that completes the character, as recipe's decoder lets them out together; at a stop they are the tail's.
    fn pass(&mut self, text: &str, stop: bool) {
        self.passed.push_str(text);
        let (mut take, mut bytes, mut sum) = (0, 0, 0);
        for (k, &(_, n, boundary)) in self.held.iter().enumerate() {
            sum += n;
            if sum > self.passed.len() {
                break;
            }
            if boundary {
                (take, bytes) = (k + 1, sum);
            }
        }
        self.passed.drain(..bytes);
        self.ids.extend(self.held.drain(..take).map(|(id, _, _)| id));
        if stop {
            self.tail = Some((std::mem::take(&mut self.passed), self.held.len()));
            self.held.clear();
            self.open_bytes.clear();
            if let Some(q) = self.logprobs.as_mut() {
                q.truncate(self.ids.len());
            }
        }
    }

    /// The reply ended without a stop string: every id still held goes.
    fn release_all(&mut self) {
        self.ids.extend(self.held.drain(..).map(|(id, _, _)| id));
        self.passed.clear();
        self.open_bytes.clear();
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

/// What Loop Repair's follow-up of a request with images sends of them (it carries its whole prompt, so its images go again). A pulled
/// request: its small image part (spans and grids) and the same images for the engine's PULLs, which pull only what the follow-up's
/// read lacks. A request sent whole (an engine of protocol version 7, or the encoder container): its images read again from their
/// records, which must give the same rows and hashes; no copy of the pixels or rows is held for it.
enum RepairImages {
    Pulled { part: Vec<u8>, source: Arc<crate::vision::PulledImages> },
    Whole { records: Arc<Vec<Value>>, starts: Vec<u32>, rows: Vec<u32>, hashes: Vec<u64> },
}

/// How long one PLAN call may take (a URL's download is the worker's, at most DeepSeek's 60 s, then its check) and one PIXELS call (one
/// image's decode). The worker is told each call's time and drops a call past it.
const PLAN_CALL_TIMEOUT: Duration = Duration::from_secs(90);
const PIXELS_CALL_TIMEOUT: Duration = Duration::from_secs(60);

/// The image part of a request sent whole, read again from its records for its follow-up: the same images must give the same rows and
/// hashes (an http(s) image fetched again may have changed: then the follow-up does not go).
async fn whole_part_again(app: &Arc<App>, records: &[Value], starts: &[u32], rows: &[u32], hashes: &[u64]) -> Result<Vec<u8>, String> {
    let addr = app.cfg.image_addr().ok_or("no image encoder")?.to_string();
    let timeout = Duration::from_secs(90 + 20 * records.len().saturating_sub(1) as u64);
    let enc = if app.cfg.vision == crate::vision::VisionKind::Engine {
        crate::vision::encode_pixels(&addr, records, timeout, app.cfg.max_image_rows).await?
    } else {
        crate::vision::encode(&addr, records, timeout, app.cfg.max_image_rows).await?
    };
    if enc.rows != rows || enc.hashes != hashes {
        return Err("the request's images read again are not the ones that went".into());
    }
    Ok(crate::vision::payload(starts, enc))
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
    fn bad(msg: String) -> GenError {
        GenError { status: StatusCode::BAD_REQUEST, kind: "invalid_request_error", msg }
    }
    fn unavailable(msg: String) -> GenError {
        GenError { status: StatusCode::SERVICE_UNAVAILABLE, kind: "server_error", msg }
    }
}

/// The answer to a request the engine ended without running it, or failed (`reason.ran()` false; not `PrefixGone`, which goes whole):
/// what the client may do decides the status. A frame over the engine's limit is 413 with the limit in the text; a request it will never
/// run as sent is 400, a prompt past what it can hold with the wording clients that compact a conversation match (`TOO_LONG`); one it
/// cannot run now is 503, which clients retry; a failure is 500. An engine of an older protocol says `Error` for every refusal: 500.
pub(crate) fn engine_error(reason: DoneReason, text: String) -> GenError {
    let or = |t: String, d: &str| if t.is_empty() { d.to_string() } else { t };
    match reason {
        DoneReason::TooLarge => GenError::too_large(or(text, "the request is larger than the engine reads in one frame")),
        DoneReason::TooLong => GenError::bad(format!("{TOO_LONG} {}", or(text, "past what the engine can hold"))),
        DoneReason::Refused => GenError::bad(or(text, "the engine does not run this request")),
        DoneReason::Unavailable => GenError::unavailable(or(text, "the engine cannot run this request now")),
        _ => GenError::server(or(text, "engine error")),
    }
}

impl Gen {
    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    async fn next(&mut self, out: &mut Vec<Delta>) -> Option<Result<(Finish, Usage), GenError>> {
        loop {
            let got = match self.first.take() {
                Some(ev) => Some(ev),
                None => self.rx.recv().await,
            };
            let ev = match got {
                Some(ev) => ev,
                None => {
                    self.record_end(Ender::Engine, "its stream to the front closed", None);
                    return Some(Err(GenError::server("engine stream ended".into())));
                }
            };
            match ev {
                EngineEvent::Tokens(t) => {
                    self.first_token.get_or_insert_with(Instant::now);
                    for (k, &id) in t.ids.iter().enumerate() {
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
                            r.hold(id, text.len(), self.app.tok.token_bytes(id), self.app.tok.is_added(id));
                            if let Some(q) = r.logprobs.as_mut() {
                                q.push_back(engine_logprob(&t, k, &self.app.tok));
                            }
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
                            self.ender.get_or_insert((Ender::Front, "a stop string in the answer"));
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
                                    self.ender.get_or_insert((
                                        Ender::LoopGuard,
                                        if self.repaired { "a repetition loop after the loop repair" } else { "a repetition loop" },
                                    ));
                                }
                                self.app.engine.cancel(self.req_id);
                            }
                        }
                    }
                    // the images go with a follow-up only while the reasoning can still loop
                    if self.repair_images.is_some() && !self.repairing && (self.stopped.is_some() || !self.in_reasoning()) {
                        drop(self.repair_images.take()); // the request's own source keeps them to its end
                    }
                    if !out.is_empty() || self.raw.as_ref().is_some_and(|r| !r.ids.is_empty() || r.tail.is_some()) {
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    self.cut_by_limit = matches!(d.reason, DoneReason::Length | DoneReason::Context);
                    if self.repairing {
                        self.repairing = false;
                        let ran = d.reason.ran();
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
                                self.stopped = Some(repair_not_sent(&e, false).unwrap_or(Finish::Stop)); // always Ok here
                                self.ender.get_or_insert((Ender::LoopGuard, "a repetition loop; the loop repair could not start"));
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
                                    self.ender.get_or_insert((Ender::Front, "the loop repair's follow-up could not go whole"));
                                    match repair_not_sent(&e, true) {
                                        Ok(f) => self.stopped = Some(f),
                                        Err(err) => {
                                            self.done = true;
                                            self.record_done(d.reason);
                                            self.give_up();
                                            return Some(Err(err));
                                        }
                                    }
                                }
                            }
                        } else {
                            if let Err(e) = self.resend(&d.error).await {
                                self.done = true;
                                self.record_end(Ender::Engine, "it no longer holds the conversation and it could not go whole", Some(d.reason));
                                self.give_up();
                                return Some(Err(e));
                            }
                            continue;
                        }
                    }
                    // Loop Repair's follow-up refused as a request the client would have to change: the follow-up is the front's own
                    // (the client's prompt, the reasoning it got, `</think>`), so the reply ends as when the follow-up has no room
                    // (`NO_ROOM`): at its length, with the reasoning the client got
                    let follow_up = self.repaired && self.stopped.is_none() && follow_up_refused(d.reason);
                    if follow_up {
                        eprintln!("req {} session {}: loop repair: the engine refused the follow-up ({:?}: {}); the reply ends here", d.req_id, self.session_id, d.reason, d.error);
                        self.stopped = Some(Finish::Length);
                        self.ender.get_or_insert((Ender::LoopGuard, "a repetition loop; the engine refused the loop repair's follow-up"));
                    }
                    // a run the engine cut short on its own (a Cancelled the front never asked for, as no stop string or loop guard ended
                    // the reply: the engine's stop) is no whole reply: it ends as a request the engine cannot run now, which the client
                    // may send again (503; in a stream, its error event)
                    let cut = d.reason == DoneReason::Cancelled && self.stopped.is_none();
                    self.done = true;
                    self.record_done(d.reason);
                    // a PrefixGone here is the repair's follow-up that could not go whole and ended the reply above
                    if cut || (!d.reason.ran() && d.reason != DoneReason::PrefixGone && !follow_up) {
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err(if cut { GenError::unavailable(ENGINE_CUT.into()) } else { engine_error(d.reason, d.error) }));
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
                        } else if let Some(f) = self.stopped {
                            // the reply ended here (the loop guard, the budget): that is its finish, whatever the engine
                            // reported after the cancel
                            f
                        } else if !ended {
                            Finish::Length
                        } else {
                            Finish::Stop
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
                        let turn = Turn { prompt: &self.prompt, from: self.from, state: &self.state, suffix: &self.suffix, images: &self.images };
                        let mut t = self.app.sessions.lock().unwrap();
                        let t0 = Instant::now();
                        t.finish(self.session_id, &turn, generated, d.tail, &self.app.tok);
                        let held = t0.elapsed();
                        drop(t);
                        self.lock_held += held;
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
                        "req {} session {}: prompt {} (cached {}), completion {}, {}; ttft {:.3} s, {:.1} tok/s; table lock {:.3} ms",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        ttft,
                        if total > ttft { usage.completion as f64 / (total - ttft) } else { 0.0 },
                        self.lock_held.as_secs_f64() * 1e3
                    );
                    return Some(Ok((finish, usage)));
                }
            }
        }
    }

    /// Before a stream's headers: the engine's first event for the request, waited for up to `bound`. A DONE that ends the request
    /// before it ran (a refusal, a failure) is the error the route answers with its HTTP status, as it answers a request not streamed.
    /// Any other event (the first tokens, a run's end, a `PrefixGone`, whose request goes again whole in the stream as the plan its
    /// first event announced) is kept for `next`, which reads it first; nothing within the bound (a request that waits, a long
    /// prefill) leaves the channel to `next`. None: the stream opens.
    pub(crate) async fn refused_at_start(&mut self, bound: Duration) -> Option<GenError> {
        let ev = match tokio::time::timeout(bound, self.rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) | Err(_) => return None, // the engine's stream closed (`next` says so in the stream), or nothing yet
        };
        let refused = matches!(&ev, EngineEvent::Done(d) if !d.reason.ran() && d.reason != DoneReason::PrefixGone);
        self.first = Some(ev);
        if !refused {
            return None;
        }
        match self.next(&mut Vec::new()).await {
            Some(Err(e)) => Some(e),
            _ => None,
        }
    }

    /// The end line and its count, once a reply: `who` and `why` as given.
    fn record_end(&mut self, who: Ender, why: &str, reason: Option<DoneReason>) {
        if self.ended {
            return;
        }
        self.ended = true;
        self.app.ends[who as usize].fetch_add(1, Ordering::Relaxed);
        eprintln!("{}", end_line(self.req_id, self.session_id, who, why, reason));
    }

    /// The end of a reply that a DONE ended: whoever cut it short in the front (`ender`), else the engine, with its reason.
    fn record_done(&mut self, reason: DoneReason) {
        if self.hold_end {
            self.held_done = Some(reason);
            return;
        }
        let (who, why) = self.ender.unwrap_or((Ender::Engine, "its own end of the run"));
        self.record_end(who, why, Some(reason));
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

    /// The reply's ids since the last call (`RawOut::take`); None without `Prepared::raw`.
    fn take_raw_ids(&mut self) -> Option<Vec<RawRun>> {
        self.raw.as_mut().map(RawOut::take)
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
        if why == crate::protocol::GONE_NO_ENTRY && self.replans < MAX_REPLANS {
            self.replans += 1;
            return self.replan(r).await;
        }
        let (app, prompt) = (self.app.clone(), self.prompt.clone());
        let ids = tokio::task::spawn_blocking(move || app.tok.encode_checked_parallel(&prompt.text, &prompt.ranges, app.cfg.tokenize_threads))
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

    /// The engine does not hold the entry this request continued at all (`GONE_NO_ENTRY`: a table kept over an engine start that came
    /// back without that conversation, or one the engine let go): the table forgets it and the prompt is planned again, so it continues
    /// the next entry that shares most with it (in place or as a fork), or goes whole when none does. Nothing of the request had run.
    /// A table that outlived the engine's conversations may name several such entries: each costs one answer of the engine, which
    /// reads nothing, up to `MAX_REPLANS`; after that the prompt goes whole (`resend`).
    async fn replan(&mut self, r: Retry) -> Result<(), GenError> {
        let named = if r.submit.base_session_id != 0 { r.submit.base_session_id } else { r.submit.session_id };
        let old = self.session_id;
        self.app.sessions.lock().unwrap().forget_lost(named, old);
        let (plan, planned) = plan_owned(&self.app, self.prompt.clone(), ablit_slot(r.submit.flags), Vec::new()).await.map_err(|e| GenError::server(e.2))?;
        let version = self.app.engine.info().map_or(crate::protocol::VERSION, |i| i.version);
        let prefix = plan.prefix_mode(version, false);
        let describe = plan.describe(self.prompt.text.len());
        let (from, state, ids) = if prefix || plan.from == Cut::START {
            (plan.from, plan.state, plan.suffix)
        } else {
            let (app, prompt) = (self.app.clone(), self.prompt.clone());
            let ids = tokio::task::spawn_blocking(move || app.tok.encode_checked_parallel(&prompt.text, &prompt.ranges, app.cfg.tokenize_threads))
                .await
                .map_err(|e| GenError::server(e.to_string()))?;
            (Cut::START, Resume::start(), ids)
        };
        let n_prompt = from.ids as usize + ids.len();
        let Some(max_new) = reply_room(r.ctx, n_prompt, r.max_tokens) else {
            return Err(GenError::server(format!("the prompt is {n_prompt} tokens; the context window is {}", r.ctx))); // `planned` gives the session up
        };
        let template = Submit {
            session_id: plan.session_id,
            base_session_id: plan.base_session_id,
            prefix_hint: plan.from.ids,
            max_new_tokens: max_new,
            prompt: Vec::new(),
            prefix: None,
            ..r.submit
        };
        let meta = ReqMeta { prompt_tokens: n_prompt as u32, ..r.meta };
        let submit = Submit { prompt: ids.clone(), prefix: prefix.then_some((plan.epoch, from.ids)), ..template.clone() };
        let (req_id, rx) = self.app.engine.submit(submit, meta.clone()).map_err(GenError::server)?;
        planned.sent();
        eprintln!("req {} session {old}: the engine does not hold session {named}; planned again: {describe}; sent as req {req_id}", self.req_id);
        if let Some(rp) = self.repair.as_mut() {
            rp.submit.session_id = plan.session_id;
            rp.submit.base_session_id = plan.base_session_id;
            rp.submit.prefix_hint = plan.from.ids;
        }
        self.retry = prefix.then(|| Retry { submit: template, meta, ctx: r.ctx, max_tokens: r.max_tokens });
        self.session_id = plan.session_id;
        self.req_id = req_id;
        self.rx = rx;
        self.from = from;
        self.state = state;
        self.n_prompt = n_prompt;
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
            if let Some(q) = r.logprobs.as_mut() {
                q.truncate(r.ids.len());
                q.push_back(None); // the `</think>` written in here
            }
            r.ids.push(te);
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
        let mut pulls: Option<Arc<dyn crate::engine::PixelSource>> = None;
        let mut follow_lease: Option<Arc<crate::lease::Lease>> = None; // protocol 9: the follow-up's lease, admitted once its SUBMIT is sent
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
                    let (app, prompt) = (self.app.clone(), self.prompt.clone());
                    let w = tokio::task::spawn_blocking(move || app.tok.encode_checked_parallel(&prompt.text, &prompt.ranges, app.cfg.tokenize_threads))
                        .await
                        .map_err(|e| e.to_string())?;
                    whole_prompt = Some(w.clone());
                    w
                };
                if with_images {
                    match self.repair_images.take().ok_or("the request's images are no longer held")? {
                        RepairImages::Pulled { part, source } => {
                            // the engine must still pull: one of version 7 would close the connection at the flag
                            if self.app.engine.caps().is_none() {
                                return Err("the engine no longer pulls images; the follow-up does not go".into());
                            }
                            submit.images = Some(part);
                            // protocol 9: the follow-up is a request of its own and runs under its own lease, of the first's final size: the
                            // one that has held the kept images since the first read's end, else a new one; its pixel calls
                            // name it, and its own read's end lets the images go
                            if let (true, Some((f, e, w))) = (self.app.engine.speaks_lease(), self.lease_final) {
                                let l = crate::lease::Lease::open(&self.app.engine, f).await?;
                                l.finalize(f, e, w).await?;
                                submit.req_id = l.req_id;
                                follow_lease = Some(l.clone());
                                source.follow_up_runs_under(l);
                            }
                            pulls = Some(source as Arc<dyn crate::engine::PixelSource>);
                        }
                        RepairImages::Whole { records, starts, rows, hashes } => {
                            submit.images = Some(whole_part_again(&self.app, &records, &starts, &rows, &hashes).await?);
                        }
                    }
                }
                submit.prefix = None;
                submit.prefix_hint = (prompt.len() + self.held.len() - 1) as u32;
                let mut ids = prompt;
                ids.extend_from_slice(&self.held);
                ids
            }
        };
        let n_total = submit.prefix.map_or(0, |(_, n)| n as usize) + ids.len();
        submit.max_new_tokens = reply_room(ctx, n_total, left).ok_or(NO_ROOM)?;
        submit.prompt = ids;
        submit.base_session_id = 0; // the session's own entry, never a fork's base
        submit.top_p = 1.0;
        if submit.flags & FLAG_SEED != 0 {
            submit.seed = submit.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        }
        let meta = ReqMeta { prompt_tokens: n_total as u32, ..meta };
        let (req_id, rx) = self.app.engine.submit_with(submit, meta, pulls)?;
        if let Some(l) = &follow_lease {
            l.admitted();
        }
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

    /// The reply starts in the reasoning (`Prepared::reasoning_first`: recipe's parsing stage on the recipe routes).
    fn parser_was_thinking(&self) -> bool {
        self.reasoning_first
    }
}

/// Loop Repair: how many ids the engine may have sent past the reasoning the client got (before the guard's cancel took) for the
/// follow-up to still start right after that reasoning. The engine restarts a held conversation exactly within the last 128 positions
/// anything wrote (docs/engine.md, "Exact reuse": q - 128 >= w - 256), and the drafts and a step queued ahead write past the history's
/// end; further back it would compute again from a snapshot, or from 0.
const RESUME_SLACK: usize = 64;

/// Where a reply's parser starts: in the reasoning when the reply starts there (`Prepared::reasoning_first`: recipe's stage, a new
/// thinking turn or a continued reasoning, whatever its text ends with), else in the answer (chat mode, a continued answer, a
/// reasoning closed with `close_reasoning`).
fn parser_start(reasoning_first: bool) -> ThinkingMode {
    if reasoning_first { ThinkingMode::Thinking } else { ThinkingMode::Chat }
}

impl Gen {
    /// The front ends the reply (recipe's side failed: an unreadable call, a reply it could not read) before the generation is dropped.
    pub(crate) fn front_ends(&mut self, why: &'static str) {
        self.ender.get_or_insert((Ender::Front, why));
    }
    /// The route reads the reply itself (recipe): the engine's end is held until the route knows whether it ended the reply (finish_end).
    pub(crate) fn hold_done_end(&mut self) {
        self.hold_end = true;
    }
    /// The route's verdict is in: the engine's end, if one came, is recorded now, named by whoever ended the reply (front_ends first).
    pub(crate) fn finish_end(&mut self) {
        self.hold_end = false;
        if let Some(r) = self.held_done.take() {
            self.record_done(r);
        }
    }
}

impl Drop for Gen {
    fn drop(&mut self) {
        if let Some(r) = self.held_done.take() {
            // the engine's end was held for a route's verdict and the route never gave it (the client left and the handler was dropped):
            // the reply was whole on the engine's side, so the client ended it unless the front had already
            let (who, why) = self.ender.unwrap_or((Ender::Client, "it went away before the front had read the whole reply"));
            self.record_end(who, why, Some(r));
        }
        if !self.done {
            // The client went away mid-request: the session stays as it was. If the engine cut its history meanwhile, the
            // conversation's next request is answered `PrefixGone` and goes whole.
            // whoever had already cut the reply short (a stop string, the loop guard, the front on recipe's error) ended it; else the client
            let (who, why) = self.ender.unwrap_or((Ender::Client, "it went away before the end; the front cancels the engine's run"));
            self.record_end(who, why, None);
            self.app.engine.cancel(self.req_id);
            self.give_up();
        }
    }
}

/// How the error of a prompt past the window begins, Anthropic's wording: clients that compact a conversation (Claude Code) match it,
/// and /v1/responses gives it OpenAI's code (recipe_routes.rs `responses_code`).
const TOO_LONG: &str = "prompt is too long:";

async fn start(app: &Arc<App>, p: &Prepared, pass: Pass) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    if !p.images.is_empty() {
        return start_images(app, p, pass, info).await;
    }
    let ablit_slot_id = p.ablit.unwrap_or(0);
    {
        let mut t = app.sessions.lock().unwrap();
        t.keep_for(info.keep_positions, info.max_context);
        t.set_image_bytes(app.image_mem.image_bytes());
    }
    let (plan, planned) = plan_owned(app, p.prompt.clone(), ablit_slot_id, Vec::new()).await?;
    let lock_held = plan.lock_held;
    let ctx = info.max_context as usize;
    let describe = plan.describe(p.prompt.text.len());
    let (session_id, base_session_id, epoch, hint) = (plan.session_id, plan.base_session_id, plan.epoch, plan.from.ids);
    // A request that continues an entry the engine holds carries only the text after it; any other carries its whole prompt.
    let prefix = plan.prefix_mode(info.version, false);
    let (from, state, ids) = if prefix || plan.from == Cut::START { (plan.from, plan.state, plan.suffix) } else { (Cut::START, Resume::start(), whole_ids(app, &p.prompt).await?) };
    let n_prompt = from.ids as usize + ids.len();
    let Some(max_new) = reply_room(ctx, n_prompt, p.max_tokens) else {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "invalid_request_error".into(),
            format!("{TOO_LONG} {n_prompt} tokens > {ctx} maximum"),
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
            | if p.logprobs.is_some() { FLAG_LOGPROBS } else { 0 }
            | ablit_flags(ablit_slot_id),
        n_top_logprobs: p.logprobs.unwrap_or(0),
        prefix_hint: hint,
        stop_ids: stop_ids.clone(),
        prompt: Vec::new(),
        images: None,
        prefix: None,
    };
    let meta = ReqMeta { key_label: p.key_label.clone(), ablit: ablit_slot_id != 0, prompt_tokens: n_prompt as u32, endpoint: ENDPOINT, priority: PRIORITY };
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
        _rows: None,
        req_id,
        session_id,
        prompt: p.prompt.clone(),
        reasoning_first: p.reasoning_first,
        images: Vec::new(),
        from,
        state,
        suffix: ids,
        n_prompt,
        expects_tail: info.version >= crate::protocol::VERSION_PREFIX,
        retry,
        replans: 0,
        rx,
        first: None,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser: StreamParser::with_tools(parser_start(p.reasoning_first), p.tools),
        repair,
        stops: p.stops.clone(),
        repairing: false,
        repaired: false,
        completion_before: 0,
        cached_before: None,
        held: Vec::new(),
        repair_images: None,
        lease_final: None,
        lock_held,
        ender: None,
        hold_end: false,
        held_done: None,
        ended: false,
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        stop_seq: None,
        cut_by_limit: false,
        past_reasoning: false,
        in_calls: false,
        parse_calls: p.tools,
        done: false,
        t0: Instant::now(),
        first_token: None,
        raw: p.raw.then(|| RawOut::new(p.logprobs.is_some())),
    })
}

/// The whole prompt's ids, tokenised outside the table's lock.
async fn whole_ids(app: &Arc<App>, prompt: &Rendered) -> Result<Vec<u32>, ApiError> {
    let (app, prompt) = (app.clone(), prompt.clone());
    tokio::task::spawn_blocking(move || app.tok.encode_checked_parallel(&prompt.text, &prompt.ranges, app.cfg.tokenize_threads))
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
    // an engine of protocol version 8 that said its CAPS pulls the images, up to its CAPS and DeepSeek's 600; any other gets them
    // whole, under the whole frame's limits (100 images, --max-image-rows, the frame stage). The route checked the same before the
    // request's stream opened; checked again here, as the engine may have changed since.
    let caps = pull_caps(app, &info);
    if let Some(e) = too_many_images(app, p.images.len()) {
        return Err(bad(e));
    }
    // the request's inline records counted (no budget in the front-end: the memory lend; on protocol 9 the lease holds them); the
    // first while it is full; its URL images reserve nothing here: each URL call takes its room just before it is sent
    // (vision::plan_images); text never waits here, and nothing is refused
    if let Some(h) = &p.image_held {
        h.admit(crate::vision::admission_bytes(&p.images)).await;
    }
    // a whole request holds its share of the rows in flight on those paths (--max-image-rows-in-flight) from here to its end: the most
    // its images can take until the worker has said what they do take. Over the bound it waits for room, first come first served,
    // never refused; a client that leaves drops this wait with its request (server_cancel_test, recipe_routes.rs `stream`).
    let rows_held = if caps.is_none() {
        let rows = crate::vision::rows_estimate(p.images.len(), app.cfg.max_image_rows);
        Some(match app.image_rows.try_reserve(rows) {
            Some(h) => h,
            None => {
                eprintln!("a whole image request ({} images and video frames, up to {rows} rows) waits for room: {} of {} rows in flight (--max-image-rows-in-flight)", p.images.len(), app.image_rows.in_flight(), app.image_rows.max());
                app.image_rows.reserve(rows).await
            }
        })
    } else {
        None
    };
    let answer = |e: String| {
        if crate::vision::is_too_large(&e) {
            ApiError(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error".into(), e)
        } else if crate::vision::is_request_error(&e) {
            bad(e)
        } else {
            ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), e)
        }
    };
    let mut source: Option<Arc<crate::vision::PulledImages>> = None;
    // protocol 9: the request's memory lease (staged when its body's scan found image parts; opened here otherwise, from its records)
    let lease = match (&caps, app.engine.speaks_lease() && pixels) {
        (Some(_), true) => match &p.lease {
            Some(l) => Some(l.clone()),
            None => Some(crate::lease::Lease::open(&app.engine, p.images.iter().map(crate::vision::record_bytes).sum::<usize>() as u64).await.map_err(answer)?),
        },
        _ => None,
    };
    let enc = if let Some(caps) = caps {
        // PLAN of every image over the workers (the files checked, DeepSeek's limits, the engine's rows); the pixels come as it pulls them
        let t0 = Instant::now();
        let planned = crate::vision::plan_images_under(&app.workers, &p.images, PLAN_CALL_TIMEOUT, caps.max_image_rows, p.image_held.as_ref(), lease.as_ref())
            .await
            .map_err(answer)?;
        let mut enc = crate::vision::pull_part(&planned, app.engine.speaks_keys());
        enc.ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut src = crate::vision::PulledImages::new(app.workers.clone(), p.images.clone(), planned, PIXELS_CALL_TIMEOUT).with_memory(app.image_mem.clone());
        if let Some(l) = &lease {
            src = src.with_lease(l.clone());
        }
        source = Some(Arc::new(src));
        enc
    } else if pixels {
        crate::vision::encode_pixels_counted(&addr, &p.images, image_timeout, app.cfg.max_image_rows, usize::MAX, p.image_held.as_ref())
            .await
            .map_err(answer)?
    } else {
        crate::vision::encode(&addr, &p.images, image_timeout, app.cfg.max_image_rows).await.map_err(answer)?
    };
    let (text, ats) = crate::vision::expand_text(&p.prompt, &enc.rows).map_err(bad)?;
    let keys: Vec<ImageKey> = (0..ats.len()).map(|i| ImageKey { at: ats[i], rows: enc.rows[i], hash: enc.hashes[i] }).collect();
    let ablit_slot_id = p.ablit.unwrap_or(0);
    {
        let mut t = app.sessions.lock().unwrap();
        t.keep_for(info.keep_positions, info.max_context);
        t.set_image_bytes(app.image_mem.image_bytes());
    }
    let (plan, planned) = plan_owned(app, text.clone(), ablit_slot_id, keys.clone()).await?;
    let (n_images, n_rows, encoder_ms) = (enc.rows.len(), enc.rows.iter().sum::<u32>(), enc.ms);
    // a whole request holds the rows its images do take from here, no longer the most they could
    if let Some(r) = &rows_held {
        r.shrink_to(n_rows as usize);
    }
    // what the request holds from here: the container's rows, or the pixel part (a pulled request's images are counted by their plan)
    if let Some(held) = &p.image_held {
        if !enc.pixels {
            held.set_bytes(n_rows as usize * crate::vision::IMAGE_ROW_BYTES);
        } else if !enc.pull {
            held.set_bytes(enc.data.len());
        }
    }
    {
        // the table's cap sees the pixels now held
        app.sessions.lock().unwrap().set_image_bytes(app.image_mem.image_bytes());
    }
    let ctx = info.max_context as usize;
    let describe = plan.describe(text.text.len());
    let (session_id, base_session_id, hint, plan_lock) = (plan.session_id, plan.base_session_id, plan.from.ids, plan.lock_held);
    // The image spans are positions in the whole prompt, so a request with images carries its whole prompt.
    let ids = if plan.from == Cut::START { plan.suffix } else { whole_ids(app, &text).await? };
    let Some(max_new) = reply_room(ctx, ids.len(), p.max_tokens) else {
        return Err(bad(format!("{TOO_LONG} {} tokens > {ctx} maximum (with its images)", ids.len())));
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
            | if enc.pull { crate::protocol::FLAG_PIXELS_PULL } else { 0 }
            | if enc.keys { crate::protocol::FLAG_IMAGE_KEYS } else { 0 }
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if p.logprobs.is_some() { FLAG_LOGPROBS } else { 0 }
            | ablit_flags(ablit_slot_id),
        n_top_logprobs: p.logprobs.unwrap_or(0),
        prefix_hint: hint,
        stop_ids: stop_ids.clone(),
        prompt: Vec::new(),
        images: None,
        prefix: None,
    };
    let meta = ReqMeta { key_label: p.key_label.clone(), ablit: ablit_slot_id != 0, prompt_tokens: ids.len() as u32, endpoint: ENDPOINT, priority: PRIORITY };
    let repair = Some(Retry { submit: template.clone(), meta: meta.clone(), ctx, max_tokens: p.max_tokens });
    let start = parser_start(p.reasoning_first);
    // Loop Repair: a reply that starts in its reasoning keeps what its follow-up (which carries its images) needs, until the reasoning
    // ends: a pulled request's small part and its images, or a whole request's records (read again if a follow-up goes)
    let keep = app.repair.on() && start == ThinkingMode::Thinking;
    let whole = (keep && source.is_none())
        .then(|| RepairImages::Whole { records: p.images.clone(), starts: starts.clone(), rows: enc.rows.clone(), hashes: enc.hashes.clone() });
    let payload = crate::vision::payload(&starts, enc); // the encoder's buffer itself, not a copy
    let repair_images = match &source {
        Some(src) if keep => Some(RepairImages::Pulled { part: payload.clone(), source: src.clone() }),
        _ => whole,
    };
    let mut submit = Submit { prompt: ids.clone(), images: Some(payload), ..template };
    let mut lease_final = None;
    if let (Some(l), Some(src)) = (&lease, &source) {
        // the final size right before the SUBMIT, which carries the lease's id: F its records, its URL images'
        // bytes and two pixel answers on their way; E the engine's pull window; W the largest pixel call (one a request on each worker)
        let planned = src.planned_sizes();
        let f = p.images.iter().map(crate::vision::record_bytes).sum::<usize>() as u64 + planned.0 + 2 * crate::charge::OUT;
        let e = caps.map_or(0, |c| c.pull_window_bytes);
        l.finalize(f, e, planned.1).await.map_err(answer)?;
        lease_final = Some((f, e, planned.1));
        submit.req_id = l.req_id;
    }
    let pulls = source.map(|s| s as Arc<dyn crate::engine::PixelSource>);
    let (req_id, rx) = match app.engine.submit_with(submit, meta, pulls) {
        Ok(x) => {
            planned.sent();
            if let Some(l) = &lease {
                l.admitted(); // from here the engine ends the lease at the request's end
            }
            x
        }
        Err(e) => return Err(ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), e)), // `planned` gives the session up
    };
    eprintln!("req {req_id} images: {n_images} ({n_rows} rows), {} {encoder_ms:.0} ms; plan: {describe}", if caps.is_some() { "pulled; planned in" } else { "encoder" });
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        _rows: rows_held,
        req_id,
        session_id,
        prompt: text,
        reasoning_first: p.reasoning_first,
        images: keys,
        from: Cut::START,
        state: Resume::start(),
        n_prompt: ids.len(),
        suffix: ids,
        expects_tail: info.version >= crate::protocol::VERSION_PREFIX,
        retry: None,
        replans: 0,
        rx,
        first: None,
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
        lease_final,
        lock_held: plan_lock,
        ender: None,
        hold_end: false,
        held_done: None,
        ended: false,
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        stop_seq: None,
        cut_by_limit: false,
        past_reasoning: false,
        in_calls: false,
        parse_calls: p.tools,
        done: false,
        t0: Instant::now(),
        first_token: None,
        raw: p.raw.then(|| RawOut::new(p.logprobs.is_some())),
    })
}


/// The request's record, with --dump-dir.
fn dump(app: &App, req: &Value, p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        // the prompt as recipe rendered it and its special ranges; the ids the request carried (with a prefix, the text after the engine's
        // own `prefix_ids` ids, which stand for `sent`'s first `prefix_bytes` bytes); `sent` is the prompt they spell (a request with images:
        // its placeholders expanded, one per row)
        let ranges = |r: &Rendered| -> Vec<[usize; 2]> { r.ranges.iter().map(|x| [x.start, x.end]).collect() };
        let rec = json!({"request": req, "prompt": p.prompt.text, "special_ranges": ranges(&p.prompt), "ids": gen.suffix, "prefix_ids": gen.from.ids,
            "sent": {"prompt": gen.prompt.text, "special_ranges": ranges(&gen.prompt), "prefix_bytes": gen.from.bytes},
            "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}


#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Loop Repair's follow-up sent whole after the engine lost the conversation (`PrefixGone`) that has no room in the window
    /// or no max_tokens left ends the reply at its length, as the first follow-up's refusal does; any other failure of the
    /// re-send is the protocol's error, never a stop with reasoning and an empty answer. This test pins the shared decision (`repair_not_sent`) only, not its use at the PrefixGone branch: no
    /// end-to-end mock path reaches that branch's failure (it needs the whole prompt tokenised again to be longer than the ids the
    /// request continued plus its suffix, the session table cuts only at template-token boundaries while the mock's ids are the
    /// text's own encoding, and no ids come with a PrefixGone, so max_tokens left cannot differ). The first follow-up's use of the same
    /// decision is covered end to end by server_repair_test's `a_loop_at_the_end_of_max_tokens_never_goes_over_it` (no max_tokens
    /// left: length) and `a_reasoning_loop_that_fills_the_window_ends_at_its_length` (no room: length).
    #[test]
    fn a_follow_up_that_cannot_go_whole_ends_at_its_length_or_as_an_error() {
        // the PrefixGone re-send: every wrong answer listed
        let mut wrong = Vec::new();
        for (e, name) in [(NO_ROOM, "NO_ROOM"), (NO_BUDGET, "NO_BUDGET")] {
            match repair_not_sent(e, true) {
                Ok(Finish::Length) => {}
                other => wrong.push(format!("{name} gave {:?}, not Length", other.map_err(|e| e.msg))),
            }
        }
        match repair_not_sent("engine not connected", true) {
            Err(e) if (e.status, e.kind, e.msg.as_str()) == (StatusCode::INTERNAL_SERVER_ERROR, "server_error", "engine not connected") => {}
            other => wrong.push(format!("another error gave {:?}, not an error", other.map_err(|e| e.msg))),
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        // the first follow-up
        assert_eq!(repair_not_sent(NO_ROOM, false).ok(), Some(Finish::Length));
        assert_eq!(repair_not_sent(NO_BUDGET, false).ok(), Some(Finish::Length));
        assert_eq!(repair_not_sent("engine not connected", false).ok(), Some(Finish::Stop));
    }

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            ablit_alias: true,
            ablit_aliases: Vec::new(),
            dashboard_hosts: vec!["localhost".into(), "127.0.0.1".into()],
            api_key: None,
            max_tokens_cap: 32768,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 1.0,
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
            body_idle: Duration::from_secs(BODY_IDLE_S),
            body_min_rate: BODY_MIN_KIB_S << 10,
            max_image_rows_in_flight: crate::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
            fan_tool: None,
            front_table_mib: DEFAULT_FRONT_TABLE_MIB,
            front_mib: DEFAULT_FRONT_MIB,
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
    }

    #[test]
    fn the_table_bound_follows_the_one_memory_cap() {
        // the memory lend: the images are no budget of the front-end (lent per request on protocol 9): the table is the cap over 1.1
        // less the base (840: the sessions' 656)
        assert_eq!(table_mib_from_front(840), 656);
        assert_eq!(table_mib_from_front(0), 0, "no cap, no derived bound");
        assert_eq!(table_mib_from_front(100), 16, "a cap under the base still leaves the sessions 16 MiB");
    }

    /// The --front-mib governor reads the process without the images it holds (counted: lent per request): one user's images in
    /// flight never make it drop another user's sessions.
    #[test]
    fn the_governor_reads_the_sessions_without_the_images() {
        let mib = 1 << 20;
        assert_eq!(sessions_reading(1010 * mib, 450 * mib, 840 * mib, 0), (560 * mib, 840 * mib), "560 of 840: under");
        assert_eq!(sessions_reading(900 * mib, 0, 840 * mib, 0), (900 * mib, 840 * mib), "no images: the sessions alone over 840");
    }

    /// A request's Prepared as the image limits read it: `images` image records (a text request: none).
    pub(crate) fn prepared(images: usize) -> Prepared {
        Prepared {
            prompt: Rendered::default(),
            mode: ThinkingMode::Chat,
            tools: false,
            stream: false,
            include_usage: false,
            max_tokens: 1,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            logprobs: None,
            seed: None,
            stops: Vec::new(),
            stop_ids: Vec::new(),
            ignore_eos: false,
            images: Arc::new(vec![json!({"type": "image", "url": "data:image/png;base64,AAAA"}); images]),
            image_held: None,
            lease: None,
            model: "m".into(),
            key_label: "api".into(),
            ablit: None,
            raw: true,
            reasoning_first: false,
        }
    }

    /// The image records the chat route renders for a request (chat_prepass, recipe's conversion and rendering), in prompt order.
    pub(crate) fn chat_images(cfg: &ServerConfig, req: &Value) -> Result<Vec<Value>, String> {
        recipe_routes::tests::answer(cfg, req).map(|a| a.images)
    }

    /// The image memory counts what each request holds now and gets every count back at its end (any number of requests: no cap of
    /// requests or rows of its own here; the whole paths' rows in flight wait in `start_images`, tested end to end in
    /// server_pixels_test `whole_requests_wait_for_room_in_the_rows_in_flight` and `a_pulled_request_is_never_refused_for_rows_in_flight`).
    #[test]
    fn the_image_memory_counts_each_request_and_gives_it_back() {
        let mem = crate::vision::ImageMemory::new();
        let mut held = Vec::new();
        for _ in 0..5 {
            let mut p = prepared(600);
            hold_images(&mem, &mut p);
            p.image_held.as_ref().unwrap().set_bytes(64 << 20);
            held.push(p);
        }
        assert_eq!(mem.image_bytes(), 5 * (64 << 20), "each counted for what it holds");
        held[0].image_held.as_ref().unwrap().set_bytes(1 << 20);
        assert_eq!(mem.image_bytes(), 4 * (64 << 20) + (1 << 20), "a request holds what it holds now");
        drop(held);
        assert_eq!(mem.image_bytes(), 0, "every end gives its count back");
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
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 48 << 20, "DeepSeek's 48 MiB (api-docs.deepseek.com/guides/vision); --max-body-mb raises it");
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
        assert_eq!(r(Some(json!("m-ablit"))), ("m-ablit".to_string(), Some(1)));
        assert_eq!(r(Some(json!("m"))), ("m".to_string(), None));
        assert_eq!(r(Some(json!("gpt-4"))), ("m".to_string(), None));
        assert_eq!(r(Some(json!(null))), ("m".to_string(), None));
        assert_eq!(r(None), ("m".to_string(), None));
        assert_eq!(r(Some(json!("M-ablit"))), ("m".to_string(), None), "names are exact");
        let off = ServerConfig { ablit_alias: false, ..cfg() };
        assert_eq!(resolve_model(&off, Some(&json!("m-ablit"))), ("m".to_string(), None));
        let multi = ServerConfig { ablit_aliases: vec!["ablit".into(), "derisked".into()], ..cfg() };
        assert_eq!(resolve_model(&multi, Some(&json!("m"))), ("m".to_string(), None));
        assert_eq!(resolve_model(&multi, Some(&json!("m-ablit"))), ("m-ablit".to_string(), Some(1)));
        assert_eq!(resolve_model(&multi, Some(&json!("m-derisked"))), ("m-derisked".to_string(), Some(2)));
        assert_eq!(ablit_slot(ablit_flags(0)), 0);
        assert_eq!(ablit_slot(ablit_flags(1)), 1);
        assert_eq!(ablit_slot(ablit_flags(2)), 2);
        assert_eq!(ablit_flags(1), FLAG_ABLIT, "slot 1 wire bit unchanged");
        // the chat route's conversion carries it: recipe_routes::tests::chat_model_names_resolve_to_a_weights_path
    }

    /// The default served name still answers the 1017 engine's two names as that engine did; a server with
    /// its own `--model-name` treats them as any other name.
    #[test]
    fn the_1017_names_resolve_as_they_did() {
        let c = ServerConfig { model_name: crate::served::MODEL_NAME.into(), ..cfg() };
        let r = |c: &ServerConfig, m: &str| resolve_model(c, Some(&json!(m)));
        let (new, old) = ("deepseek-v4.1-flash-1214", "deepseek-v4.1-flash-1017");
        assert_eq!(r(&c, new), (new.to_string(), None));
        assert_eq!(r(&c, &format!("{new}-ablit")), (format!("{new}-ablit"), Some(1)));
        assert_eq!(r(&c, old), (old.to_string(), None));
        assert_eq!(r(&c, &format!("{old}-ablit")), (format!("{old}-ablit"), Some(1)));
        assert_eq!(r(&c, "gpt-4"), (new.to_string(), None));
        assert_eq!(resolve_model(&c, None), (new.to_string(), None));
        let off = ServerConfig { ablit_alias: false, ..c.clone() };
        assert_eq!(r(&off, &format!("{old}-ablit")), (new.to_string(), None), "no edit served: it runs plain, as any other name does");
        assert_eq!(r(&off, old), (old.to_string(), None));
        let own = cfg();
        assert_eq!(r(&own, old), ("m".to_string(), None));
        assert_eq!(r(&own, &format!("{old}-ablit")), ("m".to_string(), None));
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

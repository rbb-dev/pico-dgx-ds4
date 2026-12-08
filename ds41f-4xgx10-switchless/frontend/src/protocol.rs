//! Frames of the front-end ↔ rank-0 protocol (docs/protocol.md, engine/common/frontend_protocol.h).
//! An 8-byte header `{u32 size; u16 type; u16 reserved}`, then `size` payload bytes: a fixed
//! little-endian struct followed by arrays.

use tokio::io::{AsyncRead, AsyncReadExt};

pub const VERSION: u32 = 4;
/// The version of a front-end that sends `FLAG_PREFIX` and reads the DONE tail (engine/common/frontend_protocol.h
/// `kVersionPrefix`). The engine speaks first, in `VERSION`; a front-end that says this version is answered by a second HELLO.
pub const VERSION_PREFIX: u32 = 5;
/// The version of a front-end that reads the WAIT frame (`kVersionWait`): everything `VERSION_PREFIX` has, and the engine tells it what
/// a request waits for. The engine answers it with a second HELLO as it answers version 5.
pub const VERSION_WAIT: u32 = 6;
/// The version of a front-end that reads the DONE reasons `Refused`, `TooLong` and `Unavailable` (`kVersionRefuse`): everything
/// `VERSION_WAIT` has. An older connection reads `Error` for each, with the same text.
pub const VERSION_REFUSE: u32 = 7;
/// The text of a `PrefixGone` DONE whose entry the engine does not hold at all (engine/server/prefix.h `gone_text`, `Gone::kNoEntry`).
/// A request that named it may continue another entry; every other `PrefixGone` names an entry the engine still holds, changed.
pub const GONE_NO_ENTRY: &str = "no such conversation at the prompt's window";
pub const DEFAULT_SOCKET: &str = "/tmp/dsgb10-engine.sock";
/// Up to 100 image spans, plus room for a 1M-token prompt and framing.
pub const MAX_FRAME: usize = crate::vision::MAX_IMAGES * crate::vision::MAX_IMAGE_ROWS * crate::vision::IMAGE_DIM * 2 + (8 << 20);

/// A SUBMIT's fields before stop_ids[] (docs/protocol.md).
const SUBMIT_FIXED: usize = 72;
/// With `FLAG_PREFIX`, the block directly after them: u64 epoch, u32 n_prefix, u32 0.
const SUBMIT_PREFIX: usize = 16;
/// The block after a DONE's 56 bytes on a connection of `VERSION_PREFIX`: u64 epoch, u32 n_hist, u32 0.
const DONE_TAIL: usize = 16;

pub const T_HELLO: u16 = 0x01;
pub const T_SUBMIT: u16 = 0x02;
pub const T_CANCEL: u16 = 0x03;
pub const T_RELEASE: u16 = 0x04;
pub const T_STATS_REQ: u16 = 0x05;
pub const T_CONFIG: u16 = 0x06;
pub const T_HELLO_ENGINE: u16 = 0x81;
pub const T_TOKENS: u16 = 0x82;
pub const T_DONE: u16 = 0x83;
pub const T_PROGRESS: u16 = 0x84;
pub const T_STATS: u16 = 0x85;
pub const T_WAIT: u16 = 0x86;

/// What a request waits for (`fe::WaitKind`): the WAIT frame's `kind`. 0: the wait is over.
pub const WAIT_NONE: u32 = 0;
pub const WAIT_WINDOW: u32 = 1;
pub const WAIT_POOL: u32 = 2;
pub const WAIT_SLOT: u32 = 3;
pub const WAIT_PARKED: u32 = 4;

/// The kind's word, as the requests API and the page say it
pub fn wait_kind_name(kind: u32) -> &'static str {
    match kind {
        WAIT_WINDOW => "window",
        WAIT_POOL => "pool",
        WAIT_SLOT => "slot",
        WAIT_PARKED => "parked",
        _ => "none",
    }
}

pub const FLAG_SEED: u32 = 1;
pub const FLAG_KEEP: u32 = 2;
pub const FLAG_LOGPROBS: u32 = 4;
/// vision: the image part (vision::payload) follows prompt[]
pub const FLAG_IMAGES: u32 = 8;
/// vision: the image part follows prompt[] as pixels (vision::encode_pixels), not rows; never with FLAG_IMAGES (the engine closes the
/// connection on a frame that has both)
pub const FLAG_PIXELS: u32 = 32;
/// the ablated weights path: the request runs with the ablation direction applied
pub const FLAG_ABLIT: u32 = 16;
/// The request carries only the suffix of its prompt (`Submit::prefix` names the rest); only on a connection of `VERSION_PREFIX`.
/// Set by the encoder from `Submit::prefix`, never by a caller.
pub const FLAG_PREFIX: u32 = 64;

pub const TOK_LOGPROBS: u32 = 1;
pub const TOK_TOP: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoneReason {
    Stop = 0,
    Length = 1,
    Cancelled = 2,
    Context = 3,
    Error = 4,
    /// a frame larger than the engine reads (--frame-stage-mib): skipped, not read; the error text names the limit
    TooLarge = 5,
    /// a `FLAG_PREFIX` request whose prompt the engine could not build (no such entry, another epoch, ids it no longer holds): nothing
    /// was done and there is no tail; the front-end sends the whole prompt
    PrefixGone = 6,
    /// the engine will never run the request as sent (a value out of range, an image it cannot take): nothing was done and there is
    /// no tail; the client must change it (connections of `VERSION_REFUSE`)
    Refused = 7,
    /// the prompt is past what the engine can ever hold, its context or its memory: nothing was done and there is no tail; the client
    /// must shorten it (connections of `VERSION_REFUSE`)
    TooLong = 8,
    /// the engine cannot run it now (it stopped before the request sent a token, or a longer window's memory could not be made):
    /// nothing the client sees was done and there is no tail; the same request may run later (connections of `VERSION_REFUSE`). A
    /// request the engine's stop ends after it sent tokens ends `Cancelled`, with its tail.
    Unavailable = 9,
}

impl DoneReason {
    /// The request ran on the engine (it may have been cut short); false for an end before it ran or a failure: its DONE has no tail,
    /// and its times are no request's
    pub fn ran(self) -> bool {
        !matches!(self, DoneReason::Error | DoneReason::TooLarge | DoneReason::PrefixGone | DoneReason::Refused | DoneReason::TooLong | DoneReason::Unavailable)
    }

    pub fn from_u32(v: u32) -> DoneReason {
        match v {
            0 => DoneReason::Stop,
            1 => DoneReason::Length,
            2 => DoneReason::Cancelled,
            3 => DoneReason::Context,
            5 => DoneReason::TooLarge,
            6 => DoneReason::PrefixGone,
            7 => DoneReason::Refused,
            8 => DoneReason::TooLong,
            9 => DoneReason::Unavailable,
            _ => DoneReason::Error,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Submit {
    pub req_id: u64,
    pub session_id: u64,
    pub base_session_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub max_new_tokens: u32,
    pub flags: u32,
    pub n_top_logprobs: u32,
    pub prefix_hint: u32,
    pub stop_ids: Vec<u32>,
    /// the whole prompt's ids, or with `prefix` its suffix's
    pub prompt: Vec<u32>,
    /// vision: the image part after prompt[] (with FLAG_IMAGES or FLAG_PIXELS); None for text
    pub images: Option<Vec<u8>>,
    /// The request continues an entry the engine holds: (epoch the last DONE taught, ids of that entry's history before `prompt`).
    pub prefix: Option<(u64, u32)>,
}

impl Submit {
    /// The image part's spans, (start, rows, hash) each, checked against the prompt: every span lies
    /// within it, on image placeholders, in order and without overlap. Empty for a text request.
    pub fn image_spans(&self) -> Result<Vec<(u32, u32, u64)>, String> {
        let Some(part) = &self.images else { return Ok(Vec::new()) };
        let n = u32::from_le_bytes(part.get(..4).ok_or("image part too short")?.try_into().unwrap()) as usize;
        let table = part.get(4..4 + 16 * n).ok_or("image part too short")?;
        let mut spans = Vec::with_capacity(n);
        let mut end = 0usize;
        for t in table.chunks_exact(16) {
            let start = u32::from_le_bytes(t[..4].try_into().unwrap());
            let rows = u32::from_le_bytes(t[4..8].try_into().unwrap());
            let hash = u64::from_le_bytes(t[8..].try_into().unwrap());
            let (a, b) = (start as usize, start as usize + rows as usize);
            if a < end || b > self.prompt.len() || self.prompt[a..b].iter().any(|&id| id != crate::vision::IMAGE_TOKEN_ID) {
                return Err(format!("image span {start}+{rows} is not on image placeholders of the prompt"));
            }
            end = b;
            spans.push((start, rows, hash));
        }
        Ok(spans)
    }
}

impl Submit {
    /// A pixel part's grids (n_h, n_w patches) per image, as the engine reads them (engine/server/pixels.h): each with the span's
    /// rows it makes and the engine's limits checked. Empty without FLAG_PIXELS.
    pub fn pixel_grids(&self) -> Result<Vec<(u16, u16)>, String> {
        let Some(part) = self.images.as_ref().filter(|_| self.flags & FLAG_PIXELS != 0) else { return Ok(Vec::new()) };
        let n = u32::from_le_bytes(part[..4].try_into().unwrap()) as usize;
        let spans = self.image_spans()?;
        let mut out = Vec::with_capacity(n);
        for (i, &(_, rows, _)) in spans.iter().enumerate() {
            let at = 4 + 16 * n + 4 * i;
            let (h, w) = (u16::from_le_bytes(part[at..at + 2].try_into().unwrap()), u16::from_le_bytes(part[at + 2..at + 4].try_into().unwrap()));
            if h < 1 || w < 1 || h as usize * w as usize > crate::vision::MAX_PATCHES {
                return Err(format!("image {i}: a grid of {h} x {w} patches"));
            }
            let made = crate::vision::rows_of_grid(h as u64, w as u64);
            if made != rows as u64 || made as usize > crate::vision::MAX_PIXEL_ROWS {
                return Err(format!("image {i}: a grid of {h} x {w} patches makes {made} rows, its span has {rows}"));
            }
            out.push((h, w));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HelloEngine {
    pub version: u32,
    pub max_context: u32,
    pub vocab_size: u32,
    pub eos_id: u32,
    pub max_sessions: u32,
    /// positions of conversation the engine can keep (its pool and disk tier): the session table keeps as much
    pub keep_positions: u64,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tokens {
    pub req_id: u64,
    pub ids: Vec<u32>,
    pub logprobs: Option<Vec<f32>>,
    /// n_top (id, logprob) pairs per token
    pub top: Option<Vec<(u32, f32)>>,
}

/// What a DONE of a request that ran says of the entry: the epoch a request that continues it must name, and how many ids its
/// history holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoneTail {
    pub epoch: u64,
    pub n_hist: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub req_id: u64,
    pub reason: DoneReason,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub queue_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub error: String,
    /// present on a connection of `VERSION_PREFIX` for every request that ran
    pub tail: Option<DoneTail>,
}

/// The fields of a STATS frame, in wire order (docs/protocol.md, "The dashboard's frames"); a frame of another version is refused.
pub const STATS_VERSION: u32 = 2;
pub const STATS_FIELDS: usize = 113;

/// The engine's own counters for the dashboard: the chunk pool and its conversations (rank 0's; every rank's are the same),
/// the disk tier, interleaved prefill. Counters count from the engine's start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// the chunk pool: its numbers (each one slice of every cache array on each rank)
    pub pool_numbers: u64,
    /// of them no conversation names
    pub pool_free: u64,
    /// named by a conversation's caches or bookmarks
    pub pool_held: u64,
    /// of those, named by more than one (shared beginnings)
    pub pool_shared: u64,
    /// kept for the running requests' horizons, not yet held
    pub pool_reserved: u64,
    /// one number's bytes on each rank
    pub number_bytes: u64,
    /// positions of conversation the whole pool holds
    pub pool_positions: u64,
    /// conversations held by a line
    pub conv_on_lines: u64,
    /// idle, their chunks in the pool
    pub conv_in_memory: u64,
    /// in the disk tier
    pub conv_on_disk: u64,
    /// naming at least one shared number
    pub conv_sharing: u64,
    /// sequences the engine decodes at once
    pub lines: u64,
    pub disk_cap_bytes: u64,
    pub disk_used_bytes: u64,
    pub spills_total: u64,
    pub spill_bytes_total: u64,
    pub spills_pending: u64,
    pub restores_total: u64,
    pub restore_bytes_total: u64,
    pub restored_tokens_total: u64,
    pub restore_wait_ns_total: u64,
    pub restore_wait_max_ns: u64,
    /// interleaved prefill: the settings the engine runs now (ConfigFrame), and the long prompts being processed and waiting
    pub il_on: u64,
    pub il_whole_rows: u64,
    pub il_push_rows: u64,
    pub il_gap_ms: u64,
    pub il_share: u64,
    pub il_burst_max_ms: u64,
    pub il_reading: u64,
    pub il_queued: u64,
    /// a conversation unused this many days is dropped (CONFIG keep_days)
    pub keep_days: u64,
    /// whether the conversation may grow past 1,048,576 tokens (CONFIG extend): 0 off, 1 on
    pub extend: u64,
    /// the longest context a request may use now: the start window, or 1,048,576 with extend 0
    pub ctx_limit: u64,
    /// the Sparks (ranks) the engine runs on: each holds the same pool and the same disk tier
    pub ranks: u64,
    /// numbers the running requests' image rows hold (204 rows each; not in `pool_held`)
    pub image_numbers: u64,
    /// the Engram row cache, a borrower of the pool's memory: its slots in bytes (the display reservation's included)
    pub engram_cache_bytes: u64,
    /// groups of the pool its block holds
    pub engram_groups: u64,
    /// the size in MiB a change not yet landed goes to; 0: none
    pub engram_pending_mib: u64,
    /// rows looked up in the cache since the engine's start, and found
    pub engram_lookups: u64,
    pub engram_hits: u64,
    /// changes of its size that landed, and that failed (the cache stayed at its old size)
    pub engram_lend_ok_total: u64,
    pub engram_lend_failed_total: u64,
    /// groups a borrower gave back that the pool could not yet make into numbers
    pub lent_owed_groups: u64,
    /// % of its block's resident bytes in huge pages at the last change's end
    pub engram_huge_pct: u64,
    /// rows the cache dropped to make room, since the engine's start
    pub engram_evictions: u64,
    /// numbers the store was sized to at the engine's start (a whole number of groups of 64)
    pub store_numbers: u64,
    /// the smallest of the four ranks' MemAvailable at the engine's last watch reading, bytes (0: none yet)
    pub mem_avail_min_bytes: u64,
    /// new lows under the memory --pool-free-gib leaves to the host, reported since its start
    pub mem_avail_low_count: u64,
    /// the engine's token ids held in memory now, bytes; the rest are in its ids files
    pub ids_host_bytes: u64,
    /// conversations whose ids are in an ids file now
    pub ids_file_sessions: u64,
    /// each rank's MemAvailable at the engine's last watch reading, bytes, rank order (0: none yet)
    pub mem_avail_bytes: [u64; 4],
    /// the groups each of the pool's tenants holds, ids 0-7 (0 the windows, 1 the Engram cache, 2 not assigned, 3 a work area)
    pub tenant_groups: [u64; 8],
    /// the groups of the models loaded while the engine runs (tenants 8-15), together
    pub tenant_models_groups: u64,
    /// 1 when --kv-split cache is on
    pub kv_split: u64,
    /// conversations with a piece that is a quarter slot
    pub conv_split: u64,
    /// quarter slots in use
    pub quarter_slots: u64,
    /// chunk numbers open as quarter numbers
    pub quarter_numbers: u64,
    /// free numbers that still hold a split piece's bytes (ghosts)
    pub ghost_numbers: u64,
    /// pieces split since the start
    pub split_pieces_total: u64,
    /// pieces a split left whole for want of a quarter number
    pub split_deferred_total: u64,
    /// pieces a join took back from their ghosts (nothing crossed the ring)
    pub revives_total: u64,
    /// join commands that had a piece to bring back
    pub joins_total: u64,
    /// bytes that came from the other three Sparks in joins
    pub join_bytes_total: u64,
    /// time the engine thread spent in joins, ns
    pub join_ns_total: u64,
    /// the longest join command, ns
    pub join_max_ns: u64,
    /// times a window or tenant change answered busy
    pub lend_busy_total: u64,
    /// joins that stopped for want of a number
    pub join_short_total: u64,
    /// the split cache's tiers: the last pass's level (0 none, 1 aging, 2 reclaim), the pressure between the marks in
    /// thousandths, the idle age a conversation needs for a demotion now in seconds, pieces demoted a second over the last 10 s
    pub split_level: u64,
    pub split_pressure_pm: u64,
    pub split_age_now_s: u64,
    pub split_demote_pps: u64,
    /// chunk numbers that hold quarter slots, and conversations given back from them to the SSD since the start
    pub l2_numbers: u64,
    pub l2_dropped_total: u64,
    /// held numbers whose quarter image is on the SSD, and image jobs queued
    pub clean_numbers: u64,
    pub image_pending: u64,
    /// rides of the image commands inside decoding runs
    pub split_rides_total: u64,
    /// pieces a return had to read from the SSD (the others were taken back from their ghosts)
    pub returns_read_total: u64,
    /// takes that waited for an image, and the times a prompt was processed alone while a request waited and images were pending
    pub image_waits_total: u64,
    pub split_reader_waits_total: u64,
    /// copy drafting's learner (rank 0's counts): 1 when the gate learns from its outcomes, proposals made and scored, the first copy
    /// token right, copy rows verified and accepted, the shared first-token chance by match bucket (8-15, 16-31, 32-63, 64 and
    /// longer) in thousandths, and requests that ended with at least 16 proposals scored and the first token right in under half
    pub copy_adapt: u64,
    pub copy_proposals_total: u64,
    pub copy_scored_total: u64,
    pub copy_first_right_total: u64,
    pub copy_rows_verified_total: u64,
    pub copy_rows_accepted_total: u64,
    pub copy_chance_pm: [u64; 4],
    pub copy_failing_requests_total: u64,
    /// the lossy MoE re-route (CONFIG lossy): in force, 1 on, 0 off
    pub lossy: u64,
    /// the lossy MoE re-route asked for; differs from `lossy` while it waits for no request in flight
    pub lossy_want: u64,
    /// a tenant's change that has not landed (the Engram cache's size, a window, the prefill loan): milliseconds since it was first not under
    /// way or landed (0: none wanted), and why (low byte: 1 under way, 2 no room now, 3 refused or failed and asked again after 300 s, 4 answered
    /// busy; next byte: the tenant's id)
    pub change_wait_ms: u64,
    pub change_wait_why: u64,
    /// numbers the pool has moved below a cut for a tenant's change since the engine started
    pub moved_numbers_total: u64,
    /// the held numbers by kind (each number in one; their sum is `pool_held` less any nothing names): on lines of requests in flight, on idle
    /// lines, of stored conversations with an image on the SSD and without, mapped ahead and unwritten, in bookmarks, in image rows, shared
    pub held_running: u64,
    pub held_idle: u64,
    pub held_with_image: u64,
    pub held_without_image: u64,
    pub held_unwritten: u64,
    pub held_bookmarks: u64,
    pub held_image_rows: u64,
    pub held_shared: u64,
}

impl EngineStats {
    fn fields(&self) -> [u64; STATS_FIELDS] {
        [
            self.pool_numbers,
            self.pool_free,
            self.pool_held,
            self.pool_shared,
            self.pool_reserved,
            self.number_bytes,
            self.pool_positions,
            self.conv_on_lines,
            self.conv_in_memory,
            self.conv_on_disk,
            self.conv_sharing,
            self.lines,
            self.disk_cap_bytes,
            self.disk_used_bytes,
            self.spills_total,
            self.spill_bytes_total,
            self.spills_pending,
            self.restores_total,
            self.restore_bytes_total,
            self.restored_tokens_total,
            self.restore_wait_ns_total,
            self.restore_wait_max_ns,
            self.il_on,
            self.il_whole_rows,
            self.il_push_rows,
            self.il_gap_ms,
            self.il_share,
            self.il_burst_max_ms,
            self.il_reading,
            self.il_queued,
            self.keep_days,
            self.extend,
            self.ctx_limit,
            self.ranks,
            self.image_numbers,
            self.engram_cache_bytes,
            self.engram_groups,
            self.engram_pending_mib,
            self.engram_lookups,
            self.engram_hits,
            self.engram_lend_ok_total,
            self.engram_lend_failed_total,
            self.lent_owed_groups,
            self.engram_huge_pct,
            self.engram_evictions,
            self.store_numbers,
            self.mem_avail_min_bytes,
            self.mem_avail_low_count,
            self.ids_host_bytes,
            self.ids_file_sessions,
            self.mem_avail_bytes[0],
            self.mem_avail_bytes[1],
            self.mem_avail_bytes[2],
            self.mem_avail_bytes[3],
            self.tenant_groups[0],
            self.tenant_groups[1],
            self.tenant_groups[2],
            self.tenant_groups[3],
            self.tenant_groups[4],
            self.tenant_groups[5],
            self.tenant_groups[6],
            self.tenant_groups[7],
            self.tenant_models_groups,
            self.kv_split,
            self.conv_split,
            self.quarter_slots,
            self.quarter_numbers,
            self.ghost_numbers,
            self.split_pieces_total,
            self.split_deferred_total,
            self.revives_total,
            self.joins_total,
            self.join_bytes_total,
            self.join_ns_total,
            self.join_max_ns,
            self.lend_busy_total,
            self.join_short_total,
            self.split_level,
            self.split_pressure_pm,
            self.split_age_now_s,
            self.split_demote_pps,
            self.l2_numbers,
            self.l2_dropped_total,
            self.clean_numbers,
            self.image_pending,
            self.split_rides_total,
            self.returns_read_total,
            self.image_waits_total,
            self.split_reader_waits_total,
            self.copy_adapt,
            self.copy_proposals_total,
            self.copy_scored_total,
            self.copy_first_right_total,
            self.copy_rows_verified_total,
            self.copy_rows_accepted_total,
            self.copy_chance_pm[0],
            self.copy_chance_pm[1],
            self.copy_chance_pm[2],
            self.copy_chance_pm[3],
            self.copy_failing_requests_total,
            self.lossy,
            self.lossy_want,
            self.change_wait_ms,
            self.change_wait_why,
            self.moved_numbers_total,
            self.held_running,
            self.held_idle,
            self.held_with_image,
            self.held_without_image,
            self.held_unwritten,
            self.held_bookmarks,
            self.held_image_rows,
            self.held_shared,
        ]
    }

    /// Fields beyond those given are 0; extra ones are ignored.
    fn from_fields(v: &[u64]) -> EngineStats {
        let f = |i: usize| v.get(i).copied().unwrap_or(0);
        EngineStats {
            pool_numbers: f(0),
            pool_free: f(1),
            pool_held: f(2),
            pool_shared: f(3),
            pool_reserved: f(4),
            number_bytes: f(5),
            pool_positions: f(6),
            conv_on_lines: f(7),
            conv_in_memory: f(8),
            conv_on_disk: f(9),
            conv_sharing: f(10),
            lines: f(11),
            disk_cap_bytes: f(12),
            disk_used_bytes: f(13),
            spills_total: f(14),
            spill_bytes_total: f(15),
            spills_pending: f(16),
            restores_total: f(17),
            restore_bytes_total: f(18),
            restored_tokens_total: f(19),
            restore_wait_ns_total: f(20),
            restore_wait_max_ns: f(21),
            il_on: f(22),
            il_whole_rows: f(23),
            il_push_rows: f(24),
            il_gap_ms: f(25),
            il_share: f(26),
            il_burst_max_ms: f(27),
            il_reading: f(28),
            il_queued: f(29),
            keep_days: f(30),
            extend: f(31),
            ctx_limit: f(32),
            ranks: f(33),
            image_numbers: f(34),
            engram_cache_bytes: f(35),
            engram_groups: f(36),
            engram_pending_mib: f(37),
            engram_lookups: f(38),
            engram_hits: f(39),
            engram_lend_ok_total: f(40),
            engram_lend_failed_total: f(41),
            lent_owed_groups: f(42),
            engram_huge_pct: f(43),
            engram_evictions: f(44),
            store_numbers: f(45),
            mem_avail_min_bytes: f(46),
            mem_avail_low_count: f(47),
            ids_host_bytes: f(48),
            ids_file_sessions: f(49),
            mem_avail_bytes: [f(50), f(51), f(52), f(53)],
            tenant_groups: [f(54), f(55), f(56), f(57), f(58), f(59), f(60), f(61)],
            tenant_models_groups: f(62),
            kv_split: f(63),
            conv_split: f(64),
            quarter_slots: f(65),
            quarter_numbers: f(66),
            ghost_numbers: f(67),
            split_pieces_total: f(68),
            split_deferred_total: f(69),
            revives_total: f(70),
            joins_total: f(71),
            join_bytes_total: f(72),
            join_ns_total: f(73),
            join_max_ns: f(74),
            lend_busy_total: f(75),
            join_short_total: f(76),
            split_level: f(77),
            split_pressure_pm: f(78),
            split_age_now_s: f(79),
            split_demote_pps: f(80),
            l2_numbers: f(81),
            l2_dropped_total: f(82),
            clean_numbers: f(83),
            image_pending: f(84),
            split_rides_total: f(85),
            returns_read_total: f(86),
            image_waits_total: f(87),
            split_reader_waits_total: f(88),
            copy_adapt: f(89),
            copy_proposals_total: f(90),
            copy_scored_total: f(91),
            copy_first_right_total: f(92),
            copy_rows_verified_total: f(93),
            copy_rows_accepted_total: f(94),
            copy_chance_pm: [f(95), f(96), f(97), f(98)],
            copy_failing_requests_total: f(99),
            lossy: f(100),
            lossy_want: f(101),
            change_wait_ms: f(102),
            change_wait_why: f(103),
            moved_numbers_total: f(104),
            held_running: f(105),
            held_idle: f(106),
            held_with_image: f(107),
            held_without_image: f(108),
            held_unwritten: f(109),
            held_bookmarks: f(110),
            held_image_rows: f(111),
            held_shared: f(112),
        }
    }
}

/// Interleaved prefill's settings for rank 0 (docs/protocol.md, CONFIG): a field < 0 keeps the engine's value; the engine
/// takes each one in its flag's range and ignores the others; its next STATS shows what it runs.
pub const CONFIG_VERSION: u32 = 3;
pub const CONFIG_FIELDS: u32 = 16;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigFrame {
    pub on: i64,
    pub whole_rows: i64,
    pub push_rows: i64,
    pub gap_ms: i64,
    pub share: i64,
    pub burst_max_ms: i64,
    /// the disk tier's size in GiB (at most the file the engine made at its start; smaller evicts to fit)
    pub ssd_gib: i64,
    /// a conversation unused this many days is dropped
    pub keep_days: i64,
    /// whether a conversation may grow past 1,048,576 tokens: 0 off, 1 on
    pub extend: i64,
    /// the Engram row cache's size in MiB, the display reservation's included (0 off); the engine clamps it to its
    /// --engram-cache-max-mib, applies it at a run boundary and cuts a size the pool cannot lend; an engine that does not
    /// know the field reads only the fields it has and ignores this one
    pub engram_mib: i64,
    /// the lossy MoE re-route (not recommended; faster with several users): 0 off, 1 on; the engine applies it when no request is in
    /// flight. Sent as the 16th field: fields 10 to 14 (the Engram size of each Spark, a fault build's test field) go as -1, kept
    pub lossy: i64,
}

impl Default for ConfigFrame {
    fn default() -> Self {
        ConfigFrame { on: -1, whole_rows: -1, push_rows: -1, gap_ms: -1, share: -1, burst_max_ms: -1, ssd_gib: -1, keep_days: -1, extend: -1, engram_mib: -1, lossy: -1 }
    }
}

impl ConfigFrame {
    fn fields(&self) -> [i64; CONFIG_FIELDS as usize] {
        [self.on, self.whole_rows, self.push_rows, self.gap_ms, self.share, self.burst_max_ms, self.ssd_gib, self.keep_days, self.extend, self.engram_mib,
         -1, -1, -1, -1, -1, self.lossy]
    }
}

/// A decoded frame, either direction.
#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    Hello { version: u32 },
    Submit(Submit),
    Cancel { req_id: u64 },
    Release { session_id: u64 },
    HelloEngine(HelloEngine),
    Tokens(Tokens),
    Done(Done),
    /// Prefill progress of one request: prompt tokens computed so far, of those it has to compute.
    Progress { req_id: u64, computed: u32, total: u32 },
    /// A request waits for memory (`kind`, a `WAIT_*`; the reason in `text`), has waited `seconds`; kind `WAIT_NONE`: it goes on. Only on a
    /// connection of `VERSION_WAIT`.
    Wait { req_id: u64, kind: u32, seconds: u32, text: String },
    /// Front-end to rank 0: send one STATS frame.
    StatsReq,
    /// Front-end to rank 0: interleaved prefill's settings, at once (the dashboard's live settings).
    Config(ConfigFrame),
    Stats(EngineStats),
}

// ------------------------------------------------------------------ encoding

struct W(Vec<u8>);

impl W {
    fn new(ty: u16) -> W {
        let mut v = Vec::with_capacity(64);
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&0u16.to_le_bytes());
        W(v)
    }
    fn u32(&mut self, x: u32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u64(&mut self, x: u64) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn f32(&mut self, x: f32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u32s(&mut self, xs: &[u32]) -> &mut Self {
        self.0.reserve(xs.len() * 4);
        for x in xs {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
        self
    }
    fn finish(mut self) -> Vec<u8> {
        let size = (self.0.len() - 8) as u32;
        self.0[..4].copy_from_slice(&size.to_le_bytes());
        self.0
    }
}

impl Frame {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Frame::Hello { version } => {
                let mut w = W::new(T_HELLO);
                w.u32(*version).u32(0);
                w.finish()
            }
            Frame::Submit(s) => {
                let mut w = W::new(T_SUBMIT);
                // the whole frame at once: growing by doubling would hold up to twice an image part
                w.0.reserve_exact(
                    SUBMIT_FIXED + if s.prefix.is_some() { SUBMIT_PREFIX } else { 0 } + 4 * (s.stop_ids.len() + s.prompt.len()) + s.images.as_ref().map_or(0, Vec::len),
                );
                w.u64(s.req_id).u64(s.session_id).u64(s.base_session_id).u64(s.seed);
                w.f32(s.temperature).f32(s.top_p).u32(s.top_k).u32(s.max_new_tokens);
                w.u32(s.flags | if s.prefix.is_some() { FLAG_PREFIX } else { 0 }).u32(s.n_top_logprobs).u32(s.prefix_hint);
                w.u32(s.stop_ids.len() as u32).u32(s.prompt.len() as u32).u32(0);
                if let Some((epoch, n_prefix)) = s.prefix {
                    w.u64(epoch).u32(n_prefix).u32(0);
                }
                w.u32s(&s.stop_ids).u32s(&s.prompt);
                if let Some(img) = &s.images {
                    w.0.extend_from_slice(img);
                }
                w.finish()
            }
            Frame::Cancel { req_id } => {
                let mut w = W::new(T_CANCEL);
                w.u64(*req_id);
                w.finish()
            }
            Frame::Release { session_id } => {
                let mut w = W::new(T_RELEASE);
                w.u64(*session_id);
                w.finish()
            }
            Frame::Progress { req_id, computed, total } => {
                let mut w = W::new(T_PROGRESS);
                w.u64(*req_id).u32(*computed).u32(*total);
                w.finish()
            }
            Frame::Wait { req_id, kind, seconds, text } => {
                let mut w = W::new(T_WAIT);
                w.u64(*req_id).u32(*kind).u32(*seconds).u32(text.len() as u32).u32(0);
                w.0.extend_from_slice(text.as_bytes());
                w.finish()
            }
            Frame::StatsReq => {
                let mut w = W::new(T_STATS_REQ);
                w.u32(0).u32(0);
                w.finish()
            }
            Frame::Config(c) => {
                let mut w = W::new(T_CONFIG);
                w.u32(CONFIG_VERSION).u32(CONFIG_FIELDS);
                for x in c.fields() {
                    w.u64(x as u64);
                }
                w.finish()
            }
            Frame::Stats(st) => {
                let mut w = W::new(T_STATS);
                w.u32(STATS_VERSION).u32(STATS_FIELDS as u32);
                for x in st.fields() {
                    w.u64(x);
                }
                w.finish()
            }
            Frame::HelloEngine(h) => {
                let mut w = W::new(T_HELLO_ENGINE);
                w.u32(h.version).u32(h.max_context).u32(h.vocab_size).u32(h.eos_id).u32(h.max_sessions);
                w.u32(h.name.len() as u32).u64(h.keep_positions);
                w.0.extend_from_slice(h.name.as_bytes());
                w.finish()
            }
            Frame::Tokens(t) => {
                let mut w = W::new(T_TOKENS);
                let flags = if t.logprobs.is_some() { TOK_LOGPROBS } else { 0 } | if t.top.is_some() { TOK_TOP } else { 0 };
                w.u64(t.req_id).u32(t.ids.len() as u32).u32(flags).u32s(&t.ids);
                if let Some(lp) = &t.logprobs {
                    for x in lp {
                        w.f32(*x);
                    }
                }
                if let Some(top) = &t.top {
                    for (id, lp) in top {
                        w.u32(*id).f32(*lp);
                    }
                }
                w.finish()
            }
            Frame::Done(d) => {
                let mut w = W::new(T_DONE);
                w.u64(d.req_id).u32(d.reason as u32).u32(d.prompt_tokens).u32(d.cached_tokens).u32(d.completion_tokens);
                w.u64(d.queue_us).u64(d.prefill_us).u64(d.decode_us).u32(d.error.len() as u32).u32(0);
                if let Some(t) = d.tail {
                    w.u64(t.epoch).u32(t.n_hist).u32(0);
                }
                w.0.extend_from_slice(d.error.as_bytes());
                w.finish()
            }
        }
    }

    /// Decode one frame's payload. `n_top` is the request's n_top_logprobs, needed to size the
    /// top-logprob array of a TOKENS frame (pass 0 if it is not known; such arrays are then rejected).
    pub fn decode(ty: u16, p: &[u8], n_top: impl Fn(u64) -> u32) -> Result<Frame, String> {
        let mut r = R { p, i: 0 };
        let f = match ty {
            T_HELLO => {
                let version = r.u32()?;
                r.u32()?;
                Frame::Hello { version }
            }
            T_SUBMIT => {
                let req_id = r.u64()?;
                let session_id = r.u64()?;
                let base_session_id = r.u64()?;
                let seed = r.u64()?;
                let temperature = r.f32()?;
                let top_p = r.f32()?;
                let top_k = r.u32()?;
                let max_new_tokens = r.u32()?;
                let flags = r.u32()?;
                let n_top_logprobs = r.u32()?;
                let prefix_hint = r.u32()?;
                let n_stop = r.u32()? as usize;
                let n_prompt = r.u32()? as usize;
                r.u32()?;
                let prefix = if flags & FLAG_PREFIX != 0 {
                    let (epoch, n_prefix) = (r.u64()?, r.u32()?);
                    r.u32()?;
                    Some((epoch, n_prefix))
                } else {
                    None
                };
                let flags = flags & !FLAG_PREFIX;
                let stop_ids = r.u32s(n_stop)?;
                let prompt = r.u32s(n_prompt)?;
                // vision: the image part, taken only when it is laid out as rank 0 requires it
                // (engine/server/serve.cpp): u32 n, n spans, then exactly the spans' rows
                if flags & FLAG_IMAGES != 0 && flags & FLAG_PIXELS != 0 {
                    return Err("SUBMIT with both rows and pixels".to_string());
                }
                let images = if flags & (FLAG_IMAGES | FLAG_PIXELS) != 0 {
                    let part = &r.p[r.i..];
                    let n = r.u32()? as usize;
                    if !(1..=crate::vision::MAX_IMAGES).contains(&n) {
                        return Err(format!("SUBMIT with {n} images"));
                    }
                    let mut rows = 0usize;
                    for _ in 0..n {
                        r.u32()?; // start
                        let span = r.u32()? as usize;
                        r.u64()?; // hash
                        if !(3..=crate::vision::MAX_IMAGE_ROWS).contains(&span) {
                            return Err(format!("SUBMIT with an image span of {span} rows"));
                        }
                        rows += span;
                    }
                    if flags & FLAG_PIXELS != 0 {
                        // the grids, then each image's bytes, each padded to 8; the count must be exact
                        let grids = r.bytes(crate::vision::pad8(4 * n)).map_err(|_| "SUBMIT: the pixel grids are cut short".to_string())?;
                        let mut bytes = 0usize;
                        for g in grids[..4 * n].chunks_exact(4) {
                            let (h, w) = (u16::from_le_bytes([g[0], g[1]]) as usize, u16::from_le_bytes([g[2], g[3]]) as usize);
                            bytes += crate::vision::pad8(crate::vision::PATCH_BYTES * h * w);
                        }
                        r.bytes(bytes).map_err(|_| "SUBMIT: the pixels do not match the grids".to_string())?;
                    } else {
                        r.bytes(rows * crate::vision::IMAGE_DIM * 2).map_err(|_| "SUBMIT: the image rows do not match the spans".to_string())?;
                    }
                    Some(part[..part.len() - (r.p.len() - r.i)].to_vec())
                } else {
                    None
                };
                Frame::Submit(Submit {
                    req_id,
                    session_id,
                    base_session_id,
                    seed,
                    temperature,
                    top_p,
                    top_k,
                    max_new_tokens,
                    flags,
                    n_top_logprobs,
                    prefix_hint,
                    stop_ids,
                    prompt,
                    images,
                    prefix,
                })
            }
            T_CANCEL => Frame::Cancel { req_id: r.u64()? },
            T_RELEASE => Frame::Release { session_id: r.u64()? },
            T_HELLO_ENGINE => {
                let version = r.u32()?;
                let max_context = r.u32()?;
                let vocab_size = r.u32()?;
                let eos_id = r.u32()?;
                let max_sessions = r.u32()?;
                let n = r.u32()? as usize;
                let keep_positions = r.u64()?;
                let name = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::HelloEngine(HelloEngine { version, max_context, vocab_size, eos_id, max_sessions, keep_positions, name })
            }
            T_TOKENS => {
                let req_id = r.u64()?;
                let n = r.u32()? as usize;
                let flags = r.u32()?;
                let ids = r.u32s(n)?;
                let logprobs = if flags & TOK_LOGPROBS != 0 { Some((0..n).map(|_| r.f32()).collect::<Result<Vec<_>, _>>()?) } else { None };
                let top = if flags & TOK_TOP != 0 {
                    let k = n_top(req_id) as usize;
                    Some((0..n * k).map(|_| Ok((r.u32()?, r.f32()?))).collect::<Result<Vec<_>, String>>()?)
                } else {
                    None
                };
                Frame::Tokens(Tokens { req_id, ids, logprobs, top })
            }
            T_DONE => {
                let req_id = r.u64()?;
                let reason = DoneReason::from_u32(r.u32()?);
                let prompt_tokens = r.u32()?;
                let cached_tokens = r.u32()?;
                let completion_tokens = r.u32()?;
                let queue_us = r.u64()?;
                let prefill_us = r.u64()?;
                let decode_us = r.u64()?;
                let n = r.u32()? as usize;
                r.u32()?;
                // the tail is there when the payload is exactly the header, the tail and the error text
                let tail = if p.len() == r.i + DONE_TAIL + n {
                    let (epoch, n_hist) = (r.u64()?, r.u32()?);
                    r.u32()?;
                    Some(DoneTail { epoch, n_hist })
                } else {
                    None
                };
                let error = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::Done(Done { req_id, reason, prompt_tokens, cached_tokens, completion_tokens, queue_us, prefill_us, decode_us, error, tail })
            }
            T_PROGRESS => Frame::Progress { req_id: r.u64()?, computed: r.u32()?, total: r.u32()? },
            T_WAIT => {
                let (req_id, kind, seconds) = (r.u64()?, r.u32()?, r.u32()?);
                let n = r.u32()? as usize;
                r.u32()?;
                Frame::Wait { req_id, kind, seconds, text: String::from_utf8_lossy(r.bytes(n)?).into_owned() }
            }
            T_STATS_REQ => {
                r.u32()?;
                r.u32()?;
                Frame::StatsReq
            }
            T_CONFIG => {
                let version = r.u32()?;
                let n = r.u32()? as usize;
                if !(1..=CONFIG_VERSION).contains(&version) || n > 64 {
                    return Err(format!("CONFIG version {version}, {n} fields"));
                }
                let v = (0..n).map(|_| r.u64().map(|x| x as i64)).collect::<Result<Vec<_>, _>>()?;
                let f = |i: usize| v.get(i).copied().unwrap_or(-1);
                Frame::Config(ConfigFrame { on: f(0), whole_rows: f(1), push_rows: f(2), gap_ms: f(3), share: f(4), burst_max_ms: f(5), ssd_gib: f(6), keep_days: f(7), extend: f(8), engram_mib: f(9), lossy: f(15) })
            }
            T_STATS => {
                let version = r.u32()?;
                let n = r.u32()? as usize;
                if version != STATS_VERSION {
                    return Err(format!("STATS version {version}, expected {STATS_VERSION}"));
                }
                if n > 4096 {
                    return Err(format!("STATS with {n} fields"));
                }
                let v = (0..n).map(|_| r.u64()).collect::<Result<Vec<_>, _>>()?;
                Frame::Stats(EngineStats::from_fields(&v))
            }
            _ => return Err(format!("unknown frame type {ty:#x}")),
        };
        if r.i != p.len() {
            return Err(format!("frame type {ty:#x}: {} trailing bytes", p.len() - r.i));
        }
        Ok(f)
    }
}

struct R<'a> {
    p: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p.len() - self.i < n {
            return Err("truncated frame".into());
        }
        let b = &self.p[self.i..self.i + n];
        self.i += n;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, String> {
        let b = self.bytes(n.checked_mul(4).ok_or("bad length")?)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// Read one frame: (type, payload). Ok(None) on a clean end of stream between frames.
pub async fn read_frame<Rd: AsyncRead + Unpin>(rd: &mut Rd) -> std::io::Result<Option<(u16, Vec<u8>)>> {
    let mut h = [0u8; 8];
    match rd.read_exact(&mut h).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let size = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
    let ty = u16::from_le_bytes(h[4..6].try_into().unwrap());
    if size > MAX_FRAME {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("frame of {size} bytes")));
    }
    let mut p = vec![0u8; size];
    rd.read_exact(&mut p).await?;
    Ok(Some((ty, p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_submit_with_images_is_one_allocation() {
        let img = vec![7u8; 4 + 16 + 3 * crate::vision::IMAGE_DIM * 2];
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1, 2],
            prompt: vec![5; 1000],
            images: Some(img.clone()),
            prefix: None,
        };
        let b = Frame::Submit(s).encode();
        let want = 8 + SUBMIT_FIXED + 4 * 2 + 4 * 1000 + img.len();
        assert_eq!((b.len(), b.capacity()), (want, want), "sized once, not grown by doubling");
        assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()) as usize, want - 8);
        assert!(b[want - img.len()..] == img[..], "the image part follows prompt[] unchanged");
    }

    /// A pixel SUBMIT: the same span table, the grids, the padded pixels; read back under the checks engine/server/pixels.h makes:
    /// both flags and a byte count that is not the layout's are not frames; a grid that is not its span's rows is a frame the mock
    /// answers with an error.
    #[test]
    fn pixel_part_roundtrip_and_checks() {
        use crate::vision::{pad8, rows_of_grid, IMAGE_TOKEN_ID};
        let grids = [(3u16, 3u16), (5, 7)];
        let rows: Vec<u32> = grids.iter().map(|&(h, w)| rows_of_grid(h as u64, w as u64) as u32).collect();
        let mut part = 2u32.to_le_bytes().to_vec();
        for (i, (start, r)) in [(1u32, rows[0]), (6, rows[1])].into_iter().enumerate() {
            part.extend(start.to_le_bytes());
            part.extend(r.to_le_bytes());
            part.extend((0x11u64 * (i as u64 + 1)).to_le_bytes());
        }
        for &(h, w) in &grids {
            part.extend(h.to_le_bytes());
            part.extend(w.to_le_bytes());
        }
        part.extend(vec![0u8; pad8(8) - 8]);
        for (i, &(h, w)) in grids.iter().enumerate() {
            let mut px = vec![i as u8 + 1; 588 * h as usize * w as usize];
            px.resize(pad8(px.len()), 0);
            part.extend(px);
        }
        let mut prompt = vec![0u32; 20];
        prompt[1..5].fill(IMAGE_TOKEN_ID);
        prompt[6..16].fill(IMAGE_TOKEN_ID);
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_KEEP | FLAG_PIXELS,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt,
            images: Some(part.clone()),
            prefix: None,
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(u32::from_le_bytes(b[8 + 48..8 + 52].try_into().unwrap()) & (FLAG_PIXELS | FLAG_IMAGES), FLAG_PIXELS, "the flag is on the wire, rows' is not");
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        assert_eq!(s.image_spans().unwrap(), vec![(1, 4, 0x11), (6, 10, 0x22)]);
        assert_eq!(s.pixel_grids().unwrap(), vec![(3, 3), (5, 7)]);
        let with = |part: Vec<u8>, flags: u32| Frame::decode(T_SUBMIT, &Frame::Submit(Submit { images: Some(part), flags, ..s.clone() }).encode()[8..], |_| 0);
        assert!(with(part[..part.len() - 1].to_vec(), s.flags).is_err(), "a byte short");
        assert!(with([part.clone(), vec![0]].concat(), s.flags).is_err(), "a byte over");
        assert!(with(part.clone(), FLAG_PIXELS | FLAG_IMAGES).is_err(), "both flags");
        // a grid that does not make its span's rows decodes (the engine answers it) and the mock refuses it
        let mut wrong = part.clone();
        let at = 4 + 16 * 2 + 4; // the second grid, 5 x 7 made 7 x 5: the same bytes, another count of rows
        wrong[at..at + 2].copy_from_slice(&7u16.to_le_bytes());
        wrong[at + 2..at + 4].copy_from_slice(&5u16.to_le_bytes());
        let Frame::Submit(w) = with(wrong, s.flags).unwrap() else { unreachable!() };
        assert!(w.pixel_grids().unwrap_err().contains("makes"));
    }

    /// The mock engine takes a SUBMIT's image part under the checks rank 0 applies (serve.cpp).
    #[test]
    fn image_part_roundtrip_and_checks() {
        use crate::vision::{Encoded, IMAGE_DIM, IMAGE_TOKEN_ID};
        let rows = vec![3u32, 4];
        let n = 7 * IMAGE_DIM * 2;
        let mut data = vec![0u8; 4 + 16 * 2 + n];
        data[4 + 16 * 2..].iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8);
        let part = crate::vision::payload(&[1, 5], Encoded { rows, hashes: vec![11, 22], data, ms: 0.0, pixels: false });
        let mut prompt = vec![0u32; 10];
        prompt[1..4].fill(IMAGE_TOKEN_ID);
        prompt[5..9].fill(IMAGE_TOKEN_ID);
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt,
            images: Some(part.clone()),
            prefix: None,
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        assert_eq!(s.image_spans().unwrap(), vec![(1, 3, 11), (5, 4, 22)]);
        // what rank 0 refuses, the mock refuses: a row short, a row over, no images, a span out of range
        let with = |part: Vec<u8>| Frame::decode(T_SUBMIT, &Frame::Submit(Submit { images: Some(part), ..s.clone() }).encode()[8..], |_| 0);
        assert!(with(part[..part.len() - 2].to_vec()).is_err());
        assert!(with([part.clone(), vec![0, 0]].concat()).is_err());
        let mut none = part.clone();
        none[..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(with(none).is_err());
        let mut short = part.clone();
        short[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(with(short).is_err());
        // a text SUBMIT must not carry extra bytes, as before
        let mut text = Frame::Submit(Submit { flags: 0, images: None, ..s.clone() }).encode();
        text.extend_from_slice(&[0; 4]);
        assert!(Frame::decode(T_SUBMIT, &text[8..], |_| 0).is_err());
        // spans must sit on image placeholders of the prompt
        let mut off = s.clone();
        off.prompt[1] = 0;
        assert!(off.image_spans().is_err());
    }

    #[test]
    fn roundtrip_and_layout() {
        let s = Submit {
            req_id: 7,
            session_id: 9,
            base_session_id: 3,
            seed: 42,
            temperature: 0.5,
            top_p: 0.95,
            top_k: 20,
            max_new_tokens: 100,
            flags: FLAG_SEED | FLAG_KEEP | FLAG_ABLIT,
            n_top_logprobs: 0,
            prefix_hint: 5,
            stop_ids: vec![1],
            prompt: vec![0, 10, 20],
            images: None,
            prefix: None,
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(b.len(), 8 + 72 + 4 + 12); // header, SubmitHeader, stop id, prompt
        assert_eq!(u32::from_le_bytes(b[8 + 64..8 + 68].try_into().unwrap()), 3); // n_prompt at offset 64
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s));
        let d = Done {
            req_id: 1,
            reason: DoneReason::Length,
            prompt_tokens: 3,
            cached_tokens: 2,
            completion_tokens: 4,
            queue_us: 5,
            prefill_us: 6,
            decode_us: 7,
            error: "x".into(),
            tail: None,
        };
        let b = Frame::Done(d.clone()).encode();
        assert_eq!(b.len(), 8 + 56 + 1);
        assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(d));
        // the dashboard's frames
        let b = Frame::Progress { req_id: 9, computed: 4096, total: 20000 }.encode();
        assert_eq!(b.len(), 8 + 16);
        assert_eq!(u16::from_le_bytes(b[4..6].try_into().unwrap()), 0x84);
        assert_eq!(Frame::decode(T_PROGRESS, &b[8..], |_| 0).unwrap(), Frame::Progress { req_id: 9, computed: 4096, total: 20000 });
        let w = Frame::Wait { req_id: 9, kind: WAIT_WINDOW, seconds: 61, text: "number 4097 has no name".into() };
        let b = w.encode();
        assert_eq!((b.len(), u16::from_le_bytes(b[4..6].try_into().unwrap())), (8 + 24 + 23, 0x86));
        assert_eq!(Frame::decode(T_WAIT, &b[8..], |_| 0).unwrap(), w, "the engine's WAIT layout: request, kind, seconds, text length, 0, text");
        let end = Frame::Wait { req_id: 9, kind: WAIT_NONE, seconds: 100, text: String::new() };
        assert_eq!(Frame::decode(T_WAIT, &end.encode()[8..], |_| 0).unwrap(), end);
        let b = Frame::StatsReq.encode();
        assert_eq!((b.len(), u16::from_le_bytes(b[4..6].try_into().unwrap())), (8 + 8, 0x05));
        assert_eq!(Frame::decode(T_STATS_REQ, &b[8..], |_| 0).unwrap(), Frame::StatsReq);
        let st = EngineStats { pool_numbers: 8913, conv_on_disk: 3, restore_wait_max_ns: 7, conv_sharing: 2, lines: 32, ..Default::default() };
        let b = Frame::Stats(st).encode();
        assert_eq!(b.len(), 8 + 8 + 8 * STATS_FIELDS);
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 2, "version 2");
        assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), STATS_FIELDS as u32, "n_fields after the version");
        assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 8913, "pool_numbers is the first field");
        assert_eq!(u64::from_le_bytes(b[16 + 8 * 11..16 + 8 * 12].try_into().unwrap()), 32, "lines is the 12th");
        let il = EngineStats { il_share: 40, il_queued: 2, keep_days: 30, extend: 1, ctx_limit: 1_048_576, ranks: 4, ..Default::default() };
        let bi = Frame::Stats(il).encode();
        let f = |i: usize| u64::from_le_bytes(bi[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((f(29), f(30), f(31), f(32), f(33)), (2, 30, 1, 1_048_576, 4), "il_queued, keep_days, extend, ctx_limit, ranks are the 30th to 34th");
        assert_eq!(u64::from_le_bytes(bi[16 + 8 * 26..16 + 8 * 27].try_into().unwrap()), 40, "il_share is the 27th");
        assert_eq!(Frame::decode(T_STATS, &bi[8..], |_| 0).unwrap(), Frame::Stats(il));
        assert_eq!(Frame::decode(T_STATS, &b[8..], |_| 0).unwrap(), Frame::Stats(st));
        // a shorter or a longer field list: missing fields are 0, extra ones ignored
        let mut short = Frame::Stats(st).encode();
        short.truncate(8 + 8 + 8 * 4);
        short[12..16].copy_from_slice(&4u32.to_le_bytes());
        let Frame::Stats(got) = Frame::decode(T_STATS, &short[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got.pool_numbers, got.conv_on_disk, got.lines), (8913, 0, 0));
        let mut long = Frame::Stats(st).encode();
        long.extend(5u64.to_le_bytes());
        long[12..16].copy_from_slice(&(STATS_FIELDS as u32 + 1).to_le_bytes());
        assert_eq!(Frame::decode(T_STATS, &long[8..], |_| 0).unwrap(), Frame::Stats(st));
        long[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert!(Frame::decode(T_STATS, &long[8..], |_| 0).is_err(), "another version");
        // the Engram row cache's fields and the store's five after them: the 50-field frame, the new ones last, in the engine's order (frontend_protocol.h)
        let en = EngineStats { ranks: 4, image_numbers: 12, engram_cache_bytes: 2032 << 20, engram_groups: 14, engram_pending_mib: 4096,
                               engram_lookups: 1000, engram_hits: 900, engram_lend_ok_total: 3, engram_lend_failed_total: 1,
                               lent_owed_groups: 2, engram_huge_pct: 97, engram_evictions: 55, ..Default::default() };
        let be = Frame::Stats(en).encode();
        assert_eq!(STATS_FIELDS, 113);
        assert_eq!(be.len(), 8 + 8 + 8 * 113);
        assert_eq!(u32::from_le_bytes(be[12..16].try_into().unwrap()), 113, "n_fields 113");
        let at = |i: usize| u64::from_le_bytes(be[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((at(33), at(34), at(35), at(36), at(37)), (4, 12, 2032 << 20, 14, 4096), "ranks, image_numbers, cache bytes, groups, pending");
        assert_eq!((at(38), at(39), at(40), at(41), at(42), at(43), at(44)), (1000, 900, 3, 1, 2, 97, 55), "lookups .. evictions");
        assert_eq!(Frame::decode(T_STATS, &be[8..], |_| 0).unwrap(), Frame::Stats(en));
        // the store's fields: store_numbers .. ids_file_sessions are fields 45-49
        let sn = EngineStats { store_numbers: 6272, mem_avail_min_bytes: 10 << 30, mem_avail_low_count: 2, ids_host_bytes: 1 << 20, ids_file_sessions: 7,
                           mem_avail_bytes: [10 << 30, 16 << 30, 17 << 30, 18 << 30], ..en };
        let bs = Frame::Stats(sn).encode();
        let at2 = |i: usize| u64::from_le_bytes(bs[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((at2(44), at2(45), at2(46), at2(47), at2(48), at2(49)), (55, 6272, 10 << 30, 2, 1 << 20, 7), "evictions, then the five");
        assert_eq!((at2(50), at2(51), at2(52), at2(53)), (10 << 30, 16 << 30, 17 << 30, 18 << 30), "then the four ranks' readings");
        assert_eq!(Frame::decode(T_STATS, &bs[8..], |_| 0).unwrap(), Frame::Stats(sn));
        // the tenants' fields are 54-62; a 54-field frame (the engine before them) decodes with them 0
        let tn = EngineStats { tenant_groups: [3, 14, 0, 2, 0, 0, 0, 0], tenant_models_groups: 12, ..sn };
        let bt = Frame::Stats(tn).encode();
        let at3 = |i: usize| u64::from_le_bytes(bt[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((at3(54), at3(55), at3(56), at3(57), at3(61), at3(62)), (3, 14, 0, 2, 0, 12), "the windows' groups, the Engram cache's, .., the models'");
        assert_eq!(Frame::decode(T_STATS, &bt[8..], |_| 0).unwrap(), Frame::Stats(tn));
        let mut f54 = bt.clone();
        f54.truncate(8 + 8 + 8 * 54);
        f54[12..16].copy_from_slice(&54u32.to_le_bytes());
        let Frame::Stats(got54) = Frame::decode(T_STATS, &f54[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got54.mem_avail_bytes[3], got54.tenant_groups, got54.tenant_models_groups), (18 << 30, [0; 8], 0));
        // the engine's 45-field frame (before them) still decodes: the five are 0
        let mut f45 = Frame::Stats(sn).encode();
        f45.truncate(8 + 8 + 8 * 45);
        f45[12..16].copy_from_slice(&45u32.to_le_bytes());
        let Frame::Stats(got45) = Frame::decode(T_STATS, &f45[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got45.engram_evictions, got45.store_numbers, got45.ids_file_sessions), (55, 0, 0));
        // DONE's too-large reason
        assert_eq!(DoneReason::from_u32(5), DoneReason::TooLarge);
        assert_eq!(DoneReason::from_u32(10), DoneReason::Error, "an unknown reason is an error");
        // the ends of a request the engine will not run (VERSION_REFUSE): each decodes to itself, and none ran
        for (v, r) in [(7, DoneReason::Refused), (8, DoneReason::TooLong), (9, DoneReason::Unavailable)] {
            assert_eq!(DoneReason::from_u32(v), r);
            assert!(!r.ran(), "{r:?} ran nothing");
            let d = Done { req_id: 3, reason: r, prompt_tokens: 70, cached_tokens: 0, completion_tokens: 0, queue_us: 0, prefill_us: 0, decode_us: 0,
                           error: "the why".into(), tail: None };
            let b = Frame::Done(d.clone()).encode();
            assert_eq!(u32::from_le_bytes(b[16..20].try_into().unwrap()), v, "{r:?} goes out as {v}");
            assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(d));
        }
        assert!(DoneReason::Stop.ran() && DoneReason::Context.ran() && !DoneReason::Error.ran());
        // an older engine's 34-field frame still decodes: the new fields are 0
        let mut old = Frame::Stats(en).encode();
        old.truncate(8 + 8 + 8 * 34);
        old[12..16].copy_from_slice(&34u32.to_le_bytes());
        let Frame::Stats(got) = Frame::decode(T_STATS, &old[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!(got, EngineStats { image_numbers: 0, engram_cache_bytes: 0, engram_groups: 0, engram_pending_mib: 0, engram_lookups: 0,
                                      engram_hits: 0, engram_lend_ok_total: 0, engram_lend_failed_total: 0, lent_owed_groups: 0,
                                      engram_huge_pct: 0, engram_evictions: 0, store_numbers: 0, mem_avail_min_bytes: 0, mem_avail_low_count: 0, ids_host_bytes: 0,
                                      ids_file_sessions: 0, mem_avail_bytes: [0; 4], tenant_groups: [0; 8], tenant_models_groups: 0, ..en });
        assert_eq!(got.ranks, 4);
        // CONFIG's 10th field is engram_mib; a frame of 9 fields keeps it (-1)
        let ce = ConfigFrame { engram_mib: 4096, extend: 1, ..Default::default() };
        let bc = Frame::Config(ce).encode();
        assert_eq!((CONFIG_FIELDS, bc.len()), (16, 8 + 8 + 8 * 16));
        assert_eq!(u32::from_le_bytes(bc[12..16].try_into().unwrap()), 16, "n_fields 16");
        assert_eq!(i64::from_le_bytes(bc[16 + 8 * 8..16 + 8 * 9].try_into().unwrap()), 1, "extend stays the 9th");
        assert_eq!(i64::from_le_bytes(bc[16 + 8 * 9..16 + 8 * 10].try_into().unwrap()), 4096, "engram_mib is the 10th");
        assert_eq!(Frame::decode(T_CONFIG, &bc[8..], |_| 0).unwrap(), Frame::Config(ce));
        assert_eq!(ConfigFrame::default().engram_mib, -1, "kept unless set");
        let mut nine = Frame::Config(ce).encode();
        nine.truncate(8 + 8 + 8 * 9);
        nine[12..16].copy_from_slice(&9u32.to_le_bytes());
        assert_eq!(Frame::decode(T_CONFIG, &nine[8..], |_| 0).unwrap(), Frame::Config(ConfigFrame { engram_mib: -1, ..ce }));
        // HELLO from the engine (version 4): the C struct's 32 bytes, keep_positions after name_len, then the name
        let he = HelloEngine { version: VERSION, max_context: 1 << 20, vocab_size: 129280, eos_id: 1, max_sessions: 16,
                               keep_positions: 21_004_288, name: "pico".into() };
        let b = Frame::HelloEngine(he.clone()).encode();
        assert_eq!((VERSION, b.len()), (4, 8 + 32 + 4));
        assert_eq!(u32::from_le_bytes(b[8 + 20..8 + 24].try_into().unwrap()), 4, "name_len");
        assert_eq!(u64::from_le_bytes(b[8 + 24..8 + 32].try_into().unwrap()), 21_004_288, "keep_positions at byte 24");
        assert_eq!(&b[8 + 32..], b"pico");
        assert_eq!(Frame::decode(T_HELLO_ENGINE, &b[8..], |_| 0).unwrap(), Frame::HelloEngine(he));
        // CONFIG: version, n, then i64 fields; a field not sent is -1 (kept)
        let c = ConfigFrame { share: 40, gap_ms: 600, ssd_gib: 128, keep_days: 14, extend: 1, ..Default::default() };
        let b = Frame::Config(c).encode();
        assert_eq!((b.len(), u16::from_le_bytes(b[4..6].try_into().unwrap())), (8 + 8 + 8 * 16, 0x06));
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 3, "CONFIG version 3");
        assert_eq!(i64::from_le_bytes(b[16..24].try_into().unwrap()), -1, "on: kept");
        assert_eq!(i64::from_le_bytes(b[16 + 8 * 4..16 + 8 * 5].try_into().unwrap()), 40, "share is the 5th");
        assert_eq!(i64::from_le_bytes(b[16 + 8 * 6..16 + 8 * 7].try_into().unwrap()), 128, "ssd_gib is the 7th");
        assert_eq!(i64::from_le_bytes(b[16 + 8 * 7..16 + 8 * 8].try_into().unwrap()), 14, "keep_days is the 8th");
        assert_eq!(i64::from_le_bytes(b[16 + 8 * 8..16 + 8 * 9].try_into().unwrap()), 1, "extend is the 9th");
        // a version 2 CONFIG (8 fields) is still read: extend is kept (-1)
        let mut v2 = Frame::Config(c).encode();
        v2.truncate(8 + 8 + 8 * 8);
        v2[8..12].copy_from_slice(&2u32.to_le_bytes());
        v2[12..16].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(Frame::decode(T_CONFIG, &v2[8..], |_| 0).unwrap(), Frame::Config(ConfigFrame { extend: -1, ..c }));
        assert_eq!(Frame::decode(T_CONFIG, &b[8..], |_| 0).unwrap(), Frame::Config(c));
        let mut short = Frame::Config(c).encode();
        short.truncate(8 + 8 + 8 * 2);
        short[12..16].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(Frame::decode(T_CONFIG, &short[8..], |_| 0).unwrap(), Frame::Config(ConfigFrame::default()));
        let t = Tokens { req_id: 2, ids: vec![5, 6], logprobs: Some(vec![-0.5, -1.0]), top: Some(vec![(5, -0.5), (6, -1.0)]) };
        let b = Frame::Tokens(t.clone()).encode();
        assert_eq!(Frame::decode(T_TOKENS, &b[8..], |_| 1).unwrap(), Frame::Tokens(t));
    }

    fn submit_of(prompt: Vec<u32>, prefix: Option<(u64, u32)>) -> Submit {
        Submit {
            req_id: 3,
            session_id: 4,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_KEEP,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1, 2],
            prompt,
            images: None,
            prefix,
        }
    }

    /// A SUBMIT that names a prefix: FLAG_PREFIX in the header, the 16-byte block right after the 72 bytes and before the stop ids,
    /// n_prompt the suffix's count; without a prefix the frame has no block.
    #[test]
    fn a_submit_with_a_prefix_has_the_flag_and_the_block_after_the_header() {
        let with = submit_of(vec![7, 8, 9], Some((0xAABB_CCDD_1122_3344, 5000)));
        let b = Frame::Submit(with.clone()).encode();
        assert_eq!(b.len(), 8 + 72 + 16 + 4 * 2 + 4 * 3);
        let at = |o: usize| u32::from_le_bytes(b[8 + o..8 + o + 4].try_into().unwrap());
        assert_eq!(at(48) & FLAG_PREFIX, FLAG_PREFIX, "the flag is set by the encoder");
        assert_eq!((at(60), at(64)), (2, 3), "n_stop_ids and n_prompt (the suffix's count)");
        assert_eq!(u64::from_le_bytes(b[8 + 72..8 + 80].try_into().unwrap()), 0xAABB_CCDD_1122_3344, "epoch");
        assert_eq!(at(80), 5000, "n_prefix");
        assert_eq!(at(84), 0);
        assert_eq!(at(88), 1, "the stop ids follow the block");
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(with));
        let plain = Frame::Submit(submit_of(vec![7, 8, 9], None)).encode();
        assert_eq!(plain.len(), 8 + 72 + 4 * 2 + 4 * 3);
        assert_eq!(u32::from_le_bytes(plain[8 + 48..8 + 52].try_into().unwrap()) & FLAG_PREFIX, 0);
        // a frame whose flag is set and whose block is cut short is refused
        assert!(Frame::decode(T_SUBMIT, &b[8..8 + 72 + 8], |_| 0).is_err());
    }

    /// A DONE of a request that ran, on a connection of version 5, has the 16-byte tail after its 56 bytes and before the error text;
    /// one without it is the 56 bytes and the error text; a prefix-gone DONE carries no tail and its reason.
    #[test]
    fn a_done_tail_sits_between_the_header_and_the_error_text() {
        let d = Done { req_id: 1, reason: DoneReason::Stop, prompt_tokens: 10, cached_tokens: 4, completion_tokens: 3, queue_us: 1, prefill_us: 2,
                       decode_us: 3, error: "e".into(), tail: Some(DoneTail { epoch: 77, n_hist: 12 }) };
        let b = Frame::Done(d.clone()).encode();
        assert_eq!(b.len(), 8 + 56 + 16 + 1);
        assert_eq!(u64::from_le_bytes(b[8 + 56..8 + 64].try_into().unwrap()), 77);
        assert_eq!(u32::from_le_bytes(b[8 + 64..8 + 68].try_into().unwrap()), 12);
        assert_eq!(&b[8 + 72..], b"e");
        assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(d.clone()));
        let none = Done { tail: None, ..d.clone() };
        let b = Frame::Done(none.clone()).encode();
        assert_eq!(b.len(), 8 + 56 + 1);
        assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(none));
        let gone = Done { reason: DoneReason::PrefixGone, tail: None, error: "no such entry".into(), ..d };
        assert_eq!(DoneReason::from_u32(6), DoneReason::PrefixGone);
        let b = Frame::Done(gone.clone()).encode();
        assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(gone));
        // a payload that is neither is refused
        let mut odd = Frame::Done(Done { tail: None, ..Done { req_id: 1, reason: DoneReason::Stop, prompt_tokens: 0, cached_tokens: 0, completion_tokens: 0,
                                    queue_us: 0, prefill_us: 0, decode_us: 0, error: String::new(), tail: None } }).encode();
        odd.extend_from_slice(&[0; 3]);
        assert!(Frame::decode(T_DONE, &odd[8..], |_| 0).is_err());
    }

    #[test]
    fn the_stats_fields_90_to_100_are_the_copy_learners_in_the_engines_order() {
        // the eleven fields after split_reader_waits_total (frontend_protocol.h)
        let st = EngineStats { copy_adapt: 1, copy_proposals_total: 3500, copy_scored_total: 3188, copy_first_right_total: 2950,
                               copy_rows_verified_total: 5000, copy_rows_accepted_total: 4560, copy_chance_pm: [880, 920, 940, 980],
                               copy_failing_requests_total: 2, ..Default::default() };
        let b = Frame::Stats(st).encode();
        let at = |i: usize| u64::from_le_bytes(b[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((0..11).map(|k| at(89 + k)).collect::<Vec<_>>(), vec![1, 3500, 3188, 2950, 5000, 4560, 880, 920, 940, 980, 2], "fields 90 to 100 in wire order");
        assert_eq!(Frame::decode(T_STATS, &b[8..], |_| 0).unwrap(), Frame::Stats(st));
        // an engine that sends 89 fields: the eleven read as 0
        let mut f89 = b.clone();
        f89.truncate(8 + 8 + 8 * 89);
        f89[12..16].copy_from_slice(&89u32.to_le_bytes());
        let Frame::Stats(got) = Frame::decode(T_STATS, &f89[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got.copy_adapt, got.copy_scored_total, got.copy_chance_pm), (0, 0, [0; 4]));
    }

    #[test]
    fn the_prefix_version_follows_the_engines() {
        assert_eq!((VERSION, VERSION_PREFIX, VERSION_WAIT), (4, 5, 6));
    }

    #[test]
    fn the_lossy_reroute_is_configs_16th_field_and_the_stats_last_two() {
        // CONFIG: fields 10 to 14 go as -1 (kept: the Engram size of each Spark, a fault build's test field), lossy is the 16th
        let c = ConfigFrame { lossy: 1, ..Default::default() };
        let b = Frame::Config(c).encode();
        let at = |i: usize| i64::from_le_bytes(b[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((10..15).map(at).collect::<Vec<_>>(), vec![-1; 5], "fields 10 to 14 kept");
        assert_eq!(at(15), 1, "lossy is the 16th");
        assert_eq!(Frame::decode(T_CONFIG, &b[8..], |_| 0).unwrap(), Frame::Config(c));
        assert_eq!(ConfigFrame::default().lossy, -1, "kept unless set");
        // STATS: lossy and lossy_want are fields 100 and 101; an engine without them reads 0 (off)
        let st = EngineStats { lossy: 1, lossy_want: 0, ..Default::default() };
        let e = Frame::Stats(st).encode();
        let su = |i: usize| u64::from_le_bytes(e[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((su(100), su(101)), (1, 0));
        let mut old = e.clone();
        old.truncate(8 + 8 + 8 * 100);
        old[12..16].copy_from_slice(&100u32.to_le_bytes());
        let Frame::Stats(got) = Frame::decode(T_STATS, &old[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got.lossy, got.lossy_want), (0, 0), "a 100-field engine: off");
    }

    #[test]
    fn the_stats_fields_103_to_105_are_the_changes_wait_and_the_moved_numbers() {
        // change_wait_ms, change_wait_why and moved_numbers_total are fields 103 to 105 (frontend_protocol.h); an engine of 102 fields reads 0 for them
        let st = EngineStats { lossy: 1, change_wait_ms: 12_345, change_wait_why: 2 | 1 << 8, moved_numbers_total: 668, ..Default::default() };
        let b = Frame::Stats(st).encode();
        assert_eq!(b.len(), 8 + 8 + 8 * 113, "113 fields");
        let at = |i: usize| u64::from_le_bytes(b[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((at(100), at(102), at(103), at(104)), (1, 12_345, 2 | 1 << 8, 668), "fields 101 (lossy) and 103 to 105 in wire order");
        assert_eq!(Frame::decode(T_STATS, &b[8..], |_| 0).unwrap(), Frame::Stats(st));
        let mut old = b.clone();
        old.truncate(8 + 8 + 8 * 102);
        old[12..16].copy_from_slice(&102u32.to_le_bytes());
        let Frame::Stats(got) = Frame::decode(T_STATS, &old[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got.lossy, got.change_wait_ms, got.change_wait_why, got.moved_numbers_total), (1, 0, 0, 0), "a 102-field engine: the three are 0");
    }

    #[test]
    fn the_stats_fields_106_to_113_are_the_held_numbers_by_kind() {
        // held_running .. held_shared are fields 106 to 113 (frontend_protocol.h); an engine of 105 fields reads 0 for them
        let st = EngineStats { moved_numbers_total: 668, held_running: 1, held_idle: 2, held_with_image: 3, held_without_image: 4, held_unwritten: 5,
                               held_bookmarks: 6, held_image_rows: 7, held_shared: 8, ..Default::default() };
        let b = Frame::Stats(st).encode();
        assert_eq!(b.len(), 8 + 8 + 8 * 113, "113 fields");
        let at = |i: usize| u64::from_le_bytes(b[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!(at(104), 668, "field 105 is still moved_numbers_total");
        assert_eq!((105..113).map(at).collect::<Vec<_>>(), vec![1, 2, 3, 4, 5, 6, 7, 8], "fields 106 to 113 in wire order");
        assert_eq!(Frame::decode(T_STATS, &b[8..], |_| 0).unwrap(), Frame::Stats(st));
        let mut old = b.clone();
        old.truncate(8 + 8 + 8 * 105);
        old[12..16].copy_from_slice(&105u32.to_le_bytes());
        let Frame::Stats(got) = Frame::decode(T_STATS, &old[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got.moved_numbers_total, got.held_running, got.held_idle, got.held_shared), (668, 0, 0, 0), "a 105-field engine: the eight are 0");
    }

    #[test]
    fn the_stats_fields_78_to_89_are_read_in_the_engines_order() {
        // the twelve fields after join_short_total (frontend_protocol.h: the split cache's tiers, then the imager's)
        let st = EngineStats { split_level: 2, split_pressure_pm: 640, split_age_now_s: 90, split_demote_pps: 7, l2_numbers: 33, l2_dropped_total: 4,
                               clean_numbers: 500, image_pending: 6, split_rides_total: 70, returns_read_total: 345, image_waits_total: 0,
                               split_reader_waits_total: 9, ..Default::default() };
        let b = Frame::Stats(st).encode();
        assert_eq!(b.len(), 8 + 8 + 8 * 113, "113 fields");
        let at = |i: usize| u64::from_le_bytes(b[16 + 8 * i..16 + 8 * (i + 1)].try_into().unwrap());
        assert_eq!((0..12).map(|k| at(77 + k)).collect::<Vec<_>>(), vec![2, 640, 90, 7, 33, 4, 500, 6, 70, 345, 0, 9], "fields 78 to 89 in wire order");
        assert_eq!(Frame::decode(T_STATS, &b[8..], |_| 0).unwrap(), Frame::Stats(st));
        // an engine that sends 77 fields: the twelve read as 0
        let mut f77 = b.clone();
        f77.truncate(8 + 8 + 8 * 77);
        f77[12..16].copy_from_slice(&77u32.to_le_bytes());
        let Frame::Stats(got) = Frame::decode(T_STATS, &f77[8..], |_| 0).unwrap() else { panic!() };
        assert_eq!((got.returns_read_total, got.split_reader_waits_total), (0, 0));
    }
}

// Front-end <-> rank-0 protocol over a Unix stream socket: frame layouts (see docs/protocol.md).
// Every frame is a FrameHeader followed by `size` payload bytes: a fixed struct, then arrays.
// Little-endian, no padding between arrays. Plain C++, no CUDA.
#pragma once
#include <cstddef>
#include <cstdint>

namespace fe {

constexpr uint32_t kVersion = 4;
// The version of a front-end that sends kFlagPrefix and reads DoneTail. The engine accepts both versions on a connection (HelloFe.version);
// a connection of kVersion sees only the frames without SubmitPrefix and DoneTail (server/frames.h).
constexpr uint32_t kVersionPrefix = kVersion + 1;
// The version of a front-end that reads kWait. It gets everything kVersionPrefix gets; an older connection never sees the frame.
constexpr uint32_t kVersionWait = kVersionPrefix + 1;
// The version of a front-end that reads DONE kRefused, kTooLong and kUnavailable. It gets everything kVersionWait gets; an older connection
// reads kError for each of them, with the same text (server/frames.h done_reason).
constexpr uint32_t kVersionRefuse = kVersionWait + 1;
// The version of a front-end that pulls a pixel request's images one at a time: it may send kFlagPixelsPull and kPixels, and it reads
// kPull and kCaps (the engine sends kCaps right after its second HELLO, on this version only). It gets everything kVersionRefuse gets; an
// older connection is sent neither frame, and the flag or a kPixels frame from it is malformed (the connection closes).
constexpr uint32_t kVersionPull = kVersionRefuse + 1;
// The version of a front-end that holds image memory per request by a lease: it sends kStage and reads kStaged, kWait kWaitLease, the
// longer Caps and kPixelsGone. It gets everything kVersionPull gets. An engine of this version refuses every image request of an older
// connection (DONE kRefused) and still serves its text requests.
constexpr uint32_t kVersionLease = kVersionPull + 1;
// The version of a front-end that names each image of a pulling request by the SHA-256 of its bytes (kFlagImageKeys), so the
// engine may keep an image's rows in the SSD cache and read them back. It gets everything kVersionLease gets.
constexpr uint32_t kVersionKeys = kVersionLease + 1;
constexpr const char* kDefaultSocket = "/tmp/dsgb10-engine.sock";

enum MsgType : uint16_t {
  // front-end -> rank 0
  kHello = 0x01,    // HelloFe
  kSubmit = 0x02,   // SubmitHeader, [SubmitPrefix with kFlagPrefix], uint32 stop_ids[n_stop_ids], uint32 prompt[n_prompt]
  kCancel = 0x03,   // Cancel
  kRelease = 0x04,  // Release
  kStatsReq = 0x05, // StatsReq: ask for one Stats frame (the dashboard is being watched)
  kConfig = 0x06,   // Config: interleaved prefill's settings, applied at once (the dashboard's live settings)
  kPixels = 0x07,   // PixelsHeader, u8 pixels[588 * n_h * n_w]: image `image` of a kFlagPixelsPull request, the answer to a kPull
                    // (connections of kVersionPull); with kPixelsGone no bytes follow (kVersionLease)
  kStage = 0x08,    // Stage: a lease's whole size (connections of kVersionLease)
  kReconcile = 0x09,  // ReconcileHead, u64 req_id[n]: the front-end's open leases on this connection, every 5 s (kVersionLease)
  // rank 0 -> front-end
  kHelloEngine = 0x81,  // HelloEngine, char name[name_len]
  kTokens = 0x82,       // TokensHeader, uint32 ids[n], [float logprob[n]], [TopLogprob top[n * n_top]]
  kDone = 0x83,         // DoneHeader, [DoneTail], char error[error_len]
  kProgress = 0x84,     // Progress: after each prefill chunk of a request
  kStats = 0x85,        // StatsFrame: the answer to a StatsReq
  kWait = 0x86,         // Wait, char text[text_len]: a request waits for memory, or no longer does (connections of kVersionWait only)
  kPull = 0x87,         // Pull: send image `image` of a kFlagPixelsPull request in a kPixels frame (connections of kVersionPull only)
  kCaps = 0x88,         // Caps: what this engine takes, sent once right after the second HELLO (connections of kVersionPull only)
  kStaged = 0x89,       // Staged: a lease granted, closed or refused (connections of kVersionLease only)
  kReconciled = 0x8A,   // ReconcileHead, u64 req_id[n]: the engine's open leases on this connection, the answer to kReconcile
  kHeld = 0x8B,         // ReconcileHead, u64 session_id[n]: every session the engine holds, once at the connect (connections of kVersionLease only)
  kDropped = 0x8C,
};

// kReconcile / kReconciled (kVersionLease): the open leases' req_ids on the connection (a lost frame never keeps a lease)
struct ReconcileHead {
  uint32_t n;
  uint32_t reserved;  // 0
};

struct FrameHeader {
  uint32_t size;  // payload bytes after this header
  uint16_t type;  // MsgType
  uint16_t reserved;
};

struct HelloFe {
  uint32_t version;
  uint32_t flags;
};
constexpr uint32_t kHelloDropped = 1;

enum SubmitFlags : uint32_t {
  kFlagSeed = 1,      // use SubmitHeader::seed
  kFlagKeep = 2,      // keep the session's state after DONE
  kFlagLogprobs = 4,  // send logprobs in TOKENS
  // vision (docs/vision.md): after prompt[], uint32 n_images, ImageSpan spans[n_images], then the spans' rows,
  // bf16 [sum rows][5120] in span order. Only image requests set it; a text SUBMIT is unchanged.
  kFlagImages = 8,
  // ablated weights path: the request runs with the ablation direction applied. Sessions are kept per slot: the
  // front-end never continues or forks a session with a request of another slot. kFlagAblit alone selects slot 1
  // (backwards-compatible); bits 16..19 carry slot 1..15 when multiple --ablit files are loaded.
  kFlagAblit = 16,
  kFlagAblitSlotShift = 16,
  kFlagAblitSlotMask = 0xFu << 16,
  // vision, pixels (server/pixels.h): the image part carries the images' u8 pixels and their grids instead of rows. Never with kFlagImages
  // (both: malformed). On a connection of either version, with or without kFlagPrefix; it changes no frame the engine sends.
  kFlagPixels = 32,
  // The request carries only its prompt's suffix: n_prompt counts the suffix, a SubmitPrefix
  // sits directly after the header (before the stop ids), and the engine builds the prompt from its own copy of the conversation's
  // history: ids [0, n_prefix) of the entry named by the epoch, then the suffix. A request the engine cannot build answers DONE
  // kPrefixGone and the front-end sends the whole prompt.
  kFlagPrefix = 64,
  // vision, pixels pulled (server/pull.h): with kFlagPixels, the image part is n, the spans and the grids only, no bytes; the engine asks
  // for each image with a kPull when it is about to encode it, and the front-end answers each with a kPixels frame. Only on a connection
  // of kVersionPull (older: malformed), never without kFlagPixels (malformed). Up to kMaxImages images; a whole pixel or rows frame
  // carries at most kMaxFrameImages.
  kFlagPixelsPull = 128,
  // vision, stored results (server/pixels.h): with kFlagPixelsPull, after the grids, one ImageKey for each image: what the image is, by its bytes. The engine looks
  // the key up in its stored results before it asks for the pixels; a hit needs none. Only on a connection of kVersionKeys (on an older connection it is malformed).
  kFlagImageKeys = 256,
};

// The requested runtime-abliteration slot (0 = stock, 1..15 = loaded --ablit slot).
inline uint32_t ablit_slot(uint32_t flags) {
  const uint32_t s = (flags & kFlagAblitSlotMask) >> kFlagAblitSlotShift;
  return s ? s : ((flags & kFlagAblit) ? 1u : 0u);
}

// With kFlagPrefix, directly after the SubmitHeader: the history entry's epoch (the DONE that taught it) and how many of its ids
// the prompt begins with. The entry is the session's, or with a base_session_id the base's, at the factor of the built prompt.
struct SubmitPrefix {
  uint64_t epoch;
  uint32_t n_prefix;
  uint32_t reserved;  // 0
};

// An image's span of the prompt: positions [start, start + rows), every id 129264 (<｜deepseek_image｜>);
// its rows (the encoder's: IMAGE_START, the aligner rows with IMAGE_NEW_LINE after each grid row,
// IMAGE_END) replace the token embeddings there, the span routes with ffn.gate.bias_vl and is dead to Engram.
struct ImageSpan {
  uint32_t start;
  uint32_t rows;
  uint64_t hash;  // of the image's bytes: a session's rows of an image are reused only for the same hash at the same place
};
// An image's key (kFlagImageKeys): the SHA-256 of the image's bytes as the front end took them (for an image at detail low, of the bytes and the detail's mark, so
// the two differ), and the detail setting. The grid and the rows come from the span and the grid beside it.
struct ImageKey {
  uint8_t sha[32];
  uint32_t low;       // 0 original, 1 low
  uint32_t reserved;  // 0
};
static_assert(sizeof(ImageKey) == 40, "an image's key: 8-byte aligned");
constexpr int kImageDim = 5120;
// DeepSeek's API limit (api-docs.deepseek.com/guides/vision): the images one request may carry (a kFlagPixelsPull request)
constexpr uint32_t kMaxImages = 600;
// The images a whole frame carries (kFlagImages rows, or kFlagPixels with its bytes): the bound of the frame's size (kMaxFrame); the
// rows path keeps it with kMaxImageRows a span
constexpr uint32_t kMaxFrameImages = 100;
constexpr uint32_t kMaxImageRows = 1100;
// The image rows one request may take at most: kMaxImages images of the encoder's largest span (pixels::kMaxRows, static_assert there).
// An engine whose store is smaller serves less (--max-image-rows, said in kCaps)
constexpr uint32_t kMaxTotalImageRows = 614400;
constexpr uint32_t kImageTokenId = 129264;

struct SubmitHeader {
  uint64_t req_id;           // unique per connection
  uint64_t session_id;       // state to continue or create; never 0
  uint64_t base_session_id;  // 0, or a resident session a new session may fork from (up to the LCP)
  uint64_t seed;
  float temperature;         // 0 = greedy
  float top_p;               // 1 = off
  uint32_t top_k;            // 0 = off
  uint32_t max_new_tokens;   // >= 1, already clamped to the context by the front-end
  uint32_t flags;            // SubmitFlags
  uint32_t n_top_logprobs;   // 0..20, with kFlagLogprobs
  uint32_t prefix_hint;      // prompt tokens the front-end expects to match the session (advisory)
  uint32_t n_stop_ids;       // ids that end generation (EOS is in here)
  uint32_t n_prompt;         // >= 1 (the suffix's count with kFlagPrefix: any, the built prompt needs one id)
  uint32_t reserved;
};

struct Cancel {
  uint64_t req_id;
};

struct Release {
  uint64_t session_id;
};

// kPull (engine -> front-end) and the head of kPixels (front-end -> engine): image `image` (its index in the request's spans) of the
// kFlagPixelsPull request `req_id`. A kPixels frame's payload is this head and then exactly 588 x n_h x n_w bytes of the image's grid (the
// media worker's padded image, no padding after it): a frame of any other length ends that request with DONE kError, and the
// connection lives. A kPixels frame for a request that ended, an image not asked for, or one already received is read and dropped.
struct Pull {
  uint64_t req_id;
  uint32_t image;
  uint32_t reserved;  // 0
};
using PixelsHeader = Pull;
// PixelsHeader::reserved on a connection of kVersionLease: kPixelsGone, the front-end has no bytes for the image (they were let go): no
// bytes follow, and the engine ends the request at once with DONE kError "its images were let go" (it never waits out --pull-timeout-s)
enum PixelsFlags : uint32_t { kPixelsGone = 1 };

// kStage (front-end -> engine, kVersionLease): a lease's WHOLE size, never a delta. F: dsfront's bytes on rank 0's machine; E: rank 0's
// frame bytes; W: the worker calls' bytes on each Spark. All three 0 closes it. kStageFinal: the size at the SUBMIT, sent right before
// it; the lease never grows after it.
enum StageFlags : uint32_t { kStageFinal = 1 };
struct Stage {
  uint64_t req_id;  // the lease's id: the req_id of its SUBMIT (which may come after)
  uint64_t f_bytes, e_bytes, w_bytes;
  uint32_t flags;     // StageFlags
  uint32_t reserved;  // 0
};
// kStaged (engine -> front-end, kVersionLease): one for each kStage that grows (granted or refused), and the close. A lease is held to its
// request's DONE; this engine never sends state 2 (kStagedReadEnded, with kMayReadAgain) and a front-end ignores it (older engines only).
enum StagedState : uint32_t { kStagedGranted = 1, kStagedReadEnded = 2, kStagedClosed = 3, kStagedRefused = 4 };
enum StagedFlags : uint32_t { kMayReadAgain = 1 };  // with kStagedReadEnded (older engines only)
struct Staged {
  uint64_t req_id;
  uint64_t f_bytes, e_bytes, w_bytes;  // granted (never less than asked)
  uint32_t state;  // StagedState
  uint32_t flags;  // StagedFlags
};

// kCaps (engine -> front-end, connections of kVersionPull, once, right after the second HELLO): what this engine takes. A front-end reads
// the fields its size holds; a later engine may add fields at the end.
struct Caps {
  uint32_t max_images;      // images a request may carry (kMaxImages)
  uint32_t reserved;        // 0
  uint64_t max_image_rows;  // image rows a request may take (--max-image-rows; at most kMaxTotalImageRows): over it DONE kRefused
  // kVersionLease (a kVersionPull front-end reads only the fields above)
  uint64_t lease_max_bytes;       // the largest F + E + W one lease may hold: over it kStagedRefused
  uint64_t lease_unit_bytes;      // the bytes of one store number (leases are counted in whole numbers; a group is 64)
  uint64_t pull_window_bytes;     // E of a pulling request: the read window's bytes (pull.h kWindowBytes)
  uint64_t text_frame_max_bytes;  // the largest frame with no lease the reader takes: a larger one is refused with DONE
  uint32_t linger_ms;
  uint32_t flags;
};
constexpr uint32_t kCapsHeldFollows = 1;
constexpr uint32_t kCapsDroppedFollows = 2;

struct HelloEngine {
  uint32_t version;
  uint32_t max_context;   // prompt + output tokens per request
  uint32_t vocab_size;
  uint32_t eos_id;
  uint32_t max_sessions;  // resident sessions rank 0 can hold (advisory)
  uint32_t name_len;      // bytes of model/engine name that follow
  uint64_t keep_positions;  // positions of conversation the engine can keep (the pool and the disk tier): the
                            // front-end's session table keeps as much (its matches live as long as the engine's state)
};

enum TokensFlags : uint32_t {
  kTokLogprobs = 1,  // float logprob[n] follows the ids
  kTokTop = 2,       // TopLogprob top[n * n_top_logprobs] follows
};

struct TokensHeader {
  uint64_t req_id;
  uint32_t n;
  uint32_t flags;  // TokensFlags
};

struct TopLogprob {
  uint32_t id;
  float logprob;
};

enum DoneReason : uint32_t {
  kStop = 0,       // sampled a stop id (sent as the last token)
  kLength = 1,     // max_new_tokens reached
  kCancelled = 2,  // CANCEL
  kContext = 3,    // context window full
  kError = 4,      // rejected or failed; error text follows
  kTooLarge = 5,   // a frame larger than the engine reads (--frame-stage-mib): skipped, not read; error text follows (the limit)
  kPrefixGone = 6, // a kFlagPrefix request whose prompt could not be built (no such entry, another epoch, n_prefix past what the
                   // entry reported, ids unreadable): nothing was done, no DoneTail; the reason's text follows
  // The ends of a request the engine will not run, each with its text (connections of kVersionRefuse; an older one reads kError):
  kRefused = 7,     // never as sent: a value out of range, a frame part the engine does not take, an image it cannot encode. Nothing
                    // was done, no DoneTail. The client must change the request.
  kTooLong = 8,     // never as sent: the prompt is past what the engine can hold, its context or its memory. Nothing was done, no
                    // DoneTail. The client must shorten it.
  kUnavailable = 9, // not now: the engine stopped before the request sent a token, or could not make the memory a longer window needs.
                    // Nothing the client sees was done, no DoneTail. The same request may run later. (A request the stop ends after
                    // it sent tokens ends kCancelled, with its DoneTail.)
};

struct DoneHeader {
  uint64_t req_id;
  uint32_t reason;             // DoneReason
  uint32_t prompt_tokens;
  uint32_t cached_tokens;      // prompt tokens whose state was reused
  uint32_t completion_tokens;  // ids sent in TOKENS for this request
  uint64_t queue_us;           // SUBMIT received -> prefill start
  uint64_t prefill_us;         // prefill start -> first token
  uint64_t decode_us;          // first token -> DONE
  uint32_t error_len;
  uint32_t reserved;
};

// On a connection of kVersionPrefix only: directly after the DoneHeader of every DONE of a request that ran (not of one cancelled in the queue, rejected, too large or
// prefix-gone): the history entry's epoch and the positions it reports. A front-end reads it when the frame holds it:
// size == sizeof(DoneHeader) + sizeof(DoneTail) + error_len (a DONE without one is sizeof(DoneHeader) + error_len). epoch 0 and
// n_hist 0: the session was not kept (no kFlagKeep, or released). The next request continues the entry with kFlagPrefix, epoch and
// n_prefix <= n_hist.
struct DoneTail {
  uint64_t epoch;
  uint32_t n_hist;
  uint32_t reserved;  // 0
};

// Prefill progress of one request, sent after each prefill chunk (and so also after the last one): the
// prompt tokens computed so far, of the tokens this request has to compute (the prompt without the
// positions reused from a session or the disk tier).
struct Progress {
  uint64_t req_id;
  uint32_t computed;
  uint32_t total;
};

// What a request that waits for memory waits for, said once when the wait begins, again when its reason changes and every 30 s, and once
// (kind kWaitNone) when it goes on. `seconds` is how long it has waited. The engine ends no request for waiting. Sent only on a connection
// of kVersionWait (server/frames.h wait_frame).
enum WaitKind : uint32_t {
  kWaitNone = 0,    // the wait is over
  kWaitWindow = 1,  // the memory of a longer window cannot be made yet
  kWaitPool = 2,    // the chunk pool has no numbers for its start, its reservation's growth or its return
  kWaitSlot = 3,    // no line to be had
  kWaitParked = 4,  // a request parked on the SSD so that others can finish (a standstill)
  kWaitLease = 5,   // a lease's ask waits for the store to lend its groups (req_id = the lease; kVersionLease)
};
struct Wait {
  uint64_t req_id;
  uint32_t kind;  // WaitKind
  uint32_t seconds;
  uint32_t text_len;
  uint32_t reserved;  // 0
};

struct StatsReq {
  uint32_t reserved0;  // 0
  uint32_t reserved1;  // 0
};

// Interleaved prefill's settings (the engine's --interleave-* flags), changed while it serves: version, the number of
// i64 fields that follow, then the fields in this order; a field < 0, or one not sent, keeps its value. The engine checks
// each against its flag's range and ignores one out of range; the next Stats frame shows what it runs.
constexpr uint32_t kConfigVersion = 3;
constexpr uint32_t kConfigFields = 17;
struct Config {
  uint32_t version;  // kConfigVersion
  uint32_t n_fields;
  int64_t on;            // 0 off, 1 on
  int64_t whole_rows;    // a prompt with at most this many rows to compute is read whole
  int64_t push_rows;     // a second reader's rows to compute, at most
  int64_t gap_ms;        // the longest a decoding session waits between steps
  int64_t share;         // % of the time decoders get while a prompt is read (10-90)
  int64_t burst_max_ms;  // one decode window, at most
  int64_t ssd_gib;       // the disk tier's size in GiB (at most its file's size at the start; smaller evicts to fit)
  int64_t keep_days;     // a conversation unused this many days is dropped (1-3650)
  int64_t extend;        // the context past 1,048,576 tokens: 0 off (the 1,048,576-token window only), 1 on (a factor per request)
  int64_t engram_mib;    // the Engram row cache's slots in MiB, the display reservation's included (0 off; applied at a run boundary)
  int64_t engram_mib_spark[4];  // reserved: the Engram cache's size of Spark 0-3 (-1 keeps it); not read by this engine
  int64_t test_tenant_groups;   // fault builds only (DSGB10_TEST_FAULTS): the groups of the dummy tenant 15; a normal build never reads it
  int64_t lossy;                // the expert re-route (lossy, faster with several users): 0 off, 1 on; applied between two steps, requests in flight or not
  int64_t test_loan_gate;       // fault builds only (DSGB10_TEST_FAULTS), rank 0's policy: 0 the build's rule for the prefill loan's gate, 1 the loan is not asked for, 2 it is asked by the old gate (no taken number in the top groups)
};

// The engine's own counters for the dashboard: version, the number of u64 fields that follow, then the fields in this
// order. A front-end reads min(n_fields, kStatsFields) of them; a field it does not get is 0. The pool's counts are
// rank 0's (every rank's are equal); counters count from the engine's start.
constexpr uint32_t kStatsVersion = 2;
constexpr uint32_t kStatsFields = 141;
struct StatsFrame {
  uint32_t version;   // kStatsVersion
  uint32_t n_fields;  // kStatsFields
  // the chunk pool (docs/engine.md, "The chunk pool"): numbers, each one slice of every cache array on each rank
  uint64_t pool_numbers;            // numbers the pool holds
  uint64_t pool_free;               // of them no conversation names
  uint64_t pool_held;               // named by a conversation's caches or bookmarks
  uint64_t pool_shared;             // of those, named by more than one (shared beginnings)
  uint64_t pool_reserved;           // kept for the running requests' horizons, not yet held
  uint64_t number_bytes;            // one number's bytes on each rank
  uint64_t pool_positions;          // positions of conversation the whole pool holds (a conversation takes 5 numbers per 16,384 positions)
  // conversations
  uint64_t conv_on_lines;           // held by a line (decoding, or reading its prompt)
  uint64_t conv_in_memory;          // idle, their chunks in the pool
  uint64_t conv_on_disk;            // in the disk tier
  uint64_t conv_sharing;            // naming at least one shared number
  uint64_t lines;                   // sequences the engine decodes at once
  // the disk tier
  uint64_t disk_cap_bytes;          // 0: no disk tier
  uint64_t disk_used_bytes;
  uint64_t spills_total;            // session states written to disk
  uint64_t spill_bytes_total;
  uint64_t spills_pending;          // queued for writing, not yet committed
  uint64_t restores_total;          // states read back from disk
  uint64_t restore_bytes_total;
  uint64_t restored_tokens_total;   // prompt tokens restored from disk instead of computed
  uint64_t restore_wait_ns_total;   // time requests waited for restores
  uint64_t restore_wait_max_ns;     // the longest single wait
  // interleaved prefill: the settings in force (Config), and the long prompts being read and waiting
  uint64_t il_on;
  uint64_t il_whole_rows;
  uint64_t il_push_rows;
  uint64_t il_gap_ms;
  uint64_t il_share;
  uint64_t il_burst_max_ms;
  uint64_t il_reading;
  uint64_t il_queued;
  uint64_t keep_days;               // a conversation unused this many days is dropped (CONFIG keep_days)
  uint64_t extend;                  // the context past 1,048,576 tokens (CONFIG extend): 0 off, 1 on
  uint64_t ctx_limit;               // the longest context a request may use: the start window, 1,048,576 with extend 0
  uint64_t ranks;                   // the Sparks the engine runs on: each holds the same pool and the same disk tier
  uint64_t image_numbers;           // numbers the running requests' image rows hold now (each 819 rows; they are not in pool_held's conversations)
  // the Engram row cache, a borrower of the pool's memory (rank 0's; the cache's contents differ by rank, its size does not)
  uint64_t engram_cache_bytes;      // the cache's slots now, bytes (the display reservation's included)
  uint64_t engram_groups;           // groups of the pool its block holds
  uint64_t engram_pending_mib;      // the size a change not yet landed is going to (running, or waiting for memory or a back-off); 0: none
  uint64_t engram_lookups;          // rows looked up in the cache since the start
  uint64_t engram_hits;             //   and found
  uint64_t engram_lend_ok_total;    // changes of its size that landed
  uint64_t engram_lend_failed_total;  // that failed (the cache stayed at its old size)
  uint64_t lent_owed_groups;        // groups a borrower gave back that the pool could not make into numbers yet
  uint64_t engram_huge_pct;         // % of its block's resident bytes in huge pages at the last change's end
  uint64_t engram_evictions;        // rows the cache dropped to make room, since the start
  // the store's sizing rule and the memory watch (rank 0's; the store's size is every rank's)
  uint64_t store_numbers;           // numbers the store was sized to at the start, a whole number of groups of 64
  uint64_t mem_avail_min_bytes;     // the smallest of the four ranks' MemAvailable at the watch's last reading (0: no reading yet)
  uint64_t mem_avail_low_count;     // new lows under the memory --pool-free-gib leaves to the host, reported since the start
  uint64_t ids_host_bytes;          // the bytes of the server's token ids held in memory now (the rest are in the disk tier's list-3 pieces)
  uint64_t ids_file_sessions;       // conversations whose ids are in a file now
  uint64_t mem_avail_bytes[4];      // each rank's MemAvailable at the watch's last reading, rank order (0: none yet)
  // the pool's tenants (lend.h): the groups each holds, by id
  uint64_t tenant_groups[8];        // tenants 0-7: 0 the windows, 1 the Engram cache, 2 not assigned, 3 a work area, 4 the prefill's lent row buffers
  uint64_t tenant_models_groups;    // the groups of the models loaded while the engine runs (tenants 8-15), together
  // the cache conversation split (--kv-split cache; model/store_core.h)
  uint64_t kv_split;               // 1 when --kv-split cache is on
  uint64_t conv_split;             // conversations with a piece that is a quarter slot
  uint64_t quarter_slots;          // quarter slots in use
  uint64_t quarter_numbers;        // chunk numbers open as quarter numbers
  uint64_t ghost_numbers;          // free numbers that still hold a split piece's bytes (ghosts)
  uint64_t split_pieces_total;     // pieces split since the start
  uint64_t split_deferred_total;   // pieces a split left whole for want of a quarter number
  uint64_t revives_total;          // pieces a join took back from their ghosts (nothing crossed the ring)
  uint64_t joins_total;            // join commands that had a piece to bring back
  uint64_t join_bytes_total;       // bytes that came from the other three Sparks in joins
  uint64_t join_ns_total;          // time the engine thread spent in joins, ns
  uint64_t join_max_ns;            // the longest join command, ns
  uint64_t lend_busy_total;        // times a window or tenant change answered busy
  uint64_t join_short_total;       // joins that stopped for want of a number
  // the split cache's tiers (server/split_pace.h): L1 whole conversations, L2 quarter slots, L3 the SSD
  uint64_t split_level;            // the last pass's level: 0 none, 1 aging, 2 reclaim
  uint64_t split_pressure_pm;      // the pressure between the marks, thousandths
  uint64_t split_age_now_s;        // the idle age a conversation must have for a demotion now, seconds
  uint64_t split_demote_pps;       // pieces demoted a second over the last 10 s
  uint64_t l2_numbers;             // chunk numbers that hold quarter slots
  uint64_t l2_dropped_total;       // conversations given back from L2 to the SSD since the start
  // the imager (model/store_core.h)
  uint64_t clean_numbers;          // held numbers whose quarter image is on the SSD (an eviction gives them back writing nothing)
  uint64_t image_pending;          // image jobs queued, not yet settled
  uint64_t split_rides_total;      // rides of the image commands inside decoding runs
  uint64_t returns_read_total;     // pieces a return had to read from the SSD (the others were taken back from their ghosts)
  uint64_t image_waits_total;      // takes that waited for an image (a broken count: always 0)
  uint64_t split_reader_waits_total;  // at most: times a prompt was read alone while a request waited and images were pending (it waits for the reader's end; 0 is conclusive)
  // copy drafting's learner (DSGB10_COPY_ADAPT; rank 0's counts, every rank learns the same): proposals scored since the start and the
  // outcomes it holds, the first copy token right, copy rows verified and accepted, and the shared first-token chance by match
  // bucket (8-15, 16-31, 32-63, 64 and longer) in thousandths
  uint64_t copy_adapt;                // 1 when the gate learns, else 0 (and the others are 0)
  uint64_t copy_proposals_total;      // proposals the gate made (a proposal is scored a step later, unless that step is not the verify of it)
  uint64_t copy_scored_total;
  uint64_t copy_first_right_total;
  uint64_t copy_rows_verified_total;
  uint64_t copy_rows_accepted_total;
  uint64_t copy_chance_pm[4];
  uint64_t copy_failing_requests_total;  // requests that ended with 16 or more proposals scored and the first token right in under half of them
  // the expert re-route (CONFIG lossy): what is in force, and what was asked for (they differ while it waits for no request in flight)
  uint64_t lossy;       // 1 on, 0 off
  uint64_t lossy_want;  // 1 on, 0 off
  // a tenant's change that has not landed (the Engram cache's size, a window, the prefill loan): how long, and why
  uint64_t change_wait_ms;   // milliseconds since a wanted change was first not under way or landed; 0: none wanted
  uint64_t change_wait_why;  // low byte: 1 under way, 2 no room now, 3 refused or failed (asked again after 300 s), 4 answered busy; next byte: the tenant's id
  uint64_t moved_numbers_total;  // numbers the pool has moved below a cut for a tenant's change since the start
  // the held numbers by kind (pool_held, each number in one): the whole pool's; the same counts at or above the lend zone are in the engine's log only
  uint64_t held_running;         // on lines of requests in flight (a slot of the line holds a reservation)
  uint64_t held_idle;            // on idle lines
  uint64_t held_with_image;      // of stored conversations, their piece has an image on the SSD
  uint64_t held_without_image;   // of stored conversations, no image yet
  uint64_t held_unwritten;       // mapped ahead: no saved position in them yet
  uint64_t held_bookmarks;       // window and end bookmarks
  uint64_t held_image_rows;      // the running requests' image rows
  uint64_t held_shared;          // named by more than one conversation, bookmark or row
  // a standstill parks a request on the SSD and continues it
  uint64_t park_total;           // requests parked since the start
  uint64_t park_return_total;    // parked requests that went on from the SSD
  uint64_t ids_held_bytes;       // the server's token ids' buffers in memory, bytes (their capacity: the figure the ids cap holds;
                                 // ids_host_bytes stays the positions held x 4, comparable with earlier builds)
  // the image encoder on rank 0 since the start: its commands' own time (each block range's run, never a wait for pixels) and the
  // images it finished
  uint64_t encode_us_total;
  uint64_t encode_images_total;
  // the most encoder time (its commands' own, as encode_us_total) that ran between two steps of a decoding run since the start: the
  // longest the decoders were held up by the encoder alone in one slot, what a silence beside decoders may grant it (pull_serve_test
  // beside). With no decoding run it grows over every image until the next step
  uint64_t encode_gap_max_us;
  // the worker's time (ms of its own, on its green context's SMs) for the images encoded beside decode since the start: apart from
  // encode_us_total, which stays the encoder's time holding the decoders (in place); encode_images_total counts both
  uint64_t encode_beside_us_total;
  // the in-place time of the images encoded beside decode, by the encoder's cost model (vitsched::EncCost, learned from the in-place
  // encodes): what the acceptance rule grants for them (the decoders' rate x the encoder's own time)
  uint64_t encode_equiv_us_total;
  // image memory lent per request (protocol 9): the open leases, their bytes (F + E + W granted), the asks that wait, tenant 2's groups
  uint64_t leases_open, lease_bytes, lease_asks_waiting, lease_groups;
  // the SSD copies made in pauses (rest_*) and for short consumers (take_*): the pauses that wrote
  // something, their units, the time they added, the longest. Nothing is written during a decoding run.
  uint64_t rest_copies_total, rest_copy_units_total, rest_copy_us_total, rest_copy_max_us;
  uint64_t take_copies_total, take_copy_units_total, take_copy_us_total, take_copy_max_us;
  // conversations by their SSD copies: every piece with its copy; some pieces only
  uint64_t conv_written, conv_partly_written;
  // what the disk tier's lack cost since the start (model/store_core.h TierLoss): cache entries cut,
  // bookmarks dropped, conversations freed or giving their copies up.
  uint64_t tier_cut_pieces_total, tier_cut_bookmarks_total, tier_freed_total, tier_copies_given_total, tier_none_freed_total;
  // the images read back from the SSD cache since the start, instead of encoded (stored image results)
  uint64_t image_results_loaded_total;
};

static_assert(sizeof(FrameHeader) == 8);
static_assert(sizeof(HelloFe) == 8);
static_assert(sizeof(SubmitHeader) == 72);
static_assert(offsetof(SubmitHeader, temperature) == 32);
static_assert(offsetof(SubmitHeader, n_prompt) == 64);
static_assert(sizeof(HelloEngine) == 32);
static_assert(offsetof(HelloEngine, keep_positions) == 24);
static_assert(sizeof(TokensHeader) == 16);
static_assert(sizeof(TopLogprob) == 8);
static_assert(sizeof(ImageSpan) == 16);
static_assert(sizeof(DoneHeader) == 56);
static_assert(sizeof(SubmitPrefix) == 16);
static_assert(sizeof(DoneTail) == 16);
static_assert(offsetof(DoneHeader, queue_us) == 24);
static_assert(sizeof(Progress) == 16);
static_assert(sizeof(Wait) == 24);
static_assert(sizeof(Pull) == 16);
static_assert(sizeof(Caps) == 56);
static_assert(offsetof(Caps, lease_max_bytes) == 16);  // the v8 fields first: a kVersionPull front-end reads 16 bytes
static_assert(sizeof(Stage) == 40);
static_assert(sizeof(Staged) == 40);
static_assert(sizeof(StatsReq) == 8);
static_assert(sizeof(StatsFrame) == 8 + 8 * kStatsFields);
static_assert(offsetof(StatsFrame, pool_numbers) == 8);
static_assert(offsetof(StatsFrame, lines) == 8 + 8 * 11);
static_assert(offsetof(StatsFrame, keep_days) == 8 + 8 * 30);
static_assert(offsetof(StatsFrame, extend) == 8 + 8 * 31);
static_assert(offsetof(StatsFrame, ctx_limit) == 8 + 8 * 32);
static_assert(offsetof(StatsFrame, ranks) == 8 + 8 * 33);
static_assert(offsetof(StatsFrame, image_numbers) == 8 + 8 * 34);
static_assert(offsetof(StatsFrame, engram_cache_bytes) == 8 + 8 * 35);
static_assert(offsetof(StatsFrame, engram_huge_pct) == 8 + 8 * 43);
static_assert(offsetof(StatsFrame, engram_evictions) == 8 + 8 * 44);
static_assert(offsetof(StatsFrame, store_numbers) == 8 + 8 * 45);
static_assert(offsetof(StatsFrame, ids_file_sessions) == 8 + 8 * 49);
static_assert(offsetof(StatsFrame, mem_avail_bytes) == 8 + 8 * 50);
static_assert(offsetof(StatsFrame, mem_avail_bytes) + sizeof(StatsFrame::mem_avail_bytes) == offsetof(StatsFrame, tenant_groups));
static_assert(offsetof(StatsFrame, tenant_groups) == 8 + 8 * 54);
static_assert(offsetof(StatsFrame, tenant_models_groups) == 8 + 8 * 62);
static_assert(offsetof(StatsFrame, kv_split) == 8 + 8 * 63);
static_assert(offsetof(StatsFrame, copy_failing_requests_total) == 8 + 8 * 99);
static_assert(offsetof(StatsFrame, lossy) == 8 + 8 * 100);
static_assert(offsetof(StatsFrame, change_wait_ms) == 8 + 8 * 102);
static_assert(offsetof(StatsFrame, held_running) == 8 + 8 * 105);  // the held numbers by kind are fields 106 to 113
static_assert(offsetof(StatsFrame, park_total) == 8 + 8 * 113);
static_assert(offsetof(StatsFrame, ids_held_bytes) == 8 + 8 * 115);
static_assert(offsetof(StatsFrame, encode_us_total) == 8 + 8 * 116);
static_assert(offsetof(StatsFrame, encode_images_total) == 8 + 8 * 117);
static_assert(offsetof(StatsFrame, encode_gap_max_us) == 8 + 8 * 118);
static_assert(offsetof(StatsFrame, encode_beside_us_total) == 8 + 8 * 119);
static_assert(offsetof(StatsFrame, encode_equiv_us_total) == 8 + 8 * 120);
static_assert(offsetof(StatsFrame, leases_open) == 8 + 8 * 121);
static_assert(offsetof(StatsFrame, lease_groups) == 8 + 8 * 124);
static_assert(offsetof(StatsFrame, rest_copies_total) == 8 + 8 * 125);
static_assert(offsetof(StatsFrame, conv_written) == 8 + 8 * 133);
static_assert(offsetof(StatsFrame, tier_none_freed_total) == 8 + 8 * 139);
static_assert(offsetof(StatsFrame, image_results_loaded_total) + sizeof(StatsFrame::image_results_loaded_total) == sizeof(StatsFrame));
static_assert(sizeof(Config) == 8 + 8 * kConfigFields);
static_assert(offsetof(Config, lossy) == 8 + 8 * 15);
static_assert(offsetof(Config, test_loan_gate) == 8 + 8 * 16);

}  // namespace fe

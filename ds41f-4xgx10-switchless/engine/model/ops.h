// The runner's own small kernels: the glue between engine/kernels, engine/attn and engine/comm
// (embedding, unpacking all-gathers, Engram's gate, the head's local argmax).
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "comm/collectives.h"
#include "model/config.h"
#include "model/samp_rule.h"

#ifdef __CUDACC__
#define OPS_HD __host__ __device__
#else
#define OPS_HD
#endif

namespace model::ops {

using bf16 = __nv_bfloat16;

// What the host decides for a step, written to pinned memory before the launch (a ring of kInSlots,
// so the next step can be queued while one runs); step_in copies the next slot to device memory first
// thing, so one captured graph serves every step of its row count.
constexpr int kInSlots = 4;
constexpr int kDrafts = 7;       // DSpark's drafts per one-session pass AT MOST (dspark::kDraft; the pass runs dspark::draft_rows(): 5 unless DSGB10_DRAFT_MAX)
constexpr int kBatchDrafts = 5;  // the passes over several entries: drafts per entry (dspark::kDraftModel)
enum : int32_t { kSpecOff = 0, kSpecGiven = 1, kSpecVerify = 2 };
// How a spec step chooses the next step's drafts (StepIn::gate; spec.cu k_spec_next):
// - kGateThresh: draft j while survival[j - 1] >= thresh;
// - kGateRatio: the prefix of n drafts with the most expected tokens per ms,
//   (1 + survival[0] + .. + survival[n - 1]) / step_ms[n];
// - kGateMarginal: draft j while survival[j - 1] >= thresh * (step_ms[j] - step_ms[j - 1]), thresh then
//   being the tokens per ms of the steps so far.
enum : int32_t { kGateThresh = 0, kGateRatio = 1, kGateMarginal = 2 };
// Sessions (entries) in a step, at most: the lines the engine serves (docs/batching.md, B2; wide64: no longer kMaxRows). Every decoder is an entry
// of one run, so up to this many requests decode with no turns; each step takes as many of them as the cost table says (server/turns.h). A
// step of up to 16 entries runs the bodies it always ran. The control word has a cancel bit for each (server/ctl_word.h: bit 32 + k).
constexpr int kMaxSess = 32;
// The runner's kernels whose launch geometry holds the rows (sample's grid and posted bytes, fused.cu's block
// sizes) launch as they did before B4 up to kLowRows rows, and sized for the step's budget past them (row_budget below, as dsk's):
// a step of at most 8 rows runs the kernels and launches it ran.
constexpr int kLowRows = 8;
// 17 to 64 rows keep the instance of the 64-row step (kStdWideRows), a step of 65 to 96 rows the 96-row one (kMidWideRows), a step of 97
// to 128 rows the 128-row one: a 96 build runs every step of 64 rows or fewer on the sampler and the collectives it had, a 128 build every
// step of 96 rows or fewer, and a 64 build has no other.
constexpr int row_budget(int R) {
  return R <= kLowRows ? kLowRows : R <= kDecodeRows ? kDecodeRows : R <= kStdWideRows ? kStdWideRows : R <= kMidWideRows ? kMidWideRows : kMaxRows;
}
// Copy drafting (copy.h) appends rows to the chain's drafts: a session's drafts in a step, at most (copy::kMaxDrafts)
constexpr int kCopyDrafts = 7;
constexpr int kSessTok = 1 + kCopyDrafts;  // a session's rows in a spec step, at most: its bonus token and its drafts
static_assert(kSessTok <= kMaxSessRows, "a session's spec rows fit its rows of a step");
static_assert(kCopyDrafts >= kDrafts, "the chain's drafts are among a session's");
struct StepSamp {  // one session's sampling (model::Sampling)
  uint64_t seed;
  float temperature;  // 0: greedy
  float top_p;        // 1: off
  int32_t top_k;      // 0: off; the bit kSampGumbel (samp_rule.h) set: the session is on the Gumbel path
  int32_t n_top;      // top logprobs per row, 0..kTopLogprobs
  float ablit;        // the runtime abliteration on this session's rows (model/ablit.h): 0 off, 1 on
};
struct StepIn {
  int32_t tokens[kMaxRows];  // >= 0: the token; -1 - j: row j of the previous step's sample (decode
                             // queued before the previous step ended)
  int32_t pos[kMaxRows];
  int32_t slot[kMaxRows];  // row r's session slot (Model::use_slot), in every entry, so that a spec step's draft
                           // pass finds its session's in any of its rows; read only with Options::slots > 1
  int32_t sess[kMaxRows];  // row r's session within the step (0 .. nsess - 1), in every entry: its sampling is
                           // samp[sess[r]]
  uint64_t e_wait[2];  // Engram: the store's completion seq to wait for, per Engram layer
  int32_t rows;        // R
  int32_t nsess;       // the step's sessions (a batch step's; 1 otherwise)
  uint32_t step;       // the host's step number: where the sample goes, and its seq
  // speculative steps (spec.cu): kSpecGiven, the host's rows, every one final; kSpecVerify, the rows the
  // previous spec step chose (its last token, then the drafts it decided to verify)
  int32_t spec;
  float thresh;        // the next step verifies draft j while survival[j - 1] >= thresh (kGateThresh)
  int32_t max_drafts;  // and at most this many (0..kDrafts)
  int32_t pos_end;     // and its rows stay below this position
  int32_t force;       // >= 0: draft from this token, not the sampled one (teacher-forced diagnostics)
  int32_t probe[kDrafts];  // EXPERIMENT (Options::tree_probe): the path of the drafter's probe
  int32_t gate;        // kGateThresh, kGateRatio or kGateMarginal
  float step_ms[kCopyDrafts + 1];  // kGateRatio, kGateMarginal: the modelled ms of a step verifying n drafts
                                   // (n + 1 rows), its draft pass included; past kDrafts only copy drafting reads them
  StepSamp samp[kMaxSess];     // each session's sampling
  // Batch spec steps (spec.cu, docs/batching.md B3: drafts across sessions). Entry k (0 .. nsess - 1) is one
  // session; its rows are consecutive (sess[r] = k), its bonus token then its drafts. Read only when
  // sbatch = 1; the one-session path never reads them.
  int32_t sbatch;               // 1: a batch spec step (k_spec_in_batch's layout, verdicts per entry)
  int32_t sess_on[kMaxSess];    // entry k takes part in this step (the host writes it before every launch)
  int32_t sess_slot[kMaxSess];  // entry k's session slot
  int32_t scap[kMaxSess];       // entry k's drafts for the next step, at most (0..kBatchDrafts)
  int32_t spos_end[kMaxSess];   // entry k's rows stay below this position
  float sthresh[kMaxSess];      // entry k's threshold (kGateThresh)
  // night T2/T4: > 0: the next step's rows in all, at most (the entries' caps may sum past it); the gate then
  // keeps the drafts with the highest survival across the entries (lossless: only which drafts are verified)
  int32_t rbudget;
  // wide64: with rbudget > kDecodeRows, rows past kDecodeRows keep only drafts whose survival is at least this
  // (DSGB10_WIDE_SMIN; a row past 16 costs ~2.4 ms against ~3.7 ms a row at 16, so a draft must pay for it)
  float wsmin;
  // wide64: the gate's step-cost model (ms) by the rows R a step runs: R <= kDecodeRows: wcost[0] + wcost[1] R; a
  // wide bucket of Rb rows: wcost[2] + wcost[3] Rb (DSGB10_WIDE_COST; fit to serve's GPU ms by rows, 2026-11-05: 26, 2.1, 56, 1.6)
  float wcost[4];
  // copy drafting (copy.h): copy::mode()'s bits and the shortest match a proposal needs; 0: the step is as without it
  int32_t copy;
  int32_t copy_min;
  // the measured prices of the bodies past 96 rows (DSGB10_WIDE_PRICE, spec_batch.h wide_step_price): the full step's ms in the 112- and
  // the 128-row body over its ms in the 96-row body, at 24 sessions (wbig[0], [1]) and at 32 (wbig[2], [3]); zeros: the line of wcost
  float wbig[4];
  // Each entry's offset into the YaRN table (attn::Rope::roff; rope_offsets below), made where pos is made (the host's steps,
  // k_spec_in, k_spec_in_batch), for every entry, those past rows included.
  int32_t roff[kMaxRows];
  // Each entry's YaRN factor (16, 32 or 64), written by the host with slot and sess, in every entry (the entries past rows
  // repeat the last row's). A batch spec step lays its rows out on the device: there it is entry k's sess_fac[k].
  int8_t fac[kMaxRows];
  int8_t sess_fac[kMaxSess];
};
static_assert(sizeof(StepIn) % 4 == 0, "StepIn is copied word by word");

// StepIn::roff of every entry from pos and fac: 0 for an entry of factor 16 (it reads the table at its own positions); an
// entry e < rows of factor 32 or 64 reads its positions pos - 1 and pos at its two rows of the table's tail (attn.h
// rope_tail_off; tail: the table's first tail row), which the step writes first (attn::rope_tail); an entry past rows takes
// the last row's offset (its pos and fac are the last row's). False when an entry of factor 16 is at a position the table
// does not hold (the tail's rows or past them).
OPS_HD inline bool rope_offset_at(StepIn& d, int r, int tail) {  // entry r's (rope_offsets); false: factor 16 past the table
  const int R = d.rows < 1 ? 1 : d.rows > kMaxRows ? kMaxRows : d.rows;
  const bool lng = d.fac[r] == 32 || d.fac[r] == 64;
  d.roff[r] = lng ? ::attn::rope_tail_off(tail, r < R ? r : R - 1, d.pos[r]) : 0;
  return lng || d.pos[r] < tail;
}
OPS_HD inline bool rope_offsets(StepIn& d, int tail) {
  bool ok = true;
  for (int r = 0; r < kMaxRows; ++r) ok = rope_offset_at(d, r, tail) && ok;
  return ok;
}
// slot = *counter % kInSlots of ring -> dev, feedback tokens resolved from fb, ++*counter.
void step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* dev, cudaStream_t s);

// ---- sampling (sample.cu) ----
constexpr int kTopLogprobs = 20;  // top logprobs per row, at most
constexpr int kCand = 64;         // candidates per rank and row for top-k / top-p / top logprobs
constexpr int kOutSlots = 4;
constexpr int kProbeWords = 20 * kDrafts;  // sizeof(dspark::ProbeOut) / 4
struct SampleRow {
  int32_t token;
  float logprob;   // of token under softmax(logits / T) (T = 1 when greedy), before top-k / top-p
  float value;     // what won: the logit (greedy, top-k / top-p) or the Gumbel-perturbed logit / T
  uint32_t flags;  // kSampApprox: the kept candidates reached past the exactly known ones
};
enum : uint32_t { kSampApprox = 1 };
// One step's result in pinned memory (a ring of kOutSlots, by StepIn::step), the same on every rank. Its
// rows are the step's, up to kMaxRows (a batch step's) or kMaxSessRows (one session's).
struct SampleOut {
  uint32_t seq;  // StepIn::step + 1, written last
  uint32_t ctl;  // rank 0's control word as the step read it: its low half (the high half is ctl_hi, at the end of the struct)
  int32_t rows;  // rows of row[]: the step's rows; a verify step's: the tokens it emits (accepted drafts,
                 // then the token after them), row[j] and top_*[j] from row j's distribution
  int32_t n_top;  // the most top logprobs of any session; row r has its own session's n_top
  SampleRow row[kMaxRows];
  int32_t top_id[kMaxRows][kTopLogprobs];  // the n_top most likely ids, logprobs as SampleRow's
  float top_lp[kMaxRows][kTopLogprobs];
  // speculative steps: this step's rows, the next step's (the device's choice), the draft pass
  int32_t pos0, step_rows;
  int32_t next_pos0, next_rows;
  int32_t next_tok[kMaxRows];
  int32_t drafts[kDrafts];
  float survival[kDrafts];
  float cf[16];  // stack4: the confidence MLP's inputs of this draft pass (shipped logits, margins, log p1; 5 each)
  uint32_t probe[kProbeWords];  // EXPERIMENT (Options::tree_probe): the draft pass's dspark::ProbeOut
  // Batch spec steps (StepIn::sbatch): entry k's rows of this step and the device's choice for its next
  int32_t sess_row0[kMaxSess], sess_step_rows[kMaxSess];  // its rows: row[sess_row0 .. sess_row0 + sess_step_rows)
  int32_t sess_rows[kMaxSess];  // of them, the tokens it emits (accepted drafts, then the token after them)
  int32_t sess_pos0[kMaxSess];  // its first row's position
  int32_t next_srows[kMaxSess], next_spos0[kMaxSess];  // its rows of the next step (0: it was off this step)
  int32_t next_stok[kMaxSess][kSessTok];
  // copy drafting with the learner (copy::kAdapt), written by the gate every step: copy_obs[k] one packed word for entry k
  // (copy.h pack_obs: the outcome taken from its last proposal, the rows it verified and kept, the conversation's ratio), a
  // one-session step uses entry 0; copy_chance the shared first-token chance by match bucket in 1/65535.
  uint32_t copy_obs[kMaxSess];
  uint32_t copy_chance[4];
  uint32_t ctl_hi;  // the control word's high half (the entries' cancel bits, server/ctl_word.h); a new field goes at the end
};
// The device's side of speculative steps (spec.cu), in device memory: what a spec step's sampling
// decided, and the rows of the verify step after it.
struct SpecState {
  int32_t count, pos0;  // the step's final rows: positions pos0 .. pos0 + count - 1
  int32_t bonus;        // the token after them (what the next draft pass starts from)
  int32_t next_rows, next_pos0;
  int32_t next_tok[kMaxRows];
};

// The step's sampling for rows [0, in->rows) of this rank's logits [R][32320] (global ids from vocab0),
// fused with its collective: every rank sends, per row, its max, partition sum, Gumbel winner and
// (for top-k / top-p / top logprobs) its best <= kCand logits; every rank then picks the same token:
// greedy (ties to the lowest id), Gumbel-max over the whole vocabulary (temperature only), or
// temperature -> top-k -> top-p over the candidates' union with one uniform from (seed, position). Each
// row by its own session's parameters, samp[sess[r]].
// Rank 0 also sends *ctl (the 64-bit control word in host memory, read when the kernel runs), which comes back in SampleOut::ctl (low half)
// and ::ctl_hi (high half).
// Out: outs[in->step % kOutSlots] and the tokens in fb [kMaxRows] (device, the next step's feedback).
// Spec steps (in->spec, ss given): the draft in row j + 1 of a verify step is accepted when it is row j's
// sample. Greedy, that is the longest matching prefix; sampled, it is speculative sampling with the
// draft as a one-hot proposal q: accepting with probability min(1, p(d) / q(d)) = p(d) and else drawing
// from p without d is the same law as drawing from p and accepting when the draw is d, and the draw is
// the non-speculative sampler's (noise from the seed and position), so the tokens are its tokens. The
// step's final rows and the token after them go to ss and row[] (SampleOut::rows); the step is
// published later, after its draft pass (spec.cu).
// max_rows (kLowRows, kDecodeRows, kStdWideRows or, in a 96 or 128 build, kMidWideRows and kMaxRows: row_budget): the grid, a block per row, and the bytes each
// rank posts; the step's rows must not exceed it (a captured launch serves every step of its graph: the one-session spec graph's
// kLowRows, a batch graph body's row_budget of its rows).
void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint64_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss = nullptr,
            int max_rows = kDecodeRows);
// The sampler of a wide step (16 blocks of 1,024 threads up to 96 rows, 32 at 97 to 128) waits until every block has posted, so all its
// blocks must be resident at once. sample_resident_room: for each of this build's wide instances, the blocks an IDLE GPU holds at once
// (blocks an SM x SMs) less its grid (an idle-GPU bound: what may run beside the sampler is in docs/wide64.md, none of it waits on it); the least of them (>= 0: every grid fits), what names that instance. sample_check_resident ends
// the start when it is negative (server/main.cpp, every rank). resident_room is the same arithmetic for any kernel (the tests' control:
// an over-large grid must come out negative).
int resident_room(const void* kernel, int threads, int grid);
int sample_resident_room(char* what = nullptr, size_t len = 0);
void sample_check_resident();

// The embedding lookup, by vocabulary rows (common/embed_shard.h). embed_part: slot [R][5120] = this rank's part of each
// row: the table's row `tokens[r]` where this rank's shard (rank * kVocabPart ..) holds it, bf16 -0.0 elsewhere; an id
// outside [0, kVocab) stops the kernel. The caller sums the slots over the ranks (all-reduce, in place). embed_fan:
// x [R][4][5120] = the summed rows in every copy; pre_mix [R][4] = (1, 0, 0, 0).
void embed_part(const bf16* shard, int rank, const int* tokens, int R, bf16* slot, cudaStream_t s);
void embed_fan(const bf16* rows, int R, bf16* x, float* pre_mix, cudaStream_t s);
// Prefill's form: part [4 quarters][rq][5120] for a chunk of M rows whose ids are tokens [0, M): row i = q * rq + t goes
// to rank q at its row t; embed_send writes row i where this rank's shard holds its token (the rest of part is not read).
// The all-to-all (rows = rq) then lands rank k's rows for this rank's at recv [k][rq]; embed_pick: x [n][4][5120] from
// the owner's slot for each of this rank's rows (tokens + r0), pre_mix [n][4] = (1, 0, 0, 0).
void embed_send(const bf16* shard, int rank, const int* tokens, int M, bf16* part, cudaStream_t s);
void embed_pick(const bf16* recv, int rq, const int* tokens, int n, bf16* x, float* pre_mix, cudaStream_t s);
// vision: rows [R][kDim] (bf16, may be pinned host memory) into the 4 hc copies of x's first R rows
void inject_rows(const bf16* rows, int R, bf16* x, cudaStream_t s);

// The attention input projections' all-gather. Each rank's block (bytes_per_rank) is
// [qa R x 320 bf16 | kv R x 128 bf16 | ckv R x 128 f32 | csc R x 128 f32]; ncomp = 0 (no compressor),
// 1 (ckv only, ratio 1) or 2 (ckv and csc). Out: qa [R][1280], kv [R][512], ckv/csc [R][512].
size_t attn_pack_bytes(int R, int ncomp);
inline constexpr int kMixStride = 32;  // floats per row of a block of mix partials (25 used)
void unpack_attn(const uint8_t* gath, int R, int ncomp, bf16* qa, bf16* kv, float* ckv, float* csc, cudaStream_t s);
// The router logits' all-gather [4][R][96] -> [R][384].
void unpack_gate(const float* gath, int R, float* logits, cudaStream_t s);
void f32_to_bf16(const float* in, bf16* out, int n, cudaStream_t s);

// Engram. rows: the all-gathered row segments; off [R][24] byte offsets of each cell's 264-byte record.
// -> xq [R][6144] e4m3, xs [R][192] ue8m0: the dequantised rows' exact act_quant equivalent.
void engram_pack(const uint8_t* rows, const uint32_t* off, int R, uint8_t* xq, uint8_t* xs, cudaStream_t s);
// This rank's share of the gate: per row the 4 partial dots sum(h * w * key) and key sums of squares
// over its 1280 columns of each copy, then its 1280 value columns (kEngramPartBytes per row).
// kv [R][6400] from wkv; w [4][5120] = q_weight * k_weight (fp32).
void engram_partial(const bf16* x, const bf16* kv, const float* w, int rank, int R, uint8_t* out, cudaStream_t s);
// y = bf16(h + gate * value) from the gathered parts [4][R][kEngramPartBytes]; y may alias x.
void engram_combine(const bf16* x, const uint8_t* gath, int R, bf16* y, cudaStream_t s);

// ---- collectives fused with their neighbours (fused.cu) ----
// Each is a PDL launch: it waits (griddepcontrol.wait) for the kernel before it, posts its
// contribution, lets the next launch start loading weights, then waits for the other ranks.
// A sublayer's all-reduce and what follows it: sub = bf16(sum of the four partials in rank order)
// (part: bf16 [R][5120], or fp32 with f32 = true, as allreduce_bf16 / allreduce_f32 + f32_to_bf16);
// stream = attn::hc_post(sub, res, post, comb) [R][20480]; then optionally the next sublayer's input
// before its norm, yraw = attn::hc_pre(stream, pre) without norm_w, and sub itself. Bit-identical to
// the separate kernels.
// hide (one row only): the launch asks for the large-shared carveout and has 32 + one item a thread (64
// threads) instead of the 8-row block, so the next weight kernel's CTAs fit beside it and its ring
// fills while the contributions travel (DSK_AMOE). Each item's arithmetic is the same: the same bits.
void allreduce_hc(const comm::DevChannel& ch, const void* part, bool f32, int R, const bf16* res, const float* post,
                  const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s,
                  bool hide = false);
// allreduce_hc's outputs (stream, yraw and sub, all three written) by the bulk chain, for a wide step (DSGB10_WIDE_AR):
// comm::allreduce_bulk_bf16 / allreduce_bulk_f32 (each quarter reduced on one rank, then all-gathered: 1.5 times the payload
// instead of 3) and the separate attn::hc_post and attn::hc_pre. The same sums in the same order and the same arithmetic,
// so the same bits as allreduce_hc. mode 1: fp32 partials are all-reduced into sums (fp32 [R][5120]; may be part itself)
// and rounded to bf16 by f32_to_bf16; mode 2: each reduced quarter is rounded to bf16 on the rank that sums it, before the
// all-gather (comm::allreduce_bulk_f32_bf16: 2 bytes an element on the wire, sums unused, part and sub must not overlap).
// bf16 partials ignore mode and sums. R * 5120 elements must make a multiple of 128 bytes.
void allreduce_hc_bulk(const comm::DevChannel& ch, const void* part, bool f32, int mode, int R, const bf16* res,
                       const float* post, const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub,
                       float* sums, cudaStream_t s);
// allreduce_hc with the sublayer's mixes riding along (single-pass mHC needs them only here): chunks
// [nchunks][R][25] is attn::hc_project of this rank's copy (columns [5120 rank, 5120 rank + 5120) of
// res); their sum in chunk order is sent with part, the four ranks' sums are added in rank order, and
// attn::hc_finish's arithmetic (scale [3], base [24]) gives pre, post and comb [R][4|4|16], written out
// and used as allreduce_hc uses its inputs. 128 bytes more per row; fixed order, so bit-identical on
// every rank.
void allreduce_hc_mix(const comm::DevChannel& ch, const void* part, bool f32, int R, const float* chunks, int nchunks,
                      const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                      bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s);
// comm::allgather of the attention pack (attn_pack_bytes(R, ncomp) per rank) and unpack_attn in one.
void allgather_attn(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, bf16* qa, bf16* kv, float* ckv,
                    float* csc, cudaStream_t s);
// The same with the attention's mixes riding along (allreduce_hc_mix's mix partials, for a sublayer whose
// mixes are wanted before its all-reduce): chunks [nchunks][R][25], attn::hc_project of this rank's copy,
// summed in chunk order, follow the pack; mix [4][R][kMixStride] gets the four ranks' sums, for mix_ranks.
void allgather_attn_mix(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, const float* chunks,
                        int nchunks, bf16* qa, bf16* kv, float* ckv, float* csc, float* mix, cudaStream_t s);
// A sublayer's mixes by a collective of their own, for a side stream whose work can overlap the sublayer
// (one block, no PDL; it must be the only collective between the one before it and the one after it,
// e.g. forked after the previous all-reduce and joined before the sublayer's own): chunks as in
// allreduce_hc_mix, pre, post and comb out, bit for bit allreduce_hc_mix's.
void mix_allreduce(const comm::DevChannel& ch, const float* chunks, int nchunks, int R, const float* scale,
                   const float* base, float* pre, float* post, float* comb, cudaStream_t s);
// DSGB10_MIX_SPLIT (model.cu ffn, steps of 1..kDecodeRows rows): mix_allreduce in two kernels on the side stream, so that every rank posts
// when its hc_project ends and mix_finish's one block waits on its SM only for the spread of the four ranks' hc_project ends, not for a
// post that comes only when another rank's experts' up kernel frees an SM. hc_project_post is attn::hc_project of this
// rank's copy of the stream (columns [5120 rank, +5120); fn and fn_ld as there) into chunks, whose last block sums them in chunk order
// and posts them as the next collective, without waiting (no PDL, forked after the attention's all-reduce has ended); mix_finish, right
// after it on the same stream, waits for every rank's sums (posted by their hc_project too), works out pre, post and comb and consumes
// the collective: mix_allreduce's second half. Bit for bit hc_project + mix_allreduce (coll_tests posted); the FFN's all-reduce after
// the join is the unchanged allreduce_hc. hc_project_post checks everything mix_finish and the all-reduce would refuse, before it posts.
void hc_project_post(const comm::DevChannel& ch, const bf16* stream, int R, const float* fn, int rank, float* chunks, cudaStream_t s,
                     int fn_ld = 0);
void mix_finish(const comm::DevChannel& ch, int R, const float* scale, const float* base, float* pre, float* post, float* comb,
                cudaStream_t s);
// pre, post and comb [R][4|4|16] from allgather_attn_mix's mix: the ranks' sums added in rank order and
// attn::hc_finish's arithmetic, bit for bit what allreduce_hc_mix makes of the same partials. One block;
// no PDL (a side-stream kernel).
void mix_ranks(const float* mix, int R, const float* scale, const float* base, float* pre, float* post, float* comb,
               cudaStream_t s);

// x[i] = bf16(x[i]) in place (fp32 GEMM outputs that model.py computes in bf16).
void round_bf16(float* x, size_t n, cudaStream_t s);
// pos[i] = p0 + i, i < n.
void iota(int* pos, int p0, int n, cudaStream_t s);

// q_weight * k_weight in fp32 ([4][5120] bf16 each).
void mul_bf16(const bf16* a, const bf16* b, float* out, int n, cudaStream_t s);

// Spin until *flag == *seq (flag: host memory written by another agent, e.g. the Engram store's worker).
void wait_seq(const uint64_t* flag, const uint64_t* seq, cudaStream_t s);

}  // namespace model::ops

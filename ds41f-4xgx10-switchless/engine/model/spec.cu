// DSpark in the decode loop (spec.h, model.h, DESIGN.md decision 7, engine/dspark/README.md).
//
// A spec step is one graph: spec_in (the step's rows: the host's, or the ones the step before chose), a
// switch over the row count whose body R - 1 runs R rows through the model (main_hidden at the inputs
// of layers 37-39 on the way), the sampling (a verify step also judges each draft by the sample of the
// row before it), the draft module's accept of the step's final rows and its draft from the token after
// them, and spec_next, which picks the next step's drafts by the confidence head's survival and publishes
// the step. The device decides the next step's rows, tokens and positions, so the host queues it before
// this one ends; every rank decides the same from the same bits.
#include "model/spec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <ctime>

#include "model/copy_dev.h"
#include "model/exact_rule.h"
#include "model/nvtx.h"
#include "model/prefill.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

namespace detail {

// wide64 (docs/wide64.md): DSGB10_WIDE=W (kDecodeRows < W <= kMaxRows) lets batch spec steps reach W rows through the
// wide bodies; unset or <= kDecodeRows: the steps stay within kDecodeRows (the build of before wide64). kMaxRows is the build's
// (64; 96 with DSK_WIDE_ROWS=96: bodies of 80 and 96 rows; 128 with DSK_WIDE_ROWS=128: and of 112 and 128 rows); a W above it is the
// build's limit, said at the start.
int spec_wide_rows() {
  static const int w = [] {
    bool clamped = false;
    const int v = exact::wide_rows(getenv("DSGB10_WIDE"), kDecodeRows, kMaxRows, &clamped);
    if (clamped)
      std::fprintf(stderr, "batch steps: DSGB10_WIDE=%s is above this build's %d rows (DSK_WIDE_ROWS): the limit in force is %d\n",
                   getenv("DSGB10_WIDE"), kMaxRows, v);
    return v;
  }();
  return w;
}
int spec_row_cap() { return spec_wide_rows() ? spec_wide_rows() : kDecodeRows; }
// DSGB10_WIDE_PRICE: the measured prices of the bodies past 96 rows (R112/R96 and R128/R96 at 24 sessions, then at 32; zeros: off, the
// default: the step table then reads the 96-row figures for the limits of 112 and 128, as measured). Read once.
struct BatchTrim {
  int trim16;
  float tc0, tc1;
};
// DSGB10_WIDE_COST (the wide gate's cost model; default 26,2.1,56,1.6) and DSGB10_WIDE_SMIN (drafts below it never take a row past 16;
// default 0), read once: every rank fills its own batch StepIn from them, so the four must agree (wide_agree_settings).
const std::array<float, 4>& wide_cost() {
  static const std::array<float, 4> wc = [] {
    std::array<float, 4> c{26.f, 2.1f, 56.f, 1.6f};
    if (const char* e = getenv("DSGB10_WIDE_COST")) std::sscanf(e, "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]);
    return c;
  }();
  return wc;
}
float wide_smin() {
  static const float wsmin = getenv("DSGB10_WIDE_SMIN") ? (float)atof(getenv("DSGB10_WIDE_SMIN")) : 0.f;
  return wsmin;
}
// DSGB10_BATCH_TRIM (trim16) and DSGB10_BATCH_TRIM_COST (tc0, tc1; default 24, 2.2): the batch gate's trim of steps within 16 rows,
// captured into each rank's gate graph, read once.
const BatchTrim& batch_trim() {
  static const BatchTrim t = [] {
    BatchTrim b{0, 24.f, 2.2f};
    b.trim16 = getenv("DSGB10_BATCH_TRIM") ? atoi(getenv("DSGB10_BATCH_TRIM")) : 0;
    if (const char* e = getenv("DSGB10_BATCH_TRIM_COST")) std::sscanf(e, "%f,%f", &b.tc0, &b.tc1);
    return b;
  }();
  return t;
}
const std::array<float, 4>& wide_price() {
  static const std::array<float, 4> wb = [] {
    std::array<float, 4> c{0.f, 0.f, 0.f, 0.f};
    if (const char* e = getenv("DSGB10_WIDE_PRICE"); e && *e) {
      if (std::sscanf(e, "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]) != 4 || !(c[0] >= 1.f && c[1] >= 1.f && c[2] >= 1.f && c[3] >= 1.f))
        die("DSGB10_WIDE_PRICE=%s: four ratios of at least 1 (the 112- and 128-row bodies' ms over the 96-row body's, at 24 and 32 sessions)", e);
      std::fprintf(stderr, "batch steps: the bodies of 112 and 128 rows priced by the measured table (DSGB10_WIDE_PRICE=%g,%g,%g,%g)\n", c[0], c[1],
                   c[2], c[3]);
    }
    return c;
  }();
  return wb;
}
// wide64: DSGB10_DRAFT1=T (> dspark::kBatchEnts): batch steps of T or more entries draft them in one pass
int draft1_min() {
  static const int t = [] {
    const char* e = getenv("DSGB10_DRAFT1");
    const int v = e ? atoi(e) : 0;
    return v > dspark::kBatchEnts ? std::min(v, (int)dspark::kWideEnts) : 0;
  }();
  return t;
}

namespace {

// DSGB10_ACCEPT_ALL=1: a batch step's accepts as one Draft::accept_all over the entries on, at the start of each body of the draft
// passes' switch (body S - 1: S entries), in place of an accept an entry under its own if node; the drafts, windows and anchors are
// the same bytes (dspark.h AcceptAll). Unset or any other value: an accept an entry (the graph of before). Read once.
// With it, --bgraph-noif has no accepts an entry to run without if nodes (accept_all is inside the passes' bodies either way);
// --bgraph-check is unchanged (its accepts an entry after the pass write the same bytes again).
bool accept_all_on() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_ACCEPT_ALL");
    return e && std::strcmp(e, "1") == 0;
  }();
  return on;
}

constexpr int kSegs = dspark::kMaxGatherSegs;
struct GatherArgs {
  dspark::GatherSeg s[kSegs];
  uint32_t off[kSegs];  // the segment's bytes in a rank's block
  uint32_t total;       // a rank's block, rounded up to 16 bytes
  int n;
};

// this rank's rows of each segment into its block (4-byte words)
__global__ void k_gather_pack(GatherArgs a, uint32_t* send) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4);
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * words; t += gridDim.x * blockDim.x) {
      const int r = t / words, k = t % words;
      send[(a.off[i] + r * g.width) / 4 + k] =
          reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
    }
  }
}
// every rank's block into place: dst + r * dst_ld + q * width <- rank q's row r
__global__ void k_gather_unpack(GatherArgs a, const uint32_t* recv) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per = g.rows * words;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < kRanks * per; t += gridDim.x * blockDim.x) {
      const int q = t / per, r = t % per / words, k = t % words;
      reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] =
          recv[(q * a.total + a.off[i] + r * g.width) / 4 + k];
    }
  }
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// The step's input (as ops::step_in), a verify step's rows, tokens and positions from the spec state, every entry's
// offset into the YaRN table (ops::rope_offset_at, a thread an entry after thread 0's rows; rtail: the table's first tail row); then the switch's value, the row
// count - 1.
// stack4: cert_bodies > 0: the certified bodies follow the plain ones; a step takes them when every row's session is
// greedy and asks no top logprobs (the sampler then needs the argmax alone); with cert_samp also when it samples with
// the temperature alone, up to 1 (no top-k or top-p: the sampler needs the Gumbel-max winner alone; above 1 the scores
// flatten and more of the head survives the bound).
// Long copy steps (xmask != 0, copy_run.h): a verify step of more than 8 rows takes the exact body of its bucket (body xbase + the
// number of exact buckets below it; a bucket with no body takes the next one up, its pad rows copies of the last row's token so that
// they add no experts).
__global__ void k_spec_in(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                          cudaGraphConditionalHandle h, int cert_bodies, int cert_samp, int xmask, int xbase, int rtail) {
  constexpr int n = sizeof(ops::StepIn) / 4;
  static_assert(sizeof(ops::StepIn) % 4 == 0, "StepIn");
  const uint32_t slot = *counter % ops::kInSlots;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    reinterpret_cast<uint32_t*>(d)[i] = reinterpret_cast<const volatile uint32_t*>(ring + slot)[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (d->spec == ops::kSpecVerify) {
      const int R = ss->next_rows;
      d->rows = R;
      const int32_t pad = xmask && R > copy::kStepRows ? ss->next_tok[R - 1] : 0;
      for (int r = 0; r < kMaxRows; ++r) {
        d->tokens[r] = r < R ? ss->next_tok[r] : pad;
        d->pos[r] = ss->next_pos0 + min(r, R - 1);
      }
    }
    *counter += 1;
    int cv = 0;
    if (cert_bodies > 0) {
      bool ok = d->rows >= 1 && d->rows <= cert_bodies;
      for (int r = 0; ok && r < d->rows; ++r) {
        const ops::StepSamp& sp = d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)];
        ok = ops::cert_row_ok(sp.n_top, sp.temperature, sp.top_p, sp.top_k, cert_samp != 0);
      }
      if (ok) cv = cert_bodies;
    }
    unsigned body = (unsigned)(d->rows - 1 + cv);
    if (xmask && d->rows > copy::kStepRows) {
      int b = copy::bucket_of_rows(d->rows);
      while (b < copy::kBucket64 && !((xmask >> b) & 1)) ++b;  // the last bucket with an exact body (a copy step stays within 64 rows)
      int j = 0;
      for (int i = 0; i < b; ++i) j += (xmask >> i) & 1;
      body = (unsigned)(xbase + j);
    }
    cudaGraphSetConditional(h, body);
  }
  __syncthreads();  // thread 0 has made the rows and positions: every entry's offset into the YaRN table, a thread an entry
  for (int r = threadIdx.x; r < kMaxRows; r += blockDim.x) {
    const bool rok = ops::rope_offset_at(*d, r, rtail);
#ifdef DSGB10_DEV
    if (!rok) __trap();  // an entry of factor 16 past the table's positions
#else
    (void)rok;
#endif
  }
}

// ---- long copy steps (copy_run.h) ------------------------------------------------------------------------------
// The one-session step's accept of its final rows when it may hold more than kMaxAcc of them: the last kMaxAcc go first (acc: count,
// pos0, row0; the draft pass's anchor is the last final row), the rows before them follow in chunks of kMaxAcc in a loop (lp: count,
// pos0, row0, a dummy anchor, -, rows done, -, -, then the slot table of the chunk).
__device__ __forceinline__ bool run_chunk(const ops::StepIn* in, const ops::SpecState* ss, int* lp) {
  const int done = lp[5];
  const int left = ss->count - dspark::kMaxAcc - done;
  if (left <= 0) return false;
  const int n = min(left, (int)dspark::kMaxAcc);
  lp[0] = n, lp[1] = ss->pos0 + done, lp[2] = done;
  for (int j = 0; j < dspark::kMaxAcc; ++j) lp[8 + j] = in->slot[0];
  lp[5] = done + n;
  return true;
}
__global__ void k_run_acc(const ops::StepIn* in, const ops::SpecState* ss, int* acc, int* lp, cudaGraphConditionalHandle hw) {
  if (threadIdx.x != 0) return;
  const int c = ss->count, over = c > dspark::kMaxAcc ? c - dspark::kMaxAcc : 0;
  acc[0] = c - over, acc[1] = ss->pos0 + over, acc[2] = over;
  lp[5] = 0;
  cudaGraphSetConditional(hw, run_chunk(in, ss, lp) ? 1u : 0u);
}
__global__ void k_run_next(const ops::StepIn* in, const ops::SpecState* ss, int* lp, cudaGraphConditionalHandle hw) {
  if (threadIdx.x != 0) return;
  cudaGraphSetConditional(hw, run_chunk(in, ss, lp) ? 1u : 0u);
}
// An exact body's rows' ratio-2 projections and scores (block r: row r) into save [2][kMaxRows][kHead].
__global__ void k_copy_save(const float* kv, const float* sc, float* save) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
    save[(size_t)r * kHead + c] = kv[(size_t)r * kHead + c];
    save[((size_t)kMaxRows + r) * kHead + c] = sc[(size_t)r * kHead + c];
  }
}
// After the verdicts of a step of more than kDecodeRows rows: each ratio-2 carry holds its last 16 rows by position, the rejected ones
// among them; the step's last 16 final rows go back in, so that the next step's first row finds the projection of the position
// before it. Block (j, y): the final row count - 1 - j, kv source y. carry: the three sources' kv and score, a unit `stride` floats.
struct CopyCarry {
  float* kv[3];
  float* sc[3];
  size_t stride;
};
__global__ void k_run_repair(const ops::StepIn* in, const ops::SpecState* ss, const float* save, CopyCarry carry) {
  const int j = blockIdx.x, y = blockIdx.y;
  if (in->rows <= kDecodeRows) return;
  const int q = ss->count - 1 - j;
  if (q < 0) return;
  const int slot = (ss->pos0 + q) & 15;
  const float* sv = save + (size_t)y * 2 * kMaxRows * kHead;
  float* dkv = carry.kv[y] + (size_t)in->slot[0] * carry.stride + (size_t)slot * kHead;
  float* dsc = carry.sc[y] + (size_t)in->slot[0] * carry.stride + (size_t)slot * kHead;
  for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
    dkv[c] = sv[(size_t)q * kHead + c];
    dsc[c] = sv[((size_t)kMaxRows + q) * kHead + c];
  }
}

#ifdef DSGB10_DEV
// stack4 (DSGB10_MH_DUMP, data collection only; development builds): the step's rows of main_hidden (the rejected rows' too)
// into the pinned ring's slot of this step, for the host to write out (cmd.cpp).
__global__ void k_mh_dump(const uint16_t* mh, const ops::StepIn* in, uint16_t* buf) {
  const int r = blockIdx.x;
  if (r >= in->rows) return;
  uint16_t* d = buf + ((size_t)(in->step % ops::kOutSlots) * kMaxSessRows + r) * dspark::kMainK;
  const uint16_t* s = mh + (size_t)r * dspark::kMainK;
  for (int i = threadIdx.x; i < dspark::kMainK; i += blockDim.x) d[i] = s[i];
}
#endif

// DSGB10_DRAFT_DYN=L: which draft pass this step runs: the long block (DSGB10_DRAFT_MAX rows) after a step that accepted at
// least L drafts (the text is being predicted well), else the model's own rows. With copy rows on (long steps' cursor kept) the
// block does not run while a cursor is live at the bonus (copy::block_runs, copy_run.h): the cursor as the step before left it,
// walked over this step's tokens as k_spec_next will walk it. A match that only k_spec_next finds afterwards is not seen here.
__global__ void k_spec_dyn(const ops::StepIn* in, const ops::SpecState* ss, copy::Args cp, cudaGraphConditionalHandle h, int L) {
  if (threadIdx.x != 0) return;
  const int accepted = ss->count - 1;
  bool run = accepted >= L;
  if (run && cp.dev && (in->copy & copy::kRows)) {
    const int uidx = min(max(in->slot[0], 0), copy::kMaxUnitsCopy - 1);
    const copy::Unit& u = cp.dev->unit[uidx];
    if (u.cap > 0)
      run = copy::block_step(cp.dev->run[uidx], u, in->spec == ops::kSpecVerify, ss->pos0, in->tokens, ss->count, ss->bonus, L);
  }
  cudaGraphSetConditional(h, run ? 1u : 0u);
}

// After the draft pass: the drafts the next step verifies, by the gate (ops.h; at most max_drafts, its
// rows below pos_end); then the step is published.
//
// Copy drafting (copy.h; cp.dev non-null, in->copy set): the step's tokens go into the unit's history first, then the
// proposal after the chain's k kept drafts is looked up and, in rows mode, the rows the gate keeps follow the chain's.
__global__ void k_spec_next(const ops::StepIn* in, ops::SpecState* ss, const int* drafts, const float* surv,
                            ops::SampleOut* outs, const float* cf, copy::Args cp) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  const int P = ss->pos0 + ss->count;
  const int maxk = min(min(ops::kDrafts, in->max_drafts), in->pos_end - 1 - P);
  int k = 0;
  if (in->gate == ops::kGateRatio) {
    // a step emits 1 + its accepted drafts, and d_1 .. d_n are all accepted with probability survival[n - 1]
    float e = 1.f, best = 1.f / in->step_ms[0];
    for (int n = 1; n <= maxk; ++n) {
      e += surv[n - 1];
      const float r = e / in->step_ms[n];
      if (r > best) best = r, k = n;
    }
  } else if (in->gate == ops::kGateMarginal) {
    while (k < maxk && surv[k] >= in->thresh * (in->step_ms[k + 1] - in->step_ms[k])) ++k;
  } else {
    while (k < maxk && surv[k] >= in->thresh) ++k;
  }
  int n_copy = 0;
  int32_t ctok[copy::kMaxDrafts] = {};
  int n_long = 0;  // long copy steps: the drafts of a step of 29..32 or 57..64 rows, taken from the unit's cursor (copy_run.h)
  int32_t ltok[copy::kMaxLong];
  if (cp.dev && in->copy) {
    const int uidx = min(max(in->slot[0], 0), copy::kMaxUnitsCopy - 1);
    copy::Unit& u = cp.dev->unit[uidx];
    // the learner: every gate run writes the unit's record whole (no proposal: m = 0) and this step's word for the host
    copy::UnitLearn* ul = (in->copy & copy::kAdapt) ? &cp.dev->ul[uidx] : nullptr;
    copy::Taken tk;
    copy::Pend pd{};
    int m = 0;
    copy::Match mt;
    if (u.cap > 0) {
      copy::append_step(u, ss->pos0, ss->count, in->tokens, ss->bonus);
      if (ul) {  // what came of the last proposal scores the unit's counts before this step's gate reads them
        tk = copy::outcome(ul->pend, in->spec == ops::kSpecVerify, in->force, ss->pos0, ss->count, ss->bonus);
        copy::sess_apply(ul->sess, cp.dev->learn, tk);
      }
      const int ltop = (in->copy & copy::kRows) ? copy::long_top(in->copy) : 0;
      if (ltop > 0)  // the cursor walks this step's tokens, the ladder takes its verdict, and a long step may follow
        n_long = copy::run_step(cp.dev->run[uidx], u, in->spec == ops::kSpecVerify, ss->pos0, in->rows, ss->count, in->tokens, ss->bonus, P,
                                in->pos_end - 1 - P, ltop, copy::long_enter(in->copy), copy::exact_mask(ltop == 2 ? 64 : 32), ltok);
      const int maxm = min(copy::kMaxDrafts - k, in->pos_end - 1 - (P + k));
      if (in->max_drafts > 0 && maxm > 0 && n_long == 0) {
        int32_t d[ops::kDrafts];
        for (int j = 0; j < k; ++j) d[j] = drafts[j];
        m = copy::propose(u, P, d, k, maxm, in->copy_min, ctok, &mt);
        if (m > 0 && (in->copy & copy::kRows)) {
          float e_chain = 1.f, cs[copy::kMaxDrafts];
          for (int j = 0; j < k; ++j) e_chain += surv[j];
          if (ul) {
            float lt[1][copy::kMaxDrafts];
            copy::gate_row(cp.dev->learn, ul->sess, mt.bucket, cp.dev->table.t[mt.bucket], m, lt[0]);
            n_copy = copy::gate_rows(in->gate, in->thresh, in->step_ms, k > 0 ? surv[k - 1] : 1.f, e_chain, k, m, 0, lt,
                                     cs);
          } else {
            n_copy = copy::gate_rows(in->gate, in->thresh, in->step_ms, k > 0 ? surv[k - 1] : 1.f, e_chain, k, m, mt.bucket,
                                     cp.dev->table.t, cs);
          }
        }
      }
    }
    if (ul) {  // the record waits for the next verify step's verdict; the shared cells take this step's outcome last, so both gate kernels read the table as the step before left it
      if (m > 0) {
        pd.pos = P, pd.k = (int8_t)k, pd.n = (int8_t)n_copy, pd.m = (int8_t)m, pd.bucket = (int8_t)mt.bucket, pd.whole = 1;
        for (int j = 0; j < m; ++j) pd.tok[j] = ctok[j];
      }
      ul->pend = pd;
      o.copy_obs[0] = copy::pack_obs(tk, n_copy, m > 0, copy::ratio(ul->sess));
      copy::fold_all(cp.dev->learn, &tk, 1);
      for (int b = 0; b < copy::kBuckets; ++b) o.copy_chance[b] = copy::round_u32(copy::fmul_rn(cp.dev->learn.chance[b][0], 65535.f));
    } else if (in->copy & copy::kAdapt) {
      o.copy_obs[0] = 0;
    }
  }
  if (n_long > 0) k = 0;  // a long step is the cursor's rows alone: no chain drafts, no short proposal (its learner record above is void)
  k += n_copy;  // the chain's kept drafts, then the copy rows: the step's drafts
  const int kc = k - n_copy;
  ss->next_rows = 1 + (n_long > 0 ? n_long : k);
  ss->next_pos0 = P;
  ss->next_tok[0] = ss->bonus;
  for (int j = 1; j < kMaxRows; ++j)
    ss->next_tok[j] = n_long > 0 ? (j <= n_long ? ltok[j - 1] : 0) : j <= kc ? drafts[j - 1] : j <= k ? ctok[j - kc - 1] : 0;
  o.next_rows = ss->next_rows;
  o.next_pos0 = P;
  for (int j = 0; j < kMaxRows; ++j) o.next_tok[j] = ss->next_tok[j];
  for (int j = 0; j < ops::kDrafts; ++j) o.drafts[j] = drafts[j], o.survival[j] = surv[j];
  if (cf)
    for (int j = 0; j < 16; ++j) o.cf[j] = cf[j];
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

// ---- B3: the batch spec step (docs/batching.md), drafts across sessions ----------------------------
// The batch step's input (as k_spec_in), its rows laid out on the device: the entries on (sess_on) in
// entry order, each its rows (a verify step: the rows the step before chose for it, its bonus token then
// its drafts; a given step: the host's one row per entry), with its slot in slot[] and its entry index
// in sess[]; row0[k] entry k's first row; stab the entries' slot tables (every entry of entry k's its
// slot); bent and pstab the draft passes' compact list and slot tables (spec_batch_passes); then the
// switch's value (the row count - 1), each entry's if (on or not), the passes' switch (the entries on - 1)
// and the check ifs' (--bgraph-check; as the entries').
struct IfHandles {
  cudaGraphConditionalHandle h[ops::kMaxSess];
  int n;  // entries with an if node (the batch graph's bents); the others' handles do not exist
};
__global__ void k_spec_in_batch(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                                int* row0, int* stab, int* bent, int* pstab, cudaGraphConditionalHandle hsw,
                                IfHandles hif, cudaGraphConditionalHandle hpass, IfHandles hchk, int rtail) {
  constexpr int n = sizeof(ops::StepIn) / 4;
  const uint32_t slot = *counter % ops::kInSlots;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    reinterpret_cast<uint32_t*>(d)[i] = reinterpret_cast<const volatile uint32_t*>(ring + slot)[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (d->spec == ops::kSpecVerify) ops::spec_batch_layout(*d, ss, row0);  // spec_batch.h
    else ops::spec_batch_row0(*d, row0);  // a given step: the host's layout, one row per entry on
    for (int k = 0; k < ops::kMaxSess; ++k)
      for (int j = 0; j < dspark::kMaxAcc; ++j) stab[k * dspark::kMaxAcc + j] = d->sess_slot[k];
    const int S = ops::spec_batch_passes(*d, bent, pstab);
    *counter += 1;
    cudaGraphSetConditional(hsw, (unsigned)ops::spec_body(d->rows));  // wide64: a bucket's body past kDecodeRows
    for (int k = 0; k < hif.n; ++k) cudaGraphSetConditional(hif.h[k], d->sess_on[k] ? 1u : 0u);
    cudaGraphSetConditional(hpass, (unsigned)ops::pass_body(S));  // a body for every count 1 .. kMaxSess (spec_batch.h)
    for (int k = 0; k < hchk.n; ++k) cudaGraphSetConditional(hchk.h[k], d->sess_on[k] ? 1u : 0u);
  }
  __syncthreads();  // thread 0 has made the rows and positions: every entry's offset into the YaRN table, a thread an entry
  for (int r = threadIdx.x; r < kMaxRows; r += blockDim.x) {
    const bool rok = ops::rope_offset_at(*d, r, rtail);
#ifdef DSGB10_DEV
    if (!rok) __trap();  // an entry of factor 16 past the table's positions
#else
    (void)rok;
#endif
  }
}

// After the draft pass over the entries: each entry k on, the drafts its rows of the next step verify,
// by the gate (ops.h) under its own cap (scap[k]), position bound (spos_end[k]) and threshold
// (sthresh[k]): k_spec_next's choice, for its rows alone. Into its spec state (the next step's layout)
// and the step's SampleOut (next_s*[k]). A thread per entry; an entry off keeps its state (the host
// ignores it). tok0 / surv0: entry 0's drafts and survival in the draft module's batch results, entry
// k's a stride on.
//
// GateOpt (every field off by default). trim16 (DSGB10_BATCH_TRIM; tc0 / tc1 = DSGB10_BATCH_TRIM_COST): the tokens-per-ms
// trim below also for steps within kDecodeRows rows. cal (DSGB10_BATCH_CAL=a1,b1 .. a5,b5): each depth's chance goes
// through sigmoid(a * logit + b).
struct GateOpt {
  int trim16;
  float tc0, tc1;
  int has_cal;
  float cal[2 * ops::kBatchDrafts];
};
__device__ inline float gate_logit(float p) {
  p = fminf(fmaxf(p, 1e-6f), 1.f - 1e-6f);
  return logf(p / (1.f - p));
}
//
// Copy drafting (copy.h; cp.dev non-null, in->copy set): each entry's thread appends its rows to its unit's history, looks
// up the proposal after its chain's kept drafts and, in rows mode with a row budget (rbudget > 0), lists the copy rows
// after the chain's: [chain 1..n, copy 1..m], survival non-increasing, so the trims drop copy rows first.
__global__ void k_spec_gate_batch_all(const ops::StepIn* in, ops::SpecState* ss, const int* tok0, int tok_stride,
                                      const float* surv0, int surv_stride, ops::SampleOut* outs, GateOpt opt,
                                      copy::Args cp) {
  const int k = threadIdx.x;
  __shared__ int sn[ops::kMaxSess];
  __shared__ int snc[ops::kMaxSess];  // the chain's kept drafts of entry k (the copy rows follow them)
  __shared__ float ssv[ops::kMaxSess][ops::kCopyDrafts];
  __shared__ int32_t sctok[ops::kMaxSess][ops::kCopyDrafts];  // the copy tokens proposed, all of them (the trims keep a prefix)
  __shared__ copy::Taken stk[ops::kMaxSess];                   // the outcome each entry took from its last proposal
  __shared__ int8_t smm[ops::kMaxSess], sbk[ops::kMaxSess];    // the tokens proposed and their match bucket
  __shared__ float srho[ops::kMaxSess];                        // the entry's ratio
  const bool adapt = cp.dev && (in->copy & copy::kAdapt);
  if (k < ops::kMaxSess) {
    stk[k] = copy::Taken{}, smm[k] = 0, sbk[k] = 0, srho[k] = 1.f;
    if (adapt) outs[in->step % ops::kOutSlots].copy_obs[k] = 0;
  }
  const bool on = k < ops::kMaxSess && k < in->nsess && in->sess_on[k];
  int n = 0, nchain = 0;
  if (on) {
    const float* surv_in = surv0 + k * surv_stride;
    float surv[ops::kBatchDrafts];
    for (int j = 0; j < ops::kBatchDrafts; ++j) surv[j] = surv_in[j];
    if (opt.has_cal) {
      float prev_in = 1.f, prev_out = 1.f;
      for (int j = 0; j < ops::kBatchDrafts; ++j) {
        const float cond = surv_in[j] / fmaxf(prev_in, 1e-12f);
        const float c2 = 1.f / (1.f + expf(-(opt.cal[2 * j] * gate_logit(cond) + opt.cal[2 * j + 1])));
        prev_in = surv_in[j];
        prev_out *= c2;
        surv[j] = prev_out;
      }
    }
    const ops::SpecState& s = ss[k];
    const int P = s.pos0 + s.count;
    const int maxk = min(min(ops::kBatchDrafts, in->scap[k]), in->spos_end[k] - 1 - P);
    const float thresh = in->sthresh[k];
    if (in->gate == ops::kGateRatio) {
      float e = 1.f, best = 1.f / in->step_ms[0];
      for (int j = 1; j <= maxk; ++j) {
        e += surv[j - 1];
        const float r = e / in->step_ms[j];
        if (r > best) best = r, n = j;
      }
    } else if (in->gate == ops::kGateMarginal) {
      while (n < maxk && surv[n] >= thresh * (in->step_ms[n + 1] - in->step_ms[n])) ++n;
    } else {
      while (n < maxk && surv[n] >= thresh) ++n;
    }
    for (int j = 0; j < ops::kBatchDrafts; ++j) ssv[k][j] = surv[j];
    nchain = n;
    if (cp.dev && in->copy) {
      copy::Unit& u = cp.dev->unit[min(max(in->sess_slot[k], 0), copy::kMaxUnitsCopy - 1)];
      if (u.cap > 0) {
        const int32_t* rows = in->tokens + cp.row0[k];
        copy::append_step(u, s.pos0, s.count, rows, s.bonus);
        copy::UnitLearn* ul = adapt ? &cp.dev->ul[min(max(in->sess_slot[k], 0), copy::kMaxUnitsCopy - 1)] : nullptr;
        if (ul) {  // what came of the last proposal scores the conversation's counts before this step's gate reads them
          stk[k] = copy::outcome(ul->pend, in->spec == ops::kSpecVerify, in->force, s.pos0, s.count, s.bonus);
          copy::sess_apply(ul->sess, cp.dev->learn, stk[k]);
          srho[k] = copy::ratio(ul->sess);
        }
        int m = 0;
        copy::Match mt;
        int32_t ctok[copy::kMaxDrafts] = {};
        const int maxm = min(copy::kMaxDrafts - n, in->spos_end[k] - 1 - (P + n));
        if (in->scap[k] > 0 && maxm > 0) {
          int32_t d[ops::kDrafts];
          for (int j = 0; j < n; ++j) d[j] = tok0[k * tok_stride + j];
          m = copy::propose(u, P, d, n, maxm, in->copy_min, ctok, &mt);
          if (m > 0 && (in->copy & copy::kRows) && in->rbudget > 0) {
            float e_chain = 1.f, cs[copy::kMaxDrafts];
            for (int j = 0; j < n; ++j) e_chain += surv[j];
            int g;
            if (ul) {
              float lt[1][copy::kMaxDrafts];
              copy::gate_row(cp.dev->learn, ul->sess, mt.bucket, cp.dev->table.t[mt.bucket], m, lt[0]);
              g = copy::gate_rows(in->gate, thresh, in->step_ms, n > 0 ? surv[n - 1] : 1.f, e_chain, n, m, 0, lt,
                                  cs);
            } else {
              g = copy::gate_rows(in->gate, thresh, in->step_ms, n > 0 ? surv[n - 1] : 1.f, e_chain, n, m, mt.bucket,
                                  cp.dev->table.t, cs);
            }
            for (int j = 0; j < g; ++j) ssv[k][n + j] = cs[j], sctok[k][j] = ctok[j];
            n += g;
          }
        }
        if (ul && m > 0) {  // the whole proposal, for the pending record the trims' result completes
          smm[k] = (int8_t)m, sbk[k] = (int8_t)mt.bucket;
          for (int j = 0; j < m; ++j) sctok[k][j] = ctok[j];
        }
      }
    }
  }
  if (k < ops::kMaxSess) sn[k] = on ? n : -1, snc[k] = nchain;
  __syncthreads();
  // night T2/T4: a row budget across the entries: while the rows exceed it, drop the draft with the least
  // survival among the entries' last kept drafts (survival falls along a session's drafts, so this keeps the
  // drafts with the most expected tokens). Ties: the higher entry. Every rank computes the same.
  if (k == 0 && in->rbudget > 0) {
    int rows = 0;
    for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
      if (sn[q] >= 0) rows += 1 + sn[q];
    while (rows > in->rbudget) {
      int bq = -1;
      float bv = 2.f;
      for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
        if (sn[q] > 0 && ssv[q][sn[q] - 1] <= bv) bv = ssv[q][sn[q] - 1], bq = q;
      if (bq < 0) break;
      --sn[bq], --rows;
    }
    // wide64 (docs/wide64.md): past kDecodeRows rows the gate picks by expected tokens per ms (in->wcost's step
    // model, by the bucket's rows). It trims the lowest-survival last drafts one at a time (drafts below wsmin go
    // first, unconditionally) and keeps the best point of that order from the full step down to kDecodeRows rows,
    // so a step goes wide only when its drafts pay for the wide body. Lossless: only which drafts are verified.
    const bool narrow = opt.trim16 && in->rbudget <= kDecodeRows;
    const int floor_rows = narrow ? 0 : kDecodeRows;
    if ((in->rbudget > kDecodeRows && rows > kDecodeRows) || narrow) {
      int nses = 0;  // the entries on: a body past 96 rows is priced by them (DSGB10_WIDE_PRICE)
      for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q) nses += sn[q] >= 0;
      auto cost = [&](int R) {
        if (narrow) return opt.tc0 + opt.tc1 * R;
        return ops::wide_step_price(in->wcost, in->wbig, nses, R);
      };
      auto low = [&](float* v) {  // the entry whose last kept draft has the least survival (ties: the higher entry)
        int bq = -1;
        float bv = 2.f;
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
          if (sn[q] > 0 && ssv[q][sn[q] - 1] <= bv) bv = ssv[q][sn[q] - 1], bq = q;
        *v = bv;
        return bq;
      };
      float etok = 0.f;  // expected tokens: each entry's bonus, plus the survival of every kept draft
      for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
        if (sn[q] >= 0) {
          etok += 1.f;
          for (int j = 0; j < sn[q]; ++j) etok += ssv[q][j];
        }
      for (float v; rows > kDecodeRows && !narrow;) {  // drafts below wsmin never take a row past 16
        const int q = low(&v);
        if (q < 0 || v >= in->wsmin) break;
        --sn[q], --rows, etok -= v;
      }
      int keep[ops::kMaxSess];
      for (int q = 0; q < ops::kMaxSess; ++q) keep[q] = sn[q];
      float best = etok / cost(rows);
      for (float v; rows > floor_rows;) {
        const int q = low(&v);
        if (q < 0) break;
        --sn[q], --rows, etok -= v;
        if (etok / cost(rows) > best) {
          best = etok / cost(rows);
          for (int k2 = 0; k2 < ops::kMaxSess; ++k2) keep[k2] = sn[k2];
        }
      }
      for (int q = 0; q < ops::kMaxSess; ++q) sn[q] = keep[q];
    }
  }
  __syncthreads();
  if (on) {
    n = sn[k];
    const int nc = snc[k];  // the chain's drafts the trims kept stay first; copy rows follow while any is kept
    const int* drafts = tok0 + k * tok_stride;
    ops::SampleOut& o = outs[in->step % ops::kOutSlots];
    ops::SpecState& s = ss[k];
    const int P = s.pos0 + s.count;
    s.next_rows = 1 + n;
    s.next_pos0 = P;
    s.next_tok[0] = s.bonus;
    for (int j = 1; j < kMaxRows; ++j) s.next_tok[j] = j <= min(n, nc) ? drafts[j - 1] : j <= n ? sctok[k][j - nc - 1] : 0;
    if (adapt) {
      // the proposal with the rows the trims left it, written whole by every run (none: m = 0): it waits for the next verify step's
      // verdict (a trim into the chain voids it)
      const int uidx = min(max(in->sess_slot[k], 0), copy::kMaxUnitsCopy - 1);
      copy::Pend pd{};
      const int kept = n >= nc ? n - nc : 0;
      if (smm[k] > 0) {
        pd.pos = P, pd.k = (int8_t)nc, pd.n = (int8_t)kept, pd.m = smm[k], pd.bucket = sbk[k], pd.whole = n >= nc ? 1 : 0;
        for (int j = 0; j < smm[k]; ++j) pd.tok[j] = sctok[k][j];
      }
      cp.dev->ul[uidx].pend = pd;
      o.copy_obs[k] = copy::pack_obs(stk[k], kept, smm[k] > 0, srho[k]);
    }
    o.next_srows[k] = 1 + n;
    o.next_spos0[k] = P;
    for (int j = 0; j < ops::kSessTok; ++j) o.next_stok[k][j] = s.next_tok[j];
  }
  __syncthreads();
  if (k == 0 && cp.dev && in->copy && adapt) {  // the entries' outcomes into the shared cells in entry order, after every thread has gated on them as they stood
    ops::SampleOut& od = outs[in->step % ops::kOutSlots];
    copy::fold_all(cp.dev->learn, stk, min(in->nsess, (int)ops::kMaxSess));
    for (int b = 0; b < copy::kBuckets; ++b) od.copy_chance[b] = copy::round_u32(copy::fmul_rn(cp.dev->learn.chance[b][0], 65535.f));
  }
  __threadfence_system();
}

// DIAGNOSTICS (Options::bgraph_check): one entry's drafts from the one-session draft() (a: ids [6], conf [5]
// and survival [5]) against the pass's (b), word by word; mism counts the words that differ.
__global__ void k_spec_draft_check(const int* a_ids, const float* a_conf, const int* b_ids, const float* b_conf,
                                   unsigned* mism) {
  const int t = threadIdx.x;
  bool bad = false;
  if (t < 6) bad = a_ids[t] != b_ids[t];
  else if (t < 11) bad = __float_as_int(a_conf[t - 6]) != __float_as_int(b_conf[t - 6]);
  else if (t < 16) bad = __float_as_int(a_conf[8 + t - 11]) != __float_as_int(b_conf[8 + t - 11]);
  if (bad) atomicAdd(mism, 1u);
}

// The batch step's publication, after every entry's draft pass.
__global__ void k_spec_publish_batch(const ops::StepIn* in, ops::SampleOut* outs) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

// EXPERIMENT (Options::tree_probe): the drafter's probe into the step's SampleOut, before k_spec_next
// publishes it.
__global__ void k_probe_out(const ops::StepIn* in, const dspark::ProbeOut* p, ops::SampleOut* outs) {
  static_assert(sizeof(dspark::ProbeOut) == sizeof(ops::SampleOut::probe), "ProbeOut");
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  for (int i = threadIdx.x; i < ops::kProbeWords; i += blockDim.x) o.probe[i] = reinterpret_cast<const uint32_t*>(p)[i];
  __threadfence_system();
}

// The positions of a pass over [a, a + M) that enter the draft module's windows, in ranges in this order:
// - the 128 before each snapshot inside the pass (from its first row);
// - its last 256: every slot of the windows, what the main model's ring holds after the chunk. A
//   snapshot at a + M is taken after them.
// Snapshots outside (a, a + M] are not the pass's (CED: the encoder's, which hold no decoder state).
// They go to accept() in groups of up to 8 rows. A group stays within one rank's rows of the pass
// (prefill.h: rank r owns rows [r rq, r rq + rq)), so it is a run of rows in that rank's block.
struct PfGroup {
  int pos, rows, owner, row;  // row: the group's first in its owner's block
  int snap;                   // >= 0: the last group before this snapshot
};
std::vector<PfGroup> pf_groups(int a, int M, int rq, std::vector<int> snaps, int& per_rank) {
  std::sort(snaps.begin(), snaps.end());
  std::vector<std::array<int, 3>> ranges;  // [lo, hi), the snapshot after it (-1: none)
  for (int s : snaps)
    if (s > a && s < a + M) ranges.push_back({std::max(a, s - kSnapRows), s, s});
  const bool at_end = std::count(snaps.begin(), snaps.end(), a + M) > 0;
  ranges.push_back({std::max(a, a + M - kSpecPfRows), a + M, at_end ? a + M : -1});
  std::vector<PfGroup> g;
  int used[kRanks] = {};
  for (const auto& rg : ranges) {
    for (int p = rg[0]; p < rg[1];) {
      const int r = (p - a) / rq;
      const int n = std::min({dspark::kMaxAcc, rg[1] - p, a + (r + 1) * rq - p});
      g.push_back({p, n, r, used[r], -1});
      used[r] += n, p += n;
    }
    if (rg[1] > rg[0]) g.back().snap = rg[2];
  }
  per_rank = *std::max_element(used, used + kRanks);
  return g;
}

// ---- EXPERIMENT, measurement only (the draft pass study): host references of dspark::sim_fp4 and sim_fp8_l2 on
// one 32x32 block, so a run says whether the rounded weights are what the format would hold
float e4m3_host(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b >> 7) ? -v : v;
}
float round_pow2_host(float amax, float inv) {  // attn::fast_round_scale
  const float p = amax * inv;
  uint32_t b;
  std::memcpy(&b, &p, 4);
  return std::ldexp(1.0f, (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0));
}
float e2m1_host(float y) {  // attn::f_to_e2m1's thresholds, |y| <= 6
  const float a = std::fabs(y);
  float q = 0.f;
  if (a > 0.25f) q = 0.5f;
  if (a >= 0.75f) q = 1.f;
  if (a > 1.25f) q = 1.5f;
  if (a >= 1.75f) q = 2.f;
  if (a > 2.5f) q = 3.f;
  if (a >= 3.5f) q = 4.f;
  if (a > 5.0f) q = 6.f;
  return y < 0 ? -q : q;
}
float e4m3_round_host(float y) {  // round to nearest even e4m3, saturating
  const float a = std::fabs(y);
  if (a == 0.f) return 0.f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  const float step = a < 0x1p-6f ? 0x1p-9f : std::ldexp(1.0f, e - 4);
  const float r = std::min(448.f, std::nearbyint(a / step) * step);
  return y < 0 ? -r : r;
}
// block (rows 0-31, columns 0-31) of an e4m3 matrix [N][K] (L1 or natural), as host bytes
std::vector<uint8_t> e4m3_block0(const uint8_t* w, int K, bool l1) {
  std::vector<uint8_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (l1 ? (size_t)(n / 8) * (K / 64) * 512 + (n % 8) * 64 : (size_t)n * K), 32,
                          cudaMemcpyDeviceToHost));
  return h;
}
// sim_fp4 on block 0: of 1024 values, how many hold MXFP4's (the e2m1 value under the group's scale) halved, as e4m3
// stores it (exact but in rows ~2^9 below the block's amax, whose halves fall below e4m3's range)
int check_fp4(const std::vector<uint8_t>& before, const std::vector<uint8_t>& after) {
  int ok = 0;
  for (int n = 0; n < 32; ++n) {
    float amax = 0.f;
    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(e4m3_host(before[n * 32 + k])));
    const float g = round_pow2_host(std::max(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f);
    for (int k = 0; k < 32; ++k) {
      const float v = e4m3_host(before[n * 32 + k]);
      const float q = e2m1_host(std::min(6.f, std::max(-6.f, v / g))) * g;
      ok += e4m3_host(after[n * 32 + k]) == e4m3_round_host(q * 0.5f);
    }
  }
  return ok;
}
// bf16 L2 block 0 of [N][K]
std::vector<float> bf16_l2_block0(const uint8_t* w, int K) {
  std::vector<uint16_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (size_t)(n / 8) * (2 * K / 64) * 512 + (n % 8) * 64, 64,
                          cudaMemcpyDeviceToHost));
  std::vector<float> f(32 * 32);
  for (int i = 0; i < 32 * 32; ++i) {
    const uint32_t u = (uint32_t)h[i] << 16;
    std::memcpy(&f[i], &u, 4);
  }
  return f;
}
int check_fp8(const std::vector<float>& before, const std::vector<float>& after) {
  float amax = 0.f;
  for (float v : before) amax = std::max(amax, std::fabs(v));
  const float sc = round_pow2_host(std::max(amax, 1e-4f), 1.0f / 448.0f);
  int ok = 0;
  for (int i = 0; i < 32 * 32; ++i) ok += after[i] == e4m3_round_host(before[i] / sc) * sc;
  return ok;
}

}  // namespace

// The draft module's collectives over the ring (dspark::Comm): a gather is one all-gather of a packed
// block per rank, the all-reduces engine/comm's (fp32 sums in rank order), argmax argmax_rows.
class RingComm final : public dspark::Comm {
 public:
  explicit RingComm(const comm::DevChannel& ch) : ch_(ch) {
    send_ = dalloc<uint32_t>(kBlock / 4);
    recv_ = dalloc<uint32_t>(kRanks * kBlock / 4);
    f32_ = dalloc<float>((size_t)dspark::kWideRows * dspark::kDim);  // a batch pass's rows at most (wide64: 80)
  }
  // the draft pass's prefetch on the model's L2-prefetch stream (set_pf; without it, nothing)
  void set_pf(cudaStream_t side) {
    pf_s_ = side;
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming));
  }
  void prefetch(int site, const void* const* p, const size_t* n, int count, cudaStream_t s) override {
    if (!pf_s_ || !dsk::hide2_on(dsk::kHide2Draft, 0)) return;
    dsk::L2pfPlan plan;
    if (!dsk::l2pf_draft_plan(p, n, count, site, &plan)) return;
    CUDA_CHECK(cudaEventRecord(pf_fork_, s));
    CUDA_CHECK(cudaStreamWaitEvent(pf_s_, pf_fork_, 0));
    dsk::l2pf_draft(p, n, count, site, pf_s_);
    pf_used_ = true;
  }
  void prefetch_join(cudaStream_t s) override {
    if (!pf_used_) return;
    CUDA_CHECK(cudaEventRecord(pf_join_, pf_s_));
    CUDA_CHECK(cudaStreamWaitEvent(s, pf_join_, 0));
    pf_used_ = false;
  }
  ~RingComm() override {
    if (pf_fork_) cudaEventDestroy(pf_fork_);
    if (pf_join_) cudaEventDestroy(pf_join_);
    cudaFree(send_);
    cudaFree(recv_);
    cudaFree(f32_);
  }
  void all_gather(const dspark::GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kSegs) die("spec: all_gather of %d segments", n);
    GatherArgs a{};
    uint32_t off = 0;
    int words = 0;
    for (int i = 0; i < n; ++i) {
      const dspark::GatherSeg& g = segs[i];
      if (g.width % 4 || g.src_ld % 4 || g.dst_ld % 4) die("spec: all_gather of width %zu", g.width);
      a.s[i] = g;
      a.off[i] = off;
      off += (uint32_t)(g.width * g.rows);
      words = std::max(words, (int)(g.rows * g.width / 4));
    }
    a.total = (off + 15) / 16 * 16;
    a.n = n;
    if (a.total > kBlock) die("spec: all_gather of %u bytes", a.total);
    const int blocks = std::max(1, std::min(16, (words + 255) / 256));
    k_gather_pack<<<blocks, 256, 0, s>>>(a, send_);
    comm::allgather(ch_, send_, recv_, a.total, s);
    k_gather_unpack<<<std::min(64, 4 * blocks), 256, 0, s>>>(a, recv_);
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    if (n > (size_t)dspark::kWideRows * dspark::kDim) die("spec: all_reduce of %zu", n);
    if (!f32) {
      comm::allreduce_bf16(ch_, static_cast<const bf16*>(src), reinterpret_cast<bf16*>(dst), n, s);
    } else {
      comm::allreduce_f32(ch_, static_cast<const float*>(src), f32_, n, s);
      ops::f32_to_bf16(f32_, reinterpret_cast<bf16*>(dst), (int)n, s);
    }
  }
  // argmax_rows takes rows in pairs: the second is the candidate after src, whose result lands in dst[1]
  // (the draft's next argmax overwrites it, or it is past the five)
  void argmax(const dspark::Cand* src, dspark::Cand* dst, cudaStream_t s) override {
    static_assert(sizeof(dspark::Cand) == sizeof(comm::ArgMax), "Cand");
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), 2, s);
  }
  bool carries_rows() const override { return true; }
  void argmax_rows_row(const dspark::Cand* src, dspark::Cand* dst, int rows, const uint16_t* table, int base,
                       uint16_t* rows_out, cudaStream_t s) override {
    comm::argmax_rows_row(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), rows, table,
                          base, dspark::kVocabRank, dspark::kMarkov * 2 / 16, dspark::kVocab, rows_out, s);
  }
  // a batch pass's entries' candidates in one collective (an even count: argmax_rows's 16-byte posts)
  void argmax_rows(const dspark::Cand* src, dspark::Cand* dst, int rows, cudaStream_t s) override {
    if (rows < 1 || rows % 2) die("spec: argmax_rows of %d candidates", rows);
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), rows, s);
  }

 private:
  cudaStream_t pf_s_ = nullptr;
  cudaEvent_t pf_fork_ = nullptr, pf_join_ = nullptr;
  bool pf_used_ = false;
  // The one-pass drafter's largest gather, for kWideRows rows: the hc projection chunks, this rank's 10 chunks of 25 floats a row (1,000 B a
  // row, dspark.cu bmix), and wq_a + wkv's outputs (320 + 128 bf16, 896 B a row). A block of a fixed size died from 27 entries in one pass.
  static constexpr uint32_t kRowBytes = 10 * 25 * 4;
  static constexpr uint32_t kBlock = ((uint32_t)dspark::kWideRows * kRowBytes + 255) / 256 * 256;
  static_assert(kBlock >= (uint32_t)dspark::kWideRows * kRowBytes, "the gather block holds the hc chunks of a pass of kWideRows rows");
  static_assert(kBlock >= (uint32_t)dspark::kWideRows * (320 + 128) * 2, "the gather block holds wq_a + wkv of a pass of kWideRows rows");
  static_assert(kBlock >= (uint32_t)dspark::Draft::kAccGatherRows * 1280 * 2 &&
                    kBlock >= (uint32_t)dspark::Draft::kAccKvGatherRows * dspark::kBlocks * 128 * 2,
                "the gather block holds accept_all's gathers (DSGB10_ACCEPT_ALL)");
  comm::DevChannel ch_;
  uint32_t *send_, *recv_;
  float* f32_;
};

Spec::~Spec() {
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  for (auto& g : bgraphs) cudaGraphExecDestroy(g.second);
  for (void* p : whole) cudaFree(p);
  cudaFree(mh);
  cudaFree(ss);
  cudaFree(row0);
  cudaFree(stab);
  cudaFree(bent);
  cudaFree(pstab);
  cudaFree(mism);
  cudaFree(lacc);
  cudaFree(clp);
  cudaFree(csave);
  cudaFree(pf_mh);
  cudaFree(pf_acc);
  cudaFreeHost(pf_acc_h);
}

}  // namespace detail

exact::WideAgree wide_agree_settings() {
  exact::WideAgree w;
  w.build_rows = kMaxRows;
  w.wide_rows = detail::spec_wide_rows();
  const std::array<float, 4>& p = detail::wide_price();
  const std::array<float, 4>& c = detail::wide_cost();
  for (int i = 0; i < 4; ++i) w.price[i] = p[i], w.cost[i] = c[i];
  w.smin = detail::wide_smin();
  const detail::BatchTrim& t = detail::batch_trim();
  w.trim16 = t.trim16, w.tc[0] = t.tc0, w.tc[1] = t.tc1;
  for (int i = 0; i < exact::kAgreeEnvN; ++i) w.env[i] = exact::env_text_hash(getenv(exact::kAgreeEnv[i]));
  if (const char* cf = getenv("DSGB10_CF_MLP"); cf && *cf) {  // the file as bind_spec reads it (a leading ~/ is $HOME)
    std::string path = cf;
    if (path.rfind("~/", 0) == 0 && getenv("HOME")) path = std::string(getenv("HOME")) + path.substr(1);
    uint32_t h = 2166136261u;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
      unsigned char buf[65536];
      for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) h = exact::fnv32(buf, n, h);
      std::fclose(f);
      w.cf_file = h | 1u;
    } else {
      w.cf_file = 2u;  // named but unreadable: it differs from a rank that reads the file (bind_spec says why)
    }
  }
  return w;
}

// ---- setup ------------------------------------------------------------------------------------------

void Model::Impl::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) {
  if (!bound) die("model: bind_spec before bind");
  if (head_coded) die("model: bind_spec after code_head (the FP8 head is made from the raw head)");
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: DSpark needs the whole model");
  spec = std::make_unique<Spec>();
  store_notes();
  Spec& sp = *spec;
  sp.comm = std::make_unique<RingComm>(ch);
  if (sc && dsk::hide2_on(dsk::kHide2Draft, 0)) sp.comm->set_pf(sc);  // DSK_HIDE2 bit 8 (on unless DSK_HIDE2=0 or 2)
  // the drafter's mHC projections and router rows whole on every rank (dspark.h BlockW): 9 collectives fewer
  // in each draft, the same bits
  dspark::Weights dw = draft ? dspark::weights_from({draft, &wf}) : dspark::weights_from({&wf});
  float* hc_tmp = dalloc<float>((size_t)kMix * kHcDim);
  for (dspark::BlockW& b : dw.b) {
    for (int h = 0; h < 2; ++h) {
      float* all = dalloc<float>((size_t)kMix * kHcDim);
      comm::allgather(ch, h ? b.ffn_fn : b.attn_fn, hc_tmp, (size_t)kMix * kDim * 4, st);  // rank r: [24][5120r, +5120)
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemcpy2DAsync(all + (size_t)kDim * r, (size_t)kHcDim * 4, hc_tmp + (size_t)kMix * kDim * r,
                                     (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
      (h ? b.ffn_fn_all : b.attn_fn_all) = all;
      sp.whole.push_back(all);
    }
    uint8_t* g = dalloc<uint8_t>((size_t)dspark::kExperts * kDim * 2);  // the L2 tiles of 8 rows concatenate
    comm::allgather(ch, b.gate, g, (size_t)dspark::kExperts / kRanks * kDim * 2, st);
    b.gate_all = g;
    sp.whole.push_back(g);
  }
  if (opt.draft_fp8 || opt.draft_head4) {
    uint8_t* q = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim);
    uint8_t* s = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 1024);
    dspark::head_fp8(dw.head, q, s, st);
    dw.head8 = q, dw.head8_s = s;
    cert_setup(dw.head, q, s);  // stack4: the certified head's bounds (DSGB10_CERT), while the head is raw
    if (opt.draft_head4) {  // the MXFP4 head from it, then the FP8 copy goes
      uint8_t* q4 = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 2);
      uint8_t* s4 = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 32);
      const long moved = dspark::head_fp4(q, s, q4, s4, st);
      if (rank == 0)
        std::printf("draft head as MXFP4: %ld of %d groups under a scale above sim_fp4's (its e4m3 rounding)\n",
                    moved, dspark::kVocabRank * kDim / 32);
      dw.head4 = q4, dw.head4_s = s4;
      // stack4: DSGB10_HEAD4_C1=1 keeps the FP8 copy for the batch passes (dspark.cu draft_batch_head): the MXFP4 head
      // then serves one-session drafts only, and steps of several sessions draft as without --draft-head4
      static const bool keep8 = getenv("DSGB10_HEAD4_C1") && atoi(getenv("DSGB10_HEAD4_C1")) != 0;
      if (keep8) {
        sp.whole.push_back(q), sp.whole.push_back(s);
        if (rank == 0) std::printf("draft head: MXFP4 for one-session drafts, the FP8 copy kept for batch passes\n");
      } else {
        if (cert.on) die("model: DSGB10_CERT needs the FP8 head copy kept (DSGB10_HEAD4_C1=1 with --draft-head4)");
        dw.head8 = dw.head8_s = nullptr;
        sync();
        CUDA_CHECK(cudaFree(q));
        CUDA_CHECK(cudaFree(s));
      }
      sp.whole.push_back(q4), sp.whole.push_back(s4);
    } else {
      sp.whole.push_back(q), sp.whole.push_back(s);
    }
  }
  if (opt.draft_markov8) {
    uint8_t* q = dalloc<uint8_t>((size_t)dspark::kVocabRank * dspark::kMarkov);
    uint8_t* s = dalloc<uint8_t>((size_t)dspark::kVocabRank * dspark::kMarkov / 1024);
    dspark::markov_fp8(dw.markov_head, q, s, st);
    dw.markov8 = q, dw.markov8_s = s;
    sp.whole.push_back(q), sp.whole.push_back(s);
  }
  // EXPERIMENT, measurement only (the draft pass study): DSPARK_SIM, a comma list of fp4blocks (the blocks' e4m3
  // matrices and main_proj), fp4head (the FP8 head copy) and fp8markov (the Markov head), rounds those weights of
  // the drafter in place to the cheaper format's values (dspark::sim_fp4, sim_fp8_l2). Drafts only: the tokens
  // cannot change.
  if (const char* sim = getenv("DSPARK_SIM")) {
    const std::string s = std::string(",") + sim + ",";
    auto has = [&](const char* k) { return s.find(std::string(",") + k + ",") != std::string::npos; };
    int n = 0;
    if (has("fp4blocks")) {
      std::vector<std::string> names = {"mtp.0.main_proj"};
      for (int i = 0; i < dspark::kBlocks; ++i) {
        const std::string p = "mtp." + std::to_string(i) + ".";
        for (const char* m : {"attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w1",
                              "ffn.shared_experts.w3", "ffn.shared_experts.w2"})
          names.push_back(p + m);
      }
      for (const std::string& nm : names) {
        const dsw::DeviceTensor *t = wf.find(nm + ".weight"), *ts = wf.find(nm + ".scale");
        if (!t || !ts || !t->data || !ts->data || t->dtype != dsw::DType::F8_E4M3 || t->ndim != 2 ||
            ts->layout != dsw::Layout::Natural ||
            (t->layout != dsw::Layout::L1 && t->layout != dsw::Layout::Natural) ||
            ts->bytes != (uint64_t)(t->shape[0] / 32) * (t->shape[1] / 32))
          die("DSPARK_SIM: %s is not an e4m3 matrix with ue8m0 32x32 scales", nm.c_str());
        const bool l1 = t->layout == dsw::Layout::L1;
        uint8_t* wp = static_cast<uint8_t*>(t->data);
        sync();
        const std::vector<uint8_t> before = e4m3_block0(wp, (int)t->shape[1], l1);
        dspark::sim_fp4(wp, static_cast<uint8_t*>(ts->data), (int)t->shape[0], (int)t->shape[1], l1, st);
        sync();
        const int ok = check_fp4(before, e4m3_block0(wp, (int)t->shape[1], l1));
        if (rank == 0 && n == 0) std::printf("DSPARK_SIM: %s block 0: %d of 1024 values MXFP4's\n", nm.c_str(), ok);
        if (ok < 1024) die("DSPARK_SIM: %s block 0: only %d of 1024 values MXFP4's", nm.c_str(), ok);
        ++n;
      }
    }
    if (has("fp4head")) {
      if (!dw.head8) die("DSPARK_SIM=fp4head needs --draft-fp8 (and not --draft-head4)");
      uint8_t* hp = const_cast<uint8_t*>(dw.head8);
      sync();
      const std::vector<uint8_t> before = e4m3_block0(hp, kDim, true);
      dspark::sim_fp4(hp, const_cast<uint8_t*>(dw.head8_s), dspark::kVocabRank, kDim, true, st);
      sync();
      const int ok = check_fp4(before, e4m3_block0(hp, kDim, true));
      if (rank == 0) std::printf("DSPARK_SIM: the FP8 head copy, block 0: %d of 1024 values MXFP4's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the head copy's block 0: only %d of 1024 values MXFP4's", ok);
      ++n;
    }
    if (has("fp8markov")) {
      if (dw.markov8) die("DSPARK_SIM=fp8markov with --draft-markov8: the pass reads the FP8 copy");
      uint8_t* mp = const_cast<uint8_t*>(dw.markov_head);
      sync();
      const std::vector<float> before = bf16_l2_block0(mp, dspark::kMarkov);
      dspark::sim_fp8_l2(mp, dspark::kVocabRank, dspark::kMarkov, st);
      sync();
      const int ok = check_fp8(before, bf16_l2_block0(mp, dspark::kMarkov));
      if (rank == 0) std::printf("DSPARK_SIM: the Markov head, block 0: %d of 1024 values e4m3's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the Markov head's block 0: only %d of 1024 values e4m3's", ok);
      ++n;
    }
    if (rank == 0) std::printf("DSPARK_SIM=%s: %d tensors rounded in place\n", sim, n);
  }
  sync();
  cudaFree(hc_tmp);
  sp.draft = std::make_unique<dspark::Draft>(dw, rank, sp.comm.get(), nullptr, nunits);
  sp.draft->use_slot(cur_unit);
  if (opt.tree_probe) sp.draft->enable_probe();
  // stack4: DSGB10_CF_MLP=FILE (dspark::kCfWords fp32 words; the same file on every rank, or the start dies) turns the
  // learned confidence gate of one-session drafts on; DSGB10_CF_DBG=1|2: measurement only (dspark.h enable_cf)
  if (const char* cf = getenv("DSGB10_CF_MLP"); cf && *cf) {
    std::string path = cf;
    if (path.rfind("~/", 0) == 0 && getenv("HOME")) path = std::string(getenv("HOME")) + path.substr(1);
    std::vector<float> w(dspark::kCfWords + 1);
    FILE* f = std::fopen(path.c_str(), "rb");
    const size_t n = f ? std::fread(w.data(), 4, w.size(), f) : 0;
    if (f) std::fclose(f);
    if (n != (size_t)dspark::kCfWords) die("spec: DSGB10_CF_MLP=%s: %zu words, not %d", path.c_str(), n, dspark::kCfWords);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n * 4; ++i) h = (h ^ reinterpret_cast<const uint8_t*>(w.data())[i]) * 16777619u;
    const int dbg = getenv("DSGB10_CF_DBG") ? atoi(getenv("DSGB10_CF_DBG")) : 0;
    sp.draft->enable_cf(w.data(), dbg);
    std::fprintf(stderr, "spec: rank %d: confidence MLP %s (hash %08x, dbg %d) for one-session drafts\n", rank, path.c_str(), h, dbg);
  }
  // coupled drafts: DSGB10_GCOUPLE=Td[,Td2,..] (the drafter temperature factor per depth, the last one repeats; unset or 0: off):
  // sessions on the Gumbel path (DSGB10_GSAMPLE; ops::kSampGumbel) get Gumbel-coupled drafts (dspark.h NoiseSamp). The settings are
  // the same on the four ranks (main.cpp compares them).
  if (const ops::GSettings& g = gsample_settings(); g.coupled) {
    static_assert(sizeof(dspark::NoiseSamp) == sizeof(ops::StepSamp) && offsetof(dspark::NoiseSamp, seed) == offsetof(ops::StepSamp, seed) &&
                      offsetof(dspark::NoiseSamp, temperature) == offsetof(ops::StepSamp, temperature) &&
                      offsetof(dspark::NoiseSamp, top_p) == offsetof(ops::StepSamp, top_p) &&
                      offsetof(dspark::NoiseSamp, top_k) == offsetof(ops::StepSamp, top_k) &&
                      offsetof(dspark::NoiseSamp, n_top) == offsetof(ops::StepSamp, n_top) &&
                      offsetof(dspark::NoiseSamp, ablit) == offsetof(ops::StepSamp, ablit) && dspark::kNoiseGumbel == ops::kSampGumbel,
                  "dspark::NoiseSamp is ops::StepSamp");
    static_assert(ops::kGDepths == dspark::kDraftModel, "the settings hold a Td per drafter depth (a deeper draft of the block takes the last one)");
    sp.draft->set_couple(reinterpret_cast<const dspark::NoiseSamp*>(in_d->samp), g.td, g.cf_a, g.cf_b);
    if (rank == 0) {
      std::fprintf(stderr, "spec: coupled drafts for sessions on the Gumbel path (DSGB10_GCOUPLE): Td");
      for (int j = 0; j < ops::kGDepths; ++j) std::fprintf(stderr, " %.3g", g.td[j]);
      std::fprintf(stderr, "; gate logit A lg + B: %g, %g (DSGB10_GCOUPLE_CF)\n", g.cf_a, g.cf_b);
    }
  }
  static_assert(kMaxRows <= dspark::kMaxHidden, "a batch spec step's rows fit the draft module's main_hidden tap");
  sp.mh = dalloc<uint16_t>((size_t)kMaxRows * dspark::kMainK);
#ifdef DSGB10_DEV
  if (const char* e = getenv("DSGB10_MH_DUMP"); e && *e && rank == (getenv("DSGB10_MH_RANK") ? atoi(getenv("DSGB10_MH_RANK")) : 3))
    sp.mhd = halloc<uint16_t>((size_t)ops::kOutSlots * kMaxSessRows * dspark::kMainK);
#endif
  sp.ss = dalloc<ops::SpecState>(ops::kMaxSess);  // [0] the one-session step's; B3's entries' [k]
  sp.bents = std::min({ops::kMaxSess, nslots, spec_wide_rows() ? ops::kMaxSess : kMaxSpecEnts});  // wide64: every line served, up to 32
  sp.row0 = dalloc<int>(ops::kMaxSess);
  sp.stab = dalloc<int>((size_t)ops::kMaxSess * dspark::kMaxAcc);
  // B3 phase 2a: the draft passes over the entries (spec_batch_passes' list and tables, the draft module's
  // batch buffers), with session slots only
  static_assert(ops::kMaxSess <= dspark::kMaxEnts, "every batch entry keeps an anchor and results in the draft module");
  static_assert(ops::kDrafts == dspark::kDraft, "a one-session pass's rows are the drafter's");
  static_assert(ops::kBatchDrafts == dspark::kDraftModel, "a batch pass's rows per entry are the drafter's own");
  sp.bent = dalloc<int>(ops::kMaxSess);
  sp.pstab = dalloc<int>((size_t)ops::kMaxSess * ops::kBatchDrafts);
  sp.mism = dalloc<unsigned>(1);
  if (sp.bents >= 2) sp.draft->enable_batch();
  // DSGB10_BATCH_CF=1 (the batch gate reads the MLP's survival): batch passes run the confidence MLP over their rows too.
  // Needs DSGB10_CF_MLP; the same on every rank (a collective).
  if (sp.bents >= 2 && sp.draft->cf_raw() && getenv("DSGB10_BATCH_CF") && atoi(getenv("DSGB10_BATCH_CF")) > 0)
    sp.draft->enable_cf_batch();
  // the prefill's seed rows, sized for a 4096-row chunk with snapshots every 1024 (768 rows in 96
  // groups, 384 on the last rank), so that a prefill rarely has to grow them (which synchronises)
  // copy drafting (copy.h): every unit's token history and table, in one arena cut before the chunk pool is sized
  if (copy::mode() && opt.copy_mib > 0) {
    if (copy::mode() & copy::kAdapt)  // a relaxed accept takes drafts the sampler's token is not: the outcome the learner reads would run low
      for (const char* name : {"DSGB10_RELAX", "DSGB10_RELAX_P"})
        if (const char* e = getenv(name); e && atof(e) > 0.) die("model: DSGB10_COPY_ADAPT cannot run with %s=%s (the relaxed accept makes the learner's outcomes read low)", name, e);
    int ctx[kMaxUnits] = {};
    for (int s = 0; s < nslots; ++s) ctx[unit_of[s]] = slot_ctx_[s];
    sp.copy = std::make_unique<copy::Index>(ctx, nunits, (size_t)opt.copy_mib << 20, st);
    if (copy::copy_rows() > copy::kStepRows && (copy::mode() & copy::kRows)) {  // long copy steps (copy_run.h)
      sp.xlong = true;
      sp.xmask = copy::exact_mask(copy::copy_rows());
      for (int i = 0; i < ops::kNumWideBuckets; ++i)
        if (copy::bucket_rows(i) != ops::wide_bucket_rows(i)) die("model: copy_run.h's bucket %d holds %d rows, the engine's %d", i, copy::bucket_rows(i), ops::wide_bucket_rows(i));
      sp.lacc = dalloc<int>(3);
      sp.clp = dalloc<int>(16);
      sp.csave = dalloc<float>((size_t)3 * 2 * kMaxRows * kHead);
      CUDA_CHECK(cudaMemsetAsync(sp.lacc, 0, 3 * sizeof(int), st));
      CUDA_CHECK(cudaMemsetAsync(sp.clp, 0, 16 * sizeof(int), st));
      CUDA_CHECK(cudaMemsetAsync(sp.csave, 0, (size_t)3 * 2 * kMaxRows * kHead * sizeof(float), st));
      if (rank == 0)
        std::printf("copy: long steps on (DSGB10_COPY_ROWS=%d, DSGB10_COPY_ENTER=%d): exact bodies of %s rows in the one-session step graph, "
                    "up to %d drafts a step\n", copy::copy_rows(), copy::copy_enter(), copy::copy_rows() >= 64 ? "32 and 64" : "32",
                    copy::copy_rows() >= 64 ? 63 : 31);
    }
    if (rank == 0)
      std::printf("copy: drafting on, %.1f MiB of the %d MiB arena a rank (an estimate of one session's lookup: a few us a step, "
                  "not timed)\n", (double)sp.copy->bytes() / 1048576.0, opt.copy_mib);
  }
  sp.pf_rows = kSpecPfRows + 2 * kSnapRows, sp.pf_groups = 128;
  sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
  sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
  sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  sync();
}

void Model::Impl::spec_head_coded() {
  if (!spec->graphs.empty()) die("model: code_head after a spec step was captured");
  if (!opt.draft_fp8 && !opt.draft_head4) spec->draft->set_head_coded(head);  // dspark's Weights::head is this slot too
}

void Model::Impl::spec_copy_save(int k, int R, cudaStream_t s) {
  if (!spec || !spec->xlong || k < 0 || k > 2) return;
  k_copy_save<<<R, 128, 0, s>>>(ckvf, cscf, spec->csave + (size_t)k * 2 * kMaxRows * kHead);
  CUDA_CHECK(cudaGetLastError());
}

void Model::Impl::spec_hidden(int L, int R) {
  dspark::main_hidden(U(x), R, L - kSpecLayer0, spec->mh, true, st);
}

// ---- prefill: the draft module's windows -------------------------------------------------------------

void Model::Impl::spec_prefill_hidden(int L, int a, int M, const std::vector<int>& snaps) {
  if (L < kSpecLayer0) return;
  NVTX_RANGE("spec_hidden L%02d", L);
  Spec& sp = *spec;
  const Prefill& p = *pf;
  int C;
  const auto gs = pf_groups(a, M, p.rq, snaps, C);
  if (C > sp.pf_rows || (int)gs.size() > sp.pf_groups) {  // more rows than room for
    sync();
    cudaFree(sp.pf_mh);
    cudaFree(sp.pf_acc);
    cudaFreeHost(sp.pf_acc_h);
    sp.pf_rows = std::max(sp.pf_rows, C), sp.pf_groups = std::max(sp.pf_groups, (int)gs.size());
    sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
    sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
    sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  }
  // this rank's rows (the set's x row 0 is the chunk's row p.r0) into its block
  for (const PfGroup& g : gs)
    if (g.owner == rank)
      dspark::main_hidden(U(p.rs->x) + (size_t)(g.pos - a - p.r0) * kHcDim, g.rows, L - kSpecLayer0,
                          sp.pf_mh + ((size_t)rank * C + g.row) * dspark::kMainK, false, st);
}

void Model::Impl::spec_prefill_accept(int a, int M, int handle, const std::vector<int>& snaps, bool ced,
                                      bool sampled) {
  NVTX_RANGE("spec_accept");
  if (ced) {  // the replay's rows (ced_replay: spec_prefill_hidden(L, P - 128, 128, {})), then a snapshot at P
    if (!sampled) return;
    const int P = a + M;
    std::vector<int> at_end;
    if (std::count(snaps.begin(), snaps.end(), P)) at_end.push_back(P);
    return spec_prefill_accept(P - kReplay, kReplay, handle, at_end, false, true);
  }
  Spec& sp = *spec;
  int C;
  const auto gs = pf_groups(a, M, pf->rq, snaps, C);
  const comm::AgSeg seg{sp.pf_mh + (size_t)rank * C * dspark::kMainK, sp.pf_mh, (size_t)C * dspark::kMainK * 2};
  comm::allgather_multi(ch, &seg, 1, st);
  for (size_t i = 0; i < gs.size(); ++i) sp.pf_acc_h[2 * i] = gs[i].rows, sp.pf_acc_h[2 * i + 1] = gs[i].pos;
  // pinned staging: the next chunk's prefill() drains before it is written again
  CUDA_CHECK(cudaMemcpyAsync(sp.pf_acc, sp.pf_acc_h, gs.size() * 8, cudaMemcpyHostToDevice, st));
  for (size_t i = 0; i < gs.size(); ++i) {
    const PfGroup& g = gs[i];
    sp.draft->use_factor(sf);
    sp.draft->accept(sp.pf_mh + ((size_t)g.owner * C + g.row) * dspark::kMainK, sp.pf_acc + 2 * i,
                     sp.pf_acc + 2 * i + 1, st);
    if (g.snap >= 0) state_snap_spec(handle, g.snap);  // a snapshot's windows
  }
}

// ---- the spec step -------------------------------------------------------------------------------------

cudaGraphExec_t Model::Impl::spec_graph(int ctx) {
  Spec& sp = *spec;
  const auto it = sp.graphs.find({ctx, sf});
  if (it != sp.graphs.end()) return it->second;
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
  // the step's rows, and the switch's value
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  const int cert_bodies = cert.on && head_coded ? kMaxSessRows : 0;  // stack4
  // long copy steps (DSGB10_COPY_ROWS above 8): an exact body for each bucket of xmask after the plain and the certified bodies, each
  // body ending with its own sampler launch (the exact ones' grid is kMaxRows blocks), and a chunked accept of the final rows
  const bool xl = sp.xlong;
  int xrows[ops::kNumWideBuckets] = {}, nx = 0;
  if (xl)
    for (int i = 0; i < ops::kNumWideBuckets; ++i)
      if ((sp.xmask >> i) & 1) xrows[nx++] = ops::wide_bucket_rows(i);
  k_spec_in<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, h, cert_bodies, cert.samp ? 1 : 0, xl ? sp.xmask : 0,
                               kMaxSessRows + cert_bodies, rope_y16_rows);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // the switch: body R - 1 runs R rows. One session's step has at most kMaxSessRows rows (next_in: a given
  // step's, from serve's small turns of up to --small-rows; a verify step's 1 + kDrafts), so that many bodies,
  // whatever kMaxRows (B4: the batch steps of several sessions have graphs of their own).
  constexpr int kBodies = kMaxSessRows;
  static_assert(kBodies <= ops::kLowRows && kBodies >= 1 + ops::kDrafts, "the spec switch's bodies");
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = h;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = kBodies + cert_bodies + nx;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
  mh_on = true;
  for (int i = 0; i < kBodies + cert_bodies + nx; ++i) {  // stack4: bodies kBodies.. are the certified ones of R = i - kBodies + 1; then the exact ones
    const bool xb = i >= kBodies + cert_bodies;
    const int R = xb ? xrows[i - kBodies - cert_bodies] : i % kBodies + 1;
    cert_cap = !xb && i >= kBodies;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[i], nullptr, nullptr, 0, mode));
    g_xbody = xb;
    forward_rows(R, ctx, 0, nullptr, 0);
    g_xbody = false;
    if (xl)  // each body ends with its own sampler launch: the plain ones' grid of kLowRows blocks, the exact ones' of their budget (32 or 64 rows: kStdWideRows)
      ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, xb ? ops::row_budget(R) : ops::kLowRows);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cert_cap = false;
  }
  mh_on = false;
  size_t nodes = 0;
  for (int i = 0; i < kBodies + cert_bodies + nx; ++i) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[i], nullptr, &k));
    nodes += k;
  }
  sp.nodes = nodes;
  // the verdicts (the sampler's grid of kLowRows blocks: the bodies hold at most that many rows), the draft
  // module, the next step's rows, the publication
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &sw, nullptr, 1, mode));
  if (!xl) ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::kLowRows);
#ifdef DSGB10_DEV
  if (sp.mhd) k_mh_dump<<<kMaxSessRows, 256, 0, st>>>(sp.mh, in_d, sp.mhd);  // stack4: data collection
#endif
  // the step's session's windows (every entry of its slot table holds its slot)
  const int* slot = nunits > 1 ? in_d->slot : nullptr;
  sp.draft->use_factor(sf);
  if (!xl) {
    sp.draft->accept(sp.mh, &sp.ss->count, &sp.ss->pos0, st, slot);
  } else {
    // long copy steps: the carries first (a step of more than 16 rows left the rejected rows' projections in them), the accept of the
    // last kMaxAcc final rows (the draft pass's anchor), then a loop over the final rows before them, kMaxAcc a chunk
    cudaGraphConditionalHandle hw;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hw, g, 0, 0));
    k_run_acc<<<1, 32, 0, st>>>(in_d, sp.ss, sp.lacc, sp.clp, hw);
    CopyCarry cc{};
    for (int y = 0; y < 3; ++y) cc.kv[y] = kvs0[y].carry_kv, cc.sc[y] = kvs0[y].carry_sc;
    cc.stride = KvSrc::kCarryStride;
    k_run_repair<<<dim3(16, 3), 128, 0, st>>>(in_d, sp.ss, sp.csave, cc);
    CUDA_CHECK(cudaGetLastError());
    sp.draft->accept(sp.mh, sp.lacc, sp.lacc + 1, st, slot, sp.lacc + 2);
    const cudaGraphNode_t* wdeps = nullptr;
    size_t wnd = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &wdeps, nullptr, &wnd));
    const std::vector<cudaGraphNode_t> wtail(wdeps, wdeps + wnd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cudaGraphNodeParams wp{};
    wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = hw;
    wp.conditional.type = cudaGraphCondTypeWhile;
    wp.conditional.size = 1;
    cudaGraphNode_t wn;
    CUDA_CHECK(cudaGraphAddNode(&wn, g, wtail.data(), nullptr, wtail.size(), &wp));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, wp.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
    sp.draft->accept(sp.mh, sp.clp, sp.clp + 1, st, nunits > 1 ? sp.clp + 8 : nullptr, sp.clp + 2, sp.clp + 3);
    k_run_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.clp, hw);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(wp.conditional.phGraph_out[0], nullptr, &kn));
    nodes += kn;
    sp.nodes = nodes;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &wn, nullptr, 1, mode));
  }
  static const int dynL = getenv("DSGB10_DRAFT_DYN") ? atoi(getenv("DSGB10_DRAFT_DYN")) : 0;
  if (dynL > 0 && dspark::draft_rows() > dspark::kDraftModel) {  // a switch over two draft passes (the model's rows / the long block)
    cudaGraphConditionalHandle hd;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hd, g, 0, 0));
    k_spec_dyn<<<1, 32, 0, st>>>(in_d, sp.ss, copy::Args{sp.copy ? sp.copy->dev() : nullptr, nullptr}, hd, dynL);
    CUDA_CHECK(cudaGetLastError());
    const cudaGraphNode_t* ddeps = nullptr;
    size_t dn = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &ddeps, nullptr, &dn));
    const std::vector<cudaGraphNode_t> dtail(ddeps, ddeps + dn);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cudaGraphNodeParams dp{};
    dp.type = cudaGraphNodeTypeConditional;
    dp.conditional.handle = hd;
    dp.conditional.type = cudaGraphCondTypeSwitch;
    dp.conditional.size = 2;
    cudaGraphNode_t dsw;
    CUDA_CHECK(cudaGraphAddNode(&dsw, g, dtail.data(), nullptr, dtail.size(), &dp));
    for (int b = 0; b < 2; ++b) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, dp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
      sp.draft->draft(&sp.ss->bonus, st, slot, 0, b ? dspark::draft_rows() : dspark::kDraftModel);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &dsw, nullptr, 1, mode));
    if (rank == 0 && !sp.quiet)
      std::printf("spec: draft pass by step (DSGB10_DRAFT_DYN=%d): %d rows after %d accepted drafts and no live copy cursor, else %d\n",
                  dynL, dspark::draft_rows(), dynL, dspark::kDraftModel);
  } else {
    sp.draft->draft(&sp.ss->bonus, st, slot);
  }
  if (opt.tree_probe) {  // EXPERIMENT (docs/engine.md, "Draft trees")
    sp.draft->probe(in_d->probe, st);
    k_probe_out<<<1, 128, 0, st>>>(in_d, sp.draft->probe_out(), out_h);
  }
  k_spec_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.draft->tokens(), sp.draft->survival(), out_h, sp.draft->cf_raw(),
                                copy::Args{sp.copy ? sp.copy->dev() : nullptr, nullptr});
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  sp.graphs.emplace(std::make_pair(ctx, sf), e);
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the step graph of context %d (%zu nodes in its bodies) in %.2f s (CPU), %.1f MiB of device "
                "memory\n", ctx, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// B3 (docs/batching.md): the batch spec step of a context bucket, drafts across sessions. The one-session
// step's shape, with the rows laid out on the device (k_spec_in_batch), the verdicts per entry (k_sample);
// then the accepts under if nodes, one per entry (from its rows (row0) into its slot's windows (its slot
// table), its anchor into the draft module's batch_start()[k]); then one draft pass over the entries on
// (phase 2a: a switch over their number S, body S - 1 running passes of at most dspark::kBatchEnts entries
// over the compact list, each pass draft_batch with the weights read once); then one gate kernel over the
// entries and the publication. The passes run one after the other (they share the draft module's batch
// buffers, and the ring's collectives run in one order on every rank). Captured only with Options::slots
// > 1; the one-session graph above is not touched.
cudaGraphExec_t Model::Impl::spec_batch_graph(int ctx) {
  Spec& sp = *spec;
  const auto it = sp.bgraphs.find({ctx, sf});
  if (it != sp.bgraphs.end()) return it->second;
  if (sp.bents < 2) die("model: a batch spec step needs Options::slots > 1");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle hsw, hpass;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hsw, g, 0, 0));
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hpass, g, 0, 0));
  // DIAGNOSTICS (the batch graph's first instantiation failed on the ring, 2026-10-13): --bgraph-bodies N
  // captures N switch bodies only; --bgraph-noif runs the entries' accepts without if nodes (every entry's,
  // on or not: a check of the graph's structure, not of the outputs); --bgraph-check runs every entry's
  // one-session draft after the pass and counts the words that differ (k_spec_draft_check)
  // wide64 (DSGB10_WIDE=W, W > kDecodeRows): after the bodies of 1..16 rows, one per wide bucket up to W rows
  const int wide = spec_wide_rows();
  const int nwide = wide > kDecodeRows ? ops::spec_body(wide) - kDecodeRows + 1 : 0;
  const int bodies = opt.bgraph_bodies > 0 ? std::min(kDecodeRows, opt.bgraph_bodies) : kDecodeRows + nwide;
  const bool noif = opt.bgraph_noif, check = opt.bgraph_check;
  const bool acc_all = accept_all_on();  // DSGB10_ACCEPT_ALL: no accept an entry; the passes' bodies accept their entries
  if (acc_all && rank == 0 && sp.bgraphs.empty())
    std::printf("batch steps: DSGB10_ACCEPT_ALL=1: one accept for the entries on (Draft::accept_all), not one an entry\n");
  IfHandles hif{}, hchk{};
  hif.n = noif || acc_all ? 0 : sp.bents;  // a handle per if node, no more: a handle no node uses is an error at instantiate
  for (int k = 0; k < hif.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hif.h[k], g, 0, 0));
  hchk.n = check ? sp.bents : 0;
  for (int k = 0; k < hchk.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hchk.h[k], g, 0, 0));
  // the step's rows, the switch's value, the ifs' and the passes' switch's
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  k_spec_in_batch<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, sp.row0, sp.stab, sp.bent, sp.pstab, hsw, hif, hpass,
                                     hchk, rope_y16_rows);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // the switch: body R - 1 runs R rows (the one-session step's bodies, captured again)
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = hsw;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = bodies;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
  mh_on = true;
  for (int b = 0; b < bodies; ++b) {  // body b: b + 1 rows, or a wide bucket's rows (pad rows past the step's)
    const int R = b < kDecodeRows ? b + 1 : ops::wide_bucket_rows(b - kDecodeRows);
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
    forward_rows(R, ctx, 0, nullptr, 0);
    // the verdicts, per entry: the sampler's grid by the body's rows (16 rows: the launch of before wide64; 17 to 64: the 64-row
    // instance, whatever the build; 80 and 96: the 96-row one; 112 and 128: the 128-row one)
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::row_budget(R));
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  mh_on = false;
  size_t nodes = 0;
  for (int b = 0; b < bodies; ++b) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[b], nullptr, &k));
    nodes += k;
  }
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &sw, nullptr, 1, mode));
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  std::vector<cudaGraphNode_t> tail(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // the entries' accepts, each under its if: entry k's final rows from its row0 into its slot's windows,
  // its anchor into the draft module's batch_start()[k] (what the pass reads)
  std::vector<cudaGraph_t> ifbody;
  for (int k = 0; k < (acc_all ? 0 : sp.bents); ++k) {
    cudaGraph_t body = nullptr;
    cudaGraphNode_t node = nullptr;
    if (!noif) {
      cudaGraphNodeParams ip{};
      ip.type = cudaGraphNodeTypeConditional;
      ip.conditional.handle = hif.h[k];
      ip.conditional.type = cudaGraphCondTypeIf;
      ip.conditional.size = 1;
      CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
      body = ip.conditional.phGraph_out[0];
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    } else {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    }
    const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
    sp.draft->use_factor(sf);
    sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k, sp.draft->batch_start() + k);
    if (!noif) {
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
      nodes += kn;
      ifbody.push_back(body);
      tail.assign(1, node);
    } else {
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      tail.assign(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
  }
  // the draft passes over the entries on, after the last accept: a switch over their number S (the
  // device's: k_spec_in_batch sets S - 1), body S - 1 running passes of at most kBatchEnts entries over
  // the compact list (bent, pstab), each entry's token its bonus in its SpecState
  {
    cudaGraphNodeParams pp{};
    pp.type = cudaGraphNodeTypeConditional;
    pp.conditional.handle = hpass;
    pp.conditional.type = cudaGraphCondTypeSwitch;
    pp.conditional.size = ops::pass_bodies(sp.bents);
    cudaGraphNode_t psw;
    CUDA_CHECK(cudaGraphAddNode(&psw, g, tail.data(), nullptr, tail.size(), &pp));
    for (int pb = 0; pb < ops::pass_bodies(sp.bents); ++pb) {
      const int S = pb + 1;  // the entries this body runs: a body for every count, no padding (spec_batch.h)
      cudaGraph_t body = pp.conditional.phGraph_out[pb];
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
      if (acc_all) {  // the S entries on (bent) accept their final rows first: what their accepts an entry each wrote, byte for byte
        dspark::Draft::AcceptAll aa{};
        aa.ent = sp.bent, aa.n = S;
        aa.count = &sp.ss[0].count, aa.pos0 = &sp.ss[0].pos0;
        aa.stride = (int)(sizeof(ops::SpecState) / sizeof(int32_t));
        aa.row0 = sp.row0, aa.slot = sp.stab, aa.on = in_d->sess_on;
        sp.draft->use_factor(sf);
        sp.draft->accept_all(sp.mh, aa, st);
      }
      // wide64: DSGB10_DRAFT1=T: T or more entries draft in one pass (Draft::draft_batch_wide), not passes of 3
      const int per = draft1_min() > 0 && S >= draft1_min() ? S : dspark::kBatchEnts;
      for (int c0 = 0; c0 < S; c0 += per) {
        dspark::Draft::BatchPass bp{};
        bp.ent = sp.bent + c0;
        bp.n = std::min(per, S - c0);
        bp.tok = &sp.ss[0].bonus;
        bp.tok_stride = (int)(sizeof(ops::SpecState) / sizeof(int32_t));
        bp.slot = sp.pstab + (size_t)c0 * ops::kBatchDrafts;
        sp.draft->draft_batch(bp, st);
      }
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
      nodes += kn;
    }
    tail.assign(1, psw);
  }
  // DIAGNOSTICS (--bgraph-check): every entry's one-session draft after the pass, under its own if (its
  // accept once more, so that its anchor is in draft()'s buffer; the windows get the same values again),
  // and the words of its drafts and confidence that differ from the pass's, counted in sp.mism
  for (int k = 0; k < hchk.n; ++k) {
    cudaGraphNodeParams ip{};
    ip.type = cudaGraphNodeTypeConditional;
    ip.conditional.handle = hchk.h[k];
    ip.conditional.type = cudaGraphCondTypeIf;
    ip.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
    cudaGraph_t body = ip.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
    sp.draft->use_factor(sf);
    sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k);
    sp.draft->draft(&sp.ss[k].bonus, st, slot, k);
    k_spec_draft_check<<<1, 32, 0, st>>>(sp.draft->ids(), sp.draft->confidence(), sp.draft->batch_ids(k),
                                         sp.draft->batch_confidence(k), sp.mism);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
    nodes += kn;
    ifbody.push_back(body);
    tail.assign(1, node);
  }
  sp.bnodes = nodes;
  // the gates, one kernel over the entries on, then the publication
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
  static_assert(ops::kMaxSess <= 32, "k_spec_gate_batch_all: a thread per entry");
  // the batch gate's options (every one off by default; GateOpt): the survival it reads (the MLP's with
  // DSGB10_BATCH_CF=1), the correction, the trim of steps within kDecodeRows rows
  static const GateOpt gopt = [&] {
    GateOpt o{};
    const BatchTrim& bt = batch_trim();
    o.tc0 = bt.tc0, o.tc1 = bt.tc1;
    o.trim16 = bt.trim16;
    if (const char* e = getenv("DSGB10_BATCH_CAL"); e && *e) {
      float* c = o.cal;
      if (std::sscanf(e, "%f,%f,%f,%f,%f,%f,%f,%f,%f,%f", c, c + 1, c + 2, c + 3, c + 4, c + 5, c + 6, c + 7, c + 8,
                      c + 9) != 2 * ops::kBatchDrafts)
        die("spec: DSGB10_BATCH_CAL=%s: not %d numbers (a1,b1,..,a5,b5)", e, 2 * ops::kBatchDrafts);
      o.has_cal = 1;
    }
    return o;
  }();
  GateOpt go = gopt;
  const bool use_cf = sp.draft->cf_batch() && getenv("DSGB10_BATCH_CF") && atoi(getenv("DSGB10_BATCH_CF")) > 0;
  k_spec_gate_batch_all<<<1, 32, 0, st>>>(in_d, sp.ss, sp.draft->batch_tokens(0), 8,
                                          use_cf ? sp.draft->batch_cf_survival(0) : sp.draft->batch_survival(0), 16, out_h,
                                          go, copy::Args{sp.copy ? sp.copy->dev() : nullptr, sp.row0});
  k_spec_publish_batch<<<1, 32, 0, st>>>(in_d, out_h);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  const cudaError_t ie = cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority);
  if (ie != cudaSuccess) {  // DIAGNOSTICS: what the graph holds, then the error
    size_t ng = 0;
    cudaGraphGetNodes(g, nullptr, &ng);
    std::fprintf(stderr, "spec batch graph: instantiate failed (%s): %zu top nodes, %d switch bodies, %d if bodies\n",
                 cudaGetErrorString(ie), ng, bodies, (int)ifbody.size());
    for (size_t b = 0; b < ifbody.size() && b < 1; ++b) {
      size_t kn = 0;
      cudaGraphGetNodes(ifbody[b], nullptr, &kn);
      std::vector<cudaGraphNode_t> nodes_(kn);
      cudaGraphGetNodes(ifbody[b], nodes_.data(), &kn);
      int types[16] = {};
      for (size_t i = 0; i < kn; ++i) {
        cudaGraphNodeType t;
        if (cudaGraphNodeGetType(nodes_[i], &t) == cudaSuccess && (int)t < 16) ++types[(int)t];
      }
      std::fprintf(stderr, "spec batch graph: if body %zu: %zu nodes; by type:", b, kn);
      for (int t = 0; t < 16; ++t)
        if (types[t]) std::fprintf(stderr, " %d:%d", t, types[t]);
      std::fprintf(stderr, "\n");
    }
    cudaGetLastError();
    CUDA_CHECK(ie);
  }
  CUDA_CHECK(cudaGraphDestroy(g));
  sp.bgraphs.emplace(std::make_pair(ctx, sf), e);
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the batch step graph of context %d (%d entries, %zu nodes in its bodies) in %.2f s (CPU), %.1f "
                "MiB of device memory\n", ctx, sp.bents, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC,
                ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// The step graphs of every context now (serve's startup): the device memory a graph takes (its conditional
// bodies live on the device) would otherwise have to be free in the middle of a session. One graph serves
// every context (scan_ctx), so the sweep captures one per window level a context can reach (factor 16's always; 32's when
// the context window exceeds 1M, 64's when it exceeds 2M: a graph's kernels bake the level's scan buffers, the scans' split
// and whether the YaRN table's tail is written; a step of any level rotates each row by its own factor). With session slots,
// the batch step's graphs too. Counted before the chunk pool is sized, so no capture happens while serving. Serving past 1M
// (lazy_win) captures level 0's only: the graphs of levels 32 and 64 are captured when their window opens, out of the
// pool's memory (window.cu).
void Model::Impl::spec_graphs() {
  if (!spec) die("model: spec_graphs without bind_spec");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const int sf0 = sf;
  std::vector<int> facs{16};
  for (int f = 32; !lazy_win && f <= 64 && 65536 * (f / 2) < opt.max_ctx; f *= 2) facs.push_back(f);
  spec->quiet = true;
  for (const int f : facs) {
    sf = f;
    spec_graph(scan_ctx(0));
  }
  spec->quiet = false;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0)
    std::printf("spec: %zu step graph%s (factors up to %d, contexts up to %d; %zu nodes in its bodies) in %.1f s (CPU), %.2f GiB of "
                "device memory\n", spec->graphs.size(), spec->graphs.size() == 1 ? "" : "s", facs.back(), opt.max_ctx, spec->nodes,
                (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1073741824.0);
  win_gcost = free0 > free1 ? free0 - free1 : 0;
  if (spec->bents < 2) {
    sf = sf0;
    return;
  }
  const clock_t t1 = clock();
  size_t free2 = 0;
  spec->quiet = true;
  for (const int f : facs) {
    sf = f;
    spec_batch_graph(scan_ctx(0));
  }
  spec->quiet = false;
  sf = sf0;
  CUDA_CHECK(cudaMemGetInfo(&free2, &total));
  win_gcost += free1 > free2 ? free1 - free2 : 0;
  if (rank == 0)
    std::printf("spec: %zu batch step graph%s of up to %d entries (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB "
                "of device memory\n", spec->bgraphs.size(), spec->bgraphs.size() == 1 ? "" : "s", spec->bents,
                spec->bnodes, (double)(clock() - t1) / CLOCKS_PER_SEC, ((double)free1 - (double)free2) / 1073741824.0);
  // The report of what the entries past 16 add: the batch graphs' memory in MiB a rank, with the bodies they hold, and the draft module's
  // buffers beside it (the one-pass drafter's arena is sized by kWideRows). Compare it with the line of the engine before this build (the
  // same start, 16 entries): the difference comes out of the pool's side of the start-up promise.
  if (rank == 0)
    std::printf("spec: batch step graphs: %.1f MiB a rank for %zu graph%s; each graph holds %d row bodies, %d draft-pass bodies (1 to %d "
                "entries, one each) and %d accepts; draft module's batch buffers %.1f MiB a rank (kWideRows %d); row limit %d (DSGB10_WIDE), "
                "build limit %d (DSK_WIDE_ROWS), widest body %d rows\n",
                ((double)free1 - (double)free2) / 1048576.0, spec->bgraphs.size(), spec->bgraphs.size() == 1 ? "" : "s",
                (opt.bgraph_bodies > 0 ? std::min(kDecodeRows, opt.bgraph_bodies) : kDecodeRows) +
                    (spec_wide_rows() > kDecodeRows ? ops::spec_body(spec_wide_rows()) - kDecodeRows + 1 : 0),
                ops::pass_bodies(spec->bents), spec->bents, spec->bents,
                spec->draft ? (double)spec->draft->batch_arena_bytes() / 1048576.0 : 0.0, (int)dspark::kWideRows, spec_row_cap(), kMaxRows,
                spec_wide_rows() > kDecodeRows ? ops::spec_body_rows(spec_wide_rows()) : kDecodeRows);
}

void Model::Impl::spec_use_slot(int s) {
  if (spec && spec->draft) spec->draft->use_slot(s);
}

void Model::Impl::spec_fill(ops::StepIn& in, int mode, const SpecCfg& c) {
  in.spec = mode;
  in.thresh = c.thresh;
  in.max_drafts = std::max(0, std::min(dspark::draft_rows(), c.max_drafts));
  in.pos_end = std::min(c.pos_end, opt.max_ctx);
  in.force = c.force;
  std::copy(c.probe, c.probe + ops::kDrafts, in.probe);
  in.gate = c.gate;
  std::copy(c.step_ms, c.step_ms + ops::kDrafts + 1, in.step_ms);
  // copy rows reach past the chain's: the modelled ms of 6 and 7 drafts, by the last difference
  copy::extend_step_ms(in.step_ms, dspark::draft_rows(), ops::kCopyDrafts);
  in.copy = spec && spec->copy ? copy::mode() | (spec->xlong ? copy::long_bits() : 0) : 0;
  in.copy_min = copy::min_match();
}

uint64_t Model::Impl::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c) {
  if (!spec) die("model: launch_spec without bind_spec");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxSessRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot])  // the switch has kMaxSessRows bodies
    die("model: bad spec step R=%d pos0=%d (at most %d rows: one session's)", R, pos0, kMaxSessRows);
  for (int r = 0; r < R; ++r)
    if (tokens[r] < 0) die("model: launch_spec takes the step's tokens");
  ensure_mapped(cur_slot, pos_last);
  sf = slot_fac[cur_slot];
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  spec_fill(in, ops::kSpecGiven, c);
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    hist_put(hist, pos0, R, tokens);
    engram_prepare(pos0, R, seq, R);
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  if (!spec) die("model: launch_verify without bind_spec");
  if (pos_bound < 0) die("model: launch_verify(%d)", pos_bound);
  sf = slot_fac[cur_slot];
  ensure_mapped(cur_slot, pos_bound);  // the rows are the device's: pos_bound is the highest position they can reach
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  const int32_t none = 0;
  ops::StepIn& in = next_in(n, 1, 0, &none, sp);
  spec_fill(in, ops::kSpecVerify, c);
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = false;
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(std::min(pos_bound, opt.max_ctx - 1)));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

// ---- B3: batch spec steps ----------------------------------------------------------------------------

void Model::Impl::spec_fill_batch(ops::StepIn& in, int mode, const SpecBatch& b) {
  spec_fill(in, mode, b.cfg);
  in.sbatch = 1;
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const bool has = k < b.n;
    in.sess_on[k] = has && b.on[k] ? 1 : 0;
    in.sess_slot[k] = has ? unit_of[b.slot[k]] : 0;
    in.scap[k] = has ? std::max(0, std::min(ops::kBatchDrafts, b.cap[k])) : 0;
    in.spos_end[k] = has ? std::min(b.pos_end[k], slot_ctx_[b.slot[k]]) : 0;
    in.sthresh[k] = has ? b.thresh[k] : 0.f;
    in.sess_fac[k] = (int8_t)(has ? slot_fac[b.slot[k]] : 16);
  }
  in.rbudget = b.budget > 0 ? std::min(b.budget, spec_row_cap()) : 0;
  in.wsmin = wide_smin();
  const std::array<float, 4>& wc = wide_cost();
  for (int i = 0; i < 4; ++i) in.wcost[i] = wc[i];
  // the bodies past 96 rows priced by the measured table (ops::wide_step_price): R112/R96 and R128/R96 at 24 sessions, then at 32
  const std::array<float, 4>& wb = wide_price();
  for (int i = 0; i < 4; ++i) in.wbig[i] = wb[i];
}

// The checks a batch spec step needs (every rank passes the same): the entries on, each in a slot of its
// own, and their next rows (1 + cap each) within kMaxRows and a session's rows. Returns the entries on.
int Model::Impl::spec_batch_check(const SpecBatch& b, bool given) {
  if (!spec) die("model: batch spec step without bind_spec");
  if (spec->bents < 2) die("model: batch spec steps need Options::slots > 1");
  if (b.n < 1 || b.n > spec->bents) die("model: a batch spec step of %d entries (at most %d)", b.n, spec->bents);
  int S = 0, rows = 0;
  for (int k = 0; k < b.n; ++k) {
    if (!b.on[k]) continue;
    ++S;
    if (b.slot[k] < 0 || b.slot[k] >= nslots) die("model: batch spec entry %d in slot %d", k, b.slot[k]);
    for (int q = 0; q < k; ++q)
      if (b.on[q] && b.slot[q] == b.slot[k]) die("model: batch spec entries %d and %d share slot %d", q, k, b.slot[k]);
    if (b.cap[k] < 0 || b.cap[k] > ops::kBatchDrafts || 1 + b.cap[k] > kMaxSessRows)
      die("model: batch spec entry %d with %d drafts", k, b.cap[k]);
    rows += 1 + b.cap[k];
    if (given && (b.token[k] < 0 || b.pos0[k] < 0 || b.pos0[k] >= slot_ctx_[b.slot[k]]))
      die("model: batch spec entry %d: token %d at %d", k, b.token[k], b.pos0[k]);
  }
  if (S < 1) die("model: a batch spec step with no entry on");
  int sl[ops::kMaxSess], ns = 0;  // the step's window level: the largest YaRN factor of the entries on
  for (int k = 0; k < b.n; ++k)
    if (b.on[k]) sl[ns++] = b.slot[k];
  sf = level_of_slots(sl, ns);
  if (b.budget > 0 ? S > std::min(b.budget, spec_row_cap()) : rows > spec_row_cap())
    die("model: a batch spec step of %d entries whose next rows could reach %d (cap %d, budget %d)", S, rows, spec_row_cap(),
        b.budget);
  return S;
}

uint64_t Model::Impl::launch_spec_batch(const SpecBatch& b) {
  spec_batch_check(b, true);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int R = 0, pos_last = 0;
  int rslot[kMaxRows];  // each row's server slot (its factor's)
  for (int k = 0; k < b.n; ++k) {  // one row per entry on, in entry order
    if (!b.on[k]) continue;
    in.tokens[R] = b.token[k], in.pos[R] = b.pos0[k], in.slot[R] = unit_of[b.slot[k]], in.sess[R] = k;
    rslot[R] = b.slot[k];
    pos_last = std::max(pos_last, b.pos0[k]);
    ensure_mapped(b.slot[k], b.pos0[k]);
    ++R;
  }
  for (int r = R; r < kMaxRows; ++r) {  // the entries past R repeat the last row's
    in.tokens[r] = in.tokens[R - 1];  // a pad row repeats the last row's token too (its Engram lookup is the body's)
    in.pos[r] = in.pos[R - 1], in.slot[r] = in.slot[R - 1], in.sess[r] = in.sess[R - 1];
  }
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = R;
  in.nsess = b.n;
  in.step = (uint32_t)n;
  spec_fill_batch(in, ops::kSpecGiven, b);
  step_rope(in, [&](int r) { return slot_fac[rslot[std::min(r, R - 1)]]; });  // k_spec_in_batch makes the offsets again, the same
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    const int body_rows = ops::spec_body_rows(R);
    if (body_rows < R) die("model: a given step of %d rows in a body of %d", R, body_rows);
    engram_rows(R, in.tokens, in.pos, in.slot, seq, body_rows);
  }
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify_batch(const SpecBatch& b) {
  spec_batch_check(b, false);
  if (b.pos_bound < 0) die("model: launch_verify_batch(%d)", b.pos_bound);
  for (int k = 0; k < b.n; ++k)  // the rows are the device's: each entry's highest position (SpecBatch::bound), else the step's
    if (b.on[k]) ensure_mapped(b.slot[k], b.per_entry_bound ? b.bound[k] : b.pos_bound);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int slot0 = 0;
  for (int k = 0; k < b.n; ++k)
    if (b.on[k]) {
      slot0 = unit_of[b.slot[k]];
      break;
    }
  for (int r = 0; r < kMaxRows; ++r) in.tokens[r] = 0, in.pos[r] = 0, in.slot[r] = slot0, in.sess[r] = 0;  // the device's
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = 1;  // the device's
  in.nsess = b.n;
  in.step = (uint32_t)n;
  spec_fill_batch(in, ops::kSpecVerify, b);
  step_rope(in, [](int) { return 16; });  // the device's: k_spec_in_batch lays the factors out from sess_fac with the rows
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = true;
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(std::min(b.pos_bound, opt.max_ctx - 1)));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

// ---- Model ------------------------------------------------------------------------------------------
#ifdef DSGB10_DEV
const uint16_t* Model::mh_dump(uint64_t n) const {
  return d_->spec && d_->spec->mhd ? d_->spec->mhd + (size_t)(n % ops::kOutSlots) * kMaxSessRows * dspark::kMainK : nullptr;
}
#endif

void Model::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) { d_->bind_spec(wf, draft); }
int Model::spec_batch_entries() const { return d_->spec ? d_->spec->bents : 0; }
int Model::spec_batch_rows() const { return detail::spec_row_cap(); }
unsigned Model::spec_batch_mismatches() const {
  if (!d_->spec || !d_->spec->mism) return 0;
  unsigned n = 0;
  CUDA_CHECK(cudaMemcpy(&n, d_->spec->mism, sizeof n, cudaMemcpyDeviceToHost));
  return n;
}
uint64_t Model::launch_spec_batch(const SpecBatch& b) { return d_->launch_spec_batch(b); }
uint64_t Model::launch_verify_batch(const SpecBatch& b) { return d_->launch_verify_batch(b); }
void Model::spec_graphs() { d_->spec_graphs(); }
float Model::gpu_ms(uint64_t n) const {
  if (n >= d_->n_steps || n + ops::kOutSlots < d_->n_steps) die("model: gpu_ms of step %llu", (unsigned long long)n);
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
bool Model::spec() const { return d_->spec != nullptr; }
uint64_t Model::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c) {
  return d_->launch_spec(R, pos0, tokens, sp, c);
}
uint64_t Model::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  return d_->launch_verify(sp, c, pos_bound);
}

namespace copy::test {
void gate_one(const ops::StepIn* in, ops::SpecState* ss, const int* drafts, const float* surv, ops::SampleOut* outs, Args cp, cudaStream_t s) {
  detail::k_spec_next<<<1, 32, 0, s>>>(in, ss, drafts, surv, outs, nullptr, cp);
}
void gate_batch(const ops::StepIn* in, ops::SpecState* ss, const int* tok0, int tok_stride, const float* surv0, int surv_stride,
                ops::SampleOut* outs, Args cp, cudaStream_t s) {
  detail::GateOpt opt{};
  detail::k_spec_gate_batch_all<<<1, 32, 0, s>>>(in, ss, tok0, tok_stride, surv0, surv_stride, outs, opt, cp);
}
}  // namespace copy::test

}  // namespace model

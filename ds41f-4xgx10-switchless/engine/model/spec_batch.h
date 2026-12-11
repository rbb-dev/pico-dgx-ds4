// B3 (docs/batching.md): the batch spec step's layout and verdicts, one code for the device (spec.cu's
// k_spec_in_batch, sample.cu's k_sample) and the host (tests/spec_batch_test.cu checks them against a
// reference per entry, no GPU needed).
#pragma once
#include "model/ops.h"

namespace model::ops {

// wide64 (docs/wide64.md): a batch spec step of R > kDecodeRows rows runs the switch body of the smallest bucket
// that holds it, its rows past R pad rows (copies of row R - 1, masked from every state write). Bodies 0 .. 15: R
// rows exactly; 16 + i: kWideBuckets[i] rows. Buckets 80 and 96 are the steps of 65 to 96 rows of a 96 or 128 build, 112 and 128 the
// steps of 97 to 128 rows of a 128 build (kMaxRows): a body is captured only when the start's row limit (DSGB10_WIDE, at most the
// build's) reaches it, so a 64-row start has the eight it had and a 96-row start the ten.
// model/copy_run.h's bucket_rows is the same list (spec.cu stops the start when the two differ).
constexpr int kNumWideBuckets = 12;
__host__ __device__ inline int wide_bucket_rows(int i) {
  const int b[kNumWideBuckets] = {20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128};
  return b[i];
}
__host__ __device__ inline int spec_body(int R) {  // the switch body of a step of R rows
  if (R <= kDecodeRows) return R - 1;
  int i = 0;
  while (i < kNumWideBuckets - 1 && wide_bucket_rows(i) < R) ++i;
  return kDecodeRows + i;
}
__host__ __device__ inline int spec_body_rows(int R) {  // the rows that body runs
  return R <= kDecodeRows ? R : wide_bucket_rows(spec_body(R) - kDecodeRows);
}

// The price of a step of R rows in the gate's tokens-per-ms trim (ms, on the line's scale): R <= kDecodeRows: wcost[0] + wcost[1] R; a
// wide body of Rb rows: wcost[2] + wcost[3] Rb (the line, DSGB10_WIDE_COST). A body past 96 rows with a measured table (wbig: the full
// step's ms in the 112- and in the 128-row body over its ms in the 96-row body, at 24 and at 32 sessions; DSGB10_WIDE_PRICE) costs the
// line's price of the 96-row body times that ratio at the step's sessions (linear from 24 to 32, the nearer point outside them). The trim
// compares prices only by their ratios, so a measured ratio carries over to the line's scale, which reads the wide steps low by a
// constant share. A table of zeros gives the line: the trims choose as without one. The same values on every rank.
__host__ __device__ inline float wide_step_price(const float* wcost, const float* wbig, int sessions, int R) {
  if (R <= kDecodeRows) return wcost[0] + wcost[1] * R;
  const int rb = spec_body_rows(R);
  const float line = wcost[2] + wcost[3] * rb;
  if (rb <= 96) return line;
  const int i = rb <= 112 ? 0 : 1;  // the 112- or the 128-row body
  const float r24 = wbig[i], r32 = wbig[2 + i];
  if (!(r24 > 0.f) || !(r32 > 0.f)) return line;
  const float r = sessions <= 24 ? r24 : sessions >= 32 ? r32 : r24 + (r32 - r24) * ((float)(sessions - 24) / 8.f);
  return (wcost[2] + wcost[3] * 96) * r;
}

// A batch verify step's rows from the entries' spec states: the entries on (sess_on), in entry order,
// each its next_rows rows (its bonus token, then its drafts) at next_pos0 .., with its slot (sess_slot), its
// YaRN factor (sess_fac) and its entry index in sess[]; the entries past R repeat the last row's; row0[k] entry k's
// first row (an entry off: where it would have started). Returns R, which the host keeps within
// kMaxRows (the entries' caps) and above 0 (it launches with an entry on).
__host__ __device__ inline int spec_batch_layout(StepIn& d, const SpecState* ss, int* row0) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int R = 0;
  for (int k = 0; k < ns; ++k) {
    row0[k] = R;
    if (!d.sess_on[k]) continue;
    int nk = ss[k].next_rows;
    nk = nk < 1 ? 1 : nk > kSessTok ? kSessTok : nk;
    for (int j = 0; j < nk && R < kMaxRows; ++j, ++R) {
      d.tokens[R] = ss[k].next_tok[j];
      d.pos[R] = ss[k].next_pos0 + j;
      d.slot[R] = d.sess_slot[k];
      d.fac[R] = d.sess_fac[k];
      d.sess[R] = k;
    }
  }
  for (int k = ns; k < kMaxSess; ++k) row0[k] = 0;
  if (R < 1) R = 1;  // never: the host launches with an entry on
  d.rows = R;
  for (int r = R; r < kMaxRows; ++r) {  // the entries past R repeat the last row's (wide64: its token too, so that a
    d.tokens[r] = d.tokens[R - 1];      // wide bucket's pad rows compute row R - 1's values and add no experts)
    d.pos[r] = d.pos[R - 1], d.slot[r] = d.slot[R - 1], d.sess[r] = d.sess[R - 1];
    d.fac[r] = d.fac[R - 1];
  }
  return R;
}

// The draft pass's switch over the entries on (S of them): a body for every count, 1 .. kMaxSess, body S - 1 running S entries. A padded
// body (a bucket of 20, 24, 28, 32 entries with the last entry repeated) is not built: a repeated entry's two result writes are not shown to
// be the same bits (the pass calls some kernels in groups of 15 rows, and a last call of 8 rows or fewer takes another kernel), so every
// count has its own body until a test shows, on all four ranks, that the repeat changes no id, confidence, survival or window byte.
__host__ __device__ inline int pass_body(int S) { return S < 1 ? 0 : S - 1; }  // the switch body of S entries on
__host__ __device__ inline int pass_body_ents(int S) { return S < 1 ? 1 : S; }  // the entries that body runs
__host__ __device__ inline int pass_bodies(int entries) { return entries; }     // bodies for runs of up to `entries`

// B3 phase 2a: the draft passes of a batch step (dspark::Draft::draft_batch). bent [kMaxSess]: the entries on in
// entry order (the compact list; the rest 0); pstab [kMaxSess * kBatchDrafts]: their rows' slot tables, the c-th entry
// on at rows [kBatchDrafts c, kBatchDrafts c + kBatchDrafts) (pass p takes bent + 3 p and pstab + 3 p * kBatchDrafts; the rest slot
// 0, never read). Returns S, the entries on (the switch over the passes runs body S - 1).
__host__ __device__ inline int spec_batch_passes(const StepIn& d, int* bent, int* pstab) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int S = 0;
  for (int k = 0; k < ns; ++k)
    if (d.sess_on[k]) bent[S++] = k;
  for (int c = S; c < kMaxSess; ++c) bent[c] = 0;
  for (int c = 0; c < kMaxSess; ++c)
    for (int j = 0; j < kBatchDrafts; ++j) pstab[c * kBatchDrafts + j] = c < S ? d.sess_slot[bent[c]] : 0;
  return S;
}

// A batch given step's row0 from the host's layout: sess[r] the row's entry, the entries on in order.
__host__ __device__ inline void spec_batch_row0(const StepIn& d, int* row0) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int r = 0;
  for (int k = 0; k < ns; ++k) {
    row0[k] = r;
    if (!d.sess_on[k]) continue;
    while (r < d.rows && d.sess[r] == k) ++r;
  }
  for (int k = ns; k < kMaxSess; ++k) row0[k] = 0;
}

// The verdicts per entry of a batch spec step: fb[r] row r's sample, in.tokens[r] what it was fed. Entry
// k's rows are its run in sess[]: its first row is final and, in a verify step, each row after it is
// accepted while its token is the sample of the row before it (the one-session rule, over its rows
// alone; no row reads another entry's). v[k]: step_rows 0 for an entry with no rows; else its row0,
// step_rows, rows (the tokens it emits: the accepted drafts, then the token after them), pos0 and bonus
// (the sample of its last final row).
struct SpecVerdict {
  int32_t row0, step_rows, rows, pos0, bonus;
};
__host__ __device__ inline void spec_batch_verdicts(const StepIn& in, const volatile int32_t* fb, bool verify,
                                                    SpecVerdict* v) {
  for (int k = 0; k < kMaxSess; ++k) v[k] = SpecVerdict{0, 0, 0, 0, 0};
  const int R = in.rows < 1 ? 1 : in.rows > kMaxRows ? kMaxRows : in.rows;
  int r0 = 0;
  while (r0 < R) {
    const int k = in.sess[r0] < 0 ? 0 : in.sess[r0] >= kMaxSess ? kMaxSess - 1 : in.sess[r0];
    int nk = 1;
    while (r0 + nk < R && in.sess[r0 + nk] == in.sess[r0]) ++nk;
    int n = nk - 1;
    if (verify) {
      n = 0;
      while (n < nk - 1 && fb[r0 + n] == in.tokens[r0 + n + 1]) ++n;
    }
    v[k] = SpecVerdict{r0, nk, n + 1, in.pos[r0], fb[r0 + n]};
    r0 += nk;
  }
}

}  // namespace model::ops

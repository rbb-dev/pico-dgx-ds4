// B3 (docs/batching.md): spec_batch.h's layout and verdicts against a host reference, on the host (no
// GPU; the CMake target spec_batch_test). Random entries on and off, random rows per entry within the
// budget, random samples with matches planted: the device's layout of a verify step (k_spec_in_batch)
// and the verdicts per entry (k_sample) must equal what each entry gets in a step of its own under the
// one-session rule; a given step's row0 and verdicts too. Runs of 17 to 32 entries (a step takes every decoder): the layout, the
// verdicts and the draft passes' compact list and bodies (one for every count).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "model/spec_batch.h"

using namespace model;
using namespace model::ops;

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
int fails = 0, checks = 0;
void check(bool ok, const char* what, int it) {
  ++checks;
  if (ok) return;
  if (++fails <= 20) std::printf("FAIL (iteration %d): %s\n", it, what);
}

// the one-session rule for a step of R rows: fb[r] row r's sample, tok[r] what it was fed; the rows it
// emits (sample.cu's k_sample for one session)
int lone_rows(int R, const int32_t* fb, const int32_t* tok, bool verify) {
  int n = R - 1;
  if (verify) {
    n = 0;
    while (n < R - 1 && fb[n] == tok[n + 1]) ++n;
  }
  return n + 1;
}

}  // namespace

static_assert(kMaxSess == 32, "RED: a step takes up to 32 entries (the head's kMaxSess was 16)");
constexpr int kRopeRowsTest = 2;  // an entry's rows of the YaRN table's tail (attn.h kRopeTailRows), written out
static_assert(attn::kRopeTailRows == kRopeRowsTest, "the tail's rows per entry");

int main() {
  // the draft pass's bodies: one for every count 1 .. 32, no padded body (a repeated entry's writes are not shown to be the same bits)
  {
    bool ok = true;
    for (int S = 1; S <= kMaxSess; ++S) ok = ok && pass_body(S) == S - 1 && pass_body_ents(S) == S;
    check(ok, "pass bodies: every count of 1 to 32 entries has a body of its own running exactly that many entries", 0);
    check(pass_bodies(16) == 16 && pass_bodies(kMaxSess) == 32, "pass bodies: 16 for a run of 16 entries (the bodies of before), 32 for 32", 0);
  }
  // the wide bodies of 65 to 96 rows (the list is the build's whatever its limit): every R from 1 to 96 has the smallest body that holds it
  // (bodies 0..15: R rows; 16 + i: wide_bucket_rows(i)); 80 and 96 rows are bodies of their own, 64 stays its own (RED: with eight buckets
  // a step of 65 rows fell into the 64-row body, which holds 64)
  {
    bool ok = true;
    for (int R = 1; R <= 96; ++R) {
      const int b = spec_body(R), rows = spec_body_rows(R);
      ok = ok && rows >= R && b >= 0 && b < kDecodeRows + kNumWideBuckets;
      if (R <= kDecodeRows) ok = ok && b == R - 1 && rows == R;
      else ok = ok && b >= kDecodeRows && (b == kDecodeRows ? kDecodeRows : wide_bucket_rows(b - kDecodeRows - 1)) < R;
    }
    check(ok, "wide bodies: every row count of 1 to 96 has the smallest body that holds it", 0);
    check(wide_bucket_rows(7) == 64 && wide_bucket_rows(8) == 80 && wide_bucket_rows(9) == 96, "wide bodies: 64, 80, 96 follow each other", 0);
    check(spec_body(64) == kDecodeRows + 7 && spec_body_rows(64) == 64, "wide bodies: 64 rows keep the 64-row body (body 23)", 0);
    check(spec_body(65) == kDecodeRows + 8 && spec_body_rows(65) == 80, "wide bodies: 65 rows run the 80-row body (body 24)", 0);
    check(spec_body(80) == kDecodeRows + 8 && spec_body_rows(80) == 80, "wide bodies: 80 rows run the 80-row body", 0);
    check(spec_body(81) == kDecodeRows + 9 && spec_body_rows(81) == 96, "wide bodies: 81 rows run the 96-row body (body 25)", 0);
    check(spec_body(96) == kDecodeRows + 9 && spec_body_rows(96) == 96, "wide bodies: 96 rows run the 96-row body", 0);
    for (int R = 17; R <= 64; ++R)  // the steps of 64 rows or fewer run the bodies they ran with eight buckets
      check(spec_body_rows(R) == (R <= 20 ? 20 : R <= 24 ? 24 : R <= 28 ? 28 : R <= 32 ? 32 : R <= 40 ? 40 : R <= 48 ? 48 : R <= 56 ? 56 : 64),
            "wide bodies: 17 to 64 rows run the same bodies as before", R);
  }
  // the wide bodies of 97 to 128 rows (the list is the build's whatever its limit): every R from 1 to 128 has the smallest body that holds
  // it; 112 and 128 rows are bodies of their own, 96 stays its own (RED: with ten buckets a step of 97 rows fell into the 96-row body,
  // which holds 96)
  {
    bool ok = true;
    for (int R = 1; R <= 128; ++R) {
      const int b = spec_body(R), rows = spec_body_rows(R);
      ok = ok && rows >= R && b >= 0 && b < kDecodeRows + kNumWideBuckets;
      if (R <= kDecodeRows) ok = ok && b == R - 1 && rows == R;
      else ok = ok && b >= kDecodeRows && (b == kDecodeRows ? kDecodeRows : wide_bucket_rows(b - kDecodeRows - 1)) < R;
    }
    check(ok, "wide bodies: every row count of 1 to 128 has the smallest body that holds it", 0);
    check(kNumWideBuckets == 12 && wide_bucket_rows(10) == 112 && wide_bucket_rows(11) == 128, "wide bodies: the list ends 96, 112, 128", 0);
    check(spec_body(96) == kDecodeRows + 9 && spec_body_rows(96) == 96, "wide bodies: 96 rows keep the 96-row body (body 25)", 0);
    check(spec_body(97) == kDecodeRows + 10 && spec_body_rows(97) == 112, "wide bodies: 97 rows run the 112-row body (body 26)", 0);
    check(spec_body(112) == kDecodeRows + 10 && spec_body_rows(112) == 112, "wide bodies: 112 rows run the 112-row body", 0);
    check(spec_body(113) == kDecodeRows + 11 && spec_body_rows(113) == 128, "wide bodies: 113 rows run the 128-row body (body 27)", 0);
    check(spec_body(128) == kDecodeRows + 11 && spec_body_rows(128) == 128, "wide bodies: 128 rows run the 128-row body", 0);
    for (int R = 65; R <= 96; ++R)  // the steps of 65 to 96 rows run the bodies they ran with ten buckets
      check(spec_body_rows(R) == (R <= 80 ? 80 : 96), "wide bodies: 65 to 96 rows run the same bodies as before", R);
  }
  // the prices of the bodies past 96 rows (wide_step_price): a table of zeros gives the line at every row count and session count, the
  // trims then choosing as without it; a measured table prices the 112- and 128-row bodies by the 96-row body's line price times its ratio
  // at the step's sessions; and a step whose tokens' gain sits between the line's ratio and the table's goes wide with the table only
  // (RED: without wide_step_price the gate has only the line)
  {
    const float wc[4] = {15.5f, 3.33f, 57.f, 1.1f};  // the served line (server/served.h DSGB10_WIDE_COST)
    // the equalities below on a line whose products and sums are exact in fp32 (eighths): whether the compiler fuses a multiply and an
    // add (one rounding or two) then changes no bit, so the checks compare the code paths, not the host compiler's contraction
    const float wx[4] = {16.f, 3.25f, 57.f, 1.125f};
    const float zero[4] = {0.f, 0.f, 0.f, 0.f}, tab[4] = {1.09f, 1.17f, 1.08f, 1.15f};
    bool ok = true;
    for (int S = 1; S <= kMaxSess; ++S)
      for (int R = 1; R <= 128; ++R)
        ok = ok && wide_step_price(wx, zero, S, R) == (R <= kDecodeRows ? wx[0] + wx[1] * R : wx[2] + wx[3] * spec_body_rows(R));
    check(ok, "prices: a table of zeros gives the line at every row count and session count", 0);
    const float p96 = wc[2] + wc[3] * 96;
    ok = true;
    for (int R = 1; R <= 96; ++R)
      for (int S : {8, 24, 32}) ok = ok && wide_step_price(wx, tab, S, R) == wide_step_price(wx, zero, S, R);
    check(ok, "prices: a table changes no price of a body of 96 rows or fewer", 0);
    auto near = [](float a, float b) { return std::fabs(a - b) <= 1e-5f * b; };
    check(near(wide_step_price(wc, tab, 24, 100), p96 * 1.09f) && near(wide_step_price(wc, tab, 24, 128), p96 * 1.17f) &&
              near(wide_step_price(wc, tab, 32, 112), p96 * 1.08f) && near(wide_step_price(wc, tab, 32, 113), p96 * 1.15f),
          "prices: 112 and 128 rows at 24 and 32 sessions are the 96-row body's price times the table's ratio", 0);
    check(near(wide_step_price(wc, tab, 16, 128), p96 * 1.17f) && near(wide_step_price(wc, tab, 40, 128), p96 * 1.15f) &&
              near(wide_step_price(wc, tab, 28, 128), p96 * 1.16f),
          "prices: below 24 sessions the 24-session ratio, above 32 the 32-session one, linear between", 0);
    // tokens 1.18 x the 96-row step's in the 128-row body at 32 sessions: the line (1.22 x) keeps 96 rows, the table (1.15 x) goes to 128
    const float t96 = 82.7f, t128 = 82.7f * 1.18f;
    const bool line_wide = t128 / wide_step_price(wc, zero, 32, 128) > t96 / wide_step_price(wc, zero, 32, 96);
    const bool tab_wide = t128 / wide_step_price(wc, tab, 32, 128) > t96 / wide_step_price(wc, tab, 32, 96);
    check(!line_wide && tab_wide, "prices: a gain between the line's ratio and the table's goes wide with the table, not with the line", 0);
    float half[4] = {1.09f, 0.f, 1.08f, 1.15f};
    check(wide_step_price(wc, half, 32, 128) == wc[2] + wc[3] * 128, "prices: a body whose ratios are not both set keeps the line", 0);
  }
  // the layout of steps of 65 to 96 rows (a 96 build: the entries' rows up to kMaxRows): entries of 8 rows, each its bonus and 7 drafts;
  // the pad rows of the body repeat the last row, token too
  if (kMaxRows >= 96) {
    for (int rows_of_last : {1, 8}) {
      for (int full : {8, 9, 10, 11}) {  // 8 entries of 8 rows and one of 1 (65); 9 + 1 (73) ...; 11 entries of 8 and one of 8 (96)
        StepIn d{};
        SpecState ss[kMaxSess]{};
        const int ns = full + 1;
        d.nsess = ns, d.spec = kSpecVerify, d.sbatch = 1;
        int want = 0;
        for (int k = 0; k < ns; ++k) {
          d.sess_on[k] = 1, d.sess_slot[k] = k + 1;
          ss[k].next_rows = k < full ? 8 : rows_of_last;
          ss[k].next_pos0 = 100 * (k + 1);
          for (int j = 0; j < 8; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
          want += ss[k].next_rows;
        }
        int row0[kMaxSess];
        const int R = spec_batch_layout(d, ss, row0);
        check(R == want && d.rows == R && R > 64 && R <= 96, "layout 65..96: the rows are the entries' sum", R);
        bool ok = true;
        for (int k = 0, r = 0; k < ns; r += ss[k].next_rows, ++k) {
          ok = ok && row0[k] == r;
          for (int j = 0; j < ss[k].next_rows; ++j)
            ok = ok && d.tokens[r + j] == ss[k].next_tok[j] && d.pos[r + j] == ss[k].next_pos0 + j && d.sess[r + j] == k && d.slot[r + j] == k + 1;
        }
        check(ok, "layout 65..96: every entry's rows, positions, slot and entry index", R);
        for (int r = R; r < spec_body_rows(R); ++r)
          ok = ok && d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1];
        check(ok && spec_body_rows(R) >= R, "layout 65..96: the pad rows of the body repeat the last row, its token too", R);
        int32_t fb[kMaxRows];
        for (int r = 0; r < kMaxRows; ++r) fb[r] = d.tokens[std::min(r + 1, kMaxRows - 1)];  // every draft accepted
        SpecVerdict v[kMaxSess];
        spec_batch_verdicts(d, fb, true, v);
        bool all = true;
        for (int k = 0; k < ns; ++k) all = all && v[k].row0 == row0[k] && v[k].step_rows == ss[k].next_rows && v[k].rows == ss[k].next_rows;
        check(all, "verdicts 65..96: every entry accepts its rows alone, whole", R);
      }
    }
  } else {
    std::printf("spec_batch_test: the layout blocks of 65 to 96 rows are skipped (a 64 build: kMaxRows %d)\n", kMaxRows);
  }
  // the layout of steps of 97 to 128 rows (a 128 build): 12 to 15 entries of 8 rows and a last of 1 or 8 (97 .. 128 rows); the pad rows of
  // the 112- and 128-row bodies repeat the last row, token too; every entry accepts its rows alone
  if (kMaxRows >= 128) {
    for (int rows_of_last : {1, 8}) {
      for (int full : {12, 13, 14, 15}) {
        StepIn d{};
        SpecState ss[kMaxSess]{};
        const int ns = full + 1;
        d.nsess = ns, d.spec = kSpecVerify, d.sbatch = 1;
        int want = 0;
        for (int k = 0; k < ns; ++k) {
          d.sess_on[k] = 1, d.sess_slot[k] = k + 1;
          ss[k].next_rows = k < full ? 8 : rows_of_last;
          ss[k].next_pos0 = 100 * (k + 1);
          for (int j = 0; j < 8; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
          want += ss[k].next_rows;
        }
        int row0[kMaxSess];
        const int R = spec_batch_layout(d, ss, row0);
        check(R == want && d.rows == R && R > 96 && R <= 128, "layout 97..128: the rows are the entries' sum", R);
        bool ok = true;
        for (int k = 0, r = 0; k < ns; r += ss[k].next_rows, ++k) {
          ok = ok && row0[k] == r;
          for (int j = 0; j < ss[k].next_rows; ++j)
            ok = ok && d.tokens[r + j] == ss[k].next_tok[j] && d.pos[r + j] == ss[k].next_pos0 + j && d.sess[r + j] == k && d.slot[r + j] == k + 1;
        }
        check(ok, "layout 97..128: every entry's rows, positions, slot and entry index", R);
        for (int r = R; r < spec_body_rows(R); ++r)
          ok = ok && d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1];
        check(ok && spec_body_rows(R) >= R, "layout 97..128: the pad rows of the body repeat the last row, its token too", R);
        int32_t fb[kMaxRows];
        for (int r = 0; r < kMaxRows; ++r) fb[r] = d.tokens[std::min(r + 1, kMaxRows - 1)];  // every draft accepted
        SpecVerdict v[kMaxSess];
        spec_batch_verdicts(d, fb, true, v);
        bool all = true;
        for (int k = 0; k < ns; ++k) all = all && v[k].row0 == row0[k] && v[k].step_rows == ss[k].next_rows && v[k].rows == ss[k].next_rows;
        check(all, "verdicts 97..128: every entry accepts its rows alone, whole", R);
      }
    }
  } else {
    std::printf("spec_batch_test: the layout blocks of 97 to 128 rows are skipped (kMaxRows %d)\n", kMaxRows);
  }
  constexpr int kIters = 20000;
  for (int it = 0; it < kIters; ++it) {
    StepIn d{};
    SpecState ss[kMaxSess]{};
    const int ns = 1 + (int)(rnd() % kMaxSess);
    d.nsess = ns;
    d.spec = kSpecVerify;
    d.sbatch = 1;
    // the entries: on or off (one on at least), each in a slot; their rows within the host's cap
    int S = 0;
    for (int k = 0; k < ns; ++k) {
      d.sess_on[k] = rnd() % 4 != 0;
      d.sess_slot[k] = (k * 3 + 1) % kMaxSlots;
      S += d.sess_on[k];
    }
    if (!S) d.sess_on[rnd() % ns] = 1, S = 1;
    const int rows_lim = ns > kDecodeRows ? kMaxRows : kDecodeRows;  // a run of 17 to 32 entries has the wide steps' rows
    const int cap = std::max(0, std::min(kBatchDrafts, (rows_lim - S) / S));
    int want_R = 0, row0_ref[kMaxSess] = {};
    for (int k = 0; k < ns; ++k) {
      ss[k].next_rows = 1 + (int)(rnd() % (cap + 1));
      ss[k].next_pos0 = 100 * (k + 1) + (int)(rnd() % 50);
      for (int j = 0; j < kMaxRows; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
      row0_ref[k] = want_R;
      if (d.sess_on[k]) want_R += ss[k].next_rows;
    }
    // the verify step's layout
    int row0[kMaxSess];
    const int R = spec_batch_layout(d, ss, row0);
    check(R == want_R && d.rows == R && R >= 1 && R <= kMaxRows, "layout: the row count is the entries' sum", it);
    check(spec_body_rows(R) >= R && spec_body(R) >= 0, "layout: a wide body holds the step's rows (up to kMaxRows)", it);
    for (int k = 0; k < ns; ++k) {
      check(row0[k] == row0_ref[k], "layout: row0", it);
      if (!d.sess_on[k]) continue;
      for (int j = 0; j < ss[k].next_rows; ++j) {
        const int r = row0[k] + j;
        check(d.tokens[r] == ss[k].next_tok[j] && d.pos[r] == ss[k].next_pos0 + j && d.slot[r] == d.sess_slot[k] &&
                  d.sess[r] == k,
              "layout: an entry's rows (its tokens, positions, slot and entry index)", it);
      }
    }
    for (int r = R; r < kMaxRows; ++r)
      check(d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1],
            "layout: the entries past R repeat the last row's", it);
    // B3 phase 2a: the draft passes' compact list and slot tables (k_spec_in_batch, the switch over the entries on)
    int bent[kMaxSess], pstab[kMaxSess * kBatchDrafts];
    const int Sp = spec_batch_passes(d, bent, pstab);
    check(Sp == S, "passes: the count is the entries on", it);
    check(pass_body(Sp) == Sp - 1, "passes: the switch runs body S - 1", it);
    int c = 0;
    for (int k = 0; k < ns; ++k) {
      if (!d.sess_on[k]) continue;
      check(c < Sp && bent[c] == k, "passes: the compact list is the entries on, in order", it);
      for (int j = 0; j < kBatchDrafts; ++j)
        check(pstab[c * kBatchDrafts + j] == d.sess_slot[k], "passes: an entry's rows take its slot", it);
      ++c;
    }
    for (; c < kMaxSess; ++c) {
      check(bent[c] == 0, "passes: the list past the entries on is 0", it);
      for (int j = 0; j < kBatchDrafts; ++j) check(pstab[c * kBatchDrafts + j] == 0, "passes: the tables past the entries on are 0", it);
    }
    // the verdicts: samples with matches planted (row r's sample is row r + 1's token, two times in three)
    int32_t fb[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r)
      fb[r] = rnd() % 3 ? d.tokens[std::min(r + 1, kMaxRows - 1)] : (int32_t)(5000 + rnd() % 7);
    SpecVerdict v[kMaxSess];
    spec_batch_verdicts(d, fb, true, v);
    for (int k = 0; k < kMaxSess; ++k) {
      if (k >= ns || !d.sess_on[k]) {
        check(v[k].step_rows == 0 && v[k].rows == 0, "verdicts: an entry off has no rows", it);
        continue;
      }
      const int nk = ss[k].next_rows, r0 = row0[k];
      const int rows = lone_rows(nk, fb + r0, d.tokens + r0, true);
      check(v[k].row0 == r0 && v[k].step_rows == nk, "verdicts: the entry's rows", it);
      check(v[k].rows == rows && v[k].pos0 == d.pos[r0] && v[k].bonus == fb[r0 + rows - 1],
            "verdicts: the one-session rule over the entry's rows alone", it);
    }
    // a given step: one row per entry on, the host's layout; row0 and the verdicts (every row final)
    StepIn g{};
    g.nsess = ns;
    g.spec = kSpecGiven;
    g.sbatch = 1;
    int r = 0;
    for (int k = 0; k < ns; ++k) {
      g.sess_on[k] = d.sess_on[k], g.sess_slot[k] = d.sess_slot[k];
      if (!g.sess_on[k]) continue;
      g.tokens[r] = 7000 + k, g.pos[r] = 300 + 10 * k, g.slot[r] = g.sess_slot[k], g.sess[r] = k;
      ++r;
    }
    g.rows = r;
    for (int q = r; q < kMaxRows; ++q) g.tokens[q] = 0, g.pos[q] = g.pos[r - 1], g.slot[q] = g.slot[r - 1], g.sess[q] = g.sess[r - 1];
    int row0g[kMaxSess];
    spec_batch_row0(g, row0g);
    for (int q = 0; q < kMaxRows; ++q) fb[q] = 9000 + q;
    spec_batch_verdicts(g, fb, false, v);
    int rr = 0;
    for (int k = 0; k < ns; ++k) {
      if (!g.sess_on[k]) {
        check(v[k].step_rows == 0, "given: an entry off has no rows", it);
        continue;
      }
      check(row0g[k] == rr, "given: row0", it);
      check(v[k].row0 == rr && v[k].step_rows == 1 && v[k].rows == 1 && v[k].pos0 == g.pos[rr] && v[k].bonus == fb[rr],
            "given: one final row per entry", it);
      ++rr;
    }
  }
  // StepIn::fac and roff (ops::rope_offsets): an entry of factor 16 reads the table at its own positions (offset 0); an entry of
  // factor 32 or 64 reads its positions pos - 1 and pos at its own two tail rows; the entries past rows take the last row's
  // offset; a factor-16 entry past the table's positions is refused. A batch verify step lays the factors out with its rows.
  {
    const int tail = 1048576 + 4096;  // the served table's positions (attn::rope_table_rows at 1M and more)
    for (int it = 0; it < 200; ++it) {
      StepIn d{};
      const int R = 1 + (int)(rnd() % kMaxRows);
      d.rows = R;
      for (int r = 0; r < kMaxRows; ++r) {
        const int q = std::min(r, R - 1);
        if (r < R) {
          const int f = 16 << (rnd() % 3);
          d.fac[r] = (int8_t)f;
          d.pos[r] = f == 16 ? (int)(rnd() % tail) : 1 + (int)(rnd() % (65536 * f - 1));
        } else {
          d.fac[r] = d.fac[q], d.pos[r] = d.pos[q];  // the hosts' and the device's layouts: the entries past rows repeat the last row
        }
      }
      check(rope_offsets(d, tail), "offsets: every factor-16 entry within the table is taken", it);
      bool own = true, tailrows = true, pads = true;
      std::vector<int> used;
      for (int r = 0; r < R; ++r) {
        if (d.fac[r] == 16) {
          own = own && d.roff[r] == 0;
          continue;
        }
        const int lo = d.pos[r] - 1 + d.roff[r], hi = d.pos[r] + d.roff[r];  // the rows its two positions read
        tailrows = tailrows && lo == tail + kRopeRowsTest * r && hi == lo + 1;
        used.push_back(lo), used.push_back(hi);
      }
      for (int r = R; r < kMaxRows; ++r) pads = pads && d.roff[r] == d.roff[R - 1];
      std::sort(used.begin(), used.end());
      const bool distinct = std::adjacent_find(used.begin(), used.end()) == used.end();
      bool inside = true;
      for (int u : used) inside = inside && u >= tail && u < tail + kRopeRowsTest * kMaxRows;
      check(own, "offsets: an entry of factor 16 has offset 0 (today's table addresses)", it);
      check(tailrows, "offsets: an entry of factor 32 / 64 reads pos - 1 and pos at tail + 2e and tail + 2e + 1", it);
      check(distinct && inside, "offsets: no two entries share a tail row, every one within the tail", it);
      check(pads, "offsets: the entries past rows take the last row's offset", it);
    }
    {  // the refusal (the input kernel's check): a factor-16 entry at the table's last position is taken, one past it is not
      StepIn d{};
      d.rows = 2;
      for (int r = 0; r < kMaxRows; ++r) d.fac[r] = 16, d.pos[r] = r == 0 ? 5 : tail - 1;
      check(rope_offsets(d, tail), "offsets: a factor-16 entry at the table's last position is taken", 0);
      for (int r = 1; r < kMaxRows; ++r) d.pos[r] = tail;
      check(!rope_offsets(d, tail), "offsets: a factor-16 entry past the table is refused (it would read the tail or past it)", 0);
      for (int r = 1; r < kMaxRows; ++r) d.fac[r] = 32;
      check(rope_offsets(d, tail) && d.roff[1] == tail + 2 - (tail - 1), "offsets: the same position at factor 32 reads its tail rows", 0);
    }
    {  // a batch verify step: each entry's factor (sess_fac) goes to its rows, the pad rows repeat the last; then the offsets
      StepIn d{};
      SpecState ss[kMaxSess]{};
      const int ns = 4, facs[ns] = {16, 64, 32, 16};
      d.nsess = ns, d.spec = kSpecVerify, d.sbatch = 1;
      for (int k = 0; k < ns; ++k) {
        d.sess_on[k] = 1, d.sess_slot[k] = k + 1, d.sess_fac[k] = (int8_t)facs[k];
        ss[k].next_rows = 1 + k;
        ss[k].next_pos0 = facs[k] == 16 ? 1000 * (k + 1) : 2000000 + 1000 * k;
      }
      int row0[kMaxSess];
      const int R = spec_batch_layout(d, ss, row0);
      bool ok = R == 10;
      for (int k = 0; k < ns; ++k)
        for (int j = 0; j < ss[k].next_rows; ++j) ok = ok && d.fac[row0[k] + j] == facs[k];
      for (int r = R; r < kMaxRows; ++r) ok = ok && d.fac[r] == d.fac[R - 1];
      check(ok, "layout: each row carries its entry's factor, the pad rows the last row's", 0);
      check(rope_offsets(d, tail), "layout: the offsets of a mixed step", 0);
      bool offs = true;
      for (int r = 0; r < R; ++r)
        offs = offs && (d.fac[r] == 16 ? d.roff[r] == 0 : d.pos[r] + d.roff[r] == tail + kRopeRowsTest * r + 1);
      check(offs, "layout: factor-16 rows at their own positions, the others at their tail rows", 0);
    }
  }
  std::printf("spec_batch_test: %d checks over %d iterations, %d failed\n", checks, kIters, fails);
  return fails ? 1 : 0;
}

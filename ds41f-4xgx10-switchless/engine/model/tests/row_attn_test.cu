// The prompt pass's attention by rows (model/row_attn.h) against the path by heads (model/prefill.cu attention_p), bit for bit, on one GB10:
// no ring, no weight file. Stop the engine first (about 1.5 GiB at 16,384 rows).
//
// Both ways run from the same inputs (wq_a's output, the window, the compressed entries and the top-k, the four ranks' weights), for all
// four ranks one after another, up to wo_b's sums, the last values the two ways make differently:
//   by heads: rank k's 16 heads of every row; the all-to-all is read in place (rank r's rows of rank k's wo_a outputs);
//   by rows:  rank r's rows with all 64 heads, through row_attn.h's own functions, every scratch buffer overwritten first.
// Every byte of the M x 5,120 outputs must be equal, and they must be real (no infinity or NaN, under 1 % zeros), at passes of --rows
// (default 20,128,1001,1023,1024,2520,2521,8192,16384: at 20 rows rank 3 owns none), with 512 selected entries and with the window alone.
// Controls, each of which must DIFFER: two head groups' sinks swapped; two ranks' quarters of wo_a swapped; a rank's rows at rank 0's
// positions.
//   row_attn_test [--rows M,M,..] [--time]
// --time also times one rank's work both ways at the passes of 1,024 rows or more (medians of 7; one GPU, nothing hidden under an exchange),
// and wq_b's four launches against one launch of four segments. Exit 0: every row equal, every control different.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "common/check.h"
#include "fill.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"
#include "model/config.h"
#include "model/prefill.h"
#include "model/row_attn.h"
#include "testutil.h"

namespace {

namespace ra = model::rowattn;
namespace fill = attn_test::fill;
using attn_test::Dev;
using bf16 = __nv_bfloat16;
using model::kDim;
using model::kHeads;
using model::kIdxTopk;
using model::kOGroupRows;
using model::kOPart;
using model::kQ;
using model::kQLora;
using model::kRanks;
using model::kWoaK;

int fails = 0;
void say(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++fails;
}

bf16* B(uint16_t* p) { return reinterpret_cast<bf16*>(p); }
const bf16* B(const uint16_t* p) { return reinterpret_cast<const bf16*>(p); }

// e4m3 codes of magnitude 2^-3 to 1.875, both signs: no infinity, no NaN, no denormal, so that scores stay small enough for the softmax
// to weigh every key (a one-hot softmax would hide the sinks)
__global__ void k_e4m3(uint8_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = fill::hash32(i, seed);
    p[i] = (uint8_t)((h & 0x87u) | ((4u + ((h >> 8) & 3u)) << 3));
  }
}
void e4m3(Dev<uint8_t>& d) { k_e4m3<<<1024, 256>>>(d.p, d.n, fill::g_seed++); }

// One layer's weights, the four ranks' quarters slot after slot, as the engine gathers them.
struct Layer {
  Dev<uint8_t> wqb{kRanks * ra::kQb}, sqb{kRanks * ra::kQbS}, woa{kRanks * ra::kOa}, soa{kRanks * ra::kOaS}, wob{kRanks * ra::kOb},
      sob{kRanks * ra::kObS};
  Dev<float> sink{(size_t)kRanks * kHeads};
  Dev<uint16_t> norm{(size_t)kQLora};
  Layer() {
    e4m3(wqb), e4m3(woa), e4m3(wob);
    fill::u8(sqb, 3, 119), fill::u8(soa, 3, 119), fill::u8(sob, 3, 119);  // ue8m0: 2^-8 to 2^-5
    fill::bf16_range(norm, 0.5f, 1.5f);
    fill::f32(sink, 6.f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  ra::Weights view() const { return {wqb.p, sqb.p, woa.p, soa.p, wob.p, sob.p, sink.p}; }
};

// One pass of M rows at positions kA..: its inputs, the scratch of both ways and their outputs [M][5120].
constexpr int kA = 8192;
struct Pass {
  int M, Q, kmax, ncap;
  Dev<uint16_t> qa, qr, q, o, part, heads, rows;
  Dev<uint8_t> wkv, wsc, ckv, csc, qq, qs, oq, os, oqa, osa;
  Dev<int> pos, topk;

  Pass(int M_, int kmax_) : M(M_), Q(model::detail::q_rows(M_)), kmax(kmax_), ncap((kA + M_) / 2 + 1) {
    const size_t m = M, m4 = (size_t)kRanks * Q, mm = std::max(m, m4);
    qa = Dev<uint16_t>(m * kQLora), qr = Dev<uint16_t>(m * kQLora);
    q = Dev<uint16_t>(mm * kQ), o = Dev<uint16_t>(mm * kQ);
    part = Dev<uint16_t>(m4 * kDim), heads = Dev<uint16_t>(m * kDim), rows = Dev<uint16_t>(m * kDim);
    qq = Dev<uint8_t>(m * kQLora), qs = Dev<uint8_t>(m * kQLora / 32);
    oq = Dev<uint8_t>(kRanks * m * kOPart), os = Dev<uint8_t>(kRanks * m * kOPart / 32);
    oqa = Dev<uint8_t>(m4 * kOPart), osa = Dev<uint8_t>(m4 * kOPart / 32);
    wkv = Dev<uint8_t>((m + 127) * 512), wsc = Dev<uint8_t>((m + 127) * 16);
    ckv = Dev<uint8_t>((size_t)ncap * 256), csc = Dev<uint8_t>((size_t)ncap * 32);
    fill::bf16(qa, 2.f);
    e4m3(wkv);
    fill::u8(wsc, 3, 125);
    fill::u8(ckv, 0xFF, 0);
    fill::u8(csc, 0x1F, 0x10);
    CUDA_CHECK(cudaGetLastError());
    std::vector<int> ph(m), th(m * kIdxTopk, -1);
    std::mt19937 rng(77 + M);
    for (int r = 0; r < M; ++r) {
      ph[r] = kA + r;
      const int lim = (kA + r + 1) / 2, k = r % 97 == 5 ? 37 : kIdxTopk;  // a few short lists
      for (int i = 0; i < k; ++i) th[(size_t)r * kIdxTopk + i] = (int)(rng() % (uint32_t)lim);
    }
    pos = Dev<int>(ph.data(), ph.size());
    topk = Dev<int>(th.data(), th.size());
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  int n_of(int r) const { return std::max(0, std::min(Q, M - r * Q)); }
  attn::Rope tab() const { return kmax ? attn::rope_yarn_calc(16) : attn::rope_plain_calc(); }  // layers 2-19, layers 0-1
  attn::Window win() const { return attn::Window{wkv.p, wsc.p, -1, kA - 127}; }
  attn::Compressed comp() const {
    return kmax ? attn_test::listed(attn::Compressed{ckv.p, csc.p, ncap}, ncap) : attn::Compressed{nullptr, nullptr, 0};
  }
  const int* tk(int r0) const { return kmax ? topk.p + (size_t)r0 * kIdxTopk : nullptr; }

  // rank k's work of every row: wq_b, sparse attention, wo_a
  void heads_of(const Layer& l, int k) {
    const dsk::Fp8Seg seg{l.wqb.p + k * ra::kQb, l.sqb.p + k * ra::kQbS, B(q.p), kQ};
    dsk::gemm_fp8_p(qq.p, qs.p, M, &seg, 1, kQLora, 0);
    dsk::sparse_attn_p(q.p, pos.p, M, tab(), win(), comp(), tk(0), kmax, l.sink.p + k * kHeads, o.p, 0);
    dsk::gemm_woa_p(B(o.p), M, l.woa.p + k * ra::kOa, l.soa.p + k * ra::kOaS, kOPart, kWoaK, kOGroupRows, nullptr,
                    oq.p + (size_t)k * M * kOPart, os.p + (size_t)k * M * (kOPart / 32), 0);
  }
  // rank r's wo_b: its rows of the four ranks' wo_a outputs, the four partial sums added in rank order
  void heads_out(const Layer& l, int r) {
    const int n = n_of(r);
    const size_t r0 = (size_t)r * Q;
    if (n == 0) return;
    for (int k = 0; k < kRanks; ++k) {
      const dsk::Fp8Seg seg{l.wob.p + k * ra::kOb, l.sob.p + k * ra::kObS, B(part.p) + (size_t)k * Q * kDim, kDim};
      dsk::gemm_fp8_p(oq.p + ((size_t)k * M + r0) * kOPart, os.p + ((size_t)k * M + r0) * (kOPart / 32), n, &seg, 1, kOPart, 0);
    }
    dsk::sum4_bf16_p(B(part.p), (size_t)Q * kDim, (size_t)n * kDim, B(heads.p) + r0 * kDim, 0);
  }
  void heads_q(const Layer& l) {
    attn::q_norm(qa.p, l.norm.p, qr.p, M, 0);
    dsk::act_quant(B(qr.p), M, kQLora, qq.p, qs.p, 0);
  }
  void by_heads(const Layer& l) {
    heads_q(l);
    for (int k = 0; k < kRanks; ++k) heads_of(l, k);
    for (int r = 0; r < kRanks; ++r) heads_out(l, r);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  // rank r by rows; at0: at rank 0's positions (a control)
  void rows_of(const ra::Weights& w, const uint16_t* norm, int r, bool at0 = false) {
    const int n = n_of(r), r0 = r * Q;
    if (n == 0) return;
    ra::queries(w, B(norm), n, Q, B(qa.p) + (size_t)r0 * kQLora, B(qr.p) + (size_t)r0 * kQLora, qq.p + (size_t)r0 * kQLora,
                qs.p + (size_t)r0 * (kQLora / 32), B(q.p), 0);
    ra::attend(w, n, Q, B(q.p), pos.p + (at0 ? 0 : r0), tab(), win(), comp(), tk(r0), kmax, B(o.p), 0);
    ra::output(w, n, Q, B(o.p), oqa.p, osa.p, B(part.p), B(rows.p) + (size_t)r0 * kDim, 0);
  }
  void by_rows(const ra::Weights& w, const uint16_t* norm, bool at0 = false) {
    auto scrub = [](auto& d) { CUDA_CHECK(cudaMemset(d.p, 0x5A, d.n * sizeof(*d.p))); };
    scrub(qr), scrub(q), scrub(o), scrub(part), scrub(rows), scrub(qq), scrub(qs), scrub(oqa), scrub(osa);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int r = 0; r < kRanks; ++r) rows_of(w, norm, r, at0);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  size_t differing() const {
    const std::vector<uint16_t> a = heads.host(), b = rows.host();
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
  }
  // the outputs are values, so that "equal" means something: no infinity or NaN, under 1 % zeros
  bool real() const {
    size_t bad = 0, zero = 0;
    const std::vector<uint16_t> a = heads.host();
    for (const uint16_t v : a) bad += (v & 0x7f80) == 0x7f80, zero += (v & 0x7fff) == 0;
    if (bad || zero * 100 >= a.size()) std::printf("     outputs: %zu not finite, %zu zeros of %zu\n", bad, zero, a.size());
    return bad == 0 && zero * 100 < a.size();
  }
};

template <class F>
float ms_of(F&& f) {  // the median of 7, after one that warms up
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<float> t;
  for (int i = 0; i < 8; ++i) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventRecord(e0, 0));
    f();
    CUDA_CHECK(cudaEventRecord(e1, 0));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (i) t.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

void time_pass(const Layer& l, int M, int kmax) {
  Pass p(M, kmax);
  const ra::Weights w = l.view();
  p.by_heads(l);  // every buffer filled
  const int Q = p.Q, n = p.n_of(0);
  const float h_q = ms_of([&] { p.heads_q(l); });
  const float h_mid = ms_of([&] { p.heads_of(l, 0); });
  const float h_out = ms_of([&] { p.heads_out(l, 0); });
  const float r_q = ms_of([&] {
    ra::queries(w, B(l.norm.p), n, Q, B(p.qa.p), B(p.qr.p), p.qq.p, p.qs.p, B(p.q.p), 0);
  });
  const float r_att = ms_of([&] { ra::attend(w, n, Q, B(p.q.p), p.pos.p, p.tab(), p.win(), p.comp(), p.tk(0), p.kmax, B(p.o.p), 0); });
  const float r_out = ms_of([&] { ra::output(w, n, Q, B(p.o.p), p.oqa.p, p.osa.p, B(p.part.p), B(p.rows.p), 0); });
  const float qb4 = ms_of([&] {
    for (int k = 0; k < kRanks; ++k) {
      const dsk::Fp8Seg s{w.wqb + k * ra::kQb, w.sqb + k * ra::kQbS, B(p.q.p) + (size_t)k * Q * kQ, kQ};
      dsk::gemm_fp8_p(p.qq.p, p.qs.p, n, &s, 1, kQLora, 0);
    }
  });
  const float qb1 = ms_of([&] {
    dsk::Fp8Seg s[kRanks];
    for (int k = 0; k < kRanks; ++k) s[k] = {w.wqb + k * ra::kQb, w.sqb + k * ra::kQbS, B(p.q.p) + (size_t)k * Q * kQ, kQ};
    dsk::gemm_fp8_p(p.qq.p, p.qs.p, n, s, kRanks, kQLora, 0);
  });
  std::printf("TIME M=%d kmax=%d, one rank, ms a layer: by heads %.3f (q_norm + act_quant %.3f, wq_b + attention + wo_a %.3f, wo_b %.3f); "
              "by rows %.3f (q_norm + act_quant + wq_b %.3f, attention %.3f, wo_a + wo_b %.3f); wq_b by rows: four launches %.3f, one of "
              "four segments %.3f\n", M, kmax, h_q + h_mid + h_out, h_q, h_mid, h_out, r_q + r_att + r_out, r_q, r_att, r_out, qb4, qb1);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> sizes = {20, 128, 1001, 1023, 1024, 2520, 2521, 8192, 16384};
  bool timed = false;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "--time") {
      timed = true;
    } else if (s == "--rows" && i + 1 < argc) {
      sizes.clear();
      for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) sizes.push_back(std::atoi(t));
    } else {
      std::fprintf(stderr, "usage: row_attn_test [--rows M,M,..] [--time]\n");
      return 2;
    }
  }
  for (const int M : sizes)
    if (M < 1 || M > 32768) die("--rows: %d (1 to 32768)", M);
  Layer l;
  char what[200];
  for (const int M : sizes)
    for (const int kmax : {kIdxTopk, 0}) {
      Pass p(M, kmax);
      p.by_heads(l);
      p.by_rows(l.view(), l.norm.p);
      const size_t d = p.differing();
      std::snprintf(what, sizeof what, "M=%d kmax=%d (rows a rank %d %d %d %d): %zu of %zu values differ", M, kmax, p.n_of(0), p.n_of(1),
                    p.n_of(2), p.n_of(3), d, (size_t)M * kDim);
      say(d == 0 && p.real(), what);
    }
  {  // the controls: each must differ
    Pass p(1024, kIdxTopk);
    p.by_heads(l);
    auto control = [&](const char* name, const ra::Weights& w, bool at0) {
      p.by_rows(w, l.norm.p, at0);
      const size_t d = p.differing();
      std::snprintf(what, sizeof what, "CONTROL %s: %zu of %zu values differ (must not be 0)", name, d, (size_t)p.M * kDim);
      say(d > 0, what);
    };
    std::vector<float> hs = l.sink.host();
    std::swap_ranges(hs.begin() + kHeads, hs.begin() + 2 * kHeads, hs.begin() + 2 * kHeads);
    Dev<float> sink2(hs.data(), hs.size());
    ra::Weights w = l.view();
    w.sink = sink2.p;
    control("head groups 1 and 2 take each other's sinks", w, false);
    std::vector<uint8_t> ho = l.woa.host();
    std::swap_ranges(ho.begin() + ra::kOa, ho.begin() + 2 * ra::kOa, ho.begin() + 2 * ra::kOa);
    Dev<uint8_t> woa2(ho.data(), ho.size());
    w = l.view();
    w.woa = woa2.p;
    control("ranks 1 and 2 hold each other's wo_a", w, false);
    control("every rank's rows at rank 0's positions", l.view(), true);
    p.by_rows(l.view(), l.norm.p);
    say(p.differing() == 0, "after the controls the unchanged weights are equal again");
  }
  if (timed)
    for (const int M : sizes)
      if (M >= 1024)
        for (const int kmax : {kIdxTopk, 0}) time_pass(l, M, kmax);
  std::printf("%s row_attn_test: %d failed\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}

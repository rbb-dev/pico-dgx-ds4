// Correctness of the decode kernels against reference data from tests/gen_ref.py.
// usage: test_kernels [data dir, default ~/dsgb10-data/kerneltests ("" for it)]
//                     [only: act_quant|fp8|<fp8 name>|moe|mcode|woa|head|head4|headrg|norm|normgemv|wqb2|router|rows16|rg|nmoe|prefill|p_fp8|p_small|p_16|p_moe]
#include <algorithm>
#include <chrono>
#include <string>
#include <cmath>
#include <cstring>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "kernels/common.cuh"  // mbar_* and cp_bulk (the bulk-copy pilot)
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"
#include "kernels/tests/npy.h"

static std::string g_dir;
#include <functional>
#include <sys/wait.h>
#include <unistd.h>
static std::function<void(int, int, float, float)> g_detail;  // called for elements >1 ulp off
#include "kernels/tests/small_gemms.h"
static int g_fail = 0;

static Npy L(const std::string& name) { return npy_load(g_dir + "/" + name + ".npy"); }

template <class T = uint8_t>
static T* dev(const Npy& n) {
  void* p;
  CUDA_CHECK(cudaMalloc(&p, n.data.size()));
  CUDA_CHECK(cudaMemcpy(p, n.data.data(), n.data.size(), cudaMemcpyHostToDevice));
  return static_cast<T*>(p);
}
template <class T>
static T* dev_alloc(size_t n) {
  void* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return static_cast<T*>(p);
}
template <class T>
static std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

static float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// got vs expected, both bf16 bits, over `rows` x `cols` (expected has stride ld_exp).
static void check_bf16(const char* what, const uint16_t* got, const uint16_t* exp, int rows, int cols, int ld_exp) {
  size_t exact = 0, n = 0, over1ulp = 0;
  double max_rel = 0, max_abs = 0;
  for (int r = 0; r < rows; ++r) {
    double scale = 0;
    for (int c = 0; c < cols; ++c) scale = fmax(scale, fabs(bf2f(exp[(size_t)r * ld_exp + c])));
    for (int c = 0; c < cols; ++c) {
      uint16_t e = exp[(size_t)r * ld_exp + c], gt = got[(size_t)r * cols + c];
      double d = fabs((double)bf2f(gt) - bf2f(e));
      exact += gt == e;
      ++n;
      // within 1 bf16 ulp of the reference, or within fp32 accumulation noise of the row
      double ulp = ldexp(1.0, (int)floor(log2(fmax(fabs((double)bf2f(e)), 1e-30))) - 7);
      bool far = d > ulp * 1.0001 && d > 2e-5 * scale;
      over1ulp += far;
      if (far && g_detail) g_detail(r, c, bf2f(gt), bf2f(e));
      max_abs = fmax(max_abs, d);
      max_rel = fmax(max_rel, d / fmax(scale, 1e-30));
    }
  }
  bool ok = over1ulp == 0 && exact >= 0.98 * n;
  g_fail += !ok;
  printf("  %-28s %s exact %6.2f%%  far %zu  max|d| %.3g  max|d|/rowmax %.3g\n", what, ok ? "ok  " : "FAIL",
         100.0 * exact / n, over1ulp, max_abs, max_rel);
}

// fp32 results whose summation order differs from the reference: max error relative to the row's
// largest value, plus the bit-exact share.
static void check_f32(const char* what, const float* got, const float* exp, int rows, int cols, double tol_rel) {
  double max_rel = 0;
  size_t exact = 0;
  for (int r = 0; r < rows; ++r) {
    double scale = 0;
    for (int c = 0; c < cols; ++c) scale = fmax(scale, fabs(exp[(size_t)r * cols + c]));
    for (int c = 0; c < cols; ++c) {
      size_t i = (size_t)r * cols + c;
      max_rel = fmax(max_rel, fabs((double)got[i] - exp[i]) / scale);
      exact += got[i] == exp[i];
    }
  }
  bool ok = max_rel <= tol_rel;
  g_fail += !ok;
  printf("  %-28s %s exact %6.2f%%  max|d|/rowmax %.3g (tol %.1g)\n", what, ok ? "ok  " : "FAIL",
         100.0 * exact / ((size_t)rows * cols), max_rel, tol_rel);
}

// Informational bf16 comparison (does not fail the run).
static void compare_bf16(const char* what, const uint16_t* got, const uint16_t* exp, size_t n) {
  size_t exact = 0;
  double max_d = 0;
  for (size_t i = 0; i < n; ++i) exact += got[i] == exp[i], max_d = fmax(max_d, fabs((double)bf2f(got[i]) - bf2f(exp[i])));
  printf("  %-28s info exact %6.2f%%  max|d| %.3g\n", what, 100.0 * exact / n, max_d);
}

// fp32 outputs: bit-exact share, and "far" = off by more than far_rel of the row's largest value.
static void check_f32_rows(const char* what, const float* got, const float* exp, int rows, int cols, double far_rel) {
  size_t exact = 0, far = 0, n = (size_t)rows * cols;
  double max_abs = 0, max_rel = 0;
  for (int r = 0; r < rows; ++r) {
    double scale = 0;
    for (int c = 0; c < cols; ++c) scale = fmax(scale, fabs(exp[(size_t)r * cols + c]));
    for (int c = 0; c < cols; ++c) {
      double d = fabs((double)got[(size_t)r * cols + c] - exp[(size_t)r * cols + c]);
      exact += got[(size_t)r * cols + c] == exp[(size_t)r * cols + c];
      far += d > far_rel * scale;
      max_abs = fmax(max_abs, d);
      max_rel = fmax(max_rel, d / fmax(scale, 1e-30));
    }
  }
  bool ok = far == 0 && exact >= 0.95 * n;
  g_fail += !ok;
  printf("  %-28s %s exact %6.2f%%  far %zu  max|d| %.3g  max|d|/rowmax %.3g\n", what, ok ? "ok  " : "FAIL",
         100.0 * exact / n, far, max_abs, max_rel);
}

static double e4m3_val(uint8_t b) {
  int s = b >> 7, e = (b >> 3) & 15, f = b & 7;
  double v = e ? (1 + f / 8.0) * ldexp(1, e - 7) : f / 8.0 * ldexp(1, -6);
  return s ? -v : v;
}
static double e2m1_val(uint8_t nib) {
  static const double t[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (nib & 8) ? -t[nib & 7] : t[nib & 7];
}
static float bf16_round(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u;
  memcpy(&x, &u, 4);
  return x;
}

static void test_act_quant() {
  printf("act_quant\n");
  Npy x = L("aq_x"), q = L("aq_q"), s = L("aq_s");
  int M = x.shape[0], K = x.shape[1];
  auto* dx = dev<__nv_bfloat16>(x);
  auto* dq = dev_alloc<uint8_t>(M * K);
  auto* ds = dev_alloc<uint8_t>(M * K / 32);
  dsk::act_quant(dx, M, K, dq, ds, 0);
  auto hq = host(dq, M * K), hs = host(ds, M * K / 32);
  size_t bad_q = 0, bad_s = 0;
  for (int i = 0; i < M * K; ++i) bad_q += hq[i] != q.as<uint8_t>()[i];
  for (int i = 0; i < M * K / 32; ++i) bad_s += hs[i] != s.as<uint8_t>()[i];
  bool ok = !bad_q && !bad_s;
  g_fail += !ok;
  printf("  %-28s %s mismatched values %zu / %d, scales %zu / %d\n", "bit-exact vs reference", ok ? "ok  " : "FAIL",
         bad_q, M * K, bad_s, M * K / 32);
  cudaFree(dx), cudaFree(dq), cudaFree(ds);
}

static void test_gemv_fp8(const std::string& name) {
  Npy w = L(name + "_w"), s = L(name + "_s"), x = L(name + "_x"), y = L(name + "_y");
  int N = w.shape[0], K = w.shape[1], M = x.shape[0];
  printf("gemv_fp8 %s [%d x %d]\n", name.c_str(), N, K);
  auto *dw = dev(w), *ds = dev(s);
  auto* dx = dev<__nv_bfloat16>(x);
  auto* dq = dev_alloc<uint8_t>(M * K);
  auto* dqs = dev_alloc<uint8_t>(M * K / 32);
  auto* dy = dev_alloc<__nv_bfloat16>((size_t)M * N);
  dsk::act_quant(dx, M, K, dq, dqs, 0);
  const uint16_t* ye = y.as<uint16_t>();
  auto hq = host(dq, (size_t)M * K), hqs = host(dqs, (size_t)M * K / 32);
  g_detail = [&](int m, int n, float got, float exp) {
    double acc = 0;  // exact: products of e4m3 values times power-of-two scales, summed in double
    for (int k = 0; k < K; ++k) {
      auto e4 = [](uint8_t b) { int s = b >> 7, e = (b >> 3) & 15, f = b & 7; double v = e ? (1 + f / 8.0) * ldexp(1, e - 7) : f / 8.0 * ldexp(1, -6); return s ? -v : v; };
      double a = e4(hq[(size_t)m * K + k]) * ldexp(1, hqs[(size_t)m * (K / 32) + k / 32] - 127);
      double wv = e4(w.as<uint8_t>()[(size_t)n * K + k]) * ldexp(1, s.as<uint8_t>()[(size_t)(n / 32) * (K / 32) + k / 32] - 127);
      acc += a * wv;
    }
    printf("    m=%d n=%d got %.6g ref %.6g exact %.9g\n", m, n, got, exp, acc);
  };
  for (int m : {8, 1}) {
    for (int mt : {1, 2, 4}) {
      dsk::GemvCfg cfg{mt, 1, 16};
      dsk::gemv_fp8(dq, dqs, m, dw, ds, N, K, dy, cfg, 0);
      auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)m * N);
      char what[64];
      snprintf(what, sizeof what, "mma M=%d mt=%d", m, mt);
      check_bf16(what, hy.data(), ye, m, N, N);
    }
    {
      uint8_t* dwt = dev_alloc<uint8_t>((size_t)N * K);
      dsk::tile_fp8(dw, dwt, N, K, 0);
      dsk::GemvCfg cfg{1, 1, 16};
      cfg.tiled = true;
      dsk::gemv_fp8(dq, dqs, m, dwt, ds, N, K, dy, cfg, 0);
      auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)m * N);
      char what[64];
      snprintf(what, sizeof what, "mma tiled M=%d", m);
      check_bf16(what, hy.data(), ye, m, N, N);
      cudaFree(dwt);
    }
    dsk::gemv_fp8_cc(dq, dqs, m, dw, ds, N, K, dy, 0);
    auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)m * N);
    char what[64];
    snprintf(what, sizeof what, "cuda-core M=%d", m);
    check_bf16(what, hy.data(), ye, m, N, N);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  g_detail = nullptr;
  cudaFree(dw), cudaFree(ds), cudaFree(dx), cudaFree(dq), cudaFree(dqs), cudaFree(dy);
}

static void test_moe() {
  Npy x = L("moe_x"), sel = L("moe_sel"), rw = L("moe_rw");
  Npy w1 = L("moe_w1"), s1 = L("moe_s1"), w3 = L("moe_w3"), s3 = L("moe_s3"), w2 = L("moe_w2"), s2 = L("moe_s2");
  Npy shw1 = L("moe_shw1"), shs1 = L("moe_shs1"), shw3 = L("moe_shw3"), shs3 = L("moe_shs3");
  Npy shw2 = L("moe_shw2"), shs2 = L("moe_shs2"), yr = L("moe_y_routed"), ysh = L("moe_y_shared");
  const int E = w1.shape[0], I = w1.shape[1], D = x.shape[1], M8 = x.shape[0];
  printf("moe: %d routed experts (layer 3, rank 0 slices) + shared expert\n", E);
  auto tile4 = [&](const Npy& w, const Npy& s, int N, int K, const uint8_t*& wt, const uint8_t*& st) {
    uint8_t *dw = dev(w), *ds = dev(s), *t = dev_alloc<uint8_t>(w.data.size()), *ts = dev_alloc<uint8_t>(s.data.size());
    dsk::tile_fp4(dw, ds, t, ts, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw), cudaFree(ds);
    wt = t, st = ts;
  };
  auto tile8 = [&](const Npy& w, int N, int K) {
    uint8_t *dw = dev(w), *t = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, t, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw);
    return (const uint8_t*)t;
  };
  dsk::MoeWeights mw{};
  tile4(w1, s1, E * I, D, mw.w1, mw.s1);
  tile4(w3, s3, E * I, D, mw.w3, mw.s3);
  tile4(w2, s2, E * D, I, mw.w2, mw.s2);
  mw.sh_w1 = tile8(shw1, I, D), mw.sh_s1 = dev(shs1);
  mw.sh_w3 = tile8(shw3, I, D), mw.sh_s3 = dev(shs3);
  mw.sh_w2 = tile8(shw2, D, I), mw.sh_s2 = dev(shs2);
  auto* dx = dev<__nv_bfloat16>(x);
  auto* dq = dev_alloc<uint8_t>((size_t)M8 * D);
  auto* dqs = dev_alloc<uint8_t>((size_t)M8 * D / 32);
  dsk::act_quant(dx, M8, D, dq, dqs, 0);
  int* didx = dev<int>(sel);
  float* dwts = dev<float>(rw);
  uint8_t* ws = dev_alloc<uint8_t>(dsk::moe_workspace_bytes());
  float* dy = dev_alloc<float>((size_t)M8 * D);
  std::vector<float> yexp((size_t)M8 * D);
  for (size_t i = 0; i < yexp.size(); ++i) yexp[i] = yr.as<float>()[i] + ysh.as<float>()[i];

  auto run = [&](int m, dsk::MoeCfg cfg) {
    CUDA_CHECK(cudaMemset(dy, 0xFF, (size_t)M8 * D * 4));
    dsk::moe(dq, dqs, m, didx, dwts, mw, ws, dy, cfg, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto hy = host(dy, (size_t)m * D);
    char what[64];
    snprintf(what, sizeof what, "M=%d up %d down %d", m, cfg.up, cfg.down);
    check_f32_rows(what, hy.data(), yexp.data(), m, D, 1.0 / 64);
  };
  for (int m : {8, 6, 1}) {
    for (int up = 0; up < 10; ++up) run(m, {up, 0});
    for (int down = 1; down < 5; ++down) run(m, {0, down});
  }

  // moe_up's task queue (dyn) against the static schedule, bit for bit: y and the intermediate
  {
    const size_t wsb = dsk::moe_workspace_bytes(), hqb = wsb - 2 * sizeof(int);  // hq, hs; then the counters
    int* didx2 = dev_alloc<int>(48);
    float* dwts2 = dev_alloc<float>(48);
    float* dy2 = dev_alloc<float>((size_t)M8 * D);
    auto once = [&](int m, dsk::MoeCfg cfg, float* yo) {
      CUDA_CHECK(cudaMemset(ws, 0xAB, hqb));  // the counters (zero) stay
      CUDA_CHECK(cudaMemset(yo, 0xFF, (size_t)M8 * D * 4));
      dsk::moe(dq, dqs, m, didx2, dwts2, mw, ws, yo, cfg, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      return std::make_pair(host(yo, (size_t)m * D), host(ws, wsb));
    };
    const char* rname[] = {"reference picks", "all rows one set", "all rows distinct"};
    for (int routing = 0; routing < 3; ++routing)
      for (int m : {1, 2, 3, 6, 8}) {
        std::vector<int> hi(48);
        std::vector<float> hw(48);
        for (int r = 0; r < m; ++r)
          for (int k = 0; k < 6; ++k) {
            const int i = r * 6 + k;
            hi[i] = routing == 0 ? sel.as<int>()[i] : routing == 1 ? sel.as<int>()[k] : (i * 7 + 3) % E;
            hw[i] = rw.as<float>()[i];
          }
        if (routing == 2)  // distinct ids within each row too (the router never repeats one)
          for (int r = 0; r < m; ++r) std::sort(hi.begin() + r * 6, hi.begin() + r * 6 + 6);
        CUDA_CHECK(cudaMemcpy(didx2, hi.data(), 48 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwts2, hw.data(), 48 * 4, cudaMemcpyHostToDevice));
        size_t runs = 0, bad = 0;
        for (int up : {0, 2, 6})
          for (int grid : {0, 1, 7, 13, 48, 200}) {
            dsk::MoeCfg cs{up, 0};
            cs.up_grid = grid, cs.dyn = false;
            dsk::MoeCfg cd = cs;
            cd.dyn = true;
            const auto a = once(m, cs, dy2);
            for (int rep = 0; rep < 2; ++rep) {  // twice: the queue's counters must be back at zero
              const auto b = once(m, cd, dy2);
              ++runs;
              bad += memcmp(a.first.data(), b.first.data(), a.first.size() * 4) != 0 || a.second != b.second;
            }
          }
        g_fail += bad != 0;
        printf("  queue == static, %-18s M=%d  %s %zu runs (up 0/2/6, grids 48/1/7/13/48/200)%s\n", rname[routing], m,
               bad ? "FAIL" : "ok  ", runs, bad ? ", outputs or intermediate DIFFER" : "");
      }
    cudaFree(didx2), cudaFree(dwts2), cudaFree(dy2);
  }

  // moe_up's intermediate (quantised SwiGLU output) for M=8 against an fp64 host reference
  run(8, {0, 0});
  auto hq = host(ws, dsk::moe_workspace_bytes());
  const uint8_t* hs = hq.data() + dsk::moe_hs_offset(8);
  auto xq = host(dq, (size_t)M8 * D), xs = host(dqs, (size_t)M8 * D / 32);
  std::vector<int> uni;
  for (size_t i = 0; i < sel.count(); ++i) uni.push_back(sel.as<int>()[i]);
  std::sort(uni.begin(), uni.end());
  uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
  size_t nq = 0, bad_q = 0, ns = 0, bad_s = 0;
  std::vector<double> xd((size_t)M8 * D);
  for (int m = 0; m < M8; ++m)
    for (int k = 0; k < D; ++k) xd[(size_t)m * D + k] = e4m3_val(xq[(size_t)m * D + k]) * ldexp(1, xs[(size_t)m * (D / 32) + k / 32] - 127);
  for (size_t u = 0; u < uni.size(); ++u) {
    const int e = uni[u];
    for (int m = 0; m < M8; ++m) {
      int pick = -1;
      for (int k = 0; k < 6; ++k) pick = sel.as<int>()[m * 6 + k] == e ? k : pick;
      if (pick < 0) continue;
      float h[576];
      for (int j = 0; j < I; ++j) {
        double acc[2] = {0, 0};
        const Npy* W[2] = {&w1, &w3};
        const Npy* S[2] = {&s1, &s3};
        for (int f = 0; f < 2; ++f) {
          const uint8_t* wr = W[f]->as<uint8_t>() + ((size_t)e * I + j) * (D / 2);
          const uint8_t* sr = S[f]->as<uint8_t>() + ((size_t)e * I + j) * (D / 32);
          for (int k = 0; k < D; ++k)
            acc[f] += xd[(size_t)m * D + k] * e2m1_val(k & 1 ? wr[k / 2] >> 4 : wr[k / 2] & 15) * ldexp(1, sr[k / 32] - 127);
        }
        float gt = bf16_round((float)acc[0]), up = bf16_round((float)acc[1]);
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float v = gt / (1.0f + expf(-gt)) * up;
        h[j] = bf16_round(rw.as<float>()[m * 6 + pick] * v);
      }
      for (int jb = 0; jb < I / 32; ++jb) {
        float amax = 0;
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(h[32 * jb + j]));
        float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t b;
        memcpy(&b, &v, 4);
        uint32_t eb = ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0);
        ++ns;
        bad_s += hs[(u * 8 + m) * (I / 32) + jb] != eb;
        for (int j = 0; j < 32; ++j) {
          double q = e4m3_val(hq[(u * 8 + m) * I + 32 * jb + j]) * ldexp(1, (int)eb - 127);
          ++nq;
          // the stored e4m3 value must be the nearest to h (ties may go either way)
          double err = fabs(q - h[32 * jb + j]), step = ldexp(1, (int)floor(log2(fmax(fabs(h[32 * jb + j]), 1e-30))) - 3);
          bad_q += err > 0.5001 * fmax(step, ldexp(1, (int)eb - 127 - 9));
        }
      }
    }
  }
  bool ok = bad_q * 1000 <= nq && bad_s * 100 <= ns;
  g_fail += !ok;
  printf("  %-28s %s values off %zu / %zu, scales off %zu / %zu (vs fp64 host)\n", "moe_up output M=8", ok ? "ok  " : "FAIL",
         bad_q, nq, bad_s, ns);

  // moe_routed (top-6 from logits inside the MoE kernels) == router_topk then moe, bit for bit.
  // Synthetic logits over the 12 test experts, with ties in the keys to exercise the tie rule.
  std::vector<float> hl((size_t)M8 * E), hb(E);
  uint32_t r = 12345;
  auto rnd = [&]() { r = r * 1664525u + 1013904223u; return (float)(r >> 8) / (float)(1u << 24); };
  for (auto& v : hl) v = 6.f * rnd() - 3.f;
  for (auto& v : hb) v = 0.2f * rnd() - 0.1f;
  hl[3] = hl[5], hb[3] = hb[5];  // row 0: experts 3 and 5 tie
  float *dl = dev_alloc<float>(hl.size()), *db = dev_alloc<float>(E), *dw1 = dev_alloc<float>(M8 * 6), *dw2 = dev_alloc<float>(M8 * 6);
  int *di1 = dev_alloc<int>(M8 * 6), *di2 = dev_alloc<int>(M8 * 6);
  float* dy2 = dev_alloc<float>((size_t)M8 * D);
  CUDA_CHECK(cudaMemcpy(dl, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
  for (int m : {8, 6, 1})
    for (int down : {2, 4}) {
      dsk::MoeCfg cfg{};
      cfg.down = down;
      dsk::router_topk(dl, db, m, E, di1, dw1, 1.5f, 0);
      dsk::moe(dq, dqs, m, di1, dw1, mw, ws, dy, cfg, 0);
      dsk::moe_routed(dq, dqs, m, dl, db, E, 1.5f, mw, ws, dy2, cfg, 0, di2, dw2);
      const bool same_sel = host(di1, m * 6) == host(di2, m * 6) && host(dw1, m * 6) == host(dw2, m * 6);
      auto a = host(dy, (size_t)m * D), b = host(dy2, (size_t)m * D);
      size_t diff = 0;
      for (size_t j = 0; j < a.size(); ++j) diff += memcmp(&a[j], &b[j], 4) != 0;
      const bool ok2 = same_sel && diff == 0;
      g_fail += !ok2;
      char what[64];
      snprintf(what, sizeof what, "moe_routed M=%d down %d", m, down);
      printf("  %-28s %s outputs differing %zu, selection %s\n", what, ok2 ? "ok  " : "FAIL", diff,
             same_sel ? "equal" : "DIFFERS");
    }
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(dl), cudaFree(db), cudaFree(dw1), cudaFree(dw2), cudaFree(di1), cudaFree(di2), cudaFree(dy2);
}

static void test_woa() {
  Npy w = L("woa_w"), sc = L("woa_s"), x = L("woa_x"), y = L("woa_y"), ye = L("woa_y_einsum");
  const int N = w.shape[0], K = w.shape[1], M8 = x.shape[0], G = x.shape[1] / K;
  printf("gemv_woa [%d x %d], %d groups of %d rows\n", N, K, G, N / G);
  uint8_t *dw = dev(w), *ds = dev(sc), *dwt = dev_alloc<uint8_t>(w.data.size());
  dsk::tile_fp8(dw, dwt, N, K, 0);
  auto* dx = dev<__nv_bfloat16>(x);
  auto* dy = dev_alloc<__nv_bfloat16>((size_t)M8 * N);
  for (int m : {8, 1})
    for (int cc = 0; cc < 2; ++cc)
      for (int mt : {1, 2, 4}) {
        if (cc && mt == 4) continue;
        dsk::GemvCfg cfg{mt, 1, 16};
        dsk::gemv_woa(dx, m, dwt, ds, N, K, N / G, dy, cfg, cc, 0);
        auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)m * N);
        char what[64];
        snprintf(what, sizeof what, "%s M=%d mt=%d", cc ? "cuda-core" : "mma", m, mt);
        check_bf16(what, hy.data(), y.as<uint16_t>(), m, N, N);
        if (mt == 1) {
          snprintf(what, sizeof what, "  vs torch bf16 einsum");
          compare_bf16(what, hy.data(), ye.as<uint16_t>(), (size_t)m * N);
        }
      }
  {
    char what[64] = "fp32-math ref vs einsum";
    compare_bf16(what, y.as<uint16_t>(), ye.as<uint16_t>(), (size_t)M8 * N);
  }
  {  // fused act_quant of the output (wo_b's input) == act_quant of the bf16 output
    auto *dq = dev_alloc<uint8_t>((size_t)M8 * N), *dqs = dev_alloc<uint8_t>((size_t)M8 * N / 32);
    auto *dq2 = dev_alloc<uint8_t>((size_t)M8 * N), *dqs2 = dev_alloc<uint8_t>((size_t)M8 * N / 32);
    dsk::GemvCfg cfg{1, 4, 4};
    dsk::gemv_woa(dx, M8, dwt, ds, N, K, N / G, dy, cfg, false, 0, dq, dqs);
    auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)M8 * N);
    check_bf16("mma M=8 + fused act_quant", hy.data(), y.as<uint16_t>(), M8, N, N);
    dsk::act_quant(dy, M8, N, dq2, dqs2, 0);
    bool ok = host(dq, (size_t)M8 * N) == host(dq2, (size_t)M8 * N) && host(dqs, (size_t)M8 * N / 32) == host(dqs2, (size_t)M8 * N / 32);
    g_fail += !ok;
    printf("  %-28s %s\n", "fused quant == act_quant(y)", ok ? "ok  " : "FAIL");
    cudaFree(dq), cudaFree(dqs), cudaFree(dq2), cudaFree(dqs2);
  }
  cudaFree(dw), cudaFree(ds), cudaFree(dwt), cudaFree(dx), cudaFree(dy);
}

static void test_head() {
  Npy w = L("head_w"), x = L("head_x"), y = L("head_y");
  const int N = w.shape[0], K = w.shape[1], M8 = x.shape[0];
  printf("gemv_bf16 head [%d x %d], fp32 logits\n", N, K);
  uint8_t *dw = dev(w), *dwt = dev_alloc<uint8_t>(w.data.size());
  dsk::tile_fp8(dw, dwt, N, 2 * K, 0);
  cudaFree(dw);
  auto* dx = dev<__nv_bfloat16>(x);
  float* dy = dev_alloc<float>((size_t)M8 * N);
  for (int m : {8, 1})
    for (int cc = 0; cc < 2; ++cc)
      for (int mt : {1, 2}) {
        dsk::GemvCfg cfg{mt, 1, 16};
        dsk::gemv_bf16(dx, m, dwt, N, K, dy, nullptr, cfg, cc, 0);
        auto hy = host(dy, (size_t)m * N);
        char what[64];
        snprintf(what, sizeof what, "%s M=%d mt=%d", cc ? "cuda-core" : "mma", m, mt);
        check_f32(what, hy.data(), y.as<float>(), m, N, 2e-6);
        if (m == 1 && mt == 1) {  // both against an fp64 dot product, first 4096 logits of row 0
          double e_ours = 0, e_ref = 0, scale = 0;
          for (int n = 0; n < 4096; ++n) {
            double ex = 0;
            for (int k = 0; k < K; ++k)
              ex += (double)bf2f(x.as<uint16_t>()[k]) * bf2f(w.as<uint16_t>()[(size_t)n * K + k]);
            e_ours = fmax(e_ours, fabs(hy[n] - ex)), e_ref = fmax(e_ref, fabs(y.as<float>()[n] - ex));
            scale = fmax(scale, fabs(ex));
          }
          printf("    vs fp64: max err/rowmax ours %.3g, torch's %.3g\n", e_ours / scale, e_ref / scale);
        }
      }
  cudaFree(dwt), cudaFree(dx), cudaFree(dy);
}

static void test_norm() {
  Npy w = L("norm_w"), x = L("norm_x"), y = L("norm_y");
  const int D = w.shape[0], M8 = x.shape[0];
  printf("rmsnorm [%d x %d] (+ fused act_quant)\n", M8, D);
  auto *dw = dev<__nv_bfloat16>(w), *dx = dev<__nv_bfloat16>(x);
  auto* dy = dev_alloc<__nv_bfloat16>((size_t)M8 * D);
  auto *dq = dev_alloc<uint8_t>((size_t)M8 * D), *ds = dev_alloc<uint8_t>((size_t)M8 * D / 32);
  auto *dq2 = dev_alloc<uint8_t>((size_t)M8 * D), *ds2 = dev_alloc<uint8_t>((size_t)M8 * D / 32);
  dsk::rmsnorm(dx, dw, M8, D, 1e-20f, dy, dq, ds, 0);
  auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)M8 * D);
  check_bf16("bf16 out", hy.data(), y.as<uint16_t>(), M8, D, D);
  dsk::act_quant(dy, M8, D, dq2, ds2, 0);
  auto q1 = host(dq, (size_t)M8 * D), q2 = host(dq2, (size_t)M8 * D);
  auto s1 = host(ds, (size_t)M8 * D / 32), s2 = host(ds2, (size_t)M8 * D / 32);
  bool ok = q1 == q2 && s1 == s2;
  g_fail += !ok;
  printf("  %-28s %s\n", "fused quant == act_quant(y)", ok ? "ok  " : "FAIL");
  cudaFree(dw), cudaFree(dx), cudaFree(dy), cudaFree(dq), cudaFree(ds), cudaFree(dq2), cudaFree(ds2);
}

// DSK_HIDE2 bit 2: wq_b (K 1280, alone and with a second segment of the indexer's shape) at 2..8 rows on two MMA tiles a
// warp ({2, 1, 8}) gives every output of one tile a warp ({1, 1, 8}), bit for bit. Synthetic weights, scales and rows
// (a fixed generator, no reference data). The control: the same call on weights with one byte changed must differ, so
// that the comparison can fail.
static void test_wqb_tiles() {
  const int M8 = 8, K = 1280, N = 8192, N2 = 4096;
  printf("wq_b on two tiles a warp ({2,1,8}) == one tile ({1,1,8}), rows 2..8, with a control\n");
  uint32_t seed = 12345;
  auto rnd = [&]() { return seed = seed * 1664525u + 1013904223u; };
  std::vector<uint8_t> hw((size_t)N * K), hs((size_t)((N + 31) / 32) * (K / 32));
  for (auto& b : hw) {
    b = (uint8_t)(rnd() >> 24);
    if ((b & 0x7f) == 0x7f) b ^= 1;  // no NaN
  }
  for (auto& b : hs) b = (uint8_t)(118 + (rnd() >> 24) % 10);
  std::vector<__nv_bfloat16> hx((size_t)M8 * K), hn(5120);
  for (auto& v : hx) v = __float2bfloat16((int)(rnd() >> 20) / 1024.f - 2.f);
  for (auto& v : hn) v = __float2bfloat16(0.5f + (rnd() >> 20) / 4096.f);
  __nv_bfloat16 *dx = dev_alloc<__nv_bfloat16>(hx.size()), *dw = dev_alloc<__nv_bfloat16>(hn.size());
  uint8_t *dwt = dev_alloc<uint8_t>(hw.size()), *dwt2 = dev_alloc<uint8_t>(hw.size()), *ds = dev_alloc<uint8_t>(hs.size());
  CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dw, hn.data(), hn.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dwt, hw.data(), hw.size(), cudaMemcpyHostToDevice));
  hw[0] ^= 0x40;  // the control's weights: the first weight's top exponent bit flipped
  CUDA_CHECK(cudaMemcpy(dwt2, hw.data(), hw.size(), cudaMemcpyHostToDevice));
  const size_t ny = (size_t)M8 * (N + N2);
  auto *y1 = dev_alloc<__nv_bfloat16>(ny), *y2 = dev_alloc<__nv_bfloat16>(ny), *y3 = dev_alloc<__nv_bfloat16>(ny);
  for (int nseg : {1, 2})
    for (int m = 2; m <= 8; ++m) {
      const dsk::Fp8Seg a[2] = {{dwt, ds, y1, N}, {dwt, ds, y1 + (size_t)M8 * N, N2}};
      const dsk::Fp8Seg b[2] = {{dwt, ds, y2, N}, {dwt, ds, y2 + (size_t)M8 * N, N2}};
      const dsk::Fp8Seg c[2] = {{dwt2, ds, y3, N}, {dwt2, ds, y3 + (size_t)M8 * N, N2}};
      dsk::GemvCfg one{1, 1, 8}, two{2, 1, 8};
      one.tiled = two.tiled = true;
      CUDA_CHECK(cudaMemset(y1, 0, ny * 2));
      CUDA_CHECK(cudaMemset(y2, 0, ny * 2));
      CUDA_CHECK(cudaMemset(y3, 0, ny * 2));
      dsk::gemv_fp8_norm(dx, dw, 1e-20f, m, a, nseg, K, one, 0);
      dsk::gemv_fp8_norm(dx, dw, 1e-20f, m, b, nseg, K, two, 0);
      dsk::gemv_fp8_norm(dx, dw, 1e-20f, m, c, nseg, K, two, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto h1 = host(reinterpret_cast<uint16_t*>(y1), ny), h2 = host(reinterpret_cast<uint16_t*>(y2), ny),
                 h3 = host(reinterpret_cast<uint16_t*>(y3), ny);
      size_t diff = 0, ctrl = 0, nonzero = 0;
      for (size_t i = 0; i < ny; ++i) diff += h1[i] != h2[i], ctrl += h1[i] != h3[i], nonzero += h1[i] != 0;
      const bool ok = diff == 0 && ctrl > 0 && nonzero > 0;
      g_fail += !ok;
      char what[96];
      snprintf(what, sizeof what, "K=%d nseg=%d M=%d", K, nseg, m);
      printf("  %-28s %s outputs differing %zu; control (one weight byte changed) differs in %zu; nonzero %zu\n", what,
             ok ? "ok  " : "FAIL", diff, ctrl, nonzero);
    }
  cudaFree(dx), cudaFree(dw), cudaFree(dwt), cudaFree(dwt2), cudaFree(ds), cudaFree(y1), cudaFree(y2), cudaFree(y3);
}

// RMSNorm fused into the GEMV prologues: must equal rmsnorm(+quant) followed by the GEMV bit for bit
// (outputs and CTA 0's copies of the normed activations), so it inherits their match with the
// reference. Shapes: attn_norm -> wq_a+wkv (K 5120), q_norm -> wq_b (K 1280), ffn_norm -> gate.
static void test_norm_gemv() {
  Npy nw = L("norm_w"), nx = L("norm_x");
  const int M8 = nx.shape[0];
  printf("rmsnorm fused into gemv_fp8 (== rmsnorm + gemv_fp8)\n");
  struct Shape { int K; std::vector<std::string> mats; };
  for (const Shape& sh : {Shape{5120, {"wq_a", "wkv"}}, Shape{1280, {"wq_b"}}}) {
    const int K = sh.K, nseg = (int)sh.mats.size();
    std::vector<uint16_t> hx((size_t)M8 * K);  // the first K columns of the norm test rows
    for (int m = 0; m < M8; ++m) memcpy(&hx[(size_t)m * K], nx.as<uint16_t>() + (size_t)m * 5120, K * 2);
    __nv_bfloat16 *dx = dev_alloc<__nv_bfloat16>((size_t)M8 * K), *dw = dev<__nv_bfloat16>(nw);
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    dsk::Fp8Seg seg[2], seg2[2];
    std::vector<void*> frees;
    int Ntot = 0;
    for (int i = 0; i < nseg; ++i) {
      Npy w = L(sh.mats[i] + "_w"), sc = L(sh.mats[i] + "_s");
      const int N = w.shape[0];
      if (w.shape[1] != K) {
        printf("  %s has K=%d, expected %d\n", sh.mats[i].c_str(), (int)w.shape[1], K);
        ++g_fail;
        return;
      }
      uint8_t *dwn = dev(w), *dwt = dev_alloc<uint8_t>((size_t)N * K), *ds = dev(sc);
      dsk::tile_fp8(dwn, dwt, N, K, 0);
      seg[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)M8 * N), N};
      seg2[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)M8 * N), N};
      frees.insert(frees.end(), {dwn, dwt, ds, seg[i].y, seg2[i].y});
      Ntot += N;
    }
    auto* y1 = dev_alloc<__nv_bfloat16>((size_t)M8 * K);
    auto* y2 = dev_alloc<__nv_bfloat16>((size_t)M8 * K);
    auto *q1 = dev_alloc<uint8_t>((size_t)M8 * K), *s1 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
    auto *q2 = dev_alloc<uint8_t>((size_t)M8 * K), *s2 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
    for (int m : {8, 6, 1})
      for (dsk::GemvCfg cfg : {dsk::GemvCfg{1, 1, 8}, dsk::GemvCfg{1, 1, 16}, dsk::GemvCfg{2, 1, 8}}) {
        cfg.tiled = true;
        dsk::rmsnorm(dx, dw, m, K, 1e-20f, y1, q1, s1, 0);
        dsk::gemv_fp8_multi(q1, s1, m, seg, nseg, K, cfg, 0);
        CUDA_CHECK(cudaMemset(y2, 0, (size_t)M8 * K * 2));
        dsk::gemv_fp8_norm(dx, dw, 1e-20f, m, seg2, nseg, K, cfg, 0, y2, q2, s2);
        bool same = host(y1, (size_t)m * K) == host(y2, (size_t)m * K) &&
                    host(q1, (size_t)m * K) == host(q2, (size_t)m * K) &&
                    host(s1, (size_t)m * K / 32) == host(s2, (size_t)m * K / 32);
        size_t diff = 0;
        for (int i = 0; i < nseg; ++i) {
          auto a = host(reinterpret_cast<uint16_t*>(seg[i].y), (size_t)m * seg[i].N);
          auto b = host(reinterpret_cast<uint16_t*>(seg2[i].y), (size_t)m * seg[i].N);
          for (size_t j = 0; j < a.size(); ++j) diff += a[j] != b[j];
        }
        const bool ok = same && diff == 0;
        g_fail += !ok;
        char what[96];
        snprintf(what, sizeof what, "K=%d N=%d M=%d mt=%d wk=%d", K, Ntot, m, cfg.mt, cfg.wk);
        printf("  %-28s %s outputs differing %zu, normed copies %s\n", what, ok ? "ok  " : "FAIL", diff,
               same ? "equal" : "DIFFER");
      }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (void* p : frees) cudaFree(p);
    cudaFree(dx), cudaFree(dw), cudaFree(y1), cudaFree(y2), cudaFree(q1), cudaFree(s1), cudaFree(q2), cudaFree(s2);
  }
  {  // the router gate (bf16 weights, fp32 logits), its CTA 0 also producing the MoE's input
    Npy gw = L("gate_w");
    const int E = gw.shape[0], K = gw.shape[1];
    uint8_t *dgn = dev(gw), *dgt = dev_alloc<uint8_t>(gw.data.size());
    dsk::tile_fp8(dgn, dgt, E, 2 * K, 0);
    __nv_bfloat16 *dx = dev<__nv_bfloat16>(nx), *dw = dev<__nv_bfloat16>(nw);
    auto* y1 = dev_alloc<__nv_bfloat16>((size_t)M8 * K);
    auto *q1 = dev_alloc<uint8_t>((size_t)M8 * K), *s1 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
    auto *q2 = dev_alloc<uint8_t>((size_t)M8 * K), *s2 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
    float *l1 = dev_alloc<float>((size_t)M8 * E), *l2 = dev_alloc<float>((size_t)M8 * E);
    for (int m : {8, 6, 1})
      for (dsk::GemvCfg cfg : {dsk::GemvCfg{1, 1, 8}, dsk::GemvCfg{1, 1, 16}, dsk::GemvCfg{2, 1, 8}}) {
        dsk::rmsnorm(dx, dw, m, K, 1e-20f, y1, q1, s1, 0);
        dsk::gemv_bf16(y1, m, dgt, E, K, l1, nullptr, cfg, false, 0);
        CUDA_CHECK(cudaMemset(q2, 0, (size_t)M8 * K));
        dsk::gemv_bf16_norm(dx, dw, 1e-20f, m, dgt, E, K, l2, nullptr, cfg, 0, q2, s2);
        const bool same = host(q1, (size_t)m * K) == host(q2, (size_t)m * K) &&
                          host(s1, (size_t)m * K / 32) == host(s2, (size_t)m * K / 32);
        auto a = host(l1, (size_t)m * E), b = host(l2, (size_t)m * E);
        size_t diff = 0;
        for (size_t j = 0; j < a.size(); ++j) diff += a[j] != b[j];
        const bool ok = same && diff == 0;
        g_fail += !ok;
        char what[96];
        snprintf(what, sizeof what, "gate K=%d N=%d M=%d mt=%d wk=%d", K, E, m, cfg.mt, cfg.wk);
        printf("  %-28s %s outputs differing %zu, quantised copy %s\n", what, ok ? "ok  " : "FAIL", diff,
               same ? "equal" : "DIFFERS");
      }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dgn), cudaFree(dgt), cudaFree(dx), cudaFree(dw), cudaFree(y1), cudaFree(q1), cudaFree(s1), cudaFree(q2);
    cudaFree(s2), cudaFree(l1), cudaFree(l2);
  }
}

// The persistent FP8 GEMV (GemvCfg::ring >= 0) against the one-tile-per-CTA kernel with the same wk,
// bit for bit, on the decode call sites' shapes: attn_norm + wq_a + wkv (K 5120), q_norm + wq_b +
// the indexer's wq_b (K 1280), wo_b (K 2048, wk 16) and wq_b without the norm; rings of every depth,
// grids from one CTA to more CTAs than SMs (runs of uneven length, segments split across CTAs).
static void test_gemv_fp8p() {
  Npy nw = L("norm_w"), nx = L("norm_x");
  const int M8 = nx.shape[0];
  printf("persistent gemv_fp8 (== gemv_fp8, tiled, same wk)\n");
  struct Site { const char* name; int K, wk; bool norm; std::vector<std::string> mats; };
  for (const Site& sh : {Site{"wq_a+wkv", 5120, 8, true, {"wq_a", "wkv"}}, Site{"wq_b+ix", 1280, 8, true, {"wq_b", "ix_wq_b"}},
                         Site{"wo_b", 2048, 16, false, {"wo_b"}}, Site{"wq_b", 1280, 8, false, {"wq_b"}},
                         Site{"engram wkv", 6144, 8, false, {"rand:6400"}}}) {
    const int K = sh.K, nseg = (int)sh.mats.size();
    std::vector<uint16_t> hx((size_t)M8 * K);  // the norm test rows' first K columns (also the plain input)
    for (int m = 0; m < M8; ++m)
      for (int k = 0; k < K; ++k) hx[(size_t)m * K + k] = nx.as<uint16_t>()[(size_t)m * 5120 + k % 5120];
    __nv_bfloat16 *dx = dev_alloc<__nv_bfloat16>((size_t)M8 * K), *dw = dev<__nv_bfloat16>(nw);
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    auto *xq = dev_alloc<uint8_t>((size_t)M8 * K), *xs = dev_alloc<uint8_t>((size_t)M8 * K / 32);
    dsk::act_quant(dx, M8, K, xq, xs, 0);
    dsk::Fp8Seg seg[2], seg2[2];
    std::vector<void*> frees;
    int Ntot = 0;
    for (int i = 0; i < nseg; ++i) {
      int N;
      uint8_t *dwn, *ds;
      if (sh.mats[i].rfind("rand:", 0) == 0) {  // synthetic: e4m3 bytes without NaN, ue8m0 scales 2^-9..2^6
        N = std::atoi(sh.mats[i].c_str() + 5);
        std::vector<uint8_t> hw((size_t)N * K), hs((size_t)(N / 32) * (K / 32));
        uint32_t r = 12345;
        for (auto& b : hw) r = r * 1664525u + 1013904223u, b = (uint8_t)((r >> 24) & 0x77);
        for (auto& b : hs) r = r * 1664525u + 1013904223u, b = (uint8_t)(118 + (r >> 24) % 16);
        dwn = dev_alloc<uint8_t>(hw.size()), ds = dev_alloc<uint8_t>(hs.size());
        CUDA_CHECK(cudaMemcpy(dwn, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
      } else {
        Npy w = L(sh.mats[i] + "_w"), sc = L(sh.mats[i] + "_s");
        N = w.shape[0], dwn = dev(w), ds = dev(sc);
      }
      uint8_t* dwt = dev_alloc<uint8_t>((size_t)N * K);
      dsk::tile_fp8(dwn, dwt, N, K, 0);
      seg[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)M8 * N), N};
      seg2[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)M8 * N), N};
      frees.insert(frees.end(), {dwn, dwt, ds, seg[i].y, seg2[i].y});
      Ntot += N;
    }
    auto *y1 = dev_alloc<__nv_bfloat16>((size_t)M8 * K), *y2 = dev_alloc<__nv_bfloat16>((size_t)M8 * K);
    auto *q1 = dev_alloc<uint8_t>((size_t)M8 * K), *s1 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
    auto *q2 = dev_alloc<uint8_t>((size_t)M8 * K), *s2 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
    auto run = [&](const dsk::Fp8Seg* sg, int m, const dsk::GemvCfg& cfg, __nv_bfloat16* yo, uint8_t* qo, uint8_t* so) {
      for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(sg[i].y, 0xFF, (size_t)M8 * sg[i].N * 2));
      if (sh.norm) dsk::gemv_fp8_norm(dx, dw, 1e-20f, m, sg, nseg, K, cfg, 0, yo, qo, so);
      else dsk::gemv_fp8_multi(xq, xs, m, sg, nseg, K, cfg, 0);
    };
    for (int m : {8, 6, 3, 1}) {
      dsk::GemvCfg ref{1, 1, sh.wk};
      ref.tiled = true;
      run(seg, m, ref, y1, q1, s1);
      size_t diff = 0, runs = 0;
      bool copies = true;
      for (int ring : {0, 4, 8, 12, 16})
        for (int ctas : {0, 1, 5, 48, 96, 333}) {
          if (ring && ctas != 0 && ctas != 5) continue;  // every depth on the default grid, every grid on the auto ring
          dsk::GemvCfg cfg = ref;
          cfg.ring = ring, cfg.ctas = ctas;
          const size_t smem = (size_t)sh.wk * ring * 516 + (size_t)2 * sh.wk * 256 + (sh.norm ? (size_t)m * (K + 32 + K / 32) : 0);
          if (smem > 99 * 1024) continue;  // the kernel's shared memory with this ring
          run(seg2, m, cfg, y2, q2, s2);
          ++runs;
          for (int i = 0; i < nseg; ++i) {
            auto a = host(reinterpret_cast<uint16_t*>(seg[i].y), (size_t)m * seg[i].N);
            auto b = host(reinterpret_cast<uint16_t*>(seg2[i].y), (size_t)m * seg[i].N);
            for (size_t j = 0; j < a.size(); ++j) diff += a[j] != b[j];
          }
          if (sh.norm)
            copies = copies && host(y1, (size_t)m * K) == host(y2, (size_t)m * K) &&
                     host(q1, (size_t)m * K) == host(q2, (size_t)m * K) &&
                     host(s1, (size_t)m * K / 32) == host(s2, (size_t)m * K / 32);
        }
      const bool ok = diff == 0 && copies;
      g_fail += !ok;
      char what[96];
      snprintf(what, sizeof what, "%s N=%d K=%d M=%d", sh.name, Ntot, K, m);
      printf("  %-28s %s %zu runs, outputs differing %zu%s\n", what, ok ? "ok  " : "FAIL", runs, diff,
             sh.norm ? (copies ? ", normed copies equal" : ", normed copies DIFFER") : "");
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (void* f : frees) cudaFree(f);
    cudaFree(dx), cudaFree(dw), cudaFree(xq), cudaFree(xs), cudaFree(y1), cudaFree(y2), cudaFree(q1), cudaFree(s1),
        cudaFree(q2), cudaFree(s2);
  }
}

// The persistent bf16 GEMV against k_gemv16 with the same wk, bit for bit: the router gate (384 x 5120)
// with its fused norm (fp32 logits and CTA 0's act_quant of the normed input) and without.
static void test_gemv16p() {
  Npy nw = L("norm_w"), nx = L("norm_x"), gw = L("gate_w");
  const int M8 = nx.shape[0], E = gw.shape[0], K = gw.shape[1];
  printf("persistent gemv_bf16 (== k_gemv16, same wk)\n");
  uint8_t *dgn = dev(gw), *dgt = dev_alloc<uint8_t>(gw.data.size());
  dsk::tile_fp8(dgn, dgt, E, 2 * K, 0);
  __nv_bfloat16 *dx = dev<__nv_bfloat16>(nx), *dw = dev<__nv_bfloat16>(nw);
  auto* y = dev_alloc<__nv_bfloat16>((size_t)M8 * K);
  dsk::rmsnorm(dx, dw, M8, K, 1e-20f, y, nullptr, nullptr, 0);
  auto *q1 = dev_alloc<uint8_t>((size_t)M8 * K), *s1 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
  auto *q2 = dev_alloc<uint8_t>((size_t)M8 * K), *s2 = dev_alloc<uint8_t>((size_t)M8 * K / 32);
  float *l1 = dev_alloc<float>((size_t)M8 * E), *l2 = dev_alloc<float>((size_t)M8 * E);
  for (bool norm : {true, false})
    for (int m : {8, 6, 3, 1})
      for (int wk : {8, 16}) {
        const dsk::GemvCfg ref{1, 1, wk};
        if (norm) dsk::gemv_bf16_norm(dx, dw, 1e-20f, m, dgt, E, K, l1, nullptr, ref, 0, q1, s1);
        else dsk::gemv_bf16(y, m, dgt, E, K, l1, nullptr, ref, false, 0);
        const auto a = host(l1, (size_t)m * E);
        size_t diff = 0, runs = 0;
        bool copies = true;
        for (int ring : {0, 4, 8, 12, 16})
          for (int ctas : {0, 1, 5, 48, 96}) {
            if (ring && ctas != 0 && ctas != 5) continue;
            const size_t smem = (size_t)wk * ring * 512 + (size_t)std::max(2 * wk * 64, 264) * 4 + (norm ? (size_t)m * (K + 32) * 2 : 0);
            if (smem > 99 * 1024) continue;
            dsk::GemvCfg cfg = ref;
            cfg.ring = ring, cfg.ctas = ctas;
            CUDA_CHECK(cudaMemset(l2, 0xFF, (size_t)M8 * E * 4));
            if (norm) dsk::gemv_bf16_norm(dx, dw, 1e-20f, m, dgt, E, K, l2, nullptr, cfg, 0, q2, s2);
            else dsk::gemv_bf16(y, m, dgt, E, K, l2, nullptr, cfg, false, 0);
            ++runs;
            const auto b = host(l2, (size_t)m * E);
            for (size_t j = 0; j < a.size(); ++j) diff += memcmp(&a[j], &b[j], 4) != 0;
            if (norm)
              copies = copies && host(q1, (size_t)m * K) == host(q2, (size_t)m * K) &&
                       host(s1, (size_t)m * K / 32) == host(s2, (size_t)m * K / 32);
          }
        const bool ok = diff == 0 && copies;
        g_fail += !ok;
        char what[96];
        snprintf(what, sizeof what, "gate%s M=%d wk=%d", norm ? " (norm)" : "", m, wk);
        printf("  %-28s %s %zu runs, logits differing %zu%s\n", what, ok ? "ok  " : "FAIL", runs, diff,
               norm ? (copies ? ", act_quant copies equal" : ", act_quant copies DIFFER") : "");
      }
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(dgn), cudaFree(dgt), cudaFree(dx), cudaFree(dw), cudaFree(y), cudaFree(q1), cudaFree(s1), cudaFree(q2),
      cudaFree(s2), cudaFree(l1), cudaFree(l2);
}

// The wide steps' router with the expert re-route's setting read when it runs (dsk::router_topk_oea, dsk::oea_dev): one captured graph
// gives router_topk's picks with it off (the same bits), the re-routed picks after oea_set(true) for a step of two sessions (a control:
// they must differ), router_topk's again after oea_set(false); a step of one session's rows keeps router_topk's picks with it on (exact:
// one session is never re-routed). Random logits, 384 experts, 17 / 32 / 64 rows. The wrong-rule build (-DPICO_OLD_RULES) fails the
// "must differ" lines.
static void test_oea_router() {
  constexpr int E = 384, MX = 64;
  printf("the expert re-route switched inside a captured graph: router_topk_oea against router_topk\n");
  std::vector<float> hl((size_t)MX * E), hb(E);
  uint32_t r = 777;
  auto rnd = [&]() { r = r * 1664525u + 1013904223u; return (float)(r >> 8) / (float)(1u << 24); };
  for (auto& v : hl) v = 6.f * rnd() - 3.f;
  for (auto& v : hb) v = 0.2f * rnd() - 0.1f;
  float *dl = dev_alloc<float>(hl.size()), *db = dev_alloc<float>(E), *dw0 = dev_alloc<float>(MX * 6), *dw1 = dev_alloc<float>(MX * 6);
  int *di0 = dev_alloc<int>(MX * 6), *di1 = dev_alloc<int>(MX * 6), *dsess = dev_alloc<int>(MX), *drows = dev_alloc<int>(1);
  CUDA_CHECK(cudaMemcpy(dl, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  dsk::oea_init();
  dsk::oea_set(false);
  for (const int M : {17, 32, 64})
    for (const int sessions : {2, 1}) {
      std::vector<int> hs(MX);
      for (int i = 0; i < MX; ++i) hs[i] = sessions == 1 || i < M / 2 ? 7 : 8;
      CUDA_CHECK(cudaMemcpy(dsess, hs.data(), MX * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(drows, &M, 4, cudaMemcpyHostToDevice));
      dsk::router_topk(dl, db, M, E, di0, dw0, 1.5f, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      const auto plain = std::make_pair(host(di0, M * 6), host(dw0, M * 6));
      cudaGraph_t g;
      cudaGraphExec_t ge;
      CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
      dsk::router_topk_oea(dl, db, M, E, di1, dw1, 1.5f, s, dsess, drows);
      CUDA_CHECK(cudaStreamEndCapture(s, &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
      auto replay = [&]() {
        CUDA_CHECK(cudaMemset(di1, 0xFF, M * 6 * 4));
        CUDA_CHECK(cudaGraphLaunch(ge, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        return std::make_pair(host(di1, M * 6), host(dw1, M * 6));
      };
      const auto off1 = replay();
      dsk::oea_set(true);
      const auto on = replay();
      dsk::oea_set(false);
      const auto off2 = replay();
      const bool ok_off = off1 == plain && off2 == plain;
      const bool ok_on = sessions == 2 ? on.first != plain.first : on == plain;
      g_fail += !ok_off + !ok_on;
      char what[96];
      snprintf(what, sizeof what, "router M=%d, %d session%s", M, sessions, sessions == 1 ? "" : "s");
      printf("  %-40s %s off (twice): %s; on: %s\n", what, ok_off && ok_on ? "ok  " : "FAIL",
             ok_off ? "router_topk's picks and weights" : "DIFFER from router_topk",
             sessions == 2 ? (on.first != plain.first ? "re-routed (differs, as it must)" : "EQUAL to router_topk (must differ)")
                           : (on == plain ? "router_topk's (one session: never re-routed)" : "DIFFERS (one session must not be re-routed)"));
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(g));
    }
  CUDA_CHECK(cudaStreamDestroy(s));
  cudaFree(dl), cudaFree(db), cudaFree(dw0), cudaFree(dw1), cudaFree(di0), cudaFree(di1), cudaFree(dsess), cudaFree(drows);
}

static void test_router() {
  Npy w = L("gate_w"), b = L("gate_b"), x = L("gate_x"), lg = L("gate_logits"), ix = L("gate_idx"), wt = L("gate_wts");
  const int E = w.shape[0], K = w.shape[1], M8 = x.shape[0];
  printf("router: gate [%d x %d] fp32 logits, sqrt(softplus), top-6\n", E, K);
  uint8_t *dw = dev(w), *dwt = dev_alloc<uint8_t>(w.data.size());
  dsk::tile_fp8(dw, dwt, E, 2 * K, 0);
  auto* dx = dev<__nv_bfloat16>(x);
  float* db = dev<float>(b);
  float* dl = dev_alloc<float>((size_t)M8 * E);
  float* dlr = dev<float>(lg);
  int* di = dev_alloc<int>(M8 * 6);
  float* dwts = dev_alloc<float>(M8 * 6);
  for (int cc = 0; cc < 2; ++cc) {
    dsk::GemvCfg cfg{1, 1, 16};
    dsk::gemv_bf16(dx, M8, dwt, E, K, dl, nullptr, cfg, cc, 0);
    auto hl = host(dl, (size_t)M8 * E);
    check_f32(cc ? "logits cuda-core" : "logits mma", hl.data(), lg.as<float>(), M8, E, 2e-6);
  }
  for (int src = 0; src < 2; ++src) {  // selection from our logits, then from the reference's
    dsk::router_topk(src ? dlr : dl, db, M8, E, di, dwts, 1.5f, 0);
    auto hi = host(di, M8 * 6);
    auto hw = host(dwts, M8 * 6);
    size_t bad_i = 0, exact_w = 0;
    double max_w = 0;
    for (int i = 0; i < M8 * 6; ++i) {
      bad_i += hi[i] != ix.as<int>()[i];
      exact_w += hw[i] == wt.as<float>()[i];
      max_w = fmax(max_w, fabs((double)hw[i] - wt.as<float>()[i]));
    }
    bool ok = bad_i == 0 && max_w < 1e-6;
    g_fail += !ok;
    printf("  %-28s %s ids off %zu / %d, weights exact %zu / %d, max|d| %.3g\n",
           src ? "top-6 from reference logits" : "top-6 from our logits", ok ? "ok  " : "FAIL", bad_i, M8 * 6, exact_w,
           M8 * 6, max_w);
  }
  cudaFree(dw), cudaFree(dwt), cudaFree(dx), cudaFree(db), cudaFree(dl), cudaFree(dlr), cudaFree(di), cudaFree(dwts);
}

// ---- prefill GEMMs (prefill.cu) against gen_ref_prefill.py's 256-row references; row prefixes
// of 200, 129 and 1 exercise partial tiles.
static const uint8_t* tiled_fp8(const Npy& w, int N, int K) {
  uint8_t *dw = dev(w), *t = dev_alloc<uint8_t>(w.data.size());
  dsk::tile_fp8(dw, t, N, K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(dw);
  return t;
}

struct QAct {
  uint8_t *q, *s;
};
static QAct quantised(const Npy& x) {
  const int M = x.shape[0], K = x.shape[1];
  auto* dx = dev<__nv_bfloat16>(x);
  QAct a{dev_alloc<uint8_t>((size_t)M * K), dev_alloc<uint8_t>((size_t)M * K / 32)};
  dsk::act_quant(dx, M, K, a.q, a.s, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(dx);
  return a;
}

static void test_prefill_fp8() {
  printf("prefill gemm_fp8_p (128x128 / 128x64 tiles, mxf8f6f4 MMA)\n");
  const int ms[] = {256, 200, 129, 1};
  for (const char* name : {"wq_b", "wo_b", "sh_w2", "ix_wq_b"}) {
    Npy w = L(std::string(name) + "_w"), s = L(std::string(name) + "_s");
    Npy x = L(std::string("p_") + name + "_x"), y = L(std::string("p_") + name + "_y");
    const int N = w.shape[0], K = w.shape[1];
    const uint8_t *dw = tiled_fp8(w, N, K), *ds = dev(s);
    QAct a = quantised(x);
    auto* dy = dev_alloc<__nv_bfloat16>((size_t)x.shape[0] * N);
    for (int m : ms)
      for (int v = 0; v < (std::string(name) == "wo_b" ? 6 : 1); ++v) {  // wo_b: every tile variant
        dsk::PrefillTuning tn;
        tn.fp8 = v;
        dsk::prefill_tuning(tn);
        dsk::Fp8Seg seg{dw, ds, dy, N};
        dsk::gemm_fp8_p(a.q, a.s, m, &seg, 1, K, 0);
        dsk::prefill_tuning(dsk::PrefillTuning{});
        auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)m * N);
        char what[64];
        snprintf(what, sizeof what, "%s [%dx%d] M=%d v%d", name, N, K, m, v);
        check_bf16(what, hy.data(), y.as<uint16_t>(), m, N, N);
      }
    cudaFree((void*)dw), cudaFree((void*)ds), cudaFree(a.q), cudaFree(a.s), cudaFree(dy);
  }
  {  // wq_a + wkv: one launch, two segments sharing the input (N = 320 + 128: 64-wide tiles)
    Npy wa = L("wq_a_w"), sa = L("wq_a_s"), wk = L("wkv_w"), sk = L("wkv_s");
    Npy x = L("p_wq_a_x"), ya = L("p_wq_a_y"), yk = L("p_wkv_y");
    const int Na = wa.shape[0], Nk = wk.shape[0], K = wa.shape[1];
    const uint8_t *dwa = tiled_fp8(wa, Na, K), *dsa = dev(sa), *dwk = tiled_fp8(wk, Nk, K), *dsk_ = dev(sk);
    QAct a = quantised(x);
    auto *dya = dev_alloc<__nv_bfloat16>((size_t)x.shape[0] * Na), *dyk = dev_alloc<__nv_bfloat16>((size_t)x.shape[0] * Nk);
    for (int m : ms) {
      dsk::Fp8Seg segs[2] = {{dwa, dsa, dya, Na}, {dwk, dsk_, dyk, Nk}};
      dsk::gemm_fp8_p(a.q, a.s, m, segs, 2, K, 0);
      auto ha = host(reinterpret_cast<uint16_t*>(dya), (size_t)m * Na);
      auto hk = host(reinterpret_cast<uint16_t*>(dyk), (size_t)m * Nk);
      char what[64];
      snprintf(what, sizeof what, "wq_a (+wkv) M=%d", m);
      check_bf16(what, ha.data(), ya.as<uint16_t>(), m, Na, Na);
      snprintf(what, sizeof what, "wkv (+wq_a) M=%d", m);
      check_bf16(what, hk.data(), yk.as<uint16_t>(), m, Nk, Nk);
    }
    cudaFree((void*)dwa), cudaFree((void*)dsa), cudaFree((void*)dwk), cudaFree((void*)dsk_), cudaFree(a.q);
    cudaFree(a.s), cudaFree(dya), cudaFree(dyk);
  }
  {  // shared expert: w1/w3 + SwiGLU + act_quant, then w2 on the reference's quantised h
    Npy w1 = L("moe_shw1"), s1 = L("moe_shs1"), w3 = L("moe_shw3"), s3 = L("moe_shs3"), w2 = L("moe_shw2"), s2 = L("moe_shs2");
    Npy x = L("p_sh_x"), hq = L("p_sh_hq"), hs = L("p_sh_hs"), y = L("p_sh_y");
    const int I = w1.shape[0], D = w1.shape[1], M = x.shape[0];
    const uint8_t *dw1 = tiled_fp8(w1, I, D), *dw3 = tiled_fp8(w3, I, D), *dw2 = tiled_fp8(w2, D, I);
    const uint8_t *ds1 = dev(s1), *ds3 = dev(s3), *ds2 = dev(s2);
    QAct a = quantised(x);
    auto *dq = dev_alloc<uint8_t>((size_t)M * I), *dqs = dev_alloc<uint8_t>((size_t)M * I / 32);
    for (int m : ms) {
      dsk::gemm_fp8_swiglu_p(a.q, a.s, m, dw1, ds1, dw3, ds3, I, D, dq, dqs, 0);
      auto gq = host(dq, (size_t)m * I), gs = host(dqs, (size_t)m * I / 32);
      size_t exact_q = 0, exact_s = 0, far = 0;
      for (int r = 0; r < m; ++r) {
        double rowmax = 0;
        std::vector<double> ge(I), re(I);
        for (int c = 0; c < I; ++c) {
          const size_t i = (size_t)r * I + c, j = (size_t)r * (I / 32) + c / 32;
          ge[c] = e4m3_val(gq[i]) * ldexp(1, gs[j] - 127);
          re[c] = e4m3_val(hq.as<uint8_t>()[i]) * ldexp(1, hs.as<uint8_t>()[j] - 127);
          rowmax = fmax(rowmax, fabs(re[c]));
          exact_q += gq[i] == hq.as<uint8_t>()[i];
        }
        for (int c = 0; c < I; ++c) far += fabs(ge[c] - re[c]) > rowmax / 64;
        for (int c = 0; c < I / 32; ++c) exact_s += gs[(size_t)r * (I / 32) + c] == hs.as<uint8_t>()[(size_t)r * (I / 32) + c];
      }
      const bool ok = far == 0 && exact_q >= 0.99 * m * I;
      g_fail += !ok;
      char what[64];
      snprintf(what, sizeof what, "shared w1/w3 SwiGLU M=%d", m);
      printf("  %-28s %s h exact %6.2f%%, scales exact %6.2f%%, far %zu\n", what, ok ? "ok  " : "FAIL",
             100.0 * exact_q / ((size_t)m * I), 100.0 * exact_s / ((size_t)m * I / 32), far);
    }
    uint8_t *rq = dev(hq), *rs = dev(hs);
    auto* dy = dev_alloc<__nv_bfloat16>((size_t)M * D);
    for (int m : {256, 1}) {
      dsk::Fp8Seg seg{dw2, ds2, dy, D};
      dsk::gemm_fp8_p(rq, rs, m, &seg, 1, I, 0);
      auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)m * D);
      char what[64];
      snprintf(what, sizeof what, "shared w2 (K=%d) M=%d", I, m);
      check_bf16(what, hy.data(), y.as<uint16_t>(), m, D, D);
    }
    for (auto p : {dw1, dw3, dw2, ds1, ds3, ds2}) cudaFree((void*)p);
    cudaFree(a.q), cudaFree(a.s), cudaFree(dq), cudaFree(dqs), cudaFree(rq), cudaFree(rs), cudaFree(dy);
  }
}

static void test_prefill_16() {
  printf("prefill gemm_woa_p / gemm_bf16_p (bf16 MMA)\n");
  {
    Npy w = L("woa_w"), sc = L("woa_s"), x = L("p_woa_x"), y = L("p_woa_y"), q = L("p_woa_q"), qs = L("p_woa_qs");
    const int N = w.shape[0], K = w.shape[1], M = x.shape[0], G = x.shape[1] / K;
    const uint8_t *dw = tiled_fp8(w, N, K), *ds = dev(sc);
    auto* dx = dev<__nv_bfloat16>(x);
    auto* dy = dev_alloc<__nv_bfloat16>((size_t)M * N);
    auto *dq = dev_alloc<uint8_t>((size_t)M * N), *dqs = dev_alloc<uint8_t>((size_t)M * N / 32);
    auto *dq2 = dev_alloc<uint8_t>((size_t)M * N), *dqs2 = dev_alloc<uint8_t>((size_t)M * N / 32);
    for (int m : {256, 200, 129, 1, -256, -200, -1})
     for (int v = m < 0 ? 1 : 0; v < (m < 0 ? 3 : 1); ++v) {  // M < 0: the other tile shapes at |M|
      dsk::PrefillTuning tn;
      tn.w16 = m < 0 ? v : 0;
      dsk::prefill_tuning(tn);
      if (m < 0) m = -m;
      dsk::gemm_woa_p(dx, m, dw, ds, N, K, N / G, dy, dq, dqs, 0);
      dsk::prefill_tuning(dsk::PrefillTuning{});
      auto hy = host(reinterpret_cast<uint16_t*>(dy), (size_t)m * N);
      char what[64];
      snprintf(what, sizeof what, "wo_a [%dx%d]x%d M=%d tiles %d", N / G, K, G, m, tn.w16);
      check_bf16(what, hy.data(), y.as<uint16_t>(), m, N, N);
      dsk::act_quant(dy, m, N, dq2, dqs2, 0);
      const bool ok = host(dq, (size_t)m * N) == host(dq2, (size_t)m * N) &&
                      host(dqs, (size_t)m * N / 32) == host(dqs2, (size_t)m * N / 32);
      g_fail += !ok;
      auto gq = host(dq, (size_t)m * N);
      size_t exact = 0;
      for (size_t i = 0; i < gq.size(); ++i) exact += gq[i] == q.as<uint8_t>()[i];
      printf("  %-28s %s (vs reference's quantised: %.2f%% exact)\n", "  fused quant == act_quant(y)", ok ? "ok  " : "FAIL",
             100.0 * exact / gq.size());
      if (tn.w16) m = -m;
    }
    cudaFree((void*)dw), cudaFree((void*)ds), cudaFree(dx), cudaFree(dy), cudaFree(dq), cudaFree(dqs), cudaFree(dq2);
    cudaFree(dqs2);
    (void)qs;
  }
  {
    Npy w = L("gate_w"), x = L("p_gate_x"), lg = L("p_gate_logits");
    const int E = w.shape[0], K = w.shape[1], M = x.shape[0];
    const uint8_t* dw = tiled_fp8(w, E, 2 * K);
    auto* dx = dev<__nv_bfloat16>(x);
    float* dl = dev_alloc<float>((size_t)M * E);
    for (int N : {384, 96, 64})
      for (int m : {256, 200, 1}) {
        dsk::gemm_bf16_p(dx, m, dw, N, K, dl, 0);
        auto hl = host(dl, (size_t)m * N);
        std::vector<float> ex((size_t)m * N);
        for (int r = 0; r < m; ++r)
          for (int c = 0; c < N; ++c) ex[(size_t)r * N + c] = lg.as<float>()[(size_t)r * E + c];
        char what[64];
        snprintf(what, sizeof what, "gate N=%d M=%d", N, m);
        check_f32(what, hl.data(), ex.data(), m, N, 2e-6);
        if (N == 384 && m == 256) {  // both against fp64 dot products, rows 0..15
          double e_ours = 0, e_ref = 0;
          for (int r = 0; r < 16; ++r) {
            std::vector<double> exd(N);
            double scale = 0;
            for (int n = 0; n < N; ++n) {
              double acc = 0;
              for (int k = 0; k < K; ++k)
                acc += (double)bf2f(x.as<uint16_t>()[(size_t)r * K + k]) * bf2f(w.as<uint16_t>()[(size_t)n * K + k]);
              exd[n] = acc, scale = fmax(scale, fabs(acc));
            }
            for (int n = 0; n < N; ++n) {
              e_ours = fmax(e_ours, fabs(hl[(size_t)r * N + n] - exd[n]) / scale);
              e_ref = fmax(e_ref, fabs(lg.as<float>()[(size_t)r * E + n] - exd[n]) / scale);
            }
          }
          printf("    vs fp64: max err/rowmax ours %.3g, torch's %.3g\n", e_ours, e_ref);
        }
      }
    cudaFree((void*)dw), cudaFree(dx), cudaFree(dl);
  }
}

// DSGB10_PF_TUNE: the text is read as written (items, defaults, the cap on hc) and a wrong item stops the start
static void test_pf_tune_env() {
  printf("DSGB10_PF_TUNE\n");
  auto child = [](const char* text, std::string* err) {  // a start that must die, in a child: exit status and its stderr
    int pp[2];
    if (pipe(pp)) return -1;
    const pid_t pid = fork();
    if (pid == 0) {
      dup2(pp[1], 2), close(pp[0]), close(pp[1]);
      setenv("DSGB10_PF_TUNE", text, 1);
      dsk::prefill_tune_env(0);
      _exit(0);
    }
    close(pp[1]);
    char buf[512];
    ssize_t n;
    while ((n = read(pp[0], buf, sizeof buf)) > 0) err->append(buf, (size_t)n);
    close(pp[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  };
  auto here = [](const char* text, std::string* err) {  // a start that must succeed (it allocates: not after a fork)
    fflush(stderr);
    FILE* f = tmpfile();
    const int keep = dup(2);
    dup2(fileno(f), 2);
    setenv("DSGB10_PF_TUNE", text, 1);
    dsk::prefill_tune_env(0);
    fflush(stderr);
    dup2(keep, 2), close(keep);
    char buf[512];
    rewind(f);
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) err->append(buf, n);
    fclose(f);
    dsk::prefill_tuning(dsk::PrefillTuning{});
    dsk::hc_boundary_split(0);
    return 0;
  };
  auto expect = [&](const char* text, bool dies, const char* line) {
    std::string err;
    const int rc = dies ? child(text, &err) : here(text, &err);
    const bool ok = (rc != 0) == dies && err.find(line) != std::string::npos;
    g_fail += !ok;
    printf("  %-28s %s\n", text, ok ? "ok  " : "FAIL");
    if (!ok) printf("    exit %d, stderr: %s\n", rc, err.c_str());
  };
  expect("hc,small,down", false, "prefill tuning hc 344 gate 256 sh 256 down 4096");
  expect("hc=128,gate=64,sh=32,down=2048", false, "prefill tuning hc 128 gate 64 sh 32 down 2048");
  expect("small=100", false, "prefill tuning hc 0 gate 100 sh 100 down 0");
  expect("bogus", true, "DSGB10_PF_TUNE: unknown item 'bogus' (hc, gate, sh, small, down)");
  expect("hc=513", true, "DSGB10_PF_TUNE: hc=513 (at most 512 rows a rank)");
}

static void test_prefill_moe() {
  Npy x = L("p_moe_x"), sel = L("p_moe_sel"), rw = L("p_moe_rw"), yr = L("p_moe_y_routed"), ysh = L("p_moe_y_shared");
  Npy w1 = L("moe_w1"), s1 = L("moe_s1"), w3 = L("moe_w3"), s3 = L("moe_s3"), w2 = L("moe_w2"), s2 = L("moe_s2");
  Npy shw1 = L("moe_shw1"), shs1 = L("moe_shs1"), shw3 = L("moe_shw3"), shs3 = L("moe_shs3");
  Npy shw2 = L("moe_shw2"), shs2 = L("moe_shs2");
  const int E = w1.shape[0], I = w1.shape[1], D = x.shape[1], M = x.shape[0];
  std::vector<int> cnt(E);
  for (size_t i = 0; i < sel.count(); ++i) ++cnt[sel.as<int>()[i]];
  printf("prefill moe_prefill: %d routed experts, %d rows, picks per expert:", E, M);
  for (int c : cnt) printf(" %d", c);
  printf("\n");
  auto tile4 = [&](const Npy& w, const Npy& s, int N, int K, const uint8_t*& wt, const uint8_t*& st) {
    uint8_t *dw = dev(w), *ds = dev(s), *t = dev_alloc<uint8_t>(w.data.size()), *ts = dev_alloc<uint8_t>(s.data.size());
    dsk::tile_fp4(dw, ds, t, ts, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw), cudaFree(ds);
    wt = t, st = ts;
  };
  dsk::MoeWeights mw{};
  tile4(w1, s1, E * I, D, mw.w1, mw.s1);
  tile4(w3, s3, E * I, D, mw.w3, mw.s3);
  tile4(w2, s2, E * D, I, mw.w2, mw.s2);
  mw.sh_w1 = tiled_fp8(shw1, I, D), mw.sh_s1 = dev(shs1);
  mw.sh_w3 = tiled_fp8(shw3, I, D), mw.sh_s3 = dev(shs3);
  mw.sh_w2 = tiled_fp8(shw2, D, I), mw.sh_s2 = dev(shs2);
  QAct a = quantised(x);
  int* didx = dev<int>(sel);
  float* dwts = dev<float>(rw);
  uint8_t* ws = dev_alloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, E));
  float *dy = dev_alloc<float>((size_t)M * D), *dy2 = dev_alloc<float>((size_t)M * D);
  std::vector<float> yexp((size_t)M * D);
  for (size_t i = 0; i < yexp.size(); ++i) yexp[i] = yr.as<float>()[i] + ysh.as<float>()[i];
  for (int m : {256, 200, 129, 1}) {
    CUDA_CHECK(cudaMemset(dy, 0xFF, (size_t)M * D * 4));
    dsk::moe_prefill(a.q, a.s, m, didx, dwts, E, mw, ws, dy, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto hy = host(dy, (size_t)m * D);
    char what[64];
    snprintf(what, sizeof what, "moe_prefill M=%d", m);
    check_f32_rows(what, hy.data(), yexp.data(), m, D, 1.0 / 64);
  }
  {  // run-to-run: the bucket order varies (atomics), the result must not
    dsk::moe_prefill(a.q, a.s, M, didx, dwts, E, mw, ws, dy, 0);
    dsk::moe_prefill(a.q, a.s, M, didx, dwts, E, mw, ws, dy2, 0);
    const bool ok = host(dy, (size_t)M * D) == host(dy2, (size_t)M * D);
    g_fail += !ok;
    printf("  %-28s %s\n", "deterministic", ok ? "ok  " : "FAIL");
    dsk::PrefillTuning t;  // the combine fused into the down kernel or separate, L2 hints: the same bits
    t.down = 1, t.l2 = 0, t.dgrp = 0;
    dsk::prefill_tuning(t);
    dsk::moe_prefill(a.q, a.s, M, didx, dwts, E, mw, ws, dy, 0);
    const auto ref = host(dy, (size_t)M * D);
    for (int v = 0; v < 3; ++v) {
      t.down = v == 1 ? 1 : 2, t.l2 = v == 0 ? 0 : 7;
      dsk::prefill_tuning(t);
      dsk::moe_prefill(a.q, a.s, M, didx, dwts, E, mw, ws, dy2, 0);
      const bool ok2 = ref == host(dy2, (size_t)M * D);
      g_fail += !ok2;
      const char* nm[] = {"fused combine == separate", "L2 hints, separate: same", "L2 hints, fused: same"};
      printf("  %-28s %s\n", nm[v], ok2 ? "ok  " : "FAIL");
    }
    // variants that only change the schedule, each from a workspace and output of 0xFF bytes (so that
    // no tile or row group can be missed unnoticed), the combine separate (1) or fused (2)
    auto variant = [&](const char* what, dsk::PrefillTuning v) {
      dsk::prefill_tuning(v);
      CUDA_CHECK(cudaMemset(ws, 0xFF, dsk::moe_prefill_workspace_bytes(M, E)));
      CUDA_CHECK(cudaMemset(dy2, 0xFF, (size_t)M * D * 4));
      dsk::moe_prefill(a.q, a.s, M, didx, dwts, E, mw, ws, dy2, 0);
      const bool ok2 = ref == host(dy2, (size_t)M * D);
      g_fail += !ok2;
      printf("  %-28s %s\n", what, ok2 ? "ok  " : "FAIL");
    };
    char what[64];
    for (int fz : {1, 2}) {
      dsk::PrefillTuning v;
      v.down = fz;
      const char* comb = fz == 2 ? ", fused" : "";
      {  // DSGB10_PF_TUNE down: dgrp 10 and tile order 1 from down_m rows, set by the threshold alone
        dsk::PrefillTuning t2 = v;
        t2.down_m = 1;
        snprintf(what, sizeof what, "PF_TUNE down_m 1%s: same", comb);
        variant(what, t2);
        t2.down_m = M + 1;  // above this chunk: the default tiles
        snprintf(what, sizeof what, "PF_TUNE down_m %d%s: same", M + 1, comb);
        variant(what, t2);
      }
      for (int G : {1, 3, 10, 40})  // the down kernel a CTA per (tile, G column blocks)
        for (int ring : {3, 9}) {
          v.l2 = G == 3 ? 0 : 7, v.dgrp = G, v.dring = ring;
          snprintf(what, sizeof what, "down by %d blocks, ring %d%s: same", G, ring, comb);
          variant(what, v);
        }
      v.l2 = 7, v.dgrp = 0, v.dring = 3;
      for (int u : {1, 3}) {  // the up kernel's L2 prefetch
        v.upf = u;
        snprintf(what, sizeof what, "up prefetch %d ahead%s: same", u, comb);
        variant(what, v);
      }
      v.upf = 0;
      for (int k : {1, 2, 5}) {  // the tile order, also with the down kernel by 4 blocks
        v.tord = k, v.dgrp = k == 2 ? 4 : 0;
        snprintf(what, sizeof what, "tiles 1:%d%s%s: same", k, k == 2 ? ", down by 4" : "", comb);
        variant(what, v);
      }
    }
    dsk::prefill_tuning(dsk::PrefillTuning{});
  }
  {  // the decode kernel on the same picks, 8 rows at a time: same numerics, so (nearly) equal
    uint8_t* wsd = dev_alloc<uint8_t>(dsk::moe_workspace_bytes());
    for (int r = 0; r < M; r += 8)
      dsk::moe(a.q + (size_t)r * D, a.s + (size_t)r * D / 32, 8, didx + r * 6, dwts + r * 6, mw, wsd,
               dy2 + (size_t)r * D, dsk::MoeCfg{}, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto hy = host(dy, (size_t)M * D), hd = host(dy2, (size_t)M * D);
    check_f32_rows("vs decode moe(), 8-row steps", hy.data(), hd.data(), M, D, 1.0 / 64);
    cudaFree(wsd);
  }
  for (auto p : {mw.w1, mw.s1, mw.w3, mw.s3, mw.w2, mw.s2, mw.sh_w1, mw.sh_s1, mw.sh_w3, mw.sh_s3, mw.sh_w2, mw.sh_s2})
    cudaFree((void*)p);
  cudaFree(a.q), cudaFree(a.s), cudaFree(didx), cudaFree(dwts), cudaFree(ws), cudaFree(dy), cudaFree(dy2);
}

// ---- 9..16 rows (docs/batching.md, B4: the _r16 kernels, rows 8..15 in the MMAs' upper half). The
// 16-row inputs are the 8 reference rows and then the same rows reversed (row r >= 8 is row 15 - r). At
// 9, 12 and 16 rows every output row must equal, bit for bit, that input row's output from an 8-row call
// (which the tests above hold to the reference), and the fused paths their unfused sequences.
static int src8(int r) { return r < 8 ? r : 15 - r; }
template <class T>
static T* dev_rows16(const T* h8, size_t cols) {  // [16][cols] on the device from 8 host rows
  std::vector<T> v(16 * cols);
  for (int r = 0; r < 16; ++r) memcpy(&v[r * cols], h8 + src8(r) * cols, cols * sizeof(T));
  T* d = dev_alloc<T>(v.size());
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
// elements of rows [0, m) of d [m][cols] whose bits differ from row src8(r) of h8 [8][cols]
template <class T>
static size_t diff8(const T* d, const std::vector<T>& h8, int m, size_t cols) {
  auto h = host(d, (size_t)m * cols);
  size_t n = 0;
  for (int r = 0; r < m; ++r)
    for (size_t c = 0; c < cols; ++c) n += memcmp(&h[r * cols + c], &h8[src8(r) * cols + c], sizeof(T)) != 0;
  return n;
}
template <class T>
static size_t diffd(const T* a, const T* b, size_t n) {  // device arrays, bitwise
  auto ha = host(a, n), hb = host(b, n);
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) d += memcmp(&ha[i], &hb[i], sizeof(T)) != 0;
  return d;
}
static void verdict(const char* what, size_t d8, long dref = -1) {  // dref < 0: no unfused counterpart
  const bool ok = d8 == 0 && dref <= 0;
  g_fail += !ok;
  if (dref < 0) printf("  %-40s %s %zu differ from the 8-row calls\n", what, ok ? "ok  " : "FAIL", d8);
  else printf("  %-40s %s %zu differ from the 8-row calls, %ld from the unfused path\n", what, ok ? "ok  " : "FAIL", d8, dref);
}

static void test_rows16_gemv() {
  printf("9..16 rows: GEMVs (rows 8..15 = rows 7..0) against 8-row calls and unfused paths\n");
  for (const std::string name : {"wq_a", "wo_b"}) {  // FP8, plain and tiled
    Npy w = L(name + "_w"), s = L(name + "_s"), x = L(name + "_x");
    const int N = w.shape[0], K = w.shape[1];
    if (x.shape[0] != 8) {
      printf("  %s: %d reference rows, expected 8\n", name.c_str(), (int)x.shape[0]);
      ++g_fail;
      continue;
    }
    uint8_t *dw = dev(w), *ds = dev(s), *dwt = dev_alloc<uint8_t>((size_t)N * K);
    dsk::tile_fp8(dw, dwt, N, K, 0);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(dev_rows16(x.as<uint16_t>(), K));
    uint8_t *dq = dev_alloc<uint8_t>((size_t)16 * K), *dqs = dev_alloc<uint8_t>((size_t)16 * K / 32);
    dsk::act_quant(dx, 16, K, dq, dqs, 0);
    auto* dy = dev_alloc<uint16_t>((size_t)16 * N);
    for (int tiled = 0; tiled < 2; ++tiled)
      for (dsk::GemvCfg cfg : {dsk::GemvCfg{1, 1, 16}, dsk::GemvCfg{2, 1, 8}, dsk::GemvCfg{1, 2, 8}}) {
        cfg.tiled = tiled;
        const uint8_t* W = tiled ? dwt : dw;
        dsk::gemv_fp8(dq, dqs, 8, W, ds, N, K, reinterpret_cast<__nv_bfloat16*>(dy), cfg, 0);
        const auto y8 = host(dy, (size_t)8 * N);
        for (int m : {9, 12, 16}) {
          CUDA_CHECK(cudaMemset(dy, 0xFF, (size_t)16 * N * 2));
          dsk::gemv_fp8(dq, dqs, m, W, ds, N, K, reinterpret_cast<__nv_bfloat16*>(dy), cfg, 0);
          char what[96];
          snprintf(what, sizeof what, "fp8 %s%s M=%d mt=%d wn=%d wk=%d", name.c_str(), tiled ? " tiled" : "", m, cfg.mt,
                   cfg.wn, cfg.wk);
          verdict(what, diff8(dy, y8, m, N));
        }
      }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw), cudaFree(ds), cudaFree(dwt), cudaFree(dx), cudaFree(dq), cudaFree(dqs), cudaFree(dy);
  }

  Npy nw = L("norm_w"), nx = L("norm_x");
  struct Shape { int K; std::vector<std::string> mats; };
  for (const Shape& sh : {Shape{5120, {"wq_a", "wkv"}}, Shape{1280, {"wq_b"}}}) {  // gemv_fp8_norm
    const int K = sh.K, nseg = (int)sh.mats.size();
    std::vector<uint16_t> hx((size_t)8 * K);
    for (int m = 0; m < 8; ++m) memcpy(&hx[(size_t)m * K], nx.as<uint16_t>() + (size_t)m * 5120, K * 2);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(dev_rows16(hx.data(), K));
    auto* dnw = dev<__nv_bfloat16>(nw);
    dsk::Fp8Seg seg[2], seg2[2];
    std::vector<void*> frees;
    for (int i = 0; i < nseg; ++i) {
      Npy w = L(sh.mats[i] + "_w"), sc = L(sh.mats[i] + "_s");
      const int N = w.shape[0];
      uint8_t *dwn = dev(w), *dwt = dev_alloc<uint8_t>((size_t)N * K), *ds = dev(sc);
      dsk::tile_fp8(dwn, dwt, N, K, 0);
      seg[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)16 * N), N};
      seg2[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)16 * N), N};
      frees.insert(frees.end(), {dwn, dwt, ds, seg[i].y, seg2[i].y});
    }
    auto *y1 = dev_alloc<__nv_bfloat16>((size_t)16 * K), *y2 = dev_alloc<__nv_bfloat16>((size_t)16 * K);
    auto *q1 = dev_alloc<uint8_t>((size_t)16 * K), *s1 = dev_alloc<uint8_t>((size_t)16 * K / 32);
    auto *q2 = dev_alloc<uint8_t>((size_t)16 * K), *s2 = dev_alloc<uint8_t>((size_t)16 * K / 32);
    for (dsk::GemvCfg cfg : {dsk::GemvCfg{1, 1, 8}, dsk::GemvCfg{1, 1, 16}, dsk::GemvCfg{2, 1, 8}}) {
      cfg.tiled = true;
      dsk::gemv_fp8_norm(dx, dnw, 1e-20f, 8, seg2, nseg, K, cfg, 0, y2, q2, s2);
      std::vector<std::vector<__nv_bfloat16>> y8(nseg);
      for (int i = 0; i < nseg; ++i) y8[i] = host(seg2[i].y, (size_t)8 * seg2[i].N);
      const auto n8 = host(y2, (size_t)8 * K);
      const auto q8 = host(q2, (size_t)8 * K), s8 = host(s2, (size_t)8 * K / 32);
      for (int m : {9, 12, 16}) {
        dsk::rmsnorm(dx, dnw, m, K, 1e-20f, y1, q1, s1, 0);
        dsk::gemv_fp8_multi(q1, s1, m, seg, nseg, K, cfg, 0);
        CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)16 * K * 2));
        CUDA_CHECK(cudaMemset(q2, 0xFF, (size_t)16 * K));
        CUDA_CHECK(cudaMemset(s2, 0xFF, (size_t)16 * K / 32));
        for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(seg2[i].y, 0xFF, (size_t)16 * seg2[i].N * 2));
        dsk::gemv_fp8_norm(dx, dnw, 1e-20f, m, seg2, nseg, K, cfg, 0, y2, q2, s2);
        size_t d8 = diff8(y2, n8, m, K) + diff8(q2, q8, m, K) + diff8(s2, s8, m, K / 32), dref = 0;
        dref += diffd(y1, y2, (size_t)m * K) + diffd(q1, q2, (size_t)m * K) + diffd(s1, s2, (size_t)m * K / 32);
        for (int i = 0; i < nseg; ++i) {
          d8 += diff8(seg2[i].y, y8[i], m, seg2[i].N);
          dref += diffd(seg[i].y, seg2[i].y, (size_t)m * seg[i].N);
        }
        char what[96];
        snprintf(what, sizeof what, "fp8 norm K=%d M=%d mt=%d wk=%d", K, m, cfg.mt, cfg.wk);
        verdict(what, d8, (long)dref);
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (void* p : frees) cudaFree(p);
    cudaFree(dx), cudaFree(dnw), cudaFree(y1), cudaFree(y2), cudaFree(q1), cudaFree(s1), cudaFree(q2), cudaFree(s2);
  }

  {  // the head (bf16 weights, fp32 logits)
    Npy w = L("head_w"), x = L("head_x");
    const int N = w.shape[0], K = w.shape[1];
    uint8_t *dw = dev(w), *dwt = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, dwt, N, 2 * K, 0);
    cudaFree(dw);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(dev_rows16(x.as<uint16_t>(), K));
    float* dy = dev_alloc<float>((size_t)16 * N);
    for (int mt : {1, 2}) {
      dsk::GemvCfg cfg{mt, 1, 16};
      dsk::gemv_bf16(dx, 8, dwt, N, K, dy, nullptr, cfg, false, 0);
      const auto y8 = host(dy, (size_t)8 * N);
      for (int m : {9, 12, 16}) {
        CUDA_CHECK(cudaMemset(dy, 0xFF, (size_t)16 * N * 4));
        dsk::gemv_bf16(dx, m, dwt, N, K, dy, nullptr, cfg, false, 0);
        char what[96];
        snprintf(what, sizeof what, "head M=%d mt=%d", m, mt);
        verdict(what, diff8(dy, y8, m, N));
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dwt), cudaFree(dx), cudaFree(dy);
  }

  {  // the router gate with the norm fused (and CTA 0's act_quant for the MoE) == rmsnorm + gemv_bf16
    Npy gw = L("gate_w");
    const int E = gw.shape[0], K = gw.shape[1];
    uint8_t *dgn = dev(gw), *dgt = dev_alloc<uint8_t>(gw.data.size());
    dsk::tile_fp8(dgn, dgt, E, 2 * K, 0);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(dev_rows16(nx.as<uint16_t>(), K));
    auto* dnw = dev<__nv_bfloat16>(nw);
    auto* y1 = dev_alloc<__nv_bfloat16>((size_t)16 * K);
    auto *q1 = dev_alloc<uint8_t>((size_t)16 * K), *s1 = dev_alloc<uint8_t>((size_t)16 * K / 32);
    auto *q2 = dev_alloc<uint8_t>((size_t)16 * K), *s2 = dev_alloc<uint8_t>((size_t)16 * K / 32);
    float *l1 = dev_alloc<float>((size_t)16 * E), *l2 = dev_alloc<float>((size_t)16 * E);
    for (dsk::GemvCfg cfg : {dsk::GemvCfg{1, 1, 8}, dsk::GemvCfg{1, 1, 16}, dsk::GemvCfg{2, 1, 8}, dsk::GemvCfg{2, 1, 16}}) {
      dsk::gemv_bf16_norm(dx, dnw, 1e-20f, 8, dgt, E, K, l2, nullptr, cfg, 0, q2, s2);
      const auto l8 = host(l2, (size_t)8 * E);
      const auto q8 = host(q2, (size_t)8 * K), s8 = host(s2, (size_t)8 * K / 32);
      for (int m : {9, 12, 16}) {
        dsk::rmsnorm(dx, dnw, m, K, 1e-20f, y1, q1, s1, 0);
        dsk::gemv_bf16(y1, m, dgt, E, K, l1, nullptr, cfg, false, 0);
        CUDA_CHECK(cudaMemset(l2, 0xFF, (size_t)16 * E * 4));
        CUDA_CHECK(cudaMemset(q2, 0xFF, (size_t)16 * K));
        CUDA_CHECK(cudaMemset(s2, 0xFF, (size_t)16 * K / 32));
        dsk::gemv_bf16_norm(dx, dnw, 1e-20f, m, dgt, E, K, l2, nullptr, cfg, 0, q2, s2);
        const size_t d8 = diff8(l2, l8, m, E) + diff8(q2, q8, m, K) + diff8(s2, s8, m, K / 32);
        const size_t dref = diffd(l1, l2, (size_t)m * E) + diffd(q1, q2, (size_t)m * K) + diffd(s1, s2, (size_t)m * K / 32);
        char what[96];
        snprintf(what, sizeof what, "gate norm M=%d mt=%d wk=%d", m, cfg.mt, cfg.wk);
        verdict(what, d8, (long)dref);
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dgn), cudaFree(dgt), cudaFree(dx), cudaFree(dnw), cudaFree(y1), cudaFree(q1), cudaFree(s1), cudaFree(q2);
    cudaFree(s2), cudaFree(l1), cudaFree(l2);
  }

  {  // wo_a (FP8 widened to bf16, block-diagonal), its fused act_quant, and DSpark's FP8 head (one group)
    Npy w = L("woa_w"), sc = L("woa_s"), x = L("woa_x");
    const int N = w.shape[0], K = w.shape[1], G = x.shape[1] / K;
    uint8_t *dw = dev(w), *ds = dev(sc), *dwt = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, dwt, N, K, 0);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(dev_rows16(x.as<uint16_t>(), (size_t)G * K));
    auto* dy = dev_alloc<__nv_bfloat16>((size_t)16 * N);
    for (int mt : {1, 2}) {
      dsk::GemvCfg cfg{mt, 1, 16};
      dsk::gemv_woa(dx, 8, dwt, ds, N, K, N / G, dy, cfg, false, 0);
      const auto y8 = host(dy, (size_t)8 * N);
      for (int m : {9, 12, 16}) {
        CUDA_CHECK(cudaMemset(dy, 0xFF, (size_t)16 * N * 2));
        dsk::gemv_woa(dx, m, dwt, ds, N, K, N / G, dy, cfg, false, 0);
        char what[96];
        snprintf(what, sizeof what, "woa M=%d mt=%d", m, mt);
        verdict(what, diff8(dy, y8, m, N));
      }
    }
    auto *dq = dev_alloc<uint8_t>((size_t)16 * N), *dqs = dev_alloc<uint8_t>((size_t)16 * N / 32);
    auto *dq2 = dev_alloc<uint8_t>((size_t)16 * N), *dqs2 = dev_alloc<uint8_t>((size_t)16 * N / 32);
    for (dsk::GemvCfg cfg : {dsk::GemvCfg{1, 4, 4}, dsk::GemvCfg{2, 2, 4}}) {  // mt * wn = 4
      dsk::gemv_woa(dx, 8, dwt, ds, N, K, N / G, dy, cfg, false, 0, dq, dqs);
      const auto y8 = host(dy, (size_t)8 * N);
      const auto q8 = host(dq, (size_t)8 * N), s8 = host(dqs, (size_t)8 * N / 32);
      for (int m : {9, 12, 16}) {
        CUDA_CHECK(cudaMemset(dq, 0xFF, (size_t)16 * N));
        CUDA_CHECK(cudaMemset(dqs, 0xFF, (size_t)16 * N / 32));
        dsk::gemv_woa(dx, m, dwt, ds, N, K, N / G, dy, cfg, false, 0, dq, dqs);
        dsk::act_quant(dy, m, N, dq2, dqs2, 0);
        const size_t d8 = diff8(dy, y8, m, N) + diff8(dq, q8, m, N) + diff8(dqs, s8, m, N / 32);
        const size_t dref = diffd(dq, dq2, (size_t)m * N) + diffd(dqs, dqs2, (size_t)m * N / 32);
        char what[96];
        snprintf(what, sizeof what, "woa + act_quant M=%d mt=%d wn=%d", m, cfg.mt, cfg.wn);
        verdict(what, d8, (long)dref);
      }
    }
    {  // gemv_fp8w_f32: every row reads all of x [M][K] (the first K columns of the wo_a rows)
      std::vector<uint16_t> hx((size_t)8 * K);
      for (int m = 0; m < 8; ++m) memcpy(&hx[(size_t)m * K], x.as<uint16_t>() + (size_t)m * G * K, K * 2);
      auto* dx1 = reinterpret_cast<__nv_bfloat16*>(dev_rows16(hx.data(), K));
      float* dyf = dev_alloc<float>((size_t)16 * N);
      for (int mt : {1, 2}) {
        dsk::GemvCfg cfg{mt, 1, 16};
        dsk::gemv_fp8w_f32(dx1, 8, dwt, ds, N, K, dyf, cfg, 0);
        const auto y8 = host(dyf, (size_t)8 * N);
        for (int m : {9, 12, 16}) {
          CUDA_CHECK(cudaMemset(dyf, 0xFF, (size_t)16 * N * 4));
          dsk::gemv_fp8w_f32(dx1, m, dwt, ds, N, K, dyf, cfg, 0);
          char what[96];
          snprintf(what, sizeof what, "fp8w_f32 M=%d mt=%d", m, mt);
          verdict(what, diff8(dyf, y8, m, N));
        }
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      cudaFree(dx1), cudaFree(dyf);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw), cudaFree(ds), cudaFree(dwt), cudaFree(dx), cudaFree(dy), cudaFree(dq), cudaFree(dqs), cudaFree(dq2);
    cudaFree(dqs2);
  }
}

__global__ void k_fill16(uint8_t* p, size_t n, uint32_t seed, int lo, int span) {  // span 0: any byte
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    h *= 3266489917u;
    h ^= h >> 16;
    p[i] = span ? (uint8_t)(lo + h % span) : (uint8_t)h;
  }
}
static uint8_t* dev_fill16(size_t n, uint32_t seed, int lo = 0, int span = 0) {
  uint8_t* p = dev_alloc<uint8_t>(n);
  k_fill16<<<1024, 256>>>(p, n, seed, lo, span);
  CUDA_CHECK(cudaGetLastError());
  return p;
}

// moe_routed (steps of 9 to 16 rows) with the re-route's setting read when it runs: one captured graph at 16 rows (no session table:
// every call of 9 rows or more is re-routed when on) replayed off (the direct call's selection and outputs, bit for bit), on (the
// selection must differ; equal to a direct call with it on), off again. Random weights for every expert and the shared one (random
// bytes are valid in any tiled layout), e4m3 activations without the NaN codes: no reference data needed.
static void test_oea_moe() {
  constexpr int E = 128, M = 16, I = 576, D = 5120;
  printf("the expert re-route switched inside a captured graph: moe_routed at %d rows, %d random experts\n", M, E);
  const size_t w13 = (size_t)I * D / 2, s13 = (size_t)I * D / 32, w2b = (size_t)D * I / 2, s2b = (size_t)D * I / 32;
  dsk::MoeWeights mw{};
  mw.w1 = dev_fill16(E * w13, 11), mw.s1 = dev_fill16(E * s13, 12, 118, 8);
  mw.w3 = dev_fill16(E * w13, 13), mw.s3 = dev_fill16(E * s13, 14, 118, 8);
  mw.w2 = dev_fill16(E * w2b, 15), mw.s2 = dev_fill16(E * s2b, 16, 118, 8);
  mw.sh_w1 = dev_fill16((size_t)I * D, 17, 0x08, 0x70), mw.sh_s1 = dev_fill16((size_t)I * D / 32, 18, 118, 8);  // e4m3 without 0x7F
  mw.sh_w3 = dev_fill16((size_t)I * D, 19, 0x08, 0x70), mw.sh_s3 = dev_fill16((size_t)I * D / 32, 20, 118, 8);
  mw.sh_w2 = dev_fill16((size_t)D * I, 21, 0x08, 0x70), mw.sh_s2 = dev_fill16((size_t)D * I / 32, 22, 118, 8);
  uint8_t *dq = dev_fill16((size_t)M * D, 23, 0x20, 0x40), *dqs = dev_fill16((size_t)M * D / 32, 24, 120, 6);
  std::vector<float> hl((size_t)M * E), hb(E);
  uint32_t r = 4321;
  auto rnd = [&]() { r = r * 1664525u + 1013904223u; return (float)(r >> 8) / (float)(1u << 24); };
  for (auto& v : hl) v = 6.f * rnd() - 3.f;
  for (auto& v : hb) v = 0.2f * rnd() - 0.1f;
  float *dl = dev_alloc<float>(hl.size()), *db = dev_alloc<float>(E), *dw = dev_alloc<float>(M * 6), *y = dev_alloc<float>((size_t)M * D);
  int* di = dev_alloc<int>(M * 6);
  const size_t wsb = dsk::moe_workspace_bytes();
  uint8_t* ws = dev_alloc<uint8_t>(wsb);
  CUDA_CHECK(cudaMemset(ws, 0, wsb));
  CUDA_CHECK(cudaMemcpy(dl, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  dsk::oea_init();
  dsk::oea_set(false);
  dsk::MoeCfg cfg{};
  using Pick = std::pair<std::vector<int>, std::vector<float>>;
  auto pick = [&]() { return Pick(host(di, M * 6), host(y, (size_t)M * D)); };
  auto same = [](const Pick& a, const Pick& b) {  // outputs compared as bits
    return a.first == b.first && a.second.size() == b.second.size() && !memcmp(a.second.data(), b.second.data(), a.second.size() * 4);
  };
  auto direct = [&]() {
    CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)M * D * 4));
    dsk::moe_routed(dq, dqs, M, dl, db, E, 1.5f, mw, ws, y, cfg, s, di, dw);
    CUDA_CHECK(cudaStreamSynchronize(s));
    return pick();
  };
  const Pick plain = direct();  // warm, outside the capture
  cudaGraph_t g;
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  dsk::moe_routed(dq, dqs, M, dl, db, E, 1.5f, mw, ws, y, cfg, s, di, dw);
  CUDA_CHECK(cudaStreamEndCapture(s, &g));
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  auto replay = [&]() {
    CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)M * D * 4));
    CUDA_CHECK(cudaGraphLaunch(ge, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return pick();
  };
  const Pick off1 = replay();
  dsk::oea_set(true);
  const Pick on = replay();
  const Pick on_direct = direct();
  dsk::oea_set(false);
  const Pick off2 = replay();
  const bool ok_off = same(off1, plain) && same(off2, plain), ok_on = on.first != plain.first && same(on, on_direct);
  g_fail += !ok_off + !ok_on;
  printf("  %-40s %s replayed off, before and after on: selection and outputs %s\n", "moe_routed M=16, switched in a graph",
         ok_off ? "ok  " : "FAIL", ok_off ? "the direct call's, bit for bit" : "DIFFER from the direct call");
  printf("  %-40s %s replayed on: selection %s the plain one (must differ), outputs and selection %s a direct call with it on\n",
         "moe_routed M=16, switched in a graph", ok_on ? "ok  " : "FAIL", on.first != plain.first ? "differs from" : "EQUALS",
         same(on, on_direct) ? "equal to" : "DIFFERENT from");
  CUDA_CHECK(cudaGraphExecDestroy(ge));
  CUDA_CHECK(cudaGraphDestroy(g));
  CUDA_CHECK(cudaStreamDestroy(s));
  for (const uint8_t* p : {mw.w1, mw.s1, mw.w3, mw.s3, mw.w2, mw.s2, mw.sh_w1, mw.sh_s1, mw.sh_w3, mw.sh_s3, mw.sh_w2, mw.sh_s2})
    cudaFree(const_cast<uint8_t*>(p));
  cudaFree(dq), cudaFree(dqs), cudaFree(dl), cudaFree(db), cudaFree(dw), cudaFree(y), cudaFree(di), cudaFree(ws);
}

// The MoE at 9..16 rows: the reference layer's experts (12) and a synthetic pool of 128 (random MXFP4
// weights, the reference's shared expert) with routings whose unions reach 96 experts. Every 16-row
// variant (up16 x down16) against two 8-row calls (rows 0..7, rows 8..m-1), bit for bit: y, and moe_up's
// intermediate (hq/hs) row by row through the unions' slots. moe_up's bits depend only on its warps
// along K (WK): the 8-row calls use up 0 (WK 4) or 4 (WK 8) to match. Then moe_routed == router_topk +
// moe, and the task queue == the static schedule, at 16 rows.
static void test_rows16_moe() {
  Npy x = L("moe_x"), sel = L("moe_sel"), rw = L("moe_rw");
  Npy w1 = L("moe_w1"), s1 = L("moe_s1"), w3 = L("moe_w3"), s3 = L("moe_s3"), w2 = L("moe_w2"), s2 = L("moe_s2");
  Npy shw1 = L("moe_shw1"), shs1 = L("moe_shs1"), shw3 = L("moe_shw3"), shs3 = L("moe_shs3");
  Npy shw2 = L("moe_shw2"), shs2 = L("moe_shs2");
  const int E0 = w1.shape[0], I = w1.shape[1], D = x.shape[1];
  printf("9..16 rows: moe (%d reference experts; a pool of 128 random ones) against 8-row calls\n", E0);
  if (x.shape[0] != 8 || I != 576 || D != 5120) {
    printf("  moe reference: %d x %d rows, I=%d, expected 8 x 5120, 576\n", (int)x.shape[0], D, I);
    ++g_fail;
    return;
  }
  auto tile4 = [&](const Npy& w, const Npy& s, int N, int K, const uint8_t*& wt, const uint8_t*& st) {
    uint8_t *dw = dev(w), *ds = dev(s), *t = dev_alloc<uint8_t>(w.data.size()), *ts = dev_alloc<uint8_t>(s.data.size());
    dsk::tile_fp4(dw, ds, t, ts, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw), cudaFree(ds);
    wt = t, st = ts;
  };
  auto tile8 = [&](const Npy& w, int N, int K) {
    uint8_t *dw = dev(w), *t = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, t, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw);
    return (const uint8_t*)t;
  };
  dsk::MoeWeights ref{};
  tile4(w1, s1, E0 * I, D, ref.w1, ref.s1);
  tile4(w3, s3, E0 * I, D, ref.w3, ref.s3);
  tile4(w2, s2, E0 * D, I, ref.w2, ref.s2);
  ref.sh_w1 = tile8(shw1, I, D), ref.sh_s1 = dev(shs1);
  ref.sh_w3 = tile8(shw3, I, D), ref.sh_s3 = dev(shs3);
  ref.sh_w2 = tile8(shw2, D, I), ref.sh_s2 = dev(shs2);
  constexpr int kPoolE = 128;
  const size_t w13 = (size_t)I * D / 2, s13 = (size_t)I * D / 32, w2b = (size_t)D * I / 2, s2b = (size_t)D * I / 32;
  dsk::MoeWeights pool = ref;  // already in the tiled layouts: random bytes in any layout are random
  pool.w1 = dev_fill16(kPoolE * w13, 1), pool.s1 = dev_fill16(kPoolE * s13, 2, 118, 8);
  pool.w3 = dev_fill16(kPoolE * w13, 3), pool.s3 = dev_fill16(kPoolE * s13, 4, 118, 8);
  pool.w2 = dev_fill16(kPoolE * w2b, 5), pool.s2 = dev_fill16(kPoolE * s2b, 6, 118, 8);

  auto* dx = reinterpret_cast<__nv_bfloat16*>(dev_rows16(x.as<uint16_t>(), D));
  uint8_t *dq = dev_alloc<uint8_t>((size_t)16 * D), *dqs = dev_alloc<uint8_t>((size_t)16 * D / 32);
  dsk::act_quant(dx, 16, D, dq, dqs, 0);
  const size_t wsb = dsk::moe_workspace_bytes();
  uint8_t *ws16 = dev_alloc<uint8_t>(wsb), *wsA = dev_alloc<uint8_t>(wsb), *wsB = dev_alloc<uint8_t>(wsb);
  float *y16 = dev_alloc<float>((size_t)16 * D), *yA = dev_alloc<float>((size_t)8 * D), *yB = dev_alloc<float>((size_t)8 * D);
  int* didx = dev_alloc<int>(96);
  float* dwts = dev_alloc<float>(96);

  // routings: 0 the reference picks (rows 8..15 those of rows 7..0), 1 96 distinct experts of the pool,
  // 2 rows sharing experts (ids < 40)
  const char* rname[] = {"ref", "96 experts", "shared"};
  for (int routing = 0; routing < 3; ++routing) {
    const dsk::MoeWeights& mw = routing == 0 ? ref : pool;
    std::vector<int> hi(96);
    std::vector<float> hw(96);
    for (int r = 0; r < 16; ++r)
      for (int k = 0; k < 6; ++k) {
        const int i = r * 6 + k;
        hi[i] = routing == 0 ? sel.as<int>()[src8(r) * 6 + k] : routing == 1 ? (i * 37 + 11) % kPoolE : (r * 3 + k * 5) % 40;
        hw[i] = routing == 0 ? rw.as<float>()[src8(r) * 6 + k] : 0.05f + 0.9f * (float)((i * 7919) % 101) / 101.f;
      }
    CUDA_CHECK(cudaMemcpy(didx, hi.data(), 96 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwts, hw.data(), 96 * 4, cudaMemcpyHostToDevice));
    auto uni = [&](int r0, int r1) {  // the sorted union of rows [r0, r1)'s picks
      std::vector<int> u(hi.begin() + r0 * 6, hi.begin() + r1 * 6);
      std::sort(u.begin(), u.end());
      u.erase(std::unique(u.begin(), u.end()), u.end());
      return u;
    };
    for (int m : {9, 12, 16}) {
      const auto u16 = uni(0, m), uA = uni(0, 8), uB = uni(8, m);
      for (int wk8 = 0; wk8 < 2; ++wk8) {
        dsk::MoeCfg c8{};
        c8.up = wk8 ? 4 : 0;
        CUDA_CHECK(cudaMemset(wsA, 0xAB, wsb - 8));
        CUDA_CHECK(cudaMemset(wsB, 0xAB, wsb - 8));
        dsk::moe(dq, dqs, 8, didx, dwts, mw, wsA, yA, c8, 0);
        dsk::moe(dq + (size_t)8 * D, dqs + (size_t)8 * D / 32, m - 8, didx + 48, dwts + 48, mw, wsB, yB, c8, 0);
        const auto ya = host(yA, (size_t)8 * D), yb = host(yB, (size_t)(m - 8) * D);
        const auto hA = host(wsA, wsb), hB = host(wsB, wsb);
        for (int up16 = 0; up16 < 5; ++up16) {
          if ((up16 == 2 || up16 == 3) != (wk8 == 1)) continue;  // up16 2 and 3 have WK 8
          size_t dy = 0, dh = 0;
          for (int down16 = 0; down16 < 5; ++down16) {
            dsk::MoeCfg c{};
            c.up16 = up16, c.down16 = down16;
            CUDA_CHECK(cudaMemset(ws16, 0xAB, wsb - 8));
            CUDA_CHECK(cudaMemset(y16, 0xFF, (size_t)16 * D * 4));
            dsk::moe(dq, dqs, m, didx, dwts, mw, ws16, y16, c, 0);
            const auto h = host(y16, (size_t)m * D);
            for (int r = 0; r < m; ++r)
              dy += memcmp(&h[(size_t)r * D], r < 8 ? &ya[(size_t)r * D] : &yb[(size_t)(r - 8) * D], (size_t)D * 4) != 0;
            if (down16) continue;
            // moe_up's output, row by row through the unions' slots (the shared expert's: 96 and 48)
            const auto h16 = host(ws16, wsb);
            const uint8_t* hs16 = h16.data() + dsk::moe_hs_offset(m);
            for (int r = 0; r < m; ++r) {
              const bool a = r < 8;
              const auto& h8 = a ? hA : hB;
              const auto& u8 = a ? uA : uB;
              const size_t r8 = a ? r : r - 8;
              const uint8_t* hs8 = h8.data() + dsk::moe_hs_offset(a ? 8 : m - 8);
              for (int k = 0; k <= 6; ++k) {
                const int e = k < 6 ? hi[r * 6 + k] : -1;
                const size_t s16 = k < 6 ? std::lower_bound(u16.begin(), u16.end(), e) - u16.begin() : 96;
                const size_t s8 = k < 6 ? std::lower_bound(u8.begin(), u8.end(), e) - u8.begin() : 48;
                dh += memcmp(&h16[(s16 * 16 + r) * I], &h8[(s8 * 8 + r8) * I], I) != 0;
                dh += memcmp(&hs16[(s16 * 16 + r) * (I / 32)], &hs8[(s8 * 8 + r8) * (I / 32)], I / 32) != 0;
              }
            }
          }
          const bool ok = dy == 0 && dh == 0;
          g_fail += !ok;
          char what[96];
          snprintf(what, sizeof what, "moe %s M=%d up16 %d down16 0..4", rname[routing], m, up16);
          printf("  %-40s %s union %3zu: y rows differing %zu, intermediate rows %zu\n", what, ok ? "ok  " : "FAIL",
                 u16.size(), dy, dh);
        }
      }
    }
  }

  // moe_routed (the top-6 from the logits inside) == router_topk + moe; the task queue == the static
  // schedule (y and the workspace, the counters back at zero: twice), at 16 rows
  std::vector<float> hl((size_t)16 * kPoolE), hb(kPoolE);
  uint32_t r = 4321;
  auto rnd = [&]() { r = r * 1664525u + 1013904223u; return (float)(r >> 8) / (float)(1u << 24); };
  for (auto& v : hl) v = 6.f * rnd() - 3.f;
  for (auto& v : hb) v = 0.2f * rnd() - 0.1f;
  float *dl = dev_alloc<float>(hl.size()), *db = dev_alloc<float>(kPoolE), *dw2 = dev_alloc<float>(96);
  float* y2 = dev_alloc<float>((size_t)16 * D);
  int* di2 = dev_alloc<int>(96);
  CUDA_CHECK(cudaMemcpy(dl, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
  for (int m : {9, 16})
    for (int up16 : {0, 2}) {
      dsk::MoeCfg cfg{};
      cfg.up16 = up16;
      dsk::router_topk(dl, db, m, kPoolE, didx, dwts, 1.5f, 0);
      dsk::moe(dq, dqs, m, didx, dwts, pool, ws16, y16, cfg, 0);
      dsk::moe_routed(dq, dqs, m, dl, db, kPoolE, 1.5f, pool, wsA, y2, cfg, 0, di2, dw2);
      const bool same_sel = host(didx, m * 6) == host(di2, m * 6) && host(dwts, m * 6) == host(dw2, m * 6);
      const size_t diff = diffd(y16, y2, (size_t)m * D);
      const bool ok = same_sel && diff == 0;
      g_fail += !ok;
      char what[96];
      snprintf(what, sizeof what, "moe_routed M=%d up16 %d", m, up16);
      printf("  %-40s %s outputs differing %zu, selection %s\n", what, ok ? "ok  " : "FAIL", diff,
             same_sel ? "equal" : "DIFFERS");
    }
  auto once = [&](const dsk::MoeCfg& c, float* yo) {  // didx/dwts: the router's picks for 16 rows
    CUDA_CHECK(cudaMemset(ws16, 0xAB, wsb - 8));     // the counters (zero) stay
    CUDA_CHECK(cudaMemset(yo, 0xFF, (size_t)16 * D * 4));
    dsk::moe(dq, dqs, 16, didx, dwts, pool, ws16, yo, c, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return std::make_pair(host(yo, (size_t)16 * D), host(ws16, wsb));
  };
  for (int up16 : {0, 2, 4}) {
    size_t runs = 0, bad = 0;
    for (int grid : {0, 1, 7, 13, 48, 200}) {
      dsk::MoeCfg cs{};
      cs.up16 = up16, cs.up_grid = grid;
      dsk::MoeCfg cd = cs;
      cd.dyn = true;
      const auto a = once(cs, y16);
      for (int rep = 0; rep < 2; ++rep) {
        const auto b = once(cd, y2);
        ++runs;
        bad += memcmp(a.first.data(), b.first.data(), a.first.size() * 4) != 0 || a.second != b.second;
      }
    }
    g_fail += bad != 0;
    char what[96];
    snprintf(what, sizeof what, "moe queue == static M=16 up16 %d", up16);
    printf("  %-40s %s %zu runs (grids 0/1/7/13/48/200)%s\n", what, bad ? "FAIL" : "ok  ", runs,
           bad ? ", outputs or intermediate DIFFER" : "");
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(dl), cudaFree(db), cudaFree(dw2), cudaFree(y2), cudaFree(di2);
  cudaFree(const_cast<uint8_t*>(pool.w1)), cudaFree(const_cast<uint8_t*>(pool.s1));
  cudaFree(const_cast<uint8_t*>(pool.w3)), cudaFree(const_cast<uint8_t*>(pool.s3));
  cudaFree(const_cast<uint8_t*>(pool.w2)), cudaFree(const_cast<uint8_t*>(pool.s2));
  cudaFree(dx), cudaFree(dq), cudaFree(dqs), cudaFree(ws16), cudaFree(wsA), cudaFree(wsB), cudaFree(y16), cudaFree(yA);
  cudaFree(yB), cudaFree(didx), cudaFree(dwts);
}

// The experts' 1-bit scale code (dsk::scale_code; MoeWeights c1, c3, c2): moe() reading it == moe() on the
// raw scales, bit for bit (y, and moe_up's output in the workspace), with the engine's variants: up 0, down 2
// at one row and 4 above, up16 4 and down16 2 at 9..16 rows; and moe_prefill likewise (y), its combine fused or
// not, with and without L2 hints. Two sets of experts: the reference ones (layer 3: few raw groups) and a pool
// of 128 random ones whose scales put expert e's 32-scale groups off the pair with probability (e % 12) / 11,
// so units carry from none to all of their groups raw (every path of the decode).
static void test_moe_code() {
  Npy x = L("moe_x"), sel = L("moe_sel");
  Npy w1 = L("moe_w1"), s1 = L("moe_s1"), w3 = L("moe_w3"), s3 = L("moe_s3"), w2 = L("moe_w2"), s2 = L("moe_s2");
  Npy shw1 = L("moe_shw1"), shs1 = L("moe_shs1"), shw3 = L("moe_shw3"), shs3 = L("moe_shs3");
  Npy shw2 = L("moe_shw2"), shs2 = L("moe_shs2");
  const int E0 = w1.shape[0], I = w1.shape[1], D = x.shape[1];
  printf("moe scale code: moe() on the code against the raw scales, %d reference experts and 128 random ones\n", E0);
  if (x.shape[0] != 8 || I != 576 || D != 5120) {
    printf("  moe reference: %d x %d rows, I=%d, expected 8 x 5120, 576\n", (int)x.shape[0], D, I);
    ++g_fail;
    return;
  }
  auto tile4 = [&](const Npy& w, const Npy& s, int N, int K, const uint8_t*& wt, const uint8_t*& st) {
    uint8_t *dw = dev(w), *ds = dev(s), *t = dev_alloc<uint8_t>(w.data.size()), *ts = dev_alloc<uint8_t>(s.data.size());
    dsk::tile_fp4(dw, ds, t, ts, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw), cudaFree(ds);
    wt = t, st = ts;
  };
  auto tile8 = [&](const Npy& w, int N, int K) {
    uint8_t *dw = dev(w), *t = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, t, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw);
    return (const uint8_t*)t;
  };
  dsk::MoeWeights ref{};
  tile4(w1, s1, E0 * I, D, ref.w1, ref.s1);
  tile4(w3, s3, E0 * I, D, ref.w3, ref.s3);
  tile4(w2, s2, E0 * D, I, ref.w2, ref.s2);
  ref.sh_w1 = tile8(shw1, I, D), ref.sh_s1 = dev(shs1);
  ref.sh_w3 = tile8(shw3, I, D), ref.sh_s3 = dev(shs3);
  ref.sh_w2 = tile8(shw2, D, I), ref.sh_s2 = dev(shs2);
  constexpr int kPoolE = 128;
  const size_t w13 = (size_t)I * D / 2, s13 = (size_t)I * D / 32, w2b = (size_t)D * I / 2, s2b = (size_t)D * I / 32;
  uint32_t r = 2468;
  auto rnd = [&]() { r = r * 1664525u + 1013904223u; return r >> 8; };
  auto synth = [&](size_t per) {  // [kPoolE][per] scales, already tiled: groups are 32 consecutive bytes
    std::vector<uint8_t> h(kPoolE * per);
    for (int e = 0; e < kPoolE; ++e)
      for (size_t gi = 0; gi < per / 32; ++gi) {
        uint8_t* grp = &h[e * per + gi * 32];
        for (int i = 0; i < 32; ++i) grp[i] = rnd() % 5 < 3 ? 120 : 121;
        if (rnd() % 11 < (uint32_t)(e % 12)) grp[rnd() % 32] = (uint8_t)(116 + rnd() % 4 + (rnd() & 1) * 6);
      }
    uint8_t* d = dev_alloc<uint8_t>(h.size());
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return (const uint8_t*)d;
  };
  dsk::MoeWeights pool = ref;  // the shared expert's stays
  pool.w1 = dev_fill16(kPoolE * w13, 1), pool.s1 = synth(s13);
  pool.w3 = dev_fill16(kPoolE * w13, 3), pool.s3 = synth(s13);
  pool.w2 = dev_fill16(kPoolE * w2b, 5), pool.s2 = synth(s2b);
  auto coded = [&](const dsk::MoeWeights& w, int E, const char* name) {
    dsk::MoeWeights c = w;
    const size_t n13 = dsk::scale_code_words(E, I, D / 32), n2 = dsk::scale_code_words(E, D, I / 32);
    uint32_t* code = dev_alloc<uint32_t>(2 * n13 + n2);
    int b1, b3, b2;
    const double f1 = dsk::scale_code(w.s1, E, I, D / 32, code, &b1, 0);
    const double f3 = dsk::scale_code(w.s3, E, I, D / 32, code + n13, &b3, 0);
    const double f2 = dsk::scale_code(w.s2, E, D, I / 32, code + 2 * n13, &b2, 0);
    c.c1 = {code, (uint32_t)b1 * 0x01010101u};
    c.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
    c.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
    printf("  %-10s groups coded: w1 %.2f %% ({%d, %d}), w3 %.2f %% ({%d, %d}), w2 %.2f %% ({%d, %d})\n", name, 100 * f1,
           b1, b1 + 1, 100 * f3, b3, b3 + 1, 100 * f2, b2, b2 + 1);
    return c;
  };
  const dsk::MoeWeights refc = coded(ref, E0, "reference"), poolc = coded(pool, kPoolE, "pool");

  auto* dx = reinterpret_cast<__nv_bfloat16*>(dev_rows16(x.as<uint16_t>(), D));
  uint8_t *dq = dev_alloc<uint8_t>((size_t)16 * D), *dqs = dev_alloc<uint8_t>((size_t)16 * D / 32);
  dsk::act_quant(dx, 16, D, dq, dqs, 0);
  const size_t wsb = dsk::moe_workspace_bytes();
  uint8_t *wsA = dev_alloc<uint8_t>(wsb), *wsB = dev_alloc<uint8_t>(wsb);
  float *yA = dev_alloc<float>((size_t)16 * D), *yB = dev_alloc<float>((size_t)16 * D);
  int* didx = dev_alloc<int>(96);
  float* dwts = dev_alloc<float>(96);
  // routings: the reference picks (rows 8..15 those of rows 7..0); 96 distinct experts of the pool; rows
  // sharing the pool's experts (ids < 40)
  const char* rname[] = {"ref", "96 experts", "shared"};
  for (int routing = 0; routing < 3; ++routing) {
    const dsk::MoeWeights &mw = routing == 0 ? ref : pool, &mc = routing == 0 ? refc : poolc;
    std::vector<int> hi(96);
    std::vector<float> hw(96);
    for (int rr = 0; rr < 16; ++rr)
      for (int k = 0; k < 6; ++k) {
        const int i = rr * 6 + k;
        hi[i] = routing == 0 ? sel.as<int>()[src8(rr) * 6 + k] : routing == 1 ? (i * 37 + 11) % kPoolE : (rr * 3 + k * 5) % 40;
        hw[i] = 0.05f + 0.9f * (float)((i * 7919) % 101) / 101.f;
      }
    CUDA_CHECK(cudaMemcpy(didx, hi.data(), 96 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwts, hw.data(), 96 * 4, cudaMemcpyHostToDevice));
    for (int m : {1, 6, 8, 9, 12, 16}) {
      dsk::MoeCfg cfg{};
      cfg.down = m == 1 ? 2 : 4;
      CUDA_CHECK(cudaMemset(wsA, 0xAB, wsb - 8));
      CUDA_CHECK(cudaMemset(wsB, 0xAB, wsb - 8));
      CUDA_CHECK(cudaMemset(yA, 0xFF, (size_t)16 * D * 4));
      CUDA_CHECK(cudaMemset(yB, 0xFF, (size_t)16 * D * 4));
      dsk::moe(dq, dqs, m, didx, dwts, mw, wsA, yA, cfg, 0);
      dsk::moe(dq, dqs, m, didx, dwts, mc, wsB, yB, cfg, 0);
      const auto ya = host(yA, (size_t)m * D), yb = host(yB, (size_t)m * D);
      const auto ha = host(wsA, wsb - 8), hb = host(wsB, wsb - 8);
      size_t dy = 0, dh = 0;
      for (size_t i = 0; i < ya.size(); ++i) dy += memcmp(&ya[i], &yb[i], 4) != 0;
      for (size_t i = 0; i < ha.size(); ++i) dh += ha[i] != hb[i];
      const bool ok = dy == 0 && dh == 0;
      g_fail += !ok;
      char what[96];
      snprintf(what, sizeof what, "moe code %s M=%d", rname[routing], m);
      printf("  %-40s %s y values differing %zu, workspace bytes %zu\n", what, ok ? "ok  " : "FAIL", dy, dh);
    }
  }

  // moe_prefill: the reference experts with p_moe's picks, and the pool with 256 rows of random picks
  Npy px = L("p_moe_x"), psel = L("p_moe_sel"), prw = L("p_moe_rw");
  const int PM = px.shape[0];
  QAct pa = quantised(px);
  std::vector<int> pi(PM * 6);
  std::vector<float> pw(PM * 6);
  for (int rr = 0; rr < PM; ++rr)
    for (int k = 0; k < 6; ++k) {  // six distinct experts a row
      int id;
      bool dup;
      do {
        id = (int)(rnd() % kPoolE);
        dup = false;
        for (int j = 0; j < k; ++j) dup = dup || pi[rr * 6 + j] == id;
      } while (dup);
      pi[rr * 6 + k] = id;
      pw[rr * 6 + k] = 0.05f + 0.9f * (float)(rnd() % 101) / 101.f;
    }
  int* pidx = dev_alloc<int>(PM * 6);
  float* pwts = dev_alloc<float>(PM * 6);
  CUDA_CHECK(cudaMemcpy(pidx, pi.data(), pi.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pwts, pw.data(), pw.size() * 4, cudaMemcpyHostToDevice));
  int* ridx = dev<int>(psel);
  float* rwts = dev<float>(prw);
  const size_t pwsb = dsk::moe_prefill_workspace_bytes(PM, kPoolE);
  uint8_t* pws = dev_alloc<uint8_t>(pwsb);
  float *py = dev_alloc<float>((size_t)PM * D), *py2 = dev_alloc<float>((size_t)PM * D);
  for (int set = 0; set < 2; ++set) {
    const dsk::MoeWeights &mw = set ? pool : ref, &mc = set ? poolc : refc;
    const int E = set ? kPoolE : E0;
    const int* di = set ? pidx : ridx;
    const float* dw = set ? pwts : rwts;
    for (int v = 0; v < 3; ++v) {  // the default; the combine separate, no L2 hints; fused, hints
      dsk::PrefillTuning t;
      if (v) t.down = v, t.l2 = v == 1 ? 0 : 7, t.dgrp = 0;
      dsk::prefill_tuning(t);
      for (int m : {256, 200, 129, 64, 1}) {
        if (m > PM) continue;
        CUDA_CHECK(cudaMemset(py, 0xFF, (size_t)PM * D * 4));
        CUDA_CHECK(cudaMemset(py2, 0xFF, (size_t)PM * D * 4));
        dsk::moe_prefill(pa.q, pa.s, m, di, dw, E, mw, pws, py, 0);
        dsk::moe_prefill(pa.q, pa.s, m, di, dw, E, mc, pws, py2, 0);
        const auto ya = host(py, (size_t)m * D), yb = host(py2, (size_t)m * D);
        size_t dy = 0;
        for (size_t i = 0; i < ya.size(); ++i) dy += memcmp(&ya[i], &yb[i], 4) != 0;
        const bool ok = dy == 0;
        g_fail += !ok;
        char what[96];
        const char* vn[] = {"", ", separate, no hints", ", fused, hints"};
        snprintf(what, sizeof what, "moe_prefill code %s M=%d%s", set ? "pool" : "ref", m, vn[v]);
        printf("  %-52s %s y values differing %zu\n", what, ok ? "ok  " : "FAIL", dy);
      }
    }
    dsk::prefill_tuning(dsk::PrefillTuning{});
  }
}

// The head coded (dsk::bf16x_encode: each tile of 8 rows x 32 values with its exponents as 4-bit offsets
// from its least, a tile spanning more than 16 exponents kept raw): it decodes to the head exactly
// (bf16x_check, which must also see a flipped bit), it keeps raw the tiles a host scan says, and its GEMVs
// give the bf16 head's bits at 1..16 rows (rows 8..15 = rows 7..0), mt 2 (the model's) and 1, normed (the
// model's head: gemv_bf16_norm) and plain (DSpark's: gemv_bf16). On the rank-0 head slice, and on a copy
// with planted tiles of every kind: zeros, -0, subnormals, inf and NaNs, exponent spans of 15 and 16.
static uint16_t bf16_bits(int s, int e, int m) { return (uint16_t)((s << 15) | (e << 7) | m); }

static void test_head4() {
  Npy w = L("head_w"), x8 = L("head_x"), nw = L("norm_w");
  const int N = w.shape[0], K = w.shape[1], P = 2 * K / 64;
  if (x8.shape[0] != 8 || (int)x8.shape[1] != K || (int)nw.shape[0] != K) {
    printf("head4: head_x / norm_w do not match the head [%d x %d]\n", N, K);
    ++g_fail;
    return;
  }
  printf("head coded (bf16x): [%d x %d], %d tiles of 8 x 32\n", N, K, N / 8 * P);
  // the planted copy, in the natural layout: tile (rb, p) is rows 8 rb .. +7, values 32 p .. +31
  std::vector<uint16_t> pl(w.as<uint16_t>(), w.as<uint16_t>() + (size_t)N * K);
  auto put = [&](int rb, int p, const std::function<uint16_t(int, int)>& f) {
    for (int r = 0; r < 8; ++r)
      for (int k = 0; k < 32; ++k) pl[(size_t)(8 * rb + r) * K + 32 * p + k] = f(r, k);
  };
  put(0, 0, [](int, int) { return bf16_bits(0, 0, 0); });                                  // +0
  put(1, 1, [](int r, int k) { return bf16_bits((r + k) & 1, 0, 0); });                     // +0, -0
  put(2, 2, [](int r, int k) { return bf16_bits(k & 1, 0, (r * 32 + k) % 127 + 1); });     // subnormals
  put(3, 3, [](int r, int k) { return bf16_bits(r & 1, k % 16, (r * 7 + k) % 128); });     // exponents 0..15
  put(4, 4, [](int r, int k) {  // 240..255: large values, inf and NaNs
    const int e = 240 + (r * 32 + k) % 16;
    return bf16_bits(k & 1, e, e < 255 ? (k * 5) % 128 : k % 3 ? (r * 32 + k) % 127 + 1 : 0);
  });
  put(5, 5, [](int r, int k) { return bf16_bits(r & 1, 100 + (r + k) % 16, k); });        // a span of 15
  put(6, 6, [](int r, int k) { return bf16_bits(r & 1, 100 + (r + k) % 17, k); });        // 16: raw
  pl[(size_t)(8 * 7 + 3) * K + 32 * 7 + 5] = 0;                                            // a zero: raw
  put(2000, 80, [](int r, int k) { return bf16_bits(k & 1, 1 + (r * 3 + k) % 16, r * 16 + k % 16); });
  put(N / 8 - 1, P - 1, [](int r, int k) { return bf16_bits((r ^ k) & 1, 254, 127); });   // +-max
  auto host_raw = [&](const uint16_t* v) {  // the tiles whose exponents span more than 16 values
    int n = 0;
    for (int rb = 0; rb < N / 8; ++rb)
      for (int p = 0; p < P; ++p) {
        int lo = 255, hi = 0;
        for (int r = 0; r < 8; ++r)
          for (int k = 0; k < 32; ++k) {
            const int e = (v[(size_t)(8 * rb + r) * K + 32 * p + k] >> 7) & 0xFF;
            lo = std::min(lo, e), hi = std::max(hi, e);
          }
        n += hi - lo > 15;
      }
    return n;
  };
  uint16_t* x = dev_rows16(x8.as<uint16_t>(), K);
  const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
  auto* dnw = dev<__nv_bfloat16>(nw);
  float *y1 = dev_alloc<float>((size_t)16 * N), *y2 = dev_alloc<float>((size_t)16 * N);
  uint8_t* nat = dev_alloc<uint8_t>((size_t)N * K * 2);
  for (int c = 0; c < 2; ++c) {
    const uint16_t* hv = c ? pl.data() : w.as<uint16_t>();
    CUDA_CHECK(cudaMemcpy(nat, hv, (size_t)N * K * 2, cudaMemcpyHostToDevice));
    uint8_t* W = dev_alloc<uint8_t>((size_t)N * K * 2);
    dsk::tile_fp8(nat, W, N, 2 * K, 0);
    size_t bytes = 0;
    int raw = 0;
    uint8_t* X = dsk::bf16x_encode(W, N, K, &bytes, &raw, 0);
    const uint64_t bad = dsk::bf16x_check(X, W, N, K, 0);
    const int hraw = host_raw(hv);
    // one bit of a coded tile's mantissa flipped: one lane's 16 bytes decode wrong
    std::vector<uint32_t> hd = host(reinterpret_cast<const uint32_t*>(X + (size_t)N / 8 * P * 384), 64);
    const int t = (int)(std::find_if(hd.begin(), hd.end(), [](uint32_t h) { return h >> 31 == 0; }) - hd.begin());
    uint8_t b8;
    uint8_t* at = X + (size_t)t * 256 + 8 * 5 + 2;
    CUDA_CHECK(cudaMemcpy(&b8, at, 1, cudaMemcpyDeviceToHost));
    b8 ^= 1;
    CUDA_CHECK(cudaMemcpy(at, &b8, 1, cudaMemcpyHostToDevice));
    const uint64_t bad1 = dsk::bf16x_check(X, W, N, K, 0);
    b8 ^= 1;
    CUDA_CHECK(cudaMemcpy(at, &b8, 1, cudaMemcpyHostToDevice));
    const bool ok = bad == 0 && raw == hraw && bad1 == 1 && t < 64;
    g_fail += !ok;
    printf("  %-8s %s %.1f of %.1f MB (%.4f), %d tiles raw (host scan: %d); decoded wrong: %llu pieces, %llu with a bit "
           "flipped\n",
           c ? "planted" : "head", ok ? "ok  " : "FAIL", bytes / 1e6, (double)N * K * 2 / 1e6,
           (double)bytes / ((double)N * K * 2), raw, hraw, (unsigned long long)bad, (unsigned long long)bad1);
    for (int norm = 1; norm >= 0; --norm)
      for (int mt : {2, 1}) {
        size_t d[2] = {0, 0};
        for (int M = 1; M <= 16; ++M) {
          const dsk::GemvCfg cfg{mt, 1, 16};
          CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)16 * N * 4));
          if (norm) {
            dsk::gemv_bf16_norm(xb, dnw, 1e-6f, M, W, N, K, y1, nullptr, cfg, 0);
            dsk::gemv_bf16x_norm(xb, dnw, 1e-6f, M, X, N, K, y2, nullptr, cfg, 0);
          } else {
            dsk::gemv_bf16(xb, M, W, N, K, y1, nullptr, cfg, false, 0);
            dsk::gemv_bf16x(xb, M, X, N, K, y2, nullptr, cfg, 0);
          }
          d[M > 8] += diffd(y1, y2, (size_t)M * N);
        }
        const bool okg = d[0] == 0 && d[1] == 0;
        g_fail += !okg;
        printf("    %-16s mt=%d %s %zu logits differ at 1..8 rows, %zu at 9..16\n", norm ? "gemv_bf16x_norm" : "gemv_bf16x",
               mt, okg ? "ok  " : "FAIL", d[0], d[1]);
      }
    cudaFree(X), cudaFree(W);
  }
  cudaFree(nat), cudaFree(x), cudaFree(dnw), cudaFree(y1), cudaFree(y2);
}

// gemv_bf16_norm_rows with pre (the rows normalised once: DSGB10_HEADG=2) against the head kernel that normalises in every
// CTA, and both against calls of 16 rows, bit for bit, on the recorded head slice, coded and plain, at 17..64 rows (17, 32,
// 48 and 64 among them), with the rows built from the 8 recorded ones.
// The most rows a row-group call takes in this build: the library's (64, 96 or 128: cmake -DDSK_WIDE_ROWS). TK_RG_MAX=96 on a test
// built against the 64-row library (cmake target test_kernels_red), or 128 against the 96-row one (test_kernels_red128), asks for the
// calls the library refuses: the RED run.
#ifndef TK_RG_MAX
#define TK_RG_MAX dsk::kWideRows
#endif
static constexpr int kRgMax = TK_RG_MAX;
static Npy Lr(const std::string& name);  // below: a reference file where the folder has it, else a synthetic stand-in
// the inputs a test read from files (reported by the head test and at the end)
static std::string g_syn_used, g_file_used;
static void test_headrg() {
  Npy w = Lr("head_w"), x8 = Lr("head_x"), nw = Lr("norm_w");
  const int N = w.shape[0], K = w.shape[1], R = kRgMax;
  std::vector<uint16_t> hx((size_t)R * K);
  const uint16_t* h8 = x8.as<uint16_t>();
  for (int i = 0; i < R; ++i)
    for (int k = 0; k < K; ++k) hx[(size_t)i * K + k] = h8[(size_t)((i * 3 + 1) % 8) * K + (k + 33 * i) % K];
  uint16_t* x = dev_alloc<uint16_t>((size_t)R * K);
  CUDA_CHECK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
  auto* dnw = dev<__nv_bfloat16>(nw);
  float *y0 = dev_alloc<float>((size_t)R * N), *y1 = dev_alloc<float>((size_t)R * N), *y2 = dev_alloc<float>((size_t)R * N);
  auto* xnb = reinterpret_cast<__nv_bfloat16*>(dev_alloc<uint16_t>((size_t)R * K));
  uint8_t* nat = dev_alloc<uint8_t>((size_t)N * K * 2);
  CUDA_CHECK(cudaMemcpy(nat, w.as<uint16_t>(), (size_t)N * K * 2, cudaMemcpyHostToDevice));
  uint8_t* W = dev_alloc<uint8_t>((size_t)N * K * 2);
  dsk::tile_fp8(nat, W, N, 2 * K, 0);
  size_t bytes = 0;
  int raw = 0;
  uint8_t* X = dsk::bf16x_encode(W, N, K, &bytes, &raw, 0);
  const dsk::GemvCfg cfg{2, 1, 16};
  printf("head, wide (17..%d rows) with pre-normalised rows: [%d x %d]\n", R, N, K);
  // the coded head has both of its paths in this input: tiles kept raw (exponents spanning more than 16 values) and tiles coded. A
  // reference file or the synthetic stand-in (one row of 64 scaled by 64) must give more than none and fewer than all of them raw.
  const size_t tiles = (size_t)(N / 8) * (2 * K / 64);
  printf("  head inputs:%s%s; %d of %zu tiles raw\n", g_file_used.empty() ? "" : " files", g_file_used.c_str(), raw, tiles);
  if (raw <= 0 || (size_t)raw >= tiles) {
    printf("  FAIL: the coded head needs raw and coded tiles both (%d of %zu raw): this input runs one path only\n", raw, tiles);
    g_fail++;
  }
  for (int coded = 1; coded >= 0; --coded) {
    const uint8_t* Wc = coded ? X : W;
    for (int M : {17, 24, 32, 33, 47, 48, 49, 63, 64, 65, 80, 81, 96, 97, 112, 113, 128}) {
      if (M > R) continue;
      CUDA_CHECK(cudaMemset(y0, 0xFF, (size_t)R * N * 4));
      CUDA_CHECK(cudaMemset(y1, 0xFF, (size_t)R * N * 4));
      CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)R * N * 4));
      for (int r0 = 0; r0 < M; r0 += 16) {
        const int m = std::min(16, M - r0);
        if (coded) dsk::gemv_bf16x_norm(xb + (size_t)r0 * K, dnw, 1e-6f, m, X, N, K, y0 + (size_t)r0 * N, nullptr, cfg, 0);
        else dsk::gemv_bf16_norm(xb + (size_t)r0 * K, dnw, 1e-6f, m, W, N, K, y0 + (size_t)r0 * N, nullptr, cfg, 0);
      }
      dsk::gemv_bf16_norm_rows(xb, dnw, 1e-6f, M, Wc, coded, N, K, y1, cfg, 0, nullptr);
      dsk::gemv_bf16_norm_rows(xb, dnw, 1e-6f, M, Wc, coded, N, K, y2, cfg, 0, xnb);
      CUDA_CHECK(cudaDeviceSynchronize());
      const size_t d01 = diffd(y0, y1, (size_t)M * N), d12 = diffd(y1, y2, (size_t)M * N);
      const bool ok = d01 == 0 && d12 == 0;
      g_fail += !ok;
      printf("  %-5s %2d rows %s: %zu logits differ 16-row calls vs the per-CTA wide kernel, %zu per-CTA vs pre-normalised (of %zu)\n",
             coded ? "coded" : "plain", M, ok ? "ok  " : "FAIL", d01, d12, (size_t)M * N);
    }
    for (int M : {32, 48, 64, 80, 96, 112, 128})
      for (int rep = 0; rep < 2 && M <= R; ++rep)
        for (int pre = 0; pre < 2; ++pre) {
          CUDA_CHECK(cudaDeviceSynchronize());
          timespec t0, t1;
          clock_gettime(CLOCK_MONOTONIC, &t0);
          for (int i = 0; i < 40; ++i) dsk::gemv_bf16_norm_rows(xb, dnw, 1e-6f, M, Wc, coded, N, K, y1, cfg, 0, pre ? xnb : nullptr);
          CUDA_CHECK(cudaDeviceSynchronize());
          clock_gettime(CLOCK_MONOTONIC, &t1);
          printf("  time %-5s %2d rows %-14s %.3f ms per call\n", coded ? "coded" : "plain", M, pre ? "pre-normalised" : "per-CTA",
                 ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / 40);
        }
  }
}

// A reference file where the folder has it, else a synthetic stand-in of the same dtype, shape and layout (fixed seed per name).
// Fp8: e4m3 bytes without NaN, exponents 4..11; Scale: ue8m0 bytes 118..125; Act: bf16 in about +-2 with a few outliers; Norm: bf16
// near 1; Wbf: bf16 weights of about +-0.06; Head: the same with one row in 64 scaled by 64 (the coded head's raw tiles).
enum class Syn { Fp8, Scale, Act, Norm, Wbf, Head };
struct SynSpec { const char* name; Syn kind; std::vector<size_t> shape; };
static Npy Lr(const std::string& name) {
  static const SynSpec specs[] = {
      {"wq_a_w", Syn::Fp8, {320, 5120}},   {"wq_a_s", Syn::Scale, {10, 160}},  {"wq_a_x", Syn::Act, {8, 5120}},
      {"wkv_w", Syn::Fp8, {128, 5120}},    {"wkv_s", Syn::Scale, {4, 160}},
      {"wo_b_w", Syn::Fp8, {5120, 2048}},  {"wo_b_s", Syn::Scale, {160, 64}},  {"wo_b_x", Syn::Act, {8, 2048}},
      {"wq_b_w", Syn::Fp8, {8192, 1280}},  {"wq_b_s", Syn::Scale, {256, 40}},  {"wq_b_x", Syn::Act, {8, 1280}},
      {"ix_wq_b_w", Syn::Fp8, {4096, 1280}}, {"ix_wq_b_s", Syn::Scale, {128, 40}},
      {"gate_w", Syn::Wbf, {384, 5120}},   {"norm_x", Syn::Act, {8, 5120}},    {"norm_w", Syn::Norm, {5120}},
      {"woa_w", Syn::Fp8, {2048, 4096}},   {"woa_s", Syn::Scale, {64, 128}},   {"woa_x", Syn::Act, {8, 8192}},
      {"moe_x", Syn::Act, {8, 5120}},      {"moe_shw1", Syn::Fp8, {576, 5120}}, {"moe_shs1", Syn::Scale, {18, 160}},
      {"moe_shw3", Syn::Fp8, {576, 5120}}, {"moe_shs3", Syn::Scale, {18, 160}}, {"moe_shw2", Syn::Fp8, {5120, 576}},
      {"moe_shs2", Syn::Scale, {160, 18}},
      // the vocabulary head's slice of a rank (32,320 rows) and its 8 input rows: the weight as Wbf, one row in 64 scaled by 64, so that
      // the tiles holding it span more than 16 exponents (kept raw) and the rest are coded: both of the coded head's paths run
      {"head_w", Syn::Head, {32320, 5120}}, {"head_x", Syn::Act, {8, 5120}}};
  const std::string path = g_dir + "/" + name + ".npy";
  if (FILE* f = fopen(path.c_str(), "rb")) {
    fclose(f);
    g_file_used += " " + name;
    return L(name);
  }
  const SynSpec* sp = nullptr;
  for (const SynSpec& c : specs) if (name == c.name) sp = &c;
  if (!sp) die("test_kernels rg: no file %s and no synthetic stand-in", path.c_str());
  g_syn_used += " " + name;
  Npy n;
  n.shape = sp->shape;
  const size_t cnt = n.count();
  uint32_t h = 2166136261u;
  for (char c : name) h = (h ^ (uint8_t)c) * 16777619u;
  // The generator's bits 8..10 (what `h >> 8` leaves for % 8 and & 7) repeat every 2,048 draws. wo_b's weight row takes 3 x 2,048 draws, so
  // every one of its 5,120 rows was the same row (and wo_b_s repeated every 32 rows): 33 distinct outputs, the sums' order invisible
  // after the bf16 rounding. wo_b's stand-ins take bits 16.. instead (period 65,536: every row differs). The other names keep their
  // bytes (recorded runs of the other sections used them).
  const int rshift = name.compare(0, 4, "wo_b") == 0 ? 16 : 8;
  auto rnd = [&]() { h = h * 1664525u + 1013904223u; return h >> rshift; };
  if (sp->kind == Syn::Fp8 || sp->kind == Syn::Scale) {
    n.descr = "|u1";
    n.data.resize(cnt);
    for (size_t i = 0; i < cnt; ++i)
      n.data[i] = sp->kind == Syn::Scale ? (uint8_t)(118 + rnd() % 8) : (uint8_t)(((rnd() & 1) << 7) | ((4 + rnd() % 8) << 3) | (rnd() & 7));
  } else {
    n.descr = "<u2";
    n.data.resize(cnt * 2);
    uint16_t* d = reinterpret_cast<uint16_t*>(n.data.data());
    for (size_t i = 0; i < cnt; ++i) {
      float v = (float)(rnd() % 20001) / 10000.f - 1.f;  // [-1, 1]
      if (sp->kind == Syn::Act) v = v * 2.f * (rnd() % 97 == 0 ? 8.f : 1.f);
      if (sp->kind == Syn::Norm) v = 1.f + 0.5f * v;
      if (sp->kind == Syn::Wbf || sp->kind == Syn::Head) v *= 0.06f;
      if (sp->kind == Syn::Head && (i / sp->shape[1]) % 64 == 0) v *= 64.f;
      uint32_t u;
      memcpy(&u, &v, 4);
      d[i] = (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);  // round to nearest even
    }
  }
  return n;
}

// exact shared steps: the row-group kernels (17..64 rows, the weights read once) against the 1..8-row kernels, row by row and bit
// for bit, at 9 / 16 / 17 / 32 / 48 / 64 rows; the RMSNorm in the fused kernels' order (DSGB10_NORM_EXACT) against the fused
// kernels' normed rows; and the kernels' time against the wide (prefill) kernels and the 16-row kernels in groups.
// Inputs: the reference folder's files where it has them (a file is read when it is there); otherwise synthetic ones of the
// same dtype, shape and layout from a fixed seed (Lr below; the section prints which). Rows: the 8 given ones, rows 8.. the
// given row (5 r + 3) % 8 rotated by 32 r elements. The controls (a path that must differ) are in the RMSNorm part.
template <class T>
static std::vector<T> rows64(const T* h8, size_t cols, size_t unit = 32) {
  std::vector<T> v((size_t)kRgMax * cols);
  for (int r = 0; r < kRgMax; ++r) {
    const T* src = h8 + (size_t)(r < 8 ? r : (5 * r + 3) % 8) * cols;
    const size_t rot = r < 8 ? 0 : (unit * (size_t)r) % cols;
    for (size_t c = 0; c < cols; ++c) v[r * cols + c] = src[(c + rot) % cols];
  }
  return v;
}
template <class T>
static T* to_dev(const std::vector<T>& v) {
  T* d = dev_alloc<T>(v.size());
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
static int g_rg_reps = 0;  // TK_RG_REPS=1 (test_rg only, for the profiler): this many timed calls a TIME line, 0 = the callers' own
template <class F>
static double time_warm(F&& f, int reps = 20) {
  if (g_rg_reps) reps = g_rg_reps;
  f();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    CUDA_CHECK(cudaDeviceSynchronize());
    t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}
// TK_COLD=1 (test_rg only): every timed call starts with the L2 evicted. A 64 MiB scratch buffer is written on the call's
// stream (the L2 holds 24 MiB), then the call alone is timed between two CUDA events, median of 20.
static bool g_cold = false;
static uint8_t* g_evict = nullptr;
static constexpr size_t kEvictBytes = (size_t)64 << 20;
template <class F>
static double time_cold(F&& f, int reps = 20) {
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  f();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> t;
  if (!g_rg_reps) reps = std::max(reps, 20);
  else reps = g_rg_reps;
  for (int i = 0; i < reps; ++i) {
    CUDA_CHECK(cudaMemsetAsync(g_evict, i & 0xFF, kEvictBytes, 0));
    CUDA_CHECK(cudaEventRecord(e0, 0));
    f();
    CUDA_CHECK(cudaEventRecord(e1, 0));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    t.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}
template <class F>
static double time_ms(F&& f, int reps = 20) {
  return g_cold ? time_cold(f, reps) : time_warm(f, reps);
}
// TK_RG_ROWS=64 or 17,64 (test_rg only): only these row counts run, in the bit rows and the TIME lines. Unset: all.
static std::vector<int> g_rg_rows;
static bool rg_on(int m) { return m <= kRgMax && (g_rg_rows.empty() || std::find(g_rg_rows.begin(), g_rg_rows.end(), m) != g_rg_rows.end()); }
static void rg_verdict(const char* what, int m, size_t d) {
  g_fail += d != 0;
  printf("  %-44s M=%2d %s %zu outputs differ from the 8-row calls\n", what, m, d ? "FAIL" : "ok  ", d);
}
static const int kRgM[] = {9, 16, 17, 32, 48, 64, 65, 80, 81, 96, 97, 112, 113, 128};  // the ones past kRgMax are skipped (rg_on)

// rg: the exact shared steps' row-group kernels. Proves: each moe_rows output equals the 8-row calls' bit for bit (gq 0, 2, 4, raw and
// code scales); the shared expert's tasks launched on a second stream and joined before the down (phases 2 | 1 | 4) give the same bits
// as the single launch at 9..64 rows on every routing, and the same sequence without the shared launch does not (the control).
static void test_rg() {
  printf("row groups (exact wide): 9..64 rows against 8-row calls, bit for bit; times in ms (median of 20)\n");
  const char* env_cold = getenv("TK_COLD");
  g_cold = env_cold && env_cold[0] == '1';
  g_rg_rows.clear();
  g_rg_reps = 0;
  if (const char* e = getenv("TK_RG_REPS"); e && e[0]) g_rg_reps = std::max(1, atoi(e));
  if (const char* e = getenv("TK_RG_ROWS"); e && e[0])
    for (const char* p = e;;) {
      char* end;
      const long v = strtol(p, &end, 10);
      if (end == p || v < 1 || v > kRgMax || (*end && *end != ',')) die("test_kernels rg: TK_RG_ROWS=%s is not a comma list of row counts 1..%d", e, kRgMax);
      g_rg_rows.push_back((int)v);
      if (!*end) break;
      p = end + 1;
    }
  double evict_ms = 0;
  if (g_cold) {
    g_evict = dev_alloc<uint8_t>(kEvictBytes);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> t;
    for (int i = 0; i < 21; ++i) {
      CUDA_CHECK(cudaEventRecord(e0, 0));
      CUDA_CHECK(cudaMemsetAsync(g_evict, i & 0xFF, kEvictBytes, 0));
      CUDA_CHECK(cudaEventRecord(e1, 0));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      if (i) t.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    std::sort(t.begin(), t.end());
    evict_ms = t[t.size() / 2];
    printf("timing: TK_COLD=1, L2 evicted before every call (a %zu MiB write on the stream), the call alone between two events, median of 20; "
           "the eviction alone takes %.3f ms (not in any time below)\n", kEvictBytes >> 20, evict_ms);
  }
  {  // RMSNorm in the fused kernels' order (DSGB10_NORM_EXACT): the 9..64-row launches against the fused kernels' normed rows
    Npy nw = Lr("norm_w"), nx = Lr("norm_x"), w = Lr("wq_a_w"), sc = Lr("wq_a_s");
    const int K = nx.shape[1], N = w.shape[0];
    uint8_t *dwn = dev(w), *dwt = dev_alloc<uint8_t>((size_t)N * K), *ds = dev(sc);
    dsk::tile_fp8(dwn, dwt, N, K, 0);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(to_dev(rows64(nx.as<uint16_t>(), K)));
    auto* dnw = dev<__nv_bfloat16>(nw);
    auto *yref = dev_alloc<__nv_bfloat16>((size_t)kRgMax * K), *y2 = dev_alloc<__nv_bfloat16>((size_t)kRgMax * K);
    uint8_t *q = dev_alloc<uint8_t>((size_t)kRgMax * K), *qs = dev_alloc<uint8_t>((size_t)kRgMax * K / 32);
    dsk::GemvCfg cfg{1, 1, 8};
    cfg.tiled = true;
    const dsk::Fp8Seg seg{dwt, ds, dev_alloc<__nv_bfloat16>((size_t)kRgMax * N), N};
    for (int r0 = 0; r0 < kRgMax; r0 += 8)  // the reference: the fused kernel's normed rows, 8 rows a call
      dsk::gemv_fp8_norm(dx + (size_t)r0 * K, dnw, 1e-20f, 8, &seg, 1, K, cfg, 0, yref + (size_t)r0 * K);
    for (int m : kRgM) {
      if (!rg_on(m)) continue;
      CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)kRgMax * K * 2));
      dsk::rmsnorm(dx, dnw, m, K, 1e-20f, y2, q, qs, 0, 32 * cfg.wn * cfg.wk);
      rg_verdict("rmsnorm, the fused kernels' threads", m, diffd(y2, yref, (size_t)m * K));
    }
    CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)kRgMax * K * 2));
    dsk::rmsnorm(dx, dnw, 64, K, 1e-20f, y2, q, qs, 0, 0);  // the control: D / 8 threads, another order of the squares
    const size_t dc = diffd(y2, yref, (size_t)64 * K);
    g_fail += dc == 0;
    printf("  CONTROL rmsnorm, D / 8 threads    M=64 %s %zu outputs differ from the fused kernels' rows (must be > 0, or this section sees no difference)\n",
           dc ? "ok  " : "FAIL", dc);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dwn), cudaFree(dwt), cudaFree(ds), cudaFree(dx), cudaFree(dnw), cudaFree(yref), cudaFree(y2), cudaFree(q), cudaFree(qs), cudaFree(seg.y);
  }
  {  // FP8 GEMVs: wq_a + wkv in one launch (c8k), wo_b (c8), tiled; wq_b alone and with the indexer's wq_b as the second segment
     // (model.cu, the exact wide body: one gemv_fp8_rows launch with c8k = {1, 1, 8}, K 1,280, 8,192 + 4,096 rows a rank)
    struct Site { const char* name; int wk; std::vector<std::string> mats; std::string xname; bool slice_control = false; };
    for (const Site& sh : {Site{"wq_a + wkv", 8, {"wq_a", "wkv"}, "wq_a"}, Site{"wo_b", 16, {"wo_b"}, "wo_b"},
                           Site{"wq_b", 8, {"wq_b"}, "wq_b", true}, Site{"wq_b + ix", 8, {"wq_b", "ix_wq_b"}, "wq_b", true}}) {
      Npy x = Lr(sh.xname + "_x");
      const int K = x.shape[1], nseg = (int)sh.mats.size();
      std::vector<uint16_t> hx = rows64(x.as<uint16_t>(), K);
      std::fill(hx.begin() + (size_t)21 * K, hx.begin() + (size_t)22 * K, (uint16_t)0);  // a row of zeros (inside G 2, 3 and 4's live rows)
      auto* dx = reinterpret_cast<__nv_bfloat16*>(to_dev(hx));
      uint8_t *dq = dev_alloc<uint8_t>((size_t)kRgMax * K), *dqs = dev_alloc<uint8_t>((size_t)kRgMax * K / 32);
      dsk::act_quant(dx, kRgMax, K, dq, dqs, 0);
      dsk::Fp8Seg seg[2], ref[2], grp[2];
      std::vector<void*> frees;
      size_t wbytes = 0;
      for (int i = 0; i < nseg; ++i) {
        Npy w = Lr(sh.mats[i] + "_w"), sc = Lr(sh.mats[i] + "_s");
        const int N = w.shape[0];
        uint8_t *dwn = dev(w), *dwt = dev_alloc<uint8_t>((size_t)N * K), *ds = dev(sc);
        dsk::tile_fp8(dwn, dwt, N, K, 0);
        seg[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)kRgMax * N), N};
        ref[i] = {dwt, ds, dev_alloc<__nv_bfloat16>((size_t)kRgMax * N), N};
        frees.insert(frees.end(), {dwn, dwt, ds, seg[i].y, ref[i].y});
        wbytes += (size_t)N * K;
      }
      dsk::GemvCfg cfg{1, 1, sh.wk};
      cfg.tiled = true;
      for (int r0 = 0; r0 < kRgMax; r0 += 8) {  // the reference: 8-row calls
        for (int i = 0; i < nseg; ++i) grp[i] = ref[i], grp[i].y = ref[i].y + (size_t)r0 * ref[i].N;
        dsk::gemv_fp8_multi(dq + (size_t)r0 * K, dqs + (size_t)r0 * K / 32, 8, grp, nseg, K, cfg, 0);
      }
      for (int mt : {1, 2})
        for (int m : kRgM) {
          if (!rg_on(m)) continue;
          size_t d = 0;
          for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(seg[i].y, 0xFF, (size_t)kRgMax * seg[i].N * 2));
          dsk::GemvCfg cm = cfg;
          cm.mt = m > 16 ? mt : 1;
          dsk::gemv_fp8_rows(dq, dqs, m, seg, nseg, K, cm, 0);
          for (int i = 0; i < nseg; ++i) d += diffd(seg[i].y, ref[i].y, (size_t)m * seg[i].N);
          char what[64];
          snprintf(what, sizeof what, "%s mt=%d", sh.name, mt);
          rg_verdict(what, m, d);
        }
      {  // the slice-serial kernel (DSGB10_WIDE_EXACT_RS): the activation tile, then k_gemv_fp8_rs, against the 8-row calls
        // the tile's own test: untile(tile(x)) = x, dead rows zeros and the scale 127
        {
          const int P = K / 64, KB = K / 32;
          std::vector<uint8_t> hq((size_t)kRgMax * K), hs((size_t)kRgMax * KB);
          CUDA_CHECK(cudaMemcpy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hs.data(), dqs, hs.size(), cudaMemcpyDeviceToHost));
          size_t bad = 0, checked = 0;
          for (int m : {17, 24, 33, 49, 64, 65, 80, 81, 96, 97, 112, 113, 128}) {
            if (m > kRgMax) continue;
            const int G = (m + 15) / 16;
            uint8_t *dat = dev_alloc<uint8_t>(dsk::atile_bytes(K, kRgMax / 16)), *dsc = dev_alloc<uint8_t>(dsk::atile_scale_bytes(K));
            CUDA_CHECK(cudaMemset(dat, 0xAB, dsk::atile_bytes(K, kRgMax / 16)));
            CUDA_CHECK(cudaMemset(dsc, 0xAB, dsk::atile_scale_bytes(K)));
            dsk::atile_fp8(dq, dqs, m, K, dat, dsc, false, 0);
            std::vector<uint8_t> ha(dsk::atile_bytes(K, G)), hsc(dsk::atile_scale_bytes(K));
            CUDA_CHECK(cudaMemcpy(ha.data(), dat, ha.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hsc.data(), dsc, hsc.size(), cudaMemcpyDeviceToHost));
            std::vector<uint8_t> rq((size_t)16 * G * K, 0xEE);  // untile: every (row, byte) the tile holds
            for (int p = 0; p < P; ++p)
              for (int q = 0; q < G; ++q)
                for (int h = 0; h < 2; ++h)
                  for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3, off = 16 * (t & 1) + 8 * (t >> 1), kb = 2 * p + h;
                    const uint8_t* e = &ha[(((size_t)(p * G + q) * 2 + h) * 32 + lane) * 16];
                    for (int b = 0; b < 4; ++b) {
                      rq[(size_t)(16 * q + g) * K + kb * 32 + off + b] = e[b];
                      rq[(size_t)(16 * q + g + 8) * K + kb * 32 + off + b] = e[4 + b];
                      rq[(size_t)(16 * q + g) * K + kb * 32 + off + 4 + b] = e[8 + b];
                      rq[(size_t)(16 * q + g + 8) * K + kb * 32 + off + 4 + b] = e[12 + b];
                    }
                  }
            for (int r = 0; r < 16 * G; ++r)
              for (int k = 0; k < K; ++k, ++checked) bad += rq[(size_t)r * K + k] != (r < m ? hq[(size_t)r * K + k] : 0);
            for (int p = 0; p < P; ++p)
              for (int gs = 0; gs < 16; ++gs)
                for (int q = 0; q < (G > 4 ? 8 : 4); ++q)  // groups 4..7 (a call of 65 rows or more): the second block, 2 K bytes behind the first
                  for (int h = 0; h < 2; ++h, ++checked) {
                    const int row = 16 * q + gs;
                    const uint8_t want = q < G && row < m ? hs[(size_t)row * KB + 2 * p + h] : 127;
                    bad += hsc[(size_t)(q / 4) * 2 * K + ((size_t)(p * 16 + gs) * 4 + q % 4) * 2 + h] != want;
                  }
            cudaFree(dat), cudaFree(dsc);
          }
          g_fail += bad != 0;
          printf("  %-44s %s %zu of %zu bytes differ (untile(tile(x)) = x; dead rows zeros, scales 127)\n",
                 (std::string("tile ") + sh.name).c_str(), bad ? "FAIL" : "ok  ", bad, checked);
        }
        uint8_t *dat = dev_alloc<uint8_t>(dsk::atile_bytes(K, kRgMax / 16)), *dsc = dev_alloc<uint8_t>(dsk::atile_scale_bytes(K));
        // past 96 rows (7 and 8 groups) both pass forms: DSK_RS_PASS 3 and 4
        const int pass0 = dsk::rs_pass();
        for (int w : {4, 8, 16})
          for (int m : {17, 24, 32, 33, 48, 49, 63, 64, 65, 80, 81, 96, 97, 112, 113, 128})
           for (int pq : {3, 4}) {
            if (!rg_on(m) || (m <= 96 && pq == 4)) continue;
            if (m > 96) dsk::set_rs_pass(pq);
            for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(seg[i].y, 0xFF, (size_t)kRgMax * seg[i].N * 2));
            dsk::GemvCfg cm = cfg;
            cm.rs = w;
            dsk::atile_fp8(dq, dqs, m, K, dat, dsc, false, 0);
            dsk::gemv_fp8_rs(dat, dsc, m, seg, nseg, K, cm, 0);
            size_t d = 0, past = 0;
            for (int i = 0; i < nseg; ++i) {
              d += diffd(seg[i].y, ref[i].y, (size_t)m * seg[i].N);
              std::vector<uint16_t> hy((size_t)kRgMax * seg[i].N);  // a row past M stays unwritten (0xFFFF)
              CUDA_CHECK(cudaMemcpy(hy.data(), seg[i].y, hy.size() * 2, cudaMemcpyDeviceToHost));
              for (size_t k = (size_t)m * seg[i].N; k < hy.size(); ++k) past += hy[k] != 0xFFFF;
            }
            char what[64];
            if (m > 96) snprintf(what, sizeof what, "%s rs W=%d pass %d", sh.name, w, pq);
            else snprintf(what, sizeof what, "%s rs W=%d", sh.name, w);
            rg_verdict(what, m, d + past);
            if (w == 16 && (m == 64 || m == kRgMax)) {  // the same through gemv_fp8_rows (the tile in the scratch)
              for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(seg[i].y, 0xFF, (size_t)kRgMax * seg[i].N * 2));
              dsk::gemv_fp8_rows(dq, dqs, m, seg, nseg, K, cm, 0);
              size_t d2 = 0;
              for (int i = 0; i < nseg; ++i) d2 += diffd(seg[i].y, ref[i].y, (size_t)m * seg[i].N);
              snprintf(what, sizeof what, "%s rs via gemv_fp8_rows", sh.name);
              rg_verdict(what, m, d2);
            }
          }
        dsk::set_rs_pass(pass0);
        for (int ctl : {1, 2})  // RED controls: slice ends one step later; slices summed in reverse. Each must differ.
          for (int m : {33, 64, 96, 128}) {
            if (!rg_on(m) || sh.wk < 2) continue;
            for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(seg[i].y, 0xFF, (size_t)kRgMax * seg[i].N * 2));
            dsk::GemvCfg cm = cfg;
            cm.rs = 16;
            dsk::atile_fp8(dq, dqs, m, K, dat, dsc, false, 0);
            dsk::gemv_fp8_rs(dat, dsc, m, seg, nseg, K, cm, 0, ctl);
            size_t d = 0;
            for (int i = 0; i < nseg; ++i) d += diffd(seg[i].y, ref[i].y, (size_t)m * seg[i].N);
            g_fail += d == 0;
            printf("  CONTROL %-12s rs %-22s M=%2d %s %zu outputs differ from the 8-row calls (must be > 0, or these rows cannot fail)\n", sh.name,
                   ctl == 1 ? "slice ends +1 step" : "slices summed reversed", m, d ? "ok  " : "FAIL", d);
          }
        const int wrs = !strcmp(sh.name, "wq_a + wkv") ? 4 : 16;
        for (int m : {17, 32, 48, 64, 80, 96, 112, 128})
         for (int pq : {3, 4}) {
          if (!rg_on(m) || (m <= 96 && pq == 4)) continue;
          if (m > 96) dsk::set_rs_pass(pq);
          dsk::GemvCfg cm = cfg, cr = cfg;
          cm.rs = wrs;
          cr.rs = wrs;
          const double told = time_ms([&] { dsk::gemv_fp8_rows(dq, dqs, m, seg, nseg, K, cfg, 0); });
          const double tnew = time_ms([&] { dsk::gemv_fp8_rows(dq, dqs, m, seg, nseg, K, cm, 0); });
          const double tker = time_ms([&] { dsk::gemv_fp8_rs(dat, dsc, m, seg, nseg, K, cr, 0); });
          if (m > 96)
            printf("  TIME %-12s M=%2d pass %d: row-group kernel (two calls) %.3f | rs path (tile + kernel, W=%d) %.3f | rs kernel alone %.3f\n", sh.name,
                   m, pq, told, wrs, tnew, tker);
          else
            printf("  TIME %-12s M=%2d: row-group kernel %.3f | rs path (tile + kernel, W=%d) %.3f | rs kernel alone %.3f\n", sh.name, m, told, wrs, tnew, tker);
        }
        dsk::set_rs_pass(pass0);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(dat), cudaFree(dsc);
      }
      if (sh.slice_control) {  // control: the reference cut into half the slices must differ, or these rows cannot fail
        int mc = 0;
        for (int m : kRgM) mc = rg_on(m) ? m : mc;
        if (mc > 8) {
          dsk::GemvCfg cr = cfg;
          cr.wk = sh.wk / 2;
          dsk::Fp8Seg alt[2];
          for (int i = 0; i < nseg; ++i) {
            alt[i] = ref[i];
            alt[i].y = dev_alloc<__nv_bfloat16>((size_t)kRgMax * ref[i].N);
          }
          for (int r0 = 0; r0 < mc; r0 += 8) {
            for (int i = 0; i < nseg; ++i) grp[i] = alt[i], grp[i].y = alt[i].y + (size_t)r0 * alt[i].N;
            dsk::gemv_fp8_multi(dq + (size_t)r0 * K, dqs + (size_t)r0 * K / 32, std::min(8, mc - r0), grp, nseg, K, cr, 0);
          }
          for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(seg[i].y, 0xFF, (size_t)kRgMax * seg[i].N * 2));
          dsk::gemv_fp8_rows(dq, dqs, mc, seg, nseg, K, cfg, 0);
          size_t d = 0;
          for (int i = 0; i < nseg; ++i) d += diffd(seg[i].y, alt[i].y, (size_t)mc * seg[i].N);
          CUDA_CHECK(cudaDeviceSynchronize());
          for (int i = 0; i < nseg; ++i) cudaFree(alt[i].y);
          g_fail += d == 0;
          printf("  CONTROL %-12s wk=%d reference M=%2d %s %zu outputs differ from the row-group kernel at wk=%d (must be > 0, or these rows cannot fail)\n",
                 sh.name, cr.wk, mc, d ? "ok  " : "FAIL", d, sh.wk);
        }
      }
      // control, reported: the prefill GEMM against the 8-row calls (another order of sums; not a pass line)
      for (int m : {17, 64, 96, 128}) {
        if (!rg_on(m)) continue;
        for (int i = 0; i < nseg; ++i) CUDA_CHECK(cudaMemset(seg[i].y, 0xFF, (size_t)kRgMax * seg[i].N * 2));
        dsk::gemm_fp8_p(dq, dqs, m, seg, nseg, K, 0);
        size_t d = 0;
        for (int i = 0; i < nseg; ++i) d += diffd(seg[i].y, ref[i].y, (size_t)m * seg[i].N);
        printf("  control %-12s M=%2d: the prefill GEMM differs from the 8-row calls at %zu outputs\n", sh.name, m, d);
      }
      int last_m = 0;
      for (int m : {17, 32, 48, 64, 80, 96, 112, 128}) last_m = rg_on(m) ? m : last_m;
      for (int m : {17, 32, 48, 64, 80, 96, 112, 128}) {
        if (!rg_on(m)) continue;
        const double tw = time_ms([&] { dsk::gemm_fp8_p(dq, dqs, m, seg, nseg, K, 0); });
        const double tg = time_ms([&] {
          for (int r0 = 0; r0 < m; r0 += 16) {
            for (int i = 0; i < nseg; ++i) grp[i] = seg[i], grp[i].y = seg[i].y + (size_t)r0 * seg[i].N;
            dsk::gemv_fp8_multi(dq + (size_t)r0 * K, dqs + (size_t)r0 * K / 32, std::min(16, m - r0), grp, nseg, K, cfg, 0);
          }
        });
        const double tr = time_ms([&] { dsk::gemv_fp8_rows(dq, dqs, m, seg, nseg, K, cfg, 0); });
        const double t16 = time_ms([&] { dsk::gemv_fp8_multi(dq, dqs, 16, seg, nseg, K, cfg, 0); });
        printf("  TIME %-12s M=%2d (%.1f MB): wide GEMM %.3f | 16-row groups %.3f | row-group kernel %.3f | one 16-row call %.3f\n",
               sh.name, m, wbytes / 1048576.0, tw, tg, tr, t16);
        if (g_cold && !strcmp(sh.name, "wo_b") && m == last_m) {  // the instrument's own check: it must see the L2
          const double warm = time_warm([&] { dsk::gemv_fp8_rows(dq, dqs, m, seg, nseg, K, cfg, 0); });
          printf("  COLD CHECK   %-12s M=%2d: row-group kernel warm (20 calls back to back) %.3f | cold (L2 evicted) %.3f\n", sh.name, m, warm, tr);
        }
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      for (void* q : frees) cudaFree(q);
      cudaFree(dx), cudaFree(dq), cudaFree(dqs);
    }
  }
  {  // the gate (bf16 weights, fp32 logits), cgate {1, 1, 8}
    Npy gw = Lr("gate_w"), nx = Lr("norm_x");
    const int E = gw.shape[0], K = gw.shape[1];
    uint8_t *dgn = dev(gw), *dgt = dev_alloc<uint8_t>(gw.data.size());
    dsk::tile_fp8(dgn, dgt, E, 2 * K, 0);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(to_dev(rows64(nx.as<uint16_t>(), K)));
    float *l1 = dev_alloc<float>((size_t)kRgMax * E), *l2 = dev_alloc<float>((size_t)kRgMax * E);
    const dsk::GemvCfg cfg{1, 1, 8};
    for (int r0 = 0; r0 < kRgMax; r0 += 8) dsk::gemv_bf16(dx + (size_t)r0 * K, 8, dgt, E, K, l1 + (size_t)r0 * E, nullptr, cfg, false, 0);
    for (int m : kRgM) {
      if (!rg_on(m)) continue;
      CUDA_CHECK(cudaMemset(l2, 0xFF, (size_t)kRgMax * E * 4));
      dsk::gemv_bf16_rows(dx, m, dgt, E, K, l2, cfg, 0);
      rg_verdict("gate", m, diffd(l1, l2, (size_t)m * E));
    }
    for (int m : {17, 32, 48, 64, 80, 96, 112, 128}) {
      if (!rg_on(m)) continue;
      const double tw = time_ms([&] { dsk::gemm_bf16_p(dx, m, dgt, E, K, l2, 0); });
      const double tg = time_ms([&] {
        for (int r0 = 0; r0 < m; r0 += 16)
          dsk::gemv_bf16(dx + (size_t)r0 * K, std::min(16, m - r0), dgt, E, K, l2 + (size_t)r0 * E, nullptr, cfg, false, 0);
      });
      const double tr = time_ms([&] { dsk::gemv_bf16_rows(dx, m, dgt, E, K, l2, cfg, 0); });
      printf("  TIME %-12s M=%2d (%.1f MB): wide GEMM %.3f | 16-row groups %.3f | row-group kernel %.3f\n", "gate", m,
             gw.data.size() / 1048576.0, tw, tg, tr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dgn), cudaFree(dgt), cudaFree(dx), cudaFree(l1), cudaFree(l2);
  }
  {  // wo_a with its act_quant, cwoa {1, 4, 4}
    Npy w = Lr("woa_w"), sc = Lr("woa_s"), x = Lr("woa_x");
    const int N = w.shape[0], K = w.shape[1], G = x.shape[1] / K;
    uint8_t *dw = dev(w), *ds = dev(sc), *dwt = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, dwt, N, K, 0);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(to_dev(rows64(x.as<uint16_t>(), (size_t)G * K)));
    auto *y1 = dev_alloc<__nv_bfloat16>((size_t)kRgMax * N), *y2 = dev_alloc<__nv_bfloat16>((size_t)kRgMax * N);
    auto *q1 = dev_alloc<uint8_t>((size_t)kRgMax * N), *s1 = dev_alloc<uint8_t>((size_t)kRgMax * N / 32);
    auto *q2 = dev_alloc<uint8_t>((size_t)kRgMax * N), *s2 = dev_alloc<uint8_t>((size_t)kRgMax * N / 32);
    const dsk::GemvCfg cfg{1, 4, 4};
    const size_t ldx = (size_t)G * K;
    for (int r0 = 0; r0 < kRgMax; r0 += 8)
      dsk::gemv_woa(dx + r0 * ldx, 8, dwt, ds, N, K, N / G, y1 + (size_t)r0 * N, cfg, false, 0, q1 + (size_t)r0 * N,
                    s1 + (size_t)r0 * N / 32);
    for (int m : kRgM) {
      if (!rg_on(m)) continue;
      CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)kRgMax * N * 2));
      CUDA_CHECK(cudaMemset(q2, 0xFF, (size_t)kRgMax * N));
      CUDA_CHECK(cudaMemset(s2, 0xFF, (size_t)kRgMax * N / 32));
      dsk::gemv_woa_rows(dx, m, dwt, ds, N, K, N / G, y2, cfg, 0, q2, s2);
      rg_verdict("wo_a + act_quant", m,
                 diffd(y1, y2, (size_t)m * N) + diffd(q1, q2, (size_t)m * N) + diffd(s1, s2, (size_t)m * N / 32));
    }
    for (int m : {17, 32, 48, 64, 80, 96, 112, 128}) {
      if (!rg_on(m)) continue;
      const double tw = time_ms([&] { dsk::gemm_woa_p(dx, m, dwt, ds, N, K, N / G, nullptr, q2, s2, 0); });
      const double tg = time_ms([&] {
        for (int r0 = 0; r0 < m; r0 += 16)
          dsk::gemv_woa(dx + r0 * ldx, std::min(16, m - r0), dwt, ds, N, K, N / G, nullptr, cfg, false, 0, q2 + (size_t)r0 * N,
                        s2 + (size_t)r0 * N / 32);
      });
      const double tr = time_ms([&] { dsk::gemv_woa_rows(dx, m, dwt, ds, N, K, N / G, nullptr, cfg, 0, q2, s2); });
      printf("  TIME %-12s M=%2d (%.1f MB): wide GEMM %.3f | 16-row groups %.3f | row-group kernel %.3f\n", "wo_a", m,
             w.data.size() / 1048576.0, tw, tg, tr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw), cudaFree(ds), cudaFree(dwt), cudaFree(dx), cudaFree(y1), cudaFree(y2), cudaFree(q1), cudaFree(s1), cudaFree(q2), cudaFree(s2);
  }
  {  // the MoE: a pool of 128 random experts and the reference's shared expert; four routings
    Npy x = Lr("moe_x");
    Npy shw1 = Lr("moe_shw1"), shs1 = Lr("moe_shs1"), shw3 = Lr("moe_shw3"), shs3 = Lr("moe_shs3");
    Npy shw2 = Lr("moe_shw2"), shs2 = Lr("moe_shs2");
    const int I = 576, D = x.shape[1];
    auto tile8 = [&](const Npy& w, int N, int K) {
      uint8_t *dw = dev(w), *t = dev_alloc<uint8_t>(w.data.size());
      dsk::tile_fp8(dw, t, N, K, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      cudaFree(dw);
      return (const uint8_t*)t;
    };
    constexpr int kPoolE = 128;
    const size_t w13 = (size_t)I * D / 2, s13 = (size_t)I * D / 32, w2b = (size_t)D * I / 2, s2b = (size_t)D * I / 32;
    dsk::MoeWeights pool{};
    pool.sh_w1 = tile8(shw1, I, D), pool.sh_s1 = dev(shs1);
    pool.sh_w3 = tile8(shw3, I, D), pool.sh_s3 = dev(shs3);
    pool.sh_w2 = tile8(shw2, D, I), pool.sh_s2 = dev(shs2);
    uint32_t rr = 2468;
    auto rnd = [&]() { rr = rr * 1664525u + 1013904223u; return rr >> 8; };
    // [kPoolE][per] scales, tiled: groups of 32 bytes. one_in 0: expert e's off the pair with p = (e % 12) / 11 (about half
    // the groups stay codable); one_in N: one group in N off the pair (the model's experts: 97.97 % coded)
    auto synth = [&](size_t per, uint32_t one_in) {
      std::vector<uint8_t> h(kPoolE * per);
      for (int e = 0; e < kPoolE; ++e)
        for (size_t gi = 0; gi < per / 32; ++gi) {
          uint8_t* grp = &h[e * per + gi * 32];
          for (int i = 0; i < 32; ++i) grp[i] = rnd() % 5 < 3 ? 120 : 121;
          if (one_in ? rnd() % one_in == 0 : rnd() % 11 < (uint32_t)(e % 12)) grp[rnd() % 32] = (uint8_t)(116 + rnd() % 4 + (rnd() & 1) * 6);
        }
      return (const uint8_t*)to_dev(h);
    };
    pool.w1 = dev_fill16(kPoolE * w13, 1), pool.s1 = synth(s13, 0);
    pool.w3 = dev_fill16(kPoolE * w13, 3), pool.s3 = synth(s13, 0);
    pool.w2 = dev_fill16(kPoolE * w2b, 5), pool.s2 = synth(s2b, 0);
    dsk::MoeWeights pool98 = pool;  // the same weights, the model's share of coded scale groups (taken from the F3a tree's test)
    pool98.s1 = synth(s13, 50), pool98.s3 = synth(s13, 50), pool98.s2 = synth(s2b, 50);
    auto with_code = [&](const dsk::MoeWeights& w, const char* name) {  // w with its scales' 1-bit code
      dsk::MoeWeights c = w;
      const size_t n13 = dsk::scale_code_words(kPoolE, I, D / 32), n2 = dsk::scale_code_words(kPoolE, D, I / 32);
      uint32_t* code = dev_alloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      const double f1 = dsk::scale_code(w.s1, kPoolE, I, D / 32, code, &b1, 0);
      const double f3 = dsk::scale_code(w.s3, kPoolE, I, D / 32, code + n13, &b3, 0);
      const double f2 = dsk::scale_code(w.s2, kPoolE, D, I / 32, code + 2 * n13, &b2, 0);
      c.c1 = {code, (uint32_t)b1 * 0x01010101u};
      c.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
      c.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
      printf("  %s: groups coded w1 %.1f %%, w3 %.1f %%, w2 %.1f %%\n", name, 100 * f1, 100 * f3, 100 * f2);
      return c;
    };
    const dsk::MoeWeights poolc = with_code(pool, "moe pool"), poolc98 = with_code(pool98, "moe pool98");
    // pool39: pool98 with w2's raw scale groups as the model's layer 39 has them (records/measure-all/04-ktests/f3-scales.txt, rank 0:
    // 86.93 % of its w2 groups coded, 43.07 % of its units (a tile's 9 groups) with a raw group, 8.71 % with more than four; layers 2-34:
    // 8.4-12.6 % and 0.00-0.57 %). A unit is heavy with p 0.087 (each group raw with p 0.75) or light (p 0.051): about 43 % / 8 %.
    // A raw group is a code group with one byte off the pair, as synth makes it. Its own generator: pool and pool98 keep their bytes.
    dsk::MoeWeights pool39 = pool98;
    {
      std::vector<uint8_t> h(kPoolE * s2b);
      uint32_t r39 = 3939;
      auto rn = [&]() { r39 = r39 * 1664525u + 1013904223u; return r39 >> 8; };
      size_t units = 0, flagged = 0, heavy = 0;
      for (size_t u = 0; u < kPoolE * s2b / 288; ++u) {
        const double pr = rn() % 1000 < 87 ? 0.75 : 0.051;
        int nraw = 0;
        for (int gi = 0; gi < 9; ++gi) {
          uint8_t* grp = &h[u * 288 + gi * 32];
          for (int i = 0; i < 32; ++i) grp[i] = rn() % 5 < 3 ? 120 : 121;
          if ((double)(rn() % 100000) < pr * 100000) grp[rn() % 32] = (uint8_t)(116 + rn() % 4 + (rn() & 1) * 6), ++nraw;
        }
        ++units, flagged += nraw > 0, heavy += nraw > 4;
      }
      pool39.s2 = (const uint8_t*)to_dev(h);
      printf("  moe pool39 (w2 as layer 39): %.2f %% of the units with a raw group, %.2f %% with more than four (layer 39: 43.07, 8.71)\n",
             100.0 * flagged / units, 100.0 * heavy / units);
    }
    const dsk::MoeWeights poolc39 = with_code(pool39, "moe pool39");
    // TK_DOWNF=1: of each routing only the F2 / F3 rows below (bits, controls, TIME-F); unset: they run with the rest
    const bool downf_only = getenv("TK_DOWNF") && !strcmp(getenv("TK_DOWNF"), "1");
    float *yf0 = dev_alloc<float>((size_t)kRgMax * D), *yf1 = dev_alloc<float>((size_t)kRgMax * D);
    auto* dx = reinterpret_cast<__nv_bfloat16*>(to_dev(rows64(x.as<uint16_t>(), D)));
    uint8_t *dq = dev_alloc<uint8_t>((size_t)kRgMax * D), *dqs = dev_alloc<uint8_t>((size_t)kRgMax * D / 32);
    dsk::act_quant(dx, kRgMax, D, dq, dqs, 0);
    uint8_t *ws8 = dev_alloc<uint8_t>(dsk::moe_workspace_bytes()), *wsr = dev_alloc<uint8_t>(dsk::moe_rows_workspace_bytes());
    CUDA_CHECK(cudaMemset(ws8, 0, dsk::moe_workspace_bytes()));
    uint8_t* wsp = dev_alloc<uint8_t>(dsk::moe_prefill_workspace_bytes(kRgMax, kPoolE));
    float *y1 = dev_alloc<float>((size_t)kRgMax * D), *y2 = dev_alloc<float>((size_t)kRgMax * D);
    int* didx = dev_alloc<int>(kRgMax * 6);
    float* dwts = dev_alloc<float>(kRgMax * 6);
    {  // k_moe_down_ra: what the compiler and the occupancy calculator say (the design wants 2 blocks an SM)
      for (int cs = 0; cs < 2; ++cs) {
        int regs = 0;
        size_t smem = 0;
        const int occ = dsk::moe_down_ra_blocks_per_sm(cs, &regs, &smem);
        printf("  k_moe_down_ra %s, the form of up to %d rows: %d registers a thread, %zu B of static shared memory a block, %d blocks an SM by cudaOccupancyMaxActiveBlocksPerMultiprocessor (128 threads)\n",
               cs ? "code" : "raw ", dsk::kMidWideRows, regs, smem, occ);
        // two blocks an SM at every row count of up to 96 (80 and 96 share the 96-row kernel), in every build: a 128 build takes its
        // one-block form only for calls of 97 to 128 rows
        g_fail += occ < 2;
      }
      for (int f = 1; f <= 3; ++f) {  // F2, F3 and both: the same two blocks an SM, and no spills
        int regs = 0;
        size_t local = 0;
        const int occ = dsk::moe_down_f_blocks_per_sm(f, &regs, &local);
        const bool ok = occ >= 2 && local == 0;
        g_fail += !ok;
        printf("  k_moe_down_ra code NCH 4 + %s: %d registers a thread, %zu B local a thread, %d blocks an SM %s\n",
               f == 1 ? "F2" : f == 2 ? "F3" : "F2 + F3", regs, local, occ, ok ? "ok" : "FAIL (2 blocks, 0 B local wanted)");
      }
    }
    const char* rname[] = {"moe spread", "moe shared", "moe same 6", "moe copy-like", "moe serving-like", "moe odd union"};
    // Routing 4, serving-like (a MODEL, not a capture): every row picks 6 DISTINCT experts out of the pool's 128, each draw from a
    // popularity curve p(rank) ~ (rank + 1)^-0.75 (a fixed LCG, rank r = expert (37 r + 5) % 128), so that rows overlap the way a
    // router's rows do. The 0.75 was chosen by a host simulation to give a union of about 107 experts at 64 rows, the figure
    // DESIGN.md 13.3 gives for serving (ESTIMATED there, interpolated); the union the run really has is printed on every line.
    std::vector<int> serving(kRgMax * 6);
    {
      double cdf[kPoolE], tot = 0;
      for (int r = 0; r < kPoolE; ++r) cdf[r] = (tot += std::pow(r + 1.0, -0.75));
      uint32_t sr = 77031;
      for (int r = 0; r < kRgMax; ++r)
        for (int k = 0; k < 6; ++k)
          for (;;) {
            sr = sr * 1664525u + 1013904223u;
            const double u = (double)(sr >> 8) / 16777216.0 * tot;
            const int rank = (int)(std::lower_bound(cdf, cdf + kPoolE, u) - cdf);
            const int ex = (37 * std::min(rank, kPoolE - 1) + 5) % kPoolE;
            bool dup = false;
            for (int j = 0; j < k; ++j) dup |= serving[r * 6 + j] == ex;
            if (!dup) {
              serving[r * 6 + k] = ex;
              break;
            }
          }
    }
    // TK_ONEROW=1: the single request's MoE and nothing else of this test. dsk::moe at ONE row (the engine's variant 0 to 8 rows,
    // on the code, pool98) for the serving-like row's 6 experts and for 6 spread ones: TIME-1 lines (median of 20; TK_COLD=1: L2
    // evicted before each call). The first call (serving-like, before any timing) is the one a profiler takes (ncu
    // --launch-skip 0 --launch-count 1 on k_moe_up or k_moe_down). Then the test returns.
    if (const char* e1 = getenv("TK_ONEROW"); e1 && e1[0] == '1') {
      // the engine's MoeCfg for m rows (model.cu): down variant 2 at one row (k_moe_down<4, 1>), with DSK_AMOE's carveout; 4 above
      auto ecfg = [](int m) {
        dsk::MoeCfg c{};
        c.down = m == 1 ? 2 : 4;
        if (m == 1 && dsk::amoe_on()) c.carveout = 100;
        return c;
      };
      for (int rr = 0; rr < 2; ++rr) {
        std::vector<int> hi(6);
        std::vector<float> hw(6);
        for (int k = 0; k < 6; ++k) hi[k] = rr == 0 ? serving[k] : (k * 37 + 11) % kPoolE, hw[k] = 0.05f + 0.15f * k;
        CUDA_CHECK(cudaMemcpy(didx, hi.data(), 6 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwts, hw.data(), 6 * 4, cudaMemcpyHostToDevice));
        dsk::moe(dq, dqs, 1, didx, dwts, poolc98, ws8, y1, ecfg(1), 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const double t = time_ms([&] { dsk::moe(dq, dqs, 1, didx, dwts, poolc98, ws8, y1, ecfg(1), 0); }, 20);
        printf("  TIME-1 %-16s M= 1 (6 experts + shared, pool98 code, %s): moe one row %.4f ms\n", rr ? "moe spread" : "moe serving-like",
               g_cold ? "cold" : "warm", t);
      }
      // HASH-1: the decode path's outputs at 1..8 rows (the serving-like rows' picks; raw and code scales), FNV-1a over the y bytes.
      // A build that changes the decode kernels must print the same hashes as the build before it: the rows above time it, these
      // check its bits (rg's own reference is these kernels, so it cannot).
      CUDA_CHECK(cudaMemcpy(didx, serving.data(), kRgMax * 6 * 4, cudaMemcpyHostToDevice));
      {
        std::vector<float> hw(kRgMax * 6);
        for (int i = 0; i < kRgMax * 6; ++i) hw[i] = 0.05f + 0.9f * (float)((i * 7919) % 101) / 101.f;
        CUDA_CHECK(cudaMemcpy(dwts, hw.data(), kRgMax * 6 * 4, cudaMemcpyHostToDevice));
      }
      for (int cs = 0; cs < 2; ++cs) {
        printf("  HASH-1 %s:", cs ? "code" : "raw ");
        for (int m = 1; m <= 8; ++m) {
          CUDA_CHECK(cudaMemset(y1, 0xFF, (size_t)8 * D * 4));
          dsk::moe(dq, dqs, m, didx, dwts, cs ? poolc98 : pool98, ws8, y1, ecfg(m), 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<uint8_t> hy((size_t)m * D * 4);
          CUDA_CHECK(cudaMemcpy(hy.data(), y1, hy.size(), cudaMemcpyDeviceToHost));
          uint64_t hsh = 1469598103934665603ull;
          for (uint8_t b : hy) hsh = (hsh ^ b) * 1099511628211ull;
          printf(" M=%d %016llx", m, (unsigned long long)hsh);
        }
        printf("\n");
      }
      {  // the control: one routing weight times 1.5 must change the one-row hash, or the hashes above cannot fail (one ulp is not:
         // the expert outputs are rounded to bf16, so it can vanish)
        auto hash1 = [&](float w0) {
          float hw0 = w0;
          CUDA_CHECK(cudaMemcpy(dwts, &hw0, 4, cudaMemcpyHostToDevice));
          dsk::moe(dq, dqs, 1, didx, dwts, poolc98, ws8, y1, ecfg(1), 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<uint8_t> hy((size_t)D * 4);
          CUDA_CHECK(cudaMemcpy(hy.data(), y1, hy.size(), cudaMemcpyDeviceToHost));
          uint64_t hsh = 1469598103934665603ull;
          for (uint8_t b : hy) hsh = (hsh ^ b) * 1099511628211ull;
          return hsh;
        };
        const float w0 = 0.05f;  // hw[0] above
        const uint64_t a = hash1(w0), b = hash1(1.5f * w0);
        g_fail += a == b;
        printf("  CONTROL HASH-1 code M=1, one routing weight x 1.5: %s (%016llx against %016llx)\n", a != b ? "ok   differs" : "FAIL same",
               (unsigned long long)b, (unsigned long long)a);
        hash1(w0);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      return;
    }
    // routing 5: 39 experts (an ODD union: the shared half-units of k_moe_down_ra then straddle the old kernel's rounds); bit rows only
    for (int routing = 0; routing < 6; ++routing) {
      std::vector<int> hi(kRgMax * 6);
      std::vector<float> hw(kRgMax * 6);
      for (int r = 0; r < kRgMax; ++r)
        for (int k = 0; k < 6; ++k) {
          const int i = r * 6 + k;
          hi[i] = routing == 0 ? (i * 37 + 11) % kPoolE : routing == 1 ? (r * 3 + k * 5) % 40 : routing == 2 ? (k * 9 + 1) % 40
                  : routing == 3 ? (k < 4 ? k * 11 + 2 : 40 + 20 * (k - 4) + r / 5) : routing == 4 ? serving[i] : (r * 3 + k * 5) % 39;
          hw[i] = 0.05f + 0.9f * (float)((i * 7919) % 101) / 101.f;
        }
      CUDA_CHECK(cudaMemcpy(didx, hi.data(), kRgMax * 6 * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dwts, hw.data(), kRgMax * 6 * 4, cudaMemcpyHostToDevice));
      std::vector<int> un(hi);
      std::sort(un.begin(), un.end());
      const size_t nun = std::unique(un.begin(), un.end()) - un.begin();
      for (int r0 = 0; r0 < kRgMax; r0 += 8)  // the reference: 8-row calls (the engine's variants: up 0, down 4)
        dsk::moe(dq + (size_t)r0 * D, dqs + (size_t)r0 * D / 32, 8, didx + r0 * 6, dwts + r0 * 6, pool, ws8, y1 + (size_t)r0 * D,
                 dsk::MoeCfg{}, 0);
      // F2 / F3 (DSK_DOWN_F2 / DSK_DOWN_F3: k_moe_down_ra's NCH 4 form with the shared half-units first, with a unit's raw scale groups in
      // one batch, and both) against the NCH 4 form as served, bit for bit over the whole y: code scales, pools 51 % / 98 % / layer 39's
      // raw groups, every row count, the 4- and 7-warp forms past 96 rows. Proof that the form ran: moe_down_f_launches(f) grows by one.
      // Controls that must differ: F2 with the shared outputs never added (every pool); F3 with its later raw groups one group late (the
      // pools with units of more than four raw groups: pool51, pool39; on pool98 it is reported, as it may find none).
      {
        const dsk::MoeWeights* PF[3] = {&poolc, &poolc98, &poolc39};
        const char* pfn[3] = {"pool51", "pool98", "pool39"};
        const int a0 = dsk::moe_down_async(), n0 = dsk::moe_down_nch(), w0 = dsk::down128_warps(), f0 = dsk::moe_down_f();
        auto down = [&](const dsk::MoeWeights& pw, int m, float* yo) {
          CUDA_CHECK(cudaMemset(yo, 0xFF, (size_t)kRgMax * D * 4));
          CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
          dsk::moe_rows(dq, dqs, m, didx, dwts, pw, wsr, yo, 0, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
        };
        dsk::set_moe_down_async(1), dsk::set_moe_down_nch(4);
        for (int pi = 0; pi < 3; ++pi)
          for (int m : kRgM) {
            if (!rg_on(m)) continue;
            for (int w128 : {4, 7}) {
              if (w128 == 7 && m <= 96) continue;
              dsk::set_down128_warps(w128);
              dsk::set_moe_down_f(0);
              down(*PF[pi], m, yf0);  // the served NCH 4 form
              for (int f : {1, 2, 3, 5, 10}) {
                dsk::set_moe_down_f(f);
                const size_t l0 = dsk::moe_down_f_launches(f & 3);
                down(*PF[pi], m, yf1);
                const bool ran = dsk::moe_down_f_launches(f & 3) == l0 + 1;
                const size_t d = diffd(yf0, yf1, (size_t)m * D);
                char what[112];
                snprintf(what, sizeof what, "%s (union %zu) NCH 4 + %s %s%s", rname[routing], nun,
                         f == 1 ? "F2" : f == 2 ? "F3" : f == 3 ? "F2 + F3" : f == 5 ? "F2 CONTROL" : "F3 CONTROL", pfn[pi],
                         m > 96 ? (w128 == 7 ? " 7 warps" : " 4 warps") : "");
                if (f <= 3) {
                  g_fail += d != 0 || !ran;
                  printf("  %-56s M=%3d %s %zu outputs differ from NCH 4 (served)%s\n", what, m, d || !ran ? "FAIL" : "ok  ", d,
                         ran ? "" : ", and the form did not run");
                } else {
                  const bool must = f == 5 || pi != 1;
                  g_fail += !ran || (must && d == 0);
                  printf("  %-56s M=%3d %s %zu outputs differ from NCH 4 (%s)\n", what, m,
                         !ran ? "FAIL" : d ? "ok  " : must ? "FAIL" : "void", d, must ? "must be > 0, or the rows above cannot fail" : "reported");
                }
              }
            }
          }
        // TIME-F: the down kernel alone (phase 4, after a whole call fills the workspace), us, median of 20 (TK_COLD=1: L2 evicted before
        // each call); NCH 4 as served, F2, F3, both, NCH 4 again (the null); past 96 rows the served 7-warp form. Spread and serving-like
        // routes, pool98 (the model's coded share) and pool39 (layer 39's raw groups).
        if (routing == 0 || routing == 4)
          for (int pi : {1, 2})
            for (int m : {17, 32, 48, 64, 80, 96, 112, 128}) {
              if (!rg_on(m)) continue;
              dsk::set_down128_warps(7);
              dsk::set_moe_down_f(0);
              dsk::moe_rows(dq, dqs, m, didx, dwts, *PF[pi], wsr, yf0, 0, 0);
              CUDA_CHECK(cudaDeviceSynchronize());
              double t[5];
              const int fs[5] = {0, 1, 2, 3, 0};
              for (int k = 0; k < 5; ++k) {
                dsk::set_moe_down_f(fs[k]);
                t[k] = 1000.0 * time_ms([&] { dsk::moe_rows(dq, dqs, m, didx, dwts, *PF[pi], wsr, yf0, 0, 0, 4); }, 20);
              }
              printf("  TIME-F %-17s M=%3d (union %zu, %s code, %s): down alone, NCH 4 %.1f us | F2 %.1f (%+.1f) | F3 %.1f (%+.1f) |"
                     " F2 + F3 %.1f (%+.1f) | NCH 4 again %.1f (null %+.1f)\n", rname[routing], m, nun, pfn[pi], g_cold ? "cold" : "warm",
                     t[0], t[1], t[1] - t[0], t[2], t[2] - t[0], t[3], t[3] - t[0], t[4], t[4] - t[0]);
            }
        dsk::set_moe_down_f(f0), dsk::set_down128_warps(w0), dsk::set_moe_down_nch(n0), dsk::set_moe_down_async(a0);
        CUDA_CHECK(cudaDeviceSynchronize());
      }
      if (downf_only) continue;
      for (int cs = 0; cs < 2; ++cs)
        for (int gq : {0, 2, 4})
          for (int m : kRgM) {
            if (!rg_on(m)) continue;
            CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)kRgMax * D * 4));
            CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
            dsk::moe_rows(dq, dqs, m, didx, dwts, cs ? poolc : pool, wsr, y2, 0, gq);
            char what[64];
            snprintf(what, sizeof what, "%s (union %zu) gq=%d %s", rname[routing], nun, gq, cs ? "code" : "raw");
            rg_verdict(what, m, diffd(y1, y2, (size_t)m * D));
          }
      // The shared expert's tasks as their own launch on a second stream (DSGB10_WIDE_EXACT_SH): phases 2 on the side stream, the
      // routed up (phases 1) on the main one, the join, then the down (phases 4), against the 8-row calls and against the single
      // launch (phases 7). Every output must be equal bit for bit, with the weights of both scale paths and every routing here.
      // Its control: the same sequence with the shared launch skipped (the workspace holds 0xAB there) must differ.
      for (int cs = 0; cs < 2; ++cs)
        for (int m : kRgM) {
          if (!rg_on(m)) continue;
          const dsk::MoeWeights& pw = cs ? poolc : pool;
          for (int skip = 0; skip < 2; ++skip) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemset(y2, 0xFF, (size_t)kRgMax * D * 4));
            CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
            // the memsets run on the legacy stream, which the non-blocking streams below do not wait for: finish them first, or
            // the 0xAB fill can land after the shared launch has written its slots
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaStream_t sm, ss;
            cudaEvent_t evf, evj;
            CUDA_CHECK(cudaStreamCreateWithFlags(&sm, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&evf, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&evj, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(evf, sm));
            CUDA_CHECK(cudaStreamWaitEvent(ss, evf, 0));
            if (!skip) dsk::moe_rows(dq, dqs, m, nullptr, nullptr, pw, wsr, y2, ss, 0, 2);  // the shared tasks, no route read
            CUDA_CHECK(cudaEventRecord(evj, ss));
            dsk::moe_rows(dq, dqs, m, didx, dwts, pw, wsr, y2, sm, 0, 1);  // the routed tasks
            CUDA_CHECK(cudaStreamWaitEvent(sm, evj, 0));
            dsk::moe_rows(dq, dqs, m, didx, dwts, pw, wsr, y2, sm, 0, 4);  // the down
            CUDA_CHECK(cudaStreamSynchronize(sm));
            const size_t d = diffd(y1, y2, (size_t)m * D);
            char what[80];
            if (!skip) {
              snprintf(what, sizeof what, "%s (union %zu) shared on a side stream %s", rname[routing], nun, cs ? "code" : "raw");
              rg_verdict(what, m, d);
            } else {  // the control: without the shared launch the sums lack the shared expert, so the outputs must differ
              g_fail += d == 0;
              printf("  control: %-34s M=%2d %s (shared launch skipped: %zu outputs differ, they must)\n", rname[routing], m,
                     d ? "ok  " : "FAIL", d);
            }
            CUDA_CHECK(cudaEventDestroy(evf));
            CUDA_CHECK(cudaEventDestroy(evj));
            CUDA_CHECK(cudaStreamDestroy(sm));
            CUDA_CHECK(cudaStreamDestroy(ss));
          }
        }
      // k_moe_down_ra (DSK_MOE_DOWN=1; the setter's 1) against (1) k_moe_down_rg on the same inputs and (2) the 8-row calls, bit for bit,
      // with both pools (51 % and 98 % of the scale groups coded), raw and code scales, gq 0 / 2 / 4, every row count, and with Fix 1's
      // phases (the shared launch on a side stream, the routed up, the join, the down). The controls (setter 2: a tile's routed experts
      // summed in descending order; 3: no bf16 rounding of a unit's output) must differ from k_moe_down_rg, or these rows cannot fail.
      {
        float *y3 = dev_alloc<float>((size_t)kRgMax * D), *y1b = dev_alloc<float>((size_t)kRgMax * D), *y4 = dev_alloc<float>((size_t)kRgMax * D);
        for (int r0 = 0; r0 < kRgMax; r0 += 8)  // the 98 % pool's 8-row reference
          dsk::moe(dq + (size_t)r0 * D, dqs + (size_t)r0 * D / 32, 8, didx + r0 * 6, dwts + r0 * 6, pool98, ws8, y1b + (size_t)r0 * D,
                   dsk::MoeCfg{}, 0);
        float* YR[2] = {y1, y1b};
        const dsk::MoeWeights* PW[2][2] = {{&pool, &poolc}, {&pool98, &poolc98}};
        const char* pname[2] = {"pool51", "pool98"};
        for (int pi = 0; pi < 2; ++pi)
          for (int cs = 0; cs < 2; ++cs)
            for (int gq : {0, 2, 4})
              for (int m : kRgM) {
                if (!rg_on(m)) continue;
                for (int ra = 0; ra < 2; ++ra) {
                  dsk::set_moe_down_async(ra);
                  CUDA_CHECK(cudaMemset(ra ? y3 : y2, 0xFF, (size_t)kRgMax * D * 4));
                  CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
                  dsk::moe_rows(dq, dqs, m, didx, dwts, *PW[pi][cs], wsr, ra ? y3 : y2, 0, gq);
                }
                char what[96];
                snprintf(what, sizeof what, "%s (union %zu) ra gq=%d %s %s", rname[routing], nun, gq, cs ? "code" : "raw", pname[pi]);
                rg_verdict(what, m, diffd(YR[pi], y3, (size_t)m * D));
                const size_t dold = diffd(y2, y3, (size_t)m * D);
                g_fail += dold != 0;
                if (dold) printf("  %-44s M=%2d FAIL %zu outputs differ from k_moe_down_rg\n", what, m, dold);
                if (cs) {  // NCH 1 (DSGB10_DOWN_NCH=1: one bulk copy a unit, the code words a unit ahead, the pass's operands in form 3) and NCH 3 + D2 (DSGB10_DOWN_NCH=4: today's three copies, the pass's operands in form 3) against the 8-row calls, k_moe_down_rg and NCH 3, over the whole y
                  for (int nch : {1, 4}) {
                    dsk::set_moe_down_async(1);
                    dsk::set_moe_down_nch(nch);
                    CUDA_CHECK(cudaMemset(y4, 0xFF, (size_t)kRgMax * D * 4));
                    CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
                    dsk::moe_rows(dq, dqs, m, didx, dwts, *PW[pi][cs], wsr, y4, 0, gq);
                    dsk::set_moe_down_nch(3);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    char what1[112];
                    snprintf(what1, sizeof what1, "%s %s", what, nch == 1 ? "NCH 1" : "NCH 3 + D2");
                    rg_verdict(what1, m, diffd(YR[pi], y4, (size_t)m * D));
                    const size_t d3 = diffd(y3, y4, (size_t)m * D), drg = diffd(y2, y4, (size_t)m * D);
                    g_fail += d3 != 0 || drg != 0;
                    if (d3 || drg) printf("  %-44s M=%2d FAIL %zu outputs differ from NCH 3, %zu from k_moe_down_rg\n", what1, m, d3, drg);
                  }
                }
              }
        for (int pi = 0; pi < 2; ++pi)
          for (int cs = 0; cs < 2; ++cs)
            for (int m : kRgM) {  // Fix 1's phases
              if (!rg_on(m)) continue;
              dsk::set_moe_down_async(1);
              CUDA_CHECK(cudaDeviceSynchronize());
              CUDA_CHECK(cudaMemset(y3, 0xFF, (size_t)kRgMax * D * 4));
              CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
              CUDA_CHECK(cudaDeviceSynchronize());
              cudaStream_t sm, ss;
              cudaEvent_t evf, evj;
              CUDA_CHECK(cudaStreamCreateWithFlags(&sm, cudaStreamNonBlocking));
              CUDA_CHECK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));
              CUDA_CHECK(cudaEventCreateWithFlags(&evf, cudaEventDisableTiming));
              CUDA_CHECK(cudaEventCreateWithFlags(&evj, cudaEventDisableTiming));
              CUDA_CHECK(cudaEventRecord(evf, sm));
              CUDA_CHECK(cudaStreamWaitEvent(ss, evf, 0));
              dsk::moe_rows(dq, dqs, m, nullptr, nullptr, *PW[pi][cs], wsr, y3, ss, 0, 2);
              CUDA_CHECK(cudaEventRecord(evj, ss));
              dsk::moe_rows(dq, dqs, m, didx, dwts, *PW[pi][cs], wsr, y3, sm, 0, 1);
              CUDA_CHECK(cudaStreamWaitEvent(sm, evj, 0));
              dsk::moe_rows(dq, dqs, m, didx, dwts, *PW[pi][cs], wsr, y3, sm, 0, 4);
              CUDA_CHECK(cudaStreamSynchronize(sm));
              char what[96];
              snprintf(what, sizeof what, "%s (union %zu) ra shared on a side stream %s %s", rname[routing], nun, cs ? "code" : "raw", pname[pi]);
              rg_verdict(what, m, diffd(YR[pi], y3, (size_t)m * D));
              CUDA_CHECK(cudaEventDestroy(evf));
              CUDA_CHECK(cudaEventDestroy(evj));
              CUDA_CHECK(cudaStreamDestroy(sm));
              CUDA_CHECK(cudaStreamDestroy(ss));
            }
        // the 128-row form 2 of k_moe_down_ra (DSK_DOWN128=7: 7 warps a block) against the 8-row calls and against form 1 (4 warps a block)
        // at every row count past 96, both pools, raw and code scales, NCH 3 and the served NCH 4 (code scales)
        // Proof that form 2 ran: the launches of the 7-warp kernel (dsk::down128_form2_launches) grow by one in each form-2 call and not
        // in a form-1 call; and its control (CTL 2: no bf16 rounding, the same 7-warp launch) must differ from it. TK_RG_FORM2_OFF=1 (the
        // proof's RED, a test switch) asks form 1 where form 2 is meant: the launch lines must then fail.
        if (dsk::kWideRows > 96) {
          const int w0 = dsk::down128_warps();
          const bool red2 = getenv("TK_RG_FORM2_OFF") && !strcmp(getenv("TK_RG_FORM2_OFF"), "1");
          for (int pi = 0; pi < 2; ++pi)
            for (int cs = 0; cs < 2; ++cs)
              for (int m : kRgM) {
                if (!rg_on(m) || m <= 96) continue;
                for (int nch : {3, 4}) {
                  if (nch == 4 && !cs) continue;
                  dsk::set_moe_down_async(1);
                  dsk::set_moe_down_nch(nch);
                  size_t l2[2] = {0, 0};
                  for (int f = 0; f < 2; ++f) {
                    dsk::set_down128_warps(f && !red2 ? 7 : 4);
                    CUDA_CHECK(cudaMemset(f ? y4 : y3, 0xFF, (size_t)kRgMax * D * 4));
                    CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
                    const size_t c0 = dsk::down128_form2_launches();
                    dsk::moe_rows(dq, dqs, m, didx, dwts, *PW[pi][cs], wsr, f ? y4 : y3, 0, 0);
                    l2[f] = dsk::down128_form2_launches() - c0;
                  }
                  // the control: CTL 2 (dsk::set_moe_down_async(3)) through form 2, into y3 (form 1's output is compared first)
                  CUDA_CHECK(cudaDeviceSynchronize());
                  const size_t d12 = diffd(y3, y4, (size_t)m * D);
                  dsk::set_moe_down_async(3);
                  dsk::set_down128_warps(red2 ? 4 : 7);
                  CUDA_CHECK(cudaMemset(y3, 0xFF, (size_t)kRgMax * D * 4));
                  CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
                  const size_t cc = dsk::down128_form2_launches();
                  dsk::moe_rows(dq, dqs, m, didx, dwts, *PW[pi][cs], wsr, y3, 0, 0);
                  const size_t lc = dsk::down128_form2_launches() - cc;
                  dsk::set_down128_warps(w0);
                  dsk::set_moe_down_nch(3);
                  dsk::set_moe_down_async(1);
                  CUDA_CHECK(cudaDeviceSynchronize());
                  char what[112];
                  snprintf(what, sizeof what, "%s (union %zu) ra form 2 (7 warps) NCH %d %s %s", rname[routing], nun, nch, cs ? "code" : "raw",
                           pname[pi]);
                  rg_verdict(what, m, diffd(YR[pi], y4, (size_t)m * D));
                  g_fail += d12 != 0;
                  if (d12) printf("  %-44s M=%2d FAIL %zu outputs differ from form 1 (4 warps)\n", what, m, d12);
                  const size_t dc = diffd(y3, y4, (size_t)m * D);
                  const bool lok = l2[0] == 0 && l2[1] == 1 && lc == 1 && dc > 0;
                  g_fail += !lok;
                  printf("  form 2 launches, control %-28s M=%3d %s form 1 call %zu, form 2 call %zu, control %zu 7-warp launches; control "
                         "%zu outputs differ (must be > 0)\n", cs ? "code" : "raw", m, lok ? "ok  " : "FAIL", l2[0], l2[1], lc, dc);
                }
              }
          dsk::set_moe_down_async(0);
        }
        // k_moe_up_rg's operand forms (DSK_MOE_UPF 1..4: the weight word expanded at once, the scale bytes by the MMA's
        // selectors, the activation scale pair in one load) against form 0 and against the 8-row calls, bit for bit, with both
        // pools, raw and code scales, gq 0 / 2 / 4, every row count, and k_moe_down_ra as served.
        dsk::set_moe_down_async(1);
        const int form0 = dsk::moe_up_form();
        for (int f = 1; f <= 3; ++f)
          for (int pi = 0; pi < 2; ++pi)
            for (int cs = 0; cs < 2; ++cs)
              for (int gq : {0, 2, 4})
                for (int m : kRgM) {
                  if (!rg_on(m)) continue;
                  for (int ff : {0, f}) {
                    dsk::set_moe_up_form(ff);
                    float* yo = ff ? y3 : y2;
                    CUDA_CHECK(cudaMemset(yo, 0xFF, (size_t)kRgMax * D * 4));
                    CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
                    dsk::moe_rows(dq, dqs, m, didx, dwts, *PW[pi][cs], wsr, yo, 0, gq);
                  }
                  char what[96];
                  snprintf(what, sizeof what, "%s (union %zu) up form %d gq=%d %s %s", rname[routing], nun, f, gq, cs ? "code" : "raw",
                           pname[pi]);
                  rg_verdict(what, m, diffd(YR[pi], y3, (size_t)m * D));
                  const size_t d0 = diffd(y2, y3, (size_t)m * D);
                  g_fail += d0 != 0;
                  if (d0) printf("  %-44s M=%2d FAIL %zu outputs differ from form 0\n", what, m, d0);
                }
        dsk::set_moe_up_form(form0);
        dsk::set_moe_down_async(0);
        {
          int mc = 0;
          for (int m : kRgM) mc = rg_on(m) ? m : mc;
          for (int pi = 0; pi < 2; ++pi)
            for (int cs = 0; cs < 2; ++cs)
              for (int ctl : {2, 3, 4}) {
                // 4: the descending order again, on routing weights spread over 2^-12 .. 2^12 (each pick's outputs then differ in size by up
                // to 2^24, so the order of a row's adds shows in its sums: with weights of one size the order may change no bit, and the
                // control would be void)
                const int k = ctl == 4 ? 2 : ctl;
                if (ctl == 4) {
                  std::vector<float> hs(kRgMax * 6);
                  for (int i = 0; i < kRgMax * 6; ++i) hs[i] = std::ldexp(0.75f + 0.5f * (float)((i * 7919) % 101) / 101.f, (i * 13) % 25 - 12);
                  CUDA_CHECK(cudaMemcpy(dwts, hs.data(), kRgMax * 6 * 4, cudaMemcpyHostToDevice));
                }
                for (int ra : {0, k}) {
                  dsk::set_moe_down_async(ra);
                  CUDA_CHECK(cudaMemset(ra ? y3 : y2, 0xFF, (size_t)kRgMax * D * 4));
                  CUDA_CHECK(cudaMemset(wsr, 0xAB, dsk::moe_rows_workspace_bytes()));
                  dsk::moe_rows(dq, dqs, mc, didx, dwts, *PW[pi][cs], wsr, ra ? y3 : y2, 0, 0);
                }
                if (ctl == 4) CUDA_CHECK(cudaMemcpy(dwts, hw.data(), kRgMax * 6 * 4, cudaMemcpyHostToDevice));  // the routing's own weights back
                const size_t d = diffd(y2, y3, (size_t)mc * D);
                // the descending order on weights of one size is reported, not a pass line (it may change no bit); its spread form must differ
                if (ctl != 2) g_fail += d == 0;
                printf("  CONTROL %-34s M=%2d ra %s %s %s: %s %zu outputs differ from k_moe_down_rg (%s)\n", rname[routing], mc,
                       ctl == 2 ? "descending order" : ctl == 3 ? "no bf16 rounding" : "descending order, spread weights", cs ? "code" : "raw",
                       pname[pi], d ? "ok  " : ctl == 2 ? "void" : "FAIL", d,
                       ctl == 2 ? "reported: the spread form below is the pass line" : "must be > 0, or the bit rows cannot fail");
              }
        }
        dsk::set_moe_down_async(0);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(y3), cudaFree(y1b);
      }
      for (int m : {17, 32, 48, 64, 80, 96, 112, 128}) {
        if (!rg_on(m)) continue;
        const double tw = time_ms([&] { dsk::moe_prefill(dq, dqs, m, didx, dwts, kPoolE, pool, wsp, y2, 0); }, 10);
        const double tg = time_ms([&] {
          for (int r0 = 0; r0 < m; r0 += 16) {
            dsk::MoeCfg mc{};
            mc.down = std::min(16, m - r0) == 1 ? 2 : 4;
            dsk::moe(dq + (size_t)r0 * D, dqs + (size_t)r0 * D / 32, std::min(16, m - r0), didx + r0 * 6, dwts + r0 * 6, pool, ws8,
                     y2 + (size_t)r0 * D, mc, 0);
          }
        }, 10);
        const double t2 = time_ms([&] { dsk::moe_rows(dq, dqs, m, didx, dwts, pool, wsr, y2, 0, 2); }, 10);
        const double t4 = time_ms([&] { dsk::moe_rows(dq, dqs, m, didx, dwts, pool, wsr, y2, 0, 4); }, 10);
        const double tc = time_ms([&] { dsk::moe_rows(dq, dqs, m, didx, dwts, poolc, wsr, y2, 0, 0); }, 10);
        const double twc = time_ms([&] { dsk::moe_prefill(dq, dqs, m, didx, dwts, kPoolE, poolc, wsp, y2, 0); }, 10);
        printf("  TIME %-14s M=%2d: wide moe_prefill %.3f (code %.3f) | 16-row groups %.3f | row-group gq2 %.3f gq4 %.3f code %.3f\n",
               rname[routing], m, tw, twc, tg, t2, t4, tc);
      }
      // The up and the down kernel each ALONE, exact path and plain path, with the model-like pool (98 % of the scale groups coded, the
      // code path both engines run), the pair and the pair with the shared expert on a side stream (Fix 1's serving order). Each
      // call is timed alone (TK_COLD=1: L2 evicted before it; unset: warm, back to back), median of 10. The kernel test's old pair line
      // (up + down together) hid that k_moe_down_rg is slower than k_moe_down_p while k_moe_up_rg is faster than k_moe_up_ws.
      //  exact (moe_rows): phases 3 = routed + shared up tasks in one launch (k_moe_up_rg), 1 = routed only, 2 = shared only, 4 = down
      //    (k_moe_down_rg, reads the up's slots from ws), 7 = all; the side-stream pair is 2 on a side stream, 1, join, 4.
      //  plain (moe_prefill): phases 1 bucketing, 2 shared expert, 4 routed up (k_moe_up_ws), 8 down (k_moe_down_p, the combine
      //    fused at these sizes), 16 combine. Its bucketing re-zeroes the fused combine's counters, so up and down are timed
      //    WITH the bucketing (1 | 4 and 1 | 8 | 16) and the bucketing alone (1) is printed; "alone" = the difference of two medians.
      for (int m : {17, 32, 48, 64, 80, 96, 112, 128}) {
        if (!rg_on(m) || routing == 5) continue;
        const char* mode = g_cold ? "cold" : "warm";
        auto mp = [&](int ph) { dsk::MoePCfg c; c.phases = ph; return c; };
        auto run_x = [&](int ph, cudaStream_t st) { dsk::moe_rows(dq, dqs, m, didx, dwts, poolc98, wsr, y2, st, 0, ph); };
        auto run_p = [&](int ph, cudaStream_t st) { dsk::moe_prefill(dq, dqs, m, didx, dwts, kPoolE, poolc98, wsp, y2, st, mp(ph)); };
        run_x(7, 0);  // the workspaces hold a whole call's data before any part is timed alone
        run_p(31, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool fuses = dsk::moe_prefill_fuses(m);
        const int pdown = fuses ? (1 | 8) : (1 | 8 | 16);  // with the combine inside the down kernel there is no phase 16 launch
        // the two-stream sequences (streams and events made once)
        static cudaStream_t sm_ = nullptr, ss_ = nullptr;
        static cudaEvent_t evf_, evj_, evd_;
        if (!sm_) {
          CUDA_CHECK(cudaStreamCreateWithFlags(&sm_, cudaStreamNonBlocking));
          CUDA_CHECK(cudaStreamCreateWithFlags(&ss_, cudaStreamNonBlocking));
          for (cudaEvent_t* e : {&evf_, &evj_, &evd_}) CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        }
        auto two_streams = [&](auto&& side, auto&& main_up, auto&& down) {  // inside the timed call, on stream 0's events
          CUDA_CHECK(cudaEventRecord(evf_, 0));
          CUDA_CHECK(cudaStreamWaitEvent(sm_, evf_, 0));
          CUDA_CHECK(cudaStreamWaitEvent(ss_, evf_, 0));
          side(ss_);
          CUDA_CHECK(cudaEventRecord(evj_, ss_));
          main_up(sm_);
          CUDA_CHECK(cudaStreamWaitEvent(sm_, evj_, 0));
          down(sm_);
          CUDA_CHECK(cudaEventRecord(evd_, sm_));
          CUDA_CHECK(cudaStreamWaitEvent(0, evd_, 0));
        };
        const double xu3 = time_ms([&] { run_x(3, 0); }, 10), xu1 = time_ms([&] { run_x(1, 0); }, 10), xs2 = time_ms([&] { run_x(2, 0); }, 10);
        const double xd = time_ms([&] { run_x(4, 0); }, 10), xp = time_ms([&] { run_x(7, 0); }, 10);
        const double xps = time_ms([&] { two_streams([&](cudaStream_t t) { run_x(2, t); }, [&](cudaStream_t t) { run_x(1, t); },
                                                     [&](cudaStream_t t) { run_x(4, t); }); }, 10);
        const double pb = time_ms([&] { run_p(1, 0); }, 10), pu = time_ms([&] { run_p(1 | 4, 0); }, 10), ps = time_ms([&] { run_p(2, 0); }, 10);
        const double pd = time_ms([&] { run_p(pdown, 0); }, 10), pp = time_ms([&] { run_p(31, 0); }, 10);
        const double pps = time_ms([&] { two_streams([&](cudaStream_t t) { run_p(2, t); }, [&](cudaStream_t t) { run_p(1 | 4, t); },
                                                     [&](cudaStream_t t) { run_p(fuses ? 8 : (8 | 16), t); }); }, 10);
        dsk::set_moe_down_async(1);  // the same three exact lines with k_moe_down_ra
        const double ad = time_ms([&] { run_x(4, 0); }, 10), ap = time_ms([&] { run_x(7, 0); }, 10);
        const double aps = time_ms([&] { two_streams([&](cudaStream_t t) { run_x(2, t); }, [&](cudaStream_t t) { run_x(1, t); },
                                                     [&](cudaStream_t t) { run_x(4, t); }); }, 10);
        dsk::set_moe_down_async(0);
        CUDA_CHECK(cudaDeviceSynchronize());
        // the up kernel's operand forms, routed alone and routed + shared in one launch; form 0 again last: the null of the row
        const int form0 = dsk::moe_up_form();
        double fu1[5], fu3[5];
        const int forms[5] = {0, 1, 2, 3, 0};
        for (int k = 0; k < 5; ++k) {
          dsk::set_moe_up_form(forms[k]);
          fu1[k] = time_ms([&] { run_x(1, 0); }, 10);
          fu3[k] = time_ms([&] { run_x(3, 0); }, 10);
        }
        dsk::set_moe_up_form(form0);
        printf("  TIME-U %-17s M=%2d (union %zu, pool98 code, %s): up routed, form 0 / 1 / 2 / 3 / 0 again: %.3f / %.3f / %.3f / %.3f /"
               " %.3f | routed+shared %.3f / %.3f / %.3f / %.3f / %.3f\n", rname[routing], m, nun, mode, fu1[0], fu1[1], fu1[2], fu1[3],
               fu1[4], fu3[0], fu3[1], fu3[2], fu3[3], fu3[4]);
        printf("  TIME-A %-17s M=%2d (union %zu, pool98 code, %s): k_moe_down_ra DOWN ALONE %.3f (%+.1f %% against k_moe_down_rg %.3f; plain down %.3f)"
               " | pair %.3f (%+.1f %%) | pair, shared on a side stream %.3f (%+.1f %%)\n", rname[routing], m, nun, mode, ad, 100 * (ad / xd - 1), xd,
               pd - pb, ap, 100 * (ap / xp - 1), aps, 100 * (aps / xps - 1));
        if (dsk::kWideRows > 96 && m > 96) {  // the 128-row forms alone: form 1 (4 warps a block, one block an SM) and form 2 (7 warps)
          const int w0 = dsk::down128_warps();
          dsk::set_moe_down_async(1);
          dsk::set_down128_warps(4);
          const double a4 = time_ms([&] { run_x(4, 0); }, 10);
          dsk::set_down128_warps(7);
          const double a7 = time_ms([&] { run_x(4, 0); }, 10);
          dsk::set_down128_warps(w0);
          dsk::set_moe_down_async(0);
          printf("  TIME-A2 %-16s M=%2d (union %zu, pool98 code, %s): k_moe_down_ra DOWN ALONE, form 1 (4 warps a block) %.3f | form 2 (7 warps) %.3f (%+.1f %%)\n",
                 rname[routing], m, nun, mode, a4, a7, 100 * (a7 / a4 - 1));
        }
        printf("  TIME-X %-17s M=%2d (union %zu, pool98 code, %s): exact up routed+shared %.3f | routed %.3f | shared %.3f | DOWN ALONE %.3f"
               " | pair %.3f | pair, shared on a side stream %.3f\n", rname[routing], m, nun, mode, xu3, xu1, xs2, xd, xp, xps);
        printf("  TIME-P %-17s M=%2d (union %zu, pool98 code, %s): plain bucketing %.3f | bucketing+up %.3f | shared %.3f | bucketing+down%s %.3f"
               " | pair %.3f | pair, shared on a side stream %.3f | derived: up alone %.3f, DOWN ALONE %.3f\n", rname[routing], m, nun, mode,
               pb, pu, ps, fuses ? "+fused combine" : "+combine", pd, pp, pps, pu - pb, pd - pb);
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  printf("rg inputs: synthetic:%s\n           from files:%s\n", g_syn_used.empty() ? " none" : g_syn_used.c_str(),
         g_file_used.empty() ? " none" : g_file_used.c_str());
}

// e2m1x8_split (k_moe_up_rg's forms 1..3) against the two expansions it replaces (e2m1x4_expand of the word's low and high
// 16 bits, form 0), on EVERY 32-bit word. CTL 1: the low result built with the high permute's selector, which must differ, or
// the comparison cannot fail.
template <int CTL>
__global__ void k_upx(unsigned long long* bad) {
  unsigned long long n = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < (1ull << 32); i += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t w = (uint32_t)i;
    uint32_t lo, hi;
    dsk::e2m1x8_split(w, lo, hi);
    if constexpr (CTL == 1) {
      const uint32_t t = (w << 2) & 0x3C3C3C3Cu, u = (w >> 2) & 0x3C3C3C3Cu;
      lo = __byte_perm(t, u, 0x7362);
    }
    n += (lo != dsk::e2m1x4_expand(w & 0xFFFFu)) + (hi != dsk::e2m1x4_expand(w >> 16));
  }
  if (n) atomicAdd(bad, n);
}
static void test_upx() {
  printf("e2m1x8_split against e2m1x4_expand (lo and hi halves), every 32-bit word\n");
  unsigned long long* d = dev_alloc<unsigned long long>(1);
  unsigned long long h[2];
  for (int ctl = 0; ctl < 2; ++ctl) {
    CUDA_CHECK(cudaMemset(d, 0, sizeof *d));
    if (ctl) k_upx<1><<<1024, 256>>>(d);
    else k_upx<0><<<1024, 256>>>(d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&h[ctl], d, sizeof *d, cudaMemcpyDeviceToHost));
  }
  const bool ok = h[0] == 0, cok = h[1] > 0;
  g_fail += !ok + !cok;
  printf("  %-44s %s %llu of 8589934592 halves differ\n", "e2m1x8_split", ok ? "ok  " : "FAIL", h[0]);
  printf("  CONTROL %-36s %s %llu halves differ (must be > 0, or the row above cannot fail)\n", "lo from the high selector",
         cok ? "ok  " : "FAIL", h[1]);
  cudaFree(d);
}

// ---- bulk: the pilot of the bulk copy (DESIGN.md 13.4, P0). `test_kernels bulk` (never in the full run).
// 128-thread blocks, one warp = one independent reader of its share of a 200 MiB buffer, in pieces of `piece` bytes. Two ways to get
// the same bytes into the warp: ONE cp.async.bulk a piece into a ring of NB landing stages in shared memory with an mbarrier a stage
// (lane 0 issues, the warp drains each stage into a checksum and refills it), against 16-byte ldg_stream128 loads of the same
// bytes straight into registers (the loads' own rate is the control). Both add every 32-bit word of every piece into a 64-bit sum.
// Pieces go to warps round-robin (piece p to warp p mod W), so every byte is read once whatever the grid.
template <int NB>
__global__ void __launch_bounds__(128) k_bulk_copy(const uint8_t* src, uint32_t piece, uint32_t npieces, unsigned long long* sum) {
  constexpr uint32_t kNB = NB;
  extern __shared__ __align__(128) uint8_t stage_mem[];
  __shared__ __align__(8) uint64_t bars[4 * NB];
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t W = gridDim.x * 4, gw = blockIdx.x * 4 + w;
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(&bars[w * kNB]);
  const uint32_t buf0 = (uint32_t)__cvta_generic_to_shared(stage_mem) + (uint32_t)(w * kNB) * piece;
  if (lane == 0)
    for (uint32_t s = 0; s < kNB; ++s) dsk::mbar_init(bar0 + 8 * s, 1);
  __syncthreads();
  const uint32_t count = npieces > gw ? (npieces - gw + W - 1) / W : 0;
  auto issue = [&](uint32_t i) {  // lane 0: piece number i of this warp into stage i % NB
    const uint32_t s = i % kNB, p = gw + i * W;
    dsk::mbar_expect_tx(bar0 + 8 * s, piece);
    dsk::cp_bulk(buf0 + s * piece, src + (size_t)p * piece, piece, bar0 + 8 * s);
    dsk::mbar_arrive(bar0 + 8 * s);
  };
  if (lane == 0)
    for (uint32_t i = 0; i < kNB && i < count; ++i) issue(i);
  unsigned long long acc = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t s = i % kNB;
    dsk::mbar_wait(bar0 + 8 * s, (i / kNB) & 1u);
    const uint4* b = reinterpret_cast<const uint4*>(stage_mem + ((size_t)(w * kNB + s)) * piece);
    for (uint32_t c = lane; c < piece / 16; c += 32) {
      const uint4 v = b[c];
      acc += (unsigned long long)v.x + v.y + v.z + v.w;
    }
    __syncwarp();  // every lane has its reads done: the stage may be written again
    if (lane == 0 && i + kNB < count) issue(i + kNB);
  }
  atomicAdd(sum, acc);
}
__global__ void __launch_bounds__(128) k_bulk_ldg(const uint8_t* src, uint32_t piece, uint32_t npieces, unsigned long long* sum) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t W = gridDim.x * 4, gw = blockIdx.x * 4 + w;
  unsigned long long acc = 0;
  for (uint32_t p = gw; p < npieces; p += W) {
    const uint4* b = reinterpret_cast<const uint4*>(src + (size_t)p * piece);
    for (uint32_t c0 = lane; c0 < piece / 16; c0 += 32 * 8) {  // up to 8 loads a lane in flight, then their adds
      uint4 v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t c = c0 + 32 * j;
        v[j] = c < piece / 16 ? dsk::ldg_stream128(b + c) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc += (unsigned long long)v[j].x + v[j].y + v[j].z + v[j].w;
    }
  }
  atomicAdd(sum, acc);
}

static void test_bulk() {
  int dev = 0, sms = 0, smem_max = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  const size_t total = (size_t)200 << 20;
  printf("bulk: %d SMs, %d bytes of shared memory a block (opt-in); source %zu MiB, L2 evicted before every timed call (a %zu MiB write),"
         " median of 20; every sum is over all 32-bit words\n", sms, smem_max, total >> 20, kEvictBytes >> 20);
  g_cold = true;
  g_rg_reps = 0;
  g_evict = dev_alloc<uint8_t>(kEvictBytes);
  std::vector<uint8_t> h(total);
  {
    uint32_t r = 12345;
    for (size_t i = 0; i < total; i += 4) {
      r = r * 1664525u + 1013904223u;
      std::memcpy(&h[i], &r, 4);
    }
  }
  uint8_t* d = dev_alloc<uint8_t>(total);
  CUDA_CHECK(cudaMemcpy(d, h.data(), total, cudaMemcpyHostToDevice));
  unsigned long long* dsum = dev_alloc<unsigned long long>(1);
  auto host_sum = [&](size_t bytes) {
    unsigned long long a = 0;
    for (size_t i = 0; i < bytes; i += 4) {
      uint32_t v;
      std::memcpy(&v, &h[i], 4);
      a += v;
    }
    return a;
  };
  auto get = [&] {
    unsigned long long v = 0;
    CUDA_CHECK(cudaMemcpy(&v, dsum, 8, cudaMemcpyDeviceToHost));
    return v;
  };
  struct Cfg { uint32_t piece; int nb; };
  // 1,536 and 4,608 are the down kernel's chunk (3 of a unit's 9 steps) and a whole unit; 16,384 a large piece
  const Cfg cfgs[] = {{1536, 1}, {1536, 3}, {4608, 1}, {4608, 2}, {16384, 1}};
  for (const Cfg& c : cfgs) {
    const uint32_t npieces = (uint32_t)(total / c.piece);
    const size_t bytes = (size_t)npieces * c.piece;
    const size_t smem = (size_t)4 * c.nb * c.piece;
    if (smem > (size_t)smem_max) {
      printf("  piece %5u B x %d stages: %zu B of shared memory a block exceeds the %d the device allows: skipped\n", c.piece, c.nb, smem, smem_max);
      continue;
    }
    void (*kern)(const uint8_t*, uint32_t, uint32_t, unsigned long long*) = c.nb == 1 ? k_bulk_copy<1> : c.nb == 2 ? k_bulk_copy<2> : k_bulk_copy<3>;
    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int occ = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 128, smem));
    cudaFuncAttributes fa{};
    CUDA_CHECK(cudaFuncGetAttributes(&fa, kern));
    const int grid = std::min(80, occ * sms);  // 80 blocks = 320 warps when they all fit at once; else exactly the resident ones
    const unsigned long long want = host_sum(bytes);
    auto bulk = [&] {
      CUDA_CHECK(cudaMemset(dsum, 0, 8));
      kern<<<grid, 128, smem>>>(d, c.piece, npieces, dsum);
      CUDA_CHECK(cudaGetLastError());
    };
    auto ldg = [&] {
      CUDA_CHECK(cudaMemset(dsum, 0, 8));
      k_bulk_ldg<<<grid, 128>>>(d, c.piece, npieces, dsum);
      CUDA_CHECK(cudaGetLastError());
    };
    bulk();
    CUDA_CHECK(cudaDeviceSynchronize());
    const unsigned long long got_bulk = get();
    ldg();
    CUDA_CHECK(cudaDeviceSynchronize());
    const unsigned long long got_ldg = get();
    const bool ok = got_bulk == want && got_ldg == want;
    g_fail += !ok;
    const double tb = time_ms(bulk, 20), tl = time_ms(ldg, 20);
    // RED: one source byte flipped (inside the bytes read) must change both sums
    const size_t at = bytes / 2 + 3;
    const uint8_t flipped = h[at] ^ 1;
    CUDA_CHECK(cudaMemcpy(d + at, &flipped, 1, cudaMemcpyHostToDevice));
    bulk();
    CUDA_CHECK(cudaDeviceSynchronize());
    const unsigned long long red_bulk = get();
    ldg();
    CUDA_CHECK(cudaDeviceSynchronize());
    const unsigned long long red_ldg = get();
    CUDA_CHECK(cudaMemcpy(d + at, &h[at], 1, cudaMemcpyHostToDevice));
    const bool red = red_bulk != want && red_ldg != want;
    g_fail += !red;
    printf("  piece %5u B x %d stages: %d blocks x 4 warps (%d resident an SM; %d regs, %zu B of shared memory a block, %zu B of landing"
           " buffers a warp); bulk %.3f ms = %.1f GB/s | ldg %.3f ms = %.1f GB/s | sums %s (%llu) | RED one flipped byte: %s\n",
           c.piece, c.nb, grid, occ, fa.numRegs, smem, (size_t)c.nb * c.piece, tb, bytes / (tb * 1e6), tl, bytes / (tl * 1e6),
           ok ? "equal" : "FAIL", want, red ? "both sums change, ok" : "FAIL: a sum did not change");
    if (c.piece == 1536 && c.nb == 3)
      printf("  pilot line (DESIGN 13.4): 1,536-byte pieces at 200 GB/s or more: %s (%.1f GB/s; the loads' own rate %.1f)\n",
             bytes / (tb * 1e6) >= 200.0 ? "YES" : "NO", bytes / (tb * 1e6), bytes / (tl * 1e6));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

// ---- nmoe: the experts of a step of 2 to 16 rows as the engine launches them: dsk::moe_routed on 384 logits a row, the scales' 1-bit
// code, up 0 and down 4 up to 8 rows, up16 4 and down16 2 above. No reference file is needed (Lr's stand-ins).
//   test_kernels "" nmoe                  the bits
//   TK_NARROW=1   test_kernels "" nmoe    the times: NARROW lines, one a case, then the verdict
//   TK_NARROW=ncu test_kernels "" nmoe    eight calls at 16 rows and 40 experts, for a profiler
struct NMoe {
  static constexpr int kE = 384, kPool = 128, kI = 576, kD = 5120, kR = 16;
  dsk::MoeWeights mixed{}, model{};  // the same weights; scales whose groups are raw from never to always (by expert), or one in 50 as the model's
  uint8_t *dq, *dqs;
  float *logits, *bias, *wts;
  int* idx;
  size_t wsb = dsk::moe_workspace_bytes();

  NMoe() {
    const size_t w13 = (size_t)kI * kD / 2, s13 = (size_t)kI * kD / 32, w2b = (size_t)kD * kI / 2, s2b = (size_t)kD * kI / 32;
    auto tile8 = [&](const char* name, int N, int K) {
      Npy w = Lr(name);
      uint8_t *dw = dev(w), *t = dev_alloc<uint8_t>(w.data.size());
      dsk::tile_fp8(dw, t, N, K, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      cudaFree(dw);
      return (const uint8_t*)t;
    };
    uint32_t rr = 2468;
    auto rnd = [&]() { rr = rr * 1664525u + 1013904223u; return rr >> 8; };
    auto scales = [&](size_t per, uint32_t one_in) {  // [kPool][per], tiled: groups of 32 bytes
      std::vector<uint8_t> h(kPool * per);
      for (int e = 0; e < kPool; ++e)
        for (size_t gi = 0; gi < per / 32; ++gi) {
          uint8_t* grp = &h[e * per + gi * 32];
          for (int i = 0; i < 32; ++i) grp[i] = rnd() % 5 < 3 ? 120 : 121;
          if (one_in ? rnd() % one_in == 0 : rnd() % 11 < (uint32_t)(e % 12)) grp[rnd() % 32] = (uint8_t)(116 + rnd() % 4 + (rnd() & 1) * 6);
        }
      return (const uint8_t*)to_dev(h);
    };
    auto code = [&](dsk::MoeWeights& w) {
      const size_t n13 = dsk::scale_code_words(kPool, kI, kD / 32), n2 = dsk::scale_code_words(kPool, kD, kI / 32);
      uint32_t* c = dev_alloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      dsk::scale_code(w.s1, kPool, kI, kD / 32, c, &b1, 0);
      dsk::scale_code(w.s3, kPool, kI, kD / 32, c + n13, &b3, 0);
      dsk::scale_code(w.s2, kPool, kD, kI / 32, c + 2 * n13, &b2, 0);
      w.c1 = {c, (uint32_t)b1 * 0x01010101u}, w.c3 = {c + n13, (uint32_t)b3 * 0x01010101u}, w.c2 = {c + 2 * n13, (uint32_t)b2 * 0x01010101u};
    };
    dsk::MoeWeights w{};
    w.w1 = dev_fill16(kPool * w13, 1), w.w3 = dev_fill16(kPool * w13, 3), w.w2 = dev_fill16(kPool * w2b, 5);
    w.sh_w1 = tile8("moe_shw1", kI, kD), w.sh_s1 = dev(Lr("moe_shs1"));
    w.sh_w3 = tile8("moe_shw3", kI, kD), w.sh_s3 = dev(Lr("moe_shs3"));
    w.sh_w2 = tile8("moe_shw2", kD, kI), w.sh_s2 = dev(Lr("moe_shs2"));
    mixed = model = w;
    mixed.s1 = scales(s13, 0), mixed.s3 = scales(s13, 0), mixed.s2 = scales(s2b, 0);
    model.s1 = scales(s13, 50), model.s3 = scales(s13, 50), model.s2 = scales(s2b, 50);
    code(mixed), code(model);
    Npy x = Lr("moe_x");
    auto* dx = reinterpret_cast<__nv_bfloat16*>(to_dev(rows64(x.as<uint16_t>(), kD)));
    dq = dev_alloc<uint8_t>((size_t)kR * kD), dqs = dev_alloc<uint8_t>((size_t)kR * kD / 32);
    dsk::act_quant(dx, kR, kD, dq, dqs, 0);
    logits = dev_alloc<float>((size_t)kR * kE), bias = dev_alloc<float>(kE), wts = dev_alloc<float>(kR * 6);
    idx = dev_alloc<int>(kR * 6);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dx);
  }
  // The rows' logits: their six picks far above the rest. union_of > 0: the picks walk round union_of experts (all of them met when
  // 6 rows >= union_of); else route 0 spread (96 experts), 1 shared (ids under 40), 2 copy-like (four experts common to every row)
  static const char* name(int route) { return route == 0 ? "spread" : route == 1 ? "shared" : "copy-like"; }
  void route(int route, int union_of = 0) {
    std::vector<float> l((size_t)kR * kE, -30.f);
    for (int r = 0; r < kR; ++r)
      for (int k = 0; k < 6; ++k) {
        const int i = r * 6 + k;
        const int e = union_of ? (i % union_of * 37 + 11) % kPool : route == 0 ? (i * 37 + 11) % kPool : route == 1 ? (r * 3 + k * 5) % 40
                      : k < 4 ? k * 11 + 2 : 40 + 20 * (k - 4) + r / 5;
        l[(size_t)r * kE + e] = 0.4f + 0.3f * (float)((k * 5 + r) % 6) + 0.013f * (float)r;
      }
    CUDA_CHECK(cudaMemcpy(logits, l.data(), l.size() * 4, cudaMemcpyHostToDevice));
  }
  static dsk::MoeCfg cfg(int m, bool queue) {  // model.cu's
    dsk::MoeCfg c{};
    c.down = m == 1 ? 2 : 4;
    c.dyn = queue;
    return c;
  }
  void call(int r0, int m, const dsk::MoeWeights& w, uint8_t* ws, float* y, const dsk::MoeCfg& c, cudaStream_t st) const {
    dsk::moe_routed(dq + (size_t)r0 * kD, dqs + (size_t)r0 * kD / 32, m, logits + (size_t)r0 * kE, bias, kE, 1.5f, w, ws, y, c, st, idx, wts);
  }
};

// One block that keeps its SM for ns nanoseconds, as the FFN's mix exchange does while it waits for the other Sparks: 512 threads, one
// polling, the rest at a barrier, with enough live registers that no block of an up kernel fits beside it. out (host memory): [1] its
// start and [2] its end (GPU clock, ns), [0] set once it runs.
__global__ void __launch_bounds__(512, 1) k_nmoe_hold(const uint32_t* src, unsigned long long ns, volatile unsigned long long* out, uint32_t* sink) {
  __shared__ uint32_t end;
  uint32_t v[48];
#pragma unroll
  for (int i = 0; i < 48; ++i) v[i] = reinterpret_cast<const volatile uint32_t*>(src)[(threadIdx.x + i) & 1023];
  if (threadIdx.x == 0) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    out[1] = t0;
    __threadfence_system();
    out[0] = 1;
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    while (t - t0 < ns);
    out[2] = t;
    end = (uint32_t)t;
  }
  __syncthreads();
  uint32_t a = end;  // known only now, so the 48 values stay in registers until here
#pragma unroll
  for (int i = 0; i < 48; ++i) a = (a ^ v[i]) * 2654435761u;
  if (a == 1u) *sink = a;
}

struct NMoeArm {
  const char *part, *sched;
  dsk::MoeCfg cfg;
  bool hold;
  std::vector<double> us{};
  double med() const { return at(0.5); }
  double at(double q) const {
    std::vector<double> s(us);
    std::sort(s.begin(), s.end());
    return s[std::min(s.size() - 1, (size_t)(q * (double)s.size()))];
  }
};

// The times. Every call starts with the L2 evicted; the arms of a case take turns, so a drift meets them alike; median of kReps.
// hold=1: k_nmoe_hold took an SM before the call, for as long as the case's up kernel takes alone with fixed shares.
static void time_nmoe(NMoe& n) {
  constexpr int kReps = 31, kD = NMoe::kD;
  uint8_t* ws = dev_alloc<uint8_t>(n.wsb);
  float* y = dev_alloc<float>((size_t)NMoe::kR * kD);
  uint8_t* evict = dev_alloc<uint8_t>(kEvictBytes);
  uint32_t *src = dev_alloc<uint32_t>(1024), *sink = dev_alloc<uint32_t>(1);
  unsigned long long* flag;
  CUDA_CHECK(cudaHostAlloc(&flag, 4 * sizeof *flag, cudaHostAllocMapped));
  cudaStream_t sm, sh;
  int lo = 0, hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  CUDA_CHECK(cudaStreamCreateWithFlags(&sm, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sh, cudaStreamNonBlocking, hi));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  cudaFuncAttributes fa{};
  CUDA_CHECK(cudaFuncGetAttributes(&fa, k_nmoe_hold));
  printf("NARROW-HOLD threads=512 registers=%d (48 or more, or a 9-16-row up block fits beside it and nothing is held)\n", fa.numRegs);
  g_fail += fa.numRegs < 48;
  auto run = [&](int m, const dsk::MoeCfg& c, double hold_us) {
    CUDA_CHECK(cudaMemsetAsync(evict, 1, kEvictBytes, sm));
    CUDA_CHECK(cudaStreamSynchronize(sm));
    volatile unsigned long long* f = flag;
    if (hold_us > 0) {
      f[0] = 0;
      k_nmoe_hold<<<1, 512, 0, sh>>>(src, (unsigned long long)(hold_us * 1e3), flag, sink);
      CUDA_CHECK(cudaGetLastError());
      const auto t0 = std::chrono::steady_clock::now();
      while (!f[0])
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) die("test_kernels nmoe: the holder did not start");
    }
    CUDA_CHECK(cudaEventRecord(e0, sm));
    n.call(0, m, n.model, ws, y, c, sm);
    CUDA_CHECK(cudaEventRecord(e1, sm));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaStreamSynchronize(sh));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return 1e3 * (double)ms;
  };
  struct Fit { double n = 0, x = 0, y = 0, xx = 0, xy = 0; };  // a kernel's time over the experts of the call
  double loss16 = 0, qloss16 = 0, qalone16 = 0, down16 = 0, down16k3 = 0, pair16 = 0, pair16k3 = 0, null16 = 0;
  double f3up16 = 0, f3both16 = 0, f3null16 = 0;
  for (int m : {4, 8, 12, 16}) {
    std::vector<std::pair<std::string, Fit>> fits;
    for (int u : {20, 40, 54, 70}) {
      if (6 * m < u) continue;  // m rows cannot pick that many
      n.route(0, u);
      auto arm = [&](const char* part, const char* sched, bool queue, int grid, bool hold) {
        dsk::MoeCfg c = NMoe::cfg(m, queue);
        c.up_grid = grid;
        c.phases = !strcmp(part, "up") ? 1 : !strcmp(part, "down") ? 2 : 3;
        return NMoeArm{part, sched, c, hold};
      };
      std::vector<NMoeArm> arms;
      for (int hold = 0; hold < 2; ++hold) {
        arms.push_back(arm("both", "static", false, 0, hold));
        arms.push_back(arm("both", "static-again", false, 0, hold));
        arms.push_back(arm("both", "queue", true, 0, hold));
        arms.push_back(arm("both", "grid47", false, 47, hold));
      }
      arms.push_back(arm("up", "static", false, 0, false));
      arms.push_back(arm("up", "queue", true, 0, false));
      arms.push_back(arm("down", "today", false, 0, false));
      arms.push_back(arm("down", "today-again", false, 0, false));
      if (m > 8) {  // F2, the down kernel with one warp a tile: alone (12), after the up kernel with the queue (13); the same asking for
                    // three steps' activations at a time (14, 15)
        arms.push_back(arm("down", "t16", false, 0, false));
        arms.push_back(arm("both", "queue-t16", true, 0, false));
        arms.push_back(arm("down", "t16k3", false, 0, false));
        arms.push_back(arm("both", "queue-t16k3", true, 0, false));
        arms[12].cfg.down16 = arms[13].cfg.down16 = 5, arms[14].cfg.down16 = arms[15].cfg.down16 = 8;
        // F3 (DSK_SEL16): the up kernel with the queue and the selector step (16); the served pair (13: the queue, down16 5) with it (17)
        arms.push_back(arm("up", "queue-sel", true, 0, false));
        arms.push_back(arm("both", "queue-t16-sel", true, 0, false));
        arms[16].cfg.up16 = arms[17].cfg.up16 = 5, arms[17].cfg.down16 = 5;
      }
      const size_t kUpArm = 8;
      for (auto& a : arms) run(m, a.cfg, 0);  // warm; the workspace then holds this route's activations for the down alone
      run(m, arms[0].cfg, 0);
      std::vector<double> t;
      for (int i = 0; i < 9; ++i) t.push_back(run(m, arms[kUpArm].cfg, 0));
      std::sort(t.begin(), t.end());
      const double hold_us = t[t.size() / 2];
      double held = 0;
      for (int i = 0; i < kReps; ++i)
        for (auto& a : arms) {
          a.us.push_back(run(m, a.cfg, a.hold ? hold_us : 0));
          if (a.hold) held = (double)(flag[2] - flag[1]) * 1e-3;
        }
      for (const auto& a : arms) {
        printf("NARROW m=%d u=%d part=%s sched=%s hold=%d med_us=%.1f p10_us=%.1f p90_us=%.1f n=%zu held_us=%.0f\n", m, u, a.part, a.sched,
               a.hold, a.med(), a.at(0.1), a.at(0.9), a.us.size(), a.hold ? held : 0.0);
        if (strcmp(a.part, "both")) {
          const std::string k = std::string(a.part) + " sched=" + a.sched;
          auto it = std::find_if(fits.begin(), fits.end(), [&](const auto& p) { return p.first == k; });
          if (it == fits.end()) fits.emplace_back(k, Fit{}), it = fits.end() - 1;
          Fit& f = it->second;
          f.n += 1, f.x += u, f.y += a.med(), f.xx += (double)u * u, f.xy += u * a.med();
        }
      }
      const double st = arms[0].med(), sloss = arms[4].med() - st, qloss = arms[6].med() - st;
      printf("NARROW-QUEUE m=%d u=%d null_us=%.1f null_held_us=%.1f static_loses_us=%.1f queue_loses_us=%.1f grid47_loses_us=%.1f queue_alone_us=%+.1f "
             "grid47_alone_us=%+.1f\n", m, u, arms[1].med() - st, arms[5].med() - arms[4].med(), sloss, qloss, arms[7].med() - st, arms[2].med() - st,
             arms[3].med() - st);
      if (m == 16 && (u == 40 || u == 54)) loss16 += sloss / 2, qloss16 += qloss / 2, qalone16 += (arms[2].med() - st) / 2;
      if (m > 8) {  // against the served down kernel (10) and the served pair with the queue (2), in the same binary, the arms taking turns
        const double nl = std::max(std::fabs(arms[11].med() - arms[10].med()), std::fabs(arms[1].med() - st));
        const double dd = arms[12].med() - arms[10].med(), db = arms[13].med() - arms[2].med();
        const double d3 = arms[14].med() - arms[10].med(), b3 = arms[15].med() - arms[2].med();
        printf("NARROW-F2 m=%d u=%d null_us=%.1f down_alone_us=%+.1f up_and_down_us=%+.1f k3_down_alone_us=%+.1f k3_up_and_down_us=%+.1f\n", m, u,
               nl, dd, db, d3, b3);
        if (m == 16 && (u == 40 || u == 54))
          down16 += dd / 2, pair16 += db / 2, down16k3 += d3 / 2, pair16k3 += b3 / 2, null16 += nl / 2;
        // F3 against the served up kernel with the queue (9) and the served pair (13), in the same binary, the arms taking turns
        const double fu = arms[16].med() - arms[9].med(), fb = arms[17].med() - arms[13].med();
        printf("NARROW-F3 m=%d u=%d null_us=%.1f up_us=%+.1f both_us=%+.1f\n", m, u, nl, fu, fb);
        if (m == 16 && (u == 40 || u == 54)) f3up16 += fu / 2, f3both16 += fb / 2, f3null16 += nl / 2;
      }
    }
    std::vector<double> slope, fixed;  // the down kernel's, twice
    double up_fixed = 0;                // the up kernel's (fixed shares)
    for (const auto& [k, f] : fits) {
      const double d = f.n * f.xx - f.x * f.x;
      if (d <= 0) continue;
      const double b = (f.n * f.xy - f.x * f.y) / d, mb = k[0] == 'u' ? 2.973 : 1.490;  // an expert's MB: w1 + w3, or w2
      printf("NARROW-FIT m=%d part=%s points=%.0f fixed_us=%.1f us_an_expert=%.2f gb_s=%.0f\n", m, k.c_str(), f.n, (f.y - b * f.x) / f.n, b, mb * 1e3 / b);
      if (k.rfind("down sched=today", 0) == 0) slope.push_back(b), fixed.push_back((f.y - b * f.x) / f.n);
      if (k == "up sched=static") up_fixed = (f.y - b * f.x) / f.n;
    }
    // The 9..16-row down kernel against the best reader of this shape measured (245 GB/s, 6.08 us an expert): over that bar by more
    // than the null, it costs more an expert than its bytes. Whether a rewrite pays also takes ncu's share of barrier stalls in it
    // (TK_NARROW=ncu). The ms are a 16-row step's down kernel alone, 40 layers of 53 experts.
    if (m == 16 && slope.size() == 2) {
      const double b = (slope[0] + slope[1]) / 2, null = std::fabs(slope[0] - slope[1]), bar = 1490.0 / 245, over = b - bar;
      printf("NARROW-VERDICT DOWN rows=16 us_an_expert=%.2f gb_s=%.0f bar_us=%.2f null_us=%.2f fixed_us=%.1f up_fixed_us=%.1f "
             "over_ms_a_16_row_step_down_alone=%+.2f slope_over_bar=%s\n", b, 1490.0 / b, bar, null, (fixed[0] + fixed[1]) / 2, up_fixed,
             over * 53 * 40 / 1e3, over > null ? "yes" : "NO");
    }
  }
  printf("NARROW-VERDICT QUEUE rows=16 experts=40,54 static_loses_us=%.1f reproduced=%s queue_loses_us=%.1f queue_alone_us=%+.1f queue_mends=%s\n", loss16,
         loss16 < 100 ? "NO" : loss16 <= 170 ? "yes" : "yes-above-170", qloss16, qalone16, qloss16 < 0.5 * loss16 && qalone16 < 5 ? "yes" : "NO");
  // F2: a 16-row layer's pair against the served pair; ms_a_16_row_step = 40 expert layers (ESTIMATED from the kernel times); 10 us a layer
  // is 0.4 ms a step. best: the form the arm runs (DSK_DOWN16=1 for nine steps, 3 for three), the faster pair of the two
  const bool k3 = pair16k3 < pair16;
  const double best = k3 ? pair16k3 : pair16;
  printf("NARROW-VERDICT F2 rows=16 experts=40,54 null_us=%.1f down_alone_us=%+.1f up_and_down_us=%+.1f k3_down_alone_us=%+.1f "
         "k3_up_and_down_us=%+.1f ms_a_16_row_step=%+.2f arm_DSK_DOWN16=%d faster=%s\n", null16, down16, pair16, down16k3, pair16k3, best * 40 / 1e3,
         k3 ? 3 : 1, best < -10 && best < -2 * null16 ? "yes" : best > 2 * std::max(null16, 1.0) ? "SLOWER" : "NO");
  // F3: a 16-row layer's served pair with up16 5 in up16 4's place; ms_a_16_row_step = 40 expert layers (ESTIMATED from the kernel times)
  printf("NARROW-VERDICT F3 rows=16 experts=40,54 null_us=%.1f up_us=%+.1f both_us=%+.1f ms_a_16_row_step=%+.2f faster=%s\n", f3null16, f3up16,
         f3both16, f3both16 * 40 / 1e3,
         f3both16 < -2 * std::max(f3null16, 1.0) ? "yes" : f3both16 > 2 * std::max(f3null16, 1.0) ? "SLOWER" : "not-seen");
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(ws), cudaFree(y), cudaFree(evict), cudaFree(src), cudaFree(sink);
  CUDA_CHECK(cudaFreeHost(flag));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaStreamDestroy(sm));
  CUDA_CHECK(cudaStreamDestroy(sh));
}

static void test_nmoe() {
  const char* mode = getenv("TK_NARROW");
  const bool timed = mode && !strcmp(mode, "1"), ncu = mode && !strcmp(mode, "ncu");
  if (mode && mode[0] && !timed && !ncu) die("test_kernels nmoe: TK_NARROW=%s (1 or ncu)", mode);
  unsetenv("DSK_DOWN16");  // the arms name their down kernel themselves
  unsetenv("DSK_SEL16");   // and their up kernel
  NMoe n;
  constexpr int kD = NMoe::kD, kR = NMoe::kR;
  if (timed) return time_nmoe(n);
  uint8_t* ws = dev_alloc<uint8_t>(n.wsb);
  float* y = dev_alloc<float>((size_t)kR * kD);
  if (ncu) {
    n.route(0, 40);
    for (int i = 0; i < 8; ++i) {
      n.call(0, 16, n.model, ws, y, NMoe::cfg(16, false), 0);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    cudaFree(ws), cudaFree(y);
    return;
  }
  printf("nmoe: the experts of steps of 2..16 rows as served (the scale code, up16 4, down16 2)\n");
  using Out = std::pair<std::vector<float>, std::vector<uint8_t>>;  // the outputs, the workspace with the two counters at its end
  auto once = [&](int m, const dsk::MoeCfg& c) {
    CUDA_CHECK(cudaMemset(ws, 0xAB, n.wsb - 2 * sizeof(int)));  // the counters stay as the last call left them
    CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)kR * kD * 4));
    n.call(0, m, n.mixed, ws, y, c, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return Out(host(y, (size_t)kR * kD), host(ws, n.wsb));
  };
  auto same = [](const Out& a, const Out& b) {
    return !memcmp(a.first.data(), b.first.data(), a.first.size() * 4) && a.second == b.second;
  };
  // The queue gives the fixed shares' outputs, activations and (zero) counters, twice running; every row count uses the one workspace.
  for (int route = 0; route < 3; ++route) {
    n.route(route);
    for (int m : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
      size_t runs = 0, bad = 0;
      for (int grid : {0, 47, 13}) {
        dsk::MoeCfg cs = NMoe::cfg(m, false), cq = NMoe::cfg(m, true);
        cs.up_grid = cq.up_grid = grid;
        const Out a = once(m, cs);
        for (int rep = 0; rep < 2; ++rep) ++runs, bad += !same(a, once(m, cq));
      }
      // the control: counters that start at 5 lose five tasks, which must show; the call after it must be right again
      const Out a = once(m, NMoe::cfg(m, false));
      const int five[2] = {5, 0};
      CUDA_CHECK(cudaMemcpy(ws + n.wsb - sizeof five, five, sizeof five, cudaMemcpyHostToDevice));
      const bool seen = !same(a, once(m, NMoe::cfg(m, true))), back = same(a, once(m, NMoe::cfg(m, true)));
      g_fail += bad != 0 || !seen || !back;
      printf("  queue == static, %-9s M=%2d %s %zu of %zu runs differ; CONTROL counters at 5: %s, the next call %s\n", NMoe::name(route), m,
             !bad && seen && back ? "ok  " : "FAIL", bad, runs, seen ? "differs" : "NOT SEEN", back ? "equal" : "DIFFERS");
    }
  }
  // The 9..16-row kernels against calls of 8 rows and of the rest (k_moe_up, k_moe_down): every output, and nothing written past the rows; on
  // the scale code and on the raw scales. The control: one of row 8's input scales changed (an odd block's, in the MMA's upper half).
  {
    uint8_t* ws8 = dev_alloc<uint8_t>(n.wsb);
    float* yr = dev_alloc<float>((size_t)kR * kD);
    uint8_t* sc8 = n.dqs + (size_t)8 * kD / 32 + 1;
    const uint8_t was = host(sc8, 1)[0], other = was + 1;
    for (int set = 0; set < 2; ++set)
      for (int route = 0; route < 3; ++route) {
        n.route(route);
        const dsk::MoeWeights& w = set ? n.model : n.mixed;
        dsk::MoeWeights raw = w;
        raw.c1 = raw.c2 = raw.c3 = dsk::ScaleCode{};
        for (int m = 9; m <= 16; ++m) {
          CUDA_CHECK(cudaMemset(yr, 0xFF, (size_t)kR * kD * 4));
          n.call(0, 8, w, ws8, yr, NMoe::cfg(8, false), 0);
          n.call(8, m - 8, w, ws8, yr + (size_t)8 * kD, NMoe::cfg(m - 8, false), 0);
          auto differ = [&](const dsk::MoeWeights& mw) {
            CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)kR * kD * 4));
            n.call(0, m, mw, ws, y, NMoe::cfg(m, true), 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            return diffd(y, yr, (size_t)kR * kD);
          };
          const size_t dc = differ(w), dr = differ(raw);
          CUDA_CHECK(cudaMemcpy(sc8, &other, 1, cudaMemcpyHostToDevice));
          const size_t dx = differ(w);
          CUDA_CHECK(cudaMemcpy(sc8, &was, 1, cudaMemcpyHostToDevice));
          const bool ok = !dc && !dr && dx;
          g_fail += !ok;
          printf("  m rows == 8 + rest, %-9s %s M=%2d %s outputs differing: code %zu, raw %zu; CONTROL %zu (must be > 0)\n", NMoe::name(route),
                 set ? "model scales" : "mixed scales", m, ok ? "ok  " : "FAIL", dc, dr, dx);
        }
      }
    cudaFree(ws8), cudaFree(yr);
    n.route(2);
  }
  // F3: up16 5 (the selector step) against up16 4 at 9..16 rows, each beside the served down kernel (down16 5): the outputs and the
  // workspace (the up kernel's activations, the queue's counters), with the queue and without, on both scale sets. The control: one of
  // row 8's input scales changed (an odd block's: the MMA's upper half and the second selector byte) for the up16 5 call only, which
  // must show.
  {
    uint8_t* sc8 = n.dqs + (size_t)8 * kD / 32 + 1;
    const uint8_t was = host(sc8, 1)[0], other = was + 1;
    auto run = [&](int m, const dsk::MoeCfg& c, const dsk::MoeWeights& w) {
      CUDA_CHECK(cudaMemset(ws, 0xAB, n.wsb - 2 * sizeof(int)));
      CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)kR * kD * 4));
      n.call(0, m, w, ws, y, c, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      return Out(host(y, (size_t)kR * kD), host(ws, n.wsb));
    };
    auto served = [](int m, bool queue) {
      dsk::MoeCfg c = NMoe::cfg(m, queue);
      c.down16 = 5;  // server/served.h DSK_DOWN16=1
      return c;
    };
    for (int set = 0; set < 2; ++set)
      for (int route = 0; route < 3; ++route) {
        n.route(route);
        const dsk::MoeWeights& w = set ? n.model : n.mixed;
        for (int m = 9; m <= 16; ++m) {
          size_t bad = 0;
          size_t not_ran = 0;
          for (int queue = 0; queue < 2; ++queue) {
            const dsk::MoeCfg cs = served(m, queue);
            dsk::MoeCfg cf = cs;
            cf.up16 = 5;
            const size_t l0 = dsk::moe_up16_sel_launches();
            const Out o_served = run(m, cs, w);
            not_ran += dsk::moe_up16_sel_launches() != l0;  // the served call must not take the selector step
            const size_t l1 = dsk::moe_up16_sel_launches();
            bad += !same(o_served, run(m, cf, w));
            not_ran += dsk::moe_up16_sel_launches() != l1 + 1;  // up16 5 must have run, once
          }
          bad += not_ran;
          dsk::MoeCfg cf = served(m, true);
          cf.up16 = 5;
          const Out a = run(m, served(m, true), w);
          CUDA_CHECK(cudaMemcpy(sc8, &other, 1, cudaMemcpyHostToDevice));
          const bool seen = !same(a, run(m, cf, w));
          CUDA_CHECK(cudaMemcpy(sc8, &was, 1, cudaMemcpyHostToDevice));
          g_fail += bad != 0 || !seen;
          printf("  F3 == served, %-9s %s M=%2d %s %zu of 2 calls differ or ran the wrong form; CONTROL a changed scale: %s\n", NMoe::name(route),
                 set ? "model scales" : "mixed scales", m, !bad && seen ? "ok  " : "FAIL", bad, seen ? "differs" : "NOT SEEN");
        }
      }
    n.route(2);
  }
  // the queue in a captured graph, replayed, with a call of another row count between two replays (as two step graphs alternate)
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  for (int m : {4, 16}) {
    const Out a = once(m, NMoe::cfg(m, false));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    n.call(0, m, n.mixed, ws, y, NMoe::cfg(m, true), s);
    CUDA_CHECK(cudaStreamEndCapture(s, &g));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
    size_t bad = 0;
    for (int rep = 0; rep < 4; ++rep) {
      if (rep == 2) once(m == 4 ? 9 : 3, NMoe::cfg(m == 4 ? 9 : 3, true));
      CUDA_CHECK(cudaMemset(ws, 0xAB, n.wsb - 2 * sizeof(int)));
      CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)kR * kD * 4));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaGraphLaunch(ge, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      bad += !same(a, Out(host(y, (size_t)kR * kD), host(ws, n.wsb)));
    }
    g_fail += bad != 0;
    printf("  queue == static, in a graph M=%2d %s %zu of 4 replays differ\n", m, bad ? "FAIL" : "ok  ", bad);
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(g));
  }
  CUDA_CHECK(cudaStreamDestroy(s));
  // The 9..16-row kernels against calls of 8 rows and of the rest (k_moe_up, k_moe_down): every output, and nothing written past the rows.
  // down16 2 the fold, 5 one warp a tile; 6 the control (no bf16 rounding), which must differ.
  // A form that does not fit (two blocks an SM, no more stack than the served kernel's) is reported FAIL and its arm is not run; the window
  // reads the two lines (F2-FIT 5 / F2-FIT 8) to pick DSK_DOWN16.
  int regs2, regs5, regs8;
  size_t sm2, sm5, sm8, loc2, loc5, loc8;
  const int occ2 = dsk::moe_down16_attrs(2, &regs2, &sm2, &loc2), occ5 = dsk::moe_down16_attrs(5, &regs5, &sm5, &loc5),
            occ8 = dsk::moe_down16_attrs(8, &regs8, &sm8, &loc8);
  // The served form is 5 (server/served.h DSK_DOWN16=1): the run FAILS when form 5 does not fit, whatever form 8 does. TK_F2_NOFIT5=1 (the
  // guard's RED, a test switch) takes form 5 as not fitting: the run must then fail.
  const bool red5 = getenv("TK_F2_NOFIT5") && !strcmp(getenv("TK_F2_NOFIT5"), "1");
  const bool fits5 = !red5 && occ5 == 2 && loc5 <= loc2, fits8 = occ8 == 2 && loc8 <= loc2;
  g_fail += !fits5;
  printf("  k_moe_down_r16: %d registers, %zu B shared, %zu B stack, %d a SM\n", regs2, sm2, loc2, occ2);
  printf("  F2-FIT 5 k_moe_down_t16 nine steps %s %d registers, %zu B shared, %zu B stack, %d a SM\n", fits5 ? "ok  " : "FAIL", regs5, sm5, loc5, occ5);
  printf("  F2-FIT 8 k_moe_down_t16 three steps %s %d registers, %zu B shared, %zu B stack, %d a SM\n", fits8 ? "ok  " : "FAIL", regs8, sm8, loc8, occ8);
  uint8_t* wsb8 = dev_alloc<uint8_t>(n.wsb);
  float* yr = dev_alloc<float>((size_t)kR * kD);
  for (int set = 0; set < 2; ++set)
    for (int route = 0; route < 3; ++route) {
      n.route(route);
      const dsk::MoeWeights& w = set ? n.model : n.mixed;
      for (int m = 9; m <= 16; ++m) {
        CUDA_CHECK(cudaMemset(yr, 0xFF, (size_t)kR * kD * 4));
        n.call(0, 8, w, wsb8, yr, NMoe::cfg(8, false), 0);
        n.call(8, m - 8, w, wsb8, yr + (size_t)8 * kD, NMoe::cfg(m - 8, false), 0);
        constexpr int kVar[4] = {2, 5, 8, 6};  // the fold, one warp a tile (nine steps, three), the control
        size_t d[4];
        for (int i = 0; i < 4; ++i) {
          dsk::MoeCfg c = NMoe::cfg(m, true);
          c.down16 = kVar[i];
          CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)kR * kD * 4));
          n.call(0, m, w, ws, y, c, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          d[i] = diffd(y, yr, (size_t)kR * kD);
        }
        const bool ok = !d[0] && !d[1] && !d[2] && d[3];
        g_fail += !ok;
        printf("  rows 9..16 == 8 + rest, %-9s %s M=%2d %s outputs differing: the fold %zu, one warp a tile %zu, three steps %zu; CONTROL %zu "
               "(must be > 0)\n", NMoe::name(route), set ? "model scales" : "mixed scales", m, ok ? "ok  " : "FAIL", d[0], d[1], d[2], d[3]);
      }
    }
  cudaFree(ws), cudaFree(y), cudaFree(wsb8), cudaFree(yr);
}

// narrow (`test_kernels "" narrow`; never in the full run): the experts of a decode step of 2..16 rows, as the engine launches them
// today (N: moe_routed) against the wide exact steps' kernels (W: router_topk_oea's narrow form, then moe_rows; W1: its one-group up
// build) = DSGB10_NARROW_MOE. k_moe_down_ra with DSGB10_DOWN_NCH=4 and up form 3, as served; N with the experts' task queue (MoeCfg::dyn).
// Random experts, 384 logits a row.
//  bits   every row count 2..16, seven routings, two scale pools: the picks, their weights, the outputs and the shared expert's
//         activations (the abliteration reads them) of W and W1 equal N's, in a captured graph. CONTROL: one pick's weight x 1.5
//         must change the outputs.
//  route  the expert re-route switched on: the narrow router makes moe_routed's picks at 8 rows (below its least rows: none
//         re-routed) and at 9 and 16; the wide router does not at 8 rows (the control); one session's rows keep their picks.
//  TIME-N a captured graph of 10 x (router gate, experts), median of 15 rounds in turn N / W / W1 / N again (the null), us a (gate +
//         experts); up and down alone, eager. 20, 40, 54 and 70 experts. NARROW_TIME=0 skips it.
static void test_narrow() {
  constexpr int E = 384, kPoolE = 128, MX = 16, I = 576, D = 5120, kCalls = 10, kRounds = 15;
  printf("narrow steps' experts: moe_routed (N) against the wide steps' kernels (W; W1: one-group up)\n");
  const int down0 = dsk::moe_down_async(), nch0 = dsk::moe_down_nch(), form0 = dsk::moe_up_form();
  dsk::set_moe_down_async(1), dsk::set_moe_down_nch(4), dsk::set_moe_up_form(3);
  dsk::oea_init();
  dsk::oea_set(false);
  // ---- the weights: 128 random experts, the shared one, the gate; scales of which 98 % (the model's) or half the groups are coded
  const size_t w13 = (size_t)I * D / 2, s13 = (size_t)I * D / 32, w2b = (size_t)D * I / 2, s2b = (size_t)D * I / 32;
  Npy x = Lr("moe_x"), gw = Lr("gate_w");
  auto tile8 = [&](const char* name, int N, int K) {
    Npy w = Lr(name);
    uint8_t *dw = dev(w), *o = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, o, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw);
    return o;
  };
  uint32_t rr = 97531;
  auto rnd = [&]() { rr = rr * 1664525u + 1013904223u; return rr >> 8; };
  auto synth = [&](size_t per, uint32_t one_in) {  // one group of 32 scales in one_in is off the pair {120, 121}
    std::vector<uint8_t> h(kPoolE * per);
    for (size_t g = 0; g < h.size() / 32; ++g) {
      for (int i = 0; i < 32; ++i) h[g * 32 + i] = rnd() % 5 < 3 ? 120 : 121;
      if (rnd() % one_in == 0) h[g * 32 + rnd() % 32] = (uint8_t)(116 + rnd() % 4 + (rnd() & 1) * 6);
    }
    return (const uint8_t*)to_dev(h);
  };
  dsk::MoeWeights pool[2]{};
  pool[0].sh_w1 = tile8("moe_shw1", I, D), pool[0].sh_s1 = dev(Lr("moe_shs1"));
  pool[0].sh_w3 = tile8("moe_shw3", I, D), pool[0].sh_s3 = dev(Lr("moe_shs3"));
  pool[0].sh_w2 = tile8("moe_shw2", D, I), pool[0].sh_s2 = dev(Lr("moe_shs2"));
  pool[0].w1 = dev_fill16(kPoolE * w13, 1), pool[0].w3 = dev_fill16(kPoolE * w13, 3), pool[0].w2 = dev_fill16(kPoolE * w2b, 5);
  pool[1] = pool[0];
  for (int p = 0; p < 2; ++p) {
    dsk::MoeWeights& w = pool[p];
    const uint32_t one_in = p == 0 ? 50 : 2;
    w.s1 = synth(s13, one_in), w.s3 = synth(s13, one_in), w.s2 = synth(s2b, one_in);
    const size_t n13 = dsk::scale_code_words(kPoolE, I, D / 32), n2 = dsk::scale_code_words(kPoolE, D, I / 32);
    uint32_t* code = dev_alloc<uint32_t>(2 * n13 + n2);
    int b1, b3, b2;
    const double f1 = dsk::scale_code(w.s1, kPoolE, I, D / 32, code, &b1, 0), f3 = dsk::scale_code(w.s3, kPoolE, I, D / 32, code + n13, &b3, 0),
                 f2 = dsk::scale_code(w.s2, kPoolE, D, I / 32, code + 2 * n13, &b2, 0);
    w.c1 = {code, (uint32_t)b1 * 0x01010101u}, w.c3 = {code + n13, (uint32_t)b3 * 0x01010101u}, w.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
    printf("  pool %d: groups coded w1 %.1f %%, w3 %.1f %%, w2 %.1f %%\n", p, 100 * f1, 100 * f3, 100 * f2);
  }
  uint8_t* gate = dev_alloc<uint8_t>(gw.data.size());
  {
    uint8_t* d = dev(gw);
    dsk::tile_fp8(d, gate, E, 2 * D, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d);
  }
  auto* dx = reinterpret_cast<__nv_bfloat16*>(to_dev(rows64(x.as<uint16_t>(), D)));
  uint8_t *dq = dev_alloc<uint8_t>((size_t)MX * D), *dqs = dev_alloc<uint8_t>((size_t)MX * D / 32);
  dsk::act_quant(dx, MX, D, dq, dqs, 0);
  uint8_t *wsn = dev_alloc<uint8_t>(dsk::moe_workspace_bytes()), *wsw = dev_alloc<uint8_t>(dsk::moe_rows_workspace_bytes());
  float *yn = dev_alloc<float>((size_t)MX * D), *yw = dev_alloc<float>((size_t)MX * D), *dl = dev_alloc<float>((size_t)MX * E);
  float *db = dev_alloc<float>(E), *glx = dev_alloc<float>((size_t)MX * E), *wn = dev_alloc<float>(MX * 6), *ww = dev_alloc<float>(MX * 6);
  int *in = dev_alloc<int>(MX * 6), *iw = dev_alloc<int>(MX * 6), *dsess = dev_alloc<int>(MX), *drows = dev_alloc<int>(1);
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto run_n = [&](const dsk::MoeWeights& w, int M, int phases = 3) {
    dsk::MoeCfg c{};  // the engine's of 2..16 rows: the experts' task queue (DSGB10_MOE_QUEUE=1, model.cu ffn)
    c.dyn = M > 1;
    c.phases = phases;
    dsk::moe_routed(dq, dqs, M, dl, db, E, 1.5f, w, wsn, yn, c, s, in, wn);
  };
  auto run_w = [&](const dsk::MoeWeights& w, int M, int gq, int phases = 7) {
    if (phases & 1) dsk::router_topk_oea(dl, db, M, E, iw, ww, 1.5f, s, nullptr, nullptr, true);
    dsk::moe_rows(dq, dqs, M, iw, ww, w, wsw, yw, s, gq, phases);
  };
  struct Graph {
    cudaGraph_t g;
    cudaGraphExec_t e;
  };
  auto capture = [&](auto&& f) {
    Graph g;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    f();
    CUDA_CHECK(cudaStreamEndCapture(s, &g.g));
    CUDA_CHECK(cudaGraphInstantiate(&g.e, g.g, 0));
    return g;
  };
  auto drop = [](Graph& g) { CUDA_CHECK(cudaGraphExecDestroy(g.e)); CUDA_CHECK(cudaGraphDestroy(g.g)); };
  auto play = [&](const Graph& g) {
    CUDA_CHECK(cudaGraphLaunch(g.e, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  };
  // Routings, as places 0..127 (then expert (37 p + 11) % 128): 0 spread, every expert picked by as many rows as any other; 1 hot, two experts
  // picked by every row; 2 the same six; 3 copy-like (four by every row, two by every fifth row's group); 4 / 5 two / four sessions, each with
  // nine experts of its own; 6 random. U: the experts of 0 and 1. The logits make the router pick them; false: not this U at M rows.
  const char* rname[] = {"spread", "hot", "same 6", "copy-like", "2 sessions", "4 sessions", "random"};
  auto route = [&](int kind, int M, int U) {
    std::vector<float> h((size_t)MX * E, -9.f);
    std::vector<int> all;
    for (int r = 0; r < MX; ++r) {
      std::vector<int> row;
      for (int k = 0; k < 6; ++k) {
        int p = 0;
        if (kind == 0) p = (r * 6 + k) % U;
        else if (kind == 1) p = k < 2 ? k : 2 + (r * 4 + k - 2) % (U - 2);
        else if (kind == 2) p = k;
        else if (kind == 3) p = k < 4 ? k : 4 + 8 * (k - 4) + r / 5;
        else if (kind == 4 || kind == 5) {
          const int S = kind == 4 ? 2 : 4, sess = r * S / M;
          p = 9 * sess + (k < 3 ? k : 3 + (r + k) % 6);
        } else do p = (int)(rnd() % kPoolE);
          while (std::find(row.begin(), row.end(), p) != row.end());
        row.push_back(p);
        const int id = (37 * p + 11) % kPoolE;
        h[(size_t)r * E + id] = 2.5f - 0.3f * ((k + r) % 6) + 0.01f * (float)(rnd() % 8);
        if (r < M) all.push_back(id);
      }
    }
    std::sort(all.begin(), all.end());
    const int n = (int)(std::unique(all.begin(), all.end()) - all.begin());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(dl, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return n;
  };
  auto clear = [&] {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(yn, 0xFF, (size_t)MX * D * 4));
    CUDA_CHECK(cudaMemset(yw, 0xFF, (size_t)MX * D * 4));
    CUDA_CHECK(cudaMemset(wsn, 0xFF, dsk::moe_hs_offset(MX)));  // not the task counters at its end
    CUDA_CHECK(cudaMemset(wsw, 0xAB, dsk::moe_rows_workspace_bytes()));
    CUDA_CHECK(cudaMemset(in, 0xFF, MX * 24)); CUDA_CHECK(cudaMemset(iw, 0xFF, MX * 24));
    CUDA_CHECK(cudaDeviceSynchronize());
  };
  // outputs + picks + weights + the shared expert's activations that differ between the last N and W calls
  auto differ = [&](int M) {
    const int RB = dsk::row_budget(M);
    const uint8_t *hq, *hs, *nq = wsn + (size_t)RB * 6 * RB * I, *ns = wsn + dsk::moe_hs_offset(M) + (size_t)RB * 6 * RB * (I / 32);
    dsk::moe_rows_shared(wsw, &hq, &hs);
    return diffd(yn, yw, (size_t)M * D) + diffd(in, iw, M * 6) + diffd(wn, ww, M * 6) + diffd(nq, hq, (size_t)M * I) +
           diffd(ns, hs, (size_t)M * (I / 32));
  };
  // ---- bits
  route(0, MX, 54);
  for (int M : {2, 16}) run_n(pool[0], M), run_w(pool[0], M, 0), run_w(pool[0], M, 1);  // every launch once outside a capture
  CUDA_CHECK(cudaDeviceSynchronize());
  for (int M = 2; M <= MX; ++M) {
    size_t bad = 0, cells = 0, ctl = 0, dead = 0, ctl_min = (size_t)-1;
    for (int p = 0; p < 2; ++p) {
      Graph gn = capture([&] { run_n(pool[p], M); });
      Graph gw2 = capture([&] { run_w(pool[p], M, 0); });
      Graph gw1 = capture([&] { run_w(pool[p], M, 1); });
      for (int kind = 0; kind < 7; ++kind) {
        const int n = route(kind, M, std::min(54, 6 * M));
        for (const Graph* g : {&gw2, &gw1}) {
          clear();
          play(gn);
          play(*g);
          const size_t d = differ(M);
          bad += d, ++cells;
          if (d) printf("  bits M=%2d %-10s pool %d %s: FAIL %zu values differ\n", M, rname[kind], p, g == &gw2 ? "W " : "W1", d);
          auto hy = host(yw, (size_t)M * D);
          size_t live = 0;
          for (float v : hy) live += std::isfinite(v) && v != 0.f;
          dead += live < hy.size() / 2;  // a comparison of zeros or NaNs proves nothing
        }
        {  // the picks are the ones asked for, and the control
          auto hi = host(iw, M * 6);
          std::sort(hi.begin(), hi.end());
          const int got = (int)(std::unique(hi.begin(), hi.end()) - hi.begin());
          dead += got != n;
          // the control: EVERY pick's weight of every row moved, by spread amounts (x 1.5, + 0.25 .. 0.75), so no row's output can stay
          // as it was unless the comparison cannot see a change (measured: moving row 0's first weight alone left one cell of
          // M = 4 unchanged, a blind control, not a failure of the path compared above)
          auto hw = host(ww, M * 6);
          for (size_t i = 0; i < hw.size(); ++i) hw[i] = 1.5f * hw[i] + 0.25f + 0.125f * (float)(i % 5);
          CUDA_CHECK(cudaMemcpy(ww, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
          dsk::moe_rows(dq, dqs, M, iw, ww, pool[p], wsw, yw, s);
          CUDA_CHECK(cudaStreamSynchronize(s));
          const size_t moved = diffd(yn, yw, (size_t)M * D);
          ctl += moved == 0;
          ctl_min = std::min(ctl_min, moved);
          if (!moved) printf("  bits M=%2d %-10s pool %d: CONTROL BLIND (every weight moved, the output did not)\n", M, rname[kind], p);
        }
      }
      drop(gn), drop(gw2), drop(gw1);
    }
    const bool ok = !bad && !ctl && !dead;
    g_fail += !ok;
    printf("  bits M=%2d %s %zu comparisons, %zu values differ; controls that did not differ: %zu (the fewest values a control moved: %zu of %zu);"
           " void cells: %zu\n", M, ok ? "ok  " : "FAIL", cells, bad, ctl, ctl_min, (size_t)M * D, dead);
  }
  // ---- the re-route
  {
    std::vector<float> h((size_t)MX * E, -20.f);
    for (int r = 0; r < MX; ++r)
      for (int e = 0; e < kPoolE; ++e) h[(size_t)r * E + e] = 6.f * (float)(rnd() % 4096) / 4096.f - 3.f;
    CUDA_CHECK(cudaMemcpy(dl, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    auto picks = [&](int mode, int M, int sessions) {  // 0 moe_routed, 1 the narrow router, 2 the wide one
      std::vector<int> hs(MX);
      for (int i = 0; i < MX; ++i) hs[i] = sessions > 1 && i >= M / 2;
      CUDA_CHECK(cudaMemcpy(dsess, hs.data(), MX * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(drows, &M, 4, cudaMemcpyHostToDevice));
      clear();
      if (mode == 0) dsk::moe_routed(dq, dqs, M, dl, db, E, 1.5f, pool[0], wsn, yn, dsk::MoeCfg{}, s, in, wn, dsess, drows);
      else dsk::router_topk_oea(dl, db, M, E, in, wn, 1.5f, s, dsess, drows, mode == 1);
      CUDA_CHECK(cudaStreamSynchronize(s));
      return std::make_pair(host(in, M * 6), host(wn, M * 6));
    };
    for (int M : {8, 9, 16})
      for (int sessions : {1, 2}) {
        dsk::oea_set(false);
        const auto off = picks(0, M, sessions);
        dsk::oea_set(true);
        const auto a = picks(0, M, sessions), b = picks(1, M, sessions), c = picks(2, M, sessions);
        dsk::oea_set(false);
        const bool moves = M >= 9 && sessions == 2;  // the only calls moe_routed re-routes
        const bool ctl = !(M == 8 && sessions == 2) || c.first != a.first;
        const bool ok = a == b && (a.first != off.first) == moves && ctl;
        g_fail += !ok;
        printf("  route M=%2d %d session%s %s the narrow router %s moe_routed's picks; re-routed: %s\n", M, sessions, sessions == 1 ? " " : "s",
               ok ? "ok  " : "FAIL", a == b ? "makes" : "does NOT make", a.first != off.first ? "yes" : "no");
      }
  }
  // ---- time
  const char* te = getenv("NARROW_TIME");
  if (!(te && te[0] == '0')) {
    const dsk::GemvCfg cgate{1, 1, 8};  // the engine's
    auto gatef = [&](int M) { dsk::gemv_bf16(dx, M, gate, E, D, glx, nullptr, cgate, false, s); };
    for (int kind : {0, 1})
      for (int M : {16, 12, 8, 4}) {
        struct Pt { int u; double n, w, w1; };
        std::vector<Pt> pts;
        for (int U : {20, 40, 54, 70}) {
          if (U > (kind == 0 ? 6 * M : 4 * M + 2)) continue;
          const int n = route(kind, M, U);
          gatef(M);
          CUDA_CHECK(cudaDeviceSynchronize());
          Graph g[3] = {capture([&] { for (int c = 0; c < kCalls; ++c) gatef(M), run_n(pool[0], M); }),
                        capture([&] { for (int c = 0; c < kCalls; ++c) gatef(M), run_w(pool[0], M, 0); }),
                        capture([&] { for (int c = 0; c < kCalls; ++c) gatef(M), run_w(pool[0], M, 1); })};
          for (auto& q : g) play(q);
          std::vector<double> t[4];
          for (int rd = 0; rd < kRounds; ++rd)
            for (int a = 0; a < 4; ++a) {
              const auto t0 = std::chrono::steady_clock::now();
              play(g[a % 3]);
              t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kCalls);
            }
          double m[4];
          for (int a = 0; a < 4; ++a) std::sort(t[a].begin(), t[a].end()), m[a] = t[a][kRounds / 2];
          for (auto& q : g) drop(q);
          auto alone = [&](auto&& f) { return 1e3 * time_warm([&] { f(); CUDA_CHECK(cudaStreamSynchronize(s)); }, 15); };
          run_n(pool[0], M), run_w(pool[0], M, 0);  // the workspaces hold a whole call before a part runs alone
          const double un = alone([&] { run_n(pool[0], M, 1); }), dn = alone([&] { run_n(pool[0], M, 2); });
          const double uw = alone([&] { run_w(pool[0], M, 0, 3); }), dw = alone([&] { run_w(pool[0], M, 0, 4); });
          const double u1 = alone([&] { run_w(pool[0], M, 1, 3); });
          printf("  TIME-N %-6s M=%2d U=%2d%s N %7.1f | W %7.1f (%+5.1f us, %+4.1f %%) | W1 %7.1f (%+5.1f us, %+4.1f %%) | null %+4.1f us || up N %6.1f"
                 " W %6.1f W1 %6.1f, down N %6.1f W %6.1f\n", kind ? "hot" : "spread", M, n, n == U ? "" : " (NOT the U asked)", m[0], m[1],
                 m[1] - m[0], 100 * (m[1] / m[0] - 1), m[2], m[2] - m[0], 100 * (m[2] / m[0] - 1), m[3] - m[0], un, uw, u1, dn, dw);
          pts.push_back({n, m[0], m[1], m[2]});
        }
        if (pts.size() >= 2) {  // least squares over the experts
          auto fit = [&](double Pt::*f, double& c, double& b) {
            double mx = 0, my = 0, xy = 0, xx = 0;
            for (auto& q : pts) mx += q.u / (double)pts.size(), my += q.*f / (double)pts.size();
            for (auto& q : pts) xy += (q.u - mx) * (q.*f - my), xx += (q.u - mx) * (q.u - mx);
            b = xy / xx, c = my - b * mx;
          };
          double c0, b0, c1, b1, c2, b2;
          fit(&Pt::n, c0, b0), fit(&Pt::w, c1, b1), fit(&Pt::w1, c2, b2);
          printf("  FIT-N  %-6s M=%2d us = fixed + slope x experts: N %.1f + %.2f | W %.1f + %.2f | W1 %.1f + %.2f\n", kind ? "hot" : "spread", M, c0,
                 b0, c1, b1, c2, b2);
        }
      }
  }
  dsk::set_moe_down_async(down0), dsk::set_moe_down_nch(nch0), dsk::set_moe_up_form(form0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaStreamDestroy(s));
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // lines reach a log file even if a check aborts
  g_dir = argc > 1 && argv[1][0] ? argv[1] : std::string(getenv("HOME")) + "/dsgb10-data/kerneltests";
  std::string only = argc > 2 ? argv[2] : "";
  if (only.empty() || only == "act_quant") test_act_quant();
  for (const char* n : {"wq_a", "wkv", "wq_b", "wo_b", "sh_w1", "sh_w2", "ix_wq_b"})
    if (only.empty() || only == "fp8" || only == n) test_gemv_fp8(n);
  if (only.empty() || only == "moe") test_moe();
  if (only.empty() || only == "moe" || only == "mcode") test_moe_code();
  if (only.empty() || only == "woa") test_woa();
  if (only.empty() || only == "head") test_head();
  if (only.empty() || only == "head4") test_head4();
  if (only.empty() || only == "headrg") test_headrg();
  if (only.empty() || only == "norm") test_norm();
  if (only.empty() || only == "norm" || only == "normgemv") test_norm_gemv();
  if (only.empty() || only == "norm" || only == "normgemv" || only == "wqb2") test_wqb_tiles();
  if (only.empty() || only == "fp8" || only == "fp8p" || only == "pers") test_gemv_fp8p();
  if (only.empty() || only == "g16p" || only == "pers") test_gemv16p();
  if (only.empty() || only == "router") test_router();
  if (only.empty() || only == "router" || only == "oea") test_oea_router();
  if (only.empty() || only == "oea") test_oea_moe();
  if (only.empty() || only == "rows16") test_rows16_gemv();
  if (only.empty() || only == "rows16" || only == "rows16moe") test_rows16_moe();
  if (only.empty() || only == "prefill" || only == "p_fp8") test_prefill_fp8();
  if (only.empty() || only == "prefill" || only == "p_fp8" || only == "p_small") g_fail += small_gemms::run(false);
  if (only.empty() || only == "prefill" || only == "p_16") test_prefill_16();
  if (only.empty() || only == "prefill" || only == "p_moe") test_prefill_moe();
  if (only.empty() || only == "prefill" || only == "p_tune") test_pf_tune_env();
  if (only == "bulk") test_bulk();  // the bulk-copy pilot (not in the full run)
  if (only.empty() || only == "upx" || only == "rg") test_upx();
  if (only.empty() || only == "nmoe") test_nmoe();  // the experts of steps of 2 to 16 rows as served; TK_NARROW=1: timed instead
  if (only == "rg") test_rg();  // the exact shared steps' row-group kernels (not in the full run: it times every kernel)
  if (only == "narrow") test_narrow();  // a narrow step's experts on the wide steps' kernels (not in the full run)
  printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
  return g_fail != 0;
}

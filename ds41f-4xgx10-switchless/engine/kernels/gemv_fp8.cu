// FP8 x FP8 block-scaled GEMV for a few activation rows (decode / verify).
//
// Tensor-core version: each warp owns MT tiles of 8 weight rows and a range of k (split-K across
// the warps of a CTA). One m16n8k32 block-scaled MMA per (tile, k-block): A = the activation rows
// (rows >= M are zero; up to 8 rows so are 8..15), B = 8 weight rows. The k order inside a block is permuted so that
// loads are 16 bytes wide and coalesced; the scales are per block, so the permutation is invisible
// in the result. Several weight matrices sharing an input can go in one launch (segments).
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace dsk {

namespace {

constexpr int kU = 4;  // 64-byte steps loaded per batch: MT * kU 16-byte loads in flight per lane

struct Segs {
  Fp8Seg s[kMaxSegs];
  int row0[kMaxSegs + 1];  // prefix sums of N
  int n;
};

// Activations and their scales are read through L1 (they are tiny and every warp reuses them);
// weights stream past L1. Shared memory holds the cross-warp (split-K) partial sums and, with NORM,
// the activations: each CTA computes RMSNorm + act_quant of x itself, while its first weights load.
// RB: the rows it is built for, 8 (k_gemv_fp8) or 16 (k_gemv_fp8_r16: rows 8..15 in the MMAs' upper
// half, lane group g has rows g and g + 8, the odd lanes give row g + 8's scales; the same weight loads
// and MMAs, the activations of half a batch of steps at a time).
// PRE (pre2_mask(), dsk.h): the second weight batch is requested before the wait too.
template <int MT, bool TILED, bool NORM, int RB, bool PRE = false>
__device__ __forceinline__ void gemv_fp8_body(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                                              const Segs& segs, int K, int wn, int wk, NormIn nin) {
  extern __shared__ float red[];  // [wk][RB][rows_cta] (>= 256 + RB); NORM: then q [M][K + 32], s [M][K/32]
  constexpr bool kHi = RB > kLowRows;
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int r_cta = blockIdx.x * rows_cta;
  int si = 0;
  while (si + 1 < segs.n && r_cta >= segs.row0[si + 1]) ++si;
  const uint8_t* __restrict__ W = segs.s[si].W;
  const uint8_t* __restrict__ S = segs.s[si].S;
  const int N = segs.s[si].N;
  const int n_cta = r_cta - segs.row0[si];
  const int n0 = n_cta + wi_n * 8 * MT;
  const int KB = K / 32;

  // 64-byte steps (two k-blocks): lane (g, t) loads 16 bytes of its row at 16t, then trades half
  // with lane t^2 so that it holds 8 bytes of each block at offset 16(t&1) + 8(t>>1).
  const int P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  float c[MT][4];
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
    int n = n0 + 8 * i;
    n = n < N ? n : 0;
    // natural: row-major [N][K]; tiled: [N/8][K/64][8 rows][64 bytes], so a warp's 16-byte loads
    // for one 64-byte step of 8 rows are 512 contiguous bytes
    wrow[i] = TILED ? W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t : W + (size_t)(n + g) * K + 16 * t;
    srow[i] = S + (size_t)(n / 32) * KB;
  }
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, arow_live2 = kHi && g + 8 < M;
  const int red_n = max(wk * RB * rows_cta, 256 + RB), ldq = NORM ? K + 32 : K;  // +32: no bank conflicts
  uint8_t* sq = reinterpret_cast<uint8_t*>(red + red_n);
  uint8_t* ss = sq + (size_t)M * ldq;
  const uint8_t* arow = (NORM ? sq : xq) + (size_t)(arow_live ? g : 0) * ldq + off;
  const uint8_t* srowa = (NORM ? ss : xs) + (size_t)(arow_live ? g : 0) * KB;
  const bool odd = lane & 1, lo = t < 2;
  // kHi: row g + 8, and the scale row this lane gives the MMA (row g + 8 for odd lanes)
  const uint8_t* arow2 = (NORM ? sq : xq) + (size_t)(arow_live2 ? g + 8 : 0) * ldq + off;
  const uint8_t* srowm = odd ? (NORM ? ss : xs) + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
  const bool slive = odd ? arow_live2 : arow_live;

  // Software pipeline: the weights of the next batch are in flight while this one computes. The
  // first batch is requested before waiting on the previous kernel (PDL), since weights never
  // depend on it.
  // Two register buffers used in turn (the loop is unrolled by two so that both stay in registers).
  uint4 ba[kU][MT], bb[kU][MT];
  auto load_w = [&](uint4 (&b)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) b[u][i] = ldg_stream128(wrow[i] + (p + u) * (TILED ? 512 : 64));
  };
  auto comp8 = [&](const uint4 (&b)[kU][MT], int p) {  // up to 8 rows
    uint2 a[kU][2];
    uint32_t sfa[kU][2], sfb[kU][2][MT];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kb = 2 * (p + u) + h;
        if constexpr (NORM) {
          a[u][h] = arow_live ? *reinterpret_cast<const uint2*>(arow + kb * 32) : make_uint2(0, 0);
          sfa[u][h] = (odd || !arow_live) ? 127u : srowa[kb];
        } else {
          a[u][h] = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
          sfa[u][h] = (odd || !arow_live) ? 127u : __ldg(srowa + kb);
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) sfb[u][h][i] = __ldg(srow[i] + kb);
      }
    }
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = b[u][i];
        uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        mma_e4m3_e4m3(c[i], a[u][0].x, 0u, a[u][0].y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa[u][0], sfb[u][0][i]);
        mma_e4m3_e4m3(c[i], a[u][1].x, 0u, a[u][1].y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa[u][1], sfb[u][1][i]);
      }
    }
  };
  // 9..16 rows: rows g and g + 8 (the odd lanes' scales are row g + 8's), the activations of half the
  // batch's steps at a time
  auto comp16 = [&](const uint4 (&b)[kU][MT], int p) {
#pragma unroll
    for (int u0 = 0; u0 < kU; u0 += kU / 2) {
      uint2 a[kU / 2][2], a2[kU / 2][2];
      uint32_t sfa[kU / 2][2], sfb[kU / 2][2][MT];
#pragma unroll
      for (int du = 0; du < kU / 2; ++du) {
        const int u = u0 + du;
        if (p + u >= p1) break;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int kb = 2 * (p + u) + h;
          a[du][h] = a2[du][h] = make_uint2(0, 0);
          if constexpr (NORM) {
            if (arow_live) a[du][h] = *reinterpret_cast<const uint2*>(arow + kb * 32);
            if (arow_live2) a2[du][h] = *reinterpret_cast<const uint2*>(arow2 + kb * 32);
            sfa[du][h] = slive ? srowm[kb] : 127u;
          } else {
            if (arow_live) a[du][h] = __ldg(reinterpret_cast<const uint2*>(arow + kb * 32));
            if (arow_live2) a2[du][h] = __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32));
            sfa[du][h] = slive ? __ldg(srowm + kb) : 127u;
          }
#pragma unroll
          for (int i = 0; i < MT; ++i) sfb[du][h][i] = __ldg(srow[i] + kb);
        }
      }
#pragma unroll
      for (int du = 0; du < kU / 2; ++du) {
        const int u = u0 + du;
        if (p + u >= p1) break;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint4 w = b[u][i];
          uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
          uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
          mma_e4m3_e4m3(c[i], a[du][0].x, a2[du][0].x, a[du][0].y, a2[du][0].y, lo ? w.x : r0, lo ? w.y : r1,
                        sfa[du][0], sfb[du][0][i]);
          mma_e4m3_e4m3(c[i], a[du][1].x, a2[du][1].x, a[du][1].y, a2[du][1].y, lo ? r0 : w.z, lo ? r1 : w.w,
                        sfa[du][1], sfb[du][1][i]);
        }
      }
    }
  };
  auto comp = [&](const uint4 (&b)[kU][MT], int p) {
    if constexpr (kHi) comp16(b, p);
    else comp8(b, p);
  };
  load_w(ba, p0);
  const bool pre2 = PRE && p0 + kU < p1;
  if (pre2) load_w(bb, p0 + kU);
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    const bool first = blockIdx.x == 0;
    rmsnorm_rows<RB>(nin.x, K, nin.w, M, K, nin.eps, red, first ? nin.y : nullptr, K, sq, ldq, ss,
                     first ? nin.q : nullptr, first ? nin.qs : nullptr);
    __syncthreads();
  }
  for (int p = p0; p < p1; p += 2 * kU) {
    if (p + kU < p1 && !(pre2 && p == p0)) load_w(bb, p + kU);
    comp(ba, p);
    if (p + kU >= p1) break;
    if (p + 2 * kU < p1) load_w(ba, p + 2 * kU);
    comp(bb, p + kU);
  }

  // Partial sums per k-slice -> smem [wk][m][row], then a fixed-order sum over the slices.
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    int r = wi_n * 8 * MT + 8 * i + 2 * t;
    red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
    red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    if constexpr (kHi) {
      red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
      red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
    }
  }
  __syncthreads();
  __nv_bfloat16* __restrict__ y = segs.s[si].y;
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    int m = idx / rows_cta, r = idx - m * rows_cta;
    if (n_cta + r >= N) continue;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    y[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
  }
}

template <int MT, bool TILED, bool NORM, bool PRE = false>
__global__ void __launch_bounds__(512) k_gemv_fp8(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                   int M, Segs segs, int K, int wn, int wk, NormIn nin) {
  gemv_fp8_body<MT, TILED, NORM, kLowRows, PRE>(xq, xs, M, segs, K, wn, wk, nin);
}

// 9..16 rows, one tile per warp. (512, 1): up to 128 registers.
template <bool TILED, bool NORM>
__global__ void __launch_bounds__(512, 1) k_gemv_fp8_r16(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                          int M, Segs segs, int K, int wn, int wk, NormIn nin) {
  gemv_fp8_body<1, TILED, NORM, kMaxRows>(xq, xs, M, segs, K, wn, wk, nin);
}

template <int MT, bool TILED, bool NORM, int RB, bool PRE = false>
constexpr auto gemv_fp8_kernel() {
  static_assert(!PRE || RB == kLowRows, "the second batch before the wait: up to 8 rows");
  if constexpr (RB == kLowRows) return k_gemv_fp8<MT, TILED, NORM, PRE>;
  else return k_gemv_fp8_r16<TILED, NORM>;
}

// exact wide: the row-group GEMV for wide steps (17..64 rows). k_gemv_fp8_r16 (one tile per warp) for G groups of 16
// activation rows in one launch: every weight step is loaded once (the 16-row kernel's loads), then each group's MMAs
// run on it. A row keeps the 16-row kernel's arithmetic: its warp's k slice, the MMAs in step order, the fixed-order
// sum over the slices, one bf16 rounding. So the outputs are those of G calls of at most 16 rows (and of 8-row calls),
// bit for bit, for 1/G of the weight bytes.
template <bool TILED, int G, int MT>
__global__ void __launch_bounds__(512, 1) k_gemv_fp8_rg(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                         int M, Segs segs, int K, int wn, int wk) {
  constexpr int RB = kMaxRows, KUL = MT == 1 ? kU : 2;  // MT tiles of 8 weight rows per warp (the same bits for any MT)
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int r_cta = blockIdx.x * rows_cta;
  int si = 0;
  while (si + 1 < segs.n && r_cta >= segs.row0[si + 1]) ++si;
  const uint8_t* __restrict__ W = segs.s[si].W;
  const uint8_t* __restrict__ S = segs.s[si].S;
  const int N = segs.s[si].N;
  const int n_cta = r_cta - segs.row0[si];
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    int n = n_cta + wi_n * 8 * MT + 8 * i;
    n = n < N ? n : 0;
    wrow[i] = TILED ? W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t : W + (size_t)(n + g) * K + 16 * t;
    srow[i] = S + (size_t)(n / 32) * KB;
  }
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool odd = lane & 1, lo = t < 2;
  const uint8_t* xa = xq + (size_t)g * K + off;                 // group 0's row g; row g + 8 at + 8 K, group q at + 16 q K
  const uint8_t* xsm = xs + (size_t)(odd ? g + 8 : g) * KB;     // the scale row this lane gives the MMA
  uint32_t lm = 0, lm2 = 0;                                     // bit q: group q's row g / g + 8 is live
#pragma unroll
  for (int q = 0; q < G; ++q) {
    const int mq = M - RB * q;
    lm |= (uint32_t)(g < mq) << q, lm2 |= (uint32_t)(g + 8 < mq) << q;
  }
  float c[G][MT][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i) c[q][i][0] = c[q][i][1] = c[q][i][2] = c[q][i][3] = 0.f;

  uint4 ba[KUL][MT], bb[KUL][MT];
  auto load_w = [&](uint4 (&b)[KUL][MT], int p) {
#pragma unroll
    for (int u = 0; u < KUL; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) b[u][i] = ldg_stream128(wrow[i] + (p + u) * (TILED ? 512 : 64));
  };
  auto comp = [&](const uint4 (&b)[KUL][MT], int p) {
#pragma unroll
    for (int u = 0; u < KUL; ++u) {
      if (p + u >= p1) break;
      const int kb = 2 * (p + u);
      uint2 a0[G], a1[G], d0[G], d1[G];
      uint32_t f0[G], f1[G];
#pragma unroll
      for (int q = 0; q < G; ++q) {
        const bool v1 = lm >> q & 1u, v2 = lm2 >> q & 1u, sv = odd ? v2 : v1;
        const uint8_t* ar = xa + (size_t)q * RB * K + kb * 32;
        a0[q] = a1[q] = d0[q] = d1[q] = make_uint2(0, 0);
        if (v1) a0[q] = __ldg(reinterpret_cast<const uint2*>(ar)), a1[q] = __ldg(reinterpret_cast<const uint2*>(ar + 32));
        if (v2)
          d0[q] = __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * K)),
          d1[q] = __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * K + 32));
        const uint8_t* sr = xsm + (size_t)q * RB * KB + kb;
        f0[q] = sv ? __ldg(sr) : 127u, f1[q] = sv ? __ldg(sr + 1) : 127u;
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t sfb0 = __ldg(srow[i] + kb), sfb1 = __ldg(srow[i] + kb + 1);
        const uint4 w = b[u][i];
        const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        const uint32_t b00 = lo ? w.x : r0, b01 = lo ? w.y : r1, b10 = lo ? r0 : w.z, b11 = lo ? r1 : w.w;
#pragma unroll
        for (int q = 0; q < G; ++q) {
          mma_e4m3_e4m3(c[q][i], a0[q].x, d0[q].x, a0[q].y, d0[q].y, b00, b01, f0[q], sfb0);
          mma_e4m3_e4m3(c[q][i], a1[q].x, d1[q].x, a1[q].y, d1[q].y, b10, b11, f1[q], sfb1);
        }
      }
    }
  };
  load_w(ba, p0);
  pdl_launch_dependents();
  pdl_wait();
  for (int p = p0; p < p1; p += 2 * KUL) {
    if (p + KUL < p1) load_w(bb, p + KUL);
    comp(ba, p);
    if (p + KUL >= p1) break;
    if (p + 2 * KUL < p1) load_w(ba, p + 2 * KUL);
    comp(bb, p + KUL);
  }
  __nv_bfloat16* __restrict__ y = segs.s[si].y;
#pragma unroll
  for (int q = 0; q < G; ++q) {  // each group through the 16-row kernel's reduction
    const int mq = min(RB, M - RB * q);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][1];
      red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][2];
      red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][3];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < mq * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, rr = idx - m * rows_cta;
      if (n_cta + rr >= N) continue;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + rr];
      y[(size_t)(RB * q + m) * N + n_cta + rr] = __float2bfloat16_rn(v);
    }
    __syncthreads();
  }
}

template <bool TILED, int G, int MT>
void launch_fp8_rg(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  for (int i = 0; i < segs.n; ++i)
    if (segs.s[i].N % rows_cta) die("gemv_fp8 (groups): segment %d has N=%d, not a multiple of %d", i, segs.s[i].N, rows_cta);
  const size_t smem = (size_t)std::max(cfg.wk * kMaxRows * rows_cta, 256 + kMaxRows) * sizeof(float);
  launch_pdl(k_gemv_fp8_rg<TILED, G, MT>, dim3(segs.row0[segs.n] / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
             xq, xs, M, segs, K, cfg.wn, cfg.wk);
}

// ---- the slice-serial row-group kernel and its activation tile (DSGB10_WIDE_EXACT_RS) ----
//
// The tile: the activations of a wide step written once in the byte order the MMA's operand wants, so that a lane's 16-byte
// load IS the four operand registers (kernels/README.md; design/gemv-hand/DESIGN.md 4.2). Entry [p][q][h][lane] (16 bytes) =
// {row 16q + g bytes 0-3, row 16q + g + 8 bytes 0-3, row 16q + g bytes 4-7, row 16q + g + 8 bytes 4-7} of the 32-byte block
// 2p + h at the lane's offset 16 (t & 1) + 8 (t >> 1): exactly the uint2 pairs k_gemv_fp8_rg loads and hands to the MMA as
// (a0.x, d0.x, a0.y, d0.y). Rows at or past M are zeros. The scales: [p][g'][q][2] = for scale row g' (0..15) of group q the
// bytes of blocks 2p and 2p + 1, four groups wide (a group at or past G, or a dead row: 127, the rg kernel's default), so a
// lane reads its row's eight bytes in one load.
constexpr int kTileMaxK = 8192;  // the scratch below holds a tile of K bytes up to this
constexpr int kTileGroups = kWideRows / kMaxRows;  // groups the scratch holds: 4 (6 in the 96-row build, 8 in the 128-row build)

__device__ __align__(16) uint8_t g_atile[(size_t)kTileMaxK * kTileGroups * 16];  // [K / 64][G][2][32] x 16 bytes = 64 K bytes at G = 4
// [K / 64][16][4][2] = 2 K bytes for groups 0..3 and, in the 96- and 128-row builds, 2 K bytes more for groups 4..7 behind them
__device__ __align__(16) uint8_t g_stile[(size_t)kTileMaxK * 2 * (kTileGroups > 4 ? 2 : 1)];

__global__ void __launch_bounds__(256) k_atile_fp8(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M, int K,
                                                    int G, uint8_t* __restrict__ at, uint8_t* __restrict__ sc) {
  pdl_wait();  // xq / xs are the previous kernel's output; at / sc the previous GEMV's input
  const int P = K / 64, KB = K / 32;
  const int nA = P * G * 64, nS = P * 64;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nA + nS; i += gridDim.x * blockDim.x) {
    if (i < nA) {
      const int lane = i & 31, h = (i >> 5) & 1, pq = i >> 6, q = pq % G, p = pq / G;
      const int g = lane >> 2, t = lane & 3, off = 16 * (t & 1) + 8 * (t >> 1), kb = 2 * p + h;
      const int r1 = 16 * q + g, r2 = r1 + 8;
      uint2 a = make_uint2(0, 0), d = make_uint2(0, 0);
      if (r1 < M) a = *reinterpret_cast<const uint2*>(xq + (size_t)r1 * K + kb * 32 + off);
      if (r2 < M) d = *reinterpret_cast<const uint2*>(xq + (size_t)r2 * K + kb * 32 + off);
      reinterpret_cast<uint4*>(at)[i] = make_uint4(a.x, d.x, a.y, d.y);
    } else {
      const int j = i - nA, p = j >> 6, rem = j & 63, gs = rem >> 2, q = rem & 3, row = 16 * q + gs;
      uint32_t v = 0x7F7Fu;
      if (q < G && row < M) v = (uint32_t)xs[(size_t)row * KB + 2 * p] | (uint32_t)xs[(size_t)row * KB + 2 * p + 1] << 8;
      reinterpret_cast<uint16_t*>(sc)[j] = (uint16_t)v;
    }
  }
}

#if DSK_WIDE_ROWS > 64
// k_atile_fp8 for 5 to 8 groups (a call of 65 to 128 rows): the same activation entries, and the scales of groups 4..7 as a second
// [p][16][4][2] block of 2 K bytes behind the first (a scale entry j of the second block is group 4 + (j & 3)'s). Its own kernel, so
// that the 4-group tile kernel is the one it was.
__global__ void __launch_bounds__(256) k_atile_fp8w(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M, int K,
                                                     int G, uint8_t* __restrict__ at, uint8_t* __restrict__ sc) {
  pdl_wait();  // xq / xs are the previous kernel's output; at / sc the previous GEMV's input
  const int P = K / 64, KB = K / 32;
  const int nA = P * G * 64, nS = P * 128;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nA + nS; i += gridDim.x * blockDim.x) {
    if (i < nA) {
      const int lane = i & 31, h = (i >> 5) & 1, pq = i >> 6, q = pq % G, p = pq / G;
      const int g = lane >> 2, t = lane & 3, off = 16 * (t & 1) + 8 * (t >> 1), kb = 2 * p + h;
      const int r1 = 16 * q + g, r2 = r1 + 8;
      uint2 a = make_uint2(0, 0), d = make_uint2(0, 0);
      if (r1 < M) a = *reinterpret_cast<const uint2*>(xq + (size_t)r1 * K + kb * 32 + off);
      if (r2 < M) d = *reinterpret_cast<const uint2*>(xq + (size_t)r2 * K + kb * 32 + off);
      reinterpret_cast<uint4*>(at)[i] = make_uint4(a.x, d.x, a.y, d.y);
    } else {
      const int j = i - nA, half = j / (P * 64), jj = j - half * (P * 64), p = jj >> 6, rem = jj & 63, gs = rem >> 2;
      const int q = 4 * half + (rem & 3), row = 16 * q + gs;
      uint32_t v = 0x7F7Fu;
      if (q < G && row < M) v = (uint32_t)xs[(size_t)row * KB + 2 * p] | (uint32_t)xs[(size_t)row * KB + 2 * p + 1] << 8;
      reinterpret_cast<uint16_t*>(sc)[j] = (uint16_t)v;
    }
  }
}
#endif

// One warp walks every K slice of its 8 weight rows in order. A slice's sum starts at +0 (c) and the MMAs of its steps
// accumulate into it in step order; at the slice's end v += c (fp32) and c = +0, so v is the fixed-order sum over the slices
// that k_gemv_fp8_rg takes in its epilogue (`v = 0.f; for j: v += red[j]`), without the warps, the shared memory or the barriers.
// The weight and the tile loads are the same bytes, the MMAs the same operands in the same order: each output is
// k_gemv_fp8_rg's bit for bit. W warps a block lie along the weight rows and read the same tile bytes at the same time.
// CTL (tests only): 1 moves every interior slice end one step later, 2 sums the slices in reverse: both must change bits.
// A 128 build adds G 7 and 8 (calls of 97 to 128 rows) in passes of PQ groups: 3 (three passes, the form of G 5 and 6) or 4 (two
// passes, each the form of G 4); every pass reads the same weight bytes and runs the same MMAs for its rows, so a row's sums are
// the same whatever the pass it falls in. A group past G (the last pass's, when G is not a multiple of PQ) loads nothing and runs no
// MMA.
#if DSK_WIDE_ROWS > 96
template <bool TILED, int G, int CTL = 0, int PQ = 3>
#else
template <bool TILED, int G, int CTL = 0>
#endif
__global__ void __launch_bounds__(512, 1) k_gemv_fp8_rs(const uint8_t* __restrict__ at, const uint8_t* __restrict__ sc, int M,
                                                         Segs segs, int K, int wk) {
#if DSK_WIDE_ROWS > 96
  static_assert(PQ == 3 || PQ == 4, "k_gemv_fp8_rs: passes of 3 or 4 groups");
  constexpr int GQ = G > 6 ? PQ : G > 4 ? 3 : G;  // groups a pass walks (G 5 and 6: 3; G 7 and 8: PQ)
#else
  constexpr int GQ = G > 4 ? 3 : G;   // groups a pass walks: all (one pass over K), or 3 (G 5 and 6: two passes, the second on the weights
                                      // the first read, from L2; G 5's second pass has a dead group, whose rows are past M)
#endif
  constexpr int GA = GQ == 4 ? 2 : GQ;  // groups whose operands for the next step are loaded a step ahead; the others (G 4: groups 2 and 3, whose
                                      // second buffer would not fit the 128 registers) are loaded as the step begins
  constexpr int U = GQ >= 4 ? 1 : GQ <= 2 ? 4 : 2;  // weight steps in flight per lane (a ring of U x 16 bytes); the tile and the scales are one step ahead
  constexpr int UL = U < 2 ? 2 : U;                 // steps a loop turn: a multiple of U (the ring's slot) and of 2 (the tile's two buffers)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * (blockDim.x >> 5) + warp;
  const bool live = tile < segs.row0[segs.n] / 8;
  const int KB = K / 32, P = K / 64;
  const int pend = live ? P : 0;
  int si = 0;
  while (si + 1 < segs.n && 8 * tile >= segs.row0[si + 1]) ++si;
  const uint8_t* __restrict__ W = segs.s[si].W;
  const uint8_t* __restrict__ S = segs.s[si].S;
  const int nl = live ? 8 * tile - segs.row0[si] : 0;
  const uint8_t* wrow = TILED ? W + (size_t)(nl / 8) * 8 * K + g * 64 + 16 * t : W + (size_t)(nl + g) * K + 16 * t;
  const uint8_t* srow = S + (size_t)(nl / 32) * KB;
  const uint8_t* atp = at + (size_t)lane * 16;
  const uint8_t* stp = sc + (size_t)((lane & 1) ? g + 8 : g) * 8;  // the scale row this lane gives the MMA
  [[maybe_unused]] const uint8_t* stp2 = stp + (size_t)K * 2;       // G 5 to 8: the same row of the block for groups 4..7
  const bool lo = t < 2;
  constexpr int kStepB = TILED ? 512 : 64;

  struct Act {
    uint4 a[GQ][2];
    uint2 s;
    uint2 s2;  // G 5 to 8: the scale words of groups 4..7
  };
#pragma unroll
  for (int qb = 0; qb < G; qb += GQ) {
    uint4 wb[U];
#pragma unroll
    for (int s = 0; s < U; ++s) {
      wb[s] = make_uint4(0, 0, 0, 0);
      if (s < pend) wb[s] = ldg_stream128(wrow + s * kStepB);
    }
    if (qb == 0) {
      pdl_launch_dependents();
      pdl_wait();
    }
    // The tile and its scales are the tile kernel's output, and this kernel follows it by PDL: they are read with ld.global.ca
    // (__ldca), never ld.global.nc (__ldg): ptxas may schedule an .nc load above griddepcontrol.wait (with __ldg it does so for the
    // first step's scale load), and the first step's scales would then be the previous call's.
    Act ab[2] = {};
    auto load_head = [&](Act& b, int step) {  // groups 0 .. GA - 1 and the activation scales of a step
      const uint8_t* ap = atp + (size_t)step * (G * 1024) + qb * 1024;
#pragma unroll
      for (int q = 0; q < GA; ++q) {
#if DSK_WIDE_ROWS > 96
        if (G > 6 && qb + q >= G) continue;  // a group past G (7 and 8 groups only): nothing to load
#endif
#pragma unroll
        for (int h = 0; h < 2; ++h) b.a[q][h] = __ldca(reinterpret_cast<const uint4*>(ap + q * 1024 + h * 512));
      }
      b.s = __ldca(reinterpret_cast<const uint2*>(stp + (size_t)step * 128));
      if constexpr (G > 4) b.s2 = __ldca(reinterpret_cast<const uint2*>(stp2 + (size_t)step * 128));
    };
    auto load_tail = [&](Act& b, int step) {  // groups GA .. GQ - 1 (none when GA == GQ)
      const uint8_t* ap = atp + (size_t)step * (G * 1024) + qb * 1024;
#pragma unroll
      for (int q = GA; q < GQ; ++q) {
#if DSK_WIDE_ROWS > 96
        if (G > 6 && qb + q >= G) continue;
#endif
#pragma unroll
        for (int h = 0; h < 2; ++h) b.a[q][h] = __ldca(reinterpret_cast<const uint4*>(ap + q * 1024 + h * 512));
      }
    };
    if (0 < pend) load_head(ab[0], 0);

    float c[GQ][4], v[GQ][4];
#pragma unroll
    for (int q = 0; q < GQ; ++q)
#pragma unroll
      for (int k = 0; k < 4; ++k) c[q][k] = v[q][k] = 0.f;
    [[maybe_unused]] float part[CTL == 2 ? 16 : 1][CTL == 2 ? GQ * 4 : 1];  // CTL 2: every slice's sum, summed in reverse at the end
    // Slice j ends after step floor(P (j + 1) / wk) - 1. acc = P (j + 1): that step is the first with (step + 2) wk > acc (every
    // slice has a step: wk <= P), so one register and one multiply a step stand for the end, its remainder and the division.
    int acc = P;
    [[maybe_unused]] int j = 0;

    for (int p = 0; p < pend; p += UL) {
#pragma unroll
      for (int s = 0; s < UL; ++s) {
        const int step = p + s;
        if (step >= pend) break;
        if (step + 1 < pend) load_head(ab[(s + 1) & 1], step + 1);
        if (GA < GQ) load_tail(ab[s & 1], step);
        const Act& b = ab[s & 1];
        const uint4 w = wb[s % U];
        const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        const uint32_t b00 = lo ? w.x : r0, b01 = lo ? w.y : r1, b10 = lo ? r0 : w.z, b11 = lo ? r1 : w.w;
        const uint32_t wsc = __ldg(reinterpret_cast<const uint16_t*>(srow + 2 * step));  // the weight scales of blocks 2 step, 2 step + 1
        const uint32_t sfb0 = wsc & 0xFFu, sfb1 = wsc >> 8;
#pragma unroll
        for (int q = 0; q < GQ; ++q) {
          const int qg = qb + q;  // the group
#if DSK_WIDE_ROWS > 96
          if (G > 6 && qg >= G) continue;  // a group past G: no MMA (its outputs are never stored)
#endif
          const uint32_t word = G > 4 && qg >= 4 ? ((qg & 2) ? b.s2.y : b.s2.x) : ((qg & 2) ? b.s.y : b.s.x);
          const uint32_t f0 = __byte_perm(word, 0, 0x4440 | ((qg & 1) * 2)), f1 = __byte_perm(word, 0, 0x4440 | ((qg & 1) * 2 + 1));
          mma_e4m3_e4m3(c[q], b.a[q][0].x, b.a[q][0].y, b.a[q][0].z, b.a[q][0].w, b00, b01, f0, sfb0);
          mma_e4m3_e4m3(c[q], b.a[q][1].x, b.a[q][1].y, b.a[q][1].z, b.a[q][1].w, b10, b11, f1, sfb1);
        }
        if (step + U < pend) wb[s % U] = ldg_stream128(wrow + (size_t)(step + U) * kStepB);
        const bool fire = CTL == 1 ? (j == wk - 1 ? step + 1 == P : (step + 1) * wk > acc) : (step + 2) * wk > acc;
        if (fire) {  // the end of slice j: v += c, c = +0
          if constexpr (CTL == 2) {
#pragma unroll
            for (int q = 0; q < GQ; ++q)
#pragma unroll
              for (int k = 0; k < 4; ++k) part[j][q * 4 + k] = c[q][k];
          } else {
#pragma unroll
            for (int q = 0; q < GQ; ++q)
#pragma unroll
              for (int k = 0; k < 4; ++k) v[q][k] += c[q][k];
          }
#pragma unroll
          for (int q = 0; q < GQ; ++q)
#pragma unroll
            for (int k = 0; k < 4; ++k) c[q][k] = 0.f;
          ++j;
          acc += P;
        }
      }
    }
    if constexpr (CTL == 2) {
      for (int jj = wk - 1; jj >= 0; --jj)
#pragma unroll
        for (int q = 0; q < GQ; ++q)
#pragma unroll
          for (int k = 0; k < 4; ++k) v[q][k] += part[jj][q * 4 + k];
    }
    if (live) {
      // the output's place is found again from the tile index (hidden from the optimiser, so that the segment, its row count and
      // its output pointer do not stay in registers through the loop)
      int tile2 = tile;
      asm volatile("" : "+r"(tile2));
      int sj = 0;
      while (sj + 1 < segs.n && 8 * tile2 >= segs.row0[sj + 1]) ++sj;
      __nv_bfloat16* __restrict__ y = segs.s[sj].y;
      const int N = segs.s[sj].N;
      const int n = 8 * tile2 - segs.row0[sj];
#pragma unroll
      for (int q = 0; q < GQ; ++q) {
        const int m0 = 16 * (qb + q) + g, m1 = m0 + 8;
        if (m0 < M) {
          y[(size_t)m0 * N + n + 2 * t] = __float2bfloat16_rn(v[q][0]);
          y[(size_t)m0 * N + n + 2 * t + 1] = __float2bfloat16_rn(v[q][1]);
        }
        if (m1 < M) {
          y[(size_t)m1 * N + n + 2 * t] = __float2bfloat16_rn(v[q][2]);
          y[(size_t)m1 * N + n + 2 * t + 1] = __float2bfloat16_rn(v[q][3]);
        }
      }
    }
  }
}

template <bool TILED, int G, int CTL>
void launch_fp8_rs(const uint8_t* at, const uint8_t* sc, int M, const Segs& segs, int K, GemvCfg cfg, int w, cudaStream_t st) {
  const int ntile = segs.row0[segs.n] / 8;
  launch_pdl(k_gemv_fp8_rs<TILED, G, CTL>, dim3((ntile + w - 1) / w), dim3(32 * w), 0, st, cfg.pdl, at, sc, M, segs, K, cfg.wk);
}
#if DSK_WIDE_ROWS > 96
template <bool TILED, int G, int CTL, int PQ>
void launch_fp8_rs8(const uint8_t* at, const uint8_t* sc, int M, const Segs& segs, int K, GemvCfg cfg, int w, cudaStream_t st) {
  const int ntile = segs.row0[segs.n] / 8;
  launch_pdl(k_gemv_fp8_rs<TILED, G, CTL, PQ>, dim3((ntile + w - 1) / w), dim3(32 * w), 0, st, cfg.pdl, at, sc, M, segs, K, cfg.wk);
}
// 7 and 8 groups (a 128 build, calls of 97 to 128 rows): the passes of rs_pass() groups; the controls as for the other group counts.
static void dispatch_rs8(const uint8_t* at, const uint8_t* sc, int M, const Segs& segs, int K, GemvCfg cfg, int w, cudaStream_t st,
                         int ctl) {
  const int G = (M + kMaxRows - 1) / kMaxRows, pq = rs_pass();
  const int key = ((G == 8) * 2 + (pq == 4)) * 4 + (ctl == 0 ? (cfg.tiled ? 1 : 0) : ctl + 1);
  switch (key) {
    case 0: launch_fp8_rs8<false, 7, 0, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 1: launch_fp8_rs8<true, 7, 0, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 2: launch_fp8_rs8<true, 7, 1, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 3: launch_fp8_rs8<true, 7, 2, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 4: launch_fp8_rs8<false, 7, 0, 4>(at, sc, M, segs, K, cfg, w, st); break;
    case 5: launch_fp8_rs8<true, 7, 0, 4>(at, sc, M, segs, K, cfg, w, st); break;
    case 6: launch_fp8_rs8<true, 7, 1, 4>(at, sc, M, segs, K, cfg, w, st); break;
    case 7: launch_fp8_rs8<true, 7, 2, 4>(at, sc, M, segs, K, cfg, w, st); break;
    case 8: launch_fp8_rs8<false, 8, 0, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 9: launch_fp8_rs8<true, 8, 0, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 10: launch_fp8_rs8<true, 8, 1, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 11: launch_fp8_rs8<true, 8, 2, 3>(at, sc, M, segs, K, cfg, w, st); break;
    case 12: launch_fp8_rs8<false, 8, 0, 4>(at, sc, M, segs, K, cfg, w, st); break;
    case 13: launch_fp8_rs8<true, 8, 0, 4>(at, sc, M, segs, K, cfg, w, st); break;
    case 14: launch_fp8_rs8<true, 8, 1, 4>(at, sc, M, segs, K, cfg, w, st); break;
    default: launch_fp8_rs8<true, 8, 2, 4>(at, sc, M, segs, K, cfg, w, st); break;
  }
}
#endif

// Persistent version: k_gemv_fp8's arithmetic for mt = wn = 1 (tiles of 8 weight rows, wk warps along
// K) with tiled weights, on a grid of about one CTA per SM, each taking a contiguous run of tiles.
// Warp w streams slice w of every tile of its run through a ring of S 512-byte stages in shared
// memory, filled by cp.async: lane l copies (and later reads) bytes 16l..16l+15 of each 64-byte step
// of the 8 rows, the bytes k_gemv_fp8's lane l loads, so no lane waits on another's copies; lane 0
// also copies the step's two block scales, which the warp reads after a __syncwarp. The ring holds
// no registers, so a CTA requests S stages per warp before waiting on the previous kernel (PDL: during
// a collective, while the DRAM has nothing else to do) and keeps S in flight until its run ends,
// with no waves. Per tile the slices' partial sums meet in shared memory (two buffers, one barrier
// per tile) and are added in slice order: the outputs are k_gemv_fp8's with the same wk, bit for bit.
constexpr int kRingS[] = {16, 12, 8, 4};  // ring depths instantiated, deepest first
constexpr size_t kRingBudget = 80 * 1024;  // the auto ring's shared memory per CTA: hc_project's 16 KB
                                           // still fits beside it on the SM

size_t fp8p_smem(int S, int wk, int M, int K, bool norm) {
  return (size_t)wk * S * 516 + (size_t)2 * wk * 64 * sizeof(float) +
         (norm ? (size_t)M * (K + 32) + (size_t)M * (K / 32) : 0);
}

template <int S, bool NORM>
__global__ void __launch_bounds__(512) k_gemv_fp8p(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                    int M, Segs segs, int K, int ntile, NormIn nin) {
  // ring [wk][S][512] | the steps' scale words [wk][S] | red [2][wk][8][8] | NORM: q [M][K + 32], s [M][K/32]
  extern __shared__ __align__(16) uint8_t sm[];
  const int wk = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int P = K / 64, KB = K / 32, ldq = NORM ? K + 32 : K;
  uint8_t* const ring = sm + (size_t)warp * S * 512 + 16 * lane;
  uint32_t* const ssc = reinterpret_cast<uint32_t*>(sm + (size_t)wk * S * 512) + warp * S;
  float* const red = reinterpret_cast<float*>(sm + (size_t)wk * S * 516);
  uint8_t* const sq = reinterpret_cast<uint8_t*>(red + 2 * wk * 64);
  uint8_t* const ss = sq + (size_t)M * ldq;
  const int p0 = (P * warp) / wk, p1 = (P * (warp + 1)) / wk;
  const int t0 = (int)((long long)ntile * blockIdx.x / gridDim.x);
  const int t1 = (int)((long long)ntile * (blockIdx.x + 1) / gridDim.x);

  // the issue cursor: tile it of segment is, step ip, ring slot si
  int it = t0, ip = p0, is = 0, si = 0;
  while (is + 1 < segs.n && 8 * it >= segs.row0[is + 1]) ++is;
  auto issue = [&]() {
    if (it < t1) {
      const int n = 8 * it - segs.row0[is];
      cp_async16(ring + si * 512, segs.s[is].W + (size_t)n * K + (size_t)ip * 512 + 16 * lane);
      if (lane == 0) {  // the aligned word holding blocks 2 ip, 2 ip + 1 of the tile's scale row
        const uintptr_t a = reinterpret_cast<uintptr_t>(segs.s[is].S + (size_t)(n / 32) * KB + 2 * ip);
        cp_async4(ssc + si, reinterpret_cast<const void*>(a & ~(uintptr_t)3));
      }
      if (++ip == p1) {
        ip = p0;
        if (++it < t1)
          while (is + 1 < segs.n && 8 * it >= segs.row0[is + 1]) ++is;
      }
    }
    cp_async_commit();  // empty past the run's end: every stage is one group
    si = si + 1 == S ? 0 : si + 1;
  };
#pragma unroll 1
  for (int i = 0; i < S; ++i) issue();
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    const bool first = blockIdx.x == 0;
    rmsnorm_rows(nin.x, K, nin.w, M, K, nin.eps, red, first ? nin.y : nullptr, K, sq, ldq, ss, first ? nin.q : nullptr,
                 first ? nin.qs : nullptr);
    __syncthreads();
  }
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* arow = (NORM ? sq : xq) + (size_t)(live ? g : 0) * ldq + off;
  const uint8_t* srowa = (NORM ? ss : xs) + (size_t)(live ? g : 0) * KB;
  int slot = 0, cs = 0;
  while (cs + 1 < segs.n && 8 * t0 >= segs.row0[cs + 1]) ++cs;
#pragma unroll 1
  for (int tl = t0; tl < t1; ++tl) {
    while (cs + 1 < segs.n && 8 * tl >= segs.row0[cs + 1]) ++cs;
    const int n = 8 * tl - segs.row0[cs];
    const int sb = (int)(reinterpret_cast<uintptr_t>(segs.s[cs].S + (size_t)(n / 32) * KB) & 3);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      cp_async_wait<S - 1>();  // this stage's group, and lane 0's scale word once the warp syncs
      __syncwarp();
      const uint4 w = *reinterpret_cast<const uint4*>(ring + slot * 512);
      const uint32_t sw = ssc[slot] >> (8 * ((sb + 2 * p) & 3));
      __syncwarp();  // the slot is read: refill it
      issue();
      slot = slot + 1 == S ? 0 : slot + 1;
      uint2 a[2];
      uint32_t sfa[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kb = 2 * p + h;
        if constexpr (NORM) {
          a[h] = live ? *reinterpret_cast<const uint2*>(arow + kb * 32) : make_uint2(0, 0);
          sfa[h] = (odd || !live) ? 127u : srowa[kb];
        } else {
          a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
          sfa[h] = (odd || !live) ? 127u : __ldg(srowa + kb);
        }
      }
      const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
      const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
      mma_e4m3_e4m3(c, a[0].x, 0u, a[0].y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa[0], sw & 0xFFu);
      mma_e4m3_e4m3(c, a[1].x, 0u, a[1].y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa[1], (sw >> 8) & 0xFFu);
    }
    // the slices' partial sums, then k_gemv_fp8's fixed-order sum over them
    float* rd = red + (tl & 1) * wk * 64;
    rd[(warp * 8 + g) * 8 + 2 * t] = c[0];
    rd[(warp * 8 + g) * 8 + 2 * t + 1] = c[1];
    __syncthreads();
    if (threadIdx.x < M * 8) {
      const int m = threadIdx.x >> 3, r = threadIdx.x & 7;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += rd[(j * 8 + m) * 8 + r];
      segs.s[cs].y[(size_t)m * segs.s[cs].N + n + r] = __float2bfloat16_rn(v);
    }
  }
}

// CUDA-core version: one warp per weight row pair, lanes across K in 16-byte chunks, fp32 FMAs.
template <int M_>
__global__ void __launch_bounds__(256) k_gemv_fp8_cc(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                     const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                     int N, int K, __nv_bfloat16* __restrict__ y) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int KB = K / 32;
  uint8_t* sa = smem;                                     // [M_][K]
  float* ssc = reinterpret_cast<float*>(smem + M_ * K);   // [M_][KB] scales as fp32
  for (int i = threadIdx.x; i < M_ * K / 16; i += blockDim.x)
    reinterpret_cast<uint4*>(sa)[i] = __ldg(reinterpret_cast<const uint4*>(xq) + i);
  for (int i = threadIdx.x; i < M_ * KB; i += blockDim.x) ssc[i] = ue8m0_to_f32(xs[i]);
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = (blockIdx.x * (blockDim.x >> 5) + warp) * 2;
  if (n >= N) return;
  float acc[2][M_];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int m = 0; m < M_; ++m) acc[r][m] = 0.f;
  const int nch = K / 16;
  for (int ch = lane; ch < nch; ch += 32) {
    const int kb = ch >> 1;
    uint4 w[2];
    w[0] = ldg_stream128(W + (size_t)n * K + ch * 16);
    w[1] = ldg_stream128(W + (size_t)(n + 1) * K + ch * 16);
    float wf[2][16];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t* wv = &w[r].x;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        wf[r][2 * j] = f.x;
        wf[r][2 * j + 1] = f.y;
      }
    }
    const float sw0 = ue8m0_to_f32(__ldg(S + (size_t)(n / 32) * KB + kb));
#pragma unroll
    for (int m = 0; m < M_; ++m) {
      uint4 av = *reinterpret_cast<const uint4*>(sa + m * K + ch * 16);
      const uint32_t* a32 = &av.x;
      float p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(a32[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        p0 = fmaf(f.x, wf[0][2 * j], fmaf(f.y, wf[0][2 * j + 1], p0));
        p1 = fmaf(f.x, wf[1][2 * j], fmaf(f.y, wf[1][2 * j + 1], p1));
      }
      const float sc = ssc[m * KB + kb] * sw0;
      acc[0][m] = fmaf(p0, sc, acc[0][m]);
      acc[1][m] = fmaf(p1, sc, acc[1][m]);
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int m = 0; m < M_; ++m) {
      float v = warp_sum(acc[r][m]);
      if (lane == 0) y[(size_t)m * N + n + r] = __float2bfloat16_rn(v);
    }
}

template <int MT, bool TILED, bool NORM, int RB = kLowRows>
void launch_fp8(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, GemvCfg cfg, const NormIn& nin,
                cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  for (int i = 0; i < segs.n; ++i)
    if (segs.s[i].N % rows_cta) die("gemv_fp8: segment %d has N=%d, not a multiple of %d", i, segs.s[i].N, rows_cta);
  size_t smem = (size_t)std::max(cfg.wk * RB * rows_cta, 256 + RB) * sizeof(float);
  if (NORM) smem += (size_t)M * (K + 32) + (size_t)M * (K / 32);
  if (smem > 96 * 1024) die("gemv_fp8: M=%d K=%d wk=%d needs %zu bytes of shared memory", M, K, cfg.wk, smem);
  // kPre: the normed GEMVs with one tile per warp, up to 8 rows (MT == 1, NORM, RB == kLowRows).
  constexpr bool kPre = MT == 1 && NORM && RB == kLowRows;
  const bool pre = kPre && (pre2_mask() & 1);
  static bool attr = false;
  if (NORM && !attr) {
    CUDA_CHECK(cudaFuncSetAttribute(gemv_fp8_kernel<MT, TILED, NORM, RB>(), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    96 * 1024));
    if constexpr (kPre)
      CUDA_CHECK(cudaFuncSetAttribute(gemv_fp8_kernel<MT, TILED, NORM, RB, true>(),
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    attr = true;
  }
  dim3 grid(segs.row0[segs.n] / rows_cta), block(32 * cfg.wn * cfg.wk);
  if constexpr (kPre)
    if (pre) {
      launch_pdl(gemv_fp8_kernel<MT, TILED, NORM, RB, true>(), grid, block, smem, st, cfg.pdl, xq, xs, M, segs, K, cfg.wn,
                 cfg.wk, nin);
      return;
    }
  launch_pdl(gemv_fp8_kernel<MT, TILED, NORM, RB>(), grid, block, smem, st, cfg.pdl, xq, xs, M, segs, K, cfg.wn, cfg.wk,
             nin);
}

int sm_count() {
  static const int n = [] {
    int d = 0, c = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d));
    return c;
  }();
  return n;
}

template <int S, bool NORM>
void launch_fp8p(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, int wk, int ctas, size_t smem,
                 bool pdl, const NormIn& nin, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8p<S, NORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8p<S, NORM>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  launch_pdl(k_gemv_fp8p<S, NORM>, dim3(ctas), dim3(32 * wk), smem, st, pdl, xq, xs, M, segs, K, segs.row0[segs.n] / 8,
             nin);
}

// The persistent kernel's grid and ring: as asked, or one CTA per SM (at most one per tile) and the
// deepest ring within kRingBudget, but no deeper than a warp's whole run. False when even the
// shallowest ring does not fit: the caller runs k_gemv_fp8.
template <bool NORM>
bool persist_fp8(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, GemvCfg cfg, const NormIn& nin,
                 cudaStream_t st) {
  const int ntile = segs.row0[segs.n] / 8, wk = cfg.wk;
  const int ctas = std::min(ntile, cfg.ctas > 0 ? cfg.ctas : sm_count());
  int S = cfg.ring;
  if (S == 0) {
    const int run = (ntile + ctas - 1) / ctas * ((K / 64 + wk - 1) / wk);  // a warp's stages at most
    for (int s : kRingS)
      if (fp8p_smem(s, wk, M, K, NORM) <= kRingBudget && (S == 0 || s >= run)) S = s;
    if (S == 0) S = 4;
  }
  const size_t smem = fp8p_smem(S, wk, M, K, NORM);
  if (smem > 99 * 1024) return false;
  if (wk > 16 || wk > K / 64) die("gemv_fp8: persistent kernel, wk=%d S=%d", wk, S);
  switch (S) {
    case 16: launch_fp8p<16, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 12: launch_fp8p<12, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 8: launch_fp8p<8, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 4: launch_fp8p<4, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    default: die("gemv_fp8: ring %d (4, 8, 12 or 16)", S);
  }
  return true;
}

template <bool NORM>
void dispatch_fp8(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                  const NormIn& nin, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || K % 64 || nseg < 1 || nseg > kMaxSegs || cfg.wn * cfg.wk > 16 || (NORM && K % 256))
    die("gemv_fp8: unsupported call M=%d K=%d nseg=%d", M, K, nseg);
  Segs segs{};
  segs.n = nseg;
  segs.row0[0] = 0;
  bool aligned = true;  // the persistent kernel copies scales as aligned words
  for (int i = 0; i < nseg; ++i) {
    segs.s[i] = seg[i], segs.row0[i + 1] = segs.row0[i] + seg[i].N;
    aligned = aligned && reinterpret_cast<uintptr_t>(seg[i].S) % 4 == 0 && reinterpret_cast<uintptr_t>(seg[i].W) % 16 == 0;
  }
  if (M > kLowRows) {  // 9..16 rows: one tile per warp (the same bits as any mt; mt 2 and 4 would spill)
    if (cfg.tiled) launch_fp8<1, true, NORM, kMaxRows>(xq, xs, M, segs, K, cfg, nin, st);
    else launch_fp8<1, false, NORM, kMaxRows>(xq, xs, M, segs, K, cfg, nin, st);
    return;
  }
  if (NORM && cfg.ring < 0 && cfg.tiled && M <= persist_rows()) cfg.ring = 0, cfg.mt = cfg.wn = 1;
  if (cfg.ring >= 0 && cfg.tiled && cfg.mt == 1 && cfg.wn == 1 && aligned) {
    for (int i = 0; i < nseg; ++i)
      if (seg[i].N % 8) die("gemv_fp8: segment %d has N=%d, not a multiple of 8", i, seg[i].N);
    if (persist_fp8<NORM>(xq, xs, M, segs, K, cfg, nin, st)) return;
  }
  switch (cfg.mt * 2 + cfg.tiled) {
    case 2: launch_fp8<1, false, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 3: launch_fp8<1, true, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 4: launch_fp8<2, false, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 5: launch_fp8<2, true, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 8: launch_fp8<4, false, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 9: launch_fp8<4, true, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    default: die("gemv_fp8: mt=%d", cfg.mt);
  }
}

template <int M_>
void launch_fp8_cc(const uint8_t* xq, const uint8_t* xs, const uint8_t* W, const uint8_t* S, int N, int K,
                   __nv_bfloat16* y, cudaStream_t st) {
  size_t smem = (size_t)M_ * K + (size_t)M_ * (K / 32) * 4;
  static bool attr_set = false;
  if (!attr_set) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8_cc<M_>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    attr_set = true;
  }
  int warps = 8;
  k_gemv_fp8_cc<M_><<<(N / 2 + warps - 1) / warps, 32 * warps, smem, st>>>(xq, xs, W, S, N, K, y);
  CUDA_CHECK(cudaGetLastError());
}

// natural [N][K] -> tiled [N/8][K/64][8][64]
__global__ void k_tile_fp8(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int P = K / 64;
  size_t n16 = (size_t)N * K / 16;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    size_t row = i / (K / 16), c = i % (K / 16);  // source row, 16-byte chunk
    size_t p = c / 4, q = c % 4;
    size_t d = ((row / 8) * P + p) * 512 + (row % 8) * 64 + q * 16;
    reinterpret_cast<uint4*>(dst)[d / 16] = reinterpret_cast<const uint4*>(src)[i];
  }
}

}  // namespace

void tile_fp8(const uint8_t* src, uint8_t* dst, int N, int K, cudaStream_t st) {
  if (N % 8 || K % 64) die("tile_fp8: N=%d K=%d", N, K);
  k_tile_fp8<<<1024, 256, 0, st>>>(src, dst, N, K);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_fp8_multi(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                    cudaStream_t st) {
  dispatch_fp8<false>(xq, xs, M, seg, nseg, K, cfg, NormIn{}, st);
}

static int g_rs_pass = -1;  // -1: not read yet
int rs_pass() {
  if (g_rs_pass < 0) {
    const char* e = getenv("DSK_RS_PASS");
    if (!e || !e[0] || !strcmp(e, "3")) g_rs_pass = 3;
    else if (!strcmp(e, "4")) g_rs_pass = 4;
    else die("DSK_RS_PASS=%s: 3 or 4 (the groups a pass of k_gemv_fp8_rs walks at 7 and 8 groups)", e);
  }
  return g_rs_pass;
}
void set_rs_pass(int v) {
  if (v != 3 && v != 4) die("set_rs_pass(%d): 3 or 4", v);
  g_rs_pass = v;
}

void atile_fp8(const uint8_t* xq, const uint8_t* xs, int M, int K, uint8_t* at, uint8_t* sc, bool pdl, cudaStream_t st) {
  if (M < 1 || M > kWideRows || K % 64 || K > kTileMaxK) die("atile_fp8: M=%d K=%d", M, K);
  const int G = (M + kMaxRows - 1) / kMaxRows, P = K / 64;
#if DSK_WIDE_ROWS > 64
  if (G > 4) {
    launch_pdl(k_atile_fp8w, dim3((P * G * 64 + P * 128 + 255) / 256), dim3(256), 0, st, pdl, xq, xs, M, K, G, at, sc);
    return;
  }
#endif
  launch_pdl(k_atile_fp8, dim3((P * G * 64 + P * 64 + 255) / 256), dim3(256), 0, st, pdl, xq, xs, M, K, G, at, sc);
}

// Whether the slice-serial kernel takes this call: its warps (cfg.rs of a block) own tiles of 8 weight rows, the tile scratch
// holds K, and every slice has a step (wk <= K / 64).
static bool rs_usable(const Segs& segs, int K, const GemvCfg& cfg) {
  if (cfg.rs != 4 && cfg.rs != 8 && cfg.rs != 16) return false;
  if (K > kTileMaxK || cfg.wk < 1 || cfg.wk > K / 64) return false;
  for (int i = 0; i < segs.n; ++i)
    if (segs.s[i].N % 8 || reinterpret_cast<uintptr_t>(segs.s[i].S) % 2) return false;  // the scale bytes are read in pairs
  return true;
}

void gemv_fp8_rs(const uint8_t* at, const uint8_t* sc, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg, cudaStream_t st,
                 int ctl) {
  if (M <= kMaxRows || M > kWideRows || nseg < 1 || nseg > kMaxSegs) die("gemv_fp8_rs: unsupported call M=%d nseg=%d", M, nseg);
  Segs segs{};
  segs.n = nseg;
  segs.row0[0] = 0;
  for (int i = 0; i < nseg; ++i) segs.s[i] = seg[i], segs.row0[i + 1] = segs.row0[i] + seg[i].N;
  if (!rs_usable(segs, K, cfg)) die("gemv_fp8_rs: unsupported call K=%d wk=%d rs=%d", K, cfg.wk, cfg.rs);
  const int w = cfg.rs, G = (M + kMaxRows - 1) / kMaxRows;
#if DSK_WIDE_ROWS > 96
  if (G > 6) {
    if (ctl != 0 && (!cfg.tiled || cfg.wk > 16 || (ctl != 1 && ctl != 2))) die("gemv_fp8_rs: control %d needs tiled weights, wk <= 16", ctl);
    return dispatch_rs8(at, sc, M, segs, K, cfg, w, st, ctl);
  }
#endif
  if (ctl == 0) {
    switch (G * 2 + cfg.tiled) {
      case 4: launch_fp8_rs<false, 2, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 5: launch_fp8_rs<true, 2, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 6: launch_fp8_rs<false, 3, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 7: launch_fp8_rs<true, 3, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 8: launch_fp8_rs<false, 4, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 9: launch_fp8_rs<true, 4, 0>(at, sc, M, segs, K, cfg, w, st); break;
#if DSK_WIDE_ROWS > 64
      case 10: launch_fp8_rs<false, 5, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 11: launch_fp8_rs<true, 5, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 12: launch_fp8_rs<false, 6, 0>(at, sc, M, segs, K, cfg, w, st); break;
      case 13: launch_fp8_rs<true, 6, 0>(at, sc, M, segs, K, cfg, w, st); break;
#endif
    }
    return;
  }
  if (!cfg.tiled || cfg.wk > 16 || (ctl != 1 && ctl != 2)) die("gemv_fp8_rs: control %d needs tiled weights, wk <= 16", ctl);
  switch (G * 2 + 10 * (ctl - 1)) {
    case 4: launch_fp8_rs<true, 2, 1>(at, sc, M, segs, K, cfg, w, st); break;
    case 6: launch_fp8_rs<true, 3, 1>(at, sc, M, segs, K, cfg, w, st); break;
    case 8: launch_fp8_rs<true, 4, 1>(at, sc, M, segs, K, cfg, w, st); break;
#if DSK_WIDE_ROWS > 64
    case 10: launch_fp8_rs<true, 5, 1>(at, sc, M, segs, K, cfg, w, st); break;
    case 12: launch_fp8_rs<true, 6, 1>(at, sc, M, segs, K, cfg, w, st); break;
    case 20: launch_fp8_rs<true, 5, 2>(at, sc, M, segs, K, cfg, w, st); break;
    case 22: launch_fp8_rs<true, 6, 2>(at, sc, M, segs, K, cfg, w, st); break;
#endif
    case 14: launch_fp8_rs<true, 2, 2>(at, sc, M, segs, K, cfg, w, st); break;
    case 16: launch_fp8_rs<true, 3, 2>(at, sc, M, segs, K, cfg, w, st); break;
    case 18: launch_fp8_rs<true, 4, 2>(at, sc, M, segs, K, cfg, w, st); break;
  }
}

void gemv_fp8_rows(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                   cudaStream_t st) {
  if (M <= kMaxRows) return gemv_fp8_multi(xq, xs, M, seg, nseg, K, cfg, st);
  if (M > kWideRows || K % 64 || nseg < 1 || nseg > kMaxSegs || cfg.wn * cfg.wk > 16)
    die("gemv_fp8_rows: unsupported call M=%d K=%d nseg=%d", M, K, nseg);
  Segs segs{};
  segs.n = nseg;
  segs.row0[0] = 0;
  for (int i = 0; i < nseg; ++i) segs.s[i] = seg[i], segs.row0[i + 1] = segs.row0[i] + seg[i].N;
  if (cfg.rs && rs_usable(segs, K, cfg)) {  // DSGB10_WIDE_EXACT_RS: the tile, then the slice-serial kernel (the same bits)
    struct Scratch {
      uint8_t *at = nullptr, *sc = nullptr;
    };
    static const Scratch sr = [] {  // the module's tile scratch: one launch pair at a time on a stream, the next tile waits for the kernel
      Scratch r;
      CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&r.at), g_atile));
      CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&r.sc), g_stile));
      return r;
    }();
    atile_fp8(xq, xs, M, K, sr.at, sr.sc, cfg.pdl, st);
    return gemv_fp8_rs(sr.at, sr.sc, M, seg, nseg, K, cfg, st, 0);
  }
#if DSK_WIDE_ROWS > 96
  if (M > kMidWideRows) {  // 7 and 8 groups without the slice-serial kernel: rows 0..95, then the rest, each a call of the 96-row forms
    Fp8Seg hi[kMaxSegs];
    for (int i = 0; i < nseg; ++i) hi[i] = seg[i], hi[i].y = seg[i].y + (size_t)kMidWideRows * seg[i].N;
    GemvCfg c = cfg;
    c.rs = 0;
    gemv_fp8_rows(xq, xs, kMidWideRows, seg, nseg, K, c, st);
    gemv_fp8_rows(xq + (size_t)kMidWideRows * K, xs + (size_t)kMidWideRows * (K / 32), M - kMidWideRows, hi, nseg, K, c, st);
    return;
  }
#endif
  if (cfg.mt != 1 && cfg.mt != 2) die("gemv_fp8_rows: mt=%d (1 or 2)", cfg.mt);
  switch (((M + kMaxRows - 1) / kMaxRows * 2 + cfg.tiled) * 2 + (cfg.mt == 2)) {
    case 8: launch_fp8_rg<false, 2, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 9: launch_fp8_rg<false, 2, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 10: launch_fp8_rg<true, 2, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 11: launch_fp8_rg<true, 2, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 12: launch_fp8_rg<false, 3, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 13: launch_fp8_rg<false, 3, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 14: launch_fp8_rg<true, 3, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 15: launch_fp8_rg<true, 3, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 16: launch_fp8_rg<false, 4, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 17: launch_fp8_rg<false, 4, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 18: launch_fp8_rg<true, 4, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 19: launch_fp8_rg<true, 4, 2>(xq, xs, M, segs, K, cfg, st); break;
#if DSK_WIDE_ROWS > 64
    // 5 and 6 groups: one weight tile of 8 rows a warp (MT 1) whatever cfg.mt says, so that the sums of 5 and 6 groups and the
    // weight steps in flight stay within the kernel's 128 registers (the bits do not depend on MT)
    case 20: case 21: launch_fp8_rg<false, 5, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 22: case 23: launch_fp8_rg<true, 5, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 24: case 25: launch_fp8_rg<false, 6, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 26: case 27: launch_fp8_rg<true, 6, 1>(xq, xs, M, segs, K, cfg, st); break;
#endif
  }
}

void gemv_fp8_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const Fp8Seg* seg, int nseg,
                   int K, GemvCfg cfg, cudaStream_t st, __nv_bfloat16* y_out, uint8_t* q_out, uint8_t* qs_out) {
  dispatch_fp8<true>(nullptr, nullptr, M, seg, nseg, K, cfg, NormIn{x, norm_w, eps, y_out, q_out, qs_out}, st);
}

void gemv_fp8(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
              __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  Fp8Seg seg{W, S, y, N};
  gemv_fp8_multi(xq, xs, M, &seg, 1, K, cfg, st);
}

void gemv_fp8_cc(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
                 __nv_bfloat16* y, cudaStream_t st) {
  if (K % 32 || N % 2) die("gemv_fp8_cc: unsupported shape");
  switch (M) {
    case 1: launch_fp8_cc<1>(xq, xs, W, S, N, K, y, st); break;
    case 2: launch_fp8_cc<2>(xq, xs, W, S, N, K, y, st); break;
    case 4: launch_fp8_cc<4>(xq, xs, W, S, N, K, y, st); break;
    case 6: launch_fp8_cc<6>(xq, xs, W, S, N, K, y, st); break;
    case 8: launch_fp8_cc<8>(xq, xs, W, S, N, K, y, st); break;
    default: die("gemv_fp8_cc: M=%d not instantiated", M);
  }
}

}  // namespace dsk

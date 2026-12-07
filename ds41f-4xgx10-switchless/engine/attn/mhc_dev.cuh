// mHC device code shared with the runner's fused collectives (engine/model/fused.cu): one row's mixes
// from its summed partials, on one warp (hc_finish_kernel's arithmetic, op for op).
#pragma once
#include "attn/attn.h"
#include "attn/attn_common.cuh"

namespace attn {

__device__ __forceinline__ float sigmoidf_ref(float v) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v))); }

// sum4_last and sum4_seq across lanes: lane 8 + 4j + k holds comb[j][k]
__device__ __forceinline__ float row_sum4(float v) {  // (c0 + c2) + (c1 + c3) of the lane's row (commuted)
  float a = __shfl_xor_sync(0xffffffffu, v, 2), b = __shfl_xor_sync(0xffffffffu, v, 1);
  float c = __shfl_xor_sync(0xffffffffu, v, 3);
  return __fadd_rn(__fadd_rn(v, a), __fadd_rn(b, c));
}
__device__ __forceinline__ float col_sum4(float v, int lane) {  // ((c0 + c1) + c2) + c3 of the lane's column
  int k = lane & 3;
  float a0 = __shfl_sync(0xffffffffu, v, 8 + k), a1 = __shfl_sync(0xffffffffu, v, 12 + k);
  float a2 = __shfl_sync(0xffffffffu, v, 16 + k), a3 = __shfl_sync(0xffffffffu, v, 20 + k);
  return __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
}

// What lane i of hc_sinkhorn_warp needs from the sublayer's hc_scale [3] and hc_base [24].
__device__ __forceinline__ float hc_lane_scale(const float* scale, int lane) {
  return scale[lane < 4 ? 0 : lane < 8 ? 1 : 2];
}
__device__ __forceinline__ float hc_lane_base(const float* base, int lane) { return lane < kMix ? base[lane] : 0.f; }

// One row's mixes on one warp; every lane calls it. Lane i < 25 brings the row's summed partial i (24:
// the sum of squares), sc and bs from hc_lane_scale / hc_lane_base. Lane i < 24 gets mix i: pre (lanes
// 0-3), post (4-7) or comb[j][k] (8 + 4j + k), the Sinkhorn on 16 lanes.
__device__ __forceinline__ float hc_sinkhorn_warp(float mv, int lane, float sc, float bs) {
  float rs = rsqrtf(__fadd_rn(__fmul_rn(__shfl_sync(0xffffffffu, mv, 24), 1.0f / kHcDim), kNormEps));
  float a = __fadd_rn(__fmul_rn(__fmul_rn(mv, rs), sc), bs);
  float sg = sigmoidf_ref(a);
  float mx = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  float e = expf(__fsub_rn(a, mx));
  float c = __fadd_rn(__fdiv_rn(e, row_sum4(e)), kHcEps);
  c = __fdiv_rn(c, __fadd_rn(col_sum4(c, lane), kHcEps));
  for (int it = 1; it < 20; ++it) {
    c = __fdiv_rn(c, __fadd_rn(row_sum4(c), kHcEps));
    c = __fdiv_rn(c, __fadd_rn(col_sum4(c, lane), kHcEps));
  }
  return lane < 4 ? __fadd_rn(sg, kHcEps) : lane < 8 ? __fmul_rn(2.0f, sg) : c;
}

constexpr int kHcChunk = 512;  // stream columns per CTA of the partial projection
constexpr int kHcRows = 8;     // rows per CTA

// hc_project_kernel's work for one CTA (blockIdx.x: the chunk, blockIdx.y: the row group), 256 threads: hc_partial's chunks of
// the stream x over columns [k0, k1), not summed (attn.h hc_project). xs: the CTA's shared memory. Shared with the FFN's posting
// kernel (model/fused.cu k_hc_project_post), so both write the same bits.
__device__ __forceinline__ void hc_project_block(float (*xs)[kHcChunk], const uint16_t* x, int rows, const float* fn, int ld,
                                                 int koff, int k0, float* chunks) {
  int chunk = blockIdx.x, r0 = blockIdx.y * kHcRows, nr = min(kHcRows, rows - r0);
  int c0 = k0 + chunk * kHcChunk, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float w[3][16];  // this warp's three rows of fn over the chunk
#pragma unroll
  for (int oo = 0; oo < 3; ++oo)
#pragma unroll
    for (int j = 0; j < 16; ++j) w[oo][j] = fn[(size_t)(warp * 3 + oo) * ld + c0 - koff + lane + 32 * j];
  pdl_wait();
  for (int i = threadIdx.x; i < nr * kHcChunk / 8; i += blockDim.x) {  // 8 columns per load
    int rr = i / (kHcChunk / 8), c = i % (kHcChunk / 8) * 8;
    uint4 u = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + rr) * kHcDim + c0 + c);
    const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      xs[rr][c + 2 * k] = __uint_as_float(wd[k] << 16);
      xs[rr][c + 2 * k + 1] = __uint_as_float(wd[k] & 0xffff0000u);
    }
  }
  __syncthreads();
  float* out = chunks + (size_t)chunk * rows * 25;
#pragma unroll
  for (int oo = 0; oo < 3; ++oo) {
    int o = warp * 3 + oo;
    for (int r = 0; r < nr; ++r) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) acc = __fmaf_rn(xs[r][lane + 32 * j], w[oo][j], acc);
      acc = warp_sum(acc);
      if (lane == 0) out[(size_t)(r0 + r) * 25 + o] = acc;
    }
  }
  if (warp == 0) {
    for (int r = 0; r < nr; ++r) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) acc = __fmaf_rn(xs[r][lane + 32 * j], xs[r][lane + 32 * j], acc);
      acc = warp_sum(acc);
      if (lane == 0) out[(size_t)(r0 + r) * 25 + 24] = acc;
    }
  }
}

}  // namespace attn

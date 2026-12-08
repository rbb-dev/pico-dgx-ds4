// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// One CTA per row (K/8 threads, at most 1024).
__global__ void __launch_bounds__(1024) k_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int D, float eps, __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q,
                                                  uint8_t* __restrict__ s) {
  __shared__ float red[264];
  const size_t row = blockIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y + row * D, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
}

// One warp per row.
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int E, int M,
                              int* __restrict__ idx, float* __restrict__ wts, float route_scale) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (warp >= M) return;
  int id;
  float wv;
  router_row(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp. k0 and kp are the
// setting's wide pair (cfg[3], cfg[4]: oea_dev), read here; with k0 0 every row is router_topk's (the same router_row).
// NARROW (DSGB10_NARROW_MOE): a step of at most 16 rows follows moe_routed's rule instead: the pair cfg[0], cfg[1], from cfg[2] rows on.
template <bool NARROW>
__global__ void __launch_bounds__(1024) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, const int* cfg, const int* sess,
                                                          const int* rows) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  const int k0 = NARROW ? (M >= cfg[2] ? cfg[0] : 0) : cfg[3], kp = cfg[NARROW ? 1 : 4];
  if (k0 <= 0) {  // the re-route off: router_topk's selection, row by row
    for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
      int id;
      float w;
      router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
    return;
  }
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    if (lane < k0) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    if (multi) router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, k0, kp, id, w);
    else router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);  // exact: one session's rows: router_topk's
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
}

}  // namespace

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                     cudaStream_t st, const int* sess, const int* rows, bool narrow) {
  if (E > 512) die("router_topk_oea: E=%d", E);  // k0 and kp are checked where the setting is made (oea_init)
  if (narrow) {  // a warp a row: the one block leaves more of its SM to the up kernel that waits for it
    if (M < 1 || M > kMaxRows) die("router_topk_oea: M=%d of a narrow step", M);
    launch_pdl(k_router_topk_oea<true>, dim3(1), dim3(32 * M), 0, st, true, logits, bias, E, M, idx, wts, route_scale, oea_dev(),
               sess, rows);
    return;
  }
  launch_pdl(k_router_topk_oea<false>, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts, route_scale, oea_dev(), sess,
             rows);
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st) {
  if (E > 512) die("router_topk: E=%d", E);
  launch_pdl(k_router_topk, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale);
}

}  // namespace dsk

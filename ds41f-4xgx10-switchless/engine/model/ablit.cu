// Runtime abliteration (ablit.h): v1 (shared Q) and v2 (optional per-layer Q + per-row R), multi-slot.
#include "model/ablit.h"

#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "common/check.h"
#include "kernels/common.cuh"

namespace model {
namespace ablit {

namespace {

constexpr int kDimA = 5120, kInterA = 2304, kInterR = 576, kThreads = 256;
constexpr char kMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'A', 'B'};

[[noreturn]] void bad_file(const char* what, const std::string& path) {
  std::fprintf(stderr, "ablit: %s: %s\n", path.c_str(), what);
  std::exit(1);
}

__device__ __forceinline__ int row_slot(const ops::StepIn* in, int r) {
  const int k = min(max(in->sess[r], 0), ops::kMaxSess - 1);
  const float v = in->samp[k].ablit;
  return v >= 0.5f ? (int)(v + 0.5f) : 0;
}

__device__ __forceinline__ float e4m3(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return float(v);
}

// The block's sums of a and b, in every thread.
__device__ __forceinline__ void block_sum2(float& a, float& b) {
  __shared__ float sa[kThreads / 32], sb[kThreads / 32];
  for (int o = 16; o > 0; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
  }
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) sa[w] = a, sb[w] = b;
  __syncthreads();
  a = 0.f, b = 0.f;
  for (int i = 0; i < kThreads / 32; ++i) a += sa[i], b += sb[i];
  __syncthreads();
}

struct RowsArg {
  const float* Q[kMaxSlots];
  const float* R[kMaxSlots];
  float s[kMaxSlots];
  int n;
};

struct ShexpArg {
  const float* G[kMaxSlots];
  const float* Q[kMaxSlots];
  float s[kMaxSlots];
  int n;
};

// y[r] = R_v * (y[r] - s_v Q_v (Q_v^T y[r])) over the first 5120 elements of row r (a block a row).
// in: step input carrying each session's 1-based slot index (0 = stock untouched); nullptr: slot_all for every row.
template <class T>
__global__ void k_rows(T* y, int ld, RowsArg a, const ops::StepIn* in, int slot_all) {
  const int r = blockIdx.x;
  const int slot = in ? row_slot(in, r) : slot_all;
  if (slot < 1 || slot > a.n) return;
  const float* Q = nullptr;
  const float* R = nullptr;
  float s = 0.f;
  switch (slot) {
    case 1: Q = a.Q[0], R = a.R[0], s = a.s[0]; break;
    case 2: Q = a.Q[1], R = a.R[1], s = a.s[1]; break;
    case 3: Q = a.Q[2], R = a.R[2], s = a.s[2]; break;
    case 4: Q = a.Q[3], R = a.R[3], s = a.s[3]; break;
    default: return;
  }
  if (s == 0.f || !Q) return;
  T* row = y + (size_t)r * ld;
  float d0 = 0.f, d1 = 0.f;
  for (int i = threadIdx.x; i < kDimA; i += kThreads) {
    const float v = (float)row[i];
    d0 = fmaf(Q[2 * i], v, d0);
    d1 = fmaf(Q[2 * i + 1], v, d1);
  }
  block_sum2(d0, d1);
  for (int i = threadIdx.x; i < kDimA; i += kThreads) {
    const float v = (float)row[i];
    float out = v - s * fmaf(Q[2 * i], d0, Q[2 * i + 1] * d1);
    if (R) out *= R[i];
    row[i] = (T)out;
  }
}

// G^T h of one row: h the shared expert's e4m3 activations with their ue8m0 scale per 32, G [576][2]
__device__ __forceinline__ void dots_g(const uint8_t* hq, const uint8_t* hs, const float* __restrict__ G, float& c0,
                                       float& c1) {
  c0 = 0.f, c1 = 0.f;
  for (int j = threadIdx.x; j < kInterR; j += kThreads) {
    const float h = e4m3(hq[j]) * dsk::ue8m0_to_f32(hs[j / 32]);
    c0 = fmaf(G[2 * j], h, c0);
    c1 = fmaf(G[2 * j + 1], h, c1);
  }
  block_sum2(c0, c1);
}

__global__ void k_shexp(float* y, int ld, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row,
                        ShexpArg a, const ops::StepIn* in) {
  const int r = blockIdx.x;
  const int slot = row_slot(in, r);
  if (slot < 1 || slot > a.n) return;
  const float* G = nullptr;
  const float* Q = nullptr;
  float s = 0.f;
  switch (slot) {
    case 1: G = a.G[0], Q = a.Q[0], s = a.s[0]; break;
    case 2: G = a.G[1], Q = a.Q[1], s = a.s[1]; break;
    case 3: G = a.G[2], Q = a.Q[2], s = a.s[2]; break;
    case 4: G = a.G[3], Q = a.Q[3], s = a.s[3]; break;
    default: return;
  }
  if (s == 0.f || !G || !Q) return;
  float c0, c1;
  dots_g(hq + (size_t)r * hq_row, hs + (size_t)r * hs_row, G, c0, c1);
  float* row = y + (size_t)r * ld;
  for (int i = threadIdx.x; i < kDimA; i += kThreads) row[i] -= s * fmaf(Q[2 * i], c0, Q[2 * i + 1] * c1);
}

__global__ void k_shexp_dots(float* c, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row,
                             const float* __restrict__ G) {
  const int r = blockIdx.x;
  float c0, c1;
  dots_g(hq + (size_t)r * hq_row, hs + (size_t)r * hs_row, G, c0, c1);
  if (threadIdx.x == 0) c[2 * r] = c0, c[2 * r + 1] = c1;
}

// rows [r0, r0 + n) of the chunk: c = the four ranks' dot products added in rank order (every rank adds the same
// numbers in the same order, so a row's edit is the same whichever rank holds the row)
__global__ void k_shexp_apply(__nv_bfloat16* y, int ld, const float* c_all, int Mp, int r0, const float* __restrict__ Q,
                              float s) {
  const int i = blockIdx.x, r = r0 + i;
  float c0 = 0.f, c1 = 0.f;
  for (int k = 0; k < 4; ++k) c0 += c_all[((size_t)k * Mp + r) * 2], c1 += c_all[((size_t)k * Mp + r) * 2 + 1];
  __nv_bfloat16* row = y + (size_t)i * ld;
  for (int j = threadIdx.x; j < kDimA; j += kThreads) {
    const float v = __bfloat162float(row[j]);
    row[j] = __float2bfloat16_rn(v - s * fmaf(Q[2 * j], c0, Q[2 * j + 1] * c1));
  }
}

}  // namespace

int load(Pack& p, const std::string& path, int rank) {
  if (p.n_slots >= kMaxSlots) bad_file("too many --ablit slots (max 4)", path);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) bad_file("cannot open", path);
  uint8_t head[64];
  if (std::fread(head, 1, 64, f) != 64 || std::memcmp(head, kMagic, 8)) bad_file("not an ablit file (magic)", path);
  uint32_t h[6];
  std::memcpy(h, head + 8, sizeof h);
  const uint32_t version = h[0], layers = h[1], dim = h[2], inter = h[3], k = h[4], flags = h[5];
  if ((version != 1 && version != 2) || layers != (uint32_t)kLayers || dim != (uint32_t)kDimA ||
      inter != (uint32_t)kInterA || k < 1 || k > (uint32_t)kK)
    bad_file("unsupported version or shape", path);
  if (version == 1 && flags != 0) bad_file("v1 file with non-zero flags", path);
  if (version == 2 && (flags & ~(kFlagPerLayerQ | kFlagRowScale | kFlagFfnAll)) != 0) bad_file("unsupported v2 flags", path);
  const bool per_layer_q = version == 2 && (flags & kFlagPerLayerQ) != 0;
  const bool has_row_scale = version == 2 && (flags & kFlagRowScale) != 0;
  const bool ffn_all = version == 2 && (flags & kFlagFfnAll) != 0;

  const size_t q_layers = per_layer_q ? (size_t)layers : 1u;
  std::vector<float> q(q_layers * dim * k), sc((size_t)layers * 2);
  std::vector<float> g(ffn_all ? 0u : (size_t)layers * inter * k);
  std::vector<float> rscale(has_row_scale ? (size_t)layers * dim : 0u);
  if (std::fread(q.data(), 4, q.size(), f) != q.size() || std::fread(sc.data(), 4, sc.size(), f) != sc.size() ||
      (!ffn_all && std::fread(g.data(), 4, g.size(), f) != g.size()) ||
      (has_row_scale && std::fread(rscale.data(), 4, rscale.size(), f) != rscale.size()))
    bad_file("short file", path);
  if (std::fgetc(f) != EOF) bad_file("trailing bytes", path);
  std::fclose(f);

  Slot& sl = p.slots[p.n_slots];
  sl.ffn_all = ffn_all;
  std::vector<float> q2((size_t)kDimA * kK, 0.f);
  if (!per_layer_q) {
    for (int i = 0; i < kDimA; ++i)
      for (uint32_t c = 0; c < k; ++c) q2[(size_t)i * kK + c] = q[(size_t)i * k + c];
    float* q_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&q_dev, q2.size() * 4));
    CUDA_CHECK(cudaMemcpy(q_dev, q2.data(), q2.size() * 4, cudaMemcpyHostToDevice));
    for (int L = 0; L < kLayers; ++L) sl.Q[L] = q_dev;
  }
  std::vector<float> gr((size_t)kInterR * kK);
  for (int L = 0; L < kLayers; ++L) {
    sl.s[L][0] = sc[(size_t)L * 2], sl.s[L][1] = sc[(size_t)L * 2 + 1];
    if (per_layer_q && (sl.s[L][0] != 0.f || sl.s[L][1] != 0.f)) {
      std::fill(q2.begin(), q2.end(), 0.f);
      const size_t base = (size_t)L * dim * k;
      for (int i = 0; i < kDimA; ++i)
        for (uint32_t c = 0; c < k; ++c) q2[(size_t)i * kK + c] = q[base + (size_t)i * k + c];
      CUDA_CHECK(cudaMalloc(&sl.Q[L], q2.size() * 4));
      CUDA_CHECK(cudaMemcpy(sl.Q[L], q2.data(), q2.size() * 4, cudaMemcpyHostToDevice));
    }
    if (has_row_scale && sl.s[L][0] != 0.f) {
      CUDA_CHECK(cudaMalloc(&sl.R[L], (size_t)kDimA * 4));
      CUDA_CHECK(cudaMemcpy(sl.R[L], rscale.data() + (size_t)L * dim, (size_t)kDimA * 4, cudaMemcpyHostToDevice));
    }
    if (!ffn_all && sl.s[L][1] != 0.f) {
      std::fill(gr.begin(), gr.end(), 0.f);
      for (int j = 0; j < kInterR; ++j)  // rank r holds intermediate units [576 r, 576 r + 576) (weights/plan.cpp)
        for (uint32_t c = 0; c < k; ++c) gr[(size_t)j * kK + c] = g[((size_t)L * inter + (size_t)rank * kInterR + j) * k + c];
      CUDA_CHECK(cudaMalloc(&sl.G[L], gr.size() * 4));
      CUDA_CHECK(cudaMemcpy(sl.G[L], gr.data(), gr.size() * 4, cudaMemcpyHostToDevice));
    }
  }
  p.n_slots++;
  p.on = true;
  return p.n_slots;
}

void reserve(Pack& p, int M) {
  const int Mp = (M + 1) & ~1;
  if (Mp <= p.c_rows) return;
  if (p.c_part) CUDA_CHECK(cudaFree(p.c_part));
  if (p.c_all) CUDA_CHECK(cudaFree(p.c_all));
  CUDA_CHECK(cudaMalloc(&p.c_part, (size_t)Mp * kK * 4));
  CUDA_CHECK(cudaMalloc(&p.c_all, (size_t)4 * Mp * kK * 4));
  CUDA_CHECK(cudaMemset(p.c_part, 0, (size_t)Mp * kK * 4));
  p.c_rows = Mp;
}

void rows_bf16(uint16_t* y, int R, int ld, const Pack& p, int L, const ops::StepIn* in, cudaStream_t st) {
  if (!p.on || !p.any_wo_b(L) || R <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) a.Q[i] = p.slots[i].Q[L], a.R[i] = p.slots[i].R[L], a.s[i] = p.slots[i].s[L][0];
  k_rows<__nv_bfloat16><<<R, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, a, in, 0);
  CUDA_CHECK(cudaGetLastError());
}

void shexp(float* y, int R, int ld, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row, const Pack& p,
           int L, const ops::StepIn* in, cudaStream_t st) {
  if (!p.on || !p.any_shexp(L) || R <= 0) return;
  ShexpArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) {
    a.G[i] = p.slots[i].ffn_all ? nullptr : p.slots[i].G[L];
    a.Q[i] = p.slots[i].Q[L];
    a.s[i] = p.slots[i].ffn_all ? 0.f : p.slots[i].s[L][1];
  }
  k_shexp<<<R, kThreads, 0, st>>>(y, ld, hq, hq_row, hs, hs_row, a, in);
  CUDA_CHECK(cudaGetLastError());
}

void ffn_rows_f32(float* y, int R, int ld, const Pack& p, int L, const ops::StepIn* in, cudaStream_t st) {
  if (!p.on || !p.any_ffn_all(L) || R <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) {
    a.Q[i] = p.slots[i].Q[L];
    a.R[i] = nullptr;
    a.s[i] = p.slots[i].ffn_all ? p.slots[i].s[L][1] : 0.f;
  }
  k_rows<float><<<R, kThreads, 0, st>>>(y, ld, a, in, 0);
  CUDA_CHECK(cudaGetLastError());
}

void rows_bf16_lam(uint16_t* y, int n, int ld, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.on || slot < 1 || slot > p.n_slots || p.slots[slot - 1].s[L][0] == 0.f || n <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) a.Q[i] = p.slots[i].Q[L], a.R[i] = p.slots[i].R[L], a.s[i] = p.slots[i].s[L][0];
  k_rows<__nv_bfloat16><<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, a, nullptr, slot);
  CUDA_CHECK(cudaGetLastError());
}

void ffn_rows_bf16_lam(uint16_t* y, int n, int ld, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.on || !p.slot_ffn_all(slot, L) || n <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) {
    a.Q[i] = p.slots[i].Q[L];
    a.R[i] = nullptr;
    a.s[i] = p.slots[i].ffn_all ? p.slots[i].s[L][1] : 0.f;
  }
  k_rows<__nv_bfloat16><<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, a, nullptr, slot);
  CUDA_CHECK(cudaGetLastError());
}

void shexp_dots(const Pack& p, int L, int M, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row,
                cudaStream_t st, int slot) {
  if (M <= 0 || slot < 1 || slot > p.n_slots || !p.slots[slot - 1].G[L]) return;
  k_shexp_dots<<<M, kThreads, 0, st>>>(p.c_part, hq, hq_row, hs, hs_row, p.slots[slot - 1].G[L]);
  CUDA_CHECK(cudaGetLastError());
}

void shexp_apply_bf16(uint16_t* y, int n, int ld, int r0, int M, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (n <= 0 || slot < 1 || slot > p.n_slots) return;
  const Slot& sl = p.slots[slot - 1];
  if (sl.s[L][1] == 0.f || !sl.Q[L]) return;
  const int Mp = (M + 1) & ~1;
  k_shexp_apply<<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, p.c_all, Mp, r0, sl.Q[L], sl.s[L][1]);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ablit
}  // namespace model

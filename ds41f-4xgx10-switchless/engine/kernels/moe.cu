// MoE of one decode / verify step, per rank at TP=4: the routed MXFP4 experts (576-row slices of
// w1/w3, 576-column slices of w2) and the FP8 shared expert, for M <= 16 rows (from 9 rows the _r16
// kernels: the MMAs' upper half carries rows 8..15, the union holds up to 96 experts).
//
// Two kernels. moe_up: for every expert in the union of the rows' picks (each read once), w1 and w3
// in one task per 32 intermediate rows, then SwiGLU (up clamped to +-10, gate to <= 10), the routing
// weight, bf16, and the per-32 activation quantisation w2's Linear would do. moe_down: per 16 output
// rows, w2 of every expert in the union, each output rounded to bf16, summed in fp32 in expert-id
// order for the rows that picked it, then the shared expert's output added: the reference's order.
//
// Both compute the union themselves from the router's output, so moe_down can stream its weights
// while moe_up finishes (PDL), and moe_up's shared-expert tasks start before the router is done.
// moe_routed: both also run the router's selection themselves, from the gate's logits.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace dsk {

namespace {

constexpr int kDim = 5120, kInter = 576;  // per rank
constexpr int kJB = kInter / 32;          // 18 blocks of 32 intermediate rows
constexpr int kKB1 = kDim / 32, kKB2 = kInter / 32;
constexpr int kP1 = kDim / 64, kP2 = kInter / 64;  // steps of two k-blocks: 80 (w1/w3), 9 (w2)
constexpr size_t kW13 = (size_t)kInter * kDim / 2, kS13 = (size_t)kInter * kKB1;  // bytes per expert
constexpr size_t kW2 = (size_t)kDim * kInter / 2, kS2 = (size_t)kDim * kKB2;
constexpr int kT13 = kInter / 16, kT2 = kDim / 16;  // 16-row tiles a matrix: 36 (w1/w3), 320 (w2)
constexpr int kB13 = code_block_words(kP1), kB2 = code_block_words(kP2);  // scale_code's words a tile: 84, 12
constexpr int kMaskWords = 16;      // expert-id bitmap: up to 512 experts
// workspace of a call with row budget RB (8 up to 8 rows, 16 above): hq [RB * kTopK + 1][RB][kInter] (the
// union's slots, then the shared expert's), hs [..][..][kJB]; moe_up's task counters after the larger one
constexpr size_t kCtrOff = (size_t)(kMaxUnion + 1) * kMaxRows * (kInter + kJB);

struct Params {
  const uint8_t *xq, *xs;
  const int* idx;
  const float* wts;
  int M;
  MoeWeights w;
  uint8_t *hq, *hs;  // [RB * kTopK + 1][RB][kInter], [..][..][kJB]
  float* y;
  // moe_routed: select from logits [M][E] (fp32) + bias instead of reading idx/wts; moe_up's CTA 0
  // writes the selection to idx_out/wts_out when given
  const float *logits, *bias;
  int E;
  float route_scale;
  int* idx_out;
  float* wts_out;
  // moe_up's task queue in the workspace: [0] tasks claimed past the first wave, [1] CTAs done; both
  // zero between launches (the last CTA out resets them). Null: CTA b takes tasks b, b + grid, ...
  int* ctr;
  // night T3 (EXPERIMENT): batch-aware re-routing (common.cuh router_row_oea) for calls of at least min_rows rows: the
  // setting {k0, kp, min_rows, ..} in device memory (oea_dev), read when the kernel runs; null or k0 0: off
  const int* oea_cfg = nullptr;
  // exact: the step's row -> session table and row count (device memory, read when the kernel runs); given, the
  // re-routing applies only to a call whose rows are of two or more sessions (rows [oea_row0, ..) of the step)
  const int* oea_sess = nullptr;
  const int* oea_rows = nullptr;
  int oea_row0 = 0;
  // moe_rows' up kernel: which tasks this launch runs, 1 the routed experts', 2 the shared expert's (3 both)
  int part = 3;
};

// The sorted union of the experts picked by M <= RB rows, with each row's routing weight.
template <int RB>
struct Union {
  int n;
  int id[RB * kTopK];
  uint32_t rows[RB * kTopK];  // bit m: row m picked it
  float rw[RB * kTopK][RB];
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  int sel_id[RB * kTopK];  // moe_routed: the rows' picks
  float sel_w[RB * kTopK];
  uint32_t cmask[kMaskWords];  // night T3: the batch's core experts (every row's top oea_k0)
};

// All threads of the CTA (>= 64, >= RB * kTopK). Reads idx/wts (or the logits) through L2: they come
// from an earlier kernel.
template <int RB>
__device__ void build_union(Union<RB>& U, const Params& a, int M) {
  const int tid = threadIdx.x, ne = M * kTopK;
  if (tid < kMaskWords) U.mask[tid] = 0;
  if (tid < RB * kTopK) U.rows[tid] = 0;
  const int oea_k0 = a.oea_cfg ? a.oea_cfg[0] : 0, oea_kp = a.oea_cfg ? a.oea_cfg[1] : 0;
  bool oea = a.logits && oea_k0 > 0 && M >= a.oea_cfg[2];  // uniform over the CTA
  if (oea && a.oea_sess) {  // exact: one session's rows are never re-routed (its text must not depend on its step's width)
    const int n = min(max(*a.oea_rows - a.oea_row0, 1), M);
    oea = a.oea_sess[a.oea_row0 + n - 1] != a.oea_sess[a.oea_row0];
  }
  if (oea) {
    if (tid < kMaskWords) U.cmask[tid] = 0;
    __syncthreads();
    for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
      int id;
      float w;
      router_row(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, id, w);
      if ((tid & 31) < oea_k0) atomicOr(&U.cmask[id >> 5], 1u << (id & 31));
    }
    __syncthreads();
  }
  if (a.logits)
    for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
      int id;
      float w;
      if (oea) router_row_oea(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, U.cmask, oea_k0, oea_kp, id, w);
      else router_row(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, id, w);
      if ((tid & 31) < kTopK) U.sel_id[r * kTopK + (tid & 31)] = id, U.sel_w[r * kTopK + (tid & 31)] = w;
    }
  __syncthreads();
  int id = 0;
  float w = 0.f;
  if (tid < ne) {
    if (a.logits) {
      id = U.sel_id[tid], w = U.sel_w[tid];
    } else {
      id = __ldcg(a.idx + tid);
      w = __ldcg(a.wts + tid);
    }
    atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  if (tid < ne) {
    int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    int m = tid / kTopK;
    U.id[r] = id;
    U.rw[r][m] = w;
    atomicOr(&U.rows[r], 1u << m);
  }
  __syncthreads();
}

// One m16n8k32 step on a packed e2m1 word of a tiled FP4 row: word = 8 values (k = 8t..8t+7 of a
// block), A = the matching 8 activation bytes. The k order inside the block is permuted the same
// way for A and B, which the per-block scales make invisible.
// A word of eight e2m1 weights expanded at once (e2m1x8_split: the same two registers as e2m1x4_expand of its halves, every word
// checked by test_kernels upx): six instructions where the halves took twelve.
__device__ __forceinline__ void mma4(float c[4], uint2 a, uint32_t word, uint32_t sfa, uint32_t sfb) {
  uint32_t lo, hi;
  e2m1x8_split(word, lo, hi);
  mma_e4m3_e2m1(c, a.x, 0u, a.y, 0u, lo, hi, sfa, sfb);
}

// tile_fp8 layout (8-row tiles, 64-byte steps): trade halves with lane t^2, two MMAs (blocks 2p, 2p+1).
__device__ __forceinline__ void mma8(float c[4], const uint2 (&a)[2], const uint32_t (&sfa)[2], uint4 w, uint32_t sc,
                                     bool lo) {
  uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  mma_e4m3_e4m3(c, a[0].x, 0u, a[0].y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa[0], sc & 0xFFu);
  mma_e4m3_e4m3(c, a[1].x, 0u, a[1].y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa[1], (sc >> 8) & 0xFFu);
}

// Two e2m1 values (one byte, low nibble first) -> fp32.
__device__ __forceinline__ float2 e2m1x2_to_f2(uint32_t byte) {
  uint32_t h2;
  asm("{ .reg .b8 b, z;\n mov.b16 {b, z}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(h2) : "h"((uint16_t)byte));
  return __half22float2(*reinterpret_cast<__half2*>(&h2));
}
__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t v16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<__half2*>(&h));
}

// Activation fragments of step p (blocks 2p, 2p+1) for this lane's row; zero rows past M.
__device__ __forceinline__ void act_frag(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                         int p, bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = (odd || !live) ? 127u : __ldg(srow + 2 * p + h);
  }
}

// 9..16 rows: rows g (a, the MMA's lower half) and g + 8 (a2, its upper half); the scale row srowm is the
// one this lane gives the MMA (row g + 8's for odd lanes), slive whether that row is live.
__device__ __forceinline__ void act_frag2(uint2 (&a)[2], uint2 (&a2)[2], uint32_t (&sfa)[2], const uint8_t* arow,
                                          const uint8_t* arow2, const uint8_t* srowm, int p, bool live, bool live2,
                                          bool slive) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    a2[h] = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = slive ? __ldg(srowm + 2 * p + h) : 127u;
  }
}
// act_frag2 with the step's two scale bytes read as one 16-bit word (srowm + 2p is even: kKB1 and 2p are) in place of two
// byte loads: sfa[0] = sfa[1] = that word (byte 0: block 2p's scale, byte 1: 2p + 1's; 127 in both for a dead row), the
// MMA's byte selector picking each block's byte.
__device__ __forceinline__ void act_frag2w(uint2 (&a)[2], uint2 (&a2)[2], uint32_t (&sfa)[2], const uint8_t* arow,
                                           const uint8_t* arow2, const uint8_t* srowm, int p, bool live, bool live2,
                                           bool slive) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    a2[h] = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32)) : make_uint2(0, 0);
  }
  const uint32_t sw = slive ? (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srowm + 2 * p)) : 0x7F7Fu;
  sfa[0] = sfa[1] = sw;
}
__device__ __forceinline__ void mma4h(float c[4], uint2 a, uint2 a2, uint32_t word, uint32_t sfa, uint32_t sfb) {
  uint32_t lo, hi;
  e2m1x8_split(word, lo, hi);
  mma_e4m3_e2m1(c, a.x, a2.x, a.y, a2.y, lo, hi, sfa, sfb);
}
// mma4h with the scale words handed whole: byte ba of the activations' sfa, byte bb of the weights' sfb (the MMA's byte selectors)
__device__ __forceinline__ void mma4hs(float c[4], uint2 a, uint2 a2, uint32_t word, uint32_t sfa, uint16_t ba, uint32_t sfb,
                                       uint16_t bb) {
  uint32_t lo, hi;
  e2m1x8_split(word, lo, hi);
  mma_e4m3_e2m1_sel(c, a.x, a2.x, a.y, a2.y, lo, hi, sfa, ba, sfb, bb);
}
// One step of a 16-row unit (k_moe_up_r16): the activations of rows g and g + 8 (act16), then the four MMAs on the weight word w and
// its scale word sc (mma16; c0: the tile's first 8 columns, c1: the other 8). SEL false: a scale byte a load and each weight scale
// byte shifted and masked out; true (DSK_SEL16=1): the step's two activation scale bytes in one 16-bit load (act_frag2w) and the
// scale words handed whole to the MMAs' byte selectors (mma4hs). The same operands, the same MMAs: the same bits.
template <bool SEL>
__device__ __forceinline__ void act16(uint2 (&a)[2], uint2 (&a2)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* arow2,
                                      const uint8_t* srowm, int p, bool live, bool live2, bool slive) {
  if constexpr (SEL) act_frag2w(a, a2, sfa, arow, arow2, srowm, p, live, live2, slive);
  else act_frag2(a, a2, sfa, arow, arow2, srowm, p, live, live2, slive);
}
template <bool SEL>
__device__ __forceinline__ void mma16(float c0[4], float c1[4], const uint2 (&av)[2], const uint2 (&av2)[2], const uint32_t (&sfa)[2],
                                      uint4 w, uint32_t sc) {
  if constexpr (SEL) {
    mma4hs(c0, av[0], av2[0], w.x, sfa[0], 0, sc, 0);
    mma4hs(c0, av[1], av2[1], w.y, sfa[1], 1, sc, 1);
    mma4hs(c1, av[0], av2[0], w.z, sfa[0], 0, sc, 2);
    mma4hs(c1, av[1], av2[1], w.w, sfa[1], 1, sc, 3);
  } else {
    mma4h(c0, av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
    mma4h(c0, av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
    mma4h(c1, av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
    mma4h(c1, av[1], av2[1], w.w, sfa[1], sc >> 24);
  }
}
// mma4 with the scale words handed whole (the MMA's byte selectors pick each byte: no shift and mask before it), and the
// activation's two scale bytes of a step in one 16-bit load (act_frag_w): k_moe_down's form of k_moe_up_rg's form 3 (in k_moe_up
// it costs two more spilled pointers under the 512-thread block's 128 registers, so k_moe_up keeps mma4).
__device__ __forceinline__ void mma4s(float c[4], uint2 a, uint32_t word, uint32_t sfa, uint16_t ba, uint32_t sfb, uint16_t bb) {
  uint32_t lo, hi;
  e2m1x8_split(word, lo, hi);
  mma_e4m3_e2m1_sel(c, a.x, 0u, a.y, 0u, lo, hi, sfa, ba, sfb, bb);
}
// act_frag with the step's two scale bytes as one 16-bit word (srow + 2p is even: kKB1 and kJB are): sfa[0] = sfa[1] = that word,
// 127 in both bytes for an odd lane or a dead row, as act_frag gives each.
__device__ __forceinline__ void act_frag_w(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow, int p,
                                           bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
  const uint32_t w = (odd || !live) ? 0x7F7Fu : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow + 2 * p));
  sfa[0] = sfa[1] = w;
}
__device__ __forceinline__ void mma8h(float c[4], const uint2 (&a)[2], const uint2 (&a2)[2], const uint32_t (&sfa)[2],
                                      uint4 w, uint32_t sc, bool lo) {
  uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  mma_e4m3_e4m3(c, a[0].x, a2[0].x, a[0].y, a2[0].y, lo ? w.x : r0, lo ? w.y : r1, sfa[0], sc & 0xFFu);
  mma_e4m3_e4m3(c, a[1].x, a2[1].x, a[1].y, a2[1].y, lo ? r0 : w.z, lo ? r1 : w.w, sfa[1], (sc >> 8) & 0xFFu);
}

// The 1-bit scale code (dsk.h, ScaleCode; made by scale_code below), read by the decode kernels' CS builds.
// moe_up: a warp's raw flags of steps p0 .. p0 + 31 (bit 0: step p0) from its tile's code block blk.
__device__ __forceinline__ uint32_t code_flags_up(const uint32_t* blk, int p0) {
  const uint4 f = __ldg(reinterpret_cast<const uint4*>(blk + kP1));
  const int f0 = p0 >> 5;
  return __funnelshift_r(f0 == 0 ? f.x : f0 == 1 ? f.y : f.z, f0 == 0 ? f.y : f0 == 1 ? f.z : f.w, p0 & 31);
}
// moe_down, a routed unit's scale loads beside its weights: x its code words (lane p: step p's; lanes past
// 8: step 8's), and with raw flags f, y: raw group lane / 8 of the unit's (its lowest flags dropped), word
// lane % 8, from sr, the tile's raw scales.
__device__ __forceinline__ void code_load_down(const uint32_t* blk, const uint8_t* sr, uint32_t f, int lane,
                                               uint32_t& x, uint32_t& y) {
  x = ldg_stream32(blk + min(lane, kP2 - 1));
  if (f) {
    const int r = lane >> 3;
    if (r > 0) f &= f - 1;
    if (r > 1) f &= f - 1;
    if (r > 2) f &= f - 1;
    if (f) y = ldg_stream32(sr + (__ffs(f) - 1) * 32 + (lane & 7) * 4);
  }
}
// moe_down: step(p, scale word) over a routed unit's 9 steps, each word rebuilt from its code word or,
// flagged in fi, its raw group: from y (the unit's first four) or loaded from sr (beyond). fi is
// warp-uniform: most units take the first branch.
template <class F>
__device__ __forceinline__ void code_steps_down(uint32_t fi, uint32_t x, uint32_t y, int g, uint32_t base4,
                                                const uint8_t* sr, F&& step) {
  if (fi == 0) {
#pragma unroll
    for (int p = 0; p < kP2; ++p) step(p, ((__shfl_sync(~0u, x, p) >> g) & 0x01010101u) + base4);
  } else {
#pragma unroll
    for (int p = 0; p < kP2; ++p) {
      const int r = __popc(fi & ((1u << p) - 1u));  // the unit's raw group r, if flagged
      const uint32_t cx = __shfl_sync(~0u, x, p), cy = __shfl_sync(~0u, y, (r & 3) * 8 + g);
      uint32_t sc = ((cx >> g) & 0x01010101u) + base4;
      if (fi >> p & 1u) sc = r < 4 ? cy : __ldg(reinterpret_cast<const uint32_t*>(sr + p * 32 + g * 4));
      step(p, sc);
    }
  }
}
// code_steps_down with every raw group of the unit already in registers (k_moe_down_ra's F3): y its first four (group lane / 8, word
// lane % 8), z the next four, v the ninth (word lane % 8), all loaded before the unit's first MMA. No load inside the MMA sequence; the
// same word reaches the same step's MMAs as in code_steps_down (the unit's raw group r is step p's when p is its r-th flagged step).
template <class F>
__device__ __forceinline__ void code_steps_down_r(uint32_t fi, uint32_t x, uint32_t y, uint32_t z, uint32_t v, int g, uint32_t base4,
                                                  F&& step) {
  if (fi == 0) {
#pragma unroll
    for (int p = 0; p < kP2; ++p) step(p, ((__shfl_sync(~0u, x, p) >> g) & 0x01010101u) + base4);
  } else {
#pragma unroll
    for (int p = 0; p < kP2; ++p) {
      const int r = __popc(fi & ((1u << p) - 1u));  // the unit's raw group r, if flagged (r <= p: steps below 4 read y, below 8 y or z)
      const uint32_t src = (p < 4 || r < 4) ? y : (p < 8 || r < 8) ? z : v;
      const uint32_t cx = __shfl_sync(~0u, x, p), cy = __shfl_sync(~0u, src, (r & 3) * 8 + g);
      uint32_t sc = ((cx >> g) & 0x01010101u) + base4;
      if (fi >> p & 1u) sc = cy;
      step(p, sc);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// moe_up. Task = (expert, 32 intermediate rows): 4 tiles of 16 rows (w1 2jb, 2jb+1, w3 2jb, 2jb+1),
// all of K. Warps: WN = 4/NT along the tiles, WK along K; the partials meet in shared memory.
// Tasks 0..17 are the shared expert's (FP8, tile_fp8 layout), then 18 per routed expert. A
// persistent grid walks the tasks in a fixed order. CC: the routed experts' dot products on CUDA
// cores (fp32 FMAs) instead of tensor cores, for comparison. CS: the routed scales from their 1-bit
// code (a.w.c1, c3). Up to 8 rows.
template <int NT, int WK, int KU, bool CC, bool CS = false>
__global__ void __launch_bounds__(32 * (4 / NT) * WK) k_moe_up(Params a) {
  static_assert(!CS || (!CC && kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;  // up to 8 rows (k_moe_up_r16 below)
  constexpr int WN = 4 / NT, KH = KU / 2 > 0 ? KU / 2 : 1;
  __shared__ Union<kLowRows> U;
  __shared__ float red[WK][kMaxRows][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const uint8_t* arow4 = a.xq + (size_t)(live ? g : 0) * kDim + 8 * t;
  const uint8_t* arow8 = a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* srowa = a.xs + (size_t)(live ? g : 0) * kKB1;

  // shared expert (FP8): this warp's tiles of task jb
  uint4 c8a[KH][NT][2], c8b[KH][NT][2];
  uint32_t s8a[KH][NT], s8b[KH][NT];
  const uint8_t* w8[NT][2];
  const uint8_t* sr8[NT];
  auto setup8 = [&](int jb) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
      const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
      w8[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
      w8[i][1] = w8[i][0] + 8 * kDim;
      sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
    }
  };
  auto load8 = [&](uint4 (&b)[KH][NT][2], uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          b[u][i][0] = ldg_stream128(w8[i][0] + (p + u) * 512);
          b[u][i][1] = ldg_stream128(w8[i][1] + (p + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + u)));
        }
  };
  float c[NT][2][4];
  float acc[NT][2][kMaxRows];  // CC: rows g, g+8 of each tile, per activation row (partial over t)
  auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow8, srowa, p + u, live, odd);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          mma8(c[i][0], av, sfa, b[u][i][0], s[u][i], lo);
          mma8(c[i][1], av, sfa, b[u][i][1], s[u][i], lo);
        }
      }
  };

  int task = blockIdx.x;
  bool pre = task < kJB;  // the first task is the shared expert's: its weights need nothing upstream
  if (pre) {
    setup8(task);
    load8(c8a, s8a, p0);
  }
  pdl_wait();
  build_union(U, a, M);
  if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
    a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
  pdl_launch_dependents();
  const int ntask = kJB * (1 + U.n);

  // The first wave is static (CTA b: task b, so the shared expert's tasks can load before the wait);
  // then each CTA claims the next task in order when it starts one, so a CTA that starts late (its SM
  // held by another kernel) takes fewer.
  __shared__ int s_next[2];
#pragma unroll 1
  for (int it = 0; task < ntask; ++it) {
    if (a.ctr && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
#pragma unroll
        for (int m = 0; m < kMaxRows; ++m) acc[i][h][m] = 0.f;
      }
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    if (sh) {
      if (!pre) {
        setup8(jb);
        load8(c8a, s8a, p0);
      }
      for (int p = p0; p < p1; p += 2 * KH) {
        if (p + KH < p1) load8(c8b, s8b, p + KH);
        comp8(c8a, s8a, p);
        if (p + KH >= p1) break;
        if (p + 2 * KH < p1) load8(c8a, s8a, p + 2 * KH);
        comp8(c8b, s8b, p + KH);
      }
    } else {
      const int e = U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
        sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
      }
      uint4 ba[KU][NT], bb[KU][NT];
      uint32_t sa[KU][NT], sb[KU][NT];
      auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              b[q][i] = ldg_stream128(w4[i] + (p + q) * 512);
              s[q][i] = ldg_stream32(sr4[i] + (p + q) * 32);
            }
      };
      auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1) {
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow4, srowa, p + q, live, odd);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[q][i];
              const uint32_t sc = s[q][i];
              mma4(c[i][0], av[0], w.x, sfa[0], sc & 0xFFu);
              mma4(c[i][0], av[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
              mma4(c[i][1], av[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
              mma4(c[i][1], av[1], w.w, sfa[1], sc >> 24);
            }
          }
      };
      // CUDA cores: weights decoded to fp32 once per step, then 8-term dot products per
      // (row, block, activation row), each scaled by both block scales and accumulated in fp32.
      auto comp4cc = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1) {
            const int pp = p + q;
            float wf[NT][4][8], sw[NT][4];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint32_t* wv = &b[q][i].x;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                  float2 f = e2m1x2_to_f2(wv[j] >> (8 * v));
                  wf[i][j][2 * v] = f.x, wf[i][j][2 * v + 1] = f.y;
                }
                sw[i][j] = ue8m0_to_f32((s[q][i] >> (8 * j)) & 0xFFu);
              }
            }
#pragma unroll
            for (int m = 0; m < kMaxRows; ++m) {
              if (m >= M) break;
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const uint2 xa = __ldg(reinterpret_cast<const uint2*>(a.xq + (size_t)m * kDim + 32 * (2 * pp + h) + 8 * t));
                const float sx = ue8m0_to_f32(__ldg(a.xs + (size_t)m * kKB1 + 2 * pp + h));
                float xf[8];
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                  float2 f = e4m3x2_to_f2((v < 2 ? xa.x : xa.y) >> (16 * (v & 1)));
                  xf[2 * v] = f.x, xf[2 * v + 1] = f.y;
                }
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                  for (int r = 0; r < 2; ++r) {
                    float d = 0.f;
#pragma unroll
                    for (int v = 0; v < 8; ++v) d = fmaf(xf[v], wf[i][2 * r + h][v], d);
                    acc[i][r][m] = fmaf(d, sx * sw[i][2 * r + h], acc[i][r][m]);
                  }
              }
            }
          }
      };
      if constexpr (CS) {
        // The 1-bit scale code: a step's group comes from its code word (scale_code) or, flagged raw, from sr4
        // as above, into today's MMAs in today's order. A tile's flags follow its kP1 code words; fl holds this
        // warp's steps p0 .. p1 - 1 as bits 0 ... The first two load groups go out before the flags are in,
        // every step taking its code word, and fetch their raw groups once the flags arrive (warp-uniform,
        // once a task); later loads take the group the flags name, so the loop has no branch.
        const uint32_t* cw[NT];
        uint32_t fl[NT], b4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& k = ti < 2 ? a.w.c1 : a.w.c3;
          cw[i] = k.code + ((size_t)e * kT13 + tile) * kB13;
          b4[i] = k.base4;
          fl[i] = code_flags_up(cw[i], p0);
        }
        // steps p .. p + KU - 1 with the flags f: the weights first, then each step's code word or raw group
        auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) b[q][i] = ldg_stream128(w4[i] + (p + q) * 512);
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i)
                s[q][i] = ldg_stream32_sel(f[i] >> (p - p0), 1u << q, sr4[i] + (p + q) * 32, cw[i] + p + q);
        };
        auto comp4c = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1) {
              uint2 av[2];
              uint32_t sfa[2];
              act_frag(av, sfa, arow4, srowa, p + q, live, odd);
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint4 w = b[q][i];
                const uint32_t sc = fl[i] >> (p + q - p0) & 1u ? s[q][i] : ((s[q][i] >> g) & 0x01010101u) + b4[i];
                mma4(c[i][0], av[0], w.x, sfa[0], sc & 0xFFu);
                mma4(c[i][0], av[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
                mma4(c[i][1], av[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
                mma4(c[i][1], av[1], w.w, sfa[1], sc >> 24);
              }
            }
        };
        const uint32_t none[NT] = {};
        load4c(ba, sa, p0, none);
        if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
        for (int i = 0; i < NT; ++i)
          if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
            for (int q = 0; q < 2 * KU; ++q)
              if (p0 + q < p1 && (fl[i] >> q & 1u)) {
                const uint32_t v = ldg_stream32(sr4[i] + (p0 + q) * 32);
                if (q < KU) sa[q][i] = v;
                else sb[q - KU][i] = v;
              }
        for (int p = p0; p < p1; p += 2 * KU) {
          comp4c(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
          comp4c(bb, sb, p + KU);
          if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
        }
      } else {
        load4(ba, sa, p0);
        for (int p = p0; p < p1; p += 2 * KU) {
          if (p + KU < p1) load4(bb, sb, p + KU);
          if constexpr (CC) comp4cc(ba, sa, p); else comp4(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
          if constexpr (CC) comp4cc(bb, sb, p + KU); else comp4(bb, sb, p + KU);
        }
      }
    }
    pre = false;

    // partials -> smem; rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
    if (CC && !sh) {
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int m = 0; m < kMaxRows; ++m) {
            if (m >= M) break;
            float v = acc[i][r][m];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (t == 0) red[wi_k][m][16 * (wi_n * NT + i) + 8 * r + g] = v;
          }
    } else if (live) {
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
          red[wi_k][g][r] = c[i][h][0];
          red[wi_k][g][r + 1] = c[i][h][1];
        }
    }
    __syncthreads();
    if (warp < M && (sh || (U.rows[u] >> warp & 1))) {
      const int m = warp;
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][lane], us += red[k][m][32 + lane];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? kSlotSh : u;
      a.hq[((size_t)slot * kMaxRows + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * kMaxRows + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;  // s_next[it & 1] is rewritten two tasks on
  }
  if (a.ctr && threadIdx.x == 0) {
    __threadfence();  // this CTA's claims before its exit count
    if (atomicAdd(a.ctr + 1, 1) == (int)gridDim.x - 1) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}

// moe_up for 9..16 rows: k_moe_up's tasks and weight loads, rows g and g + 8 in the MMAs' two halves; in
// the epilogue one warp per row, or two rows per warp when there are fewer warps. Tensor cores only.
// srowm: the scale row this lane gives the MMAs (row g + 8's for odd lanes), slive whether it is live.
// CS: the routed scales from their 1-bit code, as in k_moe_up. SEL: the routed steps' form (act16, mma16; DSK_SEL16).
template <int NT, int WK, int KU, bool CS = false, bool SEL = false>
__global__ void __launch_bounds__(32 * (4 / NT) * WK, 1) k_moe_up_r16(Params a) {
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  constexpr int RB = kMaxRows, WN = 4 / NT, KH = KU / 2 > 0 ? KU / 2 : 1;
  __shared__ Union<RB> U;
  __shared__ float red[WK][RB][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  const size_t r1 = live ? g : 0, r2 = live2 ? g + 8 : 0;
  const uint8_t* arow4 = a.xq + r1 * kDim + 8 * t;
  const uint8_t* arow4_2 = a.xq + r2 * kDim + 8 * t;
  const uint8_t* arow8 = a.xq + r1 * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* arow8_2 = a.xq + r2 * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* srowm = a.xs + (odd ? r2 : r1) * kKB1;

  // shared expert (FP8): this warp's tiles of task jb
  uint4 c8a[KH][NT][2], c8b[KH][NT][2];
  uint32_t s8a[KH][NT], s8b[KH][NT];
  const uint8_t* w8[NT][2];
  const uint8_t* sr8[NT];
  auto setup8 = [&](int jb) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
      const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
      w8[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
      w8[i][1] = w8[i][0] + 8 * kDim;
      sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
    }
  };
  auto load8 = [&](uint4 (&b)[KH][NT][2], uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          b[u][i][0] = ldg_stream128(w8[i][0] + (p + u) * 512);
          b[u][i][1] = ldg_stream128(w8[i][1] + (p + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + u)));
        }
  };
  float c[NT][2][4];
  auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow8, arow8_2, srowm, p + u, live, live2, slive);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          mma8h(c[i][0], av, av2, sfa, b[u][i][0], s[u][i], lo);
          mma8h(c[i][1], av, av2, sfa, b[u][i][1], s[u][i], lo);
        }
      }
  };

  int task = blockIdx.x;
  bool pre = task < kJB;  // the first task is the shared expert's: its weights need nothing upstream
  if (pre) {
    setup8(task);
    load8(c8a, s8a, p0);
  }
  pdl_wait();
  build_union(U, a, M);
  if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
    a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
  pdl_launch_dependents();
  const int ntask = kJB * (1 + U.n);

  __shared__ int s_next[2];  // k_moe_up's schedule
#pragma unroll 1
  for (int it = 0; task < ntask; ++it) {
    if (a.ctr && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    if (sh) {
      if (!pre) {
        setup8(jb);
        load8(c8a, s8a, p0);
      }
      for (int p = p0; p < p1; p += 2 * KH) {
        if (p + KH < p1) load8(c8b, s8b, p + KH);
        comp8(c8a, s8a, p);
        if (p + KH >= p1) break;
        if (p + 2 * KH < p1) load8(c8a, s8a, p + 2 * KH);
        comp8(c8b, s8b, p + KH);
      }
    } else {
      const int e = U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
        sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
      }
      uint4 ba[KU][NT], bb[KU][NT];
      uint32_t sa[KU][NT], sb[KU][NT];
      auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              b[q][i] = ldg_stream128(w4[i] + (p + q) * 512);
              s[q][i] = ldg_stream32(sr4[i] + (p + q) * 32);
            }
      };
      auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act16<SEL>(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
#pragma unroll
            for (int i = 0; i < NT; ++i) mma16<SEL>(c[i][0], c[i][1], av, av2, sfa, b[q][i], s[q][i]);
          }
      };
      if constexpr (CS) {  // k_moe_up's
        const uint32_t* cw[NT];
        uint32_t fl[NT], b4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& k = ti < 2 ? a.w.c1 : a.w.c3;
          cw[i] = k.code + ((size_t)e * kT13 + tile) * kB13;
          b4[i] = k.base4;
          fl[i] = code_flags_up(cw[i], p0);
        }
        auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) b[q][i] = ldg_stream128(w4[i] + (p + q) * 512);
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i)
                s[q][i] = ldg_stream32_sel(f[i] >> (p - p0), 1u << q, sr4[i] + (p + q) * 32, cw[i] + p + q);
        };
        auto comp4c = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1) {
              uint2 av[2], av2[2];
              uint32_t sfa[2];
              act16<SEL>(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint32_t sc = fl[i] >> (p + q - p0) & 1u ? s[q][i] : ((s[q][i] >> g) & 0x01010101u) + b4[i];
                mma16<SEL>(c[i][0], c[i][1], av, av2, sfa, b[q][i], sc);
              }
            }
        };
        const uint32_t none[NT] = {};
        load4c(ba, sa, p0, none);
        if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
        for (int i = 0; i < NT; ++i)
          if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
            for (int q = 0; q < 2 * KU; ++q)
              if (p0 + q < p1 && (fl[i] >> q & 1u)) {
                const uint32_t v = ldg_stream32(sr4[i] + (p0 + q) * 32);
                if (q < KU) sa[q][i] = v;
                else sb[q - KU][i] = v;
              }
        for (int p = p0; p < p1; p += 2 * KU) {
          comp4c(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
          comp4c(bb, sb, p + KU);
          if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
        }
      } else {
        load4(ba, sa, p0);
        for (int p = p0; p < p1; p += 2 * KU) {
          if (p + KU < p1) load4(bb, sb, p + KU);
          comp4(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
          comp4(bb, sb, p + KU);
        }
      }
    }
    pre = false;

    // partials -> smem (rows g and g + 8); rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
        if (live) red[wi_k][g][r] = c[i][h][0], red[wi_k][g][r + 1] = c[i][h][1];
        if (live2) red[wi_k][g + 8][r] = c[i][h][2], red[wi_k][g + 8][r + 1] = c[i][h][3];
      }
    __syncthreads();
    for (int m = warp; m < M; m += WN * WK) {
      if (!sh && !(U.rows[u] >> m & 1)) continue;
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][lane], us += red[k][m][32 + lane];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? RB * kTopK : u;
      a.hq[((size_t)slot * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * RB + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;
  }
  if (a.ctr && threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(a.ctr + 1, 1) == (int)gridDim.x - 1) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}

// ---------------------------------------------------------------------------------------------
// moe_down. CTA = R tiles of 16 output rows. Units: (routed expert, tile) with w2 FP4-tiled (one
// uint4 per step), then the shared expert as (tile, 8-row half) units in the tile_fp8 layout; each
// unit is 9 steps. Units go round-robin to the W warps, outputs (bf16-rounded) to shared memory,
// then one fixed-order fold per output. CS: w2's scales from their 1-bit code (a.w.c2).
template <int W, int R, bool CS = false>
__global__ void __launch_bounds__(32 * W) k_moe_down(Params a) {
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;  // up to 8 rows (k_moe_down_r16 above)
  extern __shared__ __nv_bfloat16 outs[];  // [U.n + 1][M][16R]
  __shared__ Union<kLowRows> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union(U, a, M);  // the router (gate) finished before moe_up let this grid start
  const int nr = U.n * R, nunits = nr + 2 * R;

  // CS: a routed unit's step takes its group's code word (scale_code) or, flagged raw, the raw group. A unit's
  // code words sit one a lane (x: lane p holds step p's; a shared unit's u16 scales likewise) and its first
  // four raw groups eight lanes each (y), shuffled out per step: two registers a buffer instead of nine (with
  // nine, the 512-thread variant spills right after its loads, stalling on them). The raw groups' loads need
  // the unit's flags: each warp reads its units' flags into shared memory first (before pdl_wait, while
  // moe_up finishes).
  __shared__ uint32_t sfl[CS ? kLowRows * kTopK * R : 1];
  if constexpr (CS) {
#pragma unroll 1
    for (int q = warp + W * lane; q < nr; q += 32 * W)
      sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
    __syncwarp();
  }
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[q], lane,
                     x, y);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q) {
    float c[2][4] = {};
    int slot, col;
    if (q < nr) {
      const int u = q / R;
      slot = u;
      col = 16 * (q % R);
      const uint8_t* arow = a.hq + ((size_t)u * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
      const uint8_t* srow = a.hs + ((size_t)u * kMaxRows + (live ? g : 0)) * kJB;
      code_steps_down(sfl[q], x, y, g, a.w.c2.base4,
                      a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32), [&](int p, uint32_t sc) {
                        uint2 av[2];
                        uint32_t sfa[2];
                        act_frag_w(av, sfa, arow, srow, p, live, odd);
                        mma4s(c[0], av[0], b[p].x, sfa[0], 0, sc, 0);
                        mma4s(c[0], av[1], b[p].y, sfa[1], 1, sc, 1);
                        mma4s(c[1], av[0], b[p].z, sfa[0], 0, sc, 2);
                        mma4s(c[1], av[1], b[p].w, sfa[1], 1, sc, 3);
                      });
    } else {
      const int qq = q - nr;
      slot = U.n;
      col = 16 * (qq / 2) + 8 * (qq & 1);
      const uint8_t* arow =
          a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma8(c[0], av, sfa, b[p], __shfl_sync(~0u, x, p), lo);
      }
    }
    if (live) {
      __nv_bfloat16* o = outs + ((size_t)slot * M + g) * (16 * R) + col + 2 * t;
      o[0] = __float2bfloat16_rn(c[0][0]);
      o[1] = __float2bfloat16_rn(c[0][1]);
      if (q < nr) {
        o[8] = __float2bfloat16_rn(c[1][0]);
        o[9] = __float2bfloat16_rn(c[1][1]);
      }
    }
  };
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p)
        b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q) {
    float c[2][4] = {};
    int slot, col;
    if (q < nr) {
      const int u = q / R;
      slot = u;
      col = 16 * (q % R);
      const uint8_t* arow = a.hq + ((size_t)u * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
      const uint8_t* srow = a.hs + ((size_t)u * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag_w(av, sfa, arow, srow, p, live, odd);
        mma4s(c[0], av[0], b[p].x, sfa[0], 0, s[p], 0);
        mma4s(c[0], av[1], b[p].y, sfa[1], 1, s[p], 1);
        mma4s(c[1], av[0], b[p].z, sfa[0], 0, s[p], 2);
        mma4s(c[1], av[1], b[p].w, sfa[1], 1, s[p], 3);
      }
    } else {
      const int qq = q - nr;
      slot = U.n;
      col = 16 * (qq / 2) + 8 * (qq & 1);
      const uint8_t* arow =
          a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma8(c[0], av, sfa, b[p], s[p], lo);
      }
    }
    if (live) {
      __nv_bfloat16* o = outs + ((size_t)slot * M + g) * (16 * R) + col + 2 * t;
      o[0] = __float2bfloat16_rn(c[0][0]);
      o[1] = __float2bfloat16_rn(c[0][1]);
      if (q < nr) {
        o[8] = __float2bfloat16_rn(c[1][0]);
        o[9] = __float2bfloat16_rn(c[1][1]);
      }
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      comp_cs(ba, xa, ya, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      comp_cs(bb, xb, yb, q + W);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      comp(ba, sa, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      comp(bb, sb, q + W);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * 16 * R; i += blockDim.x) {
    const int m = i / (16 * R), r = i % (16 * R);
    float v = 0.f;
    for (int u = 0; u < U.n; ++u)
      if (U.rows[u] >> m & 1) v += __bfloat162float(outs[((size_t)u * M + m) * (16 * R) + r]);
    v += __bfloat162float(outs[((size_t)U.n * M + m) * (16 * R) + r]);
    a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
  }
}

// moe_down for 9..16 rows: k_moe_down's units (the MMAs' upper half carrying rows 8..15) in rounds of W,
// one per warp, whose outputs (bf16) meet in shared memory and are folded into fp32 sums (one or two
// per thread) in unit order, i.e. in expert-id order with the shared expert last: k_moe_down's fold,
// so the same bits, without keeping every unit's outputs (97 experts x 16 rows would not fit). CS: w2's
// scales from their 1-bit code, as in k_moe_down.
template <int W, int R, bool CS = false>
__global__ void __launch_bounds__(32 * W, 1) k_moe_down_r16(Params a) {
  constexpr int RB = kMaxRows, kOut = (RB * 16 * R + 32 * W - 1) / (32 * W);  // outputs per thread
  static_assert(W % R == 0, "a round holds whole experts");
  __shared__ __nv_bfloat16 outs[2][W][RB][16];  // a round's outputs: [its units][row][the unit's tile's columns]
  __shared__ Union<RB> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  const int tile0 = blockIdx.x * R;
  build_union(U, a, M);  // the router (gate) finished before moe_up let this grid start
  const int nr = U.n * R, nunits = nr + 2 * R, nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? RB * kTopK * R : 1];  // CS: k_moe_down's flags
  if constexpr (CS) {
#pragma unroll 1
    for (int q = warp + W * lane; q < nr; q += 32 * W)
      sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
    __syncwarp();
  }

  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p)
        b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  // unit q's outputs (bf16) into o [row][column of its tile]
  auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q, __nv_bfloat16 (&o)[RB][16]) {
    float c[2][4] = {};
    const bool sh = q >= nr;
    const int slot = sh ? RB * kTopK : q / R;
    const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
    const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
    const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
    const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
    if (!sh) {
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], s[p] & 0xFFu);
        mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (s[p] >> 8) & 0xFFu);
        mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (s[p] >> 16) & 0xFFu);
        mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], s[p] >> 24);
      }
    } else {
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma8h(c[0], av, av2, sfa, b[p], s[p], lo);
      }
    }
    const int col = sh ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;  // the shared expert: one 8-row half per unit
    if (live) {
      o[g][col] = __float2bfloat16_rn(c[0][0]), o[g][col + 1] = __float2bfloat16_rn(c[0][1]);
      if (!sh) o[g][col + 8] = __float2bfloat16_rn(c[1][0]), o[g][col + 9] = __float2bfloat16_rn(c[1][1]);
    }
    if (live2) {
      o[g + 8][col] = __float2bfloat16_rn(c[0][2]), o[g + 8][col + 1] = __float2bfloat16_rn(c[0][3]);
      if (!sh) o[g + 8][col + 8] = __float2bfloat16_rn(c[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(c[1][3]);
    }
  };
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[q], lane,
                     x, y);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q, __nv_bfloat16 (&o)[RB][16]) {
    float c[2][4] = {};
    const bool sh = q >= nr;
    const int slot = sh ? RB * kTopK : q / R;
    const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
    const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
    const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
    const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
    if (!sh) {
      code_steps_down(sfl[q], x, y, g, a.w.c2.base4,
                      a.w.s2 + (size_t)U.id[q / R] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32), [&](int p, uint32_t sc) {
                        uint2 av[2], av2[2];
                        uint32_t sfa[2];
                        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
                        mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
                        mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
                        mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
                        mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
                      });
    } else {
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma8h(c[0], av, av2, sfa, b[p], __shfl_sync(~0u, x, p), lo);
      }
    }
    const int col = sh ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;
    if (live) {
      o[g][col] = __float2bfloat16_rn(c[0][0]), o[g][col + 1] = __float2bfloat16_rn(c[0][1]);
      if (!sh) o[g][col + 8] = __float2bfloat16_rn(c[1][0]), o[g][col + 9] = __float2bfloat16_rn(c[1][1]);
    }
    if (live2) {
      o[g + 8][col] = __float2bfloat16_rn(c[0][2]), o[g + 8][col + 1] = __float2bfloat16_rn(c[0][3]);
      if (!sh) o[g + 8][col + 8] = __float2bfloat16_rn(c[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(c[1][3]);
    }
  };
  // round k's units folded into this thread's sums: per output, its tile's routed units of the round in
  // order (rows that picked the expert), then the shared expert's unit if it is in the round
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
  auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][RB][16]) {
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int q = k * W + jj;
        if (q >= nr) break;
        if (U.rows[q / R] >> m & 1) x += __bfloat162float(ob[jj][m][c16]);
      }
      const int js = nr + 2 * tile + (c16 >> 3) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(ob[js][m][c16]);
      v[j] = x;
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      if (q < nunits) comp_cs(ba, xa, ya, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      if (q + W < nunits) comp_cs(bb, xb, yb, q + W, outs[1][warp]);
      __syncthreads();
      fold(k + 1, outs[1]);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      if (q < nunits) comp(ba, sa, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      if (q + W < nunits) comp(bb, sb, q + W, outs[1][warp]);
      __syncthreads();  // also: every thread's fold of round k is done before round k + 2 rewrites outs[0]
      fold(k + 1, outs[1]);
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}

// moe_down for 9..16 rows with one warp a tile (DSK_DOWN16=1; the scale code only): k_moe_down_r16's units, operands, MMAs and adds.
// Warp w of a block makes one tile of 16 output columns: the routed experts in id order, then the shared expert's two halves. A lane's
// MMA result is then always the same rows (g and g + 8) and columns, so the lane keeps those eight sums itself: no outputs in shared
// memory, no fold, no block barrier, and two blocks an SM hold the whole grid at once. The first two units are asked for before the wait,
// each later one while the unit before it computes. CTL 1, a test control: no bf16 rounding of an expert's output (other bits).
// KACT: the steps whose activations are asked for together: all nine (down16 5), or 3 (down16 8: fewer registers, if 5 spills).
// (its MMAs are mma4h's with the scale words handed whole, the byte selectors picking.)
template <int CTL, int KACT>
__global__ void __launch_bounds__(128, 2) k_moe_down_t16(Params a) {
  static_assert(KACT == kP2 || KACT == 3, "k_moe_down_t16: KACT 9 or 3");
  constexpr int RB = kMaxRows;
  constexpr int kAct = KACT;
  // one MMA of a routed unit's step: block h of the activations' 16-bit scale word sw, byte bb of the weights' scale word sc
  auto mma = [](float* c, uint2 a, uint2 a2, uint32_t word, uint32_t sw, uint16_t h, uint32_t sc, uint16_t bb) {
    uint32_t lo, hi;
    e2m1x8_split(word, lo, hi);
    mma_e4m3_e2m1_sel(c, a.x, a2.x, a.y, a2.y, lo, hi, sw, h, sc, bb);
  };
  __shared__ Union<RB> U;
  __shared__ uint32_t sfl[4][RB * kTopK];  // k_moe_down's flags
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M, tile = blockIdx.x * 4 + warp;
  const bool lo = t < 2;
  build_union(U, a, M);  // the router (gate) finished before moe_up let this grid start
  const int n = U.n, nu = n + 2;
#pragma unroll 1
  for (int u = lane; u < n; u += 32) sfl[warp][u] = __ldg(a.w.c2.code + ((size_t)U.id[u] * kT2 + tile) * kB2 + kP2);
  __syncwarp();

  auto load = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int u) {
    if (u < n) {
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[warp][u], lane, x, y);
    } else {
      const uint8_t* w = a.w.sh_w2 + (size_t)(2 * tile + (u - n)) * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  // the sums: columns 2t, 2t + 1 (va) and 8 + 2t, 9 + 2t (vb) of rows g ([0], [1]) and g + 8 ([2], [3])
  float va[4] = {}, vb[4] = {};
  auto add = [](float (&v)[4], const float (&c)[4], bool on, bool on2) {
    auto r = [](float f) { return CTL == 1 ? f : __bfloat162float(__float2bfloat16_rn(f)); };
    if (on) v[0] += r(c[0]), v[1] += r(c[1]);
    if (on2) v[2] += r(c[2]), v[3] += r(c[3]);
  };
  auto comp = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int u) {
    const bool sh = u >= n;
    const size_t slot = sh ? RB * kTopK : u;
    const uint8_t* base = a.hq + slot * RB * kInter + (sh ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
    // rows g and g + 8, and the scales of the one this lane gives the MMA. A row past M, or one that did not pick this expert, reads
    // what its place holds: an MMA's rows do not mix, and such a row's result is not added or not stored.
    const uint8_t *arow = base + g * kInter, *arow2 = arow + 8 * kInter, *srowm = a.hs + (slot * RB + g + 8 * (lane & 1)) * kJB;
    uint2 av[kP2][2], av2[kP2][2];
    uint32_t sw[kP2];  // a step's two scale bytes
    // moe_up wrote these under this kernel's wait: never ld.global.nc, which ptxas may move above it
    auto acts = [&](int p0) {
#pragma unroll
      for (int j = 0; j < kAct; ++j)
        if (const int p = p0 + j; p < kP2) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            av[p][h] = __ldca(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32));
            av2[p][h] = __ldca(reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32));
          }
          sw[p] = __ldca(reinterpret_cast<const uint16_t*>(srowm + 2 * p));
        }
    };
    acts(0);
    float c[2][4] = {};
    if (!sh) {
      code_steps_down(sfl[warp][u], x, y, g, a.w.c2.base4, a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)tile * (kP2 * 32),
                      [&](int p, uint32_t sc) {
                        if (p && p % kAct == 0) acts(p);
                        mma(c[0], av[p][0], av2[p][0], b[p].x, sw[p], 0, sc, 0);
                        mma(c[0], av[p][1], av2[p][1], b[p].y, sw[p], 1, sc, 1);
                        mma(c[1], av[p][0], av2[p][0], b[p].z, sw[p], 0, sc, 2);
                        mma(c[1], av[p][1], av2[p][1], b[p].w, sw[p], 1, sc, 3);
                      });
      const uint32_t rows = U.rows[u] >> g;
      add(va, c[0], rows & 1u, rows >> 8 & 1u);
      add(vb, c[1], rows & 1u, rows >> 8 & 1u);
    } else {
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        if (p && p % kAct == 0) acts(p);
        const uint32_t sfa[2] = {sw[p] & 0xFFu, sw[p] >> 8};
        mma8h(c[0], av[p], av2[p], sfa, b[p], __shfl_sync(~0u, x, p), lo);
      }
      if (u == n) add(va, c[0], true, true);
      else add(vb, c[0], true, true);
    }
  };

  uint4 ba[kP2], bb[kP2];
  uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
  load(ba, xa, ya, 0);
  load(bb, xb, yb, 1);  // a union holds six experts at least
  pdl_wait();
  pdl_launch_dependents();
#pragma unroll 1
  for (int u = 0;; u += 2) {
    comp(ba, xa, ya, u);
    if (u + 1 >= nu) break;
    if (u + 2 < nu) load(ba, xa, ya, u + 2);
    comp(bb, xb, yb, u + 1);
    if (u + 2 >= nu) break;
    if (u + 3 < nu) load(bb, xb, yb, u + 3);
  }
  float* yt = a.y + 16 * tile + 2 * t;
  auto put = [&](int m, int col, float v0, float v1) { *reinterpret_cast<float2*>(yt + (size_t)m * kDim + col) = make_float2(v0, v1); };
  put(g, 0, va[0], va[1]);
  put(g, 8, vb[0], vb[1]);
  if (g + 8 < M) {
    put(g + 8, 0, va[2], va[3]);
    put(g + 8, 8, vb[2], vb[3]);
  }
}

// ---------------------------------------------------------------------------------------------
// exact wide: the MoE of a wide step (17..kWideRows rows) with the decode kernels' arithmetic and one read of every expert.
// The union is taken over all the step's rows; an expert's rows (those that picked it) are packed into the MMAs' 16
// row slots, in groups of 16 when more than 16 rows picked it, each group's MMAs on the weights already in registers.
// Per (row, expert) the sums are k_moe_up_r16's (WK = 4 slices of w1 / w3 in step order, the fixed-order sum, bf16,
// SwiGLU, the routing weight, bf16, act_quant per 32) and k_moe_down_r16's (one chain of 9 steps, bf16; per row the
// experts folded in fp32 in expert-id order, the shared expert last): the bits of moe() on any 1..16 of the rows.
// The router's picks come in idx / wts (router_topk). Workspace: hq [kWPicks + kWRows][576] (slot = the pick's index
// row * 6 + k; the shared expert's row m at kWPicks + m), then hs [..][18].
constexpr int kWRows = kWideRows, kWPicks = kWRows * kTopK;
// Experts in a union: at most the model's 384 routed experts (and never more than the picks). The tables indexed by the union's
// expert are this long, so that 96 rows (576 picks) do not make them longer than 64 rows' (384 picks).
constexpr int kUnionMax = kWPicks < 384 ? kWPicks : 384;
static_assert(kUnionMax <= 32 * kMaskWords, "the expert-id bitmap holds the union's experts");

// The part of the union the down kernels read: the sorted experts, each one's picks.
struct UnionKeep {
  int n;                                 // experts in the union
  int id[kUnionMax];                     // sorted
  int off[kUnionMax + 1];                // expert r's picks: pk[off[r] .. off[r + 1])
  uint16_t pk[kWPicks];                  // pick indices (row * 6 + k) by expert, rows ascending
};
// What the union's build needs while it runs, and the up kernel's fold of the down kernel (k_moe_down_rg) reads after it.
struct UnionScratch {
  uint32_t rlo[kUnionMax], rhi[kUnionMax];  // bit m: row m picked the expert (rows 0..31, 32..63)
#if DSK_WIDE_ROWS > 64
  uint32_t rx[kUnionMax];                   // rows 64..95
#endif
#if DSK_WIDE_ROWS > 96
  uint32_t ry[kUnionMax];                   // rows 96..127
#endif
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  float w[kWPicks];                      // routing weights by pick index
};
struct UnionW : UnionKeep, UnionScratch {};

// Row m's bit in the union's expert r word, the count of the expert's rows below row m, and whether row m picked the expert.
__device__ __forceinline__ void union_mark_row(UnionScratch& S, int r, int m) {
  if (m < 32) atomicOr(&S.rlo[r], 1u << m);
#if DSK_WIDE_ROWS > 96
  else if (m < 64) atomicOr(&S.rhi[r], 1u << (m - 32));
  else if (m < 96) atomicOr(&S.rx[r], 1u << (m - 64));
  else atomicOr(&S.ry[r], 1u << (m - 96));
#elif DSK_WIDE_ROWS > 64
  else if (m < 64) atomicOr(&S.rhi[r], 1u << (m - 32));
  else atomicOr(&S.rx[r], 1u << (m - 64));
#else
  else atomicOr(&S.rhi[r], 1u << (m - 32));
#endif
}
__device__ __forceinline__ int union_rows_below(const UnionScratch& S, int r, int m) {
#if DSK_WIDE_ROWS > 96
  return m < 32   ? __popc(S.rlo[r] & ((1u << m) - 1))
         : m < 64 ? __popc(S.rlo[r]) + __popc(S.rhi[r] & ((1u << (m - 32)) - 1))
         : m < 96 ? __popc(S.rlo[r]) + __popc(S.rhi[r]) + __popc(S.rx[r] & ((1u << (m - 64)) - 1))
                  : __popc(S.rlo[r]) + __popc(S.rhi[r]) + __popc(S.rx[r]) + __popc(S.ry[r] & ((1u << (m - 96)) - 1));
#elif DSK_WIDE_ROWS > 64
  return m < 32   ? __popc(S.rlo[r] & ((1u << m) - 1))
         : m < 64 ? __popc(S.rlo[r]) + __popc(S.rhi[r] & ((1u << (m - 32)) - 1))
                  : __popc(S.rlo[r]) + __popc(S.rhi[r]) + __popc(S.rx[r] & ((1u << (m - 64)) - 1));
#else
  return m < 32 ? __popc(S.rlo[r] & ((1u << m) - 1)) : __popc(S.rlo[r]) + __popc(S.rhi[r] & ((1u << (m - 32)) - 1));
#endif
}
__device__ __forceinline__ bool union_row_picked(const UnionScratch& S, int r, int m) {
#if DSK_WIDE_ROWS > 96
  return m < 32 ? (S.rlo[r] >> m & 1u) : m < 64 ? (S.rhi[r] >> (m - 32) & 1u) : m < 96 ? (S.rx[r] >> (m - 64) & 1u) : (S.ry[r] >> (m - 96) & 1u);
#elif DSK_WIDE_ROWS > 64
  return m < 32 ? (S.rlo[r] >> m & 1u) : m < 64 ? (S.rhi[r] >> (m - 32) & 1u) : (S.rx[r] >> (m - 64) & 1u);
#else
  return m < 32 ? (S.rlo[r] >> m & 1u) : (S.rhi[r] >> (m - 32) & 1u);
#endif
}

// All threads of the CTA (a multiple of 32). idx / wts through L2 (an earlier kernel wrote them). U: the union's kept part,
// S: its scratch (the same object as U for a UnionW; a down kernel that has no room for the scratch beside the kept part lays
// it over memory it fills afterwards).
template <class UK, class SC>
__device__ __forceinline__ void build_union_w(UK& U, SC& S, const Params& a, int M) {
  const int tid = threadIdx.x, nt = blockDim.x, ne = M * kTopK;
  if (tid < kMaskWords) S.mask[tid] = 0;
  for (int i = tid; i < kUnionMax; i += nt) {
    S.rlo[i] = 0, S.rhi[i] = 0, U.off[i + 1] = 0;
#if DSK_WIDE_ROWS > 64
    S.rx[i] = 0;
#endif
#if DSK_WIDE_ROWS > 96
    S.ry[i] = 0;
#endif
  }
  if (tid == 0) U.off[0] = 0;
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    const int id = __ldcg(a.idx + i);
    S.w[i] = __ldcg(a.wts + i);
    atomicOr(&S.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(S.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) S.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    const int id = __ldcg(a.idx + i);
    const int r = S.pre[id >> 5] + __popc(S.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    U.id[r] = id;
    atomicAdd(&U.off[r + 1], 1);
    union_mark_row(S, r, m);
  }
  __syncthreads();
  if (tid == 0)
    for (int r = 0; r < U.n; ++r) U.off[r + 1] += U.off[r];
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    const int id = __ldcg(a.idx + i);
    const int r = S.pre[id >> 5] + __popc(S.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    U.pk[U.off[r] + union_rows_below(S, r, m)] = (uint16_t)i;
  }
  __syncthreads();
}
__device__ __forceinline__ void build_union_w(UnionW& U, const Params& a, int M) { build_union_w(U, U, a, M); }

// build_union_w for k_moe_down_ra's NCH 1 and its F2 form (NT threads: 128, or 224 in the 128-row form 2), in two parts so that the
// kernel can ask for its first unit between them: the same union (the sorted ids, the offsets, the picks in their order) except w, which
// that kernel never reads. Differences in the order of the loads only: a pick's expert id is read from idx once, all of a thread's turns
// before the first is used (one wait in place of three), and kept in registers for the later passes.
constexpr int kDownThreads = 128, kDownTurns = (kWPicks + kDownThreads - 1) / kDownThreads;
template <int NT>
constexpr int down_turns() { return (kWPicks + NT - 1) / NT; }
// Part 1: the zeroing, the ids, the bitmap of the experts. On return U.mask is complete and visible to the whole CTA.
template <int NT = kDownThreads, class UK, class SC>
__device__ __forceinline__ void build_union_d1(UK& U, SC& S, const Params& a, int M, int (&ids)[down_turns<NT>()]) {
  static_assert(NT % 32 == 0 && NT >= 32, "build_union_d1: whole warps");
  const int tid = threadIdx.x, ne = M * kTopK;
#pragma unroll
  for (int k = 0; k < down_turns<NT>(); ++k) {
    const int i = tid + k * NT;
    ids[k] = i < ne ? __ldcg(a.idx + i) : 0;
  }
  if (tid < kMaskWords) S.mask[tid] = 0;
  for (int i = tid; i < kUnionMax; i += NT) {
    S.rlo[i] = 0, S.rhi[i] = 0, U.off[i + 1] = 0;
#if DSK_WIDE_ROWS > 64
    S.rx[i] = 0;
#endif
#if DSK_WIDE_ROWS > 96
    S.ry[i] = 0;
#endif
  }
  if (tid == 0) U.off[0] = 0;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < down_turns<NT>(); ++k)
    if (tid + k * NT < ne) atomicOr(&S.mask[ids[k] >> 5], 1u << (ids[k] & 31));
  __syncthreads();
}
__device__ __forceinline__ void build_union_d1(UnionW& U, const Params& a, int M, int (&ids)[kDownTurns]) {
  build_union_d1(U, U, a, M, ids);
}
// The lowest expert id of the bitmap (every lane of a warp calls it, after build_union_d1): the union's expert 0.
__device__ __forceinline__ int union_first_id(const UnionScratch& U) {
  const int lane = threadIdx.x & 31;
  const uint32_t m = lane < kMaskWords ? U.mask[lane] : 0u;
  const int fw = __ffs(__ballot_sync(0xffffffffu, m != 0u)) - 1;  // the first word with a bit set (the union is never empty: M >= 1)
  return 32 * fw + __ffs(__shfl_sync(0xffffffffu, m, fw)) - 1;
}
// Part 2: the ranks, the offsets and the picks of each expert, from build_union_w's second pass on.
template <int NT = kDownThreads, class UK, class SC>
__device__ __forceinline__ void build_union_d2(UK& U, SC& S, int M, const int (&ids)[down_turns<NT>()]) {
  const int tid = threadIdx.x, ne = M * kTopK;
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(S.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) S.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < down_turns<NT>(); ++k) {
    const int i = tid + k * NT;
    if (i < ne) {
      const int id = ids[k];
      const int r = S.pre[id >> 5] + __popc(S.mask[id >> 5] & ((1u << (id & 31)) - 1));
      const int m = i / kTopK;
      U.id[r] = id;
      atomicAdd(&U.off[r + 1], 1);
      union_mark_row(S, r, m);
    }
  }
  __syncthreads();
  if (tid == 0)
    for (int r = 0; r < U.n; ++r) U.off[r + 1] += U.off[r];
  __syncthreads();
#pragma unroll
  for (int k = 0; k < down_turns<NT>(); ++k) {
    const int i = tid + k * NT;
    if (i < ne) {
      const int id = ids[k];
      const int r = S.pre[id >> 5] + __popc(S.mask[id >> 5] & ((1u << (id & 31)) - 1));
      const int m = i / kTopK;
      U.pk[U.off[r] + union_rows_below(S, r, m)] = (uint16_t)i;
    }
  }
  __syncthreads();
}
__device__ __forceinline__ void build_union_d2(UnionW& U, int M, const int (&ids)[kDownTurns]) { build_union_d2(U, U, M, ids); }

// moe_up: k_moe_up_r16<2, 4, 2>'s tasks (expert, 32 intermediate rows), weight loads and MMAs. GQ: the groups of 16
// row slots whose sums a pass over the task's weights keeps in registers (an expert picked by more rows takes another
// pass over its weights, from L2).
// F, how a routed task's operands reach its MMAs (DSK_MOE_UPF; every form gives the same operand registers, so the same
// bits): 0 a weight word expanded as two halves (mma4h) and each scale byte shifted and masked out; 1 the word expanded at
// once (e2m1x8_split); 2 and the weight scale word handed whole to the MMA, its byte picked by the selector; 3 and the
// activation's two scale bytes of a step read as one 16-bit word, picked the same way (served: form 3; the others for the tests).
// The shared tasks (FP8) keep their form.
template <int GQ, bool CS, int F = 0>
__global__ void __launch_bounds__(256, 1) k_moe_up_rg(Params a) {
  constexpr int NT = 2, WN = 2, WK = 4, KU = 2, RB = kMaxRows;
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  __shared__ UnionW U;
  __shared__ float red[WK][RB][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  pdl_wait();
  if (a.part & 1) build_union_w(U, a, M);  // the shared tasks read no route: their launch has none to wait for
  pdl_launch_dependents();
  const int ntask = (a.part & 1) ? kJB * (1 + U.n) : kJB;
  const int first = (a.part & 2) ? 0 : kJB;  // the tasks below kJB are the shared expert's
#pragma unroll 1
  for (int task = first + blockIdx.x; task < ntask; task += (int)gridDim.x) {
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += GQ * RB) {
      int ra[GQ], rb[GQ];  // this lane's rows of each group (slots s0 + 16 q + g and + 8), -1: none
#pragma unroll
      for (int q = 0; q < GQ; ++q) {
        const int sa = s0 + RB * q + g, sb = sa + 8;
        ra[q] = sa < cnt ? (sh ? sa : U.pk[o0 + sa] / kTopK) : -1;
        rb[q] = sb < cnt ? (sh ? sb : U.pk[o0 + sb] / kTopK) : -1;
      }
      const int ng = min(GQ, (cnt - s0 + RB - 1) / RB);  // groups of this pass
      float c[GQ][NT][2][4];
#pragma unroll
      for (int q = 0; q < GQ; ++q)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) c[q][i][h][0] = c[q][i][h][1] = c[q][i][h][2] = c[q][i][h][3] = 0.f;
      // activation fragments of step p for group q: rows ra (the MMA's lower half) and rb (upper); o8: FP8 k order
      auto frag = [&](uint2 (&av)[2], uint2 (&av2)[2], uint32_t (&sfa)[2], int q, int p, bool o8) {
        const int ko = o8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
        const bool live = ra[q] >= 0, live2 = rb[q] >= 0, slive = odd ? live2 : live;
        const uint8_t* arow = a.xq + (size_t)(live ? ra[q] : 0) * kDim + ko;
        const uint8_t* arow2 = a.xq + (size_t)(live2 ? rb[q] : 0) * kDim + ko;
        const uint8_t* srowm = a.xs + (size_t)(odd ? (live2 ? rb[q] : 0) : (live ? ra[q] : 0)) * kKB1;
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
      };
      if (sh) {
        const uint8_t* w8[NT][2];
        const uint8_t* sr8[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const uint8_t* Wm = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
          w8[i][0] = Wm + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
          w8[i][1] = w8[i][0] + 8 * kDim;
          sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
        }
        uint4 c8a[NT][2], c8b[NT][2];
        uint32_t s8a[NT], s8b[NT];
        auto load8 = [&](uint4 (&b)[NT][2], uint32_t (&s)[NT], int p) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            b[i][0] = ldg_stream128(w8[i][0] + p * 512);
            b[i][1] = ldg_stream128(w8[i][1] + p * 512);
            s[i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * p));
          }
        };
        auto comp8 = [&](const uint4 (&b)[NT][2], const uint32_t (&s)[NT], int p) {
#pragma unroll
          for (int q = 0; q < GQ; ++q) {
            if (q >= ng) break;
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            frag(av, av2, sfa, q, p, true);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              mma8h(c[q][i][0], av, av2, sfa, b[i][0], s[i], lo);
              mma8h(c[q][i][1], av, av2, sfa, b[i][1], s[i], lo);
            }
          }
        };
        load8(c8a, s8a, p0);
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load8(c8b, s8b, p + 1);
          comp8(c8a, s8a, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load8(c8a, s8a, p + 2);
          comp8(c8b, s8b, p + 1);
        }
      } else {
        const int e = U.id[u];
        const uint8_t* w4[NT];
        const uint8_t* sr4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
        }
        uint4 ba[KU][NT], bb[KU][NT];
        uint32_t sa[KU][NT], sb[KU][NT];
        const uint32_t* cw[NT];  // CS: the tiles' code blocks, raw flags of steps p0.., the pair's base
        uint32_t fl[NT], b4[NT];
        if constexpr (CS) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
            const ScaleCode& kc = ti < 2 ? a.w.c1 : a.w.c3;
            cw[i] = kc.code + ((size_t)e * kT13 + tile) * kB13;
            b4[i] = kc.base4;
            fl[i] = code_flags_up(cw[i], p0);
          }
        }
        auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int x = 0; x < KU; ++x)
            if (p + x < p1) {
#pragma unroll
              for (int q = 0; q < GQ; ++q) {
                if (q >= ng) break;
                uint2 av[2], av2[2];
                uint32_t sfa[2];
                if constexpr (F >= 3) {  // sfa[0] = sfa[1] = the step's two scale bytes (byte 0: block 2p, byte 1: 2p + 1)
                  const int ko = 8 * t;
                  const bool live = ra[q] >= 0, live2 = rb[q] >= 0, slive = odd ? live2 : live;
                  const uint8_t* arow = a.xq + (size_t)(live ? ra[q] : 0) * kDim + ko;
                  const uint8_t* arow2 = a.xq + (size_t)(live2 ? rb[q] : 0) * kDim + ko;
                  const uint8_t* srowm = a.xs + (size_t)(odd ? (live2 ? rb[q] : 0) : (live ? ra[q] : 0)) * kKB1;
                  act_frag2w(av, av2, sfa, arow, arow2, srowm, p + x, live, live2, slive);
                } else {
                  frag(av, av2, sfa, q, p + x, false);
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[x][i];
                  uint32_t sc = s[x][i];
                  if constexpr (CS) sc = fl[i] >> (p + x - p0) & 1u ? sc : ((sc >> g) & 0x01010101u) + b4[i];
                  if constexpr (F == 0) {
                    mma4h(c[q][i][0], av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
                    mma4h(c[q][i][0], av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
                    mma4h(c[q][i][1], av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
                    mma4h(c[q][i][1], av[1], av2[1], w.w, sfa[1], sc >> 24);
                  } else {
                    uint32_t lx, hx, ly, hy, lz, hz, lw, hw;
                    e2m1x8_split(w.x, lx, hx);
                    e2m1x8_split(w.y, ly, hy);
                    e2m1x8_split(w.z, lz, hz);
                    e2m1x8_split(w.w, lw, hw);
                    if constexpr (F == 1) {
                      mma_e4m3_e2m1(c[q][i][0], av[0].x, av2[0].x, av[0].y, av2[0].y, lx, hx, sfa[0], sc & 0xFFu);
                      mma_e4m3_e2m1(c[q][i][0], av[1].x, av2[1].x, av[1].y, av2[1].y, ly, hy, sfa[1], (sc >> 8) & 0xFFu);
                      mma_e4m3_e2m1(c[q][i][1], av[0].x, av2[0].x, av[0].y, av2[0].y, lz, hz, sfa[0], (sc >> 16) & 0xFFu);
                      mma_e4m3_e2m1(c[q][i][1], av[1].x, av2[1].x, av[1].y, av2[1].y, lw, hw, sfa[1], sc >> 24);
                    } else {  // the scale bytes by the selectors: activation byte 0 / 1 (F 3) or 0 (F 2), weight byte 0..3
                      constexpr uint16_t A1 = F >= 3 ? 1 : 0;
                      mma_e4m3_e2m1_sel(c[q][i][0], av[0].x, av2[0].x, av[0].y, av2[0].y, lx, hx, sfa[0], 0, sc, 0);
                      mma_e4m3_e2m1_sel(c[q][i][0], av[1].x, av2[1].x, av[1].y, av2[1].y, ly, hy, sfa[1], A1, sc, 1);
                      mma_e4m3_e2m1_sel(c[q][i][1], av[0].x, av2[0].x, av[0].y, av2[0].y, lz, hz, sfa[0], 0, sc, 2);
                      mma_e4m3_e2m1_sel(c[q][i][1], av[1].x, av2[1].x, av[1].y, av2[1].y, lw, hw, sfa[1], A1, sc, 3);
                    }
                  }
                }
              }
            }
        };
        if constexpr (CS) {  // k_moe_up_r16's schedule: a step's word is its code word or, flagged, the raw one
          auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) b[x][i] = ldg_stream128(w4[i] + (p + x) * 512);
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i)
                  s[x][i] = ldg_stream32_sel(f[i] >> (p - p0), 1u << x, sr4[i] + (p + x) * 32, cw[i] + p + x);
          };
          const uint32_t none[NT] = {};
          load4c(ba, sa, p0, none);
          if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
          for (int i = 0; i < NT; ++i)
            if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
              for (int x = 0; x < 2 * KU; ++x)
                if (p0 + x < p1 && (fl[i] >> x & 1u)) {
                  const uint32_t v = ldg_stream32(sr4[i] + (p0 + x) * 32);
                  if (x < KU) sa[x][i] = v;
                  else sb[x - KU][i] = v;
                }
          for (int p = p0; p < p1; p += 2 * KU) {
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
            comp4(bb, sb, p + KU);
            if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
          }
        } else {
          auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  b[x][i] = ldg_stream128(w4[i] + (p + x) * 512);
                  s[x][i] = ldg_stream32(sr4[i] + (p + x) * 32);
                }
          };
          load4(ba, sa, p0);
          for (int p = p0; p < p1; p += 2 * KU) {
            if (p + KU < p1) load4(bb, sb, p + KU);
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
            comp4(bb, sb, p + KU);
          }
        }
      }
      // each group through k_moe_up_r16's reduction and epilogue; rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
#pragma unroll
      for (int q = 0; q < GQ; ++q) {
        if (q >= ng) break;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
            if (ra[q] >= 0) red[wi_k][g][r] = c[q][i][h][0], red[wi_k][g][r + 1] = c[q][i][h][1];
            if (rb[q] >= 0) red[wi_k][g + 8][r] = c[q][i][h][2], red[wi_k][g + 8][r + 1] = c[q][i][h][3];
          }
        __syncthreads();
        for (int m = warp; m < RB; m += WN * WK) {
          const int sl = s0 + RB * q + m;
          if (sl >= cnt) continue;
          float gs = 0.f, us = 0.f;
#pragma unroll
          for (int k = 0; k < WK; ++k) gs += red[k][m][lane], us += red[k][m][32 + lane];
          float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
          up = fminf(fmaxf(up, -10.f), 10.f);
          gt = fminf(gt, 10.f);
          float h = gt / (1.0f + expf(-gt)) * up;
          int slot = kWPicks + sl;
          if (!sh) {
            slot = U.pk[o0 + sl];
            h = U.w[slot] * h;
          }
          h = __bfloat162float(__float2bfloat16_rn(h));
          const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
          a.hq[(size_t)slot * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
          if (lane == 0) a.hs[(size_t)slot * kJB + jb] = (uint8_t)e;
        }
        __syncthreads();
      }
    }
  }
}

// moe_down: k_moe_down_r16<8, 4>'s units, rounds and fold; a unit's rows in groups of 16 slots on the weights in its
// warp's registers, its outputs (bf16) by row. CS: w2's scales from their 1-bit code, as k_moe_down_r16.
template <bool CS>
__global__ void __launch_bounds__(256, 1) k_moe_down_rg(Params a) {
  constexpr int W = 8, R = 4, RB = kMaxRows, kOut = (kWRows * 16 * R + 32 * W - 1) / (32 * W);  // outputs per thread
#if DSK_WIDE_ROWS > 64
  // a round's outputs: [its units][row][the unit's tile's columns]. At 96 rows they are 48 KiB (64 KiB at 128), all that a block's
  // static shared memory holds or more, so they are the launch's dynamic memory (kDownRgDyn bytes).
  extern __shared__ __align__(16) uint8_t outs_dyn[];
  auto& outs = *reinterpret_cast<__nv_bfloat16 (*)[2][W][kWRows][16]>(outs_dyn);
#else
  __shared__ __nv_bfloat16 outs[2][W][kWRows][16];  // a round's outputs: [its units][row][the unit's tile's columns]
#endif
  __shared__ UnionW U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union_w(U, a, M);  // the router finished before moe_up let this grid start
  const int nr = U.n * R, nunits = nr + 2 * R, nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? kUnionMax * R : 1];  // CS: the routed units' raw flags
  if constexpr (CS) {
#pragma unroll 1
    for (int q = warp + W * lane; q < nr; q += 32 * W)
      sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
    __syncwarp();
  }

  auto loadw = [&](uint4 (&b)[kP2], int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    }
  };
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const uint8_t* sr = a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int tile = tile0 + (q - nr) / 2;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[CS ? q : 0], lane, x, y);
    } else {
      const int tile = tile0 + (q - nr) / 2;
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  // unit q's outputs (bf16) into o [row][column of its tile]. routed(step): calls step(p, scale word) for its 9 steps
  // in order; shared(p): the shared expert's scale word of step p.
  auto comp = [&](const uint4 (&b)[kP2], int q, __nv_bfloat16 (&o)[kWRows][16], auto&& routed, auto&& shared) {
    const bool sh = q >= nr;
    const int u = sh ? 0 : q / R;
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
    const int col = sh ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;  // the shared expert: one 8-row half per unit
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += RB) {
      float c[2][4] = {};
      const int sa = s0 + g, sb = sa + 8;
      const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
      const int pa = live ? (sh ? kWPicks + sa : U.pk[o0 + sa]) : 0, pb = live2 ? (sh ? kWPicks + sb : U.pk[o0 + sb]) : 0;
      const int ko = sh ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
      const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
      const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
      const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
      if (!sh) {
        routed([&](int p, uint32_t sc) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
          mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
        });
      } else {
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, b[p], shared(p), lo);
        }
      }
      const int ma = sh ? sa : pa / kTopK, mb = sh ? sb : pb / kTopK;  // the slots' rows
      if (live) {
        o[ma][col] = __float2bfloat16_rn(c[0][0]), o[ma][col + 1] = __float2bfloat16_rn(c[0][1]);
        if (!sh) o[ma][col + 8] = __float2bfloat16_rn(c[1][0]), o[ma][col + 9] = __float2bfloat16_rn(c[1][1]);
      }
      if (live2) {
        o[mb][col] = __float2bfloat16_rn(c[0][2]), o[mb][col + 1] = __float2bfloat16_rn(c[0][3]);
        if (!sh) o[mb][col + 8] = __float2bfloat16_rn(c[1][2]), o[mb][col + 9] = __float2bfloat16_rn(c[1][3]);
      }
    }
  };
  auto comp_raw = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q, __nv_bfloat16 (&o)[kWRows][16]) {
    comp(b, q, o,
         [&](auto&& step) {
#pragma unroll
           for (int p = 0; p < kP2; ++p) step(p, s[p]);
         },
         [&](int p) { return s[p]; });
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q, __nv_bfloat16 (&o)[kWRows][16]) {
    comp(b, q, o,
         [&](auto&& step) {
           code_steps_down(sfl[CS ? q : 0], x, y, g, a.w.c2.base4,
                           a.w.s2 + (size_t)U.id[q / R] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32), step);
         },
         [&](int p) { return __shfl_sync(~0u, x, p); });
  };
  // round k's units folded into this thread's sums: per output, its tile's routed units of the round in order (rows
  // that picked the expert), then the shared expert's unit if it is in the round (k_moe_down_r16's fold)
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
  auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][kWRows][16]) {
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int q = k * W + jj;
        if (q >= nr) break;
        const int uu = q / R;
        if (union_row_picked(U, uu, m)) x += __bfloat162float(ob[jj][m][c16]);
      }
      const int js = nr + 2 * tile + (c16 >> 3) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(ob[js][m][c16]);
      v[j] = x;
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      if (q < nunits) comp_cs(ba, xa, ya, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      if (q + W < nunits) comp_cs(bb, xb, yb, q + W, outs[1][warp]);
      __syncthreads();
      fold(k + 1, outs[1]);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      if (q < nunits) comp_raw(ba, sa, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      if (q + W < nunits) comp_raw(bb, sb, q + W, outs[1][warp]);
      __syncthreads();  // also: every thread's fold of round k is done before round k + 2 rewrites outs[0]
      fold(k + 1, outs[1]);
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}

// moe_down, weights through shared memory (DSK_MOE_DOWN=1): k_moe_down_rg's units, rows, MMAs and sums, with a tile's work in ONE warp.
// A block is 4 warps and owns the 4 tiles (16 output columns each) that k_moe_down_rg's block owns; warp w walks its tile's units alone:
// the routed experts of the union in ascending order, then the tile's two shared half-units. So no fold and no block barrier: the
// warp adds each unit's bf16-rounded outputs into its own fp32 sums in shared memory, the same adds in the same order as the fold's
// (every output starts at 0.f, takes its tile's routed units in expert order for the rows that picked them, then its shared half-unit).
// A unit's weights (9 steps x 512 B, contiguous) arrive by bulk copies into a ring of NCH stages a warp: lane 0 issues one cp_bulk a
// stage (a chunk of 3 steps) and one for the stage's scales (the unit's 48-byte code block with chunk 0 in the CS build, the chunk's 96
// bytes of raw scales otherwise), the stage's mbarrier counts the bytes; the warp drains a unit's three stages into the registers the
// MMAs use (`b`, the scale words) and refills them with the next unit before computing. NCH 3 = one unit: the ring holds the next unit
// whole while this one computes. CTL: test controls (1: the routed units in descending order, 2: no bf16 rounding of a unit's output).
// The 2 % of scale groups that the code build keeps raw, and the shared half-units' 18 bytes of scales, keep their plain loads.
// NCH 1 (DSGB10_DOWN_NCH=1, code scales only; CTL 0): the unit's 9 steps (4,608 contiguous bytes) are ONE stage and one bulk copy, as the
// copy instruction's guide advises (as few, as large as possible; the 48-byte code copy cost a stop as long as a 1,536-byte one), and the
// unit's code words leave the ring: lane l loads word min(l, 9) of the NEXT routed unit's code block with a plain load (code_load_down's
// form) right after it asks for that unit's weights, a unit before their use. The union is built in two parts and the first unit is asked for
// between them (its expert is the bitmap's lowest id), so the build's later passes run under the first fetch (build_union_d1 / d2). Only a
// warp's lane elected by elect.sync issues the copy. FX: bit 0 the pass's operand forms of k_moe_up_rg's form 3 (a pass's 9 steps' activation
// loads, the scale bytes as one 16-bit word a step, issued before its first MMA, the MMAs' byte selectors picking each scale byte: the same
// operand bits); the other bits are test controls (DSK_DOWNFIX_TEST builds only) that must give different bits: 2 the code words of the
// unit in place of its next one, 4 a copy 16 bytes short, 8 the activation scale selectors swapped. Every output bit is NCH 3's.
// NCH 3 takes FX 1 as well (DSGB10_DOWN_NCH=4: today's three copies and ring, with the pass's operand forms; FX 9 is its control, the
// selectors swapped): the unit's weights and code words arrive as in NCH 3, only the passes change.
// On that form (NCH 3, FX 1) two more bits, each the same output bits (DSK_DOWN_F2 / DSK_DOWN_F3, moe_down_f):
// FX 32, F2: a tile's two shared half-units are its FIRST two units and the routed experts follow, so their eight passes run while the
// next unit's copies are in flight and the last unit computed is a routed one (one pass) where today it is a shared half-unit (four
// passes with nothing in flight). The add order stays: a shared half-unit's bf16-rounded outputs go to their own cells of y (each cell
// of the tile's rows below M takes exactly one), and the end adds them to the routed sums, y = sum + shared, the add add2 makes last
// today. The union is built in two parts (build_union_d1 / d2, as NCH 1) and shared half-unit 0, whose address needs no union, is asked
// for between them. y: 16-byte aligned (moe_rows checks). A warp's stores to y and its lanes' later reads of them are ordered by the
// __syncwarp that ends every unit.
// FX 64, F3: a flagged unit's raw scale groups past its first four are loaded with the first four (z: groups 4..7, v: the ninth), right
// after the next unit's request, where code_steps_down loads each one inside the MMA sequence, the MMA after it waiting for it.
// Test controls (engine build; set_moe_down_f only) that must give other bits: FX 128 (on F2) the shared outputs never added; FX 256
// (on F3) z holds the group after the right one.
// RW: the rows the sums hold (the build's widest call; a 128 build also keeps the 96-row form for the calls of up to 96 rows). A 128
// build's WB: the warps of a block (4; 7 in the 128-row form 2), each with its ring, sums and barriers.
#if DSK_WIDE_ROWS > 96
template <bool CS, int NCH, int CTL, int RW = kWRows, int WB = 4>
#else
template <bool CS, int NCH, int CTL, int RW = kWRows>
#endif
struct DownRaSmem {
#if DSK_WIDE_ROWS > 96
  static constexpr int kW = WB;
#else
  static constexpr int kW = 4;
#endif
  static constexpr int kChunk = NCH == 1 ? kP2 * 512 : 3 * 512, kEx = NCH == 1 ? 0 : CS ? kB2 * 4 : 3 * 32, kStage = kChunk + kEx;
  static_assert(NCH == 3 || (NCH == 1 && CS && CTL == 0), "k_moe_down_ra: NCH 3 (one unit: three chunks of three steps), or NCH 1 (one chunk, code scales, CTL 0)");
  static_assert(kStage % 16 == 0 && kChunk % 16 == 0 && kEx % 16 == 0, "bulk copies move multiples of 16 bytes to 16-byte aligned places");
  alignas(16) uint8_t ring[kW][NCH][kStage];
  alignas(16) float ys[kW][RW][16];
  alignas(8) uint64_t bars[kW][NCH];
#if DSK_WIDE_ROWS > 64
  // At 96 rows the sums are 24 KiB and the whole union (its scratch too) would not leave two blocks an SM: the block keeps what the
  // unit loop reads (the experts and their picks, 4,232 B) and the union's build works in the sums' place; the sums are cleared
  // after it. The 128-row form the same, with sums of 32 KiB: a block is then about 55 KiB, one block an SM (below).
  UnionKeep U;
  static_assert(sizeof(UnionScratch) <= sizeof(ys), "the union's scratch fits over the sums");
  __device__ UnionScratch& scratch() { return *reinterpret_cast<UnionScratch*>(&ys[0][0][0]); }
#else
  UnionW U;
  __device__ UnionW& scratch() { return U; }
#endif
};
#if DSK_WIDE_ROWS > 96
// A 128 build has two forms, chosen by the call's rows (launch_down_ra): up to 96 rows the 96-row form (sums of 96 rows, static memory, two
// blocks an SM, as in the 96 build); 97 to 128 rows the 128-row form, whose block (about 55 KiB) is more than a block's static shared
// memory may be and more than half an SM: the launch's dynamic memory, one block of 4 warps an SM. The warps' work, their adds and their
// order are the same in both.
static_assert(2 * (sizeof(DownRaSmem<true, 3, 0, kMidWideRows>) + 1024) <= 99 * 1024 &&
                  2 * (sizeof(DownRaSmem<false, 3, 0, kMidWideRows>) + 1024) <= 99 * 1024 &&
                  2 * (sizeof(DownRaSmem<true, 1, 0, kMidWideRows>) + 1024) <= 99 * 1024,
              "two k_moe_down_ra blocks of the 96-row form must fit an SM's shared memory");
static_assert(sizeof(DownRaSmem<true, 3, 0>) + 1024 <= 99 * 1024 && sizeof(DownRaSmem<false, 3, 0>) + 1024 <= 99 * 1024 &&
                  sizeof(DownRaSmem<true, 1, 0>) + 1024 <= 99 * 1024,
              "a k_moe_down_ra block of the 128-row form must fit an SM's shared memory");
// The 128-row form 2 (DSK_DOWN128=7, NCH 3 only): 7 warps a block, one block an SM, so 7 warps an SM ask for the weights where form 1 has 4
// (the 96-row form has 8: two blocks of 4). 320 tiles in 46 blocks: one wave on the 48 SMs (6 warps a block would be 54 blocks, two waves;
// 8 do not fit: 103 KiB). Each warp is the same as in form 1: its tile's units, its own sums, the same adds in the same order; the
// warps of the last block past the 320 tiles build the union with the others and then stop.
constexpr int kDown2Warps = 7;
static_assert(sizeof(DownRaSmem<true, 3, 0, kWRows, kDown2Warps>) + 1024 <= 99 * 1024 &&
                  sizeof(DownRaSmem<false, 3, 0, kWRows, kDown2Warps>) + 1024 <= 99 * 1024,
              "a block of the 128-row form 2 must fit an SM's shared memory");
// The block's memory: static for the forms of up to 96 rows, the launch's dynamic memory for the 128-row form.
template <class S, bool DYN>
__device__ __forceinline__ S& down_ra_smem() {
  if constexpr (DYN) {
    extern __shared__ __align__(128) uint8_t ra_dyn[];  // sizeof(S) bytes (launch_down_ra)
    return *reinterpret_cast<S*>(ra_dyn);
  } else {
    __shared__ S s;
    return s;
  }
}
#else
// two blocks an SM: each block's static shared memory + 1 KiB the driver reserves must fit half of the SM's 99 KiB
static_assert(2 * (sizeof(DownRaSmem<true, 3, 0>) + 1024) <= 99 * 1024 && 2 * (sizeof(DownRaSmem<false, 3, 0>) + 1024) <= 99 * 1024 &&
                  2 * (sizeof(DownRaSmem<true, 1, 0>) + 1024) <= 99 * 1024,
              "two k_moe_down_ra blocks must fit an SM's shared memory");
#endif

#if DSK_WIDE_ROWS > 96
template <bool CS, int NCH, int CTL, int FX = 0, int RW = kMidWideRows, int WB = 4>
__global__ void __launch_bounds__(32 * WB, RW > 96 ? 1 : 2) k_moe_down_ra(Params a) {
  using S = DownRaSmem<CS, NCH, CTL, RW, WB>;
  constexpr int kRWs = RW;  // the rows the sums hold
  constexpr int kWB = WB;   // the warps of a block
  static_assert(WB == 4 || (WB == kDown2Warps && NCH == 3 && RW > 96), "k_moe_down_ra: 4 warps a block, or form 2's 7 (NCH 3, 128 rows)");
#else
template <bool CS, int NCH, int CTL, int FX = 0>
__global__ void __launch_bounds__(128, 2) k_moe_down_ra(Params a) {
  using S = DownRaSmem<CS, NCH, CTL>;
  constexpr int kRWs = kWRows;
  constexpr int kWB = 4;
#endif
  constexpr int kFB = FX & (32 | 64 | 128 | 256);  // F2, F3 and their controls
  static_assert(NCH == 1 || FX == 0 || (((FX & ~kFB) == 1 || FX == 9) && CS && CTL == 0),
                "k_moe_down_ra: FX (the pass forms and test controls) with NCH 1, or FX 1 / 9 (+ F2 / F3) with NCH 3, code scales, CTL 0");
  static_assert(kFB == 0 || (NCH == 3 && (FX & ~kFB) == 1), "k_moe_down_ra: F2 / F3 on NCH 3 with the pass's operand forms (FX 1) only");
  static_assert(!(FX & 128) || (FX & 32), "k_moe_down_ra: FX 128 is F2's control");
  static_assert(!(FX & 256) || (FX & 64), "k_moe_down_ra: FX 256 is F3's control");
#ifndef DSK_DOWNFIX_TEST
  static_assert(FX == 0 || (FX & ~kFB) == 1, "k_moe_down_ra: FX 0 or 1, + F2 / F3 (the controls 2, 4, 8 are for the DSK_DOWNFIX_TEST build)");
#endif
  constexpr bool kD2 = (FX & 1) != 0;  // the pass's operand forms (NCH 1 step 2, NCH 3 with D2)
  constexpr bool kF2 = (FX & 32) != 0, kF3 = (FX & 64) != 0;  // the shared half-units first; a unit's raw groups in one batch
  constexpr int kNT = 32 * kWB;                                // the block's threads (the union's two parts)
#if DSK_WIDE_ROWS > 96
  S& sm = down_ra_smem<S, (RW > 96)>();
#else
  __shared__ S sm;
#endif
  auto& U = sm.U;          // the kept part of the union (the whole union up to 64 rows)
  auto& UW = sm.scratch();  // its scratch: beside it, or (96 and 128 rows) over the sums
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  const int tile = blockIdx.x * kWB + w;
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(&sm.bars[w][0]);
  uint8_t* const stg = &sm.ring[w][0][0];
  const uint32_t stg0 = (uint32_t)__cvta_generic_to_shared(stg);
  float (*ys)[16] = sm.ys[w];
  if (lane == 0)
    for (int c = 0; c < NCH; ++c) mbar_init(bar0 + 8 * c, 1);
  auto clear_sums = [&] {
    for (int i = lane; i < kRWs * 16 / 4; i += 32) reinterpret_cast<float4*>(&ys[0][0])[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  };
  if constexpr (kWRows <= 64) clear_sums();  // at 96 and 128 rows the sums are cleared once the union is built (below): it was built in their place
  // NCH 1 and F2: the union's part 1 (the bitmap) first; the first unit is asked for before part 2
  [[maybe_unused]] uint32_t cw = 0;  // NCH 1: this lane's code word min(lane, 9) of the routed unit being computed (loaded a unit ahead)
  [[maybe_unused]] int ids[NCH == 1 || kF2 ? down_turns<kNT>() : 1];
  if constexpr (NCH == 1 || kF2) build_union_d1<kNT>(U, UW, a, M, ids);  // its __syncthreads also publish the barriers and zeros
  else {
    build_union_w(U, UW, a, M);  // the router finished before moe_up let this grid start; its __syncthreads also publish the barriers and zeros
    if constexpr (kWRows > 64) {
      clear_sums();  // the build is done with the memory it used (its last barrier): the sums take it
      __syncwarp();
    }
  }
  // unit ui of the tile: F2 the shared half-units 0 and 1, then the routed experts; otherwise the routed experts, then the shared ones
  auto is_sh = [&](int ui) { return kF2 ? ui < 2 : ui >= U.n; };
  auto routed = [&](int ui) { return kF2 ? ui - 2 : ui; };  // a routed unit's place in the union's order
  auto half = [&](int ui) { return kF2 ? ui : ui - U.n; };  // a shared unit's half (its 8 output columns: 8 x half ..)
  auto expert = [&](int ri) { return U.id[CTL == 1 ? U.n - 1 - ri : ri]; };  // the expert of the routed unit ri in that order
  // NCH 1: the code words of routed expert e's tile (word min(lane, 9): lanes 0-8 the 9 steps' words, 9 and up the flags)
  auto code_word = [&](size_t e) { return ldg_stream32(a.w.c2.code + (e * kT2 + tile) * kB2 + min(lane, kP2)); };
  // NCH 1: the unit's weights, one copy of 4,608 bytes (the test control FX 4: 16 bytes short, the last 16 bytes of the stage keep
  // what they held, and the barrier is told the same count)
  auto issue1 = [&](const uint8_t* wp) {
    constexpr uint32_t kBytes = S::kChunk - ((FX & 4) ? 16 : 0);
    mbar_expect_tx(bar0, kBytes);
    cp_bulk(stg0, wp, kBytes, bar0);
    mbar_arrive(bar0);
  };
  // one lane: unit ui's stages requested
  auto issue = [&](int ui) {
    const bool sh = is_sh(ui);
    const uint8_t *wp, *ep = nullptr;
    if (!sh) {
      const size_t e = expert(routed(ui));
      wp = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512);
      ep = CS ? reinterpret_cast<const uint8_t*>(a.w.c2.code + (e * kT2 + tile) * kB2) : a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32);
    } else {
      wp = a.w.sh_w2 + (size_t)(2 * tile + half(ui)) * 8 * kInter;
    }
    if constexpr (NCH == 1) {
      issue1(wp);
    } else {
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const uint32_t bar = bar0 + 8 * c, st = stg0 + c * S::kStage;
        const uint32_t ex = sh ? 0u : CS ? (c == 0 ? (uint32_t)S::kEx : 0u) : (uint32_t)S::kEx;
        mbar_expect_tx(bar, S::kChunk + ex);
        cp_bulk(st, wp + c * S::kChunk, S::kChunk, bar);
        if (ex) cp_bulk(st + S::kChunk, ep + (CS ? 0 : c * S::kEx), ex, bar);
        mbar_arrive(bar);
      }
    }
  };
  if constexpr (NCH == 1) {
    const int id0 = union_first_id(UW);  // the first unit's expert: the lowest id (a union is never empty)
    if (elect_one_sync()) issue1(a.w.w2 + (size_t)id0 * kW2 + (size_t)tile * (kP2 * 512));
    cw = code_word((size_t)id0);
    build_union_d2(U, UW, M, ids);
    if constexpr (kWRows > 64) {
      clear_sums();
      __syncwarp();
    }
  } else {
    if constexpr (kF2) {  // shared half-unit 0 (no union in its address) asked for before part 2, which runs under its fetch
      if (lane == 0 && tile < kDim / 16) issue(0);
      build_union_d2<kNT>(U, UW, M, ids);
      if constexpr (kWRows > 64) {
        clear_sums();
        __syncwarp();
      }
    }
#if DSK_WIDE_ROWS > 96
    if (kWB != 4 && tile >= kDim / 16) {  // form 2's last block: a warp past the tiles helped build the union and stops here
      pdl_wait();
      pdl_launch_dependents();
      return;
    }
#endif
    if constexpr (!kF2)
      if (lane == 0) issue(0);
  }
  const int nu = U.n + 2;  // this tile's units: the routed experts and the shared half-units 0 and 1 (F2: those first)
  pdl_wait();  // the activations (hq, hs) come from moe_up; the weights above do not wait for it
  pdl_launch_dependents();
  for (int ui = 0; ui < nu; ++ui) {
    const bool sh = is_sh(ui);
    // ---- drain: the unit's weights (and scales) from its stages into registers
    uint4 b[kP2];
    uint32_t s[kP2] = {}, x = 0, y = 0, fi = 0;
    [[maybe_unused]] uint32_t z = 0, v = 0;  // F3: the unit's raw groups 4..7 (as y: group lane / 8, word lane % 8) and its ninth
#pragma unroll
    for (int c = 0; c < NCH; ++c) mbar_wait(bar0 + 8 * c, (uint32_t)ui & 1u);
#pragma unroll
    for (int p = 0; p < kP2; ++p) {
      if constexpr (NCH == 1) b[p] = *reinterpret_cast<const uint4*>(stg + p * 512 + lane * 16);
      else b[p] = *reinterpret_cast<const uint4*>(stg + (p / 3) * S::kStage + (p % 3) * 512 + lane * 16);
    }
    if (!sh) {
      if constexpr (NCH == 1) {
        // the unit's code words are in `cw` (loaded a unit ahead); they are read below the next unit's request
      } else if constexpr (CS) {
        x = *reinterpret_cast<const uint32_t*>(stg + S::kChunk + 4 * min(lane, kP2 - 1));
        fi = *reinterpret_cast<const uint32_t*>(stg + S::kChunk + 4 * kP2);
      } else {
#pragma unroll
        for (int p = 0; p < kP2; ++p) s[p] = *reinterpret_cast<const uint32_t*>(stg + (p / 3) * S::kStage + S::kChunk + (p % 3) * 32 + g * 4);
      }
    }
    // every lane's reads of the stages are in registers: fence them against the async proxy, then lane 0 refills the stages
    fence_proxy_async_smem();
    __syncwarp();
    if constexpr (NCH == 1) {
      if (ui + 1 < nu) {
        if (elect_one_sync()) issue(ui + 1);
        // the unit's code words, below the request so that the next unit's copy is not held behind the look-ahead load's landing: step p's
        // for lane p (lanes past 8: step 8's), the flags; then the next routed unit's code words (the control FX 2 loads this unit's again)
        if (!sh) {
          x = __shfl_sync(0xffffffffu, cw, min(lane, kP2 - 1));
          fi = __shfl_sync(0xffffffffu, cw, kP2);
        }
        if (ui + 1 < U.n) cw = code_word((size_t)expert((FX & 2) ? ui : ui + 1));
      }
    } else {
      if (lane == 0 && ui + 1 < nu) issue(ui + 1);
    }
    // ---- the scales that keep their plain loads
    const int u = sh ? 0 : (CTL == 1 ? U.n - 1 - routed(ui) : routed(ui));
    const size_t e = sh ? 0 : (size_t)U.id[u];
    const uint8_t* srb = sh ? nullptr : a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32);  // the tile's raw scales
    if (sh) {
      const uint16_t* sr = reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2);
      if constexpr (CS) {
        x = __ldg(sr + min(lane, kP2 - 1));
      } else {
#pragma unroll
        for (int p = 0; p < kP2; ++p) s[p] = __ldg(sr + p);
      }
    } else if constexpr (CS) {
      uint32_t f = fi;  // code_load_down's raw-group load: group lane / 8 of the flagged ones, word lane % 8
      if (f) {
        const int r = lane >> 3;
        if (r > 0) f &= f - 1;
        if (r > 1) f &= f - 1;
        if (r > 2) f &= f - 1;
        if (f) y = ldg_stream32(srb + (__ffs(f) - 1) * 32 + (lane & 7) * 4);
        if constexpr (kF3) {
          if (__popc(fi) > 4) {  // warp-uniform: the groups past the fourth, 4 + lane / 8 (the control FX 256: one later), and the ninth
            f &= f - 1, f &= f - 1, f &= f - 1, f &= f - 1;
            if constexpr ((FX & 256) != 0) f &= f - 1;
            if (f) z = ldg_stream32(srb + (__ffs(f) - 1) * 32 + (lane & 7) * 4);
            if (__popc(fi) == kP2) v = ldg_stream32(srb + (kP2 - 1) * 32 + (lane & 7) * 4);  // all nine flagged: the ninth is step 8's
          }
        }
      }
    }
    // ---- compute: k_moe_down_rg's comp, the outputs added into the tile's sums (F2: a shared half-unit's into y)
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
    const int col = sh ? 8 * half(ui) + 2 * t : 2 * t;  // the shared expert: one 8-column half per unit
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += kMaxRows) {
      float c[2][4] = {};
      const int sa = s0 + g, sb = sa + 8;
      const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
      const int pa = live ? (sh ? kWPicks + sa : U.pk[o0 + sa]) : 0, pb = live2 ? (sh ? kWPicks + sb : U.pk[o0 + sb]) : 0;
      const int ko = sh ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
      const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
      const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
      const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
      if constexpr (kD2) {
        // the pass's 9 steps' activation loads (4 words and the two scale bytes as one 16-bit word a step) all issued before its first MMA
        uint2 av[kP2][2], av2[kP2][2];
        uint32_t sw[kP2];
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint32_t sf[2];
          act_frag2w(av[p], av2[p], sf, arow, arow2, srowm, p, live, live2, slive);
          sw[p] = sf[0];
        }
        if (!sh) {
          // k_moe_up_rg's form 3: the scale words go whole to the MMA, its byte selectors picking each block's byte (the activation's
          // 0 / 1, the weights' 0..3): the operands are the bytes act_frag2 and the shifts gave
          constexpr uint16_t kA0 = (FX & 8) ? 1 : 0, kA1 = (FX & 8) ? 0 : 1;
          auto step = [&](int p, uint32_t sc) {
            uint32_t lx, hx, ly, hy, lz, hz, lw, hw;
            e2m1x8_split(b[p].x, lx, hx);
            e2m1x8_split(b[p].y, ly, hy);
            e2m1x8_split(b[p].z, lz, hz);
            e2m1x8_split(b[p].w, lw, hw);
            mma_e4m3_e2m1_sel(c[0], av[p][0].x, av2[p][0].x, av[p][0].y, av2[p][0].y, lx, hx, sw[p], kA0, sc, 0);
            mma_e4m3_e2m1_sel(c[0], av[p][1].x, av2[p][1].x, av[p][1].y, av2[p][1].y, ly, hy, sw[p], kA1, sc, 1);
            mma_e4m3_e2m1_sel(c[1], av[p][0].x, av2[p][0].x, av[p][0].y, av2[p][0].y, lz, hz, sw[p], kA0, sc, 2);
            mma_e4m3_e2m1_sel(c[1], av[p][1].x, av2[p][1].x, av[p][1].y, av2[p][1].y, lw, hw, sw[p], kA1, sc, 3);
          };
          if constexpr (kF3) code_steps_down_r(fi, x, y, z, v, g, a.w.c2.base4, step);
          else code_steps_down(fi, x, y, g, a.w.c2.base4, srb, step);
        } else {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint32_t sfa[2] = {sw[p] & 0xFFu, sw[p] >> 8};  // the two scale bytes (127 in both for a dead row)
            mma8h(c[0], av[p], av2[p], sfa, b[p], __shfl_sync(~0u, x, p), lo);
          }
        }
      } else if (!sh) {
        auto step = [&](int p, uint32_t sc) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
          mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
        };
        if constexpr (CS) {
          code_steps_down(fi, x, y, g, a.w.c2.base4, srb, step);
        } else {
#pragma unroll
          for (int p = 0; p < kP2; ++p) step(p, s[p]);
        }
      } else {
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, b[p], CS ? __shfl_sync(~0u, x, p) : s[p], lo);
        }
      }
      const int ma = sh ? sa : pa / kTopK, mb = sh ? sb : pb / kTopK;  // the slots' rows
      auto add2 = [&](int m, int cc, float v0, float v1) {
        float2* q = reinterpret_cast<float2*>(&ys[m][cc]);
        float2 o = *q;
        o.x += CTL == 2 ? v0 : __bfloat162float(__float2bfloat16_rn(v0));
        o.y += CTL == 2 ? v1 : __bfloat162float(__float2bfloat16_rn(v1));
        *q = o;
      };
      // F2: a shared half-unit's two outputs of row m, rounded as add2 rounds them, into y's cells (added to the sums at the end)
      auto put2 = [&](int m, int cc, float v0, float v1) {
        *reinterpret_cast<float2*>(&a.y[(size_t)m * kDim + 16 * tile + cc]) =
            make_float2(__bfloat162float(__float2bfloat16_rn(v0)), __bfloat162float(__float2bfloat16_rn(v1)));
      };
      if (live) {
        if (kF2 && sh) put2(ma, col, c[0][0], c[0][1]);
        else add2(ma, col, c[0][0], c[0][1]);
        if (!sh) add2(ma, col + 8, c[1][0], c[1][1]);
      }
      if (live2) {
        if (kF2 && sh) put2(mb, col, c[0][2], c[0][3]);
        else add2(mb, col, c[0][2], c[0][3]);
        if (!sh) add2(mb, col + 8, c[1][2], c[1][3]);
      }
    }
    __syncwarp();  // this unit's sums (F2: its cells of y) are visible to every lane before the next unit or the end reads them
  }
  if constexpr (kF2) {
    // y = the routed sums + the shared expert's outputs y holds: add2's last add (the sum first), a float4 of a row's 16 columns a lane;
    // a batch of y's cells read before any is written. The control FX 128 writes the sums alone.
    constexpr int kBatch = 8;
    for (int i0 = lane; i0 < M * 4; i0 += 32 * kBatch) {
      float4 h[kBatch];
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        const int i = i0 + 32 * k;
        if (i < M * 4) h[k] = *reinterpret_cast<const float4*>(&a.y[(size_t)(i >> 2) * kDim + 16 * tile + 4 * (i & 3)]);
      }
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        const int i = i0 + 32 * k;
        if (i < M * 4) {
          float4 o = *reinterpret_cast<const float4*>(&ys[i >> 2][4 * (i & 3)]);
          if constexpr ((FX & 128) == 0) o.x += h[k].x, o.y += h[k].y, o.z += h[k].z, o.w += h[k].w;
          *reinterpret_cast<float4*>(&a.y[(size_t)(i >> 2) * kDim + 16 * tile + 4 * (i & 3)]) = o;
        }
      }
    }
  } else {
    for (int i = lane; i < M * 16; i += 32) a.y[(size_t)(i >> 4) * kDim + 16 * tile + (i & 15)] = ys[i >> 4][i & 15];
  }
}

// natural [N][K/2] packed e2m1 + [N][K/32] scales -> [N/16][K/64][32 lanes][16 B] + [N/16][K/64][8][4 B]
__global__ void k_tile_fp4(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, uint8_t* __restrict__ wt,
                           uint8_t* __restrict__ st, int N, int K) {
  const int KB = K / 32, P = K / 64;
  const size_t n = (size_t)N / 16 * P * 32;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int lane = i % 32, g = lane / 4, t = lane % 4;
    const size_t p = i / 32 % P, n16 = i / 32 / P;
    uint32_t v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const size_t row = n16 * 16 + g + 8 * (j >> 1), blk = 2 * p + (j & 1);
      v[j] = *reinterpret_cast<const uint32_t*>(w + row * (K / 2) + blk * 16 + 4 * t);
    }
    reinterpret_cast<uint4*>(wt)[i] = make_uint4(v[0], v[1], v[2], v[3]);
    if (t == 0) {
      uint32_t sv = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const size_t row = n16 * 16 + g + 8 * (j >> 1), blk = 2 * p + (j & 1);
        sv |= (uint32_t)s[row * KB + blk] << (8 * j);
      }
      reinterpret_cast<uint32_t*>(st)[(n16 * P + p) * 8 + g] = sv;
    }
  }
}

// scale_code: the values' histogram (n % 4 == 0)
__global__ void k_scale_hist(const uint8_t* __restrict__ s, size_t n, unsigned long long* __restrict__ hist) {
  __shared__ unsigned int h[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
  __syncthreads();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(s)[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) atomicAdd(&h[v >> 8 * j & 0xFFu], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (h[i]) atomicAdd(&hist[i], (unsigned long long)h[i]);
}

// scale_code: thread = (tile, flag word f): the code words of steps 32f .. 32f + 31 of an L3 tile [P][8 g][4 j]
// and their flags; code zeroed before. coded: the groups in {base, base + 1}.
__global__ void k_scale_code(const uint8_t* __restrict__ s, size_t tiles, int P, uint32_t base, uint32_t* __restrict__ code,
                             unsigned long long* __restrict__ coded) {
  const int FW = (P + 31) / 32;
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  unsigned n = 0;
  if (i < tiles * FW) {
    const size_t t = i / FW;
    const int f = (int)(i % FW);
    uint32_t* blk = code + t * code_block_words(P);
    uint32_t fl = 0;
    for (int p = 32 * f; p < P && p < 32 * f + 32; ++p) {
      const uint4* gp = reinterpret_cast<const uint4*>(s + (t * P + p) * 32);
      const uint4 x = gp[0], y = gp[1];
      const uint32_t wv[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
      uint32_t cw = 0;
      bool in = true;
#pragma unroll
      for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t v = wv[g] >> 8 * j & 0xFFu;
          in = in && (v == base || v == base + 1);
          cw |= (v - base & 1u) << (8 * j + g);
        }
      if (in) blk[p] = cw, ++n;
      else fl |= 1u << (p - 32 * f);
    }
    blk[P + f] = fl;
  }
  n += __shfl_xor_sync(0xffffffffu, n, 16);
  n += __shfl_xor_sync(0xffffffffu, n, 8);
  n += __shfl_xor_sync(0xffffffffu, n, 4);
  n += __shfl_xor_sync(0xffffffffu, n, 2);
  n += __shfl_xor_sync(0xffffffffu, n, 1);
  if ((threadIdx.x & 31) == 0 && n) atomicAdd(coded, (unsigned long long)n);
}

template <class F>
int resident_ctas(F kernel, int threads, size_t smem) {
  int n = 0, sms = 0, dev = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, smem));
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  return n * sms;
}

template <int NT, int WK, int KU, bool CC = false, int RB = kLowRows, bool SEL = false>
void launch_up(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  static_assert(!SEL || RB != kLowRows, "the selector step is built for the 9..16-row kernel only");
  constexpr int threads = 32 * (4 / NT) * WK;
  // the builds that read the scale code (when the weights carry it): the engine's, variant 0 up to 8 rows
  // and 4 above (up16)
  constexpr bool kCs = !CC && (RB == kLowRows ? NT == 1 && WK == 4 && KU == 4 : NT == 2 && WK == 4 && KU == 2);
  constexpr auto kernel = [] {
    if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC>;
    else return k_moe_up_r16<NT, WK, KU, false, SEL>;
  }();
  constexpr auto kernel_cs = [] {
    if constexpr (!kCs) return kernel;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true>;
    else return k_moe_up_r16<NT, WK, KU, true, SEL>;
  }();
  const bool cs = kCs && p.w.c1.code && p.w.c3.code;
  static const int resident = resident_ctas(kernel, threads, 0);
  static const int resident_cs = resident_ctas(kernel_cs, threads, 0);
  const int max_tasks = kJB * (1 + kTopK * p.M);
  int grid = cfg.up_grid > 0 ? cfg.up_grid : cs ? resident_cs : resident;
  grid = grid < max_tasks ? grid : max_tasks;
  launch_pdl(cs ? kernel_cs : kernel, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
}

template <int W, int R, int RB = kLowRows>
void launch_down(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  if constexpr (RB == kLowRows) {
    // the builds that read the scale code: the engine's (variant 2 at one row, 4 above)
    constexpr bool kCs = (W == 4 && R == 1) || (W == 16 && R == 4);
    constexpr auto kernel_cs = [] {
      if constexpr (kCs) return k_moe_down<W, R, true>;
      else return k_moe_down<W, R>;
    }();
    const size_t smem = (size_t)(kTopK * p.M + 1) * p.M * 16 * R * sizeof(__nv_bfloat16);
    static bool attr = false;
    if (!attr) {
      const int most = (kLowRows * kTopK + 1) * kLowRows * 16 * R * sizeof(__nv_bfloat16);
      CUDA_CHECK(cudaFuncSetAttribute(k_moe_down<W, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      CUDA_CHECK(cudaFuncSetAttribute(kernel_cs, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      attr = true;
    }
    launch_pdl_co(kCs && p.w.c2.code ? kernel_cs : k_moe_down<W, R>, dim3(kDim / 16 / R), dim3(32 * W), smem, st,
                  cfg.pdl, cfg.carveout, p);
  } else {
    constexpr bool kCs = W == 8 && R == 4;  // the engine's (down16 2)
    constexpr auto kernel_cs = [] {
      if constexpr (kCs) return k_moe_down_r16<W, R, true>;
      else return k_moe_down_r16<W, R>;
    }();
    launch_pdl(kCs && p.w.c2.code ? kernel_cs : k_moe_down_r16<W, R>, dim3(kDim / 16 / R), dim3(32 * W), 0, st, cfg.pdl,
               p);
  }
}

}  // namespace

void tile_fp4(const uint8_t* w, const uint8_t* s, uint8_t* wt, uint8_t* st_, int N, int K, cudaStream_t st) {
  if (N % 16 || K % 64) die("tile_fp4: N=%d K=%d", N, K);
  k_tile_fp4<<<1024, 256, 0, st>>>(w, s, wt, st_, N, K);
  CUDA_CHECK(cudaGetLastError());
}

size_t scale_code_words(int E, int N, int KB) { return (size_t)E * (N / 16) * code_block_words(KB / 2); }

double scale_code(const uint8_t* s, int E, int N, int KB, uint32_t* code, int* base, cudaStream_t st) {
  if (E < 1 || N % 16 || KB % 2) die("scale_code: E=%d N=%d KB=%d", E, N, KB);
  const size_t n = (size_t)E * N * KB, tiles = (size_t)E * (N / 16);
  const int P = KB / 2;
  unsigned long long* d;  // [256] the histogram, [256] the groups coded
  CUDA_CHECK(cudaMalloc(&d, 257 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemsetAsync(d, 0, 257 * sizeof(unsigned long long), st));
  k_scale_hist<<<256, 256, 0, st>>>(s, n, d);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long h[257];
  CUDA_CHECK(cudaMemcpyAsync(h, d, 256 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  int b0 = 0;
  for (int v = 1; v < 256; ++v)
    if (h[v] > h[b0]) b0 = v;
  const int b = b0 > 0 && h[b0 - 1] > (b0 < 255 ? h[b0 + 1] : 0ull) ? b0 - 1 : b0;  // {b, b + 1}: wfix's pair
  CUDA_CHECK(cudaMemsetAsync(code, 0, scale_code_words(E, N, KB) * 4, st));
  const size_t threads = tiles * ((P + 31) / 32);
  k_scale_code<<<(unsigned)((threads + 255) / 256), 256, 0, st>>>(s, tiles, P, (uint32_t)b, code, d + 256);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h + 256, d + 256, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d));
  *base = b;
  return (double)h[256] / (double)(tiles * P);
}

size_t moe_workspace_bytes() { return kCtrOff + 2 * sizeof(int); }

namespace {

// DSK_DOWN16 (unset or 0: off): 1 runs k_moe_down_t16 (all nine steps' activations asked for together, down16 5)
// in down16 2's place (k_moe_down_r16<8, 4>, the engine's), 3 the same kernel asking for three steps at a time (down16 8). The down16
// it gives, or 0. Read once; anything else dies.
int down_t16() {
  static const int v = [] {
    const char* e = getenv("DSK_DOWN16");
    if (e && e[0] && strcmp(e, "0") && strcmp(e, "1") && strcmp(e, "3"))
      die("DSK_DOWN16=%s: 0 (k_moe_down_r16), 1 (k_moe_down_t16, nine steps) or 3 (three)", e);
    const int d = !e || !e[0] || e[0] == '0' ? 0 : e[0] == '1' ? 5 : 8;
    if (d) fprintf(stderr, "moe: DSK_DOWN16=%s: the experts' down kernel of steps of 9..16 rows with one warp a tile (down16 %d)\n", e, d);
    return d;
  }();
  return v;
}

// DSK_SEL16 (unset or 0: off): 1 runs up16 5 (k_moe_up_r16<2, 4, 2> with the selector step, act16 / mma16) in up16 4's place (the
// engine's). The down kernel of these steps already has that step (k_moe_down_t16, DSK_DOWN16=1). Read once; anything else dies.
bool sel16() {
  static const bool on = [] {
    const char* e = getenv("DSK_SEL16");
    if (e && e[0] && strcmp(e, "0") && strcmp(e, "1")) die("DSK_SEL16=%s: 0 (up16 4) or 1 (up16 5, the selector step)", e);
    const bool u = e && e[0] == '1';
    if (u) fprintf(stderr, "moe: DSK_SEL16=1: the experts' up kernel of steps of 9..16 rows with selector MMAs and 16-bit scale loads (up16 5)\n");
    return u;
  }();
  return on;
}

// host calls of up16 5 (the tests' proof that the selector step ran; a captured graph counts its capture only)
static size_t g_up16_sel_launches = 0;
// 9..16 rows: MoeCfg::up16/down16 pick from these (tensor cores; the builds that keep to their registers)
void run_moe16(const Params& p, MoeCfg cfg, cudaStream_t st) {
  if (cfg.up16 == 4 && sel16()) cfg.up16 = 5;
  if (cfg.down16 == 2 && down_t16()) cfg.down16 = down_t16();
  if (cfg.down16 >= 5 && !p.w.c2.code) cfg.down16 = 2;  // k_moe_down_t16 reads the scale code only
  if (cfg.phases & 1) switch (cfg.up16) {
    case 0: launch_up<1, 4, 2, false, kMaxRows>(p, cfg, st); break;
    case 1: launch_up<2, 4, 4, false, kMaxRows>(p, cfg, st); break;
    case 2: launch_up<4, 8, 2, false, kMaxRows>(p, cfg, st); break;
    case 3: launch_up<2, 8, 1, false, kMaxRows>(p, cfg, st); break;
    case 4: launch_up<2, 4, 2, false, kMaxRows>(p, cfg, st); break;
    case 5: launch_up<2, 4, 2, false, kMaxRows, true>(p, cfg, st), ++g_up16_sel_launches; break;  // 4 with the selector step
    default: die("moe: up16 variant %d", cfg.up16);
  }
  if (cfg.phases & 2) switch (cfg.down16) {
    case 0: launch_down<16, 2, kMaxRows>(p, cfg, st); break;
    case 1: launch_down<8, 2, kMaxRows>(p, cfg, st); break;
    case 2: launch_down<8, 4, kMaxRows>(p, cfg, st); break;
    case 3: launch_down<8, 1, kMaxRows>(p, cfg, st); break;
    case 4: launch_down<4, 1, kMaxRows>(p, cfg, st); break;
    case 5: launch_pdl(k_moe_down_t16<0, kP2>, dim3(kDim / 16 / 4), dim3(128), 0, st, cfg.pdl, p); break;
    case 6: launch_pdl(k_moe_down_t16<1, kP2>, dim3(kDim / 16 / 4), dim3(128), 0, st, cfg.pdl, p); break;  // the tests' control
    case 8: launch_pdl(k_moe_down_t16<0, 3>, dim3(kDim / 16 / 4), dim3(128), 0, st, cfg.pdl, p); break;
    default: die("moe: down16 variant %d", cfg.down16);
  }
}

void run_moe(const Params& p, MoeCfg cfg, cudaStream_t st) {
  if (p.M > kLowRows) return run_moe16(p, cfg, st);
  if (cfg.phases & 1) switch (cfg.up) {
    case 0: launch_up<1, 4, 4>(p, cfg, st); break;
    case 1: launch_up<2, 4, 4>(p, cfg, st); break;
    case 2: launch_up<1, 8, 4>(p, cfg, st); break;
    case 3: launch_up<2, 8, 2>(p, cfg, st); break;
    case 4: launch_up<4, 8, 2>(p, cfg, st); break;
    case 5: launch_up<1, 4, 8>(p, cfg, st); break;
    case 6: launch_up<1, 4, 2, true>(p, cfg, st); break;  // CUDA cores
    case 7: launch_up<2, 8, 1, true>(p, cfg, st); break;
    case 8: launch_up<4, 8, 1, true>(p, cfg, st); break;
    case 9: launch_up<1, 8, 2, true>(p, cfg, st); break;
    default: die("moe: up variant %d", cfg.up);
  }
  if (cfg.phases & 2) switch (cfg.down) {
    case 0: launch_down<8, 1>(p, cfg, st); break;
    case 1: launch_down<8, 2>(p, cfg, st); break;
    case 2: launch_down<4, 1>(p, cfg, st); break;
    case 3: launch_down<16, 2>(p, cfg, st); break;
    case 4: launch_down<16, 4>(p, cfg, st); break;
    default: die("moe: down variant %d", cfg.down);
  }
}

}  // namespace

void moe(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
         float* y, MoeCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kMaxRows) die("moe: M=%d", M);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + moe_hs_offset(M), y};
  p.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kCtrOff) : nullptr;
  run_moe(p, cfg, st);
}

int moe_down16_attrs(int down16, int* regs, size_t* smem_bytes, size_t* local_bytes) {
  if (down16 != 2 && down16 != 5 && down16 != 8) die("moe_down16_attrs(%d): 2, 5 or 8", down16);
  int occ = 0;
  cudaFuncAttributes fa{};
  if (down16 == 5) {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_t16<0, kP2>, 128, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_t16<0, kP2>));
  } else if (down16 == 8) {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_t16<0, 3>, 128, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_t16<0, 3>));
  } else {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_r16<8, 4, true>, 256, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_r16<8, 4, true>));
  }
  *regs = fa.numRegs, *smem_bytes = fa.sharedSizeBytes, *local_bytes = fa.localSizeBytes;
  return occ;
}

size_t moe_rows_workspace_bytes() { return (size_t)(kWPicks + kWRows) * (kInter + kJB); }

// The shared expert's activations moe_rows left in ws: row m's quantised h at hq + m * kInter, its scales at hs + m * kJB.
void moe_rows_shared(void* ws, const uint8_t** hq, const uint8_t** hs) {
  const uint8_t* b = static_cast<const uint8_t*>(ws);
  *hq = b + (size_t)kWPicks * kInter;
  *hs = b + (size_t)(kWPicks + kWRows) * kInter + (size_t)kWPicks * kJB;
}

#if DSK_WIDE_ROWS > 96
// A 128 build's k_moe_down_ra by the call's rows: up to 96 the 96-row form (static memory, two blocks an SM), 97 to 128 the 128-row form,
// whose block is the launch's dynamic memory, which that kernel is allowed to take once per instantiation.
int down128_warps();
static size_t g_down2_launches = 0;  // form 2's launches (dsk::down128_form2_launches); the first one prints the start line
static void down2_launched() {
  if (!g_down2_launches++) fprintf(stderr, "moe: the down kernel of 97 to 128 rows in 7 warps a block (DSK_DOWN128=7), first launch\n");
}
template <bool CS, int NCH, int CTL, int FX = 0>
static void launch_down_ra(dim3 grid, dim3 block, cudaStream_t st, bool pdl, const Params& p) {
  if constexpr (NCH == 3)
    if (p.M > kMidWideRows && down128_warps() == kDown2Warps) {  // form 2 (DSK_DOWN128=7): 7 warps a block
      down2_launched();
      constexpr size_t kDyn = sizeof(DownRaSmem<CS, NCH, CTL, kWRows, kDown2Warps>);
      static const bool attr = [] {
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_down_ra<CS, NCH, CTL, FX, kWRows, kDown2Warps>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)kDyn));
        return true;
      }();
      (void)attr;
      launch_pdl(k_moe_down_ra<CS, NCH, CTL, FX, kWRows, kDown2Warps>, dim3((kDim / 16 + kDown2Warps - 1) / kDown2Warps),
                 dim3(32 * kDown2Warps), kDyn, st, pdl, p);
      return;
    }
  if (p.M > kMidWideRows) {
    constexpr size_t kDyn = sizeof(DownRaSmem<CS, NCH, CTL, kWRows>);
    static const bool attr = [] {
      CUDA_CHECK(cudaFuncSetAttribute(k_moe_down_ra<CS, NCH, CTL, FX, kWRows>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDyn));
      return true;
    }();
    (void)attr;
    launch_pdl(k_moe_down_ra<CS, NCH, CTL, FX, kWRows>, grid, block, kDyn, st, pdl, p);
  } else {
    launch_pdl(k_moe_down_ra<CS, NCH, CTL, FX>, grid, block, 0, st, pdl, p);
  }
}
#define LAUNCH_DOWN_RA(...) launch_down_ra<__VA_ARGS__>(grid, block, st, pdl, p)
#else
#define LAUNCH_DOWN_RA(...) launch_pdl(k_moe_down_ra<__VA_ARGS__>, grid, block, 0, st, pdl, p)
#endif

static int g_down_async = -1;  // -1: not read yet
int moe_down_async() {
  if (g_down_async < 0) {
    const char* e = getenv("DSK_MOE_DOWN");
    if (!e || !e[0]) g_down_async = 0;
    else if (!strcmp(e, "0")) g_down_async = 0;
    else if (!strcmp(e, "1")) g_down_async = 1;
    else die("DSK_MOE_DOWN=%s: 0 (k_moe_down_rg) or 1 (k_moe_down_ra)", e);
  }
  return g_down_async;
}
void set_moe_down_async(int v) {
  if (v < 0 || v > 3) die("set_moe_down_async(%d): 0..3", v);
  g_down_async = v;
}
// The 128-row form of k_moe_down_ra (calls of 97 to 128 rows, NCH 3): DSK_DOWN128=4 (form 1, the default: 4 warps a block) or 7 (form 2:
// 7 warps a block); the same bits. Read once, at the first call; the setter is for tests. A build of 96 rows or fewer has only its forms.
static int g_down128 = -1;
int down128_warps() {
  if (g_down128 < 0) {
    const char* e = getenv("DSK_DOWN128");
    if (!e || !e[0] || !strcmp(e, "4")) g_down128 = 4;
    else if (!strcmp(e, "7")) g_down128 = 7;
    else die("DSK_DOWN128=%s: 4 (form 1, 4 warps a block) or 7 (form 2, 7 warps a block)", e);
    // no line here: form 2 says so at its first launch (launch_down_ra), which DSGB10_DOWN_NCH=1 or a 96-row build never makes
  }
  return g_down128;
}
size_t down128_form2_launches() {
#if DSK_WIDE_ROWS > 96
  return g_down2_launches;
#else
  return 0;
#endif
}
void set_down128_warps(int v) {
  if (v != 4 && v != 7) die("set_down128_warps(%d): 4 or 7", v);
  g_down128 = v;
}
static int g_down_nch = -1;  // -1: not read yet
int moe_down_nch() {
  if (g_down_nch < 0) {
    const char* e = getenv("DSGB10_DOWN_NCH");
    if (!e || !e[0]) g_down_nch = 3;
    else if (!strcmp(e, "3")) g_down_nch = 3;
    else if (!strcmp(e, "1")) g_down_nch = 1;
    else if (!strcmp(e, "4")) g_down_nch = 4;
    else die("DSGB10_DOWN_NCH=%s: 3 (a unit's weights in three bulk copies, today's), 1 (one copy) or 4 (three copies, the pass's operand forms)", e);
  }
  return g_down_nch;
}
void set_moe_down_nch(int v) {
  if (v != 1 && v != 3 && v != 4) die("set_moe_down_nch(%d): 1, 3 or 4", v);
  g_down_nch = v;
}
// DSK_DOWN_F2 / DSK_DOWN_F3 (each 0 or 1, unset 0; anything else dies; read once, at the first call): bit 0 F2, bit 1 F3 of the NCH 4 form
// (k_moe_down_ra's FX 32 / 64). The setter (tests) also takes the controls: 4 | 1 (F2 with the shared outputs never added), 8 | 2 (F3
// with the group after the right one), which must give other bits.
static int g_down_f = -1;  // -1: not read yet
static size_t g_down_f_launches[4] = {0, 0, 0, 0};
static int down_f_env(const char* name) {
  const char* e = getenv(name);
  if (!e || !e[0] || !strcmp(e, "0")) return 0;
  if (!strcmp(e, "1")) return 1;
  die("%s=%s: 0 or 1", name, e);
}
int moe_down_f() {
  if (g_down_f < 0) {
    g_down_f = down_f_env("DSK_DOWN_F2") | 2 * down_f_env("DSK_DOWN_F3");
    if (g_down_f)
      fprintf(stderr, "moe: the down kernel's NCH 4 form with%s%s (DSK_DOWN_F2=%d DSK_DOWN_F3=%d)\n",
              g_down_f & 1 ? " the shared half-units first" : "", g_down_f & 2 ? " a unit's raw scale groups in one batch" : "", g_down_f & 1,
              g_down_f >> 1 & 1);
  }
  return g_down_f;
}
void set_moe_down_f(int v) {
  if (v != 0 && v != 1 && v != 2 && v != 3 && v != 5 && v != 10) die("set_moe_down_f(%d): 0..3, 5 or 10", v);
  g_down_f = v;
}
size_t moe_down_f_launches(int f) { return f >= 0 && f < 4 ? g_down_f_launches[f] : 0; }
size_t moe_up16_sel_launches() { return g_up16_sel_launches; }
#ifdef DSK_DOWNFIX_TEST
// Test hooks of k_moe_down_ra's NCH 1 (tests/test_moedown.cu); compiled only into that binary (DSK_DOWNFIX_TEST), never into the engine.
static int g_downfix_fx = 1;
// FX of the NCH 1 launch: 0 one copy and the code words a unit ahead (step 1), 1 and the pass's operand forms (the engine's NCH 1), the
// controls that must give other bits: 2 / 3 the code words of the unit in place of its next one (on 0 / 1), 4 / 5 a copy 16 bytes short,
// 9 the activation scale selectors swapped (on 1). With DSGB10_DOWN_NCH=4 (three copies and the pass's operand forms) only 1 and 9 count:
// 9 is its control, any other value launches 1.
void moedown_set_fx(int fx) {
  if (fx != 0 && fx != 1 && fx != 2 && fx != 3 && fx != 4 && fx != 5 && fx != 9) die("moedown_set_fx(%d): 0 1 2 3 4 5 or 9", fx);
  g_downfix_fx = fx;
}
// k_moe_down_ra<true, nch, 0, fx>'s registers a thread, static shared bytes a block, local (stack) bytes a thread, and blocks an SM
// (nch 1: fx 0 or 1; nch 3: fx 1, the pass's operand forms on today's three copies)
int moedown_attrs(int nch, int fx, int* regs, size_t* smem_bytes, size_t* local_bytes) {
  int occ = 0;
  cudaFuncAttributes fa{};
  if (nch == 3) {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_ra<true, 3, 0, 1>, 128, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_ra<true, 3, 0, 1>));
    fx = -1;
  }
  switch (fx) {
    case -1: break;
    case 0:
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_ra<true, 1, 0, 0>, 128, 0));
      CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_ra<true, 1, 0, 0>));
      break;
    default:
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_ra<true, 1, 0, 1>, 128, 0));
      CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_ra<true, 1, 0, 1>));
      break;
  }
  *regs = fa.numRegs;
  *smem_bytes = fa.sharedSizeBytes;
  *local_bytes = fa.localSizeBytes;
  return occ;
}
#endif
static int g_up_form = -1;  // -1: not read yet
int moe_up_form() {
  if (g_up_form < 0) {
    const char* e = getenv("DSK_MOE_UPF");
    if (!e || !e[0]) g_up_form = 3;  // the served form
    else if (e[1] == 0 && e[0] >= '0' && e[0] <= '3') g_up_form = e[0] - '0';
    else die("DSK_MOE_UPF=%s: 0..3 (k_moe_up_rg's operand form)", e);
  }
  return g_up_form;
}
void set_moe_up_form(int v) {
  if (v < 0 || v > 3) die("set_moe_up_form(%d): 0..3", v);
  g_up_form = v;
}
// The NCH 4 form with F2 / F3 (f: 1, 2 or 3; the form of up to 96 rows in a wide build): blocks an SM, registers and local bytes a thread.
int moe_down_f_blocks_per_sm(int f, int* regs, size_t* local_bytes) {
  int occ = 0;
  cudaFuncAttributes fa{};
  auto get = [&](auto kernel) {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 128, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel));
  };
  switch (f) {
    case 1: get(k_moe_down_ra<true, 3, 0, 1 | 32>); break;
    case 2: get(k_moe_down_ra<true, 3, 0, 1 | 64>); break;
    case 3: get(k_moe_down_ra<true, 3, 0, 1 | 32 | 64>); break;
    default: die("moe_down_f_blocks_per_sm(%d): 1, 2 or 3", f);
  }
  *regs = fa.numRegs;
  *local_bytes = fa.localSizeBytes;
  return occ;
}
int moe_down_ra_blocks_per_sm(bool cs, int* regs, size_t* smem_bytes) {
  int occ = 0;
  cudaFuncAttributes fa{};
  if (cs) {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_ra<true, 3, 0>, 128, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_ra<true, 3, 0>));
  } else {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe_down_ra<false, 3, 0>, 128, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, k_moe_down_ra<false, 3, 0>));
  }
  *regs = fa.numRegs;
  *smem_bytes = fa.sharedSizeBytes;
  return occ;
}

// k_moe_down_rg's launch: at 96 and 128 rows its outputs (kDownRgDyn bytes) are dynamic shared memory, which the kernel is allowed to
// take once per instantiation.
template <bool CS>
static void launch_down_rg(const Params& p, cudaStream_t st, bool pdl) {
#if DSK_WIDE_ROWS > 64
  constexpr size_t kDownRgDyn = (size_t)2 * 8 * kWRows * 16 * sizeof(__nv_bfloat16);
  static const bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_moe_down_rg<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDownRgDyn));
    return true;
  }();
  (void)attr;
  launch_pdl(k_moe_down_rg<CS>, dim3(kDim / 16 / 4), dim3(256), kDownRgDyn, st, pdl, p);
#else
  launch_pdl(k_moe_down_rg<CS>, dim3(kDim / 16 / 4), dim3(256), 0, st, pdl, p);
#endif
}

void moe_rows(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
              float* y, cudaStream_t st, int gq, int phases) {
  if (M < 1 || M > kWRows) die("moe_rows: M=%d", M);
  if (phases < 1 || phases > 7) die("moe_rows: phases %d", phases);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + (size_t)(kWPicks + kWRows) * kInter, y};
  const bool raw = gq & 16;  // bit 16: the raw scales even when the weights carry their code
  gq &= 15;
  // gq 1 (DSGB10_NARROW_MOE): the one-group build of the up kernel, for calls that never hold a second group
  const bool one = gq == 1 && M <= kMaxRows && !raw && w.c1.code && w.c3.code && moe_up_form() == 3;
  if (gq != 2 && gq != 4) gq = M <= 2 * kMaxRows ? 2 : 4;
  const bool csu = !raw && w.c1.code && w.c3.code, csd = !raw && w.c2.code;
  static const int res[4] = {resident_ctas(k_moe_up_rg<2, false>, 256, 0), resident_ctas(k_moe_up_rg<4, false>, 256, 0),
                             resident_ctas(k_moe_up_rg<2, true>, 256, 0), resident_ctas(k_moe_up_rg<4, true>, 256, 0)};
  if (phases & 3) {
    p.part = phases & 3;
    const int max_tasks = kJB * ((p.part & 2 ? 1 : 0) + (p.part & 1 ? kTopK * M : 0));  // the part's tasks at most
    const int grid = std::min(res[(gq == 4) + 2 * csu], p.part == 3 ? kJB * (1 + kTopK * M) : max_tasks);
    // the shared expert's own launch has no earlier kernel of its stream to overlap with: no PDL
    const bool pdl = (p.part & 1) != 0;
    if (one) {
      static const int res1 = resident_ctas(k_moe_up_rg<1, true, 3>, 256, 0);
      launch_pdl(k_moe_up_rg<1, true, 3>, dim3(std::min(res1, p.part == 3 ? kJB * (1 + kTopK * M) : max_tasks)), dim3(256), 0, st, pdl, p);
    } else switch (4 * moe_up_form() + (gq == 4) + 2 * csu) {
      case 0: launch_pdl(k_moe_up_rg<2, false>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 1: launch_pdl(k_moe_up_rg<4, false>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 2: launch_pdl(k_moe_up_rg<2, true>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 3: launch_pdl(k_moe_up_rg<4, true>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 4: launch_pdl(k_moe_up_rg<2, false, 1>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 5: launch_pdl(k_moe_up_rg<4, false, 1>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 6: launch_pdl(k_moe_up_rg<2, true, 1>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 7: launch_pdl(k_moe_up_rg<4, true, 1>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 8: launch_pdl(k_moe_up_rg<2, false, 2>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 9: launch_pdl(k_moe_up_rg<4, false, 2>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 10: launch_pdl(k_moe_up_rg<2, true, 2>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 11: launch_pdl(k_moe_up_rg<4, true, 2>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 12: launch_pdl(k_moe_up_rg<2, false, 3>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 13: launch_pdl(k_moe_up_rg<4, false, 3>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      case 14: launch_pdl(k_moe_up_rg<2, true, 3>, dim3(grid), dim3(256), 0, st, pdl, p); break;
      default: launch_pdl(k_moe_up_rg<4, true, 3>, dim3(grid), dim3(256), 0, st, pdl, p); break;
    }
  }
  if (phases & 4) {  // alone (after the shared launch's join) it follows an event, not the up kernel: no PDL
    const bool pdl = (phases & 1) != 0;
    const int ra = moe_down_async();  // 1 k_moe_down_ra; 2 and 3 its test controls (CTL 1, 2)
    if (ra == 0) {
      if (csd) launch_down_rg<true>(p, st, pdl);
      else launch_down_rg<false>(p, st, pdl);
    } else {
      const dim3 grid(kDim / 16 / 4), block(128);
      switch (3 * csd + (ra - 1)) {
        case 0: LAUNCH_DOWN_RA(false, 3, 0); break;
        case 1: LAUNCH_DOWN_RA(false, 3, 1); break;
        case 2: LAUNCH_DOWN_RA(false, 3, 2); break;
        case 3:
          if (moe_down_nch() == 4) {  // three bulk copies and the pass's operand forms (DSGB10_DOWN_NCH=4)
            const int f = moe_down_f();
            if ((f & 1) && ((uintptr_t)y & 15)) die("moe_rows: DSK_DOWN_F2 needs y 16-byte aligned (%p)", (void*)y);
            ++g_down_f_launches[f & 3];
#ifdef DSK_DOWNFIX_TEST
            if (g_downfix_fx == 9) LAUNCH_DOWN_RA(true, 3, 0, 9);
            else
#endif
              switch (f) {
                case 1: LAUNCH_DOWN_RA(true, 3, 0, 1 | 32); break;              // F2
                case 2: LAUNCH_DOWN_RA(true, 3, 0, 1 | 64); break;              // F3
                case 3: LAUNCH_DOWN_RA(true, 3, 0, 1 | 32 | 64); break;         // both
                case 5: LAUNCH_DOWN_RA(true, 3, 0, 1 | 32 | 128); break;        // F2's control
                case 10: LAUNCH_DOWN_RA(true, 3, 0, 1 | 64 | 256); break;       // F3's control
                default: LAUNCH_DOWN_RA(true, 3, 0, 1); break;
              }
          } else if (moe_down_nch() == 1) {  // one bulk copy a unit (DSGB10_DOWN_NCH=1)
#ifdef DSK_DOWNFIX_TEST
            switch (g_downfix_fx) {
              case 0: LAUNCH_DOWN_RA(true, 1, 0, 0); break;
              case 2: LAUNCH_DOWN_RA(true, 1, 0, 2); break;
              case 3: LAUNCH_DOWN_RA(true, 1, 0, 3); break;
              case 4: LAUNCH_DOWN_RA(true, 1, 0, 4); break;
              case 5: LAUNCH_DOWN_RA(true, 1, 0, 5); break;
              case 9: LAUNCH_DOWN_RA(true, 1, 0, 9); break;
              default: LAUNCH_DOWN_RA(true, 1, 0, 1); break;
            }
#else
            LAUNCH_DOWN_RA(true, 1, 0, 1);
#endif
          } else {
            LAUNCH_DOWN_RA(true, 3, 0);
          }
          break;
        case 4: LAUNCH_DOWN_RA(true, 3, 1); break;
        default: LAUNCH_DOWN_RA(true, 3, 2); break;
      }
    }
  }
}

void moe_routed(const uint8_t* xq, const uint8_t* xs, int M, const float* logits, const float* bias, int E,
                float route_scale, const MoeWeights& w, void* ws, float* y, MoeCfg cfg, cudaStream_t st, int* idx_out,
                float* wts_out, const int* oea_sess, const int* oea_rows, int oea_row0) {
  if (M < 1 || M > kMaxRows || E < kTopK || E > 32 * kMaskWords) die("moe_routed: M=%d E=%d", M, E);
  if (!idx_out != !wts_out) die("moe_routed: idx_out and wts_out go together");
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, nullptr, nullptr, M, w, hq, hq + moe_hs_offset(M), y,
           logits, bias, E, route_scale, idx_out, wts_out};
  p.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kCtrOff) : nullptr;
  p.oea_cfg = oea_dev();  // the re-route's setting, read when the kernel runs
  p.oea_sess = oea_sess, p.oea_rows = oea_rows, p.oea_row0 = oea_row0;
  run_moe(p, cfg, st);
}

// ---- The batch-aware re-route's setting (dsk.h oea_init). {k0, kp, min_rows, wide_k0, wide_kp}; k0 0 and wide_k0 0: off.
namespace {
constexpr int kOeaN = 5;
int g_oea_now[kOeaN] = {0, 0, 1 << 30, 0, 0};    // in force (the device copy's value)
int g_oea_onv[kOeaN] = {4, 12, 9, 4, 12};        // what "on" means
constexpr int kOeaOff[kOeaN] = {0, 0, 1 << 30, 0, 0};
int* g_oea_dev = nullptr;
bool oea_ok(int k0, int kp) { return k0 >= 1 && k0 < kTopK && kp >= kTopK && kp <= 16; }
void oea_write(const int* v) {
#ifndef PICO_OLD_RULES  // the wrong-rule control of the tests: the value the kernels read stays the start's
  CUDA_CHECK(cudaMemcpy(g_oea_dev, v, sizeof g_oea_now, cudaMemcpyHostToDevice));
#endif
  std::copy(v, v + kOeaN, g_oea_now);
}
}  // namespace

void oea_init() {
  if (g_oea_dev) return;
  CUDA_CHECK(cudaMalloc(&g_oea_dev, sizeof g_oea_now));
  int start[kOeaN];
  std::copy(kOeaOff, kOeaOff + kOeaN, start);
  // night T3: DSGB10_OEA=K0,KP,MINROWS (e.g. 4,12,9) turns batch-aware re-routing on (lossy; off by default)
  if (const char* e = getenv("DSGB10_OEA")) {
    int k0 = 0, kp = 0, mr = 0;
    if (sscanf(e, "%d,%d,%d", &k0, &kp, &mr) == 3 && oea_ok(k0, kp) && mr >= 2) {
      g_oea_onv[0] = start[0] = start[3] = g_oea_onv[3] = k0, g_oea_onv[1] = start[1] = start[4] = g_oea_onv[4] = kp;
      g_oea_onv[2] = start[2] = mr;
      fprintf(stderr, "moe: DSGB10_OEA re-routing on: keep top %d, prefer the batch's core among top %d, from %d rows\n", k0, kp, mr);
    } else {
      die("DSGB10_OEA=%s: K0,KP,MINROWS with 1 <= K0 < 6, 6 <= KP <= 16, MINROWS >= 2", e);
    }
  }
  // wide64: DSGB10_WIDE_OEA=K0,KP re-routes the wide steps' rows by its own pair (default: DSGB10_OEA's)
  if (const char* e = getenv("DSGB10_WIDE_OEA")) {
    int k0 = 0, kp = 0;
    if (sscanf(e, "%d,%d", &k0, &kp) != 2 || !oea_ok(k0, kp)) die("DSGB10_WIDE_OEA=%s: K0,KP with 1 <= K0 < 6, 6 <= KP <= 16", e);
    g_oea_onv[3] = start[3] = k0, g_oea_onv[4] = start[4] = kp;
  }
  CUDA_CHECK(cudaMemcpy(g_oea_dev, start, sizeof start, cudaMemcpyHostToDevice));
  std::copy(start, start + kOeaN, g_oea_now);
}

void oea_set(bool on) {
  if (!g_oea_dev) die("oea_set: oea_init first");
  CUDA_CHECK(cudaDeviceSynchronize());  // nothing of a step may still read it (the server calls this between two commands)
  oea_write(on ? g_oea_onv : kOeaOff);
}

bool oea_on() { return g_oea_now[0] > 0 || g_oea_now[3] > 0; }

const int* oea_dev() {
  if (!g_oea_dev) oea_init();  // tools that never call it: before their first capture, at their first MoE call
  return g_oea_dev;
}

}  // namespace dsk

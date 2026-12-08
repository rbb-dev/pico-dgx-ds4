// dsgb10 kernels: the weight-streaming GEMVs of one decode/verify step (M <= 16 activation rows) and
// the prefill GEMMs (chunks of M rows, prefill.cu), on per-rank (TP=4) shapes. All tensors are device
// pointers in the checkpoint's own formats: e4m3 (uint8), packed e2m1 (uint8, low nibble first),
// ue8m0 scales (uint8), bf16.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace comm {
struct DevChannel;
}

namespace dsk {

// Activation rows per call: a verify step has up to 6, a batched step (docs/batching.md, B4) up to 16.
// Up to kLowRows the kernels run as they did before B4: an activation row per lane group, in the lower
// half of the m16 MMA tiles (the upper half zero). From 9 rows on they fill the upper half as well (rows
// 8..15): the same weight loads and MMAs, the activation loads doubled.
constexpr int kLowRows = 8;
constexpr int kMaxRows = 16;
constexpr int kTopK = 6;                      // routed experts per row
constexpr int kMaxUnion = kMaxRows * kTopK;  // distinct experts one MoE call can touch
// The most rows a wide (row-group) call takes: 4 groups of 16 rows. DSK_WIDE_ROWS=96 (cmake -DDSK_WIDE_ROWS=96, the engine's build)
// builds the row-group kernels for 5 and 6 groups, that is for calls of 65 to 96 rows; DSK_WIDE_ROWS=128 for 7 and 8 groups as well
// (calls of 97 to 128 rows); without it every kernel is the 64-row build's. The check of every wide entry point below is against this
// constant.
#ifndef DSK_WIDE_ROWS
#define DSK_WIDE_ROWS 64
#endif
constexpr int kWideRows = DSK_WIDE_ROWS;
static_assert(kWideRows == 64 || kWideRows == 96 || kWideRows == 128,
              "DSK_WIDE_ROWS: 64 (4 groups of 16 rows), 96 (6 groups) or 128 (8 groups)");
// The widest call that keeps the 96-row build's kernels (6 groups): in a 128 build a call of 97 rows or more takes the forms of 7 and 8
// groups, and a call of 96 rows or fewer the ones it had.
constexpr int kMidWideRows = kWideRows < 96 ? kWideRows : 96;
// The rows a call's kernels are built for: 8 up to 8 rows, 16 above.
constexpr int row_budget(int M) { return M <= kLowRows ? kLowRows : kMaxRows; }

// bf16 x [M][K] -> e4m3 q [M][K] + ue8m0 s [M][K/32], bit-exact with the reference's act_quant.
void act_quant(const __nv_bfloat16* x, int M, int K, uint8_t* q, uint8_t* s, cudaStream_t st);

// Launch shape of the GEMV kernels: n-tiles of 8 rows per warp (template-selected: 1, 2 or 4),
// warps along N and along K per CTA.
struct GemvCfg {
  int mt = 1, wn = 1, wk = 16;
  bool pdl = true;    // launch with programmatic stream serialization (overlap with the previous kernel)
  bool tiled = false; // weights in the tiled layout of tile_fp8()
  // gemv_fp8 with tiled weights and mt = wn = 1: the persistent kernel (gemv_fp8.cu), the same bits.
  // ring: steps of 512 bytes each warp keeps in flight (4, 8, 12 or 16; 0: the deepest that fits;
  // -1: the one-tile-per-CTA kernel), ctas: its grid (0: one CTA per SM)
  int ring = -1, ctas = 0;
  // gemv_fp8_rows (17..64 rows): 0 = the row-group kernel; 4, 8 or 16 = the activation tile and the slice-serial kernel with
  // this many warps a block (DSGB10_WIDE_EXACT_RS): the same bits, no split-K reduction. Not usable (wk > K / 64, K > 8192,
  // N % 8): the row-group kernel.
  int rs = 0;
};

// EXPERIMENT: DSK_CARVEOUT=<percent> gives every launch a shared-memory carveout preference (off by
// default). At 100 the SMs keep one L1 / shared split across the step, so the next kernel's CTAs can
// start beside the previous one's (PDL) without the SM draining to change it: bench_chain at one row
// 18.21 -> 18.04 ms, the decode loop at k = 1 18.56 -> 18.46 ms; but spec steps of 2-6 rows took
// 0.3-1.9 ms longer (the 28 KB of L1 left does not hold their activations), so it stays off.
inline int carveout_pref() {
  static const int c = getenv("DSK_CARVEOUT") ? atoi(getenv("DSK_CARVEOUT")) : -1;
  return c;
}

// DSK_AMOE (on by default; DSK_AMOE=0 turns it off) hides the next GEMV's weight load behind the FFN's closing
// all-reduce at one row, the MoE site only: k_moe_down and that allreduce_hc ask for the large-shared
// carveout (the persistent wq_a + wkv's ring can then fill while the all-reduce waits on the wire), and
// the all-reduce launches 64 threads, not the 8-row block, so its blocks leave the SM room for that GEMV's
// CTA. Launch configuration only: the outputs keep their bits. Upstream measured the two sites together
// (the carveout at wo_b, k_moe_down and both all-reduces, 64-thread all-reduces): the attention
// site's all-reduce paid +6.2 us for a fill its ~10 us window cannot hide, the MoE site's came out
// 4.6 us faster with wq_a + wkv's tail 15.1 -> 8.8 us, so the attention site keeps its launches here.
// Two rows and more keep today's launches (DSK_CARVEOUT above, every launch asking: 0.3-1.9 ms). Measured at
// one row (32k context, 60 steps, two runs each way): 17.300 -> 17.243 ms a step (DSK_PERSIST and DSK_PRE2 already
// hide most of that load); three-row steps unchanged; the same tokens.
inline bool amoe_on() {
  static const bool on = !getenv("DSK_AMOE") || atoi(getenv("DSK_AMOE")) != 0;
  return on;
}

// The normed GEMVs (wq_a + wkv, wq_b (+ the indexer's), the router gate: each follows a collective)
// take the persistent kernels (GemvCfg::ring = 0, the same bits) up to this many rows, whatever their
// GemvCfg says: their rings load while the collective runs. One row by default (the decode loop at
// k = 1, 1k: 18.58 -> 18.32 ms; spec steps of 2-6 rows unchanged). With more rows the rings still fit (the
// gate's does not at 8 rows) but hold about what the classic kernels' registers hold before the wait
// (below), except wq_b's, and the rings measured slower at 2-6 rows, so the classic kernels stay there.
// DSK_PERSIST=<rows> sets another bound, 0 turns it off.
// The classic GEMVs request their first weight batch before waiting on the previous kernel (PDL). Up to 8 rows
// (kLowRows), the normed GEMVs that follow a collective (wq_a + wkv in FP8, the router gate in bf16) also request
// their second batch before the wait, in kernels of their own (kPre in gemv_fp8.cu, gemv16.cu). Only the issue
// time of the loads changes. DSK_PRE2=<mask> selects them: 1 the FP8 GEMVs, 2 the gate; default 3, 0 none.
inline int pre2_mask() {
  static const int m = getenv("DSK_PRE2") ? atoi(getenv("DSK_PRE2")) : 3;
  return m;
}

inline int persist_rows() {
  static const int r = getenv("DSK_PERSIST") ? atoi(getenv("DSK_PERSIST")) : 1;
  return r;
}

// DSK_HIDE2=<mask> (default 10; 0 turns both parts off; 2, 8 and 10 are the others): the weight loads behind the
// collectives, launch configuration and prefetch plan only (every output keeps its bits):
//   2  wq_b (+ the indexer's) on two MMA tiles a warp at 2 to 8 rows (512 CTAs, 768 with the indexer's, 256 threads):
//      the first wave requests twice the bytes before its wait. One row and 9 rows and more are untouched.
//   8  an L2 prefetch behind the collectives of the draft pass (l2pf_draft), which has none
enum { kHide2Wqb = 2, kHide2Draft = 8 };
// The mask a DSK_HIDE2 value names: unset is 10; -1 for a value that is not 0, 2, 8 or 10.
inline int hide2_parse(const char* v) {
  if (!v) return kHide2Wqb | kHide2Draft;
  char* end = nullptr;
  const long m = strtol(v, &end, 10);
  if (*v < '0' || *v > '9' || end == v || *end || (m != 0 && m != kHide2Wqb && m != kHide2Draft && m != (kHide2Wqb | kHide2Draft))) return -1;
  return (int)m;
}
inline int hide2_mask() {
  static const int m = hide2_parse(getenv("DSK_HIDE2"));
  return m;
}
// whether part `bit` acts on a step of R rows (the draft pass's bit 8 has no step rows: R 0)
inline bool hide2_on(int bit, int R) {
  return hide2_mask() > 0 && (hide2_mask() & bit) && (bit == kHide2Draft || (R >= 2 && R <= kLowRows));
}

// cudaLaunchKernelEx with the PDL attribute when asked and a carveout preference when carveout >= 0
// (-1: DSK_CARVEOUT's, if set).
template <class... KArgs, class... Args>
inline void launch_pdl_co(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl,
                          int carveout, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (carveout < 0) carveout = carveout_pref();
  if (carveout >= 0) {
    attr[na].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[na++].val.sharedMemCarveout = carveout;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
  if (e != cudaSuccess) {
    fprintf(stderr, "launch failed: %s\n", cudaGetErrorString(e));
    abort();
  }
}

template <class... KArgs, class... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl,
                       Args... args) {
  launch_pdl_co(kernel, grid, block, smem, st, pdl, -1, args...);
}

// One weight matrix of a multi-matrix GEMV: rows N, output y [M][N] bf16 (gemm_fp8_p: rows of ld
// elements when ld is set).
struct Fp8Seg {
  const uint8_t* W;
  const uint8_t* S;
  __nv_bfloat16* y;
  int N;
  int ld = 0;
};
constexpr int kMaxSegs = 4;

// Re-lay an FP8 weight [N][K] for the GEMV: [N/8][K/64][8 rows][64 bytes] (a byte permutation;
// scales are unchanged). src and dst must not overlap.
void tile_fp8(const uint8_t* src, uint8_t* dst, int N, int K, cudaStream_t st);

// FP8 block-scaled GEMV, tensor cores: y[M][N] = bf16(sum_k (q*s_a)[m][k] (W*S)[n][k]).
// W e4m3 [N][K] (row stride K), S ue8m0 [N/32][K/32] (32x32 blocks), xq/xs from act_quant.
void gemv_fp8(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
              __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st);
// Several matrices with the same input and K in one launch (e.g. wq_a + wkv, w1 + w3).
// Every N must be a multiple of the rows per CTA (8 * mt * wn).
void gemv_fp8_multi(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, GemvCfg cfg,
                    cudaStream_t st);
// With the RMSNorm in front fused in: every CTA normalises bf16 x [M][K] (K a multiple of 256) with
// weight norm_w and quantises it into shared memory while its first weights load (no separate norm
// or act_quant launch). Optionally CTA 0 also writes the normed bf16 (y_out) and its act_quant.
void gemv_fp8_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const Fp8Seg* segs, int nseg,
                   int K, GemvCfg cfg, cudaStream_t st, __nv_bfloat16* y_out = nullptr, uint8_t* q_out = nullptr,
                   uint8_t* qs_out = nullptr);
// The same on CUDA cores (fp32 FMAs), for comparison.
void gemv_fp8_cc(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
                 __nv_bfloat16* y, cudaStream_t st);

// ---- 16-bit activations (gemv16.cu). Weights in the tile_fp8 byte layout (bf16 rows: tile_fp8 with
// 2K bytes per row). cuda_cores: fp32 FMAs instead of tensor cores, for comparison (mt 1 or 2).
// bf16 W [N][K], x bf16 [M][K] -> y = x W^T in fp32 math; written fp32 (yf) or rounded to bf16 (yb).
void gemv_bf16(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* yf, __nv_bfloat16* yb, GemvCfg cfg,
               bool cuda_cores, cudaStream_t st);
// The same with the RMSNorm in front fused in (tensor cores): every CTA normalises bf16 x [M][K] (K a
// multiple of 256) with norm_w into shared memory; CTA 0 also writes its act_quant (q_out [M][K],
// qs_out [M][K/32]) when given, e.g. the router gate's GEMV producing the MoE's input on the way.
void gemv_bf16_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W, int N, int K,
                    float* yf, __nv_bfloat16* yb, GemvCfg cfg, cudaStream_t st, uint8_t* q_out = nullptr,
                    uint8_t* qs_out = nullptr);
// bf16 weights coded exactly in fewer bytes (the vocab head: 3/4 of them): W as gemv_bf16 reads it, each
// tile of 8 rows x 32 values with its exponents as 4-bit offsets from the tile's least (a tile whose
// exponents span more than 16 values stays raw). bf16x_encode returns the coded copy (cudaMalloc'd, *bytes;
// *raw tiles kept raw; synchronises); bf16x_check counts the 16-byte pieces of W that X does not decode
// to (0: exact). gemv_bf16x / gemv_bf16x_norm read X and give gemv_bf16's / gemv_bf16_norm's bits (tensor
// cores, mt 1 or 2; the one-tile-per-CTA kernel whatever cfg.ring says).
uint8_t* bf16x_encode(const uint8_t* W, int N, int K, size_t* bytes, int* raw, cudaStream_t st);
uint64_t bf16x_check(const uint8_t* X, const uint8_t* W, int N, int K, cudaStream_t st);
void gemv_bf16x(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, __nv_bfloat16* yb, GemvCfg cfg,
                cudaStream_t st);
void gemv_bf16x_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* X, int N, int K,
                     float* yf, __nv_bfloat16* yb, GemvCfg cfg, cudaStream_t st);
// stack4 (the certified head): gemv_bf16x_norm (mt 2, M <= 8, fp32 out) for the CTAs (cfg.wn * 16 output rows each) whose
// byte of mask is non-zero: those outputs are gemv_bf16x_norm's bits; the other CTAs touch nothing.
void gemv_bf16x_norm_masked(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* X, int N,
                            int K, float* yf, GemvCfg cfg, const uint8_t* mask, cudaStream_t st);
// wide64, the coded-head GEMM: gemv_bf16x_norm (coded) / gemv_bf16_norm over M <= kWideRows rows, fp32 out, the weights read
// once for every group of 16 rows (twice past 96 rows); the bits of calls of 16 rows in row order (M <= 16: that call).
void gemv_bf16_norm_rows(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W,
                         bool coded, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st,
                         __nv_bfloat16* pre = nullptr);
// (pre: a caller's buffer [M][K], not used for M <= 16; the rows are then normalised once into it by a small kernel
// instead of in every CTA of the head kernel: the same bits)
// wo_a: FP8 W [N][K] with [N/32][K/32] scales, widened to bf16 (exact; block scales <= 2^7);
// block-diagonal: rows [g*group_rows, (g+1)*group_rows) read x[:, g*K:(g+1)*K]. x [M][N/group_rows*K].
// With q/qs also act_quant(y) (wo_b's input; y may then be null); needs mt * wn = 4.
void gemv_woa(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
              __nv_bfloat16* y, GemvCfg cfg, bool cuda_cores, cudaStream_t st, uint8_t* q = nullptr,
              uint8_t* qs = nullptr);
// exact wide steps (docs/copy.md): the row-group kernels of an exact wide step. M <= kWideRows rows (64, 96 or 128 by the build); the weights are read once
// for every group of 16 rows and each row's outputs are those of a call of at most 16 rows (so of an 8-row call), bit
// for bit. M <= 16: that call. gemv_fp8_rows = gemv_fp8_multi; gemv_bf16_rows = gemv_bf16 (fp32 out, tensor cores,
// mt 1); gemv_woa_rows = gemv_woa (mt 1). In a 128 build a call of 97 to 128 rows: gemv_fp8_rows' slice-serial path (cfg.rs) takes
// 7 and 8 groups in one launch, its passes over the weight tile of 3 groups (DSK_RS_PASS=3, the default) or 4 (DSK_RS_PASS=4); the
// other row-group calls (gemv_fp8_rows without cfg.rs, gemv_bf16_rows, gemv_woa_rows, gemv_bf16_norm_rows) run rows 0..95 and then
// rows 96.. as two calls of the 96-row build's forms: each row's arithmetic is its group's either way, the weights are read twice.
void gemv_fp8_rows(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, GemvCfg cfg,
                   cudaStream_t st);
// The activation tile of the slice-serial kernel (gemv_fp8.cu): xq [M][K] and xs [M][K / 32] in the MMA's operand order for
// G = ceil(M / 16) groups; at holds (K / 64) G 1,024 bytes, sc (K / 64) 128 bytes for groups 0..3 and, in the 96- and 128-row
// builds, another (K / 64) 128 bytes for groups 4..7 right behind them (atile_scale_bytes). Dead rows: zeros and the scale 127.
// gemv_fp8_rs: the row-group kernel's outputs (M 17..kWideRows) from the tile, bit for bit; cfg.rs = warps a block, cfg.wk the slices.
// ctl (tests only, tiled weights, wk <= 16): 1 moves each interior slice end one step, 2 sums the slices in reverse.
inline size_t atile_bytes(int K, int G) { return (size_t)(K / 64) * G * 1024; }
inline size_t atile_scale_bytes(int K) { return (size_t)(K / 64) * 128 * (kWideRows > 64 ? 2 : 1); }
void atile_fp8(const uint8_t* xq, const uint8_t* xs, int M, int K, uint8_t* at, uint8_t* sc, bool pdl, cudaStream_t st);
void gemv_fp8_rs(const uint8_t* at, const uint8_t* sc, int M, const Fp8Seg* segs, int nseg, int K, GemvCfg cfg, cudaStream_t st,
                 int ctl = 0);
// The groups a pass of the slice-serial kernel walks at 7 and 8 groups (a 128 build): DSK_RS_PASS=3 (the default) or 4, read once at
// the first call; the setter is for tests (3 or 4). The same bits either way.
int rs_pass();
void set_rs_pass(int v);
void gemv_bf16_rows(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st);
void gemv_woa_rows(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                   __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st, uint8_t* q = nullptr, uint8_t* qs = nullptr);
// The same widening with one group (every row reads all of x [M][K]) and fp32 out: DSpark's FP8 head.
void gemv_fp8w_f32(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st);
// ---- gemv_fp4.cu: the same with MXFP4 weights (DSpark's head as MXFP4, dspark::head_fp4): W e2m1 [N/8][K/128]
// [8 rows][4][16 B] (lane (g, t) of a tile: row g's k = 128j + 16t + i, then 128j + 64 + 16t + i, i = 0..15, low
// nibble first), S ue8m0 [N/8][K/128][8 rows][4] (per row, one per 32 values; at most 128). M <= 8, mt 1, 2 or
// 4, K a multiple of 128 * wk. Each output is gemv_fp8w_f32's with the same wk on the same weight values.
void gemv_fp4w_f32(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st);

// ---- norm_router.cu
// y = bf16(w * (x * rsqrt(mean(x^2) + eps))), fp32 math, rows of D (multiple of 256, <= 8192);
// with q/s non-null also act_quant(y) into them.
// threads (exact; 0: D / 8): the CTA's threads, a multiple of 32 up to 1024. A row's sum of squares is added in an
// order set by the thread count (common.cuh rmsnorm_scale), so with the thread count of a fused kernel (32 * wn * wk of
// its GemvCfg) the outputs are that kernel's normed rows bit for bit; with D / 8 the 1/rms may differ in its last bit.
void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads = 0);
// Router selection from fp32 logits [M][E] (E <= 512): scores sqrt(softplus(l)), top-6 of
// scores + bias (descending), weights = scores / (sum + 1e-20) * route_scale.
void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st);
// wide64: the same with batch-aware re-routing (moe_routed's DSGB10_OEA): every row keeps its top k0, its other
// picks prefer the step's core (the union of every row's top k0) among its top kp. One CTA. Lossy. k0 and kp are the
// wide pair of the re-route's setting (oea_dev), read when the kernel runs: with the re-route off every row gets
// router_topk's selection (the same router_row, the same bits), so a step graph holds this call whether it is on or off.
// narrow: a step of at most 16 rows (DSGB10_NARROW_MOE) with moe_routed's re-route rule (k0, kp from min_rows rows on), so the
// picks are the ones moe_routed makes, with the re-route on or off.
void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                     cudaStream_t st, const int* sess = nullptr, const int* rows = nullptr, bool narrow = false);
// exact: sess / rows as moe_routed's oea_sess / oea_rows: a step of one session's rows gets router_topk's selection.

// The batch-aware expert re-route's setting (lossy; DSGB10_OEA=K0,KP,MINROWS and DSGB10_WIDE_OEA=K0,KP at start), in device
// memory as {k0, kp, min_rows, wide_k0, wide_kp}: moe_routed (steps of min_rows to 16 rows) and router_topk_oea (wide
// steps) read it each time they run, so it changes without a new step graph. k0 0 (and wide_k0 0) is off.
//   oea_init(): every rank, before the first kernel and capture: the start's value (off unless DSGB10_OEA is set) and
//               the value "on" means (the start's when set, else 4,12,9 with the wide pair the same);
//   oea_set(on): on or off, written synchronously; only while no step runs (the server applies it with nothing in flight);
//   oea_on(): what is in force; oea_dev(): the device copy the kernels read.
void oea_init();
void oea_set(bool on);
bool oea_on();
const int* oea_dev();

// ---- MoE (routed MXFP4 experts + FP8 shared expert), per rank at TP=4: dim 5120, 576 intermediate

// Re-lay an MXFP4 weight for the MoE kernels: w [N][K/2] (e2m1 pairs, low nibble first) and s
// [N][K/32] -> wt [N/16][K/64][32 lanes][16 B], st [N/16][K/64][8][4 B]. Lane (g, t) of a 16-row
// tile holds, per 64 k-values, the 8 values k = 8t..8t+7 of blocks 2p and 2p+1 for rows g and g+8.
void tile_fp4(const uint8_t* w, const uint8_t* s, uint8_t* wt, uint8_t* st, int N, int K, cudaStream_t stream);

// The 1-bit code of a tiled (L3) expert scale tensor, made at load time by scale_code: nearly every
// block scale of a layer's experts is one of two neighbours {b, b + 1}, so per 32-scale group (a tile's
// step: the 32 bytes one warp-step reads) a 32-bit word holds them, bit 8j + g for byte j of group g's
// word, and ((word >> g) & 0x01010101) + b * 0x01010101 rebuilds that word. A group with another value
// is flagged and read raw, from the scales themselves, which stay. Per (expert, 16-row tile), in
// code_block_words(P) words: the P steps' code words (0 for a raw group), then the raw flags (bit p of
// word p / 32: step p), zero-padded to 16 bytes. code null: the kernels read the raw scales.
struct ScaleCode {
  const uint32_t* code = nullptr;
  uint32_t base4 = 0;  // b * 0x01010101
};
constexpr int code_block_words(int P) { return (P + (P + 31) / 32 + 3) / 4 * 4; }
// Words of the code of scales [E][N][KB] (N % 16 == 0, KB even).
size_t scale_code_words(int E, int N, int KB);
// Writes the code of the L3 scales s [E][N][KB] to code (scale_code_words words) with the pair {b, b + 1}
// that holds the most groups: b next to the commonest value. Returns the share of groups in the pair (the
// rest are read raw) and b in *base. Synchronous: load time.
double scale_code(const uint8_t* s, int E, int N, int KB, uint32_t* code, int* base, cudaStream_t st);

// Weights of one layer on this rank. Routed experts are stacked by expert id ([E][rows][...], so
// expert e is at e times the per-expert size), each matrix tiled by tile_fp4: w1, w3 [576][5120]
// and w2 [5120][576]. The shared expert is FP8, tiled by tile_fp8, with its [N/32][K/32] scales.
// c1, c3, c2: the 1-bit codes of s1, s3, s2 when made; the decode and prefill MoE kernels then read them
// instead, for the same scale bytes (up takes c1 and c3 only together; k_moe_down_g, a prefill tuning, reads
// the raw scales).
struct MoeWeights {
  const uint8_t *w1, *s1, *w3, *s3, *w2, *s2;
  const uint8_t *sh_w1, *sh_s1, *sh_w3, *sh_s3, *sh_w2, *sh_s2;
  ScaleCode c1{}, c3{}, c2{};
};

struct MoeCfg {
  int up = 0, down = 4;  // kernel variants (moe.cu); up 6..9 do the routed dot products on CUDA cores
  int up_grid = 0;       // CTAs of the persistent first kernel; 0 = all that fit
  bool pdl = true;
  int carveout = -1;     // moe_down's shared-memory carveout preference at up to 8 rows (percent; -1: none, or DSK_CARVEOUT's)
  int phases = 3;        // bit 0: moe_up, bit 1: moe_down (benchmarks)
  bool dyn = false;      // true: moe_up's tasks past the first wave go to whichever CTA is free (a counter
                         // in the workspace); false: CTA b takes tasks b, b + grid, ... Same bits. The engine
                         // sets it in steps of 2..16 rows; at one row it measured the same (docs/engine.md).
  int up16 = 4, down16 = 2;  // 9..16 rows: variants from moe.cu's run_moe16 lists (tensor cores only); the
                             // fastest pair at 9, 12 and 16 rows (README, 9-16 rows). down16 5: one warp a tile
                             // (k_moe_down_t16; DSK_DOWN16=1 puts it in 2's place), 6 its test control, 8 the
                             // same asking for three steps' activations at a time (DSK_DOWN16=3). up16 5: 4 with
                             // selector MMAs and 16-bit scale loads (DSK_SEL16=1 puts it in 4's place)
};

// down16 2, 5 or 8, on the scale code: the blocks of it that fit an SM, its registers a thread, its shared bytes a block, its stack bytes a thread
int moe_down16_attrs(int down16, int* regs, size_t* smem_bytes, size_t* local_bytes);

size_t moe_workspace_bytes();
// The workspace of a call of M rows, with RB = row_budget(M) (tests read moe_up's output from it): hq
// [RB * kTopK + 1][RB][576] e4m3 (the union's slots, then the shared expert's), at moe_hs_offset(M) hs
// [..][RB][18] ue8m0; moe_up's task counters at the end.
constexpr size_t moe_hs_offset(int M) { return (size_t)(row_budget(M) * kTopK + 1) * row_budget(M) * 576; }

// y [M][5120] fp32 = sum over each row's picks, in expert-id order, of bf16(expert(x) * weight),
// plus the shared expert: this rank's partial, before the all-reduce. xq/xs = act_quant(x);
// idx/wts [M][6] from the router (expert ids, fp32 weights); ws of moe_workspace_bytes(), zeroed before
// its first use (the kernels leave its task counters at zero).
void moe(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
         float* y, MoeCfg cfg, cudaStream_t st);
// exact wide: moe() for M <= kWideRows rows with the decode kernels' arithmetic and each expert of the step's union read once
// (moe.cu, k_moe_up_rg / k_moe_down_rg): y is, row by row, what moe() gives for any call of 1..16 rows holding that row,
// bit for bit. idx / wts from router_topk. ws: moe_rows_workspace_bytes() (no initialisation). gq: 0 (2 groups of 16
// row slots a pass up to 32 rows, 4 above), or 2 / 4, or 1 (M <= 16 and the code scales in form 3 only; else 0); + 16: read the raw scales even when w carries their 1-bit code
// (c1 / c3, c2; the same bits either way). phases: 1 the routed experts' up tasks, 2 the shared expert's up tasks (they read
// no route: idx / wts may be null, and the launch may run on another stream, from the normed input on), 4 the down; the sum is
// what runs (7, the default: all, one after another, as before). A split call (2 on a side stream, 1, a join, then 4) writes the
// same bytes as 7: the two up parts write different slots of ws, and the down reads both after the join.
size_t moe_rows_workspace_bytes();
// The shared expert's activations of the last moe_rows call in ws (quantised h [row][576], its scales [row][18]).
void moe_rows_shared(void* ws, const uint8_t** hq, const uint8_t** hs);
void moe_rows(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
              float* y, cudaStream_t st, int gq = 0, int phases = 7);
// moe_rows' down kernel (phase 4): 0 k_moe_down_rg (the default; served: 1), 1 k_moe_down_ra (weights through shared memory, one warp per
// 16 output columns, no fold: the same bits). DSK_MOE_DOWN=0|1 (anything else dies); read once, at the first call. The setter is for
// tests: it also takes 2 and 3, controls that must give DIFFERENT bits (2: a tile's routed experts summed in descending order,
// 3: each expert's output added without its bf16 rounding).
int moe_down_async();
void set_moe_down_async(int v);
// DSGB10_DOWN_NCH=3|1|4 (unset: 3, today's code and launch; anything else dies; read once, at the first call): k_moe_down_ra's form for the code
// scales: 3 a unit's weights in three bulk copies and its code words in a fourth, 1 one bulk copy a unit, the code words by a plain load a
// unit ahead, the union built in two parts with the first unit asked for between them, and the pass's operands in k_moe_up_rg's form 3
// (moe.cu, DownRaSmem): the same bits; 4 today's three copies with that pass form alone (same bits). A test control; the raw-scale kernel
// and the controls of set_moe_down_async keep NCH 3.
int moe_down_nch();
void set_moe_down_nch(int v);  // tests: 1, 3 or 4
// DSK_DOWN_F2=0|1 and DSK_DOWN_F3=0|1 (unset: 0; anything else dies; read once, at the first call; a line on stderr when either is on): the
// NCH 4 form (DSGB10_DOWN_NCH=4) with F2, a tile's two shared half-units computed first and their outputs added to the routed sums at the
// end, and F3, a unit's raw scale groups past its first four loaded with them before its MMAs (moe.cu, k_moe_down_ra): the same bits.
// Returns bit 0 F2, bit 1 F3. F2 needs y 16-byte aligned (moe_rows dies otherwise). The setter is for tests; it also takes 5 and 10,
// F2's and F3's controls that must give DIFFERENT bits (5: the shared outputs never added; 10: F3's later raw groups one group late).
int moe_down_f();
void set_moe_down_f(int v);
// The NCH 4 launches with moe_down_f() & 3 == f so far in this process (controls counted with their form): the tests' proof that a form ran.
size_t moe_down_f_launches(int f);
size_t moe_up16_sel_launches();  // host calls of up16 5 (DSK_SEL16), for the tests
// That form's blocks an SM (the design wants 2), registers a thread and local (spill) bytes a thread; f 1, 2 or 3.
int moe_down_f_blocks_per_sm(int f, int* regs, size_t* local_bytes);
// A 128 build's k_moe_down_ra at 97 to 128 rows with NCH 3: 4 warps a block (form 1, the default) or 7 (form 2), DSK_DOWN128=4|7, read
// once at the first call; the setter is for tests. The same bits either way; in a build of 96 rows or fewer it chooses nothing.
int down128_warps();
void set_down128_warps(int v);
// The launches of form 2 (k_moe_down_ra in 7 warps a block, 97 to 128 rows, NCH 3) so far in this process: the tests' proof that the
// form ran (0 in a build of 96 rows or fewer). The first one prints the start line "moe: the down kernel of 97 to 128 rows in 7 warps".
size_t down128_form2_launches();
// DSK_MOE_UPF=0..3 (unset: 3, the served form): how the exact MoE's up kernel (k_moe_up_rg) brings a routed task's operands
// to its MMAs (moe.cu); the same bits in every form. set_moe_up_form: the kernel test's way to time each form in one run.
int moe_up_form();
void set_moe_up_form(int v);
// k_moe_down_ra (code scales: cs): the blocks of it that fit an SM, its registers a thread and its static shared bytes a block.
int moe_down_ra_blocks_per_sm(bool cs, int* regs, size_t* smem_bytes);
// The same with the router's selection fused in: both kernels run router_topk's selection on the
// gate's logits [M][E] (fp32, E <= 512) themselves, so no top-k launch sits between gate and MoE;
// idx_out/wts_out [M][6] (optional) receive it.
void moe_routed(const uint8_t* xq, const uint8_t* xs, int M, const float* logits, const float* bias, int E,
                float route_scale, const MoeWeights& w, void* ws, float* y, MoeCfg cfg, cudaStream_t st,
                int* idx_out = nullptr, float* wts_out = nullptr, const int* oea_sess = nullptr,
                const int* oea_rows = nullptr, int oea_row0 = 0);
// exact: oea_sess / oea_rows (device memory: the step's row -> session table [rows] and its row count, read when the
// kernel runs): DSGB10_OEA's re-routing then applies only to a call whose rows (the step's rows oea_row0 ..) are of
// two or more sessions. Null: to every call of MINROWS rows, as before.

// ---- Prefill (prefill.cu): GEMMs for chunks of M rows (any M >= 1; built for 128..8192) on tensor
// cores, reading the same weight layouts as the decode kernels. Row-major activations and outputs.

// FP8 x FP8 block-scaled GEMM: y = bf16(act_quant(x) W^T) per segment (several matrices sharing
// the input, e.g. wq_a + wkv). Every N must be a multiple of 64, K of 64. Weights tiled by tile_fp8.
void gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st);
// out = bf16(((p0 + p1) + p2) + p3), fp32 sums of the bf16 partials p_k = part + k * slot (n elements
// each, n a multiple of 8), rounded once: the reduce-scatter's sum, for partials made on one rank.
void sum4_bf16_p(const __nv_bfloat16* part, size_t slot, size_t n, __nv_bfloat16* out, cudaStream_t st);
// The shared expert's w1/w3 (each [N][K], N a multiple of 64) with SwiGLU, bf16 rounding and act_quant
// fused: hq [M][N] e4m3, hs [M][N/32] ue8m0, ready for w2's gemm_fp8_p.
void gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st);
// bf16 x bf16 GEMM, fp32 out: y [M][N] = x W^T, W in the bf16 GEMV layout (N a multiple of 32).
void gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st);
// The same on plain row-major bf16 weights (attn::gemv_bf16's contract, e.g. the compressor's wkv /
// wgate): rows n < N0 from W0 [N0][K] into y0 [M][N0], the rest from W1 into y1 [M][N - N0]; fp32 sums
// per pipeline stage as gemm_bf16_p; round_bf16 rounds the outputs to bf16 values. N0, N multiples of 64.
void gemm_bf16_rows_p(const __nv_bfloat16* x, int M, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                      float* y0, float* y1, bool round_bf16, cudaStream_t st);
// wo_a as in gemv_woa (FP8 widened exactly to bf16, block-diagonal, bf16 MMA): y bf16 [M][N] and/or
// act_quant(y) into q/qs. N and group_rows multiples of 128.
void gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                __nv_bfloat16* y, uint8_t* q, uint8_t* qs, cudaStream_t st);

// wide64: gemv_fp8w_f32's matrix (FP8 L1 tiles, [N/32][K/32] scales, widened to bf16) as a GEMM, fp32 out, for
// up to 128 rows in one read of W (DSpark's FP8 head in the one-pass drafter). N a multiple of 64.
void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,
                     cudaStream_t st);

// Routed experts (E <= 1024 stacked as in MoeWeights) plus the shared expert for a chunk of M rows,
// with the same result as moe(): picks bucketed by expert, grouped GEMMs per 64-row tile, each
// pick's output rounded to bf16, then per row summed in expert-id order in fp32, shared expert last.
// ws: moe_prefill_workspace_bytes(M, E) bytes (no initialisation needed).
size_t moe_prefill_workspace_bytes(int M, int E);
// Benchmark hook: tile-configuration variants of the prefill kernels (0 = the defaults; down: 1 =
// separate combine kernel, 2 = combine fused into the down kernel, 0 = by size; l2: the MoE's L2
// eviction priorities as bits, see MoePArgs::l2 in prefill.cu, -1 = the default).
struct PrefillTuning {
  int fp8 = 0, w16 = 0, up = 0, down = 0, l2 = -1;
  // the dense GEMMs' small-M tiles (0: off): narrower N tiles, so that a short chunk gives every SM work;
  // never split-K, so each output's K chain is the default tiles' (FP8 and wo_a: 1 32x64, 2 32x32; the
  // router gate: 1 32x32, 2 16x16; the shared expert's w1/w3: 32x64 in both)
  int small = 0;
  int tord = -1;  // tile order: k > 0 one tile of the most-picked experts, then k of the fewest (0: descending; -1: the default)
  int upf = -1;  // up: weights prefetched into L2 this many chunks of 256 k ahead (0: none; -1: the default)
  int dgrp = -1, dring = 3;  // down: column blocks per CTA (0: one, k_moe_down_p; -1: the default), weight steps in flight (3 or 9)
  int upk = -1;  // up: 0 k_moe_up_p; 1.. k_moe_up_ws's shapes (up_ws_shape); -1 the default (shape 1)
  int dwk = -1;  // down (separate combine, one column block a CTA): 0 k_moe_down_p; 1.. k_moe_down_ws's shapes (down_ws_shape); -1 the default (shape 1 for chunks of kDownWsRows rows or more, see DSGB10_PF_DWS)
  // DSGB10_PF_TUNE (all 0 = off = the default tiles; each gives the default tiles' bits):
  int gate_m = 0;  // the router gate (gemm_bf16_p with N = 384) in 32x32 tiles for calls of up to gate_m rows
  int sh_m = 0;    // the shared expert's w1/w3 in 32x64 tiles for calls of up to sh_m rows
  int down_m = 0;  // the down kernel by column groups (dgrp 10) and tile order 1 for chunks of down_m rows or more
};
void prefill_tuning(const PrefillTuning& t);
// DSGB10_PF_TUNE=hc[=ROWS],gate[=M],sh[=M],small[=M],down[=M] (unset or empty: today's kernels). hc: the split mHC boundary
// (hc_boundary_split) for chunks of up to ROWS rows a rank (default 344); gate / sh / small (= both): the small tiles
// for calls of up to M rows (default 256); down: dgrp 10 + tord 1 from M rows (default 4096).
// DSGB10_PF_TUNE=@FILE (tests): the same text read from FILE, re-read by prefill_tune_poll() when the file changes.
void prefill_tune_env(int rank);
void prefill_tune_poll();
// k_moe_up_ws's shape v (PrefillTuning::upk): consumer warps, 64-k steps a stage, stages; false past the last.
bool up_ws_shape(int v, int* C, int* KU, int* S);
// k_moe_down_ws's shape v (PrefillTuning::dwk): consumer warps, 64-k steps a stage, stages; false past the last.
bool down_ws_shape(int v, int* C, int* KU, int* S);
struct MoePCfg {
  int phases = 31;               // 1 bucketing, 2 shared expert, 4 routed up, 8 routed down, 16 combine
  cudaStream_t side = nullptr;   // if set, the shared expert's GEMMs run there, beside the routed experts
  int col0 = 0, cols = 0;        // down and combine: output columns [col0, col0 + cols) (0: all), multiples of 128
};
void moe_prefill(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                 const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg = MoePCfg{});
// Whether moe_prefill runs the combine inside the down kernel at M rows (outputs kept in L2).
bool moe_prefill_fuses(int M);
// The shared expert's activations that a moe_prefill call of M rows left in ws: hq [M][576] e4m3, hs [M][18] ue8m0
// (read by model/ablit.h).
void moe_prefill_shared(void* ws, int M, int E, const uint8_t** hq, const uint8_t** hs);
// For chunks it does not fuse: the combine of output columns [col0, col0 + cols) (multiples of 128;
// down done for them) fused into their reduce-scatter by rows over the ring. Rank k gets rows
// [k rq, (k + 1) rq) (rows past M count as zeros): the four ranks' sums added in rank order and
// rounded to bf16 into out [rq][ld_out], at column col0 - the bits of k_moe_combine, comm's
// reduce_scatter_rows_f32 and an fp32 -> bf16 rounding, without the fp32 outputs' trip through
// memory. One kernel of `blocks` blocks of 256 threads on st, every rank in the same order.
void moe_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                    __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks = 32);

// ---- the decode step's L2 prefetch (l2pf.cu) ------------------------------------------------------
// While a collective, or the attention, leaves DRAM idle, a side stream prefetches into L2 the weights the
// step reads next (model::Options::l2pf, on by default). It writes nothing the model reads.
// A layer's weights the plan may prefetch, in the order its step reads them: wq_a + wkv, wq_b (+ the indexer's
// wq_b), wo_a, wo_b, the router gate; each up to four tensors (weights, scales; n 0: none).
enum { kL2pfWqa, kL2pfWqb, kL2pfWoa, kL2pfWob, kL2pfGate, kL2pfTargets };
struct L2pfTarget {
  const void* p[4];
  size_t n[4];
};
struct L2pfState {  // device memory: how far a layer's windows got (they run in order on one stream)
  int layer;
  uint32_t chunk;
};
// Window `window` of layer `layer`'s step at R rows, on s (forked from the main stream after the window's last
// weight kernel): 1 the FFN's all-reduce (layer: the next one), 2 the attention's all-gather, 3 the attention,
// 4 its all-reduce. arrived, finished: the ring's counters (comm::DevChannel::ready and ::seq), which end the
// prefetch once the window's collective has arrived; nullptr for the attention.
void l2pf_window(const L2pfTarget (&t)[kL2pfTargets], int layer, int window, int R, const unsigned long long* arrived,
                 const unsigned long long* finished, L2pfState* state, cudaStream_t s);

// What a window prefetches: the ranges of its queue in the order the step reads them (chunks of 8 KiB; end[i] = the
// chunks up to and including range i), the chunk it starts at, and its budget in chunks (the window's time at the pace).
// l2pf_window launches exactly this. False: nothing to prefetch.
constexpr int kL2pfRanges = 16;
struct L2pfPlan {
  int count;
  const uint8_t* p[kL2pfRanges];
  uint32_t n[kL2pfRanges];    // bytes (multiples of 16)
  uint32_t end[kL2pfRanges];  // chunks up to and including range i
  uint32_t first, budget, ns_chunk;
};
bool l2pf_plan(const L2pfTarget (&t)[kL2pfTargets], int window, int R, L2pfPlan* plan);

// The draft pass's prefetch (DSK_HIDE2 bit 8), which has no collective's arrival to stop on: at `site` (0 the pass's
// start, 1 under the attention all-reduce and the FFN's mHC front, 2 under the MoE all-reduce and the next mHC front,
// 3 the same at the last block) the pass names the ranges it reads next, in reading order; one warp on s prefetches
// them at the pace for the site's time. False: nothing launched.
constexpr int kL2pfDraftSites = 4;
bool l2pf_draft_plan(const void* const* p, const size_t* n, int count, int site, L2pfPlan* plan);
bool l2pf_draft(const void* const* p, const size_t* n, int count, int site, cudaStream_t s);

}  // namespace dsk

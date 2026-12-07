// The prompt pass's attention by rows (row_attn_rule.h): the launches, on one rank's own rows with every rank's quarter of the weights.
// prefill.cu's attention_p and tests/row_attn_test.cu run the same three functions.
//
// The bits are those of the path by heads: head group k here is the 16 heads rank k computes there, through the same kernels on the same
// weight bytes (a gathered copy of rank k's) and the same inputs; a row's result does not depend on the rows launched with it; and wo_b is
// still four partial sums, one a group, each rounded to bf16 and added in rank order (dsk::sum4_bf16_p). One wo_b over all 64 heads would
// be a different sum.
//
// Every buffer of head groups is [group][q rows][...]: group k's rows start at row k q, and n <= q of them are written.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"
#include "model/row_attn_rule.h"

namespace model::rowattn {

// One layer's weights, rank k's quarter in slot k.
struct Weights {
  const uint8_t *wqb, *sqb;  // [4][8192][1280], scales
  const uint8_t *woa, *soa;  // [4][2048][4096], scales
  const uint8_t *wob, *sob;  // [4][5120][2048], scales
  const float* sink;         // [4][16]
};

inline const uint16_t* u16(const __nv_bfloat16* p) { return reinterpret_cast<const uint16_t*>(p); }
inline uint16_t* u16(__nv_bfloat16* p) { return reinterpret_cast<uint16_t*>(p); }

// qa [n][1280] (wq_a's output) -> qr = q_norm(qa), its act_quant qq / qs, and the queries qo [4][q][8192].
// wq_b is one launch a group, not one of four segments: a GEMM's tiles run along the weight rows first, so one launch would read the
// four quarters (42 MB) again for every 128 rows, where a quarter (10.5 MB) stays in the L2.
inline void queries(const Weights& w, const __nv_bfloat16* norm, int n, int q, const __nv_bfloat16* qa, __nv_bfloat16* qr, uint8_t* qq,
                    uint8_t* qs, __nv_bfloat16* qo, cudaStream_t st) {
  if (n <= 0) return;
  attn::q_norm(u16(qa), u16(norm), u16(qr), n, st);
  dsk::act_quant(qr, n, kQLora, qq, qs, st);
  for (int k = 0; k < kRanks; ++k) {
    const dsk::Fp8Seg seg{w.wqb + k * kQb, w.sqb + k * kQbS, qo + (size_t)k * q * kQ, kQ};
    dsk::gemm_fp8_p(qq, qs, n, &seg, 1, kQLora, st);
  }
}

// Sparse attention of the n rows at pos, a launch a group: qo [4][q][8192] -> o [4][q][8192]. topk [n][kmax].
inline void attend(const Weights& w, int n, int q, const __nv_bfloat16* qo, const int* pos, attn::Rope tab, attn::Window win,
                   attn::Compressed ckv, const int* topk, int kmax, __nv_bfloat16* o, cudaStream_t st) {
  if (n <= 0) return;
  for (int k = 0; k < kRanks; ++k)
    dsk::sparse_attn_p(u16(qo + (size_t)k * q * kQ), pos, n, tab, win, ckv, topk, kmax, w.sink + k * kHeads,
                       u16(o + (size_t)k * q * kQ), st);
}

// o [4][q][8192] -> wo_a a group into oqa / osa [4][q][2048] (where the all-to-all of the path by heads puts them), wo_b a group into part
// [4][q][5120], and the four added in rank order into sub [n][5120].
inline void output(const Weights& w, int n, int q, const __nv_bfloat16* o, uint8_t* oqa, uint8_t* osa, __nv_bfloat16* part,
                   __nv_bfloat16* sub, cudaStream_t st) {
  if (n <= 0) return;
  for (int k = 0; k < kRanks; ++k)
    dsk::gemm_woa_p(o + (size_t)k * q * kQ, n, w.woa + k * kOa, w.soa + k * kOaS, kOPart, kWoaK, kOGroupRows, nullptr,
                    oqa + (size_t)k * q * kOPart, osa + (size_t)k * q * (kOPart / 32), st);
  for (int k = 0; k < kRanks; ++k) {
    const dsk::Fp8Seg seg{w.wob + k * kOb, w.sob + k * kObS, part + (size_t)k * q * kDim, kDim};
    dsk::gemm_fp8_p(oqa + (size_t)k * q * kOPart, osa + (size_t)k * q * (kOPart / 32), n, &seg, 1, kOPart, st);
  }
  dsk::sum4_bf16_p(part, (size_t)q * kDim, (size_t)n * kDim, sub, st);
}

}  // namespace model::rowattn

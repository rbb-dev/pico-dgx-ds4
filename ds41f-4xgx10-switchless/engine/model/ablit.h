// Runtime abliteration (--ablit FILE, repeatable up to kMaxSlots; tools/ablit/make_ablit.py): low-rank linear edits
// of attn.wo_b's and the shared expert's outputs, applied per request instead of baked into weights:
//   wo_b:  y' = R_L * (y - s_0 Q_L (Q_L^T y))    (R_L optional per-row L2 norm restoration, 1 when absent)
//   shexp: y' = y - s_1 Q_L (G_L^T h)
// Q_L is an orthonormal [5120][k] basis (k <= 2; shared across layers in v1, shared or per-layer in v2). StepSamp::ablit
// carries the 1-based slot index (0 = stock, untouched bit for bit; 1..n_slots = loaded variant). Each rank projects its
// own partial sum; linear operators commute with TP=4 all-reduce.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "model/config.h"
#include "model/ops.h"

namespace model {
namespace ablit {

constexpr int kK = 2;          // basis columns the kernels read (a k = 1 file is padded with a zero column)
constexpr int kMaxSlots = 4;   // concurrent loaded variants (slot 0 = stock, slots 1..kMaxSlots = --ablit files)
constexpr uint32_t kFlagPerLayerQ = 1u;  // v2: Q is [layers][5120][k] instead of shared [5120][k]
constexpr uint32_t kFlagRowScale = 2u;   // v2: per-layer row scale R [layers][5120] follows G
constexpr uint32_t kFlagFfnAll = 4u;     // v2: s[L][1] projects full FFN output (routed + shared experts) directly; G omitted

struct Slot {
  bool ffn_all = false;
  float s[kLayers][2] = {};   // [layer][0: wo_b, 1: shared expert or full FFN when ffn_all]
  float* Q[kLayers] = {};     // device [5120][kK] per layer (shared pointer when v1 or !(flags & kFlagPerLayerQ))
  float* R[kLayers] = {};     // device [5120] per-row scale on wo_b output (nullptr when absent or s[L][0] == 0)
  float* G[kLayers] = {};     // device [576][kK], this rank's rows; nullptr where s[L][1] is 0 or ffn_all
};

struct Pack {
  bool on = false;
  int n_slots = 0;
  Slot slots[kMaxSlots] = {};
  // prefill: the shared expert's dot products of the chunk's rows on this rank, and every rank's
  float *c_part = nullptr, *c_all = nullptr;
  int c_rows = 0;  // rows c_part holds (even: the all-gather moves multiples of 16 bytes)

  bool any_wo_b(int L) const {
    for (int i = 0; i < n_slots; ++i)
      if (slots[i].s[L][0] != 0.f) return true;
    return false;
  }
  bool any_shexp(int L) const {
    for (int i = 0; i < n_slots; ++i)
      if (!slots[i].ffn_all && slots[i].s[L][1] != 0.f) return true;
    return false;
  }
  bool any_ffn_all(int L) const {
    for (int i = 0; i < n_slots; ++i)
      if (slots[i].ffn_all && slots[i].s[L][1] != 0.f) return true;
    return false;
  }
  bool slot_shexp(int slot, int L) const {
    return slot >= 1 && slot <= n_slots && !slots[slot - 1].ffn_all && slots[slot - 1].s[L][1] != 0.f;
  }
  bool slot_ffn_all(int slot, int L) const {
    return slot >= 1 && slot <= n_slots && slots[slot - 1].ffn_all && slots[slot - 1].s[L][1] != 0.f;
  }
};

// Slot index from Sampling::ablit (0 = stock, 1..kMaxSlots = loaded variant).
inline int slot_of(float v) { return v >= 0.5f ? (int)(v + 0.5f) : 0; }

// Reads and checks a v1 or v2 DSGB10AB file and uploads Q, optional R, and this rank's G slices into the next slot.
// Returns the 1-based slot index (1..kMaxSlots). Dies on a bad file or too many slots.
int load(Pack& p, const std::string& path, int rank);
// Room for a prefill chunk of M rows (c_part, c_all).
void reserve(Pack& p, int M);

// The rows of a step (decode, verify, a batch, a wide step): row r's slot from in->samp[in->sess[r]].ablit.
// One launch handles mixed batches of stock and all loaded variants simultaneously.
void rows_bf16(uint16_t* y, int R, int ld, const Pack& p, int L, const ops::StepIn* in, cudaStream_t st);
// The shared expert's share of a step's MoE partial y (fp32 [R][ld]): hq / hs the shared expert's activations as
// the MoE kernels left them (e4m3 [R][576] with row stride hq_row; ue8m0 per 32 with row stride hs_row).
void shexp(float* y, int R, int ld, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row, const Pack& p,
           int L, const ops::StepIn* in, cudaStream_t st);
// Full FFN output projection (kFlagFfnAll slots: projects routed + shared expert sum y in-place before all-reduce).
void ffn_rows_f32(float* y, int R, int ld, const Pack& p, int L, const ops::StepIn* in, cudaStream_t st);

// Prefill (one session a chunk, so one slot for every row; the caller skips all of it at slot 0):
void rows_bf16_lam(uint16_t* y, int n, int ld, const Pack& p, int L, float ablit, cudaStream_t st);
// Full FFN output projection on prefill sub-layer output (kFlagFfnAll slots, bf16 [n][ld]).
void ffn_rows_bf16_lam(uint16_t* y, int n, int ld, const Pack& p, int L, float ablit, cudaStream_t st);
// c_part [M][kK] = G^T h for the chunk's M rows (this rank's share of the dot products)
void shexp_dots(const Pack& p, int L, int M, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row,
                cudaStream_t st, int slot = 1);
// y (bf16 [n][ld], rows [r0, r0 + n) of the chunk): minus s Q c, c every rank's c_all rows summed in rank order
void shexp_apply_bf16(uint16_t* y, int n, int ld, int r0, int M, const Pack& p, int L, float ablit, cudaStream_t st);

}  // namespace ablit
}  // namespace model

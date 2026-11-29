// Whether the served e4m3 x e2m1 MMA (kind::mxf8f6f4, block-scaled, m16n8k32) ignores the padding bits of the e2m1 container
// (PTX: one value per byte, in bits 5:2; bits 7:6 and 1:0 "padding"). Every D is compared bit for bit between B as given and
// B & 0x3C3C3C3C:
//   test 1: each of a lane's 8 B bytes (b0 bytes 0-3, b1 bytes 0-3) set to each of the 256 byte values in every lane, the other
//           bytes zero, A cycling through the e4m3 codes (NaN codes left out), scales swept, C zero and random;
//   test 2: 2^24 random operands (all 32 bits of b0 and b1 random, random A, scales and C) against the masked operands;
//   control: the same random operands against B & 0x1C1C1C1C (a value bit dropped) must differ.
// A difference is counted by the padding bits that were set (bits 1:0 only, bits 7:6 only, both). Prints PAD-IGNORED when tests
// 1 and 2 find no difference and the control finds differences.
// The snippet kernels at the end are not run: `cuobjdump -sass` of this binary counts the instructions between a lane's 16-byte
// load and its four MMAs for today's whole-word split and for the pair-order forms (masked; padding ignored).
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

#include "kernels/common.cuh"

namespace {
using namespace dsk;  // mma_e4m3_e2m1, e2m1x8_split, ldg_stream128

__device__ __forceinline__ uint32_t mix(uint64_t& s) {  // splitmix64, 32 bits a call
  s += 0x9E3779B97F4A7C15ull;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return (uint32_t)(z ^ (z >> 31));
}
// four e4m3 bytes with no NaN code (0x7F, 0xFF)
__device__ __forceinline__ uint32_t no_nan(uint32_t a) {
  uint32_t r = a;
  for (int i = 0; i < 4; ++i)
    if (((r >> (8 * i)) & 0x7Fu) == 0x7Fu) r &= ~(1u << (8 * i));  // 0x7F -> 0x7E, 0xFF -> 0xFE
  return r;
}
__device__ __forceinline__ bool same(const float (&x)[4], const float (&y)[4]) {
  bool s = true;
  for (int i = 0; i < 4; ++i) s &= __float_as_uint(x[i]) == __float_as_uint(y[i]);
  return s;
}
// the padding bits a word pair carries: 1 = only bits 1:0 set somewhere, 2 = only bits 7:6, 3 = both
__device__ __forceinline__ int pad_class(uint32_t b0, uint32_t b1) {
  const bool lo = ((b0 | b1) & 0x03030303u) != 0, hi = ((b0 | b1) & 0xC0C0C0C0u) != 0;
  return (lo ? 1 : 0) | (hi ? 2 : 0);
}

// counts[0..3]: differences by pad class (test 1 + 2), counts[4]: control differences, counts[5]: MMAs compared
__global__ void k_pad_bytes(unsigned long long* counts, int pass) {
  const int lane = threadIdx.x & 31;
  uint64_t s = 0x1234567ull + 977ull * pass + 31ull * blockIdx.x;
  for (int pos = 0; pos < 8; ++pos)
    for (int v = 0; v < 256; ++v) {
      const uint32_t byte = (uint32_t)v << (8 * (pos & 3));
      const uint32_t b0 = pos < 4 ? byte : 0u, b1 = pos < 4 ? 0u : byte;
      const uint32_t code = (uint32_t)((v + pass * 37 + lane * 13) & 0xFF);
      const uint32_t a = no_nan(code * 0x01010101u ^ (mix(s) & 0x7F7F7F7Fu));
      const uint32_t sfa = 120u + (uint32_t)((pass + v) % 15), sfb = 120u + (uint32_t)((pass * 7 + pos) % 15);
      float c0[4], c1[4];
      for (int i = 0; i < 4; ++i) c0[i] = c1[i] = (pass & 1) ? __uint_as_float((mix(s) & 0x807FFFFFu) | 0x3F000000u) : 0.f;
      const uint32_t a1 = no_nan(a ^ 0x01010101u), a2 = no_nan(a + 0x02020202u), a3 = no_nan(a ^ 0x10101010u);
      mma_e4m3_e2m1(c0, a, a1, a2, a3, b0, b1, sfa, sfb);
      mma_e4m3_e2m1(c1, a, a1, a2, a3, b0 & 0x3C3C3C3Cu, b1 & 0x3C3C3C3Cu, sfa, sfb);
      const bool eq = same(c0, c1);
      const unsigned ballot = __ballot_sync(0xffffffffu, !eq);
      if (lane == 0) {
        atomicAdd(counts + 5, 1ull);
        if (ballot) atomicAdd(counts + pad_class(b0, b1), 1ull);
      }
    }
}

__global__ void k_pad_random(unsigned long long* counts, int iters, int seed) {
  const int lane = threadIdx.x & 31;
  uint64_t s = (uint64_t)seed * 0x100000001B3ull + (uint64_t)(blockIdx.x * blockDim.x + threadIdx.x) * 0x9E3779B1ull;
  for (int it = 0; it < iters; ++it) {
    const uint32_t a0 = no_nan(mix(s)), a1 = no_nan(mix(s)), a2 = no_nan(mix(s)), a3 = no_nan(mix(s));
    const uint32_t b0 = mix(s), b1 = mix(s);
    const uint32_t sfa = 112u + (mix(s) % 31u), sfb = 112u + (mix(s) % 31u);
    float c0[4], c1[4], c2[4];
    for (int i = 0; i < 4; ++i) c0[i] = c1[i] = c2[i] = __uint_as_float((mix(s) & 0x807FFFFFu) | 0x3E000000u);
    mma_e4m3_e2m1(c0, a0, a1, a2, a3, b0, b1, sfa, sfb);
    mma_e4m3_e2m1(c1, a0, a1, a2, a3, b0 & 0x3C3C3C3Cu, b1 & 0x3C3C3C3Cu, sfa, sfb);
    mma_e4m3_e2m1(c2, a0, a1, a2, a3, b0 & 0x1C1C1C1Cu, b1 & 0x1C1C1C1Cu, sfa, sfb);  // the control
    const unsigned d = __ballot_sync(0xffffffffu, !same(c0, c1)), dc = __ballot_sync(0xffffffffu, !same(c1, c2));
    if (lane == 0) {
      atomicAdd(counts + 5, 1ull);
      if (d) atomicAdd(counts + 3, 1ull);  // random words carry both padding classes
      if (dc) atomicAdd(counts + 4, 1ull);
    }
  }
}

}  // namespace

// ---- snippets for cuobjdump (not run): a lane's 16 loaded bytes -> four MMAs (external, so the compiler emits them)
namespace snip {
using namespace dsk;
__global__ void k_snip_split(const uint4* w, float* out, uint32_t a, uint32_t sf) {
  const uint4 x = ldg_stream128(w + threadIdx.x);
  float c[4] = {};
  const uint32_t ws[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t lo, hi;
    e2m1x8_split(ws[i], lo, hi);
    mma_e4m3_e2m1(c, a, a, a, a, lo, hi, sf, sf);
  }
  out[threadIdx.x] = c[0] + c[1] + c[2] + c[3];
}
__device__ __forceinline__ uint32_t rotr4(uint32_t x) { return __funnelshift_r(x, x, 4); }
__global__ void k_snip_pair(const uint4* w, float* out, uint32_t a, uint32_t sf) {  // the pair order, masked (documented)
  const uint4 x = ldg_stream128(w + threadIdx.x);
  float c[4] = {};
  const uint32_t M = 0x3C3C3C3Cu;
  mma_e4m3_e2m1(c, a, a, a, a, x.x & M, x.y & M, sf, sf);
  mma_e4m3_e2m1(c, a, a, a, a, rotr4(x.x) & M, rotr4(x.y) & M, sf, sf);
  mma_e4m3_e2m1(c, a, a, a, a, x.z & M, x.w & M, sf, sf);
  mma_e4m3_e2m1(c, a, a, a, a, rotr4(x.z) & M, rotr4(x.w) & M, sf, sf);
  out[threadIdx.x] = c[0] + c[1] + c[2] + c[3];
}
__global__ void k_snip_pairpad(const uint4* w, float* out, uint32_t a, uint32_t sf) {  // the pair order, padding ignored
  const uint4 x = ldg_stream128(w + threadIdx.x);
  float c[4] = {};
  mma_e4m3_e2m1(c, a, a, a, a, x.x, x.y, sf, sf);
  mma_e4m3_e2m1(c, a, a, a, a, rotr4(x.x), rotr4(x.y), sf, sf);
  mma_e4m3_e2m1(c, a, a, a, a, x.z, x.w, sf, sf);
  mma_e4m3_e2m1(c, a, a, a, a, rotr4(x.z), rotr4(x.w), sf, sf);
  out[threadIdx.x] = c[0] + c[1] + c[2] + c[3];
}

}  // namespace snip

int main() {
  unsigned long long* d;
  cudaMalloc(&d, 6 * sizeof(unsigned long long));
  cudaMemset(d, 0, 6 * sizeof(unsigned long long));
  for (int pass = 0; pass < 64; ++pass) k_pad_bytes<<<1, 32>>>(d, pass);
  if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL: test 1 did not run\n"); return 2; }
  unsigned long long h1[6];
  cudaMemcpy(h1, d, sizeof h1, cudaMemcpyDeviceToHost);
  std::printf("test 1 (each B byte x 256 values, 64 passes): %llu warp MMAs compared; differences: bits 1:0 only %llu, bits 7:6 "
              "only %llu, both %llu\n", h1[5], h1[1], h1[2], h1[3]);
  cudaMemset(d, 0, 6 * sizeof(unsigned long long));
  // 2^24 warp MMAs: 512 blocks x 4 warps x 8,192 iterations
  k_pad_random<<<512, 128>>>(d, 8192, 7);
  if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL: test 2 did not run\n"); return 2; }
  unsigned long long h2[6];
  cudaMemcpy(h2, d, sizeof h2, cudaMemcpyDeviceToHost);
  std::printf("test 2 (random operands): %llu warp MMAs compared; differences raw vs & 0x3C: %llu; CONTROL & 0x1C differs in %llu\n",
              h2[5], h2[3], h2[4]);
  const bool ignored = h1[1] + h1[2] + h1[3] + h2[3] == 0 && h2[4] > 0;
  std::printf("%s\n", ignored ? "PAD-IGNORED: the MMA gave the same bits for every padding pattern; the control differs"
                              : h2[4] == 0 ? "FAIL: the control found no difference: the comparison cannot fail"
                                           : "PAD-MATTERS: some padding bits change D (see the classes above)");
  return 0;
}

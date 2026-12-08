// The exact shared steps' settings (docs/batching.md, "Exact shared steps"): their ranges and parsers, on the host, no GPU
// (tests/exact_rule_test.cpp). model.cu reads the values through these; server/main.cpp refuses a start whose value is outside
// its range (exact_env_error), so a mistyped value never runs as another one.
//
//   DSGB10_NORM_EXACT       0 | 1       the separate RMSNorm launches of a 9..64-row step add a row's squares in the fused kernels' order
//   DSGB10_WIDE_EXACT       0..95       bit set of the families of a 17..64-row step that run through the decode kernels' sums:
//                                       1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the gate, 8 the MoE, 16 the Engram's GEMV;
//                                       64 runs the selected families through the row-group kernels (one read of the weights);
//                                       95 = all of them. Bit 32 is not a family.
//   DSGB10_WIDE_EXACT_MT    1 | 2       wo_b's row-group kernel's tiles of 8 weight rows per warp (the same bits)
//   DSGB10_WIDE_EXACT_RS    0 | 1       the exact wide FP8 sites run the activation tile and the slice-serial kernel (the same bits)
//   DSGB10_WIDE_EXACT_GQ    0 | 2 | 4 (+16)   moe_rows' groups of 16 row slots a pass; + 16: the raw scales are read
//   DSGB10_WIDE_EXACT_SH    0 | 1       with the row-group MoE (bits 8 and 64): the shared expert's tasks on the side stream, beside the gate and the
//                                       router (1), or inside the routed up kernel (0); unset follows DSGB10_WIDE_SH
//   DSGB10_R16_EXACT        0..63       test only: the 9..16-row families run as two groups of 8 rows (bits as WIDE_EXACT, 32 the head)
#pragma once
#include <cstdio>
#include <cstdlib>

namespace model::exact {

// A whole decimal number, no sign, no trailing text. false: not one.
inline bool parse_uint(const char* e, int* v) {
  if (!e || !*e) return false;
  long x = 0;
  for (const char* p = e; *p; ++p) {
    if (*p < '0' || *p > '9') return false;
    x = x * 10 + (*p - '0');
    if (x > 1000000) return false;
  }
  *v = (int)x;
  return true;
}

constexpr int kWideFamilies = 1 | 2 | 4 | 8 | 16;  // wq_a/wq_b, wo, gate, MoE, Engram
constexpr int kWideRowGroup = 64;                  // the row-group kernels
constexpr int kWideMax = kWideFamilies | kWideRowGroup;

// Each returns the setting's value (unset or empty: the default, which is the present behaviour) or -1 when the text is not
// a value of its range.
inline int norm_exact(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_uint(e, &v) && v <= 1 ? v : -1;
}
inline int wide_exact(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_uint(e, &v) && v <= kWideMax && !(v & 32) ? v : -1;
}
inline int wide_mt(const char* e) {
  if (!e || !*e) return 1;
  int v;
  return parse_uint(e, &v) && (v == 1 || v == 2) ? v : -1;
}
inline int wide_rs(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_uint(e, &v) && v <= 1 ? v : -1;
}
inline int wide_gq(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_uint(e, &v) && (v & ~16) <= 4 && ((v & 15) == 0 || (v & 15) == 2 || (v & 15) == 4) ? v : -1;
}
// DSGB10_WIDE (model/spec.cu): the rows a batch spec step may reach. Unset, empty, or at most `decode` rows (kDecodeRows): 0, the steps
// stay within `decode` rows. Above: the value, at most `build` (the build's kMaxRows, 64 or 96: a larger value is that limit). `clamped`
// (optional) is set when the value was above the build's: a start says so, so that a limit asked of a 64 build is never read as in force.
inline int wide_rows(const char* e, int decode, int build, bool* clamped = nullptr) {
  const int v = e && *e ? std::atoi(e) : 0;
  if (clamped) *clamped = v > build;
  return v > decode ? (v < build ? v : build) : 0;
}
// follow: DSGB10_WIDE_SH's value, the default of an unset or empty setting.
inline int wide_exact_sh(const char* e, bool follow) {
  if (!e || !*e) return follow ? 1 : 0;
  int v;
  return parse_uint(e, &v) && v <= 1 && e[1] == 0 ? v : -1;
}
inline int r16_exact(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_uint(e, &v) && v <= 63 ? v : -1;
}

// DSGB10_NARROW_MOE (test switch; unset, empty or 0: off): a decode step of LO..16 rows runs its experts with the wide exact steps'
// kernels. LO = 2..16; + 32: the up kernel's one-group build (the same bits).
inline int narrow_moe(const char* e) {
  if (!e || !*e) return 0;
  int v;
  if (!parse_uint(e, &v)) return -1;
  return v == 0 || (v <= 63 && (v & 31) >= 2 && (v & 31) <= 16) ? v : -1;
}

// The first setting of the six whose text is outside its range, as "NAME=text: what it takes" in msg; 0 when all are fine.
inline int env_error(const char* norm, const char* wide, const char* mt, const char* gq, const char* r16, const char* sh, char* msg,
                     size_t n) {
  if (norm_exact(norm) < 0) return std::snprintf(msg, n, "DSGB10_NORM_EXACT=%s: 0 or 1", norm), 1;
  if (wide_exact(wide) < 0)
    return std::snprintf(msg, n, "DSGB10_WIDE_EXACT=%s: 0..95 without bit 32 (1 2 4 8 16 families, 64 row groups, 95 all)", wide), 1;
  if (wide_mt(mt) < 0) return std::snprintf(msg, n, "DSGB10_WIDE_EXACT_MT=%s: 1 or 2", mt), 1;
  if (wide_gq(gq) < 0) return std::snprintf(msg, n, "DSGB10_WIDE_EXACT_GQ=%s: 0, 2 or 4, plus 16 for the raw scales", gq), 1;
  if (r16_exact(r16) < 0) return std::snprintf(msg, n, "DSGB10_R16_EXACT=%s: 0..63", r16), 1;
  if (wide_exact_sh(sh, false) < 0) return std::snprintf(msg, n, "DSGB10_WIDE_EXACT_SH=%s: 0 or 1", sh), 1;
  return 0;
}
inline int env_error(const char* norm, const char* wide, const char* mt, const char* gq, const char* r16, char* msg,
                     size_t n) {
  return env_error(norm, wide, mt, gq, r16, nullptr, msg, n);
}
inline int env_error(char* msg, size_t n) {
  if (narrow_moe(std::getenv("DSGB10_NARROW_MOE")) < 0)
    return std::snprintf(msg, n, "DSGB10_NARROW_MOE=%s: 0, or 2..16 (the fewest rows), plus 32 for the one-group build",
                         std::getenv("DSGB10_NARROW_MOE")), 1;
  if (wide_rs(std::getenv("DSGB10_WIDE_EXACT_RS")) < 0)
    return std::snprintf(msg, n, "DSGB10_WIDE_EXACT_RS=%s: 0 or 1", std::getenv("DSGB10_WIDE_EXACT_RS")), 1;
  return env_error(std::getenv("DSGB10_NORM_EXACT"), std::getenv("DSGB10_WIDE_EXACT"), std::getenv("DSGB10_WIDE_EXACT_MT"),
                   std::getenv("DSGB10_WIDE_EXACT_GQ"), std::getenv("DSGB10_R16_EXACT"), std::getenv("DSGB10_WIDE_EXACT_SH"), msg, n);
}

}  // namespace model::exact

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
//   DSGB10_WIDE_EXACT_RS    0 | 1 | 2   the exact wide FP8 sites run the activation tile and the slice-serial kernel (the same bits):
//                                       1 every site at every row count, 2 each site by the step's rows (rs_runs), 0 none
//   DSGB10_WIDE_EXACT_GQ    0 | 2 | 4 (+16)   moe_rows' groups of 16 row slots a pass; + 16: the raw scales are read
//   DSGB10_WIDE_EXACT_SH    0 | 1       with the row-group MoE (bits 8 and 64): the shared expert's tasks on the side stream, beside the gate and the
//                                       router (1), or inside the routed up kernel (0); unset follows DSGB10_WIDE_SH
//   DSGB10_R16_EXACT        0..63       test only: the 9..16-row families run as two groups of 8 rows (bits as WIDE_EXACT, 32 the head)
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
  return parse_uint(e, &v) && v <= 2 ? v : -1;
}
// The exact wide FP8 sites, for rs_runs
enum RsSite : int { kRsWqaWkv = 0, kRsWqb = 1, kRsWqbIx = 2, kRsWob = 3, kRsEngram = 4 };
// Whether a site runs the slice-serial kernel in a step of `rows` rows (mode: DSGB10_WIDE_EXACT_RS). Both forms give the same
// bits; mode 2 takes the faster by the kernel test's TIME lines on the 96-row build (ms a layer, row-group / slice-serial):
// wq_a + wkv 0.013 / 0.023 at 17 rows, 0.016 / 0.024 at 32, 0.023 / 0.028 at 48, 0.033 / 0.037 at 64, 0.045 / 0.049 at 80,
// 0.050 / 0.049 at 96; wq_b with the indexer's head 0.065 / 0.068 at 17, 0.066 / 0.069 at 32, 0.074 / 0.069 at 48; wq_b alone and
// wo_b equal at 17 rows and the slice-serial kernel faster from 32 (wo_b 0.095 / 0.052 at 64). The Engram's GEMV keeps it.
// Past 96 rows every site takes the slice-serial kernel, as mode 1.
inline bool rs_runs(int mode, int site, int rows) {
#ifdef PICO_OLD_RULES
  (void)site, (void)rows;
  return mode != 0;  // the older rule: one form for every site and row count
#else
  if (mode != 2) return mode == 1;
  switch (site) {
    case kRsWqaWkv: return rows > 80;
    case kRsWqbIx: return rows > 32;
    default: return true;
  }
#endif
}
inline int wide_gq(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_uint(e, &v) && (v & ~16) <= 4 && ((v & 15) == 0 || (v & 15) == 2 || (v & 15) == 4) ? v : -1;
}
// DSGB10_WIDE (model/spec.cu): the rows a batch spec step may reach. Unset, empty, or at most `decode` rows (kDecodeRows): 0, the steps
// stay within `decode` rows. Above: the value, at most `build` (the build's kMaxRows, 64, 96 or 128: a larger value is that limit). `clamped`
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

// The wide steps' settings the four ranks must share (server/main.cpp compares them at the start): the build's row limit (kMaxRows:
// 64, 96 or 128), the limit in force (DSGB10_WIDE after the build's clamp) and the measured prices of the bodies past 96 rows
// (DSGB10_WIDE_PRICE; zeros: off). A rank built for 96 beside ranks built for 128 captures other bodies and another StepIn, and a step
// past 96 rows then waits for a collective the other rank never makes: a hang, not an error. So a difference ends the start.
// The gate's other per-rank inputs: DSGB10_WIDE_COST (cost), DSGB10_WIDE_SMIN (smin), DSGB10_BATCH_TRIM (trim16)
// and DSGB10_BATCH_TRIM_COST (tc): each rank fills its own StepIn / gate graph from them, and the gate chooses the rows from them.
// The other inputs of a step's rows, its gates and its draft pass that each rank reads from its own environment (a DSGB10_
// line in rank 0's pico.env reaches no other rank, and a rank that chooses other rows or drafts waits at the first step where the
// choices part). Compared by their texts as each rank sees them, one hash a name; the confidence network's file by its content.
inline constexpr const char* kAgreeEnv[] = {"DSGB10_BUDGET",   "DSGB10_WIDE_S",  "DSGB10_BATCH_CAL", "DSGB10_BATCH_CF",  "DSGB10_CF_ALPHA",
                                            "DSGB10_RELAX_THRESH", "DSGB10_RELAX", "DSGB10_RELAX_P", "DSGB10_DRAFT_MAX", "DSGB10_DRAFT_DYN",
                                            "DSGB10_DRAFT1",   "DSGB10_HEAD4_C1", "DSGB10_CERT",      "DSGB10_TF_SESSROWS",
                                            "DSGB10_CF_TAIL",  "DSGB10_WIDE_AR",  "DSGB10_RING_RSBAL"};
inline constexpr int kAgreeEnvN = (int)(sizeof kAgreeEnv / sizeof kAgreeEnv[0]);
inline uint32_t fnv32(const void* p, size_t n, uint32_t h = 2166136261u) {
  const unsigned char* b = (const unsigned char*)p;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 16777619u;
  return h;
}
inline uint32_t env_text_hash(const char* v) { return v ? fnv32(v, std::strlen(v)) | 1u : 0u; }  // 0: unset (never a set text's hash)
struct WideAgree {
  int build_rows = 0, wide_rows = 0;
  float price[4] = {0.f, 0.f, 0.f, 0.f};
  float cost[4] = {0.f, 0.f, 0.f, 0.f};
  float smin = 0.f;
  int trim16 = 0;
  float tc[2] = {0.f, 0.f};
  uint32_t env[kAgreeEnvN] = {};  // env_text_hash of each kAgreeEnv name
  uint32_t cf_file = 0;           // DSGB10_CF_MLP's file by content (0: none)
};
// The first difference between rank 0 and another of the n ranks, in words, into msg; 0 when all agree. Built with -DPICO_OLD_RULES
// (the test's RED: no comparison) it says 0 always.
inline int wide_disagree(const WideAgree* all, int n, char* msg, size_t len) {
#ifndef PICO_OLD_RULES
  for (int r = 1; r < n; ++r) {
    if (all[r].build_rows != all[0].build_rows)
      return std::snprintf(msg, len, "the build's row limit (DSK_WIDE_ROWS) is %d on rank 0 and %d on rank %d: build every Spark's engine "
                           "alike", all[0].build_rows, all[r].build_rows, r), 1;
    if (all[r].wide_rows != all[0].wide_rows)
      return std::snprintf(msg, len, "the row limit in force (DSGB10_WIDE) is %d on rank 0 and %d on rank %d: set it alike on every Spark",
                           all[0].wide_rows, all[r].wide_rows, r), 1;
    for (int i = 0; i < 4; ++i)
      if (all[r].price[i] != all[0].price[i])
        return std::snprintf(msg, len, "DSGB10_WIDE_PRICE's ratio %d is %g on rank 0 and %g on rank %d: set it alike on every Spark (or on "
                             "none)", i + 1, all[0].price[i], all[r].price[i], r), 1;
#ifndef PICO_AGREE_LIMITS_ONLY  // the gate's inputs (the RED: -DPICO_AGREE_LIMITS_ONLY compares the row limits and prices only)
    for (int i = 0; i < 4; ++i)
      if (all[r].cost[i] != all[0].cost[i])
        return std::snprintf(msg, len, "DSGB10_WIDE_COST's term %d is %g on rank 0 and %g on rank %d: set it alike on every Spark (or on "
                             "none)", i + 1, all[0].cost[i], all[r].cost[i], r), 1;
    if (all[r].smin != all[0].smin)
      return std::snprintf(msg, len, "DSGB10_WIDE_SMIN is %g on rank 0 and %g on rank %d: set it alike on every Spark (or on none)",
                           all[0].smin, all[r].smin, r), 1;
    if (all[r].trim16 != all[0].trim16 || all[r].tc[0] != all[0].tc[0] || all[r].tc[1] != all[0].tc[1])
      return std::snprintf(msg, len, "the batch gate's trim (DSGB10_BATCH_TRIM %d, DSGB10_BATCH_TRIM_COST %g,%g on rank 0; %d, %g,%g on rank "
                           "%d): set them alike on every Spark (or on none)", all[0].trim16, all[0].tc[0], all[0].tc[1], all[r].trim16,
                           all[r].tc[0], all[r].tc[1], r), 1;
#endif
#if !defined(PICO_AGREE_LIMITS_ONLY) && !defined(PICO_AGREE_NO_ENV)  // the environment's inputs (RED: -DPICO_AGREE_NO_ENV leaves them out)
    for (int i = 0; i < kAgreeEnvN; ++i)
      if (all[r].env[i] != all[0].env[i])
        return std::snprintf(msg, len, "%s is not the same on rank 0 and rank %d (%s): each rank reads it itself, so set it with --setenv "
                             "(every rank), never only in rank 0's environment", kAgreeEnv[i], r,
                             all[0].env[i] && all[r].env[i] ? "another value" : all[0].env[i] ? "unset on that rank" : "unset on rank 0"), 1;
    if (all[r].cf_file != all[0].cf_file)
      return std::snprintf(msg, len, "DSGB10_CF_MLP's file is not the same on rank 0 and rank %d (%s): copy the same file to every Spark", r,
                           all[0].cf_file && all[r].cf_file ? "other contents" : "set on one only"), 1;
#endif
  }
#else
  (void)all, (void)n, (void)msg, (void)len;
#endif
  return 0;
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
    return std::snprintf(msg, n, "DSGB10_WIDE_EXACT_RS=%s: 0, 1 or 2", std::getenv("DSGB10_WIDE_EXACT_RS")), 1;
  return env_error(std::getenv("DSGB10_NORM_EXACT"), std::getenv("DSGB10_WIDE_EXACT"), std::getenv("DSGB10_WIDE_EXACT_MT"),
                   std::getenv("DSGB10_WIDE_EXACT_GQ"), std::getenv("DSGB10_R16_EXACT"), std::getenv("DSGB10_WIDE_EXACT_SH"), msg, n);
}

}  // namespace model::exact

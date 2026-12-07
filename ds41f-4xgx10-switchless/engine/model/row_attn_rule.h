// The prompt pass's attention by rows (DSGB10_PF_DP; prefill.cu's attention_p): the settings, the rule that says which passes take
// it, and the sizes of the weights it needs whole. Host only, no GPU (tests/row_attn_rule_test.cpp); the launches are in row_attn.h.
//
//   DSGB10_PF_DP        0 | 1     1: on the encoder's layers each rank computes the attention of its own rows with all 64 heads, in place
//                                 of every row with its own 16. Unset or 0: by heads, and the weights below are not held. Served: 1 (server/served.h).
//   DSGB10_PF_DP_ROWS   1..1000000  the smallest pass that goes by rows (default 1,024: the ranks' shares are rounded to 8 rows, which costs
//                                 a short pass more than it gains). Both ways give the same bits, so it is a speed setting only.
// The four ranks must hold the same values: the two ways issue different collectives (server/main.cpp compares them at the start).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "model/config.h"
#include "model/exact_rule.h"

namespace model::rowattn {

constexpr int kEncoder = 20;  // layers 0-19: the only ones a prompt runs on all its rows (docs/ced.md)
constexpr int kMinRows = 1024;

// One rank's quarter of wq_b and wo_a and their scales, and its 16 attention sinks: the bytes of a slot of the whole buffers.
constexpr size_t kQb = (size_t)kQ * kQLora, kQbS = (size_t)(kQ / 32) * (kQLora / 32);
constexpr size_t kOa = (size_t)kOPart * kWoaK, kOaS = (size_t)(kOPart / 32) * (kWoaK / 32);
constexpr size_t kOb = (size_t)kDim * kOPart, kObS = (size_t)(kDim / 32) * (kOPart / 32);  // wo_b: whole already, by heads too
constexpr size_t kSink = (size_t)kHeads * sizeof(float);
static_assert(kQb % 64 == 0 && kQbS % 64 == 0 && kOa % 64 == 0 && kOaS % 64 == 0 && kSink % 16 == 0,
              "a slot of a gathered weight keeps every rank's slice aligned");
// The whole buffers of the encoder's layers on one rank, and what they add beside the rank's own quarter of wq_b and wo_a (which decode
// reads in its slot, so that it is held once).
constexpr size_t kWholeBytes = (size_t)kEncoder * kRanks * (kQb + kQbS + kOa + kOaS + kSink);
constexpr size_t kOwnBytes = (size_t)kEncoder * (kQb + kQbS + kOa + kOaS);

struct Settings {
  int32_t on = 0, min_rows = kMinRows;
};

// Each returns the setting's value (unset or empty: the default) or -1 when the text is not a value of its range.
inline int parse_on(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return exact::parse_uint(e, &v) && v <= 1 ? v : -1;
}
inline int parse_rows(const char* e) {
  if (!e || !*e) return kMinRows;
  int v;
  return exact::parse_uint(e, &v) && v >= 1 ? v : -1;
}
inline int env_error(const char* on, const char* rows, char* msg, size_t n) {
  if (parse_on(on) < 0) return std::snprintf(msg, n, "DSGB10_PF_DP=%s: 0 or 1", on), 1;
  if (parse_rows(rows) < 0) return std::snprintf(msg, n, "DSGB10_PF_DP_ROWS=%s: 1 to 1000000 rows", rows), 1;
  return 0;
}
inline int env_error(char* msg, size_t n) { return env_error(std::getenv("DSGB10_PF_DP"), std::getenv("DSGB10_PF_DP_ROWS"), msg, n); }
inline Settings settings(const char* on, const char* rows) {  // a text outside its range: off (main.cpp has refused the start)
  Settings s;
  if (parse_on(on) == 1 && parse_rows(rows) > 0) s.on = 1, s.min_rows = parse_rows(rows);
  return s;
}
inline Settings from_env() { return settings(std::getenv("DSGB10_PF_DP"), std::getenv("DSGB10_PF_DP_ROWS")); }

// Whether the weights of layer L are held whole.
inline bool holds(const Settings& s, int L) { return s.on && L >= 0 && L < kEncoder; }
// Whether layer L of a pass of M rows goes by rows: a function of what every rank knows alike (the settings, the layer, the pass, the row
// set), so the four ranks issue the same collectives. q: the pass's rows a rank (q_rows(M)); cap: the rows its buffers were made for, whose
// query and output buffers hold cap rows of 16 heads and must take 4 head groups of q rows. One answer for every layer of the encoder: a
// layer that reads another's top-k (config.h index_source, at most 19 here) reads its own rows of it, which by rows is all there is.
inline bool by_rows(const Settings& s, int L, int M, int q, int cap) {
  return holds(s, L) && M >= s.min_rows && kRanks * q <= cap;
}

}  // namespace model::rowattn

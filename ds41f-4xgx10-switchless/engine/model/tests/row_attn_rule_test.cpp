// The prompt attention by rows (model/row_attn_rule.h), on the host, no GPU. Holds:
//  R1  DSGB10_PF_DP: unset, empty and 0 are off, 1 is on; 2, -1, "01x", " 1" and "on" are refused, with the name and the text in the message
//  R2  DSGB10_PF_DP_ROWS: unset 1,024; 1 to 1,000,000; 0, signs and text are refused; without DSGB10_PF_DP=1 it turns nothing on
//  R3  off: no layer is held and no pass goes by rows, whatever its size (the path by heads, no new buffer)
//  R4  on: layers 0-19 only, from the threshold on, and only where four head groups of the pass's rows fit the row buffers
//  R5  for every pass size up to 16,384 on buffers of a multiple of 32 rows the buffers fit: the threshold alone decides
//  R6  every layer of the encoder answers alike, so a layer that reads another's top-k (config.h) reads rows its own rank made
//  R7  the bytes: 1,081 MiB beside the rank's own quarters (the design's figure), slots of the sizes the weight file's tensors have
// Every rule has its control: a wrong rule compiled into this test must FAIL the same check ("control rejected").
// Command: row_attn_rule_test (exit 0 = all pass)
#include <cstdio>
#include <cstring>
#include <string>

#include "model/row_attn_rule.h"

namespace {

using namespace model;
using namespace model::rowattn;

int fails = 0, checks = 0;
bool quiet = false;  // a control's expected failures are not printed
void check(bool ok, const char* what, long a = 0, long b = 0) {
  ++checks;
  if (ok) return;
  if (++fails <= 40 && !quiet) std::printf("FAIL: %s (%ld, %ld)\n", what, a, b);
}

int q_of(int M) { return ((M + 3) / 4 + 7) & ~7; }  // model/prefill.h q_rows

using Rule = bool (*)(const Settings&, int, int, int, int);
bool no_layers(const Settings& s, int, int M, int q, int cap) { return s.on && M >= s.min_rows && 4 * q <= cap; }  // every layer
bool no_fit(const Settings& s, int L, int M, int, int) { return holds(s, L) && M >= s.min_rows; }                   // the buffers not asked
bool past(const Settings& s, int L, int M, int q, int cap) { return holds(s, L) && M > s.min_rows && 4 * q <= cap; }  // above, not from
bool always(const Settings&, int L, int M, int q, int cap) { return L < kEncoder && M >= kMinRows && 4 * q <= cap; }  // the switch ignored

void off_rows(Rule f) {  // R3
  const Settings off = settings(nullptr, nullptr);
  for (int L = 0; L < kLayers; ++L)
    for (int M : {1, 128, 1023, 1024, 4096, 16384}) check(!f(off, L, M, q_of(M), 16384), "R3 off: by heads", L, M);
}
void on_rows(Rule f) {  // R4
  const Settings s = settings("1", nullptr);
  for (int L = 0; L < kLayers; ++L)
    for (int M : {1, 20, 128, 1001, 1023, 1024, 1025, 2520, 2521, 8192, 16384})
      check(f(s, L, M, q_of(M), 16384) == (L < 20 && M >= 1024), "R4 on: layers 0-19 from 1,024 rows", L, M);
  // buffers of 1,030 rows: 4 x q_rows(1,030) = 1,056 rows of head groups do not fit; 1,024 rows do
  check(!f(s, 3, 1030, q_of(1030), 1030), "R4 a pass whose head groups pass the buffers' end goes by heads");
  check(f(s, 3, 1024, q_of(1024), 1030), "R4 a pass whose head groups fit goes by rows");
}

void control(const char* what, void (*body)(Rule), Rule wrong) {
  const int f0 = fails, c0 = checks;
  quiet = true;
  body(wrong);
  quiet = false;
  const bool rejected = fails > f0;
  fails = f0, checks = c0;
  check(rejected, what);
  if (rejected) std::printf("control rejected: %s\n", what);
}

}  // namespace

int main() {
  // R1
  check(parse_on(nullptr) == 0 && parse_on("") == 0 && parse_on("0") == 0 && parse_on("1") == 1, "R1 values");
  for (const char* e : {"2", "-1", "01x", " 1", "1 ", "on"}) check(parse_on(e) < 0, e);
  char msg[160] = "";
  check(env_error("2", nullptr, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_PF_DP=2"), "R1 the refusal names the setting");
  // R2
  check(parse_rows(nullptr) == 1024 && parse_rows("") == 1024 && parse_rows("1") == 1 && parse_rows("1000000") == 1000000, "R2 values");
  for (const char* e : {"0", "-5", "1024x", "1000001"}) check(parse_rows(e) < 0, e);
  check(env_error("1", "0", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_PF_DP_ROWS=0"), "R2 the refusal names the setting");
  check(env_error(nullptr, nullptr, msg, sizeof msg) == 0 && env_error("1", "2048", msg, sizeof msg) == 0, "R2 good sets");
  check(!settings(nullptr, "1").on && !settings("0", "1").on, "R2 a threshold alone turns nothing on");
  check(settings("1", "2048").on && settings("1", "2048").min_rows == 2048, "R2 both");
  // R3, R4
  off_rows(by_rows);
  on_rows(by_rows);
  for (int L = 0; L < kLayers; ++L) {
    check(!holds(settings(nullptr, nullptr), L), "R3 off: nothing held", L);
    check(holds(settings("1", nullptr), L) == (L < 20), "R4 on: layers 0-19 held", L);
  }
  control("R3 a rule that ignores the switch", off_rows, always);
  control("R4 a rule for every layer", on_rows, no_layers);
  control("R4 a rule that does not ask the buffers", on_rows, no_fit);
  control("R4 a rule above the threshold", on_rows, past);
  // R5
  const Settings one = settings("1", "1");
  for (int cap : {128, 4096, 8192, 16384})
    for (int M = 1; M <= cap; ++M) check(by_rows(one, 0, M, q_of(M), cap), "R5 every pass fits", M, cap);
  // R6
  for (int M : {1023, 1024, 16384})
    for (int L = 2; L < kEncoder; ++L) {
      const Settings s = settings("1", nullptr);
      const int src = index_source(L);
      check(src >= 2 && src <= L && by_rows(s, src, M, q_of(M), 16384) == by_rows(s, L, M, q_of(M), 16384), "R6 a layer and its top-k's", L, M);
    }
  for (int L = kEncoder; L < kLayers; ++L) check(index_source(L) >= kEncoder, "R6 no later layer reads the encoder's top-k", L);
  // R7
  check(kQb + kQbS == 10496000 && kOa + kOaS == 8396800 && kSink == 64, "R7 a rank's quarters");
  check(kOwnBytes == 377856000, "R7 the rank's own", (long)kOwnBytes);
  check((kWholeBytes - kOwnBytes) >> 20 == 1081, "R7 1,081 MiB beside them", (long)(kWholeBytes - kOwnBytes));
  std::printf("%s row_attn_rule_test: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
  return fails ? 1 : 0;
}

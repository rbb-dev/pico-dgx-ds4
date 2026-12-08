// comm/qp_retry.h on the host, no device: how long the ring's queue pairs outlast a link that is down.
// Holds:
//  R1  one try's wait is 4.096 us * 2^t: the published table's values for 1, 14 and 17-22 (rdmamojo ibv_modify_qp)
//  R2  the budget is timeout * 7 tries: 14 gives 0.47 s, 19 gives 15.0 s, 20 gives 30.1 s
//  R3  the smallest exponent for an outage: 8 s -> 19, 20 s -> 20, 30 s -> 20, 31 s -> 21; past t = 31's budget none
//  R4  the exponent a ring uses: the option when set, else DSGB10_RING_ACK_TIMEOUT, else 14; 0, 32, -3, "20s" and ""
//      handled (0 and out-of-range refused, "" = unset)
//  R5  the recorded link renegotiations (8-20 s down, 11-02) against the budget: 20 covers every one, 19 not the longest
//  R6  the most a queue pair may wait (4 Ttr * 8, IBA C9-141/142): 14 gives 2.15 s, 20 gives 137 s; always above the least
// The control: the default exponent (14) must NOT cover the shortest recorded outage (8 s); it is reported as
// "control rejected", which is the engine stopping at today's settings.
// Command: qp_retry_test (exit 0 = all pass)
#include <cmath>
#include <cstdio>
#include <initializer_list>

#include "comm/qp_retry.h"

namespace {

int fails = 0, checks = 0;
void check(bool ok, const char* what, double a = 0, double b = 0) {
  ++checks;
  if (!ok) std::printf("FAIL: %s (%g, %g)\n", what, a, b);
  fails += !ok;
}
bool near(double a, double b, double rel = 1e-3) { return std::fabs(a - b) <= rel * std::fabs(b); }

}  // namespace

int main() {
  using namespace comm;
  // R1: microseconds a try, the table's usec column
  const struct { int t; double us; } table[] = {{1, 8.192},       {14, 67108.86},   {17, 536870.9},  {18, 1073742},
                                                {19, 2147484},    {20, 4294967},    {21, 8589935},   {22, 17179869}};
  for (const auto& r : table) check(near(ack_timeout_s(r.t) * 1e6, r.us, 1e-6), "R1 one try", r.t, ack_timeout_s(r.t));

  // R2
  check(near(retry_budget_s(14), 0.4698), "R2 budget 14", retry_budget_s(14));
  check(near(retry_budget_s(19), 15.032), "R2 budget 19", retry_budget_s(19));
  check(near(retry_budget_s(20), 30.064), "R2 budget 20", retry_budget_s(20));
  check(retry_budget_s(20, 3) < retry_budget_s(20), "R2 fewer tries, less budget");

  // R3
  check(ack_timeout_for(8) == 19, "R3 8 s", ack_timeout_for(8));
  check(ack_timeout_for(20) == 20, "R3 20 s", ack_timeout_for(20));
  check(ack_timeout_for(30) == 20, "R3 30 s", ack_timeout_for(30));
  check(ack_timeout_for(31) == 21, "R3 31 s", ack_timeout_for(31));
  check(ack_timeout_for(retry_budget_s(31) * 2) == -1, "R3 past the largest");
  check(ack_timeout_for(0) == kAckTimeoutMin, "R3 no outage: never 0 (no timeout)", ack_timeout_for(0));

  // R4
  check(resolve_ack_timeout(-1, nullptr) == 14, "R4 default");
  check(resolve_ack_timeout(-1, "") == 14, "R4 empty = unset");
  check(resolve_ack_timeout(-1, "20") == 20, "R4 environment");
  check(resolve_ack_timeout(18, "20") == 18, "R4 option over environment");
  check(resolve_ack_timeout(-1, "0") == -1, "R4 0 refused (no timeout)");
  check(resolve_ack_timeout(-1, "32") == -1, "R4 32 refused");
  check(resolve_ack_timeout(-1, "-3") == -1, "R4 negative refused");
  check(resolve_ack_timeout(-1, "20s") == -1, "R4 not a number refused");
  check(resolve_ack_timeout(0, nullptr) == -1, "R4 option 0 refused");
  check(resolve_ack_timeout(31, nullptr) == 31, "R4 31 taken");

  // R5: the recorded renegotiations, 8 to 20 s down
  for (double down : {8.0, 12.0, 20.0}) check(retry_budget_s(20) > down, "R5 20 covers", down, retry_budget_s(20));
  check(retry_budget_s(19) < 20.0, "R5 19 misses the longest", retry_budget_s(19));

  // R6
  check(near(retry_budget_max_s(14), 2.1475), "R6 most 14", retry_budget_max_s(14));
  check(near(retry_budget_max_s(20), 137.44), "R6 most 20", retry_budget_max_s(20));
  for (int t = kAckTimeoutMin; t <= kAckTimeoutMax; t++)
    check(retry_budget_max_s(t) > retry_budget_s(t), "R6 most above least", t);

  // the control: today's exponent does not outlast the shortest recorded outage
  const bool control_covers = retry_budget_s(kAckTimeoutDefault) >= 8.0;
  if (control_covers) {
    std::printf("FAIL: control: exponent %d covers 8 s\n", kAckTimeoutDefault);
    ++fails;
  } else {
    std::printf("control rejected: exponent %d gives %.2f s, under the shortest recorded outage (8 s)\n", kAckTimeoutDefault,
                retry_budget_s(kAckTimeoutDefault));
  }
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}

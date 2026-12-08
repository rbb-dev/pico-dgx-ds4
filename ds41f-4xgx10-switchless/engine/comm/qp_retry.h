// How long the ring's RC queue pairs keep resending an unacknowledged packet before they give up (comm/ring.cpp
// connect_link), without a device: the rule alone, so that comm/tests/qp_retry_test.cpp holds it on the host.
//
// The transport timer's interval is Ttr = 4.096 us * 2^t (IBA 1.2 C9-140); a timeout is detected between Ttr and 4 Ttr
// after it starts (C9-141). Each expiry uses up one of retry_cnt retries; an expiry with none left completes the work
// request with IBV_WC_RETRY_EXC_ERR (C9-142/143), so with no acknowledgement at all that is retry_cnt + 1 expiries. A
// CA may also raise t to its own minimum (C9-140). The adapter's adaptive retransmission, when a profile with
// qp_total_timeout is set, ends the queue pair after QP.ack_timeout * retry_count without forward progress (NVIDIA DOCA
// "Adaptive Retransmission: Parameters Control"); what the firmware's default profile does is not documented there.
// So the time without an acknowledgement before the error is a range, not a number: retry_budget_s() is the least of
// the documented totals (Ttr * retry_cnt), retry_budget_max_s() the most (4 Ttr * (retry_cnt + 1)), both for the t
// set here. While a link is down nothing is acknowledged, so a link may be gone with traffic in flight for at least the
// lower bound. t = 0 means no timeout at all (a lost packet is never resent), so it is never used; retry_cnt is a
// 3-bit field and 7 its largest value (unlike rnr_retry, 7 is not "infinite" here).
#pragma once
#include <cmath>
#include <cstdlib>

namespace comm {

constexpr int kAckTimeoutDefault = 14;  // 67.1 ms a try, 0.47 s in all
constexpr int kAckTimeoutMin = 1, kAckTimeoutMax = 31;
constexpr int kRetryCnt = 7;

// One try's wait for exponent t (1..31), in seconds.
inline double ack_timeout_s(int t) { return 4.096e-6 * std::ldexp(1.0, t); }

// The least time without an acknowledgement after which the queue pair may report the error: Ttr * retry_cnt.
inline double retry_budget_s(int t, int retry = kRetryCnt) { return ack_timeout_s(t) * retry; }

// The most: every expiry detected at 4 Ttr, retry_cnt + 1 of them (IBA C9-141/142), for exponent t as set.
inline double retry_budget_max_s(int t, int retry = kRetryCnt) { return 4.0 * ack_timeout_s(t) * (retry + 1); }

// The smallest exponent whose least budget covers a link gone for `outage_s` seconds; -1 if none does.
inline int ack_timeout_for(double outage_s, int retry = kRetryCnt) {
  for (int t = kAckTimeoutMin; t <= kAckTimeoutMax; t++)
    if (retry_budget_s(t, retry) >= outage_s) return t;
  return -1;
}

// The exponent a ring uses: `opt` when it is set (>= 0), else DSGB10_RING_ACK_TIMEOUT (`env`, may be null), else the
// default. -1 when the value given is not a whole number in 1..31.
inline int resolve_ack_timeout(int opt, const char* env) {
  long v = kAckTimeoutDefault;
  if (opt >= 0) {
    v = opt;
  } else if (env && *env) {
    char* end = nullptr;
    v = std::strtol(env, &end, 10);
    if (*end) return -1;
  }
  return v >= kAckTimeoutMin && v <= kAckTimeoutMax ? (int)v : -1;
}

}  // namespace comm

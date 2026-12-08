// When a decoding run must end so that a tenant's change can move (host only: tests/lend_pace_test.cpp and model/tests/tenant_test.cpp).
// A tenant's change (Model::tenant_lend) is a command: begin and each poll go to every rank between runs, and the front-end's CONFIG is
// read between runs too. A batch of long responses is one run for minutes, so the run itself asks to pause, after the step it is on, when
//   - a CONFIG frame is waiting (the setting would otherwise wait for the run's end),
//   - a change is wanted and the server would begin it now (the same test lend_tick uses: not backed off, not waiting out a busy answer),
//   - a change is in flight and its next poll is due,
//   - a settle of owed groups is due (otherwise owed groups wait for the run's end).
// The memory watch is not a reason: it rides the run (mem_watch.h), read by every rank between two steps.
// A pause is what a new request already causes: the flights go on at once, no decode step computes anything differently, except after a setting
// that changes what a step computes (the expert re-route), which is applied in that pause, between two commands (setting_now).
// STATS is published from the run loops at its 0.5 s limit, and at once when a change lands or fails: so a long response does not freeze it.
// A pause costs every decoder a whole step, so a run that ends on one of these names it in the log (pause_why). The server's step hook asks once a step,
// after the next step is queued (cmd.h OnStep), and publishes STATS there at its limit.
// PICO_OLD_RULES builds the run that pauses for the watch as well (and publishes only at the loop's top).
#pragma once

#include <cstdint>

namespace lendpace {

struct State {
  bool config_waiting = false;
  bool change_active = false;   // a tenant's change is in flight
  bool begin_wanted = false;    // the server would begin a change now
  bool settle_due = false;      // groups are owed, the settle's interval has passed and a window command may run
  bool watch_due = false;       // the memory watch's period has passed (a reason only under PICO_OLD_RULES)
  double now = 0, poll_at = 0;  // the time, and when the next poll of a change in flight is due
};

// Which of the terms is true, the first in this order: a setting (the CONFIG waiting), a tenant's change in flight whose poll is due, a change the server
// would begin, a settle of owed groups. None when no term is: under PICO_OLD_RULES a pause for the watch alone has no reason of ours to name.
enum class Why { None, Setting, Change, Begin, Settle };

inline Why pause_why(const State& s) {
  if (s.config_waiting) return Why::Setting;
  if (s.change_active && s.now >= s.poll_at) return Why::Change;
  if (!s.change_active && s.begin_wanted) return Why::Begin;
  if (s.settle_due) return Why::Settle;
  return Why::None;
}

// The words of the line a run that ended on it prints (serve: the run was paused for ...): a begin and a poll are both a tenant's change.
inline const char* why_text(Why w) {
  switch (w) {
    case Why::Setting: return "a setting";
    case Why::Change:
    case Why::Begin: return "a tenant's change";
    case Why::Settle: return "groups owed";
    case Why::None: break;
  }
  return "";
}

inline bool pause_due(const State& s) {
#ifdef PICO_OLD_RULES
  if (s.watch_due) return true;
#endif
  return pause_why(s) != Why::None;
}

// A tenant's change the server could begin: wanted (its goal differs, not backed off), a grow or not, and a grow has room (the
// pool's free numbers and what eviction and the idle lines give cover the groups the next command takes).
struct Want {
  int id = -1;
  bool wanted = false;
  bool grow = false;
  bool has_room = true;
};

// The tenant whose change is begun now: the first in the queue's order that is wanted and, when it is a grow, has room; -1: none. A grow
// with no room is skipped, so the next tenant's change (the prefill loan's give-back) is looked at and a run is not paused for a change
// that cannot begin. PICO_OLD_RULES: the first wanted one, room or not (a grow with no room holds the queue and pauses the run).
inline int next_change(const Want* w, int n) {
  for (int i = 0; i < n; ++i) {
#ifdef PICO_OLD_RULES
    if (w[i].wanted) return w[i].id;
#else
    if (w[i].wanted && (!w[i].grow || w[i].has_room)) return w[i].id;
#endif
  }
  return -1;
}

// The seconds before a change that answered busy is asked again: `count` busy answers in a row (1 for the first): 1, 2, 4 ... 60.
// Back to the first after any other answer or a new setting. PICO_OLD_RULES: every second.
inline double busy_delay(int count) {
#ifdef PICO_OLD_RULES
  (void)count;
  return 1.0;
#else
  double d = 1.0;
  for (int i = 1; i < count && d < 60.0; ++i) d *= 2.0;
  return d < 60.0 ? d : 60.0;
#endif
}

constexpr double kPublishEveryS = 0.5;

// Whether STATS is published now: from the top of the loop, from a decode run's steps (`in_run`), and at once (`forced`) when a tenant's
// change landed or failed. The old rules publish only at the loop's top, rate-limited.
inline bool publish_due(double now, double last, bool forced, bool in_run) {
#ifdef PICO_OLD_RULES
  (void)forced;
  return !in_run && now - last >= kPublishEveryS;
#else
  (void)in_run;
  return forced || now - last >= kPublishEveryS;
#endif
}

// Whether the expert re-route the dashboard asked for is applied now, from the top of the main loop, where no command runs on any rank: the run
// that the waiting CONFIG paused (config_waiting) has ended after its step, and its flights go on in the next run with the new setting.
// `differs`: the setting asked for is not the one in force; `idle`: the loop's idle branch; `running`: a request is in flight or paused between
// turns, or a long prompt is queued. PICO_OLD_RULES: only from the idle branch with nothing running (the switch waited for an idle engine).
inline bool setting_now(bool differs, bool idle, bool running) {
#ifdef PICO_OLD_RULES
  return differs && idle && !running;
#else
  (void)idle, (void)running;
  return differs;
#endif
}

// The disk tier's size waiting for a moment with no request in flight, after a CONFIG asks for `asked` GiB: `pending` the size already waiting
// (0: none), `cap_bytes` the size in force (0: no disk tier). A field outside 1..131071 (not sent) changes nothing; a size other than the one in
// force waits; the size in force takes back the one waiting, so the last size asked for is the one the tier ends at.
// PICO_OLD_RULES: the size in force was ignored, and the size waiting was applied later all the same.
inline int64_t ssd_pending_after(int64_t asked, uint64_t cap_bytes, int64_t pending) {
  if (asked < 1 || asked > 131071 || cap_bytes == 0) return pending;
  if ((uint64_t)asked << 30 != cap_bytes) return asked;
#ifdef PICO_OLD_RULES
  return pending;
#else
  return 0;
#endif
}

}  // namespace lendpace

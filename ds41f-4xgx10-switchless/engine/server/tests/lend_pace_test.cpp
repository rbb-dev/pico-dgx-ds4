// server/lend_pace.h: when a decoding run asks to pause. A waiting CONFIG, a change to begin or a poll of one in flight, and a due settle
// pause a run; the memory watch does not (it rides the run: mem_watch.h). Built twice: with -DPICO_OLD_RULES (the run pauses for
// the watch too) the cases marked "red" fail. Host only.
#include <cstdio>
#include <string>

#include "../lend_pace.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  {
    lendpace::State s;
    s.watch_due = true, s.now = 11.0;
    check(!lendpace::pause_due(s), "red: the watch due alone pauses nothing");
  }
  {
    lendpace::State s;
    check(!lendpace::pause_due(s), "nothing wanted, nothing waiting: the run goes on");
  }
  {
    lendpace::State s;
    s.config_waiting = true, s.watch_due = true;
    check(lendpace::pause_due(s), "a CONFIG waiting pauses, the watch due or not");
  }
  {
    lendpace::State s;
    s.begin_wanted = true;
    check(lendpace::pause_due(s), "a change the server would begin now pauses");
  }
  {
    lendpace::State s;
    s.change_active = true, s.begin_wanted = true, s.now = 1.0, s.poll_at = 1.1;
    check(!lendpace::pause_due(s), "a change in flight whose poll is not due does not pause");
    s.now = 1.1;
    check(lendpace::pause_due(s), "a change in flight whose poll is due pauses");
  }
  {
    lendpace::State s;
    s.settle_due = true;
    check(lendpace::pause_due(s), "a due settle pauses");
  }
  {
    // a run of 30 s at 10 ms a step with the watch due every 10 s and nothing else: it never pauses
    int pauses = 0;
    double now = 0, watch_at = 0;
    for (int step = 1; step <= 3000; ++step) {
      now += 0.01;
      lendpace::State s;
      s.watch_due = now - watch_at >= 10, s.now = now;
      if (lendpace::pause_due(s)) watch_at = now, ++pauses;
    }
    check(pauses == 0, "red: a run of 30 s with the watch due three times is never ended for it");
  }
  {  // which term paused a run: the first true one in the order setting, change, begin, settle
    using lendpace::Why;
    lendpace::State s;
    check(lendpace::pause_why(s) == Why::None && !lendpace::pause_due(s), "nothing true: no reason and no pause");
    s = {};
    s.config_waiting = true, s.settle_due = true, s.begin_wanted = true;
    check(lendpace::pause_why(s) == Why::Setting, "a setting waiting is named before the others");
    s = {};
    s.change_active = true, s.now = 2.0, s.poll_at = 1.0, s.settle_due = true;
    check(lendpace::pause_why(s) == Why::Change, "a change whose poll is due is named before a settle");
    s = {};
    s.begin_wanted = true, s.settle_due = true;
    check(lendpace::pause_why(s) == Why::Begin, "a change the server would begin is named before a settle");
    s = {};
    s.change_active = true, s.now = 1.0, s.poll_at = 1.1, s.begin_wanted = true, s.settle_due = true;
    check(lendpace::pause_why(s) == Why::Settle, "a change in flight whose poll is not due: its begin is not a reason; the settle is");
    s = {};
    s.change_active = true, s.now = 1.0, s.poll_at = 1.1, s.begin_wanted = true;
    check(lendpace::pause_why(s) == Why::None && !lendpace::pause_due(s), "a change in flight not yet due and a begin wanted: no reason");
    s = {};
    s.watch_due = true, s.now = 11.0;
    check(lendpace::pause_why(s) == Why::None, "the watch due alone has no reason to name (under the old rules it pauses with none)");
    // pause_due is exactly "some reason" without the old rules' watch term
    int disagree = 0;
    for (int bits = 0; bits < 32; ++bits) {
      lendpace::State x;
      x.config_waiting = bits & 1, x.change_active = bits & 2, x.begin_wanted = bits & 4, x.settle_due = bits & 8;
      x.now = (bits & 16) ? 2.0 : 1.0, x.poll_at = 1.5;
      disagree += lendpace::pause_due(x) != (lendpace::pause_why(x) != Why::None);
    }
    check(disagree == 0, "pause_due is true exactly when a reason is named (32 combinations)");
    check(std::string(lendpace::why_text(Why::Setting)) == "a setting" && std::string(lendpace::why_text(Why::Change)) == "a tenant's change" &&
              std::string(lendpace::why_text(Why::Begin)) == "a tenant's change" && std::string(lendpace::why_text(Why::Settle)) == "groups owed",
          "the words of the log line");
  }
  {
    // the expert re-route asked for is applied between two commands, while requests run too (the run paused for its CONFIG)
    check(lendpace::setting_now(true, false, true), "red (false under OLD=1, the switch waited for idle): applied while requests run");
    check(lendpace::setting_now(true, true, false), "and from the idle branch with nothing running");
    check(!lendpace::setting_now(false, false, true) && !lendpace::setting_now(false, true, false), "nothing when the setting is in force");
  }
  {
    // the disk tier's size from the dashboard waits for a moment with no request in flight; the last size asked for is the one it ends at
    const uint64_t gib128 = 128ull << 30;
    int64_t p = lendpace::ssd_pending_after(256, gib128, 0);
    check(p == 256, "a size other than the one in force waits");
    check(lendpace::ssd_pending_after(384, gib128, p) == 384, "a second size replaces the one waiting");
    check(lendpace::ssd_pending_after(128, gib128, p) == 0,
          "red: the size in force asked for while another waits takes that one back (the old rule kept 256 waiting: the tier went to 256)");
    check(lendpace::ssd_pending_after(-1, gib128, p) == p && lendpace::ssd_pending_after(0, gib128, p) == p && lendpace::ssd_pending_after(131072, gib128, p) == p,
          "a field not sent or out of range keeps what waits");
    check(lendpace::ssd_pending_after(256, 0, 0) == 0, "no disk tier: nothing waits");
    check(lendpace::ssd_pending_after(128, gib128, 0) == 0, "the size in force with nothing waiting: nothing waits");
  }
  {  // h6: a grow with no room pauses nothing and holds no queue; a busy answer backs off 1, 2, 4 ... 60 s
    // the server's tenants in queue order: the Engram cache's grow (no room), the prefill loan's give-back, a window's
    lendpace::Want w[3];
    w[0].id = 1, w[0].wanted = true, w[0].grow = true, w[0].has_room = false;
    w[1].id = 4, w[1].wanted = true, w[1].grow = false;
    w[2].id = 15, w[2].wanted = false;
    check(lendpace::next_change(w, 3) == 4, "red: a grow with no room is passed over to the loan's give-back, which is chosen");
    lendpace::State s;
    s.begin_wanted = lendpace::next_change(w, 1) >= 0;  // only the grow wanted, no room
    check(!s.begin_wanted && !lendpace::pause_due(s), "red: no pause while the only wanted change is a grow with no room (the watch off)");
    w[0].has_room = true;
    check(lendpace::next_change(w, 3) == 1, "the same grow with room is chosen first, in queue order");
    w[0].grow = false, w[0].has_room = false;
    check(lendpace::next_change(w, 3) == 1, "a shrink needs no room");
    // the watch and the clock: ten seconds of a wanted grow with no room, a pause due every second under the old rule, never under the new
    int pauses = 0;
    for (int sec = 0; sec < 10; ++sec) {
      lendpace::Want g;
      g.id = 1, g.wanted = true, g.grow = true, g.has_room = false;
      lendpace::State x;
      x.begin_wanted = lendpace::next_change(&g, 1) >= 0;
      pauses += lendpace::pause_due(x);
    }
    check(pauses == 0, "red: ten seconds of a grow wanted with no room: no pause (the old rule paused every second)");
    check(lendpace::busy_delay(1) == 1 && lendpace::busy_delay(2) == 2 && lendpace::busy_delay(3) == 4 && lendpace::busy_delay(4) == 8 &&
              lendpace::busy_delay(5) == 16 && lendpace::busy_delay(6) == 32 && lendpace::busy_delay(7) == 60 && lendpace::busy_delay(40) == 60,
          "red: busy answers back off 1, 2, 4, 8, 16, 32, 60, 60 ... seconds (the old rule asked every second)");
  }
  std::printf("%s\n", fails ? "lend_pace_test FAILED" : "lend_pace_test passed");
  return fails ? 1 : 0;
}

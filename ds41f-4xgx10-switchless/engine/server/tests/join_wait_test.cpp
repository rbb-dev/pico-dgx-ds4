// A split conversation's return into a pool that gives it nothing for a while (interleave.h: join_waits, join_reads,
// short_return_waits, return_deferred, unit_fits), host only, no GPU: the rules against a table of cases, then a timeline of decoders
// stepping beside a return whose units find no number until the pool has room. The timeline drives il::next the way the server's
// il_pass does (a waiting return is not the reader; the decoders' run is ended for it only when its next unit fits, can_begin_ask) and
// reads the longest silence between two decode steps. Exit 0 when every case passes. -DPICO_OLD_JOIN_WAIT builds the rules before:
// the rows marked "red" fail there. A second timeline puts the return beside steady arrivals that hold the pool's room
// (return_need, return_holds, return_wait_over, decodes): -DPICO_RETURN_WAIT_V1 builds those rules before (every list left, arrivals
// admitted, no bound, every flight a decoder): the rows marked "red (return)" fail there.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "../interleave.h"

static int g_bad = 0, g_n = 0;
static void check(bool ok, const char* what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what);
}

enum class Kind { Slots, Disk };
struct Out {
  double silence_ms = 0;  // the longest time between two decode steps
  double end_ms = 0;      // the return's last unit (or its read at the begin), then the decoders' next step
  bool done = false;
};
// Decoders step every step_ms; a return of `units` units (unit_ms each: a join command, or a read-back of J lists) beside them. The pool
// gives the return nothing before room_at_ms: a unit asked then finds no number (Slots), or the SSD's `disk` lists do not fit (Disk).
// A pass is the server's il_pass: il::next on the state, then the unit, the decoders' run, or idle_wait (a frame or 50 ms).
static Out timeline_(Kind kind, double room_at_ms, int units, double unit_ms, double step_ms, int disk);
static Out timeline(Kind kind, double room_at_ms, int units, double unit_ms, double step_ms, int disk = 0) {
  const Out o = timeline_(kind, room_at_ms, units, unit_ms, step_ms, disk);
  std::printf("  %s, room at %.0f ms, %d units, steps of %.0f ms: longest decoder silence %.0f ms, the return's end %.0f ms\n",
              kind == Kind::Slots ? "slots" : "SSD lists", room_at_ms, units, step_ms, o.silence_ms, o.end_ms);
  return o;
}
static Out timeline_(Kind kind, double room_at_ms, int units, double unit_ms, double step_ms, int disk) {
  const il::Settings st;
  il::JoinWait jw;
  bool joining = true;
  int done = 0;
  double now = 0, last = 0, owed = 0;
  Out o;
  const auto step = [&] {
    now += step_ms;
    o.silence_ms = std::max(o.silence_ms, now - last);
    last = now;
  };
  const auto room = [&] { return now >= room_at_ms; };
  while (joining && now < room_at_ms + 60000) {
    il::State s;
    s.decoders = true;
    s.owed_ms = owed;
    s.reader = il::join_reads(joining, jw.may_try(now / 1e3));
    switch (il::next(s)) {
      case il::Next::Piece:
        if (!jw.may_try(now / 1e3)) {  // its retry time has not come: idle_wait
          now += 50;
          break;
        }
        if (!room()) {
          if (kind == Kind::Disk && !il::short_return_waits(s.decoders)) {  // the begin reads every list, back to back
            now += disk * il::JoinCost{}.disk_ms;
            joining = false;
            break;
          }
          now += 0.1;  // the unit's counts, no command
          jw.stuck(now / 1e3);
          break;
        }
        now += unit_ms;
        jw.moved();
        owed += il::window_ms(st, unit_ms);
        if (++done == units) joining = false;
        break;
      case il::Next::Decode: {
        // the run: a window when one is owed; a return that waits ends it only when its next unit fits (can_begin_ask, at most every 50 ms)
        const bool waits = il::join_waits(joining, jw);
        const double win = waits && owed <= 0 ? 1e18 : std::min(owed > 0 ? owed : st.burst_max_ms, (double)st.burst_max_ms);
        const double t0 = now;
        do step();
        while (now - t0 < win &&
               !(waits && jw.may_try(now / 1e3) && il::unit_fits(kind == Kind::Disk ? disk : 0, kind == Kind::Slots ? 64 : 0, 64, room() ? disk + 64 : 0)));
        owed = std::max(0.0, owed - (now - t0));
        break;
      }
      default:
        now += 50;
        break;
    }
  }
  o.done = !joining;
  step();  // the decoders' next step: the request begins after its return (its rows are the interleaver's, tested in interleave_test)
  o.end_ms = now;
  return o;
}

// The return of `lists` SSD lists (units of J, unit_ms each) beside 4 decoders (82 ms steps) and steady arrivals: one every period_ms,
// each taking `need` of the pool's room (what the pool gives without a running request's line) for life_ms from its admission; at the
// start `busy` of them are in flight, ending one a period apart. The room is room0 less what the arrivals hold and the lists the return
// has read back (its own idle store until it begins). A pass is il_pass: il::next, then an admission (adm_ms, owed to the decoders),
// a unit, or the decoders' run, which ends for an admissible arrival (pause_for_others) or for the return when its next unit fits or
// its wait has passed the bound (can_begin_ask). Past the bound the unit ends the units (3): the begin reads the rest back to back.
struct ArrOut {
  bool done = false, at_begin = false;
  double end_ms = 0;          // the return's end (whole, or handed to its begin)
  double longest_wait_ms = 0; // the longest time between the return's first unit that found no number and the next that moved (or its end)
  double silence_ms = 0;      // the decoders' longest silence, the begin's back-to-back read included
  int admitted_waiting = 0;   // arrivals admitted while the return waited for the pool
  int units = 0;
};
static ArrOut arrivals_timeline(int lists, int J, double unit_ms, int64_t room0, int need, double period_ms, double life_ms, int busy,
                                double horizon_ms) {
  const il::Settings st;
  const double step_ms = 82.0, adm_ms = 200.0;
  il::JoinWait jw;
  bool joining = true;
  int left = lists, read = 0, pending = 0;
  std::vector<double> ends;  // the arrivals in flight: their ends
  for (int k = 0; k < busy; ++k) ends.push_back((k + 1) * period_ms);
  double now = 0, last = 0, owed = 0, next_arrival = period_ms, wait_t0 = -1;
  ArrOut o;
  const auto tick = [&] {  // arrivals come, flights end
    while (now >= next_arrival) ++pending, next_arrival += period_ms;
    ends.erase(std::remove_if(ends.begin(), ends.end(), [&](double e) { return e <= now; }), ends.end());
  };
  const auto room = [&]() -> int64_t { return room0 - (int64_t)ends.size() * need - read; };
  const auto waited = [&] { return wait_t0 < 0 ? 0.0 : now - wait_t0; };
  const auto step = [&] {
    now += step_ms;
    o.silence_ms = std::max(o.silence_ms, now - last);
    last = now;
    tick();
  };
  const auto end_wait = [&] {
    if (wait_t0 >= 0) o.longest_wait_ms = std::max(o.longest_wait_ms, now - wait_t0), wait_t0 = -1;
  };
  while (joining && now < horizon_ms) {
    const bool waits = il::join_waits(joining, jw);
    const bool holds = il::return_holds(waits);
    const bool admissible = pending > 0 && room() >= need;  // wait_'s front fits (pick_slot)
    il::State s;
    s.decoders = true;
    s.owed_ms = owed;
    s.reader = il::join_reads(joining, jw.may_try(now / 1e3));
    s.arrivals = !holds && admissible;
    switch (il::next(s)) {
      case il::Next::Admit: {
        --pending;
        if (waits) ++o.admitted_waiting;
        const double t0 = now;
        now += adm_ms;
        ends.push_back(now + life_ms);
        owed += il::window_ms(st, now - t0);
        tick();
        break;
      }
      case il::Next::Piece: {
        if (!jw.may_try(now / 1e3)) {
          now += 50;
          tick();
          break;
        }
        if (!il::unit_fits(left, 0, J, room())) {
          const bool decoders = il::decodes(false, false);  // 4 decoders, none parked or waiting
          if (!il::short_return_waits(decoders) || il::return_wait_over(waited(), st.gap_ms)) {  // join_unit 3: its begin reads the rest
            end_wait();
            const double t0 = now;
            now += left * il::JoinCost{}.disk_ms;
            o.silence_ms = std::max(o.silence_ms, now - std::min(last, t0));
            joining = false, o.at_begin = true;
            break;
          }
          now += 0.1;
          if (wait_t0 < 0) wait_t0 = now;
          jw.stuck(now / 1e3);
          tick();
          break;
        }
        const int u = std::min(left, J);
        now += unit_ms;
        left -= u, read += u, ++o.units;
        end_wait();
        jw.moved();
        owed += il::window_ms(st, unit_ms);
        if (left == 0) joining = false;
        tick();
        break;
      }
      case il::Next::Decode: {
        const double win = waits && owed <= 0 ? 1e18 : std::min(owed > 0 ? owed : st.burst_max_ms, (double)st.burst_max_ms);
        const double t0 = now;
        for (;;) {
          step();
          if (now - t0 >= win) break;
          if (!il::return_holds(il::join_waits(joining, jw)) && pending > 0 && room() >= need) break;  // an arrival that can begin
          if (waits && jw.may_try(now / 1e3) && (il::unit_fits(left, 0, J, room()) || il::return_wait_over(waited(), st.gap_ms))) break;
          if (now >= horizon_ms) break;
        }
        owed = std::max(0.0, owed - (now - t0));
        break;
      }
      default:
        now += 50;
        tick();
        break;
    }
  }
  o.done = !joining;
  o.end_ms = now;
  std::printf("  SSD return of %d lists beside 4 decoders, an arrival every %.0f ms holding %d numbers for %.0f ms, room %lld: %s at %.0f ms "
              "(%d units%s), its longest wait %.0f ms, the decoders' longest silence %.0f ms, %d arrivals admitted while it waited\n",
              lists, period_ms, need, life_ms, (long long)room0, o.done ? "ended" : "NOT ENDED", o.end_ms, o.units,
              o.at_begin ? ", the rest read at its begin" : "", o.longest_wait_ms, o.silence_ms, o.admitted_waiting);
  return o;
}

int main() {
  // ---- the rules
  {
    il::JoinWait jw;
    check(!il::join_waits(true, jw), "a return before its first unit does not wait");
    jw.stuck(1.0);
    check(il::join_waits(true, jw), "red: a return whose unit found no number waits for the pool");
    check(!il::join_waits(false, jw), "a prompt that is not joining is no waiting return (its begin's wait is pf_start_waits')");
    jw.moved();
    check(!il::join_waits(true, jw), "a unit that moved: the return reads again");
    check(il::join_reads(true, true) && !il::join_reads(false, true), "a joining request whose retry time came is the reader; one not joining is not");
    check(!il::join_reads(true, false), "red: a return that waits for its retry time is not the reader (the decoders run)");
    check(il::short_return_waits(true), "red: SSD lists that do not fit beside decoders: the return waits for the room");
    check(!il::short_return_waits(false), "nobody decoding: the begin reads them, back to back (it stops nobody)");
    check(il::return_deferred(0, false) && il::return_deferred(310, true), "units when nothing is on the SSD or the SSD's lists fit");
    check(il::return_deferred(310, false), "red: a return judged for units stays units when its SSD lists do not fit now");
    check(il::unit_fits(310, 0, 64, 64) && !il::unit_fits(310, 0, 64, 63), "red (return): the SSD's lists: the next command's J lists, not all 310 left");
    check(il::unit_fits(10, 0, 64, 10) && !il::unit_fits(10, 0, 64, 9), "the SSD's lists: fewer than J left, those");
    check(il::return_need(1220, 64) == 64 && il::return_need(4, 64) == 4, "red (return): a unit of a 1,220-list return needs room for its own 64");
    check(il::return_wait_over(il::kReturnWaitGaps * 600.0, 600) && !il::return_wait_over(il::kReturnWaitGaps * 600.0 - 1, 600),
          "red (return): the wait's bound: kReturnWaitGaps gap periods");
    check(il::return_holds(true) && !il::return_holds(false), "red (return): a return that waits for the pool holds arrivals back; one that does not, nothing");
    check(il::decodes(false, false) && !il::decodes(true, false) && !il::decodes(false, true),
          "red (return): a flight parked on the SSD, or one waiting for the pool, is no decoder");
    {
      const bool rot[3][2] = {{true, false}, {false, true}, {true, true}};  // two parked, one waiting for the pool: nobody decodes
      int n = 0;
      for (const auto& f : rot) n += il::decodes(f[0], f[1]);
      check(!il::short_return_waits(n > 0), "red (return): beside parked and waiting flights only, the SSD's lists are read at the begin (nobody decodes)");
    }
    check(il::unit_fits(0, 100, 64, 64) && !il::unit_fits(0, 100, 64, 63), "the slots: the next command's J pieces");
    check(il::unit_fits(0, 10, 64, 10) && !il::unit_fits(0, 10, 64, 9), "the slots: fewer than J left, those");
    check(il::unit_fits(0, 0, 64, 0), "nothing left: fits");
  }
  // ---- the timeline: 8 decoders (82 ms steps), the gap 600 ms
  const il::Settings st;
  {
    // a join of 64-piece commands (13 ms each) whose numbers come 3 s after its first unit
    const Out o = timeline(Kind::Slots, 3000, 6, 13.0, 82.0);
    char m[200];
    std::snprintf(m, sizeof m, "red: a join short of numbers for 3 s: the decoders' longest silence %.0f ms, at most the gap %d", o.silence_ms, st.gap_ms);
    check(o.silence_ms <= st.gap_ms, m);
    std::snprintf(m, sizeof m, "the join is whole once the pool gives (%.0f ms; room at 3000)", o.end_ms);
    check(o.done && o.end_ms < 3000 + 2000, m);
  }
  {
    // a 4M conversation's 1,220 lists on the SSD that the pool does not give for 3 s
    const Out o = timeline(Kind::Disk, 3000, 20, 58.0, 82.0, 1220);
    char m[200];
    std::snprintf(m, sizeof m, "red: SSD lists that do not fit for 3 s: the decoders' longest silence %.0f ms, at most the gap %d", o.silence_ms, st.gap_ms);
    check(o.silence_ms <= st.gap_ms, m);
    check(o.done, "the return is read once the pool gives");
  }
  {
    // the control: a pool with room from the start, both rules: units each followed by the decoders' window
    const Out a = timeline(Kind::Slots, 0, 6, 13.0, 82.0), b = timeline(Kind::Disk, 0, 20, 58.0, 82.0, 1220);
    check(a.done && b.done && a.silence_ms <= st.gap_ms && b.silence_ms <= st.gap_ms, "a pool with room: every unit beside the decoders within the gap");
    check(a.end_ms < 1000, "a pool with room: the join of 6 units takes no wait");
  }
  {
    // 16 decoders (143 ms steps), a short pool for 10 s: the silence stays one step
    const Out o = timeline(Kind::Slots, 10000, 6, 13.0, 143.0);
    check(o.silence_ms <= st.gap_ms && o.done, "red: 16 decoders beside a join short of numbers for 10 s: within the gap, and the join ends");
  }
  // ---- the return beside steady arrivals (finding: a large SSD return waited without limit beside decoders)
  {
    const double bound = il::kReturnWaitGaps * st.gap_ms;
    char m[240];
    // a 4M conversation's 1,220 lists; the pool's room 1,400 numbers; an arrival a second holding 300 numbers for 4 s (four in flight at
    // the start): the old rule needs room for every list left, which the arrivals never leave
    const ArrOut a = arrivals_timeline(1220, 64, 58.0, 1400, 300, 1000.0, 4000.0, 4, 120000.0);
    std::snprintf(m, sizeof m, "red (return): beside steady arrivals the 1,220-list return ends (%.0f ms; horizon 120 s)", a.end_ms);
    check(a.done, m);
    std::snprintf(m, sizeof m, "red (return): no wait of it passes the bound %.0f ms (+ one 82 ms step): %.0f ms", bound, a.longest_wait_ms);
    check(a.done && a.longest_wait_ms <= bound + 82.0, m);
    check(a.done && a.admitted_waiting == 0, "red (return): no arrival is admitted while it waits for the pool");
    std::snprintf(m, sizeof m, "red (return): read in units, the decoders' longest silence %.0f ms is at most the gap %d", a.silence_ms, st.gap_ms);
    check(a.done && !a.at_begin && a.silence_ms <= st.gap_ms, m);
    // a pool whose room never holds the whole return while the arrivals run (1,000 numbers, arrivals of 10 minutes): the bound ends the
    // wait, and the begin reads the rest (back to back: the begin may detach paused lines, a unit may not)
    const ArrOut b = arrivals_timeline(1220, 64, 58.0, 1000, 300, 1000.0, 600000.0, 3, 120000.0);
    std::snprintf(m, sizeof m, "red (return): a return the room never holds is read at its begin once its wait passes the bound (%.0f ms; ended at %.0f ms)", bound,
                  b.end_ms);
    check(b.done && b.at_begin && b.longest_wait_ms <= bound + 82.0, m);
  }
  std::printf("%d of %d checks passed\n", g_n - g_bad, g_n);
  return g_bad ? 1 : 0;
}

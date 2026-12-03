// Which memory of the pool gives way: the decisions of the server's reclaim, window plan, window close and live set, with
// no engine state (tested by tests/reclaim_test.cpp and tests/resv_test.cpp). The rule (docs/engine.md, "Memory given back
// on demand"): everything in the pool that no running request uses is cache and gives way, to the disk tier or dropped; a
// request never waits on, fails on or is degraded by cache; memory is given back only when a consumer asks.
//
// A request is running when it is in flight and not paused between turns. A paused request (time-slicing) holds nothing a
// step is using: its line can be detached, and it resumes through go() when its line did not survive.
//
// PICO_OLD_RULES (never defined by the engine) builds each decision without the rule, so the tests can show they fail on
// it.
#pragma once

#include <cstdint>
#include <vector>

namespace reclaim {

inline bool running(bool in_flight, bool paused) { return in_flight && !paused; }

// Whether a slot's session goes into Cmd::live: the store never evicts the sessions of the slots a command names live
// (state_pin), and drops the images of none of them to make room in the disk tier's file.
inline bool counts_as_live(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  (void)in_flight, (void)paused;
  return true;  // without the rule: every slot's session, whether or not a request uses it
#else
  return running(in_flight, paused);
#endif
}

// A pass of run() took no flight, every flight of it that holds a line waited for an extension, nothing is being imaged, no join runs, no prompt is being prefilled:
// nothing in flight can move until a request ends. PICO_OLD_RULES: every flight waited for an extension.
inline bool ext_standstill(int taken, int holders, int holders_ext, bool imager_work, bool join_active, bool reading) {
#ifdef PICO_OLD_RULES
  (void)imager_work, (void)join_active, (void)reading;
  return taken == 0 && holders_ext > 0 && holders_ext == holders;
#else
  return taken == 0 && holders > 0 && holders_ext == holders && !imager_work && !join_active && !reading;
#endif
}
// A refused extension, part (i): a refused extension puts a flight back only when its reservation is used up (`left` = positions left of it); else it runs on with what it holds
// (both decode paths already end a run at the reservation). PICO_OLD_RULES: always.
inline bool ext_blocks(int left) {
#ifdef PICO_OLD_RULES
  (void)left;
  return true;
#else
  return left < 1;
#endif
}
#ifdef PICO_OLD_RULES
// The rule before the park: the waiter with the longest response (`outs` in rotation order); ties go to the last in the rotation; -1: none.
inline int ext_pick(const std::vector<int>& outs) {
  int best = -1;
  for (int i = 0; i < (int)outs.size(); ++i)
    if (best < 0 || outs[i] >= outs[best]) best = i;
  return best;
}
#endif
// The standstill's pick: the flight whose conversation holds the most numbers (`held` in rotation order, the flights that wait for an
// extension); ties go to the last in the rotation; -1: none. A request alone, or no disk tier, parks nothing: one flight alone has
// nobody to leave room for, and without a disk tier there is nowhere to put it. PICO_OLD_RULES: the rule before the park, the
// largest of them whatever the count of flights and the tier.
inline int park_pick(const std::vector<int>& held, bool disk_tier) {
#ifdef PICO_OLD_RULES
  (void)disk_tier;
  return ext_pick(held);
#else
  if (!disk_tier || held.size() < 2) return -1;
  int best = -1;
  for (int i = 0; i < (int)held.size(); ++i)
    if (best < 0 || held[i] >= held[best]) best = i;
  return best;
#endif
}
// Whether a parked flight may come back now: no flight that holds a line waited for an extension in the last pass (`ext_waiters`), and the
// pool can hold the flight's whole need (`pool_holds`, the count admission uses). Without this a parked request would take back
// its own freed numbers in the next pass and the standstill would return. PICO_OLD_RULES: always.
inline bool park_may_resume(int ext_waiters, bool pool_holds) {
#ifdef PICO_OLD_RULES
  (void)ext_waiters, (void)pool_holds;
  return true;
#else
  return ext_waiters == 0 && pool_holds;
#endif
}
// Whether the standstill that has held for `held_s` parks a request now: it has held 2 s and none was parked in the last 2 s. (PICO_OLD_RULES: never.)
inline bool ext_end_due(double held_s, double since_last_end_s) {
#ifdef PICO_OLD_RULES
  (void)held_s, (void)since_last_end_s;
  return false;
#else
  return held_s >= 2.0 && since_last_end_s >= 2.0;
#endif
}

// a request that is not running takes nothing from one that is. Whether a line's conversation is idle for ANY taker (a request's
// admission, a bookmark, a growth, a window): no request is in flight on it, paused or not. PICO_OLD_RULES: a paused request's line is idle for a reservation.
inline bool idle_for_taker(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  return !in_flight || paused;
#else
  (void)paused;
  return !in_flight;
#endif
}

// Whether a line's conversation may be detached to give a read-back unit its numbers: no request is in flight on it. A paused request's line
// is detached only in a pass that makes a reservation (give_back's default), never by a unit: the unit's pieces are idle store until the
// request begins, and the paused line would come back for them.
inline bool unit_may_detach(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  return !in_flight || paused;
#else
  (void)paused;
  return !in_flight;
#endif
}

// Whether a command names every request in flight live, as a split's does (split_names_live), rather than only the running ones
// (counts_as_live): a command that takes numbers from the pool, a tenant's change or a window's opening. Such a command is issued
// between runs, where every decoder is paused, so naming only the running requests would name none, and a request in flight whose
// conversation is on no line would lose its clean pieces to the command's room.
inline bool names_flights(bool takes_numbers) {
#ifdef PICO_OLD_RULES
  (void)takes_numbers;
  return false;  // without the rule: a tenant's change and a window's opening name only the running requests
#else
  return takes_numbers;
#endif
}

// Whether a split command names a request's session live. For the split a request runs from its admission to its finish: in
// flight, on a line or off it, reading, decoding or paused between turns. A split command is always issued between runs, where
// every decoder is paused, so "not paused" protects nothing there.
inline bool split_names_live(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  return running(in_flight, paused);  // without the rule: a paused request's conversation is split like an idle one
#else
  (void)paused;
  return in_flight;
#endif
}

// Whether finish() zeroes a kept session's reservation on its line. The reservation is a reservation for a running request;
// a finished one has none, and a leftover one (up to --grow-ahead positions) is counted as reserved by every sum that
// refuses a consumer (Model::slot_uncommitted, take_extra, the window's unheld sum, the dashboard's reserved).
inline bool unreserve_at_finish() {
#ifdef PICO_OLD_RULES
  return false;  // without the rule: finish() issues kStSave only, and the reservation stays until the line is released
#else
  return true;
#endif
}

// The numbers the lines are reserved but do not hold, summed over the slots. Zero whenever no request is in flight (the
// server's tripwire reads it).
// `reservation` is the line's reservation beyond what it holds (Model::slot_unheld_reservation); -1: not given, and committed beyond mapped stands for it.
// `committed` counts the whole numbers a split conversation's quarter slots stand for, so on an idle split line it is no reservation.
struct SlotNums {
  int64_t committed = 0, mapped = 0, reservation = -1;
};
inline int64_t idle_reserves(const std::vector<SlotNums>& slots) {
  int64_t n = 0;
  for (const SlotNums& s : slots) {
#ifdef PICO_OLD_RULES
    n += s.committed > s.mapped ? s.committed - s.mapped : 0;
#else
    n += s.reservation >= 0 ? s.reservation : (s.committed > s.mapped ? s.committed - s.mapped : 0);
#endif
  }
  return n;
}

// A line whose conversation a consumer may take (idle: no running request uses it, and it is not the consumer's own
// conversation or its base, nor in the run being built).
struct Line {
  int slot = -1;
  uint64_t id = 0;
  uint64_t used = 0;      // Session::used: the least recently used goes first
  int64_t committed = 0;  // Model::slot_committed: a line holding and reserving nothing frees nothing
  bool idle = false;
};

// The least recently used idle line that has something to give, ties to the lowest slot; -1: none. `skip_slot` is the
// consumer's own line.
inline int pick_victim(const std::vector<Line>& lines, int skip_slot) {
  int best = -1;
  uint64_t used = 0;
  for (const Line& l : lines) {
    if (l.slot == skip_slot || !l.idle || l.committed <= 0) continue;
    if (best < 0 || l.used < used || (l.used == used && l.slot < best)) best = l.slot, used = l.used;
  }
  return best;
}

// Server::reclaim's loop: while `short_by()` holds, the least recently used idle line is detached (`detach(slot)`: the
// conversation goes to the store, the line's memory to the pool). Each pass takes one line, so at most lines.size() passes.
// Returns the lines detached; the caller asks `short_by()` again for the verdict.
template <class Short, class Detach>
int detach_until(std::vector<Line> lines, int skip_slot, Short short_by, Detach detach) {
  int n = 0;
  while (short_by()) {
    const int v = pick_victim(lines, skip_slot);
    if (v < 0) break;
    detach(v);
    for (Line& l : lines)
      if (l.slot == v) l.idle = false, l.committed = 0;
    ++n;
  }
  return n;
}

// A session that holds a number at or above a window's top (Model::window_plan); slot < 0: it is on no line.
struct Holder {
  uint64_t id = 0;
  int slot = -1;
};
struct WindowActions {
  std::vector<int> detach;        // slots of idle holders: each detached before the window command
  std::vector<uint64_t> running;  // holders a running request uses: the window waits for them, with no command
};
// What a window plan asks of the server. Nothing: the pool moves what sits above the window's top (a line's cache, a stored
// conversation's, a bookmark's, an image flight's rows) below it, so no holder is detached and none waited for. `idle(id)` is the
// server's test of a holder. PICO_OLD_RULES: the holders on lines that no running request uses are detached, the others are named.
template <class Idle>
WindowActions window_actions(const std::vector<Holder>& holders, Idle idle) {
  WindowActions a;
#ifdef PICO_OLD_RULES
  for (const Holder& h : holders) {
    if (h.slot < 0) continue;
    if (idle(h.id)) a.detach.push_back(h.slot);
    else a.running.push_back(h.id);
  }
#else
  (void)holders, (void)idle;
#endif
  return a;
}
// Whether a window waits for the image flights that hold numbers above its top: they move with the rest. PICO_OLD_RULES: it waits.
inline bool window_waits_for_rows() {
#ifdef PICO_OLD_RULES
  return true;
#else
  return false;
#endif
}

// The windows (factors 32 and 64) as the close sees them.
struct Win {
  int factor = 0;
  bool open = false;
  bool in_use = false;  // a request of this factor exists anywhere: queued, waiting, held, in a run, in turns, or being read
  double used_at = 0;
};
// The window to close when a consumer is short: the least recently used open one no request needs; 0: none.
inline int window_to_close(const std::vector<Win>& w) {
  int best = 0;
  double at = 0;
  for (const Win& x : w) {
    if (!x.open || x.in_use) continue;
    if (!best || x.used_at < at) best = x.factor, at = x.used_at;
  }
  return best;
}

// --window-idle-s: a window unused this long is freed by time when an operator turned it on. Never by default.
#ifdef PICO_OLD_RULES
constexpr int kWindowIdleS = 300;  // without the rule: freed after 300 s whatever a request wants next
#else
constexpr int kWindowIdleS = 0;
#endif
inline bool timer_may_close(int idle_s, double now, double used_at, bool in_use) {
#ifdef PICO_OLD_RULES
  (void)in_use;
  return idle_s > 0 && now - used_at >= idle_s;
#else
  return idle_s > 0 && !in_use && now - used_at >= idle_s;
#endif
}

// Window bookmarks a decode run takes: one at each multiple of `every` in (pos0, pos0 + max_new + slack], an upper bound
// (the run may stop early, and keep_snap thins some). slack covers the positions a queued or drafted step writes past
// max_new.
inline int run_snaps(int pos0, int max_new, int every, int slack) {
  if (every <= 0 || max_new <= 0) return 0;
  const int64_t end = (int64_t)pos0 + max_new + slack;
  const int64_t n = end / every - (int64_t)pos0 / every;
  return n > 0 ? (int)n : 0;
}

}  // namespace reclaim

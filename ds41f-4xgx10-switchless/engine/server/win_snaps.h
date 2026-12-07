// Which window snapshots a session keeps: the ones near its end, and the one where it parted from the conversation it
// began as a copy of. Pure, host only: tests/win_snaps_test.cpp. Built with -DPICO_OLD_RULES a session has no fork
// point, and the test fails.
#pragma once

#include <cstdint>

namespace winsnaps {

// The window snapshots a session keeps, by their distance d from its history's end E: every one (each
// `every` positions) while d < 8 * every; further back those at multiples of every * 2^k, k = 1, 2, ...
// as d passes 8, 16, 32, ... times every. That is four per doubling of d: a restart d positions before
// the end re-prefills at most d / 3 positions from the snapshot below it (at most a third of what the
// client dropped), and a session holds O(log E) snapshots (28 at 250k positions, not 245). As E grows
// the multiples coarsen, so a snapshot dropped once is never wanted again.
inline bool keep_snap(int s, int E, int every) {
  const int64_t d = (int64_t)E - s, dense = 8ll * every;
  if (d < dense) return true;
  int64_t g = 2ll * every;
  for (int64_t lim = 2 * dense; d >= lim; lim *= 2) g *= 2;
  return s % g == 0;
}

constexpr int kNone = -1;

// The fork point of a session that starts from another's history with p ids in common: the last snapshot position at or
// below p. The next conversation that begins the same way restarts there however long this one has grown.
inline int fork_point(int p, int every) {
#ifdef PICO_OLD_RULES
  (void)p, (void)every;
  return kNone;
#else
  const int fp = p / every * every;
  return fp >= 2 * every ? fp : kNone;
#endif
}

// A session's fork point after a turn of its own whose prompt has p ids in common with its history: gone when they part
// below it, since what follows is not the beginning it shared. A turn that only restarts below it (its snapshots
// gave way) reads the same ids again and takes the point again as it passes.
inline int fork_after(int fork, int p) { return fork > p ? kNone : fork; }

// Whether a session of E positions keeps a snapshot at s (while a prompt is read: E is the prompt's end).
inline bool wanted(int s, int E, int every, int fork) { return s == fork || keep_snap(s, E, every); }

}  // namespace winsnaps

// server/win_snaps.h (host only, no GPU): a conversation is simulated the way serve.cpp drives the rules (the snapshots
// taken while a prompt is read, a base's copied by a fork, a history cut, the thinning at a turn's end) and the next
// fork's restart point is read from what is left. Built with -DPICO_OLD_RULES (no fork point) the red cases fail. Exit 0
// when every case passes.
#include <cstdio>
#include <iterator>
#include <set>

#include "../win_snaps.h"

namespace {

constexpr int kEvery = 1024;

int g_bad = 0, g_n = 0;
void check(bool ok, const char* what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what);
}

struct Conv {
  std::set<int> snaps;
  int fork = winsnaps::kNone;

  // a prompt of n positions read from q on, in pieces of `piece` rows
  void read(int q, int n, int piece) {
    for (int pos = q; pos < n; pos += piece) {
      const int end = pos + piece < n ? pos + piece : n;
      for (int sn = (pos / kEvery + 1) * kEvery; sn <= end; sn += kEvery)
        if (winsnaps::wanted(sn, n, kEvery, fork)) snaps.insert(sn);
    }
    for (auto i = snaps.begin(); i != snaps.end();) i = winsnaps::wanted(*i, n, kEvery, fork) ? std::next(i) : snaps.erase(i);
  }
  // its next turn: the first p ids are its history's, it restarts at q and holds n positions at the end
  void turn(int p, int q, int n) {
    snaps.erase(snaps.upper_bound(q), snaps.end());
    fork = winsnaps::fork_after(fork, p);
    read(q, n, 8192);
  }
  int restart(int p) const {  // the latest snapshot at or below p
    const auto i = snaps.upper_bound(p);
    return i == snaps.begin() ? 0 : *std::prev(i);
  }
};

Conv start(int n) {
  Conv c;
  c.read(0, n, 8192);
  return c;
}

// a conversation of n positions that shares its first p with b
Conv fork_of(const Conv& b, int p, int n, int piece = 8192) {
  Conv c;
  const int q = b.restart(p);
  c.snaps.insert(b.snaps.begin(), b.snaps.upper_bound(q));
  c.fork = winsnaps::fork_point(p, kEvery);
  c.read(q, n, piece);
  return c;
}

}  // namespace

int main() {
  // the point itself
  check(winsnaps::fork_point(13500, kEvery) == 13312, "the last snapshot position at or below the common prefix");
  check(winsnaps::fork_point(13312, kEvery) == 13312, "a common prefix that ends on one");
  check(winsnaps::fork_point(2048, kEvery) == 2048, "the shortest beginning worth a point");
  check(winsnaps::fork_point(2047, kEvery) == winsnaps::kNone, "a shorter one has none");
  check(winsnaps::fork_point(0, kEvery) == winsnaps::kNone, "nothing shared: none");
  check(winsnaps::fork_after(13312, 13312) == 13312 && winsnaps::fork_after(13312, 90000) == 13312, "a turn that changes nothing below it leaves it");
  check(winsnaps::fork_after(13312, 13311) == winsnaps::kNone && winsnaps::fork_after(13312, 0) == winsnaps::kNone, "a turn that changes the ids below it ends it");
  check(winsnaps::fork_after(winsnaps::kNone, 0) == winsnaps::kNone, "none stays none");

  // a long base has no snapshot near its beginning, so the first fork reads its shared beginning again
  const Conv a = start(180000);
  check(a.restart(13500) == 0, "the base's first snapshot is past the shared beginning");
  // the fork's prompt is so long that keep_snap alone would not take the point while it is read
  check(!winsnaps::keep_snap(13312, 60000, kEvery), "case: keep_snap leaves the fork point out of this prompt");
  Conv b = fork_of(a, 13500, 60000);
  check(b.snaps.count(13312) == 1, "the fork point is taken while the prompt is read");
  b.turn(60000, 60000, 100000);
  check(b.restart(13500) == 13312, "it is there when the conversation has grown");
  b.turn(100000, 100000, 1000000);
  check(b.restart(13500) == 13312, "and at any length");

  // the next fork restarts there and has the point from its base
  Conv c = fork_of(b, 13500, 15500);
  c.turn(15500, 15500, 100000);
  check(c.restart(13500) == 13312, "a fork of the fork keeps the point it came with");

  // however the prompt is cut into pieces
  for (const int piece : {1024, 1500, 8192, 13312, 16384})
    check(fork_of(a, 13500, 60000, piece).snaps.count(13312) == 1, "the point is taken whatever the pieces");

  // one point a conversation: a fork of b further on keeps its own, not b's
  Conv d = fork_of(b, 70000, 71000);
  d.turn(71000, 71000, 500000);
  check(d.snaps.count(69632) == 1, "its own point is kept");
  check(d.snaps.count(13312) == 0, "its base's is thinned as any other");

  // the client rewrites the beginning: the point goes, and is not taken again
  Conv e = fork_of(b, 13500, 15500);
  e.turn(9000, 8192, 100000);
  check(e.fork == winsnaps::kNone && e.snaps.count(13312) == 0, "a history cut below the point has none");

  // memory pressure dropped the snapshot: a turn that restarts above it does not look for it; one that has lost every
  // snapshot and reads the same beginning again takes it again
  Conv g = fork_of(a, 13500, 60000);
  g.snaps.erase(13312);
  g.turn(60000, 60000, 100000);
  check(g.snaps.count(13312) == 0, "a dropped point is not looked for");
  g.snaps.clear();
  g.turn(100000, 0, 110000);
  check(g.restart(13500) == 13312, "it is taken again when its rows are read again");

  // a conversation that is no fork keeps what keep_snap keeps, and a fork one more at most
  for (int n = 20000; n <= 400000; n += 20000) {
    const Conv x = start(n), y = fork_of(a, 13500, n);
    bool same = true;
    for (int s = kEvery; s <= n; s += kEvery) same = same && (x.snaps.count(s) == 1) == winsnaps::keep_snap(s, n, kEvery);
    check(same, "no fork: keep_snap's snapshots, no other");
    check(y.snaps.size() <= x.snaps.size() + 1, "a fork: at most one more");
  }
  std::printf("win_snaps_test: %d checks, %d failed\n", g_n, g_bad);
  return g_bad ? 1 : 0;
}

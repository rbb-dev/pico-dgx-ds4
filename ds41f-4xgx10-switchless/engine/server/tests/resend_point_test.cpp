// server/resend.h (host only, no GPU): a conversation is simulated the way serve.cpp drives the rules (choose()'s window snapshots,
// pf_begin's cut at the restart point, the snapshots a prompt's pieces take, pf_end's prompt-end snapshot and the snapshot for the
// prompt sent again, a reply long enough that the live ring and the end snapshot no longer reach back), and the restart of each
// prompt is read. Built with -DPICO_OLD_RESEND (the rule before: only the encoder's snapshot at n - 128) the red cases fail. Every
// snapshot taken from the working ring is checked against the ring's exact ranges, and every restart that runs every layer against
// the decoder's rings its snapshot holds. Exit 0 when every case passes.
#include <algorithm>
#include <cstdio>
#include <set>

#include "../resend.h"
#include "../win_snaps.h"

namespace {

constexpr int kEvery = 1024;  // --snap-every
constexpr int kReach = 66;    // positions past the history's end a reply's last step writes (drafts)

int g_bad = 0, g_n = 0;
void check(bool ok, const char* what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what);
}

struct Conv {
  bool ced = true;
  std::set<int> snaps, enc;  // the window snapshots, and those holding the encoder's layers only
  int pe_snap = -1, pe_enc = -1;
  int lo = 0, w = 0, dec_lo = 0, E = 0;
  bool bad_snap = false, bad_restart = false;

  // a snapshot of the working ring at x: exact for every layer from max(lo, w - 256, dec_lo), for the encoder's from max(lo, w - 256)
  void take(int x, bool enc_only) {
    const int need = x - resend::kRows, ring_lo = std::max(lo, w - 2 * resend::kRows);
    if (x < resend::kRows || need < ring_lo || (!enc_only && need < dec_lo)) bad_snap = true;
    snaps.insert(x);
    if (enc_only) enc.insert(x);
  }

  // a prompt of n positions with p in common with the history (at most n - 1); returns its restart point
  int send(int n, int p) {
    p = std::min(p, n - 1);
    int q = 0, from = -1;
    for (const int sn : snaps) {
      const int r = resend::from_snap(sn, p, n, enc.count(sn) > 0, ced);
      if (r > q) q = r, from = sn;
    }
    // pf_begin: the state at q, the history cut there
    if (from < 0) lo = w = dec_lo = 0;
    else lo = from - resend::kRows, w = q, dec_lo = std::max(0, q - 127);
    for (auto it = snaps.begin(); it != snaps.end();) it = *it > q ? (enc.erase(*it), snaps.erase(it)) : std::next(it);
    if (pe_snap > q) pe_snap = -1;
    if (pe_enc > q) pe_enc = -1;
    const bool ced_run = ced && n - q >= resend::kReplay;
    if (!ced_run && from >= 0 && enc.count(from)) bad_restart = true;  // every layer from a snapshot without the decoder's
    // the pieces: a snapshot at each multiple of snap_every (the encoder's only inside a CED run)
    for (int sn = (q / kEvery + 1) * kEvery; sn <= n; sn += kEvery)
      if (sn >= 128 && winsnaps::wanted(sn, n, kEvery, winsnaps::kNone)) {
        snaps.insert(sn);
        if (ced_run && sn < n) enc.insert(sn);
      }
    w = std::max(w, n);
    if (ced_run) dec_lo = n - resend::kReplay;
    // pf_end: the point for the prompt sent again (read first), the prompt-end snapshot, then the point
    const resend::Point rp = resend::point(n, q, ced_run, ced, lo, w, dec_lo, snaps.count(q) > 0 && !enc.count(q));
    if (n >= 128 && n % kEvery != 0 && n != pe_snap) {
      if (pe_snap >= 0 && pe_snap != rp.at) snaps.erase(pe_snap), enc.erase(pe_snap);
      take(n, false);
      pe_snap = n;
    }
    const int old = pe_enc;
    pe_enc = -1;
    if (old >= 0 && old != rp.at && old != pe_snap && old % kEvery != 0 && snaps.count(old)) snaps.erase(old), enc.erase(old);
    if (rp.at >= 0) {
      if (!snaps.count(rp.at)) take(rp.at, rp.enc);
      pe_enc = rp.at;
    }
    return q;
  }

  // the reply: m positions decoded after the prompt (the live ring and the end snapshot then hold only its last positions)
  void reply(int n, int m) { E = n + m, w = E + kReach; }
};

void expect(int got, int want, const char* what) {
  char b[256];
  std::snprintf(b, sizeof b, "%s: restart %d, want %d", what, got, want);
  check(got == want, b);
}

}  // namespace

int main() {
  // 1. the first turn's prompt sent again (the measured case: 1,758 and 1,770 reused 1,024 before the encoder's snapshot): even n
  //    restarts at n - 128, odd n at n - 1. Not changed by this rule (green before and after).
  for (const int n : {1758, 1770, 624, 2048}) {
    Conv c;
    c.send(n, 0);
    c.reply(n, 300);
    char w[96];
    std::snprintf(w, sizeof w, "first prompt of %d sent again", n);
    expect(c.send(n, n), n - 128, w);
    std::snprintf(w, sizeof w, "first prompt of %d sent a third time", n);
    c.reply(n, 300);
    expect(c.send(n, n), n - 128, w);
    check(!c.bad_snap && !c.bad_restart, "first prompt: every snapshot inside the ring, every short restart has the decoder's rings");
  }
  for (const int n : {1759, 1771, 625}) {
    Conv c;
    c.send(n, 0);
    c.reply(n, 300);
    expect(c.send(n, n), n - 1, "odd first prompt sent again");
  }

  // 2. a second turn of 60 new positions that restarted from the first prompt's end snapshot at 1,770 (the history shares the first
  //    prompt whole): sent again it restarts at 1,770, where the turn began; before, its working ring (from 1,642) no longer held
  //    [1,574, 1,702) for the encoder's snapshot at 1,702, the snapshot at 1,770 had gone with the new prompt-end one, and it fell
  //    back to the window snapshot at 1,024.
  {
    Conv c;
    c.send(1770, 0);
    c.reply(1770, 300);
    expect(c.send(1830, 1770), 1770, "second turn, from the first prompt's end");
    c.reply(1830, 300);
    expect(c.send(1830, 1830), 1770, "second turn of 60 positions sent again [red before: 1,024]");
    c.reply(1830, 300);
    expect(c.send(1830, 1830), 1770, "the same, a third time [red before: 1,702]");
    c.reply(1830, 300);
    expect(c.send(1846, 1800), 1770, "second turn edited after 30 of its 60 positions [red before: 1,702]");
    check(!c.bad_snap && !c.bad_restart, "second turn: every snapshot inside the ring, every short restart has the decoder's rings");
  }

  // 3. the same with a second turn of 2 positions (the ring does not reach n - 130; the turn's restart point is held)
  {
    Conv c;
    c.send(1770, 0);
    c.reply(1770, 300);
    expect(c.send(1772, 1770), 1770, "second turn of 2 positions");
    c.reply(1772, 300);
    expect(c.send(1772, 1772), 1770, "second turn of 2 positions sent again [red before: 1,024]");
    check(!c.bad_snap && !c.bad_restart, "two positions: every snapshot inside the ring");
  }

  // 4. a second turn after an odd first prompt (reasoning dropped: it shares 1,770 of 1,771): it restarts at 1,770 from the snapshot
  //    at 1,771, which the cut at 1,770 drops; its working ring holds every layer from 1,643, so the snapshot is at n - 2.
  {
    Conv c;
    c.send(1771, 0);
    c.reply(1771, 300);
    expect(c.send(1830, 1770), 1770, "second turn after an odd first prompt");
    c.reply(1830, 300);
    expect(c.send(1830, 1830), 1828, "that turn sent again [red before: 1,024]");
    check(!c.bad_snap && !c.bad_restart, "odd first prompt: every snapshot inside the ring");
  }

  // 5. a second turn of at least 128 positions is a CED run: the encoder's snapshot at n - 128 (unchanged).
  {
    Conv c;
    c.send(1770, 0);
    c.reply(1770, 300);
    expect(c.send(2000, 1770), 1770, "second turn of 230 positions");
    c.reply(2000, 300);
    expect(c.send(2000, 2000), 1872, "that turn sent again");
    check(!c.bad_snap && !c.bad_restart, "CED second turn: every snapshot inside the ring");
  }

  // 6. CED off (--exact): every run computes every layer, so a first prompt of even length leaves a snapshot at n - 2
  {
    Conv c;
    c.ced = false;
    c.send(1770, 0);
    c.reply(1770, 300);
    expect(c.send(1770, 1770), 1768, "exact: first prompt of 1,770 sent again [red before: 1,024]");
    check(!c.bad_snap, "exact: every snapshot inside the ring");
  }

  // 7. what a snapshot gives: an odd one gives the even position below it; an encoder-only one only a restart of at least 128
  check(resend::from_snap(1771, 1770, 1771, false, true) == 1770, "odd snapshot: sn - 1");
  check(resend::from_snap(1770, 1769, 1770, false, true) == -1, "a snapshot past the common prefix gives nothing");
  check(resend::from_snap(1642, 1769, 1770, true, true) == 1642, "encoder-only snapshot, 128 positions after it");
  check(resend::from_snap(1644, 1769, 1770, true, true) == -1, "encoder-only snapshot, fewer than 128 positions after it");
  check(resend::from_snap(1644, 1769, 1770, true, false) == 1644, "CED off: every snapshot holds every layer");

  // 8. a fork that takes its base's line and restores the base's end bookmark: the base's save leaves the bookmark where choose() saw
  //    it (serve.cpp persist_ops). The base checkpointed at 5,283, then decoded to 5,934; the fork's common prefix 5,303 (no window
  //    snapshot in (5,283, 5,303]): the plan restores the bookmark at 5,283 and cuts at 5,283.
  {
    auto old_rule = [](int end_pos, int E, bool) { return end_pos != E ? E : end_pos; };  // the save before 12-08
    const int E0 = 5283, E = 5934;
    expect(resend::restored_end(E0, E, true), E0, "fork restoring the base's older end bookmark: the bookmark the plan chose");
    expect(old_rule(E0, E, true), E, "control: the old save moves it to the base's end first [red before: the fork got E's rings over a cut at 5,283]");
    expect(resend::restored_end(E0, E, false), E, "a fork from the live state or a snapshot: the base's bookmark moves to its end, as before");
    expect(resend::restored_end(E, E, true), E, "a bookmark at the end already: nothing moves");
    check(resend::save_moves_end(E0, E, false) && !resend::save_moves_end(E0, E, true) && !resend::save_moves_end(E, E, false),
          "the save pushes kStSnapEnd exactly when the bookmark is elsewhere and the fork does not restore it");
  }

  std::printf("resend_point_test: %d of %d checks pass\n", g_n - g_bad, g_n);
  return g_bad ? 1 : 0;
}

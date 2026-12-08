// A prompt sent again (a regenerate: the same prompt, rewinding into the session's own reply): the restart a window snapshot gives a
// prompt, and the snapshot a prompt of even length leaves at its end so that the same prompt sent again restarts late. Pure, host only:
// tests/resend_point_test.cpp. Built with -DPICO_OLD_RESEND a prompt that ran every layer (a turn of fewer than 128 new positions under CED)
// leaves only the encoder's snapshot at n - 128, which its working ring no longer holds after a restart from a snapshot, and the test
// fails.
#pragma once

#include <algorithm>

namespace resend {

constexpr int kRows = 128;    // positions a window snapshot holds; the working ring holds twice as many
constexpr int kReplay = 128;  // CED's decoder replay

// The restart a window snapshot at sn gives a prompt of n positions with p in common with the history (-1: none): sn, or sn - 1 when sn
// is odd (a snapshot keeps no ratio-2 carry). With CED a restart that leaves fewer than kReplay positions runs every layer, so it needs
// the decoder's rings, which an encoder-only snapshot (`enc`, Session::enc_snaps) does not hold.
inline int from_snap(int sn, int p, int n, bool enc, bool ced) {
  const int q = sn & 1 ? sn - 1 : sn;
  return q <= p && (!ced || n - q >= kReplay || !enc) ? q : -1;
}

// The snapshot a prompt's end leaves for the same prompt sent again (Session::pe_enc).
struct Point {
  int at = -1;       // its position (-1: none)
  bool enc = false;  // it holds the encoder's layers only
};

// Sent again, a prompt of n positions has n - 1 in common with the history. For an odd n the snapshot at its end gives that restart
// (Session::pe_snap). For an even n the restart is even, so at most n - 2:
//   - a run that computed every layer (CED off, or fewer than kReplay new positions: `ced_run` false) leaves the working ring exact for
//     every layer from max(lo, w - 2 * kRows, dec_lo) to n. A turn of fewer than kReplay new positions keeps its own restart point q
//     (even): held already (`q_full`: a snapshot of every layer there) or taken from the ring. Sent again, the prompt runs from q as
//     this run did, and a prompt that edits the turn's new text restarts there too. Else a snapshot at n - 2, when the ring still
//     holds [n - 130, n - 2);
//   - a CED run left the decoder's rings only over [n - 128, n), so the latest restart is n - 128, from the encoder's snapshot there
//     (a CED turn of 128 positions, the one the run ended with), when the ring still holds [n - 256, n - 128) of the encoder's layers.
// lo, w, dec_lo: the working ring's exact ranges after the run (serve.cpp's Session fields).
inline Point point(int n, int q, bool ced_run, bool ced_on, int lo, int w, int dec_lo, bool q_full) {
  if (n % 2) return {};
  const int ring_lo = std::max(lo, w - 2 * kRows);
#ifndef PICO_OLD_RESEND
  if (!ced_run) {
    const int every_lo = std::max(ring_lo, dec_lo);  // the ring holds every layer from here to n
    if (n - q < kReplay && q >= kRows && q % 2 == 0 && (q_full || q - kRows >= every_lo)) return {q, false};
    const int r = n - 2;
    if (r >= kRows && r - kRows >= every_lo) return {r, false};
  }
#else
  (void)q, (void)ced_run, (void)dec_lo, (void)q_full;
#endif
  const int e = n - kReplay;
  if (ced_on && e >= kRows && e - kRows >= ring_lo) return {e, true};
  return {};
}

}  // namespace resend

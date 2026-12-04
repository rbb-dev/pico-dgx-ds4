// ctl_word.h: the 64-bit control word (an entry's cancel bit is 32 + k, the low half keeps its meaning). Host only: no engine, no GPU.
#include <cstdint>
#include <cstdio>

#include "../ctl_word.h"
#include "../mem_watch.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
struct Out {  // the two words of ops::SampleOut
  uint32_t ctl, ctl_hi;
};
}  // namespace

int main() {
  // an entry's bit ends that entry and no other
  for (int k = 0; k < ctlw::kEntries; ++k) {
    const uint64_t w = ctlw::entry_bit(k);
    bool only = true;
    for (int q = 0; q < ctlw::kEntries; ++q) only = only && (ctlw::entry_set(w, q) == (q == k));
    check(only && ctlw::low(w) == 0 && ctlw::high(w) == (1u << k), "an entry's cancel bit is 32 + k: it ends entry k and no other, and the low half stays empty");
  }
  check(ctlw::entry_bit(32) == 0 && ctlw::entry_bit(-1) == 0, "no bit past 32 entries, none below 0");
  {  // entries past 28: the head's word had no room (bits 29-31 are the rides and the pause)
    bool ok = true;
    for (int k = 28; k < 32; ++k) ok = ok && ctlw::entry_set(ctlw::entry_bit(k), k) && ctlw::low(ctlw::entry_bit(k)) == 0;
    check(ok, "RED: entries 28 to 31 have cancel bits of their own (bits 60 to 63), clear of the pause, the watch and the ride");
  }
  // the control bits and a single run's bit 0 are where they were
  check(memwatch::kCtlBit == (1u << 30) && memwatch::kCtlSplitBit == (1u << 29), "the watch is bit 30 and the imager's ride bit 29, as before");
  {
    const uint32_t pause = 1u << 31;
    const uint64_t w = pause | memwatch::kCtlBit | memwatch::kCtlSplitBit | 1u;
    check(ctlw::low(w) == (pause | memwatch::kCtlBit | memwatch::kCtlSplitBit | 1u) && ctlw::high(w) == 0,
          "the pause, the watch, the ride and a single run's bit 0 live in the low half; no entry reads them as its own");
    bool none = true;
    for (int k = 0; k < ctlw::kEntries; ++k) none = none && !ctlw::entry_set(w, k);
    check(none, "no entry is cancelled by any of the four low bits");
    const uint64_t both = w | ctlw::entry_bit(31);
    check(ctlw::entry_set(both, 31) && !ctlw::entry_set(both, 30) && ctlw::low(both) == ctlw::low(w), "an entry's bit set beside the control bits changes none of them");
  }
  {  // the word as it travels: two 32-bit halves in the header, joined back from the step's output
    const uint64_t w = ctlw::entry_bit(5) | ctlw::entry_bit(31) | (1u << 31) | (1u << 30);
    const Out o{ctlw::low(w), ctlw::high(w)};
    check(ctlw::of(o) == w, "a word survives the sampler's header: low half, high half, joined");
    check(ctlw::of(Out{0, 0}) == 0 && ctlw::of(Out{0xFFFFFFFFu, 0}) == 0xFFFFFFFFull, "the halves do not mix");
  }
  // toggles keep working on a 64-bit word: the watch and the ride flip with an entry's bit set
  {
    uint64_t word = ctlw::entry_bit(20);
    word ^= memwatch::kCtlBit;
    check(ctlw::entry_set(word, 20) && (ctlw::low(word) & memwatch::kCtlBit) != 0, "the watch's toggle leaves an entry's cancel bit alone");
    word ^= memwatch::kCtlBit;
    word ^= memwatch::kCtlSplitBit;
    check(ctlw::entry_set(word, 20) && (ctlw::low(word) & memwatch::kCtlBit) == 0 && (ctlw::low(word) & memwatch::kCtlSplitBit) != 0, "and so does the ride's");
  }
  std::printf("%s\n", fails ? "ctl_word_test FAILED" : "ctl_word_test passed");
  return fails ? 1 : 0;
}

// Rank 0's control word, 64 bits. The low half is the word of before: bit 0 stops a single run, bit 29 is the imager's ride (kCtlSplit),
// bit 30 the memory watch (kCtlWatch), bit 31 the pause (kCtlPause), every other low bit free. The high half is the entries': bit 32 + k
// ends entry k of a batch run (its place in the run, never its slot), so a run of up to 32 entries has a cancel bit each and nothing of
// the low half moves. The word is read when a step's sample kernel runs, goes to every rank in the sampler's exchange (two words of its
// 16-byte header, the posted bytes do not grow) and comes back in every rank's SampleOut::ctl (low half) and ::ctl_hi (high half), so
// every rank reads the same word in the same step. Host only, no engine state: tested by tests/ctl_word_test.cpp.
#pragma once

#include <cstdint>

namespace ctlw {

constexpr int kEntries = 32;     // entries with a cancel bit
constexpr int kEntryShift = 32;  // entry k's bit is 1 << (kEntryShift + k)
constexpr uint64_t kLowMask = 0x00000000FFFFFFFFull;
constexpr uint64_t kEntryMask = 0xFFFFFFFF00000000ull;

constexpr uint64_t entry_bit(int k) { return (k >= 0 && k < kEntries) ? 1ull << (kEntryShift + k) : 0ull; }
constexpr bool entry_set(uint64_t w, int k) { return (w & entry_bit(k)) != 0; }
constexpr uint32_t low(uint64_t w) { return (uint32_t)(w & kLowMask); }
constexpr uint32_t high(uint64_t w) { return (uint32_t)(w >> 32); }
constexpr uint64_t join(uint32_t lo, uint32_t hi) { return ((uint64_t)hi << 32) | lo; }
// The word of a step's output (ops::SampleOut: ctl, ctl_hi).
template <class Out>
constexpr uint64_t of(const Out& o) {
  return join(o.ctl, o.ctl_hi);
}

}  // namespace ctlw

// The prompt's tokens under copy drafting: what rank 0 sends (DSGB10_COPY_DELTA). Pure, host only: tests/pmirror_test.cpp.
//
// Copy drafting (model/copy.h) keeps each slot's whole token history in a mirror on every rank's GPU, so without this switch every
// request sends its whole prompt to every rank from position 0, however much of it the slot's mirror already holds (4 bytes a
// token through the host all-gather: about 12 ms a request at 1M tokens, 50 ms at 4M). With DSGB10_COPY_DELTA=1 rank 0 sends the
// prompt from the first position the mirrors may not hold, and every rank makes its table again from its own mirror with the
// same kernels and arguments a set of the whole prompt runs (Model::set_tokens' mirror_whole). The mirror, its length and its
// table come out as the whole prompt's, bit for bit; only the bytes on the wire change.
//
// A mirror is on the device, so rank 0 does not compare it: it keeps a record of what every rank's mirror of a slot is known to
// hold, and every rank keeps the same record from the same commands.
//   - A set of a slot's tokens (kCmdTokens) gets a number of its own (`gen`). The record of the slot is {gen, len}: the mirror's
//     positions [0, len) are that set's tokens.
//   - A command that runs steps from position p (a prompt's short remainder as a step, a decode run, a batch entry) lowers len to
//     p: a step writes its tokens into the mirror from p on, never below it.
//   - A session remembers the set that last wrote its history into a mirror (Session::tok_gen). Its history below that set's
//     length only changes at its next set (serve.cpp: cut at the restart point, extended by the prompt's pieces and the reply).
// So when the slot's record names the very set the continued session (its own, or a fork's base) remembers, the mirror below
// min(len, the ids the prompt shares with that history) is the prompt, and the request sends from there (at most q - 3: the
// Engram hashes three positions back, as without copy drafting). Any other case sends the whole prompt: a slot that held
// another conversation since, a session that ran in another slot since, a session read back from the disk tier into another
// slot, a fork in a slot of its own, a restart (no record), an image the two prompts do not hold alike below that point.
//
// Before the tokens go every rank says whether its own record of the slot names the same set and reaches the first position sent
// (one host all-gather of 16 bytes a rank). Where any rank's does not, the whole prompt goes, on every rank alike: a mirror
// out of step costs the bytes, never a wrong history.
//
// DSGB10_COPY_DELTA=2 is the audit: rank 0 decides as with 1, the whole prompt goes as with 0, and every rank reads its mirror back
// from the device and compares it with the prompt below the position 1 would have sent from (one line a rank a request).
//
// Only rank 0 reads the variable; the other ranks follow the command (Cmd::mir_*), so its value need not be set on them.
// Built with -DPICO_OLD_PMIRROR send_from is the rule of before (the whole prompt whenever copy drafting is on) and the test's
// cases that count the tokens sent fail. Built with -DPICO_PMIRROR_NAIVE the records are not read (the prompt goes from the end
// of what it shares with the session's history, whatever the slot's mirror holds) and the cases that compare the ranks' mirrors
// with the whole prompt's fail: the control that those cases can fail.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace pmirror {

inline constexpr const char* kEnv = "DSGB10_COPY_DELTA";
enum : int { kOff = 0, kOn = 1, kAudit = 2 };
// The variable's text as a mode (unset or empty: off); -1: a text that is none of 0, 1, 2.
inline int mode_from(const char* e) {
  if (!e || !*e) return kOff;
  return e[0] >= '0' && e[0] <= '2' && !e[1] ? e[0] - '0' : -1;
}

// An image's rows in a prompt: the mirror holds -1 at [start, start + rows).
struct Span {
  int32_t start = 0, rows = 0;
};

// What a rank knows of one slot's mirror: positions [0, len) are the tokens of set `gen` (0: nothing known).
struct Rec {
  uint64_t gen = 0;
  int32_t len = 0;
};

// Every rank's records, one a slot, kept from the commands alone (the same on every rank).
struct Book {
  static constexpr int kSlots = 1024;  // above any engine's slots; a slot outside is not recorded
  std::vector<Rec> r;
  int cur = -1;  // the slot the commands act on (Cmd::slot >= 0 names it, -1 keeps the one before)

  Rec get(int slot) const { return slot >= 0 && slot < (int)r.size() ? r[slot] : Rec{}; }
  void use(int slot) {
    if (slot >= 0) cur = slot;
  }
  // The slot's tokens were set (its whole history, or its tail on a mirror that held the rest): set `gen`, len positions.
  void set(int slot, uint64_t gen, int len) {
    if (Rec* x = at(slot)) *x = Rec{gen, std::max(len, 0)};
  }
  // Steps run in the slot from position pos0: the mirror is theirs from there on.
  void stepped(int slot, int pos0) {
    if (slot >= 0 && slot < (int)r.size()) r[slot].len = std::min(r[slot].len, std::max(pos0, 0));
  }

 private:
  Rec* at(int slot) {
    if (slot < 0 || slot >= kSlots) return nullptr;
    if (slot >= (int)r.size()) r.resize((size_t)slot + 1);
    return &r[slot];
  }
};

// c lowered to the first position below it where the two prompts do not hold an image alike: the start of the first image of
// either that begins below c and that the other does not hold with the same start and rows. (Below the result the two prompts
// have -1 at the same positions.)
inline int images_alike_below(const std::vector<Span>& a, const std::vector<Span>& b, int c) {
  const int c0 = c;
  for (int side = 0; side < 2; ++side) {
    const std::vector<Span>& x = side ? b : a;
    const std::vector<Span>& y = side ? a : b;
    for (const Span& s : x) {
      if (s.rows <= 0 || s.start >= c0) continue;
      bool held = false;
      for (const Span& t : y) held = held || (t.start == s.start && t.rows == s.rows);
      if (!held) c = std::min(c, std::max<int>(s.start, 0));
    }
  }
  return c;
}

// A request's prompt, as rank 0 knows it when it sets the slot's tokens.
struct Ask {
  bool on = false;    // DSGB10_COPY_DELTA is 1 or 2
  bool copy = false;  // copy drafting is on (the slots have mirrors)
  int n = 0;          // the prompt's positions
  int q = 0;          // its restart point: the state is computed from q on
  // ids the prompt shares with the history it continues (the session's own, or a fork's base's), images compared (lcp_img), as
  // that history stood before this request cut it; 0 when it continues none
  int common = 0;
  uint64_t src_gen = 0;  // the set that last wrote that history into a mirror (Session::tok_gen; 0: none)
  Rec held;              // the slot's record
  const std::vector<Span>* held_img = nullptr;  // the images of the prompt that set wrote
  const std::vector<Span>* img = nullptr;       // this prompt's
};

// The first position rank 0 sends: the payload is the prompt's positions [send_from, n).
inline int send_from(const Ask& a) {
  const int tail = std::max(0, a.q - 3);  // the Engram hashes three positions back
  if (!a.copy) return tail;               // no mirror: as ever
#ifdef PICO_OLD_PMIRROR
  return 0;
#else
  if (!a.on) return 0;
#ifdef PICO_PMIRROR_NAIVE
  return std::max(0, std::min(std::min(a.common, a.n), tail));
#else
  if (!a.src_gen || a.held.gen != a.src_gen) return 0;  // the slot's mirror is not known to hold this history
  int c = std::min(std::min(a.common, (int)a.held.len), a.n);
  static const std::vector<Span> none;
  c = images_alike_below(a.held_img ? *a.held_img : none, a.img ? *a.img : none, c);
  return std::max(0, std::min(c, tail));
#endif
#endif
}

// What a rank answers when rank 0 means to send from pos0 onto set `base`: its own record, and whether it agrees.
struct Vote {
  uint64_t gen = 0;
  int32_t len = 0, ok = 0;
};
inline Vote vote(const Rec& mine, uint64_t base, int pos0) {
  Vote v;
  v.gen = mine.gen, v.len = mine.len;
#ifdef PICO_PMIRROR_NAIVE
  (void)base, (void)pos0;
  v.ok = 1;
#else
  v.ok = base != 0 && mine.gen == base && pos0 >= 0 && mine.len >= pos0 ? 1 : 0;
#endif
  return v;
}
// Every one of the n ranks agrees (each rank reads the same n answers, so each reaches the same verdict).
inline bool agreed(const Vote* all, int n) {
  for (int r = 0; r < n; ++r)
    if (!all[r].ok) return false;
  return n > 0;
}

// The first of the n positions where a and b differ; n when none does (the audit's comparison).
inline int first_diff(const int32_t* a, const int32_t* b, int n) {
  int i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

}  // namespace pmirror

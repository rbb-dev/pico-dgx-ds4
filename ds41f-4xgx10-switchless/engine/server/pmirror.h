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
// A mirror is a ring of cap positions (model/copy.h Unit): it holds a history's latest cap positions, and a write at position w
// takes the slot of position w - cap. So a tail is sent only when every position the whole prompt's set leaves in the ring,
// [max(0, n - cap), n), is either in the tail or still in the ring: the record keeps `top`, the highest position any write may
// have reached since its set (the set's end; each command's steps' bound, steps_top below), and a tail that would need a position
// under top - cap (its slot may hold a later position: a regenerate or an edit after the conversation passed cap) starts at
// max(0, n - cap) instead, where the tail fills the ring by itself. `top` is each command's bound (min(limit, pos0 + max_new) + the
// step spill), not the position the reply reached, so past cap an ordinary turn whose bound runs past the new text (agent clients send
// max_tokens 32000) also sends the ring whole: ~8 MiB a request past 2,097,152 positions. Below cap the tail is unchanged while top <=
// cap; a prompt within one bound of cap (n + bound > cap) sends its whole prompt.
//
// DSGB10_COPY_DELTA=2 is the audit, a test setting: everything 1 does (the tail goes and is set on 1's device path), then on every
// rank the state that path left (the mirror's length, its tokens, a hash of its table, read back from the device) is compared with a
// reference: the whole prompt (a second payload) set from 0 the way 0 sets it, read back the same way. One pmirror-audit line a rank
// a tail (tokens_plan, audit_tail, audit_line); the reference's state is the one the request goes on with.
//
// Only rank 0 reads the variable; the other ranks follow the command (Cmd::mir_*), so its value need not be set on them.
// Built with -DPICO_PMAUDIT_V1 tokens_plan is 8aa2c0d's (the audit sent the whole prompt, so 1's device path never ran under it, and
// nothing compared the length or the table): tests/pmaudit_test.cpp's cases marked RED fail.
// Built with -DPICO_OLD_PMIRROR send_from is the rule of before (the whole prompt whenever copy drafting is on) and the test's
// cases that count the tokens sent fail. Built with -DPICO_PMIRROR_NAIVE the records are not read (the prompt goes from the end
// of what it shares with the session's history, whatever the slot's mirror holds) and the cases that compare the ranks' mirrors
// with the whole prompt's fail: the control that those cases can fail.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

// What a rank knows of one slot's mirror: positions [0, len) are the tokens of set `gen` (0: nothing known), where its ring still
// holds them; no write since that set reached position top or above.
struct Rec {
  uint64_t gen = 0;
  int32_t len = 0;
  int64_t top = 0;
};
// The most positions a step writes past the bound its command gives it (the bonus after its last row, with room to spare).
inline constexpr int64_t kStepSpill = 66;
// The top of a command's steps from position pos0 that stay below pos_end (cmd.cpp: min(limit, pos0 + max_new); a step of rows
// rows: pos0 + rows).
inline int64_t steps_top(int64_t pos0, int64_t pos_end) { return std::max(pos0, pos_end) + kStepSpill; }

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
    if (Rec* x = at(slot)) *x = Rec{gen, std::max(len, 0), std::max(len, 0)};
  }
  // Steps run in the slot from position pos0, writing below top (steps_top; unknown: as high as can be): the mirror is theirs
  // from pos0 on, and its ring may have given the slots of positions under top - cap to them.
  void stepped(int slot, int pos0, int64_t top = INT64_MAX) {
    if (slot >= 0 && slot < (int)r.size()) r[slot].len = std::min(r[slot].len, std::max(pos0, 0)), r[slot].top = std::max(r[slot].top, top);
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
  int cap = 0;  // the positions the slot's mirror holds (its ring's cap; Model::mirror_cap); 0: not known, no ring rule
};

// c lowered so that the tail [c, n) and the ring together hold the whole prompt's set's positions [max(0, n - cap), n): when the
// ring may no longer hold one of [max(0, n - cap), c) (a write since the set may have reached past it by cap: held.top - cap above
// it), c becomes max(0, n - cap) and the tail fills the ring itself.
inline int ring_from(const Ask& a, int c) {
#ifdef PICO_PMIRROR_NO_RING  // tests/pmirror_test.cpp's control: the rule of 186142b, no ring
  (void)a;
  return c;
#else
  if (a.cap <= 0) return c;
  const int need = std::max(0, a.n - a.cap);
  if (c <= need) return c;
  return a.held.top - a.cap > need ? need : c;
#endif
}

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
  c = ring_from(a, c);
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

// ---- one rank's kCmdTokens (cmd.cpp tokens_first, tokens_set, tokens_audit) ----------------------------------------------------
// What every rank does with the payload, from the command's fields and the ranks' answers (agreed: every rank's record agrees with
// mir_base; false when the command names none). The same on every rank, so the payloads that follow are the same collectives.
struct Plan {
  int from = 0;        // the payload is the prompt's positions [from, pos0 + n)
  bool tail = false;   // a tail onto a mirror that holds the rest: Model::set_tokens' mirror_whole (1's device path)
  bool audit = false;  // DSGB10_COPY_DELTA=2 on that tail: the whole prompt follows as a second payload and audit_tail runs
};
inline Plan tokens_plan(int pos0, uint64_t mir_base, int32_t mir_audit, bool agreed) {
  Plan p;
  p.from = pos0;
  if (!mir_base) return p;  // the tokens as ever: switch off, copy drafting off, or a prompt that goes whole
#ifdef PICO_PMAUDIT_V1
  if (!agreed || mir_audit) p.from = 0;  // 8aa2c0d: the audit sent the whole prompt and set it plainly
  p.tail = p.from > 0;
#else
  if (!agreed) p.from = 0;  // a rank's record differs: the whole prompt, set plainly
  p.tail = p.from > 0;
  p.audit = p.tail && mir_audit != 0;
#endif
  return p;
}

// FNV-1a, 64 bits, over n bytes (the audit's hashes of a mirror and of a table).
inline uint64_t fnv(const void* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

// A slot's copy mirror as a rank's device holds it (Model::mirror_state): its length, the tokens of its positions [first, first +
// tok.size()) (the prompt's last positions, at most the ring's cap of them), its table's words.
struct Mirror {
  bool on = false;  // the slot has a mirror (copy drafting on, a unit with a cap)
  int32_t len = 0, first = 0;
  std::vector<int32_t> tok;
  std::vector<uint32_t> tab;
};
struct Look {
  bool on = false;
  int32_t len = 0, n = 0, first = 0;  // n: the mirror's positions read, from first (the prompt's, at most the mirror's cap)
  uint64_t tok = 0, tab = 0;
  size_t words = 0;
};
inline Look look(const Mirror& m) {
  Look l;
  l.on = m.on, l.len = m.len, l.n = (int32_t)m.tok.size(), l.first = m.first, l.words = m.tab.size();
  l.tok = fnv(m.tok.data(), m.tok.size() * 4), l.tab = fnv(m.tab.data(), m.tab.size() * 4);
  return l;
}
// The audit of one rank: `tail` the state 1's device path left, `ref` the whole prompt's set from 0 (0's path) on the same device.
struct Audit {
  Look tail, ref;
  int at = 0;                  // the first position the tail's mirror is not the prompt's (tail.first + tail.n: none)
  int32_t held = 0, want = 0;  // what the mirror and the prompt hold there
  bool empty() const { return !tail.on || tail.n <= 0; }
  bool equal() const {
    return !empty() && ref.on && at == tail.first + tail.n && tail.len == ref.len && tail.n == ref.n && tail.first == ref.first &&
           tail.tok == ref.tok && tail.words == ref.words && tail.tab == ref.tab;
  }
};
// Dev: void set(int pos0, int n, const int32_t* t, bool whole) (Model::set_tokens); Mirror read(int n) (Model::mirror_state).
// Called right after the tail's own set; `whole` is the prompt's n positions (-1 at images), as 0 would have sent them.
template <class Dev>
Audit audit_tail(Dev& d, const int32_t* whole, int n) {
  Audit a;
  {
    const Mirror x = d.read(n);
    a.tail = look(x);
    a.at = x.first + first_diff(x.tok.data(), whole + x.first, a.tail.n);
    if (a.at < x.first + a.tail.n) a.held = x.tok[a.at - x.first], a.want = whole[a.at];
  }
  d.set(0, n, whole, false);  // the reference, and the state the request goes on with: the switch off's set
  a.ref = look(d.read(n));
  return a;
}
// The audit's line (pm_check.py and tests/pmirror_ab.py read it): "pmirror-audit: req Q rank R slot S: a tail from P: the mirror" then
// "'s first N positions equal ..." (N > 0), "... DIFFERS ..." or "... EMPTY ...".
// (Q: rank 0's request id, the one its "serve: req Q pmirror:" line names; the workers have it from the audit's payload.)
inline int audit_line(char* buf, size_t cap, uint64_t req, int rank, int slot, int pos0, const Audit& a) {
  const int k =
      std::snprintf(buf, cap, "pmirror-audit: req %llu rank %d slot %d: a tail from %d: the mirror", (unsigned long long)req, rank, slot, pos0);
  if (k < 0 || (size_t)k >= cap) return k;
  char* b = buf + k;
  const size_t c = cap - (size_t)k;
  if (a.empty())
    return k + std::snprintf(b, c, " holds no position to compare (EMPTY: copy drafting off or no mirror on this rank)");
  if (a.equal() && a.tail.first > 0)  // a ring past its cap: the positions it holds, from `first`
    return k + std::snprintf(b, c, "'s first %d positions equal the prompt's, from position %d (a ring of %d); length %d, mirror %016llx, "
                                   "table %016llx (%zu words): the same as the whole prompt's set from 0",
                             a.tail.n, a.tail.first, a.tail.n, a.tail.len, (unsigned long long)a.tail.tok, (unsigned long long)a.tail.tab,
                             a.tail.words);
  if (a.equal())
    return k + std::snprintf(b, c, "'s first %d positions equal the prompt's; length %d, mirror %016llx, table %016llx (%zu words): the "
                                   "same as the whole prompt's set from 0",
                             a.tail.n, a.tail.len, (unsigned long long)a.tail.tok, (unsigned long long)a.tail.tab, a.tail.words);
  if (a.at < a.tail.first + a.tail.n)
    return k + std::snprintf(b, c, " DIFFERS at position %d (it holds %d, the prompt %d); length %d / %d, table %016llx / %016llx (the "
                                   "tail's / the whole prompt's set)",
                             a.at, a.held, a.want, a.tail.len, a.ref.len, (unsigned long long)a.tail.tab, (unsigned long long)a.ref.tab);
  return k + std::snprintf(b, c, " DIFFERS from the whole prompt's set though its %d positions equal the prompt's: length %d / %d, "
                                 "mirror %016llx / %016llx, table %016llx / %016llx (%zu / %zu words) (the tail's / the whole prompt's)",
                           a.tail.n, a.tail.len, a.ref.len, (unsigned long long)a.tail.tok, (unsigned long long)a.ref.tok,
                           (unsigned long long)a.tail.tab, (unsigned long long)a.ref.tab, a.tail.words, a.ref.words);
}

}  // namespace pmirror

// What a request that waits for memory says, and when (host only: tests/wait_note_test.cpp). A request that waits is never ended for
// waiting and no wait has a limit: it says so in the log when the wait begins, again when its reason changes, every kEvery seconds while it
// lasts, and once when it goes on; the front-end's row says it too (fe::kWait).
// The record of one wait lives on the request (Request::wait): its kind, when it began, when it was last said, and the reason said.
// PICO_OLD_RULES (never defined by the engine) builds the rule without the repeats: a wait is said once, when it begins.
#pragma once
#include <cstdint>
#include <string>

#include "../common/frontend_protocol.h"

namespace waitnote {

constexpr double kEvery = 30;  // seconds between two lines of one wait

struct Rec {
  uint32_t kind = fe::kWaitNone;  // fe::WaitKind: none while the request does not wait
  double since = 0;               // when the wait began (the server's clock, seconds)
  double said = 0;                // when it was last said (0: not yet)
  std::string text;               // the reason as last said
  bool waits() const { return kind != fe::kWaitNone; }
};

// Whether a request that waits says its wait now: at its start (`last_said` 0), when the reason's text changed, and every kEvery seconds.
// `since` 0 is a request that does not wait: nothing to say.
inline bool say(double now, double since, double last_said, bool text_changed) {
  if (since <= 0) return false;
  if (last_said <= 0) return true;
#ifdef PICO_OLD_RULES
  (void)now, (void)text_changed;
  return false;
#else
  return text_changed || now - last_said >= kEvery;
#endif
}

// The words of a reason with each number masked ("have 395 of 1024 numbers" -> "have # of # numbers"): a count that moves while the
// wait lasts is not a new reason, so a busy pool's moving counts do not make a line every pass.
inline std::string words_of(const std::string& t) {
  std::string w;
  w.reserve(t.size());
  bool num = false;
  for (const char ch : t) {
    const bool digit = ch >= '0' && ch <= '9';
    if (digit || (num && (ch == '.' || ch == ','))) {
      if (!num) w += '#';
      num = true;
    } else {
      w += ch;
      num = false;
    }
  }
  return w;
}

// Whether two reasons are the same reason: the same words, whatever their numbers. PICO_OLD_RULES: the same text.
inline bool same_reason(const std::string& a, const std::string& b) {
#ifdef PICO_OLD_RULES
  return a == b;
#else
  return words_of(a) == words_of(b);
#endif
}

inline const char* kind_name(uint32_t kind) {
  switch (kind) {
    case fe::kWaitWindow: return "window";
    case fe::kWaitPool: return "pool";
    case fe::kWaitSlot: return "slot";
    case fe::kWaitParked: return "parked";
    default: return "nothing";
  }
}

// What a call of `note` did
enum class Said { Nothing, Began, Still };

// The wait of a request is seen again (each pass that finds it waiting): it begins when `r` held none, else the reason and the clock are
// weighed by say(). `Began`: the first line; `Still`: a line for a changed reason or the 30 s; `Nothing`: stay quiet. `r` is updated for
// whatever is said.
inline Said note(Rec& r, uint32_t kind, const std::string& text, double now) {
  if (!r.waits()) {
    r.kind = kind, r.since = now, r.said = now, r.text = text;
    return Said::Began;
  }
  const bool changed = kind != r.kind || !same_reason(text, r.text);
  if (!say(now, r.since, r.said, changed)) return Said::Nothing;
  r.kind = kind, r.said = now, r.text = text;
  return Said::Still;
}

// The wait is over: the seconds it lasted, and the record cleared. 0 and false when it held none.
inline bool end(Rec& r, double now, uint32_t* kind, double* seconds) {
  if (!r.waits()) return false;
  *kind = r.kind, *seconds = now - r.since;
  r = Rec();
  return true;
}

}  // namespace waitnote

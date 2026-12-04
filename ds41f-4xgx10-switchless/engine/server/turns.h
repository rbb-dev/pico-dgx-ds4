// The turns' line between runs: which waiting request leads the next run, how long a turn is, when a freed seat is worth a
// new run (no engine state; tested by tests/turns_test.cpp). A run's rows share one YaRN factor (the kernels rotate a step's
// rows by one table), so requests of different factors cannot decode together and take turns instead.
//
// The default rule (the turn rule, serve.cpp): the request longest without a token decodes first; a turn is a number of
// steps, the same for every entry, derived from one bound (the longest a request may go without a token while others
// decode) and the measured step time; a seat that frees is refilled when that pays. `--slice N` keeps the older rule
// (turns of N tokens, a request out of its prompt or paused at the front of the line, a turn's end at the back).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <tuple>
#include <utility>

namespace turns {

// Before a run: when a request of another factor than the last run's waits, the first such request leads the run, so
// the factors alternate. Without it a request paused part-way through its turn (with drafts, the last row of a batch
// whose others ended their turn pauses to go on alone), which goes back to the front of the line, leads every run at
// its factor, and a request of another factor runs only when every request of that factor ends its turn in the same
// run. Requests of the same factor keep their order; with one factor waiting, nothing moves.
template <class Line, class FacOf>
void lead_other_factor(Line& line, int last_fac, FacOf fac_of) {
  if (last_fac == 0) return;
  auto it = std::find_if(line.begin(), line.end(), [&](const auto& f) { return fac_of(f) != last_fac; });
  if (it == line.end() || it == line.begin()) return;
  auto f = std::move(*it);
  line.erase(it);
  line.push_front(std::move(f));
}

// ---- the turn rule ----

// A request's place in the line: the time its last token went out; on a tie the request that waited more recently first (its key is the
// negated time its last wait ended); then its request id. (Ties by id alone were unfair: a turn of steps gives a run's entries one
// last-token time, and the lowest ids took the spare seats every time.)
using GapKey = std::tuple<double, double, uint64_t>;

// What a request remembers of its waits: whether the last run before now took it (ran_last), and when its last wait ended (t_wait).
struct Wait {
  bool ran_last = false;
  double t_wait = 0;
};
// A run is formed with this request in it at `now`: if the run before did not take it, its wait ends now.
inline void formed(Wait& w, double now) {
  if (!w.ran_last) w.t_wait = now;
  w.ran_last = true;
}
// A run is formed without this request: it waits.
inline void left_out(Wait& w) { w.ran_last = false; }

// The line in the turn rule's order: the request longest without a token first. key_of(f) is a GapKey.
template <class Line, class KeyOf>
void order_by_gap(Line& line, KeyOf key_of) {
  std::stable_sort(line.begin(), line.end(), [&](const auto& a, const auto& b) { return key_of(a) < key_of(b); });
}

// f enters a line already in that order, behind every request that has gone longer without a token (equal keys: behind).
template <class Line, class Item, class KeyOf>
void insert_by_gap(Line& line, Item&& f, KeyOf key_of) {
  const GapKey k = key_of(f);
  auto it = std::upper_bound(line.begin(), line.end(), k, [&](const GapKey& v, const auto& x) { return v < key_of(x); });
  line.insert(it, std::forward<Item>(f));
}

// The groups the waiting requests make for the turns: per YaRN factor, the requests in sets of `cap` (a run's size).
// A run's rows share one factor, so each factor waiting is at least one group.
template <class Line, class FacOf>
int waiting_groups(const Line& waiting, size_t cap, FacOf fac_of) {
  if (cap == 0) return 0;
  std::map<int, size_t> n;
  for (const auto& f : waiting) ++n[fac_of(f)];
  int g = 0;
  for (const auto& kv : n) g += (int)((kv.second + cap - 1) / cap);
  return g;
}

// The length of a turn in ms. G the bound, groups the number of sets of requests waiting for a turn beside the one that runs
// (K - 1 in the design), c the cost of a turn change, age the time the request longest without a token has already waited.
// No group waiting: no turn (infinity). Else the longest the bound allows: G / groups - c, and cut so that the request longest
// without a token is back within G of its last token (G - age - c). Not below 0.
inline double turn_ms(double G, int groups, double c, double age) {
  if (groups <= 0 || G <= 0) return std::numeric_limits<double>::infinity();
  const double t = std::min(G / groups - c, G - age - c);
  return t > 0 ? t : 0;
}

// A turn in steps: the turn's ms over the step's ms, at least one step. ms infinite (no turn): 0 (no limit).
inline int turn_steps(double ms, double step_ms) {
  if (!std::isfinite(ms)) return 0;
  const int n = step_ms > 0 ? (int)(ms / step_ms) : 1;
  return n < 1 ? 1 : n;
}

// Tokens a second a run loses with `empty` of its seats empty (the bench's totals by sessions, an ESTIMATE read off
// 371 tok/s at 16 sessions, 354 at 12, 331 at 10, 303.5 at 8; beyond 8 empty seats the last slope goes on).
inline double seats_lost_tps(int empty) {
  static const double at[] = {0, 5, 9, 13, 17, 28, 40, 54, 68};
  if (empty <= 0) return 0;
  if (empty < 9) return at[empty];
  return at[8] + 14.0 * (empty - 8);
}

// Whether a run with `empty` seats empty and `left_ms` still to go is worth ending to take the waiting requests in: the tokens
// lost over the time left against what a run's start costs (c ms at the run's rate: `cost_tokens`, 21 at c = 50 ms).
inline bool refill_pays(int empty, double left_ms, double cost_tokens = 21.0) {
  return seats_lost_tps(empty) * left_ms / 1000.0 >= cost_tokens;
}

// A pause (the control word's pause bit) seen at a step: the entries go on through the step already queued, whose rows run
// in any case and whose tokens are the entry's own (the tokens of a step are kept), and stop after it. A step is queued
// behind the one just read when `queued_on`; with none queued the entry stops now.
inline bool stops_at_pause(bool queued_on) { return !queued_on; }

// A turn ends by the clock, checked after every step on rank 0: age (the request longest without a token has waited so far) + 3 L + F + m >= G,
// with L the longest step of the run so far (one step until the next check, two for the pause to land: the running step reads the word, the
// one queued is kept; a step's time is not known before it runs, so the longest seen is the forecast), F a run's measured first step (the
// waiter's first token) and m the rule's measured margin (Margin below). Ms; G 0: never.
inline bool clock_end_due(double age_ms, double G, double longest_step_ms, double first_step_ms, double margin_ms) {
  return G > 0 && age_ms + 3 * longest_step_ms + first_step_ms + margin_ms >= G;
}

// The rule's own margin: how far a waiter's measured gap (from its last token to its first token of the next run) exceeded the gap forecast
// when the turn was paused (age + 3 L + F), over the last 8 turns. Until 8 are measured the margin is one step.
struct Margin {
  double over[8] = {};
  int n = 0;  // turns measured so far
  void add(double forecast_ms, double measured_ms) { over[n++ % 8] = measured_ms - forecast_ms; }
  double get(double one_step_ms) const {
    if (n < 8) return one_step_ms;
    double m = 0;
    for (double x : over) m = x > m ? x : m;
    return m;
  }
};

// How an entry that stopped has its last token settled (spec_batch_loop): a step queued behind with the entry in it carries the
// entry's KV (Pend); else when its last token is not fed yet and a step will still be launched, that step feeds it (FedByNext); else
// the entry is finished at once, its history ending before its last token (a pause, a turn's end, or a run whose launches are over).
// `pause_like`: the entry ends by a pause or a turn's end.
enum class Settle { Pend, FedByNext, Finish };
inline Settle settle(bool queued_on, bool last_unfed, bool may_launch_more, bool pause_like) {
  if (queued_on) return Settle::Pend;
  if (last_unfed && !pause_like && may_launch_more) return Settle::FedByNext;
  return Settle::Finish;
}

// Before the next prompt of a burst is processed: whether a decode step must run first, because the request longest without a
// token would pass the bound waiting for the prompt (its time) and a run's first step (F). Ages and times in ms.
inline bool step_before_prompt(double oldest_age_ms, double prompt_ms, double first_step_ms, double G) {
  return G > 0 && oldest_age_ms + prompt_ms + first_step_ms > G;
}

}  // namespace turns

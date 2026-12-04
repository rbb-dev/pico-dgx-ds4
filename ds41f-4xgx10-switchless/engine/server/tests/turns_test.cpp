// turns.h against a model of serve.cpp's run(): the line of waiting requests, each run taking the first request's
// factor (the others set aside to the front, in their order), then turn-ended requests to the back and paused ones to
// the front. The ends follow what two factor-64 requests with drafts do: one ends its turn, the last one left pauses.
// Host only: no engine, no GPU.
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <set>
#include <vector>

#include <cmath>
#include <algorithm>
#include "../turns.h"

namespace {

struct R {
  int id, fac;
};

int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

// runs the line `runs` times; returns how many runs each request took part in
std::vector<int> simulate(std::deque<R> line, int runs, bool lead) {
  std::vector<int> ran(16, 0);
  int last_fac = 0;
  for (int r = 0; r < runs; ++r) {
    if (lead) turns::lead_other_factor(line, last_fac, [](const R& x) { return x.fac; });
    std::vector<R> fl, later;
    while (!line.empty()) {  // serve.cpp run(): a run takes the first one's factor; the others wait in line
      R f = line.front();
      line.pop_front();
      if (!fl.empty() && f.fac != fl[0].fac) {
        later.push_back(f);
        continue;
      }
      fl.push_back(f);
    }
    for (auto it = later.rbegin(); it != later.rend(); ++it) line.push_front(*it);
    last_fac = fl[0].fac;
    for (const R& f : fl) ++ran[f.id];
    // the ends: alone, a request ends its turn; two together, the first ends its turn and the last one left pauses
    std::vector<R> paused;
    for (size_t k = 0; k < fl.size(); ++k) {
      const bool pauses = fl.size() > 1 && k == 1;
      if (pauses) paused.push_back(fl[k]);
      else line.push_back(fl[k]);
    }
    for (auto it = paused.rbegin(); it != paused.rend(); ++it) line.push_front(*it);
  }
  return ran;
}

// ---- the turn rule: order, length, refill, a pause's queued step ----
// Build with -DTURNS_TEST_TODAY to run the burst and the queued-step models with today's placements and today's pause (serve.cpp
// with --slice N, cmd.cpp before this change): the lines marked RED below then FAIL, which is the fault they describe.
#ifdef TURNS_TEST_TODAY
constexpr bool kRule = false;
#else
constexpr bool kRule = true;
#endif

struct Q {
  int id;
  double t_tok;  // the time of its last token, s
  turns::Wait wt{};
};
// today's order (before the tie rule) knows no wait: ties by request id alone
turns::GapKey key_of(const Q& q) { return turns::GapKey{q.t_tok, kRule ? -q.wt.t_wait : 0.0, (uint64_t)q.id}; }

// 32 requests arrive one after another (a prompt of 0.1 s each, a first token at its end); every run takes the first `cap` of the
// line; of a run's requests all end but its last one, which pauses (the last one left pauses, to go on alone: kBatchSolo).
// Placements: today's (after its prompt to the front; paused to the front) or the turn rule's (by the time of the last token).
struct Replay {
  std::vector<std::vector<int>> runs;  // the ids of each run
};
Replay replay(bool rule, int nreq, int cap, int nruns) {
  std::deque<Q> line;
  for (int i = 0; i < nreq; ++i) {
    const Q q{i, 0.1 * (i + 1)};
    if (rule) turns::insert_by_gap(line, q, key_of);
    else line.push_front(q);
  }
  Replay r;
  for (int run = 0; run < nruns && !line.empty(); ++run) {
    if (rule) turns::order_by_gap(line, key_of);
    std::vector<Q> fl;
    while ((int)fl.size() < cap && !line.empty()) fl.push_back(line.front()), line.pop_front();
    std::vector<int> ids;
    for (const Q& q : fl) ids.push_back(q.id);
    r.runs.push_back(ids);
    const double t_end = 10.0 + 3.0 * (run + 1);
    Q paused = fl.back();
    paused.t_tok = t_end;
    if (rule) turns::insert_by_gap(line, paused, key_of);
    else line.push_front(paused);
  }
  return r;
}

// the loop's step accounting for kCmdSpecBatch (cmd.cpp spec_batch_loop): one entry emitting 3 tokens a step, a step queued ahead of the
// one being read. `turn` steps in the turn (0: none), a pause seen at the step `pause_at` (-1: none). Returns launched, read, kept tokens.
struct StepSim {
  int launched = 0, read = 0, tokens = 0, in_flight_at_end = 0;
};
StepSim step_sim(int turn, int pause_at, bool keep_queued) {
  StepSim s;
  bool paused = false;
  int q = 0;  // steps queued (running + behind)
  auto may_launch = [&] { return !paused && (turn <= 0 || s.launched < turn); };
  auto launch = [&] { ++q, ++s.launched; };
  launch();
  if (may_launch()) launch();
  for (int i = 0; q > 0 && i < 1000; ++i) {
    --q;
    ++s.read;
    s.tokens += 3;
    if (i == pause_at) paused = true;
    const bool turn_over = turn > 0 && s.launched >= turn;
    bool stop = false;
    if (paused || turn_over) {
      stop = keep_queued ? turns::stops_at_pause(q > 0) : true;
      if (!keep_queued && q > 0) q = 0;  // today: the step queued behind a pause runs for its KV, its tokens are dropped
    }
    if (stop) {
      s.in_flight_at_end = q;
      break;
    }
    if (q == 0 && may_launch()) launch();
    if (q == 1 && may_launch()) launch();
  }
  return s;
}

}  // namespace

int main() {
  // two 4M requests (factor 64) and one at factor 16; a paused factor-64 request goes back to the front of the line
  const std::deque<R> mixed = {{1, 64}, {2, 16}, {0, 64}};
  {
    const auto ran = simulate(mixed, 100, false);
    std::printf("     without the lead: factor 64 ran %d and %d runs, factor 16 ran %d of 100\n", ran[0], ran[1], ran[2]);
    check(ran[2] == 0, "without the lead the factor-16 request never runs (it starves)");
  }
  {
    const auto ran = simulate(mixed, 100, true);
    std::printf("     with the lead: factor 64 ran %d and %d runs, factor 16 ran %d of 100\n", ran[0], ran[1], ran[2]);
    check(ran[2] == 50, "with the lead the factor-16 request runs every second run");
    check(ran[0] == 50 && ran[1] == 50, "the two factor-64 requests still decode together in the other runs");
  }
  {
    // one factor only: nothing moves
    std::deque<R> line = {{0, 16}, {1, 16}, {2, 16}};
    turns::lead_other_factor(line, 16, [](const R& x) { return x.fac; });
    check(line[0].id == 0 && line[1].id == 1 && line[2].id == 2, "one factor waiting: the order is kept");
  }
  {
    // the first other-factor request leads; the rest keep their order
    std::deque<R> line = {{0, 64}, {1, 64}, {2, 16}, {3, 32}, {4, 16}};
    turns::lead_other_factor(line, 64, [](const R& x) { return x.fac; });
    check(line[0].id == 2 && line[1].id == 0 && line[2].id == 1 && line[3].id == 3 && line[4].id == 4,
          "the first request of another factor leads, the others keep their order");
  }
  {
    // the first run has no last factor; a line already led by another factor stays as it is
    std::deque<R> line = {{0, 64}, {1, 16}};
    turns::lead_other_factor(line, 0, [](const R& x) { return x.fac; });
    check(line[0].id == 0, "no run before: nothing moves");
    turns::lead_other_factor(line, 16, [](const R& x) { return x.fac; });
    check(line[0].id == 0, "already led by another factor: nothing moves");
  }
  {
    // three factors: each gets runs
    const auto ran = simulate({{0, 64}, {1, 64}, {2, 32}, {3, 16}}, 99, true);
    check(ran[2] > 0 && ran[3] > 0, "three factors: every factor gets runs");
  }
  // ---- test 1: the order (a burst of 32; runs of 16) ----
  {
    const Replay r = replay(kRule, 32, 16, 3);
    std::set<int> first(r.runs[0].begin(), r.runs[0].end());
    bool earliest = true;
    for (int i = 0; i < 16; ++i) earliest &= first.count(i) > 0;
    check(earliest, "RED: the first run holds the 16 earliest arrivals");  // today: ids 16..31, the latest
    std::vector<int> taken(32, 0);
    for (size_t k = 0; k < r.runs.size() && k < 2; ++k)
      for (int id : r.runs[k]) ++taken[id];
    int most = 0;
    for (int t : taken) most = std::max(most, t);
    bool starved = false;  // a request with no run in two runs while another had both
    for (int t : taken) starved |= t == 0 && most >= 2;
    check(!starved, "RED: no request waits two runs while another has two");  // today: id 15 waits, id 16 has both
    if (kRule) {
      check(r.runs[0].size() == 16 && r.runs[1].size() == 16, "the burst of 32 is two runs of 16");
      check(r.runs.size() == 3 && r.runs[2][0] == 15, "the request that paused (the last of run one) comes after the 16 that waited");
    }
  }
  {
    // ties go to the earlier arrival; a request just out of its prompt enters behind those longer without a token
    std::deque<Q> line = {{3, 1.0}, {1, 2.0}, {2, 2.0}, {7, 5.0}};
    turns::order_by_gap(line, key_of);
    check(line[0].id == 3 && line[1].id == 1 && line[2].id == 2 && line[3].id == 7, "the line is oldest last token first, ties by request id");
    std::deque<Q> l2 = {{3, 1.0}, {1, 2.0}, {7, 5.0}};
    turns::insert_by_gap(l2, Q{9, 4.0}, key_of);
    turns::insert_by_gap(l2, Q{0, 5.0}, key_of);
    turns::insert_by_gap(l2, Q{8, 5.0}, key_of);
    check(l2[0].id == 3 && l2[1].id == 1 && l2[2].id == 9 && l2[3].id == 0 && l2[4].id == 7 && l2[5].id == 8,
          "an arrival enters behind the requests longer without a token (equal times: by request id)");
    std::deque<Q> lone = {{5, 1.0}};
    turns::insert_by_gap(lone, Q{6, 2.0}, key_of);
    check(lone.size() == 2 && lone[0].id == 5, "a lone arrival leads nothing it should not");
  }
  // ---- test 2: the length of a turn, the groups and the refill ----
  {
    const double c = 50;
    check(turns::turn_steps(turns::turn_ms(2000, 1, c, 0), 143.2) == 13, "2 s bound, one group waiting, steps of 143.2 ms: 13 steps (1,950 ms)");
    check(turns::turn_steps(turns::turn_ms(1000, 1, c, 0), 143.2) == 6, "1 s bound: 6 steps");
    check(turns::turn_steps(turns::turn_ms(2000, 2, c, 0), 143.2) == 6, "2 s bound, two groups waiting: 6 steps (950 ms)");
    check(turns::turn_steps(turns::turn_ms(2000, 1, c, 1500), 143.2) == 3, "the request longest without a token has waited 1.5 s: 3 steps, not 13");
    check(turns::turn_steps(turns::turn_ms(2000, 1, c, 2500), 143.2) == 1, "past the bound already: one step at least");
    check(turns::turn_steps(turns::turn_ms(2000, 0, c, 0), 143.2) == 0, "nobody waits: no turn");
    check(turns::turn_steps(turns::turn_ms(0, 1, c, 0), 143.2) == 0, "bound 0: no turns");
    check(std::fabs(turns::turn_ms(2000, 1, c, 0) / (turns::turn_ms(2000, 1, c, 0) + c) - 0.975) < 1e-9, "a turn change costs c / (T + c) = 2.5 % at 2 s");
    const std::vector<R> w = {{0, 64}, {1, 64}, {2, 64}, {3, 16}};
    check(turns::waiting_groups(w, 16, [](const R& x) { return x.fac; }) == 2, "waiting groups: one a factor at least");
    check(turns::waiting_groups(w, 2, [](const R& x) { return x.fac; }) == 3, "waiting groups: three of factor 64 in sets of 2 are 2, plus factor 16");
    check(turns::waiting_groups(std::vector<R>{}, 16, [](const R& x) { return x.fac; }) == 0, "nobody waits: no group");
    check(!turns::refill_pays(1, 4000) && turns::refill_pays(1, 5000), "refill: one empty seat pays only when the run goes on 4.2 s or more");
    check(!turns::refill_pays(4, 1000) && turns::refill_pays(4, 1400), "refill: four empty seats pay from 1.2 s");
    check(!turns::refill_pays(8, 250) && turns::refill_pays(8, 400), "refill: eight empty seats pay from 0.3 s");
    check(!turns::refill_pays(0, 100000), "refill: no empty seat never pays");
    check(turns::step_before_prompt(1900, 100, 50, 2000) && !turns::step_before_prompt(1000, 100, 50, 2000), "a burst: a decode step runs first when the waiting request would pass the bound");
    check(!turns::step_before_prompt(5000, 100, 50, 0), "a burst, bound 0: never");
    check(!turns::clock_end_due(1400, 2000, 143, 75, 0) && turns::clock_end_due(1500, 2000, 143, 75, 0),
          "clock: the turn ends when age + 3 L + F + m reaches the bound (1,496 ms of age at L 143, F 75, m 0)");
    check(!turns::clock_end_due(1450, 2000, 143, 75, 0) && turns::clock_end_due(1450, 2000, 143, 75, 50),
          "clock: a margin of 50 ms ends the turn 50 ms earlier (RED: the rule had no margin; 14 and 46 ms over were measured)");
    check(!turns::clock_end_due(9999, 0, 143, 75, 0), "clock, bound 0: never");
    {
      turns::Margin m;
      check(m.get(120) == 120, "margin: one step (the run's longest) until 8 turns are measured");
      for (int i = 0; i < 7; ++i) m.add(1900, 1900 + (i == 3 ? 46 : 14));
      check(m.get(120) == 120, "margin: still one step after 7 turns");
      m.add(1900, 1890);  // 8th: under the forecast
      check(m.get(120) == 46, "margin: the largest overshoot of the last 8 turns (46 ms)");
      for (int i = 0; i < 8; ++i) m.add(1900, 1900 + 14);  // the 46 leaves the window
      check(m.get(120) == 14, "margin: a turn 9 turns back is forgotten (14 ms)");
      turns::Margin under;
      for (int i = 0; i < 8; ++i) under.add(1900, 1800);
      check(under.get(120) == 0, "margin: waiters always earlier than forecast: 0, never negative");
    }
  }
  // ---- test 1b: the tie rule (24 requests in three blocks A, B, C of 8; runs of 16; every run's requests tie on the last token) ----
  {
    std::vector<Q> all;
    for (int i = 0; i < 24; ++i) all.push_back(Q{i, 0.1 * (i / 8) + 0.01 * (i % 8)});  // A, B, C arrive one block after the other
    std::vector<int> runs(24, 0);
    std::deque<Q> line(all.begin(), all.end());
    for (int run = 0; run < 3; ++run) {
      turns::order_by_gap(line, key_of);
      const double now = 10.0 + run;
      std::vector<Q> fl;
      while (fl.size() < 16 && !line.empty()) fl.push_back(line.front()), line.pop_front();
      for (Q& q : line) turns::left_out(q.wt);
      for (Q& q : fl) turns::formed(q.wt, now), ++runs[q.id], q.t_tok = now + 0.5;  // one last-token time for the whole run
      for (const Q& q : fl) line.push_back(q);
    }
    int lo = 99, hi = 0;
    for (int r : runs) lo = std::min(lo, r), hi = std::max(hi, r);
    check(hi - lo <= 1, "RED: after three runs the runs received by any two requests differ by at most one");  // today: ids 0..7 have 3, ids 16..23 one
    if (kRule) check(runs[0] == 2 && runs[8] == 2 && runs[16] == 2, "three blocks of 8 run as AB, CA, BC: each block two runs");
  }
  // ---- test 3b: an entry that ends by its length in a run's last step is finished, not left for a step that never launches ----
  {
    const bool more = !kRule ? true : false;  // today's loop asked nothing about the launches still to come
    const turns::Settle w = turns::settle(false, true, more, false);
    check(w == turns::Settle::Finish, "RED: an entry that ends by length in the last step of a paused run or a finished turn is finished at once");  // today: FedByNext, never finished
    check(turns::settle(false, true, true, false) == turns::Settle::FedByNext, "a step still to launch feeds the last token of an entry that ended");
    check(turns::settle(true, true, true, false) == turns::Settle::Pend && turns::settle(true, true, false, false) == turns::Settle::Pend, "a step queued with the entry in it carries its KV");
    check(turns::settle(false, true, true, true) == turns::Settle::Finish && turns::settle(false, false, true, false) == turns::Settle::Finish, "a pause, or a last token already fed: finished");
  }
  // ---- test 3: a pause keeps the step already queued; a turn of steps leaves none in flight ----
  {
    const StepSim p = step_sim(0, 4, kRule);
    check(p.read == 6 && p.tokens == 18, "RED: a pause seen at step 4 with a step queued: that step's tokens are kept (6 steps read, 18 tokens)");  // today: 5 steps' tokens
    check(p.launched == 6 || !kRule, "a pause launches no step more");
    const StepSim t = step_sim(8, -1, true);
    check(t.launched == 8 && t.read == 8 && t.in_flight_at_end == 0, "a turn of 8 steps: 8 launched, 8 read, none in flight at its end");
    const StepSim t1 = step_sim(1, -1, true);
    check(t1.launched == 1 && t1.read == 1 && t1.tokens == 3, "a turn of 1 step (a burst's decode step): one step, nothing queued");
    const StepSim n = step_sim(0, -1, true);
    check(n.read == 1000, "no turn, no pause: the run goes on");
    check(!turns::stops_at_pause(true) && turns::stops_at_pause(false), "an entry stops after the queued step, or now with none queued");
  }
  std::printf("%s\n", fails ? "turns_test FAILED" : "turns_test passed");
  return fails ? 1 : 0;
}

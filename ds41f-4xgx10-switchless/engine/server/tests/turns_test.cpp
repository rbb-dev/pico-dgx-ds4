// turns.h against a model of serve.cpp's run(): the line of waiting requests, each run taking the first request's
// factor (the others set aside to the front, in their order), then turn-ended requests to the back and paused ones to
// the front. The ends follow what two factor-64 requests with drafts do: one ends its turn, the last one left pauses.
// simulate_mix: the same line with runs of every factor (DSGB10_YARN_MIX, the default) and the control (=0).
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

// serve.cpp run() as it forms runs now: with mix (DSGB10_YARN_MIX unset) a run takes the flights of every factor in line order
// (turns::same_run), no lead; without (DSGB10_YARN_MIX=0) the first one's factor only, with the lead (the factors take turns).
// The same ends as simulate(). Returns how many runs each request took part in; *mixed_runs: how many runs held two factors.
std::vector<int> simulate_mix(std::deque<R> line, int runs, bool mix, int* mixed_runs) {
  std::vector<int> ran(16, 0);
  int last_fac = 0;
  *mixed_runs = 0;
  for (int r = 0; r < runs; ++r) {
    if (!mix) turns::lead_other_factor(line, last_fac, [](const R& x) { return x.fac; });
    std::vector<R> fl, later;
    while (!line.empty()) {
      R f = line.front();
      line.pop_front();
      if (!fl.empty() && !turns::same_run(fl[0].fac, f.fac, mix)) {
        later.push_back(f);
        continue;
      }
      fl.push_back(f);
    }
    for (auto it = later.rbegin(); it != later.rend(); ++it) line.push_front(*it);
    last_fac = fl[0].fac;
    bool two = false;
    for (const R& f : fl) ++ran[f.id], two |= f.fac != fl[0].fac;
    *mixed_runs += two;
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
  // ---- test 4: a step takes every session of a run of 17 to 32; the per-step choice (groups) from the cost table ----
  {
    check(turns::run_cap(32, 32, 0) == 32, "RED: a run holds 32 entries when 32 lines are served and the engine takes 32 (the head's cap was 16)");
    check(turns::run_cap(24, 32, 0) == 24 && turns::run_cap(40, 32, 0) == 32, "a run holds the lines served, at most the entries the engine compiles; the rest take turns");
    check(turns::run_cap(32, 32, 16) == 16 && turns::run_cap(8, 32, 16) == 8, "DSGB10_SESS_MAX=16 keeps the entry limit of before (the comparison arm)");
    check(turns::run_cap(32, 16, 0) == 16, "an engine compiled for 16 entries holds 16");
    // the choice: everyone, or two groups of half
    for (int n = 1; n <= 24; ++n)
      check(turns::step_groups(n, 64) == 1, "every entry of up to 24 decoders takes every step at the 64-row limit (halves of 12 are inside the table's error)");
    check(turns::step_groups(32, 64) == 2, "32 decoders at the 64-row limit: two groups of 16 (0.4253 against 0.4112 tokens a ms, +3.4 %)");
    check(turns::step_groups(31, 64) == 1, "31 decoders at 64 rows: halves are inside the table's error");
    for (int n = 17; n <= 32; ++n)
      check(turns::step_groups(n, 96) == 1 && turns::step_groups(n, 80) == 1, "with the 80- and 96-row bodies every entry takes every step, at every count to 32");
    check(turns::step_groups(32, 32) == 1 && turns::step_groups(32, 16) == 1, "a limit under 64 rows never splits (no table)");
    check(turns::step_groups(16, 64) == 1 && turns::step_groups(3, 64) == 1, "runs of 16 entries or fewer are never split: the step of today");
    {  // the control: a wrong table picks the wrong side (the check above is not satisfied by any table)
      const turns::StepTable wrong = {4, {{12, 0.60}, {16, 0.60}, {24, 0.43}, {32, 0.41}}};
      check(turns::step_groups(24, 64, wrong) == 2 && turns::step_groups(24, 64) == 1,
            "control: a table that makes 12 and 16 sessions fast picks two groups at 24, where the true table keeps every entry: the wrong table picks the wrong side");
      const turns::StepTable flat = {4, {{12, 0.42}, {16, 0.42}, {24, 0.42}, {32, 0.42}}};
      check(turns::step_groups(32, 64, flat) == 1, "control: a flat table (no gain from halves) keeps every entry in every step");
      check(turns::step_groups(28, 64, turns::step_table(64), 0.0) == 2 && turns::step_groups(28, 64) == 1,
            "control: with no margin 28 decoders would split (halves 0.7 % faster); the table's own error of 3 % keeps every entry in every step");
    }
    check(std::fabs(turns::step_table(64).rate(16) - 0.4253) < 1e-9 && turns::step_table(64).rate(20) > 0.4253 &&
              turns::step_table(64).rate(40) == turns::step_table(64).rate(32),
          "the table: its points, a line between them, the ends held");
    // the groups' schedule: step j takes group j % 2; an entry that rests keeps its rows; an entry that ended its tokens joins the next step
    {
      const int n = 32, groups = 2;
      std::vector<int> nx(n, -1), ons(n, 0);  // the step whose result each entry's next rows come from; the steps it took part in
      std::vector<char> live(n, 1), ending(n, 0);
      int cur = -1;
      bool kept = true;
      for (int j = 0; j < 12; ++j) {
        const bool given = j == 0;
        cur = turns::next_group(cur, groups, [&](int g) {
          for (int k = 0; k < n; ++k)
            if (live[k] && turns::group_of(k, groups) == g) return true;
          return false;
        });
        for (int k = 0; k < n; ++k) {
          const int before = nx[k];
          const bool on = turns::in_step(k, groups, cur, live[k], given);
          if (on) nx[k] = j, ++ons[k];
          kept = kept && (on || nx[k] == before);  // an entry that rests keeps the rows its last step chose
        }
      }
      bool counts = true;
      for (int k = 0; k < n; ++k) counts = counts && ons[k] == (k % 2 == 0 ? 6 : 7);
      check(counts, "groups of two over 12 steps: the given first step takes every entry, then group 0 is in 5 steps and group 1 in 6");
      check(kept, "an entry that rests keeps its rows: nothing of its is written in a step it is not in");
      int worst_gap = 0;
      for (int k = 0; k < n; ++k) worst_gap = std::max(worst_gap, 11 - nx[k]);
      check(worst_gap <= 1, "groups of two: no entry goes more than two steps without rows (its last step is one of the last two)");
    }
    {
      const int n = 8, groups = 2;
      std::vector<char> live(n, 1);
      check(turns::in_step(2, groups, 0, true, false) && !turns::in_step(3, groups, 0, true, false) && turns::in_step(3, groups, 1, true, false),
            "a step takes the entries of its group (entry k is in group k % 2)");
      check(turns::in_step(3, groups, 0, true, true), "the run's first step is given: every live entry is in it");
      check(!turns::in_step(2, groups, 0, false, false), "an entry that is not live is in no step");
      // an entry of the other group that stopped joins only while the step's rows fit the limit (64): 16 own entries of 4 rows fill it
      check(!turns::joiner_fits(64, 4, 64) && turns::joiner_fits(60, 4, 64) && turns::joiner_fits(48, 4, 64),
            "RED: a joiner past the row limit is refused (it would be cut off the layout): 64 rows in, 4 more do not fit; 60 in, 4 do");
      check(turns::joiner_fits(51, 3, 64) && !turns::joiner_fits(62, 3, 64), "a joiner of 3 rows: fits to 61 rows in");
      for (int k = 0; k < n; ++k) live[k] = turns::group_of(k, groups) == 1;
      check(turns::next_group(1, groups, [&](int g) { for (int k = 0; k < n; ++k) if (live[k] && turns::group_of(k, groups) == g) return true; return false; }) == 1,
            "a group with no live entry is skipped: the other group's step comes again");
      check(turns::next_group(0, 2, [](int) { return false; }) == -1, "no live entry in any group: no step");
      check(turns::next_group(5, 1, [](int g) { return g == 0; }) == 0, "one group: always that group");
    }
  }
  // ---- test 5: the loop's end with two groups: a pause (or the turn's last step) read in one group's step, none of the other's queued ----
  {
    const int n = 32, groups = 2;
    enum Why { kDefaultStop, kPaused, kTurnOver, kStoppedAsItDid };
    std::vector<char> live(n, 1), ending(n, 0), pend(n, 0);
    std::vector<int> why(n, kDefaultStop), fed(n, 0), H(n, 0), F(n, 0);
    for (int k = 0; k < n; ++k) F[k] = 100 + k, H[k] = F[k] + 1;  // every entry ran the given step: its last token is not fed
    ending[4] = 1, why[4] = kStoppedAsItDid;  // an entry of group A that stopped in the step just read, waiting for A's next step
    for (int k = 0; k < n; ++k) {  // the loop ends: every live entry is settled
      const turns::AtEnd how = turns::settle_at_end(live[k], ending[k], pend[k]);
      if (how == turns::AtEnd::Keep) continue;
      if (how == turns::AtEnd::Rests) why[k] = kPaused;
      fed[k] = turns::kv_end_unfed(H[k], F[k]) - 100;  // finish(): the history's KV ends here
      live[k] = 0;
    }
    bool all_ended = true, none_default = true, rest_paused = true, before_last = true;
    for (int k = 0; k < n; ++k) {
      all_ended = all_ended && !live[k];
      none_default = none_default && why[k] != kDefaultStop;
      if (turns::group_of(k, groups) == 1) rest_paused = rest_paused && why[k] == kPaused;
      before_last = before_last && turns::kv_end_unfed(H[k], F[k]) == F[k] + 1;
    }
    check(all_ended, "RED: a run of two groups that stops launching with nothing queued: every live entry has an end (none stays live)");
    check(none_default, "RED: none keeps the default end (a stop with nothing fed)");
    check(rest_paused && before_last, "RED: a resting entry is paused, its history ending before its last token (F + 1)");
    check(why[4] == kStoppedAsItDid && turns::settle_at_end(true, true, false) == turns::AtEnd::Ended, "an entry that stopped and waits is finished as it stopped");
    check(turns::settle_at_end(true, false, true) == turns::AtEnd::Keep && turns::settle_at_end(false, false, false) == turns::AtEnd::Keep,
          "an entry a queued step still carries, or one already finished, is left alone");
    check(turns::kv_end_unfed(10, 12) == 11 && turns::kv_end_unfed(13, 12) == 13, "the history ends before the last token: H + 1 when H <= F, else F + 1");
  }
  {
    // serve.cpp's loop around an arrival while others decode: burst_step_due (BurstStep::due) forces one decode step, else io_.pop takes
    // the arrival (arrival_taken). A step brings the age of the decoders it ran down to `after` ms (0: all ran; the turns: the group that
    // did not run). Returns the forced steps before the arrival is taken, or -1 when it is not taken in 10,000 passes (it waits until the
    // last decoder ends: night 12-09 A4 and A6, requests 2 and 3 after the ~1M lead).
    auto steps_before_taken = [](double age, double prompt_ms, double first_ms, double G, double step_ms, double after) {
      turns::BurstStep b;
      for (int k = 0; k < 10000; ++k) {
        if (!b.due(age, prompt_ms, first_ms, G)) {
          b.arrival_taken();
          return k;
        }
        b.step_ran();
        age = after > 0 ? after : step_ms;
      }
      return -1;
    };
    // the A4 / A6 start: the ~1M lead read whole in an idle engine (98,208 ms) leaves the estimate at 0.7 * 100 + 0.3 * 98,208
    const double est = 0.7 * 100 + 0.3 * 98208.1;
    check(steps_before_taken(40, est, 75, 2000, 40, 0) == 1,
          "RED: an arrival beside a decoder after a 1M prompt read whole is taken after one step (was: never while the lead decodes)");
    check(steps_before_taken(40, 100, 75, 100, 40, 0) == 1,
          "RED: --wait-bound-ms 100 (the estimate's start 100 + 75 passes it): an arrival is taken after one step (was: never)");
    check(steps_before_taken(1900, 100, 50, 2000, 120, 1200) == 1,
          "the turns keep an older group waiting (1,200 ms after the step): the arrival is still taken after one step");
    check(steps_before_taken(1000, 100, 50, 2000, 40, 0) == 0, "a decoder well inside the bound: the arrival is taken at once, no step");
    check(steps_before_taken(1900, 100, 50, 2000, 40, 0) == 1, "a decoder near the bound: one step first, then the arrival (the rule as designed)");
    check(steps_before_taken(5000, est, 75, 0, 40, 0) == 0, "bound 0: never a step");
    turns::BurstStep b;
    b.step_ran();
    b.arrival_taken();
    check(b.due(1900, 100, 50, 2000), "the next arrival of a burst gets its own step");
  }
  {  // night 12-09 A6: req 1's first token at t=0 (its whole read), its re-read in pieces after the crossing ends at t=1135.7 s
    check(turns::reader_t_tok(true, 0.001, 1135.7) == 1135.7, "red (PICO_RESUME_TTOK_V1: 0.001): a resume's last token is the one its read just sent");
    check(turns::reader_t_tok(false, 50.0, 50.2) == 50.0, "a first read: its first token, as before");
    check(turns::reader_t_tok(false, 0, 50.2) == 50.2, "no first token yet: the time it enters");
    // both resume paths (pieces, whole through go()): last token before the crossing at 100 s, the read's token at 476 s
    double tt = 100, gm = 900;
    turns::reader_token(tt, gm, true, 0.001, 476);
    check(tt == 476 && gm == 376000, "red (PICO_RESUME_TTOK_V1: t_tok 0.001): a resume's read: its silence in gap_max (376 s), its last token the read's");
    check(1e3 * (476.05 - tt) < 100, "red: its first decode step's gap starts at the read's token (50 ms, not the read's silence)");
    double t1 = 0, g1 = 0;
    turns::reader_token(t1, g1, false, 50.0, 50.2);
    check(t1 == 50.0 && g1 == 0, "a first read: its first token, no gap");
  }
  // ---- runs of mixed YaRN factors (DSGB10_YARN_MIX) ----
  {
    check(turns::yarn_mix_from(nullptr) && turns::yarn_mix_from("1") && turns::yarn_mix_from(""), "YARN_MIX: on unless set to 0");
    check(!turns::yarn_mix_from("0"), "YARN_MIX=0: the control, one factor a run");
    check(turns::same_run(16, 64, true) && turns::same_run(64, 32, true), "mix: a request of any factor joins the run");
    check(!turns::same_run(16, 64, false) && turns::same_run(64, 64, false), "control: only the first request's factor joins");
    // the line of the starvation test above: two factor-64 requests and one of factor 16
    int mr = 0;
    const auto ran = simulate_mix(mixed, 100, true, &mr);
    std::printf("     mix: factor 64 ran %d and %d runs, factor 16 ran %d of 100; %d runs held two factors\n", ran[0], ran[1], ran[2], mr);
    check(ran[0] == 100 && ran[1] == 100 && ran[2] == 100, "mix: every request decodes in every run (no turns between factors)");
    check(mr == 100, "mix: every run holds both factors");
    const auto ctl = simulate_mix(mixed, 100, false, &mr);
    check(ctl[2] == 50 && ctl[0] == 50 && ctl[1] == 50, "control (YARN_MIX=0): the factors take turns, as with the lead above");
    check(mr == 0, "control: no run holds two factors");
    const auto three = simulate_mix({{0, 64}, {1, 64}, {2, 32}, {3, 16}}, 99, true, &mr);
    check(three[0] == 99 && three[1] == 99 && three[2] == 99 && three[3] == 99, "mix, three factors: all four requests in every run");
    const std::vector<R> w = {{0, 64}, {1, 64}, {2, 64}, {3, 16}};
    const auto fac = [](const R& x) { return x.fac; };
    check(turns::waiting_groups(w, 16, fac, true) == 1, "mix: four waiters of two factors in sets of 16 are one group");
    check(turns::waiting_groups(w, 2, fac, true) == 2, "mix: four waiters in sets of 2 are two groups");
    check(turns::waiting_groups(w, 16, fac, false) == 2, "control: one group a factor at least");
  }
  std::printf("%s\n", fails ? "turns_test FAILED" : "turns_test passed");
  return fails ? 1 : 0;
}

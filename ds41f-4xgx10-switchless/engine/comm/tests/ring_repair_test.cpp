// comm/ring_repair.h on the host: four ranks simulated tick by tick (10 ms), each with
//  - a GPU that follows the ring's flow control (docs/ring.md): it posts s once every peer's s - 1 has arrived and it
//    has consumed s - 2, writes s + 1's send buffer as soon as it has rung s (the pipelined kernels' worst case), and
//    consumes a collective only when the next post needs it (the latest it may); a consumed contribution is checked
//    against what its sender wrote for that sequence number;
//  - a proxy that takes doorbells while the machine runs and posts one RDMA write (data and flag) to every peer;
//  - RC queue pairs: bootstrap PSNs drawn at random (ring.cpp open_link), a post spanning 1-4096 MTU packets (its PSNs
//    advance by that many), in-order delivery, cumulative and duplicate ACKs, go-back-N resends every 67 ms, the error
//    after 7 resends without progress, flushes in ERR, packets dropped in RESET/INIT/ERR; the NIC reads the send buffer
//    when it transmits (a resend reads it again);
//  - links that go down per rank (both rails: one port). A down sender sends nothing; a packet for a down port waits
//    in the switch and arrives 0.9 s after that port is back, the latest the fabric bound of ring_repair.h allows
//    (quiet period 1 s);
//  - the repair ring: in-order messages to the next rank over the same links (they wait while a link is down).
// The model's simplifications: one queue pair per peer (no rails), a post's packets travel as one, a duplicate write
// is acknowledged and not executed.
// Harm, what a mutant must cause to count as caught: wrong bytes consumed, a hang (no finish, or a death), or a packet
// of an older epoch reaching a re-armed queue pair (whether its PSN then matches is chance; the count of those
// accepted is reported).
// Holds, each over 100 seeds (bootstrap PSNs, post sizes):
//  S1 rank 2's port down 15 s mid-traffic: one epoch, every collective consumed with the right bytes, no rank dies, no
//     flag goes backwards, no older packet reaches a re-armed queue pair
//  S1b the same at rank 3, which acts last on every pass
//  S2 S1, and the port drops again for 2 s while the first epoch resends: two epochs, clean
//  S3 a port down 100 s: a rank dies "not back after 90 s" at 90 s out of service, nothing corrupt before
//  S4 a peer that never answers: rank 2's proxy hangs, rank 3's queue pair to rank 0 fails: STOP never comes back;
//     the first rank out of service (rank 3) dies "not back after 90 s" at 90 s
//  S5 one queue pair fails (rank 1 -> 2), ranks stop at different last posts, rank 3 hears every pass 0.3 s late:
//     clean; and (a check of the implementation against the rule, not of the rule) every rank resends to each peer q
//     exactly its posts from last[q] to its own last, in order, and nothing new is posted before every resend completed
// Mutants, each must cause harm in S1, S1b, S2 or S5 on some seed: the design's first rule (always resend P - 1 and P),
// resend only P, resend P - 2 .. P (guard off), no quiet period, no RUN pass, and a ring whose RTS keeps the send PSN
// it had. A per-epoch PSN that never changes is not a mutant: the PSN protects nothing here (see ring_repair.h).
// Also: parse_whole (the settings' parser).
// Command: ring_repair_test [-v] (exit 0 = all hold and every mutant caught)
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "comm/ring_repair.h"

namespace {

using namespace comm;
using namespace comm::repair;

constexpr int R = kRanks;
constexpr double kTick = 0.01;  // s
constexpr int kRto = 7;         // ticks: ack timeout 14 is 67 ms
constexpr int kRetry = 7;
constexpr double kQuiet = 1.0;  // s
constexpr int kHold = 90;       // ticks a packet for a port that was down waits after the port is back
constexpr int kSeeds = 100;
bool verbose = false;

uint64_t value(int r, uint64_t s) { return (uint64_t)(r + 1) * 1000003ull + s * 7919ull; }
bool behind(uint32_t a, uint32_t b) { return ((b - a) & 0xffffffu) - 1 < 0x7fffffu; }  // a before b, mod 2^24
uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

enum QS { kReset, kInit, kRtr, kRts, kErr };

struct Wr {
  uint32_t psn, npk;
  uint64_t seq;
  bool signaled, replay, sent = false;
};

struct Qp {  // rank r's queue pair to peer q: requester towards q, responder for q
  QS st = kRts;
  uint32_t sq_next = 0, e_psn = 0;
  uint32_t tag = 0;  // the epoch it was armed in (the model's bookkeeping, not the protocol's)
  std::deque<Wr> wrs;
  int timer = -1, tries = 0;
};

struct Pkt {
  int from, to;
  bool ack;
  uint32_t psn, npk, tag;
  uint64_t seq, data;
  int release = -1;  // waited in the switch for a down port: the tick it leaves
};

struct Cqe {
  bool ok, replay;
};

struct Scenario {
  const char* name;
  uint64_t seed = 1;
  int n = 1000;                           // collectives
  int port = 2;                           // the rank whose port goes down
  std::vector<std::pair<int, int>> down;  // that port: {first tick, ticks}
  int again_ticks = 0;                    // down again for this long when a rank first resends in epoch 1
  int freeze_rank = -1, freeze_at = 0;    // that proxy stops at that tick
  int fail_at = -1, fail_r = 0, fail_q = 0;  // queue pair (fail_r -> fail_q) errors at that tick
  int max_ticks = 30000;
  int hop_delay[R] = {1, 1, 1, 1};  // repair ring: ticks from rank r to r + 1
  bool keep_sq_psn = false;         // a broken ring: RTS keeps the send PSN it had (the model's mutant)
  Rules rules{};
};

struct Result {
  bool done = false;
  int died = -1, died_at = 0, left_at = -1;
  std::string why;
  int corrupt = 0, backwards = 0, reach = 0, stale = 0, order = 0, wrong_set = 0;
  uint32_t epochs = 0;
  std::string first_bad;
};

struct Sim;

struct Rank : Hooks {
  Sim* S = nullptr;
  int r = 0;
  Machine m;
  // GPU
  uint64_t rung = 0, consumed = 0, written = 0;
  uint64_t sbuf[3]{}, recv[3][R]{}, flag[3][R]{}, bell[3]{};
  // proxy
  uint64_t next_post = 1;
  Qp qp[R];
  std::vector<Cqe> cq;
  bool dead = false, frozen = false;
  uint64_t frozen_last = 0;  // last post at the latest STOP
  int left_at = -1;          // tick this rank last left service
  std::vector<std::pair<int, uint64_t>> replays;  // (peer, seq) in the latest epoch, in post order
  int replays_done_at = -1, first_new_post_at = -1;
  uint32_t kept_sq[R]{};

  void send(const Msg& msg) override;
  void stop_qps() override;
  bool ports_up() override;
  bool arm_qps(uint32_t psn) override;
  bool go_qps(uint32_t psn) override;
  int replay(int q, uint64_t seq, uint32_t nbytes, uint32_t op) override;
  void die(const char* why) override;
  void log(const char* what) override;
};

struct Sim {
  Scenario sc;
  Rank rk[R];
  int t = 0;
  bool up2 = true;
  std::vector<Pkt> net;                    // in flight or waiting in the switch
  std::deque<std::pair<int, Msg>> hop[R];  // repair ring: rank r -> r + 1, (deliver at tick, message)
  Result res;
  bool again_done = false;
  uint64_t last_seen[R][R]{};  // what each rank's latest ARM carried

  bool link(int r) const { return r != sc.port || up2; }
  // packets of post seq from rank r: 1-4096 MTU packets, the same for a resend
  uint32_t npk(int r, uint64_t seq) const { return 1 + (uint32_t)(mix(sc.seed * 977 + r * 131071 + seq) % 4096); }

  explicit Sim(const Scenario& s) : sc(s) {
    for (int r = 0; r < R; r++) {
      rk[r].S = this, rk[r].r = r;
      rk[r].m.init(r, 90.0, kQuiet, s.rules);
    }
    for (int r = 0; r < R; r++)
      for (int q = 0; q < R; q++) {
        const uint32_t p = (uint32_t)(mix(sc.seed * 7 + r * 4 + q) & 0xffffff);  // r's send to q starts where q expects
        rk[r].qp[q].sq_next = p;
        rk[q].qp[r].e_psn = p;
      }
  }

  void fail(const char* what, int r, uint64_t s, uint64_t got, uint64_t want) {
    char b[200];
    snprintf(b, sizeof b, "%s at rank %d seq %lu (got %lu want %lu) t=%d", what, r, (unsigned long)s, (unsigned long)got,
             (unsigned long)want, t);
    if (res.first_bad.empty()) res.first_bad = b;
  }

  void deliver(const Pkt& p) {
    Rank& to = rk[p.to];
    Qp& rq = to.qp[p.from];  // responder side for data, requester side for ACKs
    if (p.ack) {
      if (rq.st != kRts || rq.wrs.empty()) return;
      if (behind(p.psn, rq.wrs.front().psn) || !behind(p.psn, rq.sq_next)) return;  // outside the outstanding window
      while (!rq.wrs.empty() && !behind(p.psn, (rq.wrs.front().psn + rq.wrs.front().npk - 1) & 0xffffff)) {
        if (rq.wrs.front().signaled) to.cq.push_back({true, rq.wrs.front().replay});
        rq.wrs.pop_front();
      }
      rq.tries = 0, rq.timer = rq.wrs.empty() ? -1 : t;
      return;
    }
    if (rq.st != kRtr && rq.st != kRts) return;  // dropped
    if (p.tag < rq.tag) {
      res.reach++;
      fail("packet of an older epoch reached a re-armed queue pair", p.to, p.seq, p.tag, rq.tag);
    }
    if (p.psn == rq.e_psn) {
      if (p.tag != rq.tag) res.stale++;
      const int sl = (int)(p.seq % 3);
      if (p.seq < to.flag[sl][p.from]) {
        res.backwards++;
        fail("flag backwards", p.to, p.seq, p.seq, to.flag[sl][p.from]);
      }
      to.recv[sl][p.from] = p.data;
      to.flag[sl][p.from] = p.seq;
      rq.e_psn = (rq.e_psn + p.npk) & 0xffffff;
    } else if (!behind(p.psn, rq.e_psn)) {
      return;  // ahead of what is expected: dropped (the requester resends from its oldest)
    }
    net.push_back({p.to, p.from, true, (rq.e_psn - 1) & 0xffffff, 1, 0, 0, 0});  // ACK, also for a duplicate
  }

  void transmit(Rank& a, int q) {
    Qp& x = a.qp[q];
    if (x.st != kRts || x.wrs.empty()) return;
    if (x.timer >= 0 && t - x.timer >= kRto) {
      if (++x.tries > kRetry) {  // RETRY_EXC_ERR on the oldest, the rest flushed
        x.st = kErr;
        for (size_t i = 0; i < x.wrs.size(); i++) a.cq.push_back({false, x.wrs[i].replay});
        x.wrs.clear(), x.timer = -1;
        return;
      }
      for (Wr& w : x.wrs) w.sent = false;  // go back N
      x.timer = t;
    }
    for (Wr& w : x.wrs)
      if (!w.sent) {
        w.sent = true;
        if (link(a.r)) net.push_back({a.r, q, false, w.psn, w.npk, x.tag, w.seq, a.sbuf[w.seq % 3]});
        if (x.timer < 0) x.timer = t;
      }
  }

  void gpu(Rank& g) {
    const uint64_t N = sc.n;
    auto arrived = [&](uint64_t s) {
      for (int k = 0; k < R; k++)
        if (k != g.r && g.flag[s % 3][k] != s) return false;
      return true;
    };
    auto consume = [&](uint64_t c) {
      for (int k = 0; k < R; k++)
        if (k != g.r && g.recv[c % 3][k] != value(k, c)) {
          res.corrupt++;
          fail("wrong bytes consumed", g.r, c, g.recv[c % 3][k], value(k, c));
        }
      g.consumed = c;
    };
    for (int guard = 0; guard < 4; guard++) {
      const uint64_t s = g.rung + 1;
      if (s <= N && g.written < s) {
        g.sbuf[s % 3] = value(g.r, s);
        g.written = s;
      }
      // s - 2 is consumed only once s can be posted otherwise: the latest the rule allows
      if (s <= N && (s == 1 || arrived(s - 1)) && g.consumed + 2 < s) consume(g.consumed + 1);
      if (s <= N && (s == 1 || arrived(s - 1)) && g.consumed + 2 >= s) {
        g.bell[s % 3] = s;
        g.rung = s;
        continue;
      }
      if (s > N && g.consumed < N && arrived(g.consumed + 1)) {
        consume(g.consumed + 1);
        continue;
      }
      break;
    }
  }

  void proxy(Rank& a) {
    if (a.dead || a.frozen) return;
    const double now = t * kTick;
    const bool was = a.m.running();
    std::vector<Cqe> cq;
    cq.swap(a.cq);
    for (const Cqe& c : cq) {
      if (c.ok && c.replay) {
        a.m.on_replay_done(1, now, a);
        if (a.m.replays_pending() == 0) a.replays_done_at = t;
      }
      if (!c.ok) a.m.on_error(now, a);
      if (a.dead) return;
    }
    if (was && !a.m.running()) a.left_at = t;
    a.m.tick(now, a);
    if (a.dead) return;
    while (a.m.running() && a.bell[a.next_post % 3] == a.next_post) {
      const uint64_t s = a.next_post++;
      a.m.record_post(s, 1, 0, a);
      if (s > a.frozen_last && a.m.epoch() > 0 && a.first_new_post_at < 0) a.first_new_post_at = t;
      for (int q = 0; q < R; q++)
        if (q != a.r) {
          Qp& x = a.qp[q];
          if (x.st == kErr) {
            a.cq.push_back({false, false});  // flushed at once
          } else {
            const uint32_t n = npk(a.r, s);
            x.wrs.push_back({x.sq_next, n, s, false, false});
            x.sq_next = (x.sq_next + n) & 0xffffff;
          }
        }
    }
  }

  void ring_io() {
    for (int r = 0; r < R; r++) {
      auto& h = hop[r];
      const int to = (r + 1) % R;
      while (!h.empty() && h.front().first <= t && link(r) && link(to)) {
        Msg m = h.front().second;
        h.pop_front();
        Rank& b = rk[to];
        if (b.dead) continue;
        if (b.frozen) {
          h.push_front({t + 1, m});  // never read
          break;
        }
        const bool was = b.m.running();
        b.m.on_msg(m, t * kTick, b);
        if (was && !b.m.running()) b.left_at = t;
      }
    }
  }

  Result run() {
    for (t = 0; t < sc.max_ticks; t++) {
      for (auto [at, len] : sc.down) {
        if (t == at) up2 = false;
        if (t == at + len) up2 = true;
      }
      if (sc.again_ticks && !again_done) {
        for (Rank& a : rk)
          if (a.m.epoch() == 1 && a.m.state() == Machine::kReplaying && a.m.replays_pending() > 0) {
            again_done = true, up2 = false;
            sc.down.push_back({t, sc.again_ticks});
            break;
          }
      }
      if (sc.freeze_rank >= 0 && t == sc.freeze_at) rk[sc.freeze_rank].frozen = true;
      if (t == sc.fail_at) {
        Qp& x = rk[sc.fail_r].qp[sc.fail_q];
        x.st = kErr;
        rk[sc.fail_r].cq.push_back({false, false});
        x.wrs.clear();
      }
      std::vector<Pkt> now;
      now.swap(net);
      for (Pkt& p : now) {
        if (!link(p.to)) {
          p.release = -2;  // waits in the switch while the port it goes to is down
          net.push_back(p);
        } else if (p.release == -2) {
          p.release = t + kHold;  // the port is back: it leaves within the fabric bound
          net.push_back(p);
        } else if (p.release > t) {
          net.push_back(p);
        } else {
          deliver(p);
        }
      }
      for (Rank& a : rk)
        for (int q = 0; q < R; q++)
          if (q != a.r && !a.dead) transmit(a, q);
      for (Rank& a : rk) gpu(a);
      ring_io();
      for (Rank& a : rk) proxy(a);
      if (res.died >= 0) return finish();
      bool all = true;
      for (Rank& a : rk) all = all && a.consumed == (uint64_t)sc.n && a.m.running();
      if (all) {
        res.done = true;
        return finish();
      }
    }
    return finish();
  }

  Result finish() {
    for (Rank& a : rk) res.epochs = a.m.epoch() > res.epochs ? a.m.epoch() : res.epochs;
    int last_done = -1;
    for (Rank& a : rk) last_done = a.replays_done_at > last_done ? a.replays_done_at : last_done;
    for (Rank& a : rk) {
      if (a.first_new_post_at >= 0 && last_done >= 0 && a.first_new_post_at < last_done) res.order++;
      if (!res.epochs) continue;
      std::vector<std::pair<int, uint64_t>> want;
      for (int q = 0; q < R; q++) {
        if (q == a.r) continue;
        const uint64_t lq = last_seen[a.r][q];
        for (uint64_t s = lq > 0 ? lq : 1; s <= a.frozen_last; s++) want.push_back({q, s});
      }
      if (want != a.replays && res.done) res.wrong_set++;
    }
    return res;
  }
};

void Rank::send(const Msg& msg) {
  if (msg.type == kMsgArm && msg.epoch == m.epoch() && m.state() == Machine::kArmed)
    for (int q = 0; q < R; q++) S->last_seen[r][q] = msg.last[q];
  S->hop[r].push_back({S->t + S->sc.hop_delay[r], msg});
}
void Rank::stop_qps() {
  frozen_last = m.last_posted();
  replays.clear(), replays_done_at = -1, first_new_post_at = -1;
  for (int q = 0; q < R; q++) {
    if (q == r) continue;
    qp[q].st = kErr;
    qp[q].wrs.clear(), qp[q].timer = -1;
  }
  cq.clear();  // the flushes, drained
}
bool Rank::ports_up() { return S->link(r); }
bool Rank::arm_qps(uint32_t psn) {
  if (!S->link(r)) return false;
  for (int q = 0; q < R; q++) {
    if (q == r) continue;
    Qp& x = qp[q];
    kept_sq[q] = x.sq_next;
    x = Qp{};
    x.st = kRtr, x.e_psn = psn, x.tag = m.epoch();
  }
  cq.clear();
  return true;
}
bool Rank::go_qps(uint32_t psn) {
  if (!S->link(r)) return false;
  for (int q = 0; q < R; q++)
    if (q != r) qp[q].st = kRts, qp[q].sq_next = S->sc.keep_sq_psn ? kept_sq[q] : psn, qp[q].tries = 0, qp[q].timer = -1;
  return true;
}
int Rank::replay(int q, uint64_t seq, uint32_t, uint32_t) {
  Qp& x = qp[q];
  const uint32_t n = S->npk(r, seq);
  x.wrs.push_back({x.sq_next, n, seq, true, true});
  x.sq_next = (x.sq_next + n) & 0xffffff;
  replays.push_back({q, seq});
  return 1;
}
void Rank::die(const char* why) {
  dead = true;
  if (S->res.died < 0) S->res.died = r, S->res.died_at = S->t, S->res.left_at = left_at, S->res.why = why;
}
void Rank::log(const char* what) {
  if (verbose) printf("  t=%5d rank %d: %s\n", S->t, r, what);
}

int checks = 0, fails = 0;
void check(bool ok, const char* what) {
  ++checks;
  if (!ok) fails++, printf("FAIL: %s\n", what);
}
std::string describe(const Result& r) {
  char b[400];
  snprintf(b, sizeof b, "done %d died %d '%s' corrupt %d backwards %d reach %d accepted %d order %d set %d epochs %u; %s",
           r.done, r.died, r.why.c_str(), r.corrupt, r.backwards, r.reach, r.stale, r.order, r.wrong_set, r.epochs,
           r.first_bad.c_str());
  return b;
}

bool harmless(const Result& r) { return r.done && r.died < 0 && !r.corrupt && !r.backwards && !r.reach && !r.stale; }
std::string harm(const Result& r) {
  if (r.corrupt) return "wrong bytes consumed";
  if (r.reach) return r.stale ? "an older epoch's packet accepted" : "an older epoch's packet reached a re-armed queue pair";
  if (r.died >= 0) return "hang: died: " + r.why;
  if (!r.done) return "hang: did not finish";
  return "flag backwards";
}

Scenario s1(Rules rules = {}) {
  Scenario s;
  s.name = "S1 port down 15 s";
  s.down = {{100, 1500}};
  s.rules = rules;
  return s;
}
// the same at rank 3, which acts last on every pass
Scenario s1b(Rules rules = {}) {
  Scenario s = s1(rules);
  s.name = "S1b rank 3's port down 15 s";
  s.port = 3;
  return s;
}
Scenario s2(Rules rules = {}) {
  Scenario s = s1(rules);
  s.name = "S2 down again while resending";
  s.again_ticks = 200;
  return s;
}
Scenario s3() {
  Scenario s;
  s.name = "S3 port down 100 s";
  s.down = {{100, 10000}};
  s.max_ticks = 20000;
  return s;
}
Scenario s4() {
  Scenario s;
  s.name = "S4 rank 2 never answers";
  s.freeze_rank = 2, s.freeze_at = 90;
  s.fail_at = 100, s.fail_r = 3, s.fail_q = 0;
  s.max_ticks = 20000;
  return s;
}
// the error comes from one queue pair while the others run on, so the ranks stop at different last posts; the repair
// ring's hop from rank 2 to rank 3 takes 0.3 s (a TCP resend), so rank 3 acts on each pass last and late
Scenario s5(Rules rules = {}) {
  Scenario s;
  s.name = "S5 one queue pair fails";
  s.fail_at = 100, s.fail_r = 1, s.fail_q = 2;
  s.hop_delay[2] = 30;
  s.rules = rules;
  return s;
}

// the mutants
bool range_design(uint64_t mine, uint64_t, uint64_t& from, uint64_t& to) {
  from = mine > 1 ? mine - 1 : 1, to = mine;
  return true;
}
bool range_last_only(uint64_t mine, uint64_t, uint64_t& from, uint64_t& to) {
  from = mine ? mine : 1, to = mine;
  return true;
}
bool range_three(uint64_t mine, uint64_t, uint64_t& from, uint64_t& to) {
  from = mine > 2 ? mine - 2 : 1, to = mine;
  return true;
}

void parse_checks() {
  check(parse_whole("1", 0, 1) == 1 && parse_whole("0", 0, 1) == 0, "parse: 0 and 1");
  check(parse_whole("true", 0, 1) == -1 && parse_whole("yes", 0, 1) == -1 && parse_whole("2", 0, 1) == -1, "parse: not 0/1 refused");
  check(parse_whole("90", 1, 3600) == 90 && parse_whole("3600", 1, 3600) == 3600, "parse: seconds");
  check(parse_whole("90s", 1, 3600) == -1 && parse_whole(" 90", 1, 3600) == -1 && parse_whole("+90", 1, 3600) == -1 &&
            parse_whole("-1", 1, 3600) == -1 && parse_whole("0", 1, 3600) == -1 && parse_whole("3601", 1, 3600) == -1 &&
            parse_whole("99999999999999999999", 1, 3600) == -1 && parse_whole("", 1, 3600) == -1 &&
            parse_whole(nullptr, 1, 3600) == -1,
        "parse: suffix, sign, space, range, overflow, empty refused");
}

}  // namespace

int main(int argc, char** argv) {
  verbose = argc > 1 && !strcmp(argv[1], "-v");
  parse_checks();

  // the scenarios that must stay clean, over every seed
  struct Clean {
    Scenario (*make)(Rules);
    uint32_t epochs;
  };
  const Clean cleans[] = {{s1, 1}, {s1b, 1}, {s2, 2}, {s5, 1}};
  for (const Clean& c : cleans) {
    int bad = 0, reach = 0;
    std::string first;
    for (uint64_t seed = 1; seed <= kSeeds; seed++) {
      Scenario sc = c.make(Rules{});
      sc.seed = seed;
      const Result r = Sim(sc).run();
      reach += r.reach;
      const bool ok = harmless(r) && r.epochs == c.epochs && !r.order && !r.wrong_set;
      if (!ok && first.empty()) first = "seed " + std::to_string(seed) + ": " + describe(r);
      bad += !ok;
    }
    printf("%s: %d of %d seeds clean (epochs %u, older packets reaching a re-armed queue pair: %d)\n", c.make(Rules{}).name,
           kSeeds - bad, kSeeds, c.epochs, reach);
    check(!bad, (std::string(c.make(Rules{}).name) + ": " + first).c_str());
  }
  {
    const Result r = Sim(s3()).run();
    const int out = r.died_at - r.left_at;
    check(r.died >= 0 && r.why.find("not back after 90 s") != std::string::npos && out >= 9000 && out <= 9002 &&
              !r.corrupt && !r.reach,
          ("S3: " + describe(r)).c_str());
    printf("S3 port down 100 s: rank %d died %.2f s after leaving service: %s\n", r.died, out * kTick, r.why.c_str());
  }
  {
    const Result r = Sim(s4()).run();
    const int out = r.died_at - r.left_at;
    check(r.died >= 0 && r.why.find("not back after 90 s") != std::string::npos && out >= 9000 && out <= 9002 && !r.corrupt,
          ("S4: " + describe(r)).c_str());
    printf("S4 rank 2 never answers: rank %d died %.2f s after leaving service: %s\n", r.died, out * kTick, r.why.c_str());
  }

  // every mutant must cause harm on some seed of S1, S2 or S5
  struct Mut {
    const char* name;
    Rules rules;
    bool keep_sq_psn;
  };
  Rules m1, m2, m3, m4, m5;
  m1.range = range_design;
  m2.range = range_last_only;
  m3.range = range_three, m3.guard = false;
  m4.quiet = false;
  m5.run_pass = false;
  const Mut muts[] = {{"always resend P - 1 and P (the design's first rule)", m1, false},
                      {"resend only P", m2, false},
                      {"resend P - 2 .. P (guard off)", m3, false},
                      {"no quiet period", m4, false},
                      {"no RUN pass", m5, false},
                      {"RTS keeps the old send PSN", Rules{}, true}};
  for (const Mut& mu : muts) {
    std::string caught;
    for (Scenario (*make)(Rules) : {s1, s1b, s2, s5}) {
      int hits = 0, accepted = 0;
      std::string how;
      for (uint64_t seed = 1; seed <= kSeeds; seed++) {
        Scenario sc = make(mu.rules);
        sc.seed = seed;
        sc.keep_sq_psn = mu.keep_sq_psn;
        const Result r = Sim(sc).run();
        accepted += r.stale > 0;
        if (harmless(r)) continue;
        if (!hits++) how = harm(r) + (r.first_bad.empty() ? "" : " [" + r.first_bad + "]");
      }
      if (hits) {
        char b[600];
        snprintf(b, sizeof b, "%s on %d of %d seeds: %s%s", make(Rules{}).name, hits, kSeeds, how.c_str(),
                 accepted ? (" (accepted on " + std::to_string(accepted) + " seeds)").c_str() : "");
        printf("mutant '%s' caught by %s\n", mu.name, b);
        caught = b;
      }
    }
    check(!caught.empty(), (std::string("mutant '") + mu.name + "' caused no harm").c_str());
  }
  printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}

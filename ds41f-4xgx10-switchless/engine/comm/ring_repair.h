// Ring repair (DSGB10_RING_REPAIR=1, direct mode): when a queue pair fails (IBV_WC_RETRY_EXC_ERR, or a flush), the
// four proxies rebuild every queue pair in place and resend what may not have landed, instead of stopping the engine.
// This file is the rule alone, without verbs or sockets: the ring (comm/ring.cpp) drives it with real queue pairs and a
// second socket ring, comm/tests/ring_repair_test.cpp with a simulated fabric.
//
// Rank 0 coordinates. Each message goes to the next rank; a rank acts on a pass, then passes it on, and the pass ends
// when it is back at rank 0, which then starts the next one. An error at another rank travels to rank 0 as NEED.
//   STOP  every proxy stops taking doorbells, moves its queue pairs to ERR (incoming packets are dropped, nothing is
//         sent) and adds its last posted sequence number to the message. Once this pass is back at rank 0, no proxy
//         sends anything until GO, and nothing new is posted until RUN.
//   ARM   every proxy waits until its ports have been up (ACTIVE, the fleet's GID present) for quiet_s seconds in a
//         row, counted from when ARM reached it, then RESET -> INIT -> RTR with rq_psn = psn_for(epoch). Queue pair
//         numbers, keys and addresses are unchanged, so nothing is exchanged.
//   GO    every proxy waits for its ports, moves to RTS with sq_psn = psn_for(epoch), resends to each peer q its own
//         posts s with s >= last[q] (replay_range), and passes GO on once those resends have completed.
//   RUN   every proxy takes doorbells again.
// Why exactly those resends: a rank posts s only after every rank's s - 1 has arrived (docs/ring.md, flow control), so
// peer q having posted last[q] proves that our posts up to last[q] - 1 are in q's memory, and our own last post P
// proves last[q] >= P - 1: at most P - 1 and P are resent. Their bytes are still in the send buffer: the GPU rewrites
// slot (P - 1) % 3 for P + 2 only after ringing P + 1, which needs every peer's P, so every last[q] >= P and P - 1 is
// resent to nobody; slot P % 3 is rewritten for P + 3 only after every peer's P + 1 has arrived, so every last[q] = P + 1
// and P goes to nobody either. Both arguments need the posts frozen from STOP to RUN: a rank that
// resumed early could post P + 1 and let a slower rank's GPU rewrite a slot that rank then resends.
// What keeps an older epoch's packets out of a re-armed queue pair is that wait, not the PSN: bootstrap PSNs are
// random and a PSN advances once per MTU packet, so a stale packet can carry any PSN. When ARM reaches a rank every
// sender stopped before (STOP had passed them all), and the rank's queue pairs have been in ERR since, dropping what
// arrives; packets meant for a port that was down may wait in the switch until it is up. So after quiet_s of the
// rank's ports up, every packet sent before STOP has arrived and been dropped, PROVIDED no packet stays in the fabric
// longer than quiet_s while the port it goes to is up. That bound is the fabric's (switch buffers, PFC pauses), not
// this code's: it is assumed, not measured.
// A second error during the repair starts the next epoch from STOP. Past repair_s seconds out of service, die. A rank
// that never hears STOP has no limit here: its step stops at the engine's step watchdog (--step-timeout).
#pragma once
#include <cstdint>
#include <cstdio>

#include "comm/ring_config.h"

namespace comm::repair {

constexpr int kRingSlots = 3;  // ring.h kSlots: the argument above needs at least 3 buffer sets
static_assert(kRingSlots >= 3, "a resend of P - 1 and P needs their two slots untouched while P + 1 is posted");

enum MsgType : uint32_t { kMsgNeed = 1, kMsgStop = 2, kMsgArm = 3, kMsgGo = 4, kMsgRun = 5 };

// One message on the repair ring, fixed size. last[r]: rank r's last posted sequence number, filled in by STOP.
struct Msg {
  uint32_t type = 0, epoch = 0;
  uint64_t last[kRanks]{};
};
static_assert(sizeof(Msg) == 40, "the repair ring's frame");

inline const char* msg_name(uint32_t t) {
  switch (t) {
    case kMsgNeed: return "NEED";
    case kMsgStop: return "STOP";
    case kMsgArm: return "ARM";
    case kMsgGo: return "GO";
    case kMsgRun: return "RUN";
  }
  return "?";
}

// The packet sequence number both ends of every queue pair start from in an epoch (24 bits): any value both ends
// agree on works. It does not keep an older epoch's packets out (see the quiet period above).
constexpr uint32_t psn_for(uint32_t epoch) {
  return (0x400000u + (epoch & 1u) * 0x800000u + (((epoch >> 1) * 0x10000u) & 0x3fffffu)) & 0xffffffu;
}

// Which of our own posts go to peer q again: [from, to] (empty when from > to), given our last post `mine` and q's
// last post. False when the two violate the flow-control rule (q more than one behind or ahead): nothing can be
// resent safely then.
inline bool replay_range(uint64_t mine, uint64_t last_q, uint64_t& from, uint64_t& to) {
  if (last_q + 1 < mine || last_q > mine + 1) return false;
  from = last_q > 0 ? last_q : 1;
  to = mine;
  return true;
}

// A setting's value: a whole decimal number in [lo, hi], digits only (no sign, space or unit); -1 otherwise.
inline long parse_whole(const char* s, long lo, long hi) {
  if (!s || !*s) return -1;
  long v = 0;
  for (const char* c = s; *c; c++) {
    if (*c < '0' || *c > '9' || v > hi) return -1;
    v = v * 10 + (*c - '0');
  }
  return v >= lo && v <= hi ? v : -1;
}

// What the machine needs done. The ring implements it with verbs and sockets; the tests with a simulated fabric.
struct Hooks {
  virtual ~Hooks() = default;
  virtual void send(const Msg& m) = 0;    // to the next rank, in order
  virtual void stop_qps() = 0;            // every queue pair to ERR, completion queues drained
  virtual bool ports_up() = 0;             // every port ACTIVE with the fleet's GID
  virtual bool arm_qps(uint32_t psn) = 0;  // RESET -> INIT -> RTR(rq_psn); false: a port or its GID is gone again
  virtual bool go_qps(uint32_t psn) = 0;   // RTR -> RTS(sq_psn); false: a port is not back yet
  // resend post seq (nbytes, op) to peer rank q; returns the number of completions that will report it
  virtual int replay(int q, uint64_t seq, uint32_t nbytes, uint32_t op) = 0;
  virtual void die(const char* why) = 0;  // the ring stops the engine; the tests record it
  virtual void log(const char* what) = 0;
};

// The rules the machine applies; the tests swap them for broken ones to show the tests catch them.
struct Rules {
  uint32_t (*psn)(uint32_t epoch) = psn_for;
  bool (*range)(uint64_t mine, uint64_t last_q, uint64_t& from, uint64_t& to) = replay_range;
  bool run_pass = true;  // false: a rank resumes as soon as its own resends completed (no RUN pass)
  bool quiet = true;     // false: ARM re-arms as soon as the ports are up (no quiet period)
  bool guard = true;     // false: posts older than P - 1 may be resent (from a third kept record)
};

class Machine {
 public:
  enum State : int { kRun, kNeedSent, kStopped, kArming, kArmed, kGoing, kReplaying, kReplayed, kDead };

  void init(int rank, double repair_s, double quiet_s, Rules rules = {}) {
    rank_ = rank, repair_s_ = repair_s, quiet_s_ = quiet_s, rules_ = rules;
  }
  State state() const { return st_; }
  uint32_t epoch() const { return epoch_; }
  bool running() const { return st_ == kRun; }  // the proxy takes doorbells only then
  uint64_t last_posted() const { return last_post_; }
  int replays_pending() const { return pending_; }

  // Every post the proxy makes for the GPU, in order, before its first work request.
  void record_post(uint64_t seq, uint32_t nbytes, uint32_t op, Hooks& h) {
    if (seq != last_post_ + 1) return fail(h, "post %lu after %lu", (unsigned long)seq, (unsigned long)last_post_);
    hist_[seq % 3] = {seq, nbytes, op};
    last_post_ = seq;
  }

  // A completion error that a repair can mend (RETRY_EXC_ERR, WR_FLUSH_ERR). Errors while the queue pairs are being
  // stopped or re-armed are the flushes of that and are not reported here.
  void on_error(double now, Hooks& h) {
    if (st_ != kRun && st_ != kReplaying && st_ != kReplayed) return;
    leave_run(now);
    if (rank_ == 0) return begin_epoch(h);
    st_ = kNeedSent;
    Msg m;
    m.type = kMsgNeed, m.epoch = epoch_;
    say(h, "queue pair error in epoch %u: NEED sent", epoch_);
    h.send(m);
  }

  // n resends reported complete (successfully).
  void on_replay_done(int n, double now, Hooks& h) {
    pending_ -= n;
    if (st_ == kReplaying) advance(now, h);
  }

  void on_msg(const Msg& m, double now, Hooks& h) {
    if (st_ == kDead) return;
    if (rank_ == 0) return at_coordinator(m, now, h);
    const bool cur = m.epoch == epoch_;
    switch (m.type) {
      case kMsgNeed:
        return h.send(m);
      case kMsgStop:
        if (m.epoch > epoch_) {
          leave_run(now);
          epoch_ = m.epoch;
          stop(h);
          Msg f = m;
          f.last[rank_] = last_post_;
          return h.send(f);
        }
        break;
      case kMsgArm:
        if (cur && st_ == kStopped) {
          take_last(m);
          arming();
          return advance(now, h);
        }
        break;
      case kMsgGo:
        if (cur && st_ == kArmed) {
          st_ = kGoing;
          return advance(now, h);
        }
        break;
      case kMsgRun:
        if (cur && st_ == kReplayed) {
          resume(h);
          return h.send(m);
        }
        break;
    }
    h.send(m);  // another epoch's, or this rank failed in this one: pass it on without acting
  }

  // Time passes: retry what waits for the ports, and die past repair_s out of service.
  void tick(double now, Hooks& h) {
    if (st_ == kRun || st_ == kDead) return;
    if (now - since_ > repair_s_) return fail(h, "the ring is not back after %.0f s (epoch %u, state %d)", repair_s_, epoch_, (int)st_);
    advance(now, h);
  }

 private:
  struct Post {
    uint64_t seq = 0;
    uint32_t nbytes = 0, op = 0;
  };

  template <class... A>
  void say(Hooks& h, const char* fmt, A... a) {
    char b[256];
    std::snprintf(b, sizeof b, fmt, a...);
    h.log(b);
  }
  template <class... A>
  void fail(Hooks& h, const char* fmt, A... a) {
    char b[256];
    std::snprintf(b, sizeof b, fmt, a...);
    st_ = kDead;
    h.die(b);
  }

  void leave_run(double now) {
    if (st_ == kRun) since_ = now;
  }
  void arming() {
    st_ = kArming;
    up_since_ = -1, polled_ = -1e30;
  }
  void take_last(const Msg& m) {
    for (int r = 0; r < kRanks; r++) last_[r] = m.last[r];
  }
  void stop(Hooks& h) {
    h.stop_qps();
    pending_ = 0;
    st_ = kStopped;
  }
  void resume(Hooks& h) {
    st_ = kRun;
    say(h, "epoch %u: posting again after %lu", epoch_, (unsigned long)last_post_);
  }
  Msg lap(uint32_t type) const {
    Msg m;
    m.type = type, m.epoch = epoch_;
    for (int r = 0; r < kRanks; r++) m.last[r] = last_[r];
    return m;
  }

  void begin_epoch(Hooks& h) {
    epoch_++;
    stop(h);
    for (int r = 0; r < kRanks; r++) last_[r] = 0;
    last_[0] = last_post_;
    say(h, "epoch %u: STOP", epoch_);
    h.send(lap(kMsgStop));
  }

  void at_coordinator(const Msg& m, double now, Hooks& h) {
    if (m.type == kMsgNeed) {
      if (m.epoch == epoch_) {
        leave_run(now);
        say(h, "NEED in epoch %u", m.epoch);
        begin_epoch(h);
      }
      return;  // an older epoch's: the epoch in progress resets every queue pair anyway
    }
    if (m.epoch != epoch_) return;  // a pass of an abandoned epoch
    if (m.type == kMsgStop && st_ == kStopped) {
      take_last(m);
      arming();
      advance(now, h);
    } else if (m.type == kMsgArm && st_ == kArmed) {
      st_ = kGoing;
      advance(now, h);
    } else if (m.type == kMsgGo && st_ == kReplayed) {
      resume(h);
      h.send(lap(kMsgRun));
    } else if (m.type == kMsgRun) {
      say(h, "epoch %u: the ring is back", epoch_);
    }
  }

  // The pass this rank is in, as far as it can go now; at its end the pass goes on (rank 0: the next pass starts).
  void advance(double now, Hooks& h) {
    if (st_ == kArming) {
      if (now - polled_ >= kPortPollS) {  // the ports are asked at most every 10 ms
        polled_ = now;
        if (!h.ports_up()) up_since_ = -1;
        else if (up_since_ < 0) up_since_ = now;
      }
      if (up_since_ < 0 || (rules_.quiet && now - up_since_ < quiet_s_)) return;
      if (!h.arm_qps(rules_.psn(epoch_))) {
        up_since_ = -1;
        return;
      }
      st_ = kArmed;
      return h.send(lap(kMsgArm));
    }
    if (st_ == kGoing) {
      if (!h.go_qps(rules_.psn(epoch_))) return;
      st_ = kReplaying;
      pending_ = 0;
      if (last_[rank_] != last_post_) return fail(h, "STOP carried %lu as this rank's last post, it is %lu", (unsigned long)last_[rank_], (unsigned long)last_post_);
      for (int q = 0; q < kRanks; q++) {
        if (q == rank_) continue;
        uint64_t from = 0, to = 0;
        if (!rules_.range(last_post_, last_[q], from, to))
          return fail(h, "rank %d last posted %lu and this rank %lu: outside the flow-control rule, nothing can be resent", q,
                      (unsigned long)last_[q], (unsigned long)last_post_);
        for (uint64_t s = from; s <= to; s++) {
          const Post& p = hist_[s % 3];
          if (p.seq != s || (rules_.guard && last_post_ - s > 1))
            return fail(h, "post %lu to resend to rank %d is not one of the last two (%lu)", (unsigned long)s, q, (unsigned long)last_post_);
          pending_ += h.replay(q, s, p.nbytes, p.op);
        }
      }
    }
    if (st_ == kReplaying && pending_ <= 0) {
      if (rules_.run_pass) st_ = kReplayed;
      else resume(h);
      h.send(lap(kMsgGo));
    }
  }

  static constexpr double kPortPollS = 0.01;
  int rank_ = 0;
  double repair_s_ = 90, quiet_s_ = 1;
  double up_since_ = -1, polled_ = -1e30;  // ARM: since when the ports have been seen up without a break
  Rules rules_{};
  State st_ = kRun;
  uint32_t epoch_ = 0;
  double since_ = 0;
  Post hist_[3]{};  // the last three posts: two may be resent (the third only by Rules::guard = false)
  uint64_t last_post_ = 0;
  uint64_t last_[kRanks]{};
  int pending_ = 0;
};

}  // namespace comm::repair

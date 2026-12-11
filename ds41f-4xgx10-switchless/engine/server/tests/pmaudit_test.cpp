// server/pmirror.h's audit, DSGB10_COPY_DELTA=2 (host only, no GPU): what every rank does with a kCmdTokens (tokens_plan), the
// audit of the state the tail's path left against the whole prompt's set from 0 (audit_tail) and its line (audit_line).
//
// Four ranks, each with a copy unit run on the host as copy.cu runs it (Index::set_tokens: the copy, then its three kernels' work
// with copy.h's set_plan range; a decode run's rows through copy.h's append_step), are driven by one conversation's commands the
// way cmd.cpp's follow and serve.cpp drive the devices: the ranks' answers, the payload from the plan's first position, the set,
// then the audit when the plan says so. A unit can carry a fault of the tail's path (a mutant of what Model::set_tokens' mirror_whole
// does on the device) or a mirror changed below the tail with its record left alone.
//
// Built with -DPICO_PMAUDIT_V1 (8aa2c0d: the audit sent the whole prompt and, before setting it, compared the mirror below the
// tail's first position only) the cases marked RED fail: the audit setting never sent a tail, so a fault of the tail's path, of
// the length or of the table went unseen. Exit 0 when every case passes.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "model/copy.h"
#include "server/pmirror.h"

using namespace model::copy;

namespace {

int g_bad = 0, g_n = 0;
void check(bool ok, const char* what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what);
}

uint64_t g_rng = 0x5DEECE66Dull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
// text with repeats (so grams recur and the table's slots are contested), from a small alphabet
std::vector<int32_t> text(int n) {
  std::vector<int32_t> s;
  while ((int)s.size() < n) {
    if (s.size() > 64 && rnd() % 3 == 0) {
      const int from = rnd() % (s.size() - 32), len = 8 + rnd() % 24;
      for (int i = 0; i < len && (int)s.size() < n; ++i) s.push_back(s[from + i]);
    } else {
      s.push_back((int32_t)(rnd() % 300));
    }
  }
  return s;
}

enum Fault { kNone = 0, kNoClear = 1, kLenShort = 2, kTailLate = 3 };

// One rank's copy unit, run on the host as copy.cu runs it on the device. `fault` breaks the tail's path only (a set with whole).
struct Dev {
  std::vector<int32_t> tok;
  std::vector<uint32_t> tab;
  Unit u{};
  Fault fault = kNone;
  Dev(int cap, int tab_log2) : tok(std::max(cap, 1), 0), tab((size_t)1 << tab_log2, 0) {
    u.tok = tok.data(), u.tab = tab.data(), u.mask = (uint32_t)tab.size() - 1, u.cap = cap, u.len = 0;
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  // Index::set_tokens: the set's last p.copy tokens into the ring's slots from position p.at, then k_set_prep (the length, the ring's
  // base, a rewrite below the old length), k_set_clear, k_set_index
  void set(int pos0, int n, const int32_t* t, bool whole) {
    const SetPlan p = set_plan(pos0, n, u.cap, whole);
    if (p.count <= 0) return;
    const int at = whole && fault == kTailLate ? p.at + 1 : p.at;
    for (int i = 0; i < p.copy; ++i) tok[(at + i) % u.cap] = t[p.at - pos0 + i];
    const bool rewrite = p.from < u.len;
    u.base = write_base(u, p.at);
    u.len = p.from + p.count - (whole && fault == kLenShort ? 1 : 0);
    if (rewrite && !(whole && fault == kNoClear)) std::fill(tab.begin(), tab.end(), 0u);
    index_range(u, rewrite ? 0 : p.from, p.from + p.count - 1);
  }
  pmirror::Mirror read(int n) const {  // Model::mirror_state: the tokens of positions [max(0, n - cap), n), from their slots
    pmirror::Mirror m;
    if (u.cap <= 0) return m;
    m.on = true, m.len = u.len, m.first = std::max(0, n - u.cap);
    for (int k = m.first; k < n; ++k) m.tok.push_back(tok[k % u.cap]);
    m.tab = tab;
    return m;
  }
  // a decode run from position pos0: its rows, then the token it samples (copy.h append_step, spec.cu's steps)
  void decode(int pos0, const std::vector<int32_t>& rows, int32_t bonus) { append_step(u, pos0, (int)rows.size(), rows.data(), bonus); }
  bool same(const Dev& o) const { return u.len == o.u.len && lo(u) == lo(o.u) && tok == o.tok && tab == o.tab; }
  // the same known state: length, the positions the ring holds, the table (a faulty tail may have written past the prompt's end,
  // where no set or step reads before writing)
  bool same_known(const Dev& o) const {
    if (u.len != o.u.len || lo(u) != lo(o.u) || tab != o.tab) return false;
    for (int k = lo(u); k < u.len; ++k)
      if (tok_at(u, k) != tok_at(o.u, k)) return false;
    return true;
  }
};

constexpr int kRanks = 4;

// One rank's audit, as its log line says it.
struct Line {
  bool audited = false, equal = false, differs = false, empty = false;
  int positions = -1;
  std::string text;
};

// A cluster: four ranks' units and records. `mode`: DSGB10_COPY_DELTA (0, 1, 2).
struct Cluster {
  int mode;
  std::vector<Dev*> dev;
  pmirror::Book book[kRanks];
  uint64_t gen = 0;
  long sent = 0;  // ids of the last request's payloads (the tail or the whole prompt, and the audit's whole prompt apart)
  long audit_sent = 0;
  Line line[kRanks];
  Cluster(int mode_, int cap, int tab_log2) : mode(mode_) {
    for (int r = 0; r < kRanks; ++r) dev.push_back(new Dev(cap, tab_log2));
  }
  ~Cluster() {
    for (Dev* d : dev) delete d;
  }
  // serve.cpp's pf_begin and cmd.cpp's follow for one kCmdTokens of slot 0: rank 0 means to send from pos0 (the rule's answer,
  // given here) onto the set its record names; every rank answers, the payload goes, every rank sets it and audits when the plan says.
  uint64_t req = 0;  // rank 0's request id (serve.cpp's h.req_id): the audit's line names it
  void tokens(const std::vector<int32_t>& p, int pos0) {
    const int n = (int)p.size();
    ++req;
    uint64_t mir_gen = 0, mir_base = 0;
    int32_t mir_audit = 0;
    if (mode > 0) {
      mir_gen = ++gen;
      if (pos0 > 0) mir_base = book[0].get(0).gen, mir_audit = mode == pmirror::kAudit;
    } else {
      pos0 = 0;  // the switch off: the whole prompt (copy drafting on)
    }
    for (auto& b : book) b.use(0);
    bool agreed = false;
    if (mir_base) {
      pmirror::Vote all[kRanks];
      for (int r = 0; r < kRanks; ++r) all[r] = pmirror::vote(book[r].get(0), mir_base, pos0);
      agreed = pmirror::agreed(all, kRanks);
    }
    sent = audit_sent = 0;
    for (int r = 0; r < kRanks; ++r) {
      const pmirror::Plan pl = pmirror::tokens_plan(pos0, mir_base, mir_audit, agreed);
      const std::vector<int32_t> t(p.begin() + pl.from, p.end());
      if (r == 0) sent = (long)t.size();
      line[r] = Line{};
#ifdef PICO_PMAUDIT_V1
      if (mir_audit && agreed) {  // 8aa2c0d's comparison: before the set, the mirror below pos0 against the payload (the whole prompt)
        const pmirror::Mirror have = dev[r]->read(pos0);
        const int k = (int)have.tok.size(), d = pmirror::first_diff(have.tok.data(), t.data(), k);
        line[r].audited = true, line[r].positions = k, line[r].equal = d == k, line[r].differs = d != k;
      }
#endif
      dev[r]->set(pl.from, n - pl.from, t.data(), pl.tail);
      book[r].set(0, mir_gen, n);
      if (pl.audit) {
        if (r == 0) audit_sent = n;
        const pmirror::Audit a = pmirror::audit_tail(*dev[r], p.data(), n);
        char buf[640];
        pmirror::audit_line(buf, sizeof buf, req, r, 0, pos0, a);
        Line& L = line[r];
        L.audited = true, L.text = buf, L.equal = a.equal(), L.empty = a.empty(), L.differs = !a.equal() && !a.empty();
        L.positions = a.tail.n;
      }
    }
  }
  void decode(int pos0, const std::vector<int32_t>& rows, int32_t bonus) {
    for (int r = 0; r < kRanks; ++r) {
      book[r].use(0), book[r].stepped(0, pos0);
      dev[r]->decode(pos0, rows, bonus);
    }
  }
  int audited() const {
    int k = 0;
    for (const Line& l : line) k += l.audited;
    return k;
  }
  int equal() const {
    int k = 0;
    for (const Line& l : line) k += l.audited && l.equal && l.positions > 0;
    return k;
  }
};

// A conversation driven alike on the switch off (the reference), 1 and 2: a cold prompt, a reply, a next turn (a tail from q - 3),
// a reply, an edit that shortens the history (a tail onto a longer mirror), a reply. `fault` on rank `fr` of the audit cluster.
struct Three {
  Cluster off, on, aud;
  std::vector<int32_t> hist;
  Three(int cap = 8192, int tab_log2 = 12) : off(0, cap, tab_log2), on(1, cap, tab_log2), aud(2, cap, tab_log2) {}
  void tokens(const std::vector<int32_t>& p, int pos0) {
    off.tokens(p, pos0), on.tokens(p, pos0), aud.tokens(p, pos0);
    hist = p;
  }
  void reply(int k) {  // a decode run from the prompt's end: k - 1 rows and the token it samples
    const std::vector<int32_t> r = text(k);
    const std::vector<int32_t> rows(r.begin(), r.end() - 1);
    const int pos0 = (int)hist.size();
    off.decode(pos0, rows, r.back()), on.decode(pos0, rows, r.back()), aud.decode(pos0, rows, r.back());
    hist.insert(hist.end(), r.begin(), r.end());
  }
  // serve.cpp's rule (pmirror::send_from) for a prompt that keeps `keep` ids of the history and restarts there: from the end of what
  // the slot's record says the mirrors hold (the last prompt's end: a decode run lowers it there), at most q - 3
  int from(int keep) const { return std::max(0, std::min((int)aud.book[0].get(0).len, keep - 3)); }
  bool states_equal() const {  // every rank of 1 and of 2 holds the reference's unit
    bool ok = true;
    for (int r = 0; r < kRanks; ++r) ok = ok && on.dev[r]->same(*off.dev[r]) && aud.dev[r]->same(*off.dev[r]);
    return ok;
  }
};

void plans() {
  using pmirror::tokens_plan;
  const pmirror::Plan a = tokens_plan(700, 5, 1, true);
  check(a.from == 700 && a.tail && a.audit, "RED plan: the audit's tail goes from 700 and is set on 1's path (mirror_whole), then audited");
  const pmirror::Plan b = tokens_plan(700, 5, 0, true);
  check(b.from == 700 && b.tail && !b.audit, "plan: 1's tail from 700, no audit");
  const pmirror::Plan c = tokens_plan(700, 5, 1, false);
  check(c.from == 0 && !c.tail && !c.audit, "plan: a rank's record differs: the whole prompt, set plainly, no audit (also under 2)");
  const pmirror::Plan d = tokens_plan(0, 0, 0, false);
  check(d.from == 0 && !d.tail && !d.audit, "plan: the switch off: the whole prompt from 0, set plainly");
  const pmirror::Plan e = tokens_plan(997, 0, 0, false);
  check(e.from == 997 && !e.tail && !e.audit, "plan: copy drafting off: from q - 3 as ever, set plainly");
}

void conversation() {
  Three t;
  const std::vector<int32_t> p1 = text(3000);
  t.tokens(p1, 0);  // cold: the whole prompt on every setting
  check(t.aud.audited() == 0 && t.aud.sent == 3000, "a cold prompt: the whole prompt, nothing audited");
  t.reply(200);
  std::vector<int32_t> p2 = t.hist;
  const std::vector<int32_t> more = text(400);
  p2.insert(p2.end(), more.begin(), more.end());
  const int pos2 = t.from((int)t.hist.size());
  t.tokens(p2, pos2);
  check(pos2 == 3000, "turn 2: the rule sends from the last prompt's end (the reply and the new text)");
  check(t.on.sent == (long)p2.size() - pos2, "turn 2: 1 sends the tail");
  check(t.aud.sent == t.on.sent, "RED turn 2: 2 sends the same tail as 1 (its device path runs)");
  check(t.aud.audit_sent == (long)p2.size(), "RED turn 2: 2's reference is the whole prompt, sent after the tail");
  check(t.aud.equal() == kRanks, "RED turn 2: every rank's audit line says equal, with positions compared");
  {
    bool full = true;
    for (const Line& l : t.aud.line) full = full && l.positions == (int)p2.size();
    check(full, "RED turn 2: each audit compared the prompt's every position (the mirror's cap is above it)");
  }
  check(t.states_equal(), "turn 2: every rank's unit under 1 and 2 is the reference's (length, mirror, table)");
  t.reply(150);
  // an edit: the history kept to 2,000, 500 new ids: the mirror holds a longer history above the tail
  std::vector<int32_t> p3(t.hist.begin(), t.hist.begin() + 2000);
  const std::vector<int32_t> ed = text(500);
  p3.insert(p3.end(), ed.begin(), ed.end());
  t.tokens(p3, t.from(2000));
  check(t.aud.sent == 500 + 3 && t.aud.equal() == kRanks, "RED an edit: 2 sends the tail and every rank's audit says equal");
  check(t.states_equal(), "an edit: every rank's unit under 1 and 2 is the reference's");
  // the line the window's checkers read
  const std::string& s = t.aud.line[0].text;
  char want[96];
  std::snprintf(want, sizeof want, "pmirror-audit: req 3 rank 0 slot 0: a tail from %d: the mirror's first %d positions equal", 1997, 2500);
  check(s.find(want) == 0, "RED an edit: rank 0's line is what pm_check.py and pmirror_ab.py read (prefix, compared positions)");
  check(s.find("DIFFERS") == std::string::npos && s.find("EMPTY") == std::string::npos, "an edit: an equal line names no DIFFERS / EMPTY");
}

// A fault of the tail's path on rank 1 of the audit cluster: rank 1's line DIFFERS, the others' say equal.
void tail_fault(Fault f, const char* what_red, bool need_table_only) {
  Three t;
  t.aud.dev[1]->fault = f;
  t.tokens(text(3000), 0);
  t.reply(300);
  std::vector<int32_t> p3(t.hist.begin(), t.hist.begin() + 2400);  // an edit below the mirror's length: stale table entries above
  const std::vector<int32_t> ed = text(300);
  p3.insert(p3.end(), ed.begin(), ed.end());
  t.tokens(p3, t.from(2400));
  const Line& l = t.aud.line[1];
  check(l.audited && l.differs, what_red);
  check(t.aud.line[0].equal && t.aud.line[2].equal && t.aud.line[3].equal, "a fault on rank 1: ranks 0, 2, 3 say equal");
  if (need_table_only) {
    char want[64];
    std::snprintf(want, sizeof want, "though its %d positions equal", (int)p3.size());
    check(l.text.find(want) != std::string::npos, "RED no clear on the tail's path: the mirror equal, only the table tells (its hash)");
  }
  // the reference left on rank 1 is the whole prompt's: the request goes on with the switch off's state
  bool ok = true;
  for (int r = 0; r < kRanks; ++r) ok = ok && t.aud.dev[r]->same_known(*t.off.dev[r]);
  check(ok, "a fault on the tail's path: after the audit every rank holds the reference's length, mirror and table");
}

// A mirror changed below the tail on rank 2, its record left alone (no command saw it): the audit reads the device.
void mirror_changed() {
  Three t;
  t.tokens(text(2000), 0);
  t.reply(100);
  t.aud.dev[2]->tok[500] = 299 - t.aud.dev[2]->tok[500] + 1000;  // another id
  std::vector<int32_t> p2 = t.hist;
  const std::vector<int32_t> more = text(100);
  p2.insert(p2.end(), more.begin(), more.end());
  t.tokens(p2, t.from(2100));
  check(t.aud.line[2].audited && t.aud.line[2].differs, "a mirror changed at 500 on rank 2: its audit DIFFERS (either build)");
#ifndef PICO_PMAUDIT_V1
  check(t.aud.line[2].text.find("DIFFERS at position 500") != std::string::npos, "a mirror changed at 500: the line names the position");
#endif
  check(t.aud.line[0].equal && t.aud.line[1].equal && t.aud.line[3].equal, "a mirror changed on rank 2: the others say equal");
}

// A rank's record differs: the whole prompt goes, set plainly, and nothing is audited (a whole prompt is the reference itself).
void record_differs() {
  Three t;
  t.tokens(text(2000), 0);
  t.reply(50);
  t.aud.book[3].set(0, 0, 0);  // rank 3's record lost
  std::vector<int32_t> p2 = t.hist;
  const std::vector<int32_t> more = text(60);
  p2.insert(p2.end(), more.begin(), more.end());
  t.tokens(p2, t.from(2050));
  check(t.aud.sent == (long)p2.size() && t.aud.audited() == 0, "a rank's record differs: the whole prompt, no audit line");
}

// No mirror on a rank (copy drafting off there, or a unit without one): an EMPTY line, never "equal" or DIFFERS.
void empty_mirror() {
  pmirror::Audit a;  // what audit_tail returns from a device whose read is off
  char buf[640];
  pmirror::audit_line(buf, sizeof buf, 41, 3, 7, 1200, a);
  const std::string s = buf;
  check(a.empty() && !a.equal(), "no mirror: the audit is EMPTY, not equal");
  check(s.find("pmirror-audit: req 41 rank 3 slot 7: a tail from 1200: the mirror") == 0 && s.find("EMPTY") != std::string::npos &&
            s.find("DIFFERS") == std::string::npos && s.find("positions equal") == std::string::npos,
        "no mirror: the line says EMPTY and nothing a checker reads as compared");
}

// A prompt longer than the mirror: the audit compares the mirror's cap positions.
void capped() {
  Three t(2048, 11);
  t.tokens(text(1500), 0);
  t.reply(100);
  std::vector<int32_t> p2 = t.hist;
  const std::vector<int32_t> more = text(1000);
  p2.insert(p2.end(), more.begin(), more.end());
  t.tokens(p2, t.from(1600));
  check(t.aud.equal() == kRanks && t.aud.line[0].positions == 2048, "RED a prompt past the mirror's cap: the cap's positions compared, equal");
  check(t.states_equal(), "a prompt past the mirror's cap: 1 and 2 hold the reference's units");
}

// Random conversations: turns, regenerates, edits, replies; under 2 every tail is audited equal on every rank and 1's and 2's units
// stay the reference's.
void random_runs() {
  long tails = 0, audits = 0, bad = 0, unequal = 0;
  for (int run = 0; run < 40; ++run) {
    Three t;
    t.tokens(text(500 + rnd() % 2000), 0);
    for (int turn = 0; turn < 12; ++turn) {
      if (rnd() % 5) t.reply(1 + rnd() % 120);
      const int h = (int)t.hist.size();
      const int keep = rnd() % 3 ? h : std::max(16, (int)(rnd() % h));  // a turn, or an edit
      std::vector<int32_t> p(t.hist.begin(), t.hist.begin() + keep);
      const std::vector<int32_t> more = text(1 + rnd() % 300);
      p.insert(p.end(), more.begin(), more.end());
      t.tokens(p, t.from(keep));
      tails += t.aud.sent < (long)p.size();
      audits += t.aud.audited();
      unequal += t.aud.audited() - t.aud.equal();
      bad += !t.states_equal();
    }
  }
  std::printf("random runs: %ld tails under 2, %ld audit lines, %ld of them not equal, %ld requests with a unit unlike the reference's\n",
              tails, audits, unequal, bad);
  check(tails > 300, "RED random runs: 2 sent tails (a run that sends none audits nothing)");
  check(audits == kRanks * tails, "RED random runs: one audit line a rank a tail");
  check(unequal == 0, "random runs: every audit equal");
  check(bad == 0, "random runs: 1's and 2's units are the reference's after every request");
}

}  // namespace

int main() {
  plans();
  conversation();
  tail_fault(kTailLate, "RED a tail written one position late on rank 1: its audit DIFFERS (8aa2c0d compared before the set)", false);
  tail_fault(kLenShort, "RED the tail's path leaves the length one short on rank 1: its audit DIFFERS (8aa2c0d never read the length)", false);
  tail_fault(kNoClear, "RED the tail's path keeps the table's old entries on rank 1: its audit DIFFERS (8aa2c0d never read the table)", true);
  mirror_changed();
  record_differs();
  empty_mirror();
  capped();
  random_runs();
  std::printf("%d checks, %d failed\n", g_n, g_bad);
  return g_bad ? 1 : 0;
}

// server/pmirror.h (host only, no GPU): what rank 0 sends of a prompt under copy drafting with DSGB10_COPY_DELTA.
//
// Two engines are simulated side by side and driven by the same requests: the reference sends every prompt whole (the switch
// off), the arm runs the switch. Each has four ranks with a copy mirror a slot (the tokens the device holds; its table is made
// from them alone, so equal mirrors are equal tables), every rank's records (pmirror::Book, kept from the commands as cmd.cpp's
// follow and serve.cpp's issue keep them), rank 0's sessions (history, images, the set that last wrote the history into a mirror)
// and the steps that write a mirror (a prompt's short remainder run as a step, the reply). After every request the arm's
// mirrors on every rank must equal the reference's, position for position, whatever was sent; the cases then read how much was sent.
//
// A mirror is a ring of `cap` slots (model/copy.h Unit): position k lives in slot k % cap, so a history longer than cap keeps its
// last cap positions, and the whole prompt's set leaves positions [max(0, n - cap), n) in the ring.
//
// Built with -DPICO_OLD_PMIRROR (the rule of before: the whole prompt) the cases marked RED-A and RED-AB fail (20, ring() aside):
// nothing is saved. Built with -DPICO_PMIRROR_NAIVE (the records are not read: the prompt goes from the end of what it shares with
// the session's history, whatever the slot's mirror holds) the cases marked RED-B and RED-AB fail (27, ring() aside), those that
// compare the mirrors among them: the control that the comparison can fail. Built with -DPICO_PMIRROR_NO_RING (send_from without
// the ring's rule, as on 186142b) the cases marked RED-R fail: a tail after the conversation passed the cap leaves a ring that is
// not the whole prompt's (ring()'s cases past the cap fail under the two controls above as well).
// Exit 0 when every case passes.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

#include "../pmirror.h"

namespace {

int g_bad = 0, g_n = 0;
void check(bool ok, const char* what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what);
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
int32_t tok() { return (int32_t)(rnd() % 50000); }
std::vector<int32_t> toks(int n) {
  std::vector<int32_t> v(n);
  for (int32_t& x : v) x = tok();
  return v;
}

constexpr int kRanks = 4, kSlots = 3;
constexpr int32_t kImageId = 129264;  // every image position holds this id in a prompt

struct Img {
  int start = 0, rows = 0;
  uint64_t hash = 0;
};
struct Sess {
  std::vector<int32_t> hist;
  std::vector<Img> img;
  uint64_t tok_gen = 0;
};

int lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
  return (int)i;
}
// serve.cpp's lcp_img: stopped at the prompt's first image the session does not hold with the same start, rows and hash
int lcp_img(const Sess& s, const std::vector<int32_t>& p, const std::vector<Img>& spans) {
  const int c = lcp(s.hist, p);
  for (const Img& r : spans) {
    if (r.start >= c) break;
    bool held = false;
    for (const Img& t : s.img) held = held || (t.start == r.start && t.rows == r.rows && t.hash == r.hash);
    if (!held) return r.start;
  }
  return c;
}

struct Engine {
  bool on = false, copy = true;
  int cap = 0;
  std::vector<int32_t> mir[kRanks][kSlots];
  pmirror::Book book[kRanks];  // [0] is rank 0's (serve.cpp's pm_)
  std::vector<pmirror::Span> img[kSlots];
  std::map<int, Sess> sess;
  uint64_t gen = 0;
  long sent = 0;
  int from = -1;        // the last request's first position sent
  bool differed = false;  // a rank's record differed at the last request

  Engine(bool on_, int cap_) : on(on_), cap(cap_) {
    for (auto& r : mir)
      for (auto& m : r) m.assign(cap, 0);
  }

  // A request: session `id` (new when the engine does not hold it) continues session `src` (-1: none; its own id, or a fork's
  // base) in slot s with prompt p and its images; the plan restarts at most at q_max. serve.cpp's pf_begin up to the tokens set.
  int request(int id, int src_id, int s, const std::vector<int32_t>& p, const std::vector<Img>& spans, int q_max) {
    const int n = (int)p.size();
    Sess* src = src_id >= 0 && sess.count(src_id) ? &sess[src_id] : nullptr;
    const int common = src ? std::min(lcp_img(*src, p, spans), n - 1) : 0;
    const int q = src ? std::min(common, std::max(q_max, 0)) : 0;
    pmirror::Ask a;
    a.on = on, a.copy = copy, a.n = n, a.q = q, a.common = common, a.src_gen = src ? src->tok_gen : 0, a.cap = cap;
    Sess& S = sess[id];  // (a std::map: src stays where it is)
    S.hist.assign(p.begin(), p.begin() + q);
    S.img = spans;
    std::vector<pmirror::Span> im;
    for (const Img& x : spans) im.push_back({x.start, x.rows});
    a.held = book[0].get(s), a.held_img = &img[s], a.img = &im;
    int pos0 = pmirror::send_from(a);
    uint64_t mir_gen = 0, mir_base = 0;
    if (a.on && a.copy) {
      mir_gen = ++gen;
      if (pos0 > 0) mir_base = a.held.gen;
    }
    for (auto& b : book) b.use(s);  // every rank reads the command
    int first = pos0;
    differed = false;
    if (mir_base) {
      pmirror::Vote all[kRanks];
      for (int r = 0; r < kRanks; ++r) all[r] = pmirror::vote(book[r].get(s), mir_base, pos0);
      if (!pmirror::agreed(all, kRanks)) first = 0, differed = true;
    }
    std::vector<int32_t> t(p.begin() + first, p.end());
    for (const Img& x : spans)
      for (int k = std::max(x.start, first); k < x.start + x.rows && k < n; ++k) t[k - first] = -1;
    sent += (long)t.size();
    if (copy)
      for (int r = 0; r < kRanks; ++r) {  // the device: the payload into the ring; the table is made from the ring's positions
        for (int k = std::max(first, n - cap); k < n; ++k) mir[r][s][k % cap] = t[k - first];
        book[r].set(s, mir_gen, n);
      }
    img[s] = im;
    S.tok_gen = mir_gen;
    from = first;
    return q;
  }
  // The prompt's positions from q on are computed. step_from >= 0: positions [step_from, step_end) run as a step (serve.cpp's
  // short remainder), which writes its tokens and the token it samples (`bonus`) into the mirror.
  void computed(int id, int s, const std::vector<int32_t>& p, int step_from = -1, int step_end = -1, int32_t bonus = 0) {
    Sess& S = sess[id];
    S.hist = p;
    if (step_from < 0) return;
    for (int r = 0; r < kRanks; ++r) {
      book[r].use(s), book[r].stepped(s, step_from, pmirror::steps_top(step_from, step_end));  // cmd.cpp mirror_note: a step of rows
      if (!copy) continue;
      for (int k = step_from; k < step_end; ++k) mir[r][s][k % cap] = p[k];
      mir[r][s][step_end % cap] = bonus;
    }
  }
  // A reply of the given tokens: decode steps from the history's end on, under a command that allowed max_new tokens (0: as many
  // as the reply has; the record's bound is the command's, cmd.cpp mirror_note, never the reply's own length).
  void reply(int id, int s, const std::vector<int32_t>& out, int max_new = 0) {
    Sess& S = sess[id];
    const int n = (int)S.hist.size();
    const int64_t top = pmirror::steps_top(n, (int64_t)n + std::max<int64_t>(max_new, (int64_t)out.size()));
    for (int r = 0; r < kRanks; ++r) {
      book[r].use(s), book[r].stepped(s, n, top);
      if (!copy) continue;
      for (int k = 0; k < (int)out.size(); ++k) mir[r][s][(n + k) % cap] = out[k];
    }
    S.hist.insert(S.hist.end(), out.begin(), out.end());
  }
  // A rank's mirror of a slot is gone (its memory made again), and its record with it.
  void lose(int r, int s) {
    mir[r][s].assign(cap, 0);
    book[r].set(s, 0, 0);
  }
  // The engine starts again: no mirror, no record; the sessions come back from the kept index without their set.
  void restart() {
    for (int r = 0; r < kRanks; ++r) {
      for (auto& m : mir[r]) m.assign(cap, 0);
      book[r] = pmirror::Book{};
    }
    for (auto& i : img) i.clear();
    for (auto& [k, x] : sess) x.tok_gen = 0;
    gen = 0;
  }
};

// The two engines, driven alike.
struct Pair {
  Engine ref, arm;
  int bad = 0;  // requests after which a mirror of the arm differed from the reference's
  explicit Pair(int cap = 4096) : ref(false, cap), arm(true, cap) {}
  void same() {
    bool ok = true;
    for (int r = 0; r < kRanks; ++r)
      for (int s = 0; s < kSlots; ++s) ok = ok && arm.mir[r][s] == ref.mir[r][s];
    if (!ok) ++bad;
  }
  int request(int id, int src, int s, const std::vector<int32_t>& p, const std::vector<Img>& spans = {}, int q_max = 1 << 30) {
    ref.request(id, src, s, p, spans, q_max);
    const int q = arm.request(id, src, s, p, spans, q_max);
    same();
    return q;
  }
  void computed(int id, int s, const std::vector<int32_t>& p, int a = -1, int b = -1, int32_t bonus = 0) {
    ref.computed(id, s, p, a, b, bonus), arm.computed(id, s, p, a, b, bonus);
    same();
  }
  void reply(int id, int s, const std::vector<int32_t>& out, int max_new = 0) {
    ref.reply(id, s, out, max_new), arm.reply(id, s, out, max_new);
    same();
  }
  // a whole turn: the request, its prompt computed, a reply of r tokens; returns the session's history after it
  std::vector<int32_t> turn(int id, int src, int s, const std::vector<int32_t>& p, int r = 40, const std::vector<Img>& spans = {}) {
    request(id, src, s, p, spans);
    computed(id, s, p);
    reply(id, s, toks(r));
    return arm.sess[id].hist;
  }
  void lose(int r, int s) { ref.lose(r, s), arm.lose(r, s); }
  void restart() { ref.restart(), arm.restart(); }
};

std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

void settings() {
  using namespace pmirror;
  check(mode_from(nullptr) == 0 && mode_from("") == 0 && mode_from("0") == 0 && mode_from("1") == 1 && mode_from("2") == 2,
        "the variable: unset, empty, 0, 1, 2");
  check(mode_from("3") < 0 && mode_from("on") < 0 && mode_from("11") < 0 && mode_from(" 1") < 0, "the variable: any other text is refused");
  Ask a;
  a.n = 1000, a.q = 600, a.common = 900, a.src_gen = 7, a.held = Rec{7, 1000};
  a.on = true, a.copy = false;
  check(send_from(a) == 597, "copy drafting off: from 3 under the restart point, the switch on");
  a.on = false;
  check(send_from(a) == 597, "copy drafting off: from 3 under the restart point, the switch off");
  a.q = 2;
  check(send_from(a) == 0, "copy drafting off: a restart under 3 sends from 0");
  a.q = 600, a.copy = true, a.on = false;
  check(send_from(a) == 0, "copy drafting on, the switch off: the whole prompt");
}

void votes() {
  using namespace pmirror;
  Vote v[4];
  for (Vote& x : v) x = vote(Rec{5, 800}, 5, 800);
  check(agreed(v, 4), "four records of the set, reaching the position: agreed");
#ifndef PICO_PMIRROR_NAIVE
  v[2] = vote(Rec{5, 799}, 5, 800);
  check(!agreed(v, 4), "a rank whose record ends under the position: not agreed");
  v[2] = vote(Rec{4, 800}, 5, 800);
  check(!agreed(v, 4) && v[2].gen == 4 && v[2].len == 800, "a rank whose record names another set: not agreed, its record in the answer");
  v[2] = vote(Rec{}, 5, 800);
  check(!agreed(v, 4), "a rank with no record: not agreed");
  check(!vote(Rec{}, 0, 0).ok, "no set named: nobody agrees");
#endif
  check(!agreed(v, 0), "no rank, no agreement");
}

void images_alike() {
  using namespace pmirror;
  const std::vector<Span> a = {{100, 16}, {400, 64}}, b = {{100, 16}, {400, 64}}, moved = {{100, 16}, {401, 64}}, fewer = {{100, 16}},
                          grown = {{100, 16}, {400, 80}}, none;
  check(images_alike_below(a, b, 900) == 900, "the same images: nothing lowered");
  check(images_alike_below(a, moved, 900) == 400, "an image moved by one position: its start");
  check(images_alike_below(a, fewer, 900) == 400 && images_alike_below(fewer, a, 900) == 400, "an image only one prompt holds: its start, either way round");
  check(images_alike_below(a, grown, 900) == 400, "an image of other rows: its start");
  check(images_alike_below(a, none, 900) == 100 && images_alike_below(none, a, 50) == 50, "no image in one: the first image's start; none below the point: unchanged");
  check(images_alike_below(a, fewer, 300) == 300, "an image at or past the point does not count");
}

// A conversation that grows: every turn's prompt is the history plus new text.
void grows() {
  Pair w(200000);
  std::vector<int32_t> h = w.turn(1, -1, 0, toks(100000));
  check(w.arm.from == 0 && w.arm.sent == 100000, "the first prompt goes whole");
  const long before = w.arm.sent;
  const int n1 = 100000;
  std::vector<int32_t> p2 = cat(h, toks(30));
  w.request(1, 1, 0, p2);
  check(w.arm.from == n1, "RED-AB the second turn sends from the first prompt's end: the reply and the new text only");
  check(w.arm.sent - before == (long)p2.size() - n1 && w.arm.sent - before < 100, "RED-AB the second turn sends under 100 ids of 100,070");
  w.computed(1, 0, p2), w.reply(1, 0, toks(25));
  h = w.arm.sess[1].hist;
  std::vector<int32_t> p3 = cat(h, toks(12));
  w.request(1, 1, 0, p3, {}, (int)p2.size() - 500);  // the plan restarts from a snapshot 500 under the second prompt's end
  check(w.arm.from == (int)p2.size() - 503, "RED-A a restart under the mirror's known end: from 3 under the restart point");
  w.computed(1, 0, p3), w.reply(1, 0, toks(5));
  check(w.bad == 0, "a growing conversation: every rank's mirror is the whole prompt's after every request");
  check(w.ref.sent > 300000 && w.arm.sent < 101000, "RED-A three turns: 300,000 ids before, the first prompt and the turns' own after");
}

// An edit, a regenerate, a prompt that is shorter than the history.
void edits() {
  Pair w(50000);
  std::vector<int32_t> h = w.turn(1, -1, 0, toks(20000));
  std::vector<int32_t> p = h;
  p.resize(15000);  // the text is cut at 15,000 and goes on otherwise
  p = cat(p, toks(700));
  w.request(1, 1, 0, p);
  check(w.arm.from == 14997, "RED-A an edit at 15,000: from 3 under it");
  w.computed(1, 0, p), w.reply(1, 0, toks(30));
  const std::vector<int32_t> again = p;  // the same prompt again: the history holds it and its reply
  w.request(1, 1, 0, again);
  check(w.arm.from == (int)p.size() - 4, "RED-A the same prompt again: its last position runs again, 3 more are sent");
  w.computed(1, 0, again), w.reply(1, 0, toks(30));
  std::vector<int32_t> shorter(again.begin(), again.begin() + 9000);
  w.request(1, 1, 0, shorter);
  check(w.arm.from == 8996, "RED-A a prompt that is a prefix of the history: from 3 under its last position");
  w.computed(1, 0, shorter), w.reply(1, 0, toks(10));
  std::vector<int32_t> other = toks(12000);  // nothing in common
  w.request(1, 1, 0, other);
  check(w.arm.from == 0, "a prompt with nothing in common goes whole");
  w.computed(1, 0, other);
  check(w.bad == 0, "edits: every rank's mirror is the whole prompt's after every request");
}

// Forks: in the base's slot, and in a slot of their own; the base afterwards.
void forks() {
  Pair w(50000);
  std::vector<int32_t> h = w.turn(1, -1, 0, toks(20000));
  std::vector<int32_t> pf(h.begin(), h.begin() + 18000);
  pf = cat(pf, toks(200));
  w.request(2, 1, 0, pf);  // a fork of session 1 that takes its slot
  check(w.arm.from == 17997, "RED-A a fork in its base's slot: from 3 under the fork point");
  w.computed(2, 0, pf), w.reply(2, 0, toks(20));
  std::vector<int32_t> pb = cat(h, toks(50));  // the base goes on, in the slot the fork now holds
  w.request(1, 1, 0, pb);
  check(w.arm.from == 0, "RED-B the base in the slot its fork wrote: the whole prompt");
  w.computed(1, 0, pb), w.reply(1, 0, toks(20));
  std::vector<int32_t> pg(pb.begin(), pb.begin() + 5000);
  pg = cat(pg, toks(100));
  w.request(3, 1, 1, pg);  // a fork in a slot of its own
  check(w.arm.from == 0, "RED-B a fork in a slot of its own: the whole prompt");
  w.computed(3, 1, pg), w.reply(3, 1, toks(20));
  std::vector<int32_t> p2 = cat(w.arm.sess[2].hist, toks(60));  // the first fork goes on in a third slot
  w.request(2, 2, 2, p2);
  check(w.arm.from == 0, "RED-B a session in another slot than its last: the whole prompt");
  w.computed(2, 2, p2), w.reply(2, 2, toks(20));
  std::vector<int32_t> p3 = cat(w.arm.sess[2].hist, toks(60));
  w.request(2, 2, 2, p3);
  check(w.arm.from == (int)p2.size(), "RED-AB and its next turn there sends the new text only");
  w.computed(2, 2, p3);
  check(w.bad == 0, "RED-B forks: every rank's mirror is the whole prompt's after every request");
}

// A slot that held another conversation since; a session that ran elsewhere since and comes back with another history.
void evicted() {
  Pair w(30000);
  std::vector<int32_t> ha = w.turn(1, -1, 0, toks(10000));
  w.turn(9, -1, 0, toks(12000));  // session 1 leaves the slot (its state to the store); session 9 takes it
  std::vector<int32_t> pa = cat(ha, toks(40));
  w.request(1, 1, 0, pa);  // read back into the same slot
  check(w.arm.from == 0, "RED-B a slot that held another conversation since: the whole prompt");
  check(w.bad == 0, "RED-B a slot that held another conversation since: every rank's mirror is the prompt");
  w.computed(1, 0, pa), w.reply(1, 0, toks(20));

  // session 1 runs in slot 1 with its text changed at 100, then returns to slot 0, whose mirror holds its older history
  ha = w.arm.sess[1].hist;
  std::vector<int32_t> pe(ha.begin(), ha.begin() + 100);
  pe = cat(pe, toks(9000));
  w.request(1, 1, 1, pe);
  check(w.arm.from == 0, "RED-B the session in another slot: the whole prompt");
  w.computed(1, 1, pe), w.reply(1, 1, toks(20));
  std::vector<int32_t> pr = cat(w.arm.sess[1].hist, toks(40));
  w.request(1, 1, 0, pr);
  check(w.arm.from == 0, "RED-B back in the slot that holds its older history: the whole prompt");
  check(w.bad == 0, "RED-B back in the slot that holds its older history: every rank's mirror is the prompt");
  w.computed(1, 0, pr), w.reply(1, 0, toks(20));

  // a restart: the sessions come back, the mirrors do not
  ha = w.arm.sess[1].hist;
  w.restart();
  std::vector<int32_t> pn = cat(ha, toks(40));
  w.request(1, 1, 0, pn);
  check(w.arm.from == 0, "RED-B after a restart: the whole prompt");
  check(w.bad == 0, "RED-B after a restart: every rank's mirror is the prompt");
}

// A rank whose mirror or record is not the others'.
void out_of_step() {
  Pair w(30000);
  std::vector<int32_t> h = w.turn(1, -1, 0, toks(10000));
  w.lose(2, 0);  // rank 2's mirror of the slot is gone
  std::vector<int32_t> p = cat(h, toks(40));
  w.request(1, 1, 0, p);
  check(w.arm.from == 0 && w.arm.differed, "RED-AB a rank whose mirror was lost: its record differs and the whole prompt goes");
  check(w.bad == 0, "RED-B a rank whose mirror was lost: every rank's mirror is the prompt");
  w.computed(1, 0, p), w.reply(1, 0, toks(20));
  h = w.arm.sess[1].hist;
  p = cat(h, toks(40));
  w.request(1, 1, 0, p);
  check(w.arm.from > 0 && !w.arm.differed, "RED-A the request after it sends the new text only again");
  w.computed(1, 0, p), w.reply(1, 0, toks(20));
  // a rank whose record names another set (its mirror untouched): the whole prompt, and the state stays right
  w.arm.book[3].set(0, 12345, 1 << 20), w.ref.book[3].set(0, 12345, 1 << 20);
  p = cat(w.arm.sess[1].hist, toks(40));
  w.request(1, 1, 0, p);
  check(w.arm.from == 0 && w.arm.differed, "RED-AB a rank whose record names another set: the whole prompt goes");
  // a rank whose record ends under the position (a step it ran that the others did not)
  w.computed(1, 0, p), w.reply(1, 0, toks(20));
  w.arm.book[1].stepped(0, 50), w.ref.book[1].stepped(0, 50);
  p = cat(w.arm.sess[1].hist, toks(40));
  w.request(1, 1, 0, p);
  check(w.arm.from == 0 && w.arm.differed, "RED-AB a rank whose record ends under the position: the whole prompt goes");
  check(w.bad == 0, "RED-B records out of step: every rank's mirror is the prompt after every request");
}

// Images: the mirror holds -1 at their rows.
void images() {
  Pair w(30000);
  std::vector<int32_t> p1 = toks(8000);
  for (int k = 1000; k < 1064; ++k) p1[k] = kImageId;
  for (int k = 5000; k < 5256; ++k) p1[k] = kImageId;
  const std::vector<Img> two = {{1000, 64, 11}, {5000, 256, 22}};
  std::vector<int32_t> h = w.turn(1, -1, 0, p1, 30, two);
  std::vector<int32_t> p2 = cat(h, toks(40));
  w.request(1, 1, 0, p2, two);
  check(w.arm.from == 8000, "RED-AB the same images again: the new text only");
  w.computed(1, 0, p2), w.reply(1, 0, toks(10));
  // the second image is another one of the same size: the plan stops at it (lcp_img), so the tokens do too
  const std::vector<Img> other = {{1000, 64, 11}, {5000, 256, 33}};
  std::vector<int32_t> p3 = cat(w.arm.sess[1].hist, toks(40));
  w.request(1, 1, 0, p3, other);
  check(w.arm.from == 4997, "RED-A another image of the same size at 5,000: from 3 under it");
  w.computed(1, 0, p3), w.reply(1, 0, toks(10));
  // the prompt holds the image ids at 5,000 as plain ids, with no image there: the mirror's -1 must go
  const std::vector<Img> one = {{1000, 64, 11}};
  std::vector<int32_t> p4 = cat(w.arm.sess[1].hist, toks(40));
  w.request(1, 1, 0, p4, one);
  check(w.arm.from <= 5000, "RED-B an image the new prompt does not hold: sent from its start at the latest");
  check(w.bad == 0, "RED-B images: every rank's mirror is the whole prompt's after every request");
}

// A prompt's short remainder run as a step writes the mirror itself: its tokens, and the token it samples after its last row.
void stepped() {
  Pair w(30000);
  std::vector<int32_t> h = w.turn(1, -1, 0, toks(10000));
  std::vector<int32_t> p = cat(h, toks(600));
  const int n = (int)p.size();
  w.request(1, 1, 0, p);
  // the prompt's remainder in two parts: positions [n - 600, n - 300) as a step that samples a token nobody keeps (it lands at
  // n - 300), the rest by the prefill path; then a turn that was cancelled before its reply
  w.computed(1, 0, p, n - 600, n - 300, 77777);
  check(w.arm.book[0].get(0).len == n - 600, "a step from a position lowers every rank's record to it");
  std::vector<int32_t> p2 = cat(p, toks(20));
  w.request(1, 1, 0, p2);
  check(w.arm.from == n - 600, "RED-AB the next request sends from where the step began");
  check(w.bad == 0, "RED-B a step that wrote a token of its own into the mirror: every rank's mirror is the prompt");
  w.computed(1, 0, p2), w.reply(1, 0, toks(10));
}

// A mirror that holds fewer positions than the prompt: a ring of its last 6,000.
void capped() {
  Pair w(6000);
  std::vector<int32_t> h = w.turn(1, -1, 0, toks(10000));
  {  // a set longer than the cap, then its reply: the ring holds the history's last 6,000 tokens, each in its slot
    const std::vector<int32_t>& m = w.arm.mir[0][0];
    bool last = true;
    for (int k = (int)h.size() - 6000; k < (int)h.size(); ++k) last = last && m[k % 6000] == h[k];
    check(last && h.size() == 10040, "a prompt of 10,000 and a reply of 40 on a ring of 6,000: the ring holds positions [4040, 10040)");
  }
  std::vector<int32_t> p = cat(h, toks(80));  // more new text than a step's spill: the reply's bound is under the new prompt's end
  w.request(1, 1, 0, p);
  check(w.arm.from == 10000, "RED-AB a prompt past the ring's cap, the reply's bound under its end: the new text only");
  w.computed(1, 0, p), w.reply(1, 0, toks(10));
  std::vector<int32_t> e(p.begin(), p.begin() + 3000);
  e = cat(e, toks(9000));
  w.request(1, 1, 0, e);
  check(w.arm.from == 2997 && w.bad == 0, "RED-A an edit far back, a prompt past the cap: the tail fills the ring itself");
}

// Past the cap, a prompt shorter than what the ring was written to (a regenerate, an edit near the end): the ring gave the slots of
// the positions the tail needs to the old reply's, so the tail must fill the ring itself.
void ring() {
  Pair w(5000);
  std::vector<int32_t> h = w.turn(1, -1, 0, toks(12000), 600);  // a prompt and a reply of 600: the ring holds [7600, 12600)
  // regenerate: the same prompt again; the reply wrote positions [12000, 12600) into the slots of [7000, 7600)
  w.request(1, 1, 0, std::vector<int32_t>(h.begin(), h.begin() + 12000));
  check(w.arm.from == 7000, "RED-R a regenerate past the cap: the tail starts at the prompt's end less the cap (7,000)");
  check(w.bad == 0, "RED-R a regenerate past the cap: every rank's ring is the whole prompt's");
  w.computed(1, 0, std::vector<int32_t>(h.begin(), h.begin() + 12000)), w.reply(1, 0, toks(300));
  // an edit 100 under the end of the history, 50 new: the reply's 300 positions took the slots of [7000, 7300), and a tail from the
  // last set's end would need [7250, 12000) from the ring
  h = w.arm.sess[1].hist;
  std::vector<int32_t> e(h.begin(), h.end() - 100);
  e = cat(e, toks(50));
  w.request(1, 1, 0, e);
  check(w.arm.from == (int)e.size() - 5000, "RED-R an edit near the end past the cap: the tail fills the ring");
  check(w.bad == 0, "RED-R an edit near the end past the cap: every rank's ring is the whole prompt's");
  w.computed(1, 0, e), w.reply(1, 0, toks(40));
  // a turn that grows past the reply's bound (the reply had max_new 40, the new text is 200): a short tail suffices
  h = w.arm.sess[1].hist;
  std::vector<int32_t> g = cat(h, toks(200));
  w.request(1, 1, 0, g);
  check(w.arm.from == (int)e.size(), "a turn whose new text passes the reply's bound: from the last prompt's end");
  check(w.bad == 0, "RED-R a growing turn past the cap: every rank's ring is the whole prompt's (the count holds the earlier cases')");
  w.computed(1, 0, g);
  // a reply under a large max_new (the bound reaches past the next prompt's end): the tail fills the ring, never the old slots
  w.reply(1, 0, toks(30), 32000);
  h = w.arm.sess[1].hist;
  std::vector<int32_t> g2 = cat(h, toks(20));
  w.request(1, 1, 0, g2);
  check(w.arm.from == (int)g2.size() - 5000, "RED-R a reply whose bound passes the next prompt's end: the tail fills the ring");
  check(w.bad == 0, "RED-R after a reply with a large bound: every rank's ring is the whole prompt's");
  // under the cap nothing changes: a regenerate of a conversation that never passed it sends from its end less 3
  Pair u(50000);
  std::vector<int32_t> hu = u.turn(1, -1, 0, toks(20000), 600);
  u.request(1, 1, 0, std::vector<int32_t>(hu.begin(), hu.begin() + 20000));
  check(u.arm.from == 19996 && u.bad == 0, "under the cap: a regenerate sends from 3 under its restart point, as before the ring");
}

// Requests at random over three sessions and three slots: growth, edits, regenerates, forks, moves, steps, lost mirrors, restarts.
void random_runs() {
  long tails = 0, wholes = 0, differed = 0, requests = 0;
  int bad = 0;
  for (int run = 0; run < 40; ++run) {
    Pair w(3000);
    int slot_of[3] = {-1, -1, -1};
    for (int it = 0; it < 150; ++it) {
      const int id = rnd() % 3;
      const bool have = w.arm.sess.count(id) > 0;
      int src = have ? id : -1, s = have && slot_of[id] >= 0 && rnd() % 8 ? slot_of[id] : (int)(rnd() % kSlots);
      if (!have && rnd() % 2) {  // a fork of another session, in its base's slot or not
        const int b = rnd() % 3;
        if (w.arm.sess.count(b)) src = b, s = rnd() % 2 && slot_of[b] >= 0 ? slot_of[b] : s;
      }
      std::vector<int32_t> p;
      if (src >= 0) {
        const std::vector<int32_t>& h = w.arm.sess[src].hist;
        const int keep = rnd() % 4 == 0 ? (int)(rnd() % (h.size() + 1)) : (int)h.size();
        p.assign(h.begin(), h.begin() + keep);
      }
      p = cat(p, toks(1 + rnd() % (p.empty() ? 2500 : 120)));
      if (p.size() > 3500) p.resize(3500);
      std::vector<Img> spans;
      if (rnd() % 5 == 0 && p.size() > 600) {  // an image at 200, of one of two sizes and hashes
        const int rows = rnd() % 2 ? 32 : 48;
        for (int k = 200; k < 200 + rows; ++k) p[k] = kImageId;
        spans.push_back({200, rows, (uint64_t)(rnd() % 2)});
      }
      for (int x = 0; x < 3; ++x)
        if (slot_of[x] == s) slot_of[x] = -1;
      slot_of[id] = s;
      const int q = w.request(id, src, s, p, spans, rnd() % 3 ? 1 << 30 : (int)(rnd() % p.size()));
      ++requests, tails += w.arm.from > 0, wholes += w.arm.from == 0, differed += w.arm.differed;
      const int n = (int)p.size();
      if (rnd() % 4 == 0 && n - q > 2 && spans.empty()) {  // part of the remainder as a step
        const int a = q + rnd() % (n - q - 1), b = a + 1 + rnd() % (n - a - 1);
        w.computed(id, s, p, a, b, tok());
      } else {
        w.computed(id, s, p);
      }
      if (rnd() % 6) w.reply(id, s, toks(1 + rnd() % 60));
      if (rnd() % 40 == 0) w.lose(rnd() % kRanks, rnd() % kSlots);
      if (rnd() % 120 == 0) {
        w.restart();
        for (int& x : slot_of) x = -1;
      }
    }
    bad += w.bad;
  }
  std::printf("random runs: %ld requests, %ld sent a tail, %ld the whole prompt, %ld of those because a rank's record differed\n", requests,
              tails, wholes, differed);
  check(bad == 0, "RED-B random runs: every rank's mirror is the whole prompt's after every request");
  check(tails > requests / 4, "RED-A random runs: a quarter of the requests at least sent a tail (a run that sends none tests nothing)");
  check(wholes > requests / 20, "RED-B random runs: the whole prompt went too (other slots, forks, lost mirrors, restarts)");
#ifndef PICO_PMIRROR_NAIVE
  check(differed > 0, "RED-A random runs: a lost mirror was met and the whole prompt went");
#endif
}

}  // namespace

int main() {
  settings();
  votes();
  images_alike();
  grows();
  edits();
  forks();
  evicted();
  out_of_step();
  images();
  stepped();
  capped();
  ring();
  random_runs();
  std::printf("%d checks, %d failed\n", g_n, g_bad);
  return g_bad ? 1 : 0;
}

// Copy drafting's matcher (model/copy.h) against a plain O(n) reference, on the host. Holds: with no slot sharing the
// lookup finds the latest earlier occurrence; a taken slot gives none, never a wrong source; collisions and stale entries
// after a rewrite are misses; proposals stop at the row cap, the known history and a non-id token. Past the mirror's cap (a
// ring of its latest cap positions, section 10): a source within the last cap positions gives the plain history's drafts, an
// older one gives none, a table entry whose slots the ring gave to later positions is refused by its bounds; a set longer than
// the cap keeps its last cap tokens (section 7). On 186142b (the mirror cut at cap) sections 7 and 10 fail.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "model/copy.h"

using namespace model::copy;

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
int fails = 0, checks = 0;
void check(bool ok, const char* what, int it = 0) {
  ++checks;
  if (ok) return;
  if (++fails <= 30) std::printf("FAIL (iteration %d): %s\n", it, what);
}

// A unit over owned storage.
struct Store {
  std::vector<int32_t> tok;
  std::vector<uint32_t> tab;
  Unit u{};
  Store(int cap, int tab_log2) : tok(cap, 0), tab((size_t)1 << tab_log2, 0) {
    u.tok = tok.data(), u.tab = tab.data(), u.mask = (uint32_t)tab.size() - 1, u.cap = cap, u.len = 0;
  }
  // set_tokens: the history from pos0 on is these tokens; a rewrite below the old length clears the table and indexes
  // the whole kept history again (as copy.cu does), so no older gram is lost to a stale entry's slot
  // the unit as a decode step at P finds it: the prompt H[0..P-1] set, then one step at P - 1 appended (its row 0 and the
  // bonus at P): the grams that end before P are indexed, the one that ends at P is not
  void at_step(const std::vector<int32_t>& H, int P) {
    set(0, std::vector<int32_t>(H.begin(), H.begin() + P));
    const int32_t row0 = H[P - 1];
    append_step(u, P - 1, 1, &row0, H[P]);
  }
  void set(int pos0, const std::vector<int32_t>& t, bool clean = true) {
    const bool rewrite = clean && pos0 < u.len;  // a rewrite: the table is made again from the kept history (copy.cu)
    if (rewrite) std::fill(tab.begin(), tab.end(), 0u);
    for (size_t i = 0; i < t.size(); ++i) tok[pos0 + i] = t[i];
    u.len = pos0 + (int)t.size();
    index_range(u, rewrite ? 0 : pos0, u.len - 1);
  }
};

struct Ref {
  int e = -1, len = 0;
};
// The reference: the latest end e in [kOrder - 1, P - 1] whose gram equals the tail; its match length by extension.
Ref ref_find(const std::vector<int32_t>& H, int P, const std::vector<int32_t>& d, int k) {
  Ref r;
  const int Q = P + k;
  if (Q < kOrder - 1) return r;
  auto at = [&](int q) { return q <= P ? H[q] : d[q - P - 1]; };
  for (int i = 0; i < kOrder; ++i)
    if (!valid_token(at(Q - kOrder + 1 + i))) return r;
  for (int e = P - 1; e >= kOrder - 1; --e) {
    bool eq = true;
    for (int i = 0; i < kOrder && eq; ++i) eq = H[e - kOrder + 1 + i] == at(Q - kOrder + 1 + i);
    if (!eq) continue;
    int len = kOrder;
    for (int j = 0; j < kBack; ++j) {
      const int a = e - kOrder - j, b = Q - kOrder - j;
      if (a < 0 || b < 0 || !valid_token(at(b)) || H[a] != at(b)) break;
      ++len;
    }
    r.e = e, r.len = len;
    return r;
  }
  return r;
}
std::vector<int32_t> ref_propose(const std::vector<int32_t>& H, int P, const std::vector<int32_t>& d, int k, int maxm,
                                 int minlen) {
  std::vector<int32_t> out;
  const Ref r = ref_find(H, P, d, k);
  if (r.e < 0 || r.len < minlen) return out;
  int n = std::min({P - r.e, maxm, (int)kMaxDrafts});
  for (int c = 0; c < n && valid_token(H[r.e + 1 + c]); ++c) out.push_back(H[r.e + 1 + c]);
  return out;
}

// text-like: phrases repeated with edits, and a small alphabet for dense repeats
std::vector<int32_t> stream(int n, int alpha, int phrase_p) {
  std::vector<int32_t> s;
  while ((int)s.size() < n) {
    if (s.size() > 20 && (int)(rnd() % 100) < phrase_p) {  // copy an earlier run, maybe with one edit
      const int len = 8 + rnd() % 40, from = rnd() % (s.size() - 10);
      for (int i = 0; i < len && (int)s.size() < n && from + i < (int)s.size(); ++i)
        s.push_back(rnd() % 40 == 0 ? (int32_t)(rnd() % alpha) : s[from + i]);
    } else {
      s.push_back(rnd() % alpha);
    }
  }
  return s;
}

// Index::set_tokens (copy.cu) on a host unit: the copy of the set's last p.copy tokens into the ring's slots from position p.at,
// then its three kernels in order with set_plan's range (the length, the ring's base and whether this is a rewrite; the table
// cleared on a rewrite; the grams of the range indexed, of the whole kept history on a rewrite).
void apply_set(Store& S, int pos0, const std::vector<int32_t>& t, bool whole) {
  const SetPlan p = set_plan(pos0, (int)t.size(), S.u.cap, whole);
  if (p.count <= 0) return;
  for (int i = 0; i < p.copy; ++i) S.tok[(p.at + i) % S.u.cap] = t[p.at - pos0 + i];
  const bool rewrite = p.from < S.u.len;
  S.u.base = write_base(S.u, p.at);
  S.u.len = p.from + p.count;
  if (rewrite) std::fill(S.tab.begin(), S.tab.end(), 0u);
  index_range(S.u, rewrite ? 0 : p.from, p.from + p.count - 1);
}
bool same_unit(const Store& a, const Store& b) { return a.u.len == b.u.len && lo(a.u) == lo(b.u) && a.tok == b.tok && a.tab == b.tab; }

// The reference within a window: the latest end e in [lo + kOrder - 1, P - 1] whose gram equals the tail, extended back to lo at most.
Ref ref_find_win(const std::vector<int32_t>& H, int P, const std::vector<int32_t>& d, int k, int lo) {
  Ref r;
  const int Q = P + k;
  if (Q < kOrder - 1 || Q - (kOrder - 1) < lo) return r;
  auto at = [&](int q) { return q <= P ? H[q] : d[q - P - 1]; };
  for (int i = 0; i < kOrder; ++i)
    if (!valid_token(at(Q - kOrder + 1 + i))) return r;
  for (int e = P - 1; e >= lo + kOrder - 1; --e) {
    bool eq = true;
    for (int i = 0; i < kOrder && eq; ++i) eq = H[e - kOrder + 1 + i] == at(Q - kOrder + 1 + i);
    if (!eq) continue;
    int len = kOrder;
    for (int j = 0; j < kBack; ++j) {
      const int a = e - kOrder - j, b = Q - kOrder - j;
      if (a < lo || b < 0 || !valid_token(at(b)) || H[a] != at(b)) break;
      ++len;
    }
    r.e = e, r.len = len;
    return r;
  }
  return r;
}
// The drafts after a source e of the plain history: at most min(P - e, maxm, kMaxDrafts), up to the first token that is no id.
std::vector<int32_t> drafts_after(const std::vector<int32_t>& H, int P, int e, int maxm) {
  std::vector<int32_t> out;
  const int n = std::min({P - e, maxm, (int)kMaxDrafts});
  for (int c = 0; c < n && valid_token(H[e + 1 + c]); ++c) out.push_back(H[e + 1 + c]);
  return out;
}
// text whose copies come mostly from the last `near` tokens and sometimes from far back (older than any ring of the test)
std::vector<int32_t> stream_near(int n, int alpha, int near) {
  std::vector<int32_t> s;
  while ((int)s.size() < n) {
    const int r = rnd() % 100;
    if (s.size() > (size_t)near + 20 && r < 45) {
      const int len = 8 + rnd() % 30, back = 10 + rnd() % (r < 35 ? near : (int)s.size() - 10);
      const int from = (int)s.size() - back;
      for (int i = 0; i < len && (int)s.size() < n; ++i) s.push_back(s[from + i]);
    } else {
      s.push_back(rnd() % alpha);
    }
  }
  return s;
}

int tab_slot_of(const Unit& u, const std::vector<int32_t>& H, int P, const std::vector<int32_t>& d, int k) {
  int32_t t[kOrder];
  for (int i = 0; i < kOrder; ++i) {
    const int q = P + k - kOrder + 1 + i;
    t[i] = q <= P ? H[q] : d[q - P - 1];
  }
  return (int)(hash8(t) & u.mask);
}

}  // namespace

int main() {
  // 1. against the reference, big table: equal, or a slot taken by another gram (then none)
  int found = 0, tried = 0, taken = 0;
  for (int it = 0; it < 3000; ++it) {
    const int n = 40 + rnd() % 3000, alpha = 2 + rnd() % (it % 3 == 0 ? 6 : 500);
    const auto H = stream(n, alpha, it % 2 ? 30 : 5);
    Store S(n + 64, 22);
    S.set(0, H);
    for (int q = 0; q < 8; ++q) {
      const int P = 8 + rnd() % (n - 9);
      const int k = rnd() % 6;
      std::vector<int32_t> d(k);
      // chain drafts: sometimes what the history says next (so the tail extends a real copy), sometimes noise
      for (int j = 0; j < k; ++j) d[j] = P + 1 + j < n && rnd() % 3 ? H[P + 1 + j] : (int32_t)(rnd() % alpha);
      const int maxm = 1 + rnd() % kMaxDrafts, minlen = (it % 5 == 0) ? 8 + rnd() % 20 : kOrder;
      // the unit as a decode step would have it at P: history up to P known, the grams that end before P indexed
      Store S2(n + 64, 22);
      S2.at_step(H, P);
      int32_t out[kMaxDrafts + 1];
      Match mt;
      const int m = propose(S2.u, P, d.data(), k, maxm, minlen, out, &mt);
      const auto want = ref_propose(H, P, d, k, maxm, minlen);
      const Ref rf = ref_find(H, P, d, k);
      ++tried;
      if (!want.empty()) ++found;
      if (m == (int)want.size() && std::equal(want.begin(), want.end(), out)) {
        check(true, "");
        if (rf.e >= 0) check(mt.e == rf.e && mt.len == rf.len, "match end and length equal the reference's", it);
      } else {
        // allowed only when another gram holds the tail's slot with a later end (a collision): then the answer is none
        const int slot = tab_slot_of(S2.u, H, P, d, k);
        const int held = (int)S2.tab[slot];
        const bool explained = m == 0 && held > rf.e;  // displaced by a later end of another gram
        check(explained, "proposal differs from the reference without a collision to explain it", it);
        if (explained) ++taken;
      }
    }
  }
  std::printf("random streams: %d lookups, %d with a reference proposal, %d answered none because a later gram held the slot\n",
              tried, found, taken);
  check(found > tried / 10, "the streams have copies to find (a test that finds none tests nothing)");
  check(taken * 50 < tried, "collisions at 2^22 are rare");

  // 2. a tiny table: forced collisions; the answer is none or a real occurrence (every kOrder tokens equal), never wrong
  int real = 0, none = 0;
  for (int it = 0; it < 3000; ++it) {
    const int n = 200 + rnd() % 1500;
    const auto H = stream(n, 3 + rnd() % 30, 40);
    Store S(n + 64, 4);
    for (int q = 0; q < 10; ++q) {
      const int P = 8 + rnd() % (n - 9);
      int32_t out[kMaxDrafts + 1];
      Match mt;
      S.at_step(H, P);
      const int m = propose(S.u, P, nullptr, 0, 7, kOrder, out, &mt);
      if (mt.e < 0) {
        ++none;
        check(m == 0, "no match, no tokens", it);
        continue;
      }
      ++real;
      bool eq = mt.e >= kOrder - 1 && mt.e < P;
      for (int i = 0; eq && i < kOrder; ++i) eq = H[mt.e - kOrder + 1 + i] == H[P - kOrder + 1 + i];
      check(eq, "a collided table returned a source that is not an occurrence of the tail", it);
      for (int c = 0; c < m; ++c) check(out[c] == H[mt.e + 1 + c], "proposed token is the one after the source", it);
    }
  }
  std::printf("tiny table: %d real matches, %d misses\n", real, none);
  check(real > 100 && none > 100, "the tiny table produces both hits and misses");

  // 3. a rewrite at a lower position: stale entries are misses; cleaned, the lookup equals the reference
  for (int it = 0; it < 1500; ++it) {
    const int n = 300 + rnd() % 1500, alpha = 2 + rnd() % 20;
    auto H = stream(n, alpha, 40);
    Store S(n + 400, 22), Sd(n + 400, 22);
    S.set(0, H);
    Sd.set(0, H);
    const int p = 20 + rnd() % (n - 40);
    const auto tail = stream(50 + rnd() % 300, alpha, 40);
    S.set(p, tail, false);  // stale entries stay
    Sd.set(p, tail, true);  // set_tokens' way: entries at ends >= p cleared
    std::vector<int32_t> H2(H.begin(), H.begin() + p);
    H2.insert(H2.end(), tail.begin(), tail.end());
    for (int q = 0; q < 6; ++q) {
      const int P = 8 + rnd() % ((int)H2.size() - 9);
      int32_t out[kMaxDrafts + 1];
      Match mt;
      S.u.len = (int)H2.size();
      const int m = propose(S.u, P, nullptr, 0, 7, kOrder, out, &mt);
      if (mt.e >= 0) {  // a hit is a real occurrence in the NEW history
        bool eq = mt.e < P;
        for (int i = 0; eq && i < kOrder; ++i) eq = H2[mt.e - kOrder + 1 + i] == H2[P - kOrder + 1 + i];
        check(eq, "stale entry taken as a source", it);
        for (int c = 0; c < m; ++c) check(out[c] == H2[mt.e + 1 + c], "stale: proposed token", it);
      }
    }
    // cleaned (set_tokens' way) then one decode step at the end: the lookup equals the reference
    {
      std::vector<int32_t> t2(tail.begin(), tail.end() - 1);
      Sd.set(p, t2, true);
      const int P = p + (int)t2.size();
      const int32_t row0 = tail[t2.size() - 1];
      append_step(Sd.u, P - 1, 1, &row0, tail.back());
      std::vector<int32_t> H3(H.begin(), H.begin() + p);
      H3.insert(H3.end(), tail.begin(), tail.end());
      int32_t out2[kMaxDrafts + 1];
      Match mt2;
      const int m2 = propose(Sd.u, P, nullptr, 0, 7, kOrder, out2, &mt2);
      const auto want = ref_propose(H3, P, {}, 0, 7, kOrder);
      const Ref rf = ref_find(H3, P, {}, 0);
      const bool same = m2 == (int)want.size() && std::equal(want.begin(), want.end(), out2);
      const bool displaced = m2 == 0 && (int)Sd.tab[tab_slot_of(Sd.u, H3, P, {}, 0)] > rf.e;
      check(same || displaced, "cleaned rewrite equals the reference", it);
    }
  }

  // 4. the row cap, the known history, an id that is not a token
  {
    std::vector<int32_t> H;
    for (int i = 0; i < 10; ++i) H.push_back(100 + i);  // 100..109
    for (int i = 0; i < 20; ++i) H.push_back(7);        // filler
    for (int i = 0; i < 10; ++i) H.push_back(100 + i);  // 100..109 again; the lookup is at the second 100..107
    Store S(200, 12);
    const int P = 30 + 7;                               // the tail 100..107 ends here
    S.at_step(H, P);
    int32_t out[16];
    Match mt;
    int m = propose(S.u, P, nullptr, 0, 7, kOrder, out, &mt);
    check(m == 7 && out[0] == 108 && out[1] == 109 && out[2] == 7 && out[6] == 7, "the source's continuation, capped at 7 rows", 0);
    check(mt.e == 7 && mt.len == 8, "match end and length", 0);
    m = propose(S.u, P, nullptr, 0, 1, kOrder, out, &mt);
    check(m == 1 && out[0] == 108, "row cap 1", 0);
    // the bare tail's own gram must not be its own source
    Store S3(200, 12);
    S3.set(0, std::vector<int32_t>(H.begin() + 10, H.begin() + P + 1));
    m = propose(S3.u, P - 10, nullptr, 0, 7, kOrder, out, &mt);
    check(m == 0 && mt.e < 0, "no earlier occurrence: no proposal, not itself", 0);
    // a token that is no id (an image position) ends the proposal and never keys a gram
    std::vector<int32_t> V = {1, 2, 3, 4, 5, 6, 7, 8, 9, -1, 11, 1, 2, 3, 4, 5, 6, 7, 8};
    Store S4(64, 8);
    S4.at_step(V, 18);
    m = propose(S4.u, 18, nullptr, 0, 7, kOrder, out, &mt);
    check(m == 1 && out[0] == 9, "proposal stops before the image position", 0);
    std::vector<int32_t> W = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    Store S5(64, 8);
    S5.set(0, W);
    m = propose(S5.u, 18, nullptr, 0, 7, kOrder, out, &mt);
    check(m == 0 && mt.e < 0, "a tail of image positions has no match", 0);
    // position 0..6: no tail yet
    m = propose(S.u, 5, nullptr, 0, 7, kOrder, out, &mt);
    check(m == 0, "a history shorter than the order", 0);
    // beyond the known history: P past len
    m = propose(S.u, S.u.len + 3, nullptr, 0, 7, kOrder, out, &mt);
    check(m == 0, "P beyond the history", 0);
    // chain drafts are part of the tail: with d = 108, the tail 101..108 follows the earlier 101..108 too
    Store S6(200, 12);
    S6.at_step(H, P);  // history ends ...106, 107 at P
    int32_t d1[1] = {108};
    m = propose(S6.u, P, d1, 1, 7, kOrder, out, &mt);
    check(mt.e == 8, "the draft extends the tail: the source ends at 108", 0);
    check(m >= 1 && out[0] == 109, "after the drafted 108 comes 109", 0);
    int32_t d2[1] = {55};
    m = propose(S6.u, P, d2, 1, 7, kOrder, out, &mt);
    check(m == 0 && mt.e < 0, "a draft the history never followed finds no copy", 0);
    // the minimum match length
    m = propose(S.u, P, nullptr, 0, 7, 12, out, &mt);
    check(m == 0 && mt.len == 8, "a match shorter than the minimum proposes nothing", 0);
  }

  // 5. append_step: rows then the bonus, the gram at the bonus waits one step
  {
    Store S(100, 10);
    std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10, 11, 12, 13, 5, 6, 7, 8, 9, 10, 11};
    S.set(0, prompt);  // len 16, grams indexed up to end 15
    // a step at pos0 = 15 (row 0 is the token already there, 11), two accepted drafts, the bonus 5 at 18
    int32_t rows[3] = {11, 12, 13};
    append_step(S.u, 15, 3, rows, 5);
    check(S.u.len == 19 && S.tok[15] == 11 && S.tok[16] == 12 && S.tok[17] == 13 && S.tok[18] == 5, "append wrote rows and bonus");
    int32_t out[8];
    Match mt;
    // P = 18 (the bonus): the bare tail is positions 11..18, whose earlier occurrence ends at 9
    const int m = propose(S.u, 18, nullptr, 0, 7, kOrder, out, &mt);
    std::vector<int32_t> H(S.tok.begin(), S.tok.begin() + 19);
    const auto want = ref_propose(H, 18, {}, 0, 7, kOrder);
    check(m == (int)want.size() && std::equal(want.begin(), want.end(), out), "after append equals the reference", 0);
    check(mt.e == 9, "the gram at the bonus is not indexed yet: the source is the earlier occurrence", 0);
    const int len0 = S.u.len;
    append_step(S.u, len0 + 5, 2, rows, 9);  // a hole before pos0: nothing is appended
    check(S.u.len == len0 && S.tok[len0 + 5] == 0, "a step with a hole before it appends nothing", 0);
  }

  // 6. the gate: survival, thresholds, ratio, marginal, monotone rows
  {
    const Table T = prior_table();
    for (int b = 0; b < kBuckets; ++b)
      for (int j = 1; j < kMaxDrafts; ++j) check(T.t[b][j] <= T.t[b][j - 1], "prior table is non-increasing along the rows");
    float step_ms[8] = {21.1f, 25.4f, 29.3f, 32.8f, 35.6f, 38.7f, 41.5f, 44.3f};
    float s[kMaxDrafts];
    // threshold: rows while survival >= thresh
    int n = gate_rows(0, 0.7f, step_ms, 1.f, 3.f, 2, 5, 0, T.t, s);
    check(n == 3 && s[2] >= 0.7f && s[3] < 0.7f, "threshold gate keeps the rows above it");
    n = gate_rows(0, 0.99f, step_ms, 0.9f, 2.5f, 3, 4, 0, T.t, s);
    check(n == 0, "a chain survival below the threshold keeps no copy row");
    n = gate_rows(0, 0.0f, step_ms, 1.f, 1.f, 0, 3, 3, T.t, s);
    check(n == 3, "a threshold of 0 keeps every proposed row");
    for (int j = 1; j < 3; ++j) check(s[j] <= s[j - 1], "survival held non-increasing");
    // a chain survival of 0.5 scales every row
    gate_rows(0, 0.f, step_ms, 0.5f, 1.f, 1, 3, 1, T.t, s);
    check(s[0] <= 0.5f * T.t[1][0] + 1e-6f, "row survival = chain survival x T");
    // ratio: a sure copy row pays (survival ~1 over a ~3.8 ms row), a hopeless one does not
    float sure[kBuckets][kMaxDrafts], dud[kBuckets][kMaxDrafts];
    for (int b = 0; b < kBuckets; ++b)
      for (int j = 0; j < kMaxDrafts; ++j) sure[b][j] = 0.99f, dud[b][j] = 0.02f;
    check(gate_rows(1, 0.f, step_ms, 1.f, 2.2f, 2, 4, 0, sure, s) == 4, "ratio gate takes sure rows");
    check(gate_rows(1, 0.f, step_ms, 1.f, 2.2f, 2, 4, 0, dud, s) == 0, "ratio gate drops hopeless rows");
    // marginal: row j needs survival >= thresh x its ms
    check(gate_rows(2, 0.1f, step_ms, 1.f, 2.2f, 2, 4, 0, sure, s) == 4, "marginal gate takes sure rows");
    check(gate_rows(2, 0.1f, step_ms, 1.f, 2.2f, 2, 4, 0, dud, s) == 0, "marginal gate drops hopeless rows");
  }

  // 7. the host's bounds: copy rows reach 7 drafts past the previous step's last row, off the chain's 5
  check(verify_reach(5, false) == 5, "off: the bounds as before");
  check(verify_reach(5, true) == 7, "on: the bounds widen to 7");
  check(kMaxDrafts == 7 && kOrder == 8, "constants");

  // 8. the arena plan: fits, degrades, never over
  {
    const int ctx[3] = {1 << 20, 1 << 17, 1 << 17};
    Plan p[3];
    size_t used = plan_units(ctx, 3, (size_t)512 << 20, p);
    check(used <= ((size_t)512 << 20) && p[0].cap == (1 << 20) && p[0].tab_log2 == 22, "512 MiB holds three units at a load of 1/4");
    used = plan_units(ctx, 3, (size_t)8 << 20, p);
    check(used <= ((size_t)8 << 20) && used > 0 && p[0].cap > 0, "a small arena shrinks the tables");
    check(p[0].tab_log2 < 22, "tables shrank");
    used = plan_units(ctx, 3, (size_t)1 << 20, p);
    check(used <= ((size_t)1 << 20), "a tiny arena is never overrun");
    used = plan_units(ctx, 3, 0, p);
    check(used == 0 && p[0].cap == 0 && p[1].cap == 0, "no arena: no unit");
    const int ctx16[16] = {1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20,
                           1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20};
    Plan q[16];
    used = plan_units(ctx16, 16, (size_t)512 << 20, q);
    check(used <= ((size_t)512 << 20) && used > 0, "16 units of 1M within 512 MiB (the arena's default)");
    std::printf("16 units of 1M positions in 512 MiB: mirror %d, table 2^%d, %zu MiB\n", q[0].cap, q[0].tab_log2, used >> 20);
  }

  // 9. the gate's table from a file: round trip, and malformed files are refused
  {
    const char* path = "/tmp/copy_match_test_table.txt";
    const Table P = prior_table();
    FILE* f = std::fopen(path, "w");
    for (int b = 0; b < kBuckets; ++b) {
      for (int j = 0; j < kMaxDrafts; ++j) std::fprintf(f, "%.9g ", P.t[b][j] * 0.9f);
      std::fprintf(f, "\n");
    }
    std::fclose(f);
    Table L{};
    check(load_table(path, &L) && std::abs(L.t[2][3] - P.t[2][3] * 0.9f) < 1e-6f, "a table file loads");
    f = std::fopen(path, "w");
    std::fprintf(f, "0.5 0.4 0.3\n");
    std::fclose(f);
    Table M = P;
    check(!load_table(path, &M) && M.t[0][0] == P.t[0][0], "a short table file is refused and changes nothing");
    f = std::fopen(path, "w");
    for (int i = 0; i < kBuckets * kMaxDrafts; ++i) std::fprintf(f, "%s ", i == 5 ? "1.5" : "0.5");
    std::fclose(f);
    check(!load_table(path, &M), "a survival above 1 is refused");
    check(!load_table("/nonexistent/table", &M), "a missing file is refused");
    std::remove(path);
  }

  // 7. set_plan (a prompt's tail on a mirror that holds the rest, server/pmirror.h): what is copied and the kernels' range; a tail
  // set with `whole` leaves the unit as the set of the whole history from 0 leaves it. Past the ring's cap a set keeps its last cap
  // tokens (copied from position `at`) and its length is the set's end.
  {
    auto is = [](SetPlan p, int copy, int from, int count, int at) { return p.copy == copy && p.from == from && p.count == count && p.at == at; };
    check(is(set_plan(0, 1000, 4096, false), 1000, 0, 1000, 0) && is(set_plan(0, 1000, 4096, true), 1000, 0, 1000, 0), "plan: a set from 0, either way");
    check(is(set_plan(700, 300, 4096, false), 300, 700, 300, 700), "plan: a plain set from 700: its own range");
    check(is(set_plan(700, 300, 4096, true), 300, 0, 1000, 700), "plan: a tail from 700: 300 copied, the kernels over [0, 1000)");
    check(is(set_plan(0, 5000, 4096, false), 4096, 0, 5000, 904), "plan: a set past the ring's cap: its last 4,096 tokens, the length 5,000");
    check(is(set_plan(4000, 1000, 4096, false), 1000, 4000, 1000, 4000), "plan: a plain set across the cap: all 1,000 copied, its own range");
    check(is(set_plan(4000, 1000, 4096, true), 1000, 0, 5000, 4000), "plan: a tail across the cap: all 1,000 copied, the kernels over [0, 5000)");
    check(is(set_plan(5000, 100, 4096, true), 100, 0, 5100, 5000), "plan: a tail past the cap: copied, the kernels over [0, 5100) (the whole prompt's set)");
    check(is(set_plan(5000, 100, 4096, false), 100, 5000, 100, 5000), "plan: a plain set past the cap is kept, not dropped");
    check(is(set_plan(100, 10000, 3000, true), 3000, 0, 10100, 7100), "plan: a tail longer than a cap of 3,000 (not a power of two): its last 3,000");
    check(set_plan(0, 100, 0, true).count == 0 && set_plan(0, 0, 4096, true).count == 0 && set_plan(-1, 5, 4096, true).count == 0 &&
              set_plan(10, -5, 4096, true).count == 0, "plan: no mirror, no tokens, a negative position or count: nothing");
    check(set_plan(2000000000, 2000000000, 4096, true).count == 0, "plan: an end past the ints: nothing, no overflow");
    int plain_differs = 0, cases = 0, past = 0, lowered = 0;
    for (int it = 0; it < 300; ++it) {
      const int cap = 600 + rnd() % 3000, lg = 8 + rnd() % 5, alpha = it % 3 ? 5000 : 12;
      Store X(cap, lg), Y(cap, lg), Z(cap, lg);  // the whole prompt every time; its tail with `whole`; its tail as a plain set
      const auto H1 = stream(200 + rnd() % (cap + 400), alpha, 40);
      for (Store* S : {&X, &Y, &Z}) apply_set(*S, 0, H1, false);
      check(same_unit(X, Y), "set 1: equal units", it);
      check(X.u.len == (int)H1.size() && lo(X.u) == std::max(0, (int)H1.size() - cap), "set 1: the length is the set's, the ring its last cap", it);
      // a reply: decode steps from the prompt's end (each: its rows, and the bonus after them)
      int pos = (int)H1.size();
      std::vector<int32_t> hist(H1.begin(), H1.begin() + pos);
      for (int st = rnd() % 12; st > 0; --st) {
        int32_t rows[8];
        const int count = 1 + rnd() % 7;
        for (int r = 0; r < count; ++r) rows[r] = r == 0 && pos > 0 && pos < (int)hist.size() ? hist[pos] : (int32_t)(rnd() % alpha);
        const int32_t bonus = rnd() % alpha;
        for (Store* S : {&X, &Y, &Z}) append_step(S->u, pos, count, rows, bonus);
        hist.resize(pos);
        hist.insert(hist.end(), rows, rows + count);
        hist.push_back(bonus);
        pos += count;
      }
      // the next prompt: the first c ids of the prompt before (c anywhere up to its end), or all of it, or everything the unit holds
      // (the prompt and the reply), then new ones
      const int kind = rnd() % 3, held = (int)H1.size();
      std::vector<int32_t> H2 = kind == 2 ? hist : std::vector<int32_t>(H1.begin(), H1.begin() + (kind == 1 ? held : (int)(rnd() % (held + 1))));
      const int c = (int)H2.size();
      const auto T = stream(1 + rnd() % 500, alpha, 40);
      H2.insert(H2.end(), T.begin(), T.end());
      int from = rnd() % (c + 1);  // the tail sent: from any position the mirror holds the prompt below
      // the ring's rule (pmirror::ring_from): the whole prompt's set leaves positions [need, n) in the ring, so a tail needs [need,
      // from) still held; where the ring gave one away (the history passed it by cap), the tail starts at need
      const int need = std::max(0, (int)H2.size() - cap);
      if (from > need && lo(Y.u) > need) from = need, ++lowered;
      past += (int)H2.size() > cap;
      apply_set(X, 0, H2, false);
      apply_set(Y, from, std::vector<int32_t>(H2.begin() + from, H2.end()), true);
      check(same_unit(X, Y), "a tail with `whole` leaves the unit of the whole prompt's set: length, ring, table", it);
      // the control: a tail that starts at the unit's length, as a plain set, is no rewrite: the table keeps what the unit held and
      // the gram that ends at the reply's last token is never indexed, so the unit is not the whole prompt's
      if (kind == 2 && c == Z.u.len && c > held && c < cap) {
        apply_set(Z, c, std::vector<int32_t>(H2.begin() + c, H2.end()), false);
        ++cases, plain_differs += !same_unit(X, Z);
      }
    }
    check(cases > 20 && plain_differs > cases / 2, "the control: a plain tail at the unit's end leaves another unit (else the comparison proves nothing)");
    std::printf("tails with whole: %d prompts past the ring's cap, %d tails lowered by the ring's rule\n", past, lowered);
    check(past > 30 && lowered > 5, "the tails reached past the cap, and some needed the ring's rule (a run that has none tests nothing)");
  }

  // 10. the ring past cap: a unit of C slots fed 4C and more positions (a prompt, then decode steps of 1..8 rows and the bonus), at
  // every step a lookup at the bonus. A source within the ring's window gives the plain history's drafts; a tail whose latest
  // occurrence lies before the window finds nothing; a match never reads below it.
  {
    long steps = 0, past_cap = 0, inwin = 0, inwin_eq = 0, outside = 0, outside_none = 0, coll = 0;
    for (int it = 0; it < 240; ++it) {
      const int C = it % 4 == 0 ? 61 : it % 4 == 1 ? 64 : it % 4 == 2 ? 257 : 1000;  // powers of two or not
      const int alpha = it % 3 ? 400 : 9;
      const auto T = stream_near(4 * C + 600, alpha, C / 2);
      Store S(C, 16);
      const int p0 = kOrder + rnd() % (it % 2 ? C / 2 : 2 * C);  // a prompt below the cap, or past it
      apply_set(S, 0, std::vector<int32_t>(T.begin(), T.begin() + p0), false);
      check(S.u.len == p0 && lo(S.u) == std::max(0, p0 - C), "ring: a set's length and window", it);
      while (S.u.len + 10 < (int)T.size()) {
        const int pos0 = S.u.len - 1, count = 1 + rnd() % 8;
        append_step(S.u, pos0, count, T.data() + pos0, T[pos0 + count]);
        const int P = S.u.len - 1, l = lo(S.u);
        ++steps, past_cap += P >= C;
        check(S.u.len == pos0 + count + 1 && l == std::max(0, S.u.len - C), "ring: a step's length and window", it);
        const int k = rnd() % 3 ? 0 : rnd() % 4;
        std::vector<int32_t> d(k);
        for (int j = 0; j < k; ++j) d[j] = rnd() % 4 ? T[P + 1 + j] : (int32_t)(rnd() % alpha);
        const int maxm = 1 + rnd() % kMaxDrafts;
        int32_t out[kMaxDrafts + 1];
        Match mt;
        const int m = propose(S.u, P, d.data(), k, maxm, kOrder, out, &mt);
        check(mt.e < 0 || mt.e - (kOrder - 1) >= l, "ring: a match never lies below the window", it);
        const Ref rw = ref_find_win(T, P, d, k, l), ra = ref_find(T, P, d, k);
        const bool same = rw.e >= 0 ? mt.e == rw.e && mt.len == rw.len : mt.e < 0;
        const bool displaced = mt.e < 0 && rw.e >= 0 && (int)S.tab[tab_slot_of(S.u, T, P, d, k)] > rw.e;  // a later gram took the slot
        check(same || displaced, "ring: the match equals the windowed reference's (or a later gram holds its slot)", it);
        coll += displaced;
        if (ra.e >= 0 && ra.e - (kOrder - 1) >= l) {  // the plain history's latest source is within the window: its drafts
          ++inwin;
          const auto want = drafts_after(T, P, ra.e, maxm);
          const bool eq = m == (int)want.size() && std::equal(want.begin(), want.end(), out) && mt.e == ra.e;
          inwin_eq += eq;
          check(eq || displaced, "ring: a source within the last C positions gives the plain history's drafts", it);
        } else if (ra.e >= 0) {  // its latest occurrence is older than the window: nothing
          ++outside, outside_none += m == 0 && mt.e < 0;
          check(m == 0 && mt.e < 0, "ring: a source older than the window gives no drafts", it);
        }
      }
    }
    std::printf("ring: %ld steps (%ld past the cap), %ld sources in the window (%ld drafts equal), %ld only older (%ld none), %ld displaced\n",
                steps, past_cap, inwin, inwin_eq, outside, outside_none, coll);
    check(past_cap > steps / 2 && inwin > 2000 && inwin_eq > inwin * 9 / 10, "ring: most steps past the cap, and copies found there");
    check(outside > 50, "ring: tails whose source is older than the window met (else the window's edge is untested)");
  }
  // 10b. a stale entry: the table names a gram the ring gave away, and its slots now hold the same tokens (refused by the bound)
  {
    const int C = 64;
    std::vector<int32_t> H(80);
    for (int i = 0; i < 80; ++i) H[i] = 1000 + i;              // distinct filler
    for (int i = 0; i < kOrder; ++i) H[i] = H[33 + i] = H[64 + i] = 500 + i;  // G at 0..7, 33..40 and 64..71 (slots 0..7 again)
    Store S(C, 12);
    apply_set(S, 0, std::vector<int32_t>(H.begin(), H.begin() + 71), false);  // positions [7, 71) held
    const int32_t row0 = H[70];
    append_step(S.u, 70, 1, &row0, H[71]);  // len 72, P = 71: the tail 64..71 is G; held [8, 72)
    check(lo(S.u) == 8 && tok_at(S.u, 71) == 507 && tok_at(S.u, 64) == 500, "stale: the ring holds G in slots 0..7 (positions 64..71)");
    int32_t out[kMaxDrafts + 1];
    Match mt;
    int m = propose(S.u, 71, nullptr, 0, 7, kOrder, out, &mt);
    check(mt.e == 40 && m == 7 && out[0] == H[41], "stale: the occurrence in the window (ends at 40) is found");
    const int slot = tab_slot_of(S.u, H, 71, {}, 0);
    S.tab[slot] = 7;  // an entry for G's first occurrence, whose slots now hold positions 64..71: the same tokens
    m = propose(S.u, 71, nullptr, 0, 7, kOrder, out, &mt);
    check(m == 0 && mt.e < 0, "stale: an entry into slots the ring gave away is refused (its tokens would compare equal)");
    // a rewind past the cap: a step below the end keeps held only what was held below it
    Store R(C, 12);
    std::vector<int32_t> L(200);
    for (int i = 0; i < 200; ++i) L[i] = 2000 + i;
    apply_set(R, 0, L, false);
    const int32_t rows[2] = {L[150], 7777};
    append_step(R.u, 150, 2, rows, 7778);  // len 153; positions [89, 136) hold 153..199's tokens in their slots
    check(R.u.len == 153 && lo(R.u) == 136 && tok_at(R.u, 140) == L[140] && tok_at(R.u, 151) == 7777, "rewind: the window is [136, 153)");
    check(!held(R.u, 135) && held(R.u, 136) && !held(R.u, 153), "rewind: positions under the old window are not held");
  }
  // 10c. below the cap the ring is the plain array: slot p is position p, nothing is cut, the table is a larger ring's
  {
    for (int it = 0; it < 50; ++it) {
      const auto H = stream(100 + rnd() % 900, 50, 30);
      Store A((int)H.size() + 1, 14), B(1 << 16, 14);
      apply_set(A, 0, H, false), apply_set(B, 0, H, false);
      check(lo(A.u) == 0 && A.tab == B.tab && std::equal(H.begin(), H.end(), A.tok.begin()), "below cap: the array of before", it);
    }
  }

  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}

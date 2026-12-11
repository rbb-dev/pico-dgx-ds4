// Copy drafting on a GB10 (the CMake target copy_kernel_test; one rank, no ring, no weights; allocations of a few MiB):
// the device's mirror, table and lookups against the host reference of model/copy.h, bit for bit. The device builds the
// table with parallel writers (atomicMax) where the host indexes in order: the tables must come out equal. Random
// streams, repetitive streams, a rewrite at a lower position, decode appends, lookups with chain drafts, and a prompt's
// tail set on a mirror that holds the rest (set_tokens' whole). Past the mirror's cap (a ring of its latest cap positions): sets
// longer than the cap, decode appends that wrap the ring, lookups there, a tail onto a wrapped ring; and the copies within the
// window are found (on 186142b, whose mirror stops at cap, the past-cap phase finds none and fails).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "common/check.h"
#include "model/copy_dev.h"

using namespace model::copy;

namespace {

uint64_t g_rng = 0xD1B54A32D192ED03ull;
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

std::vector<int32_t> stream(int n, int alpha, int phrase_p) {
  std::vector<int32_t> s;
  while ((int)s.size() < n) {
    if (s.size() > 20 && (int)(rnd() % 100) < phrase_p) {
      const int len = 8 + rnd() % 40, from = rnd() % (s.size() - 10);
      for (int i = 0; i < len && (int)s.size() < n && from + i < (int)s.size(); ++i)
        s.push_back(rnd() % 40 == 0 ? (int32_t)(rnd() % alpha) : s[from + i]);
    } else {
      s.push_back(rnd() % alpha);
    }
  }
  return s;
}

// the host's unit with the same shape as the device's
struct Host {
  std::vector<int32_t> tok;
  std::vector<uint32_t> tab;
  Unit u{};
  Host(const Unit& d) : tok(d.cap, 0), tab((size_t)d.mask + 1, 0) {
    u.tok = tok.data(), u.tab = tab.data(), u.mask = d.mask, u.cap = d.cap, u.len = 0;
  }
  // a plain set (Index::set_tokens without whole), in order on the host: the set's last cap tokens into the ring, then the
  // length, the base and the rewrite flag, the table cleared on a rewrite, the grams indexed
  void set(int pos0, const std::vector<int32_t>& t) {
    const int n = (int)t.size(), at = std::max(pos0, pos0 + n - u.cap);
    for (int p = at; p < pos0 + n; ++p) tok[p % u.cap] = t[p - pos0];
    const bool rewrite = pos0 < u.len;
    u.base = write_base(u, at);
    u.len = pos0 + n;
    if (rewrite) std::fill(tab.begin(), tab.end(), 0u);
    index_range(u, rewrite ? 0 : pos0, u.len - 1);
  }
  // the tokens of positions [max(0, len - cap), len), as tokens_copy reads them
  std::vector<int32_t> window() const {
    std::vector<int32_t> w;
    for (int p = std::max(0, u.len - u.cap); p < u.len; ++p) w.push_back(tok_at(u, p));
    return w;
  }
};

void same_state(const Index& ix, int unit, const Host& h, const char* what, int it) {
  const Unit d = ix.view(unit);
  check(d.len == h.u.len, what, it);
  check(lo(d) == lo(h.u), "the ring's window equals the host's", it);
  const auto tab = ix.table_copy(unit);
  check(tab == h.tab, "the table equals the host's", it);
  const auto tok = ix.tokens_copy(unit, h.u.len);
  check(tok == h.window(), "the mirror equals the host's", it);
}

}  // namespace

int main() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  {  // the plan degrades inside a small arena and the units get distinct blocks
    const int ctx[3] = {20000, 6000, 0};
    Index ix(ctx, 3, (size_t)4 << 20, s);
    const auto& p = ix.plan();
    check(p[0].cap == 20000 && p[1].cap == 6000 && p[2].cap == 0, "plan: caps");
    check(ix.bytes() <= ((size_t)4 << 20) && ix.bytes() > 0, "plan: within the arena");
    const Unit a = ix.view(0), b = ix.view(1);
    check(a.tok != b.tok && a.tab != b.tab && ix.view(2).cap == 0, "units have blocks of their own");
  }
  long total_q = 0, hits = 0;
  for (int it = 0; it < 60; ++it) {
    const int ctx[2] = {6000, 3000};
    Index ix(ctx, 2, (size_t)8 << 20, s);
    const int unit = it % 2;
    Host h(ix.view(unit));
    const int n = 200 + rnd() % 2500;
    const int alpha = it % 3 == 0 ? 3 + rnd() % 6 : 50 + rnd() % 1000;
    const auto H = stream(n, alpha, it % 2 ? 35 : 6);
    ix.set_tokens(unit, 0, n, H.data(), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    h.set(0, H);
    same_state(ix, unit, h, "set: the length", it);

    // decode appends: a step at pos0 = len - 1 with rows and a bonus, as spec.cu's kernels do it
    for (int st = 0; st < 12; ++st) {
      const int pos0 = h.u.len - 1, count = 1 + rnd() % 8;
      if (pos0 + count + 2 >= h.u.cap) break;
      std::vector<int32_t> rows(count);
      for (int r = 0; r < count; ++r) rows[r] = r == 0 ? h.tok[pos0] : (rnd() % 3 ? h.tok[std::max(0, pos0 - 20 + r)] : (int32_t)(rnd() % alpha));
      const int32_t bonus = rnd() % alpha;
      append_step(h.u, pos0, count, rows.data(), bonus);
      ix.append_on_device(unit, pos0, count, rows.data(), bonus, s);
    }
    same_state(ix, unit, h, "append: the length", it);

    // lookups with chain drafts
    std::vector<Index::Query> q;
    for (int i = 0; i < 300; ++i) {
      Index::Query x{};
      x.unit = unit;
      x.P = h.u.len - 1 - rnd() % 60;  // near the end, as a decode step is: a later gram would take a slot's entry from it
      x.k = rnd() % 3 ? 0 : rnd() % 6;
      for (int j = 0; j < x.k; ++j) x.d[j] = rnd() % 3 ? h.tok[std::min(h.u.len - 1, x.P + 1 + j)] : (int32_t)(rnd() % alpha);
      x.maxm = 1 + rnd() % 7;
      x.minlen = rnd() % 4 ? kOrder : kOrder + rnd() % 16;
      q.push_back(x);
    }
    std::vector<int32_t> out, counts, matches;
    ix.propose_on_device(q, out, counts, matches, s);
    for (size_t i = 0; i < q.size(); ++i) {
      int32_t want[kMaxDrafts];
      Match mt;
      const int m = propose(h.u, q[i].P, q[i].d, q[i].k, q[i].maxm, q[i].minlen, want, &mt);
      ++total_q;
      hits += m > 0;
      check(counts[i] == m && matches[3 * i] == mt.e && matches[3 * i + 1] == mt.len && matches[3 * i + 2] == mt.bucket,
            "device proposal's count and match equal the host's", it);
      check(std::equal(want, want + m, out.begin() + i * kMaxDrafts), "device proposal's tokens equal the host's", it);
    }

    // a decode step as the engine has it at P: the prompt H[0..P-1] set, one step appended (row 0 and the bonus), the
    // lookup at P: the table holds no gram that ends at or after P, so a copy in the history is found
    for (int rep = 0; rep < 6; ++rep) {
      const int P = 20 + rnd() % (n - 21);
      ix.set_tokens(unit, 0, P, H.data(), s);
      h.set(0, std::vector<int32_t>(H.begin(), H.begin() + P));
      const int32_t row0 = H[P - 1];
      append_step(h.u, P - 1, 1, &row0, H[P]);
      ix.append_on_device(unit, P - 1, 1, &row0, H[P], s);
      same_state(ix, unit, h, "step: the length", it);
      std::vector<Index::Query> q2;
      for (int i = 0; i < 4; ++i) {
        Index::Query x{};
        x.unit = unit, x.P = P, x.k = i == 0 ? 0 : rnd() % 4, x.maxm = 1 + rnd() % 7, x.minlen = kOrder;
        for (int j = 0; j < x.k; ++j) x.d[j] = rnd() % 4 ? H[std::min(n - 1, P + 1 + j)] : (int32_t)(rnd() % alpha);
        q2.push_back(x);
      }
      ix.propose_on_device(q2, out, counts, matches, s);
      for (size_t i = 0; i < q2.size(); ++i) {
        int32_t want[kMaxDrafts];
        Match mt;
        const int m = propose(h.u, P, q2[i].d, q2[i].k, q2[i].maxm, kOrder, want, &mt);
        ++total_q, hits += m > 0;
        check(counts[i] == m && matches[3 * i] == mt.e && matches[3 * i + 1] == mt.len, "step lookup equals the host's", it);
        check(std::equal(want, want + m, out.begin() + i * kMaxDrafts), "step lookup's tokens equal the host's", it);
      }
    }
    // the unit as the first phase left it is gone: the rewrite below starts from the whole history again
    ix.set_tokens(unit, 0, n, H.data(), s);
    h.set(0, H);

    // a rewrite at a lower position (a new request on the unit): the table made again
    const int p = 10 + rnd() % (h.u.len / 2);
    const auto T = stream(100 + rnd() % 800, alpha, 30);
    ix.set_tokens(unit, p, (int)T.size(), T.data(), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    h.set(p, T);
    same_state(ix, unit, h, "rewrite: the length", it);

    // a prompt's tail on a mirror that holds the rest (set_tokens' whole, server/pmirror.h): the next prompt keeps the first c
    // tokens the unit holds and goes on otherwise; only its tokens from `from` on are given, and the unit must come out as the
    // host's set of the whole prompt from 0: the length, the table, the mirror
    {
      const int c = rnd() % (h.u.len + 1), from = rnd() % (c + 1);
      std::vector<int32_t> H2(h.tok.begin(), h.tok.begin() + c);
      const auto T2 = stream(1 + rnd() % 900, alpha, 30);
      H2.insert(H2.end(), T2.begin(), T2.end());
      ix.set_tokens(unit, from, (int)H2.size() - from, H2.data() + from, s, true);
      CUDA_CHECK(cudaStreamSynchronize(s));
      h.set(0, H2);
      same_state(ix, unit, h, "a tail with whole: the length of the whole prompt's set", it);
    }
  }
  std::printf("%ld lookups compared, %ld with a proposal\n", total_q, hits);
  check(hits > 300, "the streams have copies to find (a test that finds none tests nothing)");

  // Past the cap: a unit of 3,000 positions (not a power of two) fed 3 to 4 times that, by a long set and by decode appends that wrap
  // the ring; the device against the host after each phase, and lookups at the end of the history, whose copies come from the last
  // 1,000 positions (within the window): they must be found.
  long past_q = 0, past_hits = 0;
  for (int it = 0; it < 12; ++it) {
    const int ctx[2] = {3000, 6000};
    Index ix(ctx, 2, (size_t)8 << 20, s);
    const int unit = 0, cap = ix.view(unit).cap;
    Host h(ix.view(unit));
    // text whose copies come from the last 1,000 positions
    std::vector<int32_t> H;
    const int n = 3 * cap + (int)(rnd() % cap);
    while ((int)H.size() < n + 2000) {
      if (H.size() > 1100 && rnd() % 3 == 0) {
        const int from = (int)H.size() - 20 - (int)(rnd() % 980), len = 16 + rnd() % 48;
        for (int i = 0; i < len; ++i) H.push_back(H[from + i]);
      } else {
        H.push_back((int32_t)(rnd() % 3000));
      }
    }
    const int p0 = it % 2 ? cap / 2 : 2 * cap + (int)(rnd() % cap);  // the prompt: within the cap, or past it
    ix.set_tokens(unit, 0, p0, H.data(), s);
    h.set(0, std::vector<int32_t>(H.begin(), H.begin() + p0));
    CUDA_CHECK(cudaStreamSynchronize(s));
    same_state(ix, unit, h, "past cap, a set: the length", it);
    // decode appends until the history is past n: the ring wraps
    while (h.u.len < n) {
      const int pos0 = h.u.len - 1, count = 1 + rnd() % 8;
      append_step(h.u, pos0, count, H.data() + pos0, H[pos0 + count]);
      ix.append_on_device(unit, pos0, count, H.data() + pos0, H[pos0 + count], s);
    }
    same_state(ix, unit, h, "past cap, appends: the length", it);
    check(h.u.len > cap && lo(h.u) == h.u.len - cap, "past cap: the history is past the cap, the ring holds its last cap", it);
    std::vector<Index::Query> q;
    for (int i = 0; i < 200; ++i) {
      Index::Query x{};
      x.unit = unit;
      x.P = h.u.len - 1 - rnd() % 40;
      x.k = rnd() % 3 ? 0 : rnd() % 5;
      for (int j = 0; j < x.k; ++j) x.d[j] = rnd() % 3 ? H[x.P + 1 + j] : (int32_t)(rnd() % 3000);
      x.maxm = 1 + rnd() % 7, x.minlen = kOrder;
      q.push_back(x);
    }
    std::vector<int32_t> out, counts, matches;
    ix.propose_on_device(q, out, counts, matches, s);
    for (size_t i = 0; i < q.size(); ++i) {
      int32_t want[kMaxDrafts];
      Match mt;
      const int m = propose(h.u, q[i].P, q[i].d, q[i].k, q[i].maxm, q[i].minlen, want, &mt);
      ++past_q, past_hits += m > 0;
      check(counts[i] == m && matches[3 * i] == mt.e && matches[3 * i + 1] == mt.len, "past cap: the device's lookup equals the host's", it);
      check(std::equal(want, want + m, out.begin() + i * kMaxDrafts), "past cap: the device's drafts equal the host's", it);
      check(mt.e < 0 || mt.e - (kOrder - 1) >= lo(h.u), "past cap: a source lies within the window", it);
      for (int c = 0; c < m; ++c) check(want[c] == H[mt.e + 1 + c], "past cap: a draft is the history's token after the source", it);
    }
    // a prompt's tail onto the wrapped ring (set_tokens' whole): the history up to c kept, new text after; sent from where the ring
    // still holds every position the whole prompt's set leaves in it (pmirror::ring_from), the unit equals the host's whole set
    {
      const int c = h.u.len - (int)(rnd() % 50);
      std::vector<int32_t> H2(H.begin(), H.begin() + c);
      for (int i = 0, m = 1 + rnd() % 900; i < m; ++i) H2.push_back((int32_t)(rnd() % 3000));
      const int need = std::max(0, (int)H2.size() - cap);
      int from = c - (int)(rnd() % 200);
      if (from > need && lo(h.u) > need) from = need;
      ix.set_tokens(unit, from, (int)H2.size() - from, H2.data() + from, s, true);
      CUDA_CHECK(cudaStreamSynchronize(s));
      h.set(0, H2);
      same_state(ix, unit, h, "past cap, a tail with whole: the length of the whole prompt's set", it);
    }
  }
  std::printf("past the cap: %ld lookups compared, %ld with a proposal\n", past_q, past_hits);
  // past the cap the ring finds copies at the text's own rate (at least half the rate below the cap; this test's random text has
  // few copies anywhere: ~3 % of lookups); 186142b's mirror stops at cap and finds none
  check(past_hits > 0 && past_hits * total_q * 2 >= hits * past_q,
        "past the cap: copies within the window are found at the below-cap rate (186142b's mirror stops at cap and finds none)");
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}

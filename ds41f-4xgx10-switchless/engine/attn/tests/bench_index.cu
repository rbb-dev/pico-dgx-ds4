// The decode indexer's dense scans (every rank scans every position, one launch per index layer), timed
// per launch at the given contexts: rows 1 and 6, ratio 2 without the pool (layers 2, 8, 14) and ratio 1
// with it (layer 20), scan sized for the context's 4096-position bucket as a captured step is. index_fused
// (a CTA per 2048 positions and row) and index_dense (what the runner launches), and index_fused's parts as
// the separate kernels (q prep, scores, the selections). Random keys and queries (fill.cuh); every timed
// launch follows an L2 flush (a read of 4x its size). Checks each selection against a host top-k of its
// keys, and index_dense's outputs against index_fused's. --sessions: the rows split into that many sessions
// (batching: consecutive rows, each session's keys in a slot of its own, all at the context; slots in reverse
// order), through a slot table; the separate kernels take one session, so only fused and dense are timed.
// --table: a slot table for one session too (B2's steps pass one): the slotted kernels at S=1.
// A case that differs (a DIFFERENT) keeps its outputs for a diagnosis afterwards: the first row whose
// selections differ between the kernels or from a host top-k, its keys and selections from both kernels and the
// host top-k of each one's keys, with the case's fill seed (its data), in DIR/bench_index_<context>_<rows>_<sessions>_
// <kind>_seed<N>/ (.npy, meta.txt). --dump DIR (default .); --keep-all: every case's (a test of the dump);
// --seed0 N: the fills from seed N (one case alone on another run's data: its seed and the same arguments).
// --equal: every position of a row scores the same, so the whole scan falls in one histogram bin and the
// selection is the first positions (ties to the lowest): the case that fills a CTA's packed counters.
// --split P: also the decode scan SPLIT by positions over P ranks, against index_dense (what the runner
// launches): this rank's part 0 by index_fused (IndexScan part 0 of P), the other P - 1 parts' candidate lists made once
// (what the all-gather would deliver), then index_merge2 over the P lists. Printed per case: the split's own scan (part), the
// merge, the two in one stream (split), and whether the merged selections equal the whole scan's (index_dense's: positions and
// keys, the pool's blocks too). The all-gather itself is not in this bench (a collective stand-in costs what it is set to).
// --part dense|fused|both (with --split; default fused): what scans each rank's part. fused: index_fused's
// part; dense: the same index_dense kernel the whole scan uses, on the part (index_dense's part/nparts: the part's keys and
// block maxima from 0, the selections' positions the whole scan's), then the same index_merge2.
// --sweep (P ranks, default 4; --split P sets it; --rows default 1,6 (up to 16); --sessions default 1 (the rows split into that many
// sessions through a slot table: the dense part with a slot table, each session split by its own length); --kinds default 1: ratio 1 with the pool, layer 20, whose
// scan is the context's length; contexts default 65536 ... 4194304): per context, rows and ties (off: random keys; on: --equal's
// one score for every key, one histogram bin) the whole scan (index_dense), the split with fused parts and the split with dense
// parts (part 0 + merge in one stream, as --split's split column), each the median (or --iqm) of launches after an L2 flush,
// 'whole 1st': the whole scan timed right after the case is built, before the host checks and the split's buffers; 'whole': timed after them.
// whether each split's merged picks equal the whole scan's (positions and keys, the pool's too; the whole scan against index_fused
// and a host top-k too), and the fastest of the three whose picks are equal. Exit 1 when any picks differ.
// --stride N: the score buffers' keys a row (keys_stride; block maxima N / 8) at least N, as the engine's window level sizes
// them whatever the step's context (model window.cu scan_stride_of: 1,048,576 at factor 16, 2,097,152 at 32, 4,194,304 at 64); past
// 1,048,576 index_dense takes its wide instance (indexer.cu dense_kernel). Default: the context's scan.
//   bench_index [--iters N] [--iqm] [--rows 1,6] [--sessions 1,4] [--table] [--equal] [--split P] [--part dense|fused|both]
//               [--sweep] [--dump DIR] [--seed0 N] [--stride N] ctx...
#include <algorithm>
#include <filesystem>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "attn/attn.h"
#include "fill.cuh"
#include "testutil.h"

using namespace attn_test;

namespace {

constexpr int kTopk = 512, kPool = 2048, kBucket = 4096;
cudaStream_t g_s;
int g_iters = 30, g_bad = 0;
bool g_iqm = false;  // --iqm: report the interquartile mean (the timer ticks every ~2 us)
bool g_table = false;  // --table: a slot table for one session too
int g_split = 0;
int g_part = 0;        // --part: 0 fused, 1 dense, 2 both (what scans a split's part)
bool g_sweep = false;  // --sweep       // --split P: the decode scan split by positions over P ranks (P >= 2), timed and compared
bool g_equal = false;  // --equal: every key of a row scores the same (one bin holds the whole scan: the counters' limit)
int g_stride = 0;      // --stride: the score buffers' keys a row, at least (the engine's window level)
std::string g_dump = ".";  // --dump: where a case that differs keeps its outputs
bool g_keep_all = false;   // --keep-all: every case keeps them
Dev<uint8_t> g_flush;
Dev<uint32_t> g_sink;

// reads the flush buffer: the L2 then holds clean lines only, as in a step, where weights stream through
// (a memset would leave it dirty, and the timed kernel would pay for the write-backs)
__global__ void flush_kernel(const uint4* p, size_t n, uint32_t* sink) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = p[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) *sink = acc;
}

// One launch's outputs (keys, block maxima, selections), copied when it is done
struct Out {
  std::vector<uint16_t> keys, bkeys, tkey, pkey;
  std::vector<int> top, pl;
};

struct Case {
  int rows, ratio, ctx, max_scan, kstride, sessions, cap;
  // Whether the launches read the keys through the slot table (as fused/dense are given it below), and then the entry of a row's
  // scan position 0: the selections are pool entries, its session's region s * cap onward (identity lists, ChunkLists), so a
  // host top-k of the row's own keys is compared after this base is added (0 for one session without --table: positions).
  bool slotted() const { return (sessions > 1 || g_table) && rows <= attn::kMaxDecodeRows; }
  int base(int r, const std::vector<int>& hs) const { return slotted() ? hs[(size_t)r] * cap : 0; }
  ChunkLists lists;  // the sessions' identity rows (each session's keys cap entries, whole chunks)
  bool pool, blk;  // blk: the Reindex layers' scan of layer 20's pool (ratio 1)
  Dev<int> pos, top, pl, counters, blocks, slot;
  Dev<float2> tab;
  Dev<uint8_t> ik_k, ik_sc, q;
  Dev<uint16_t> iq, keys, bkeys, tkey, pkey;
  Dev<float> wp, qw;
  Dev<uint32_t> qsc, scratch;
  Case(int rows_, int ratio_, int ctx_, bool pool_, bool blk_ = false, int sessions_ = 1)
      : rows(rows_), ratio(ratio_), ctx(ctx_), sessions(sessions_), pool(pool_), blk(blk_) {
    const int bucket = (ctx + kBucket - 1) / kBucket * kBucket;  // the step's last position is ctx - 1
    max_scan = blk ? kPool * 8 : bucket / ratio;
    kstride = (std::max(max_scan, blk ? 0 : g_stride) + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;
    const int rs = rows / sessions;  // rows per session
    std::vector<int> h(rows), hs(rows);
    for (int r = 0; r < rows; ++r) h[r] = ctx - rs + r % rs, hs[r] = sessions - 1 - r / rs;
    pos = Dev<int>(h.data(), h.size());
    slot = Dev<int>(hs.data(), hs.size());
    tab = Dev<float2>((size_t)(ctx + 1) * 32);
    attn::rope_table_build(tab.p, ctx + 1, true, g_s);
    cap = whole_chunks(bucket / ratio + 64) * attn::kChunkEntries;  // whole chunks: identity rows read the sessions
    lists = ChunkLists(sessions, cap / attn::kChunkEntries);
    ik_k = Dev<uint8_t>((size_t)cap * 64 * sessions);
    ik_sc = Dev<uint8_t>((size_t)cap * 4 * sessions);
    iq = Dev<uint16_t>((size_t)rows * attn::kIdxHeads * attn::kIdxDim);
    wp = Dev<float>((size_t)rows * attn::kIdxHeads);
    fill::u8(ik_k, 0xFF, 0);
    fill::u8(ik_sc, 7, 120);
    fill::bf16(iq, 2.f);
    fill::f32(wp, 1.f);
    if (g_equal) {  // one key value, one scale: every position of a row scores the same
      fill::u8(ik_k, 0, 0x22);
      fill::u8(ik_sc, 0, 127);
    }
    keys = Dev<uint16_t>((size_t)rows * kstride);
    bkeys = Dev<uint16_t>((size_t)rows * kstride / 8);
    top = Dev<int>((size_t)rows * kTopk);
    tkey = Dev<uint16_t>((size_t)rows * kTopk);
    pl = Dev<int>((size_t)rows * kPool);
    pkey = Dev<uint16_t>((size_t)rows * kPool);
    counters = Dev<int>(std::max(rows, attn::kMaxDecodeRows));
    scratch = Dev<uint32_t>(attn::index_dense_scratch() / 4);
    q = Dev<uint8_t>((size_t)rows * attn::kIdxHeads * 64);
    qsc = Dev<uint32_t>((size_t)rows * attn::kIdxHeads);
    qw = Dev<float>((size_t)rows * attn::kIdxHeads);
    if (blk) {  // each row's pool: ascending distinct blocks it can see, -1 padded
      std::mt19937 rng(ctx + rows);
      std::vector<int> hb((size_t)rows * kPool, -1);
      for (int r = 0; r < rows; ++r) {
        const int nb = (h[r] + 1 + 7) / 8;
        std::vector<int> all(nb);
        for (int b = 0; b < nb; ++b) all[b] = b;
        std::shuffle(all.begin(), all.end(), rng);
        const int k = std::min(nb, kPool);
        std::sort(all.begin(), all.begin() + k);
        for (int i = 0; i < k; ++i) hb[(size_t)r * kPool + i] = all[i];
      }
      blocks = Dev<int>(hb.data(), hb.size());
    }
    CUDA_CHECK(cudaStreamSynchronize(g_s));
  }
  attn::IndexScan scan() const {
    attn::IndexScan s{};
    if (blk) s.blocks = blocks.p, s.nblocks = kPool;
    return s;
  }
  attn::IndexKeys ik() const {
    attn::IndexKeys k{ik_k.p, ik_sc.p, 0};
    k.list = lists.d.p, k.list_stride = lists.len;
    if (slotted()) k.slot = slot.p;
    return k;
  }
  void fused() {
    attn::IndexSel t{kTopk, top.p, tkey.p, kTopk}, ps{};
    if (pool) ps = attn::IndexSel{kPool, pl.p, pkey.p, kPool};
    attn::index_fused(iq.p, wp.p, pos.p, tab.p, rows, ratio, ik(), scan(), max_scan, keys.p, kstride,
                      pool ? bkeys.p : nullptr, kstride / 8, t, ps, counters.p, false, g_s);
  }
  void dense() {
    attn::IndexSel t{kTopk, top.p, tkey.p, kTopk}, ps{};
    if (blk) {
      attn::index_dense_blocks(iq.p, wp.p, pos.p, tab.p, rows, ratio, ik(), blocks.p, kPool, keys.p, kstride, t,
                               scratch.p, false, g_s);
      return;
    }
    if (pool) ps = attn::IndexSel{kPool, pl.p, pkey.p, kPool};
    attn::index_dense(iq.p, wp.p, pos.p, tab.p, rows, ratio, ik(), max_scan, keys.p, kstride, bkeys.p,
                      kstride / 8, t, ps, scratch.p, false, g_s);
  }
  // ---- --split P: part 0 of P on this rank, the others' candidate lists from one earlier launch each, then the merge
  Dev<int> c_pos, c_ppos, m_top, m_pl;
  Dev<uint16_t> c_key, c_pkey, m_tkey, m_pkey;
  int P = 0, part_scan = 0;
  void split_init(int P_) {
    P = P_;
    part_scan = ((max_scan + P - 1) / P + 63) / 64 * 64;
    c_pos = Dev<int>((size_t)rows * P * kTopk);
    c_key = Dev<uint16_t>((size_t)rows * P * kTopk);
    m_top = Dev<int>((size_t)rows * kTopk);
    m_tkey = Dev<uint16_t>((size_t)rows * kTopk);
    if (pool) {
      c_ppos = Dev<int>((size_t)rows * P * kPool);
      c_pkey = Dev<uint16_t>((size_t)rows * P * kPool);
      m_pl = Dev<int>((size_t)rows * kPool);
      m_pkey = Dev<uint16_t>((size_t)rows * kPool);
    }
  }
  void part(int part_i, bool dense_part = false) {  // one part's scan, its candidates into list slot part_i of every row
    attn::IndexScan sc;
    sc.part = part_i;
    sc.nparts = P;
    attn::IndexSel t{kTopk, c_pos.p + (size_t)part_i * kTopk, c_key.p + (size_t)part_i * kTopk, P * kTopk}, ps{};
    if (pool) ps = attn::IndexSel{kPool, c_ppos.p + (size_t)part_i * kPool, c_pkey.p + (size_t)part_i * kPool, P * kPool};
    if (dense_part) {
      attn::index_dense(iq.p, wp.p, pos.p, tab.p, rows, ratio, ik(), part_scan, keys.p, kstride, bkeys.p, kstride / 8, t, ps,
                        scratch.p, false, g_s, -1, part_i, P);
      return;
    }
    attn::index_fused(iq.p, wp.p, pos.p, tab.p, rows, ratio, ik(), sc, part_scan, keys.p, kstride, pool ? bkeys.p : nullptr,
                      kstride / 8, t, ps, counters.p, false, g_s);
  }
  void others(bool dense_part = false) {
    for (int i = 1; i < P; ++i) part(i, dense_part);
  }
  void merge() {
    attn::IndexSel t{kTopk, m_top.p, m_tkey.p, kTopk}, ps{};
    if (pool) ps = attn::IndexSel{kPool, m_pl.p, m_pkey.p, kPool};
    attn::index_merge2(rows, c_pos.p, c_key.p, P * kTopk, t, c_ppos.p, c_pkey.p, P * kPool, ps, false, g_s);
  }
  // 0: the merged selections equal the whole scan's (d: index_dense's outputs, host copies), else the number of rows that differ
  int split_diff(const Out& d) const {
    CUDA_CHECK(cudaStreamSynchronize(g_s));
    const auto top = m_top.host(), pl = pool ? m_pl.host() : std::vector<int>();
    const auto tkey = m_tkey.host(), pkey = pool ? m_pkey.host() : std::vector<uint16_t>();
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
      bool same = std::equal(top.begin() + (size_t)r * kTopk, top.begin() + (size_t)(r + 1) * kTopk, d.top.begin() + (size_t)r * kTopk) &&
                  std::equal(tkey.begin() + (size_t)r * kTopk, tkey.begin() + (size_t)(r + 1) * kTopk, d.tkey.begin() + (size_t)r * kTopk);
      if (pool)
        same = same && std::equal(pl.begin() + (size_t)r * kPool, pl.begin() + (size_t)(r + 1) * kPool, d.pl.begin() + (size_t)r * kPool) &&
               std::equal(pkey.begin() + (size_t)r * kPool, pkey.begin() + (size_t)(r + 1) * kPool, d.pkey.begin() + (size_t)r * kPool);
      bad += !same;
    }
    return bad;
  }
  attn::IndexQ iqd() { return attn::IndexQ{q.p, qsc.p, qw.p}; }
  void q_prep() { attn::index_q_prep(iq.p, wp.p, pos.p, tab.p, iqd(), nullptr, rows, g_s); }
  void score() {
    attn::index_score(iqd(), pos.p, rows, ratio, ik(), scan(), max_scan, keys.p, kstride,
                      pool ? bkeys.p : nullptr, kstride / 8, g_s);
  }
  void topk() {
    attn::index_topk(keys.p, kstride, pos.p, rows, ratio, scan(), max_scan, false, kTopk, top.p, tkey.p,
                     kTopk, g_s);
  }
  void separate() {  // q prep, scores, selections: the path for many rows
    q_prep();
    score();
    topk();
    if (pool) pool_topk();
  }
  void pool_topk() {
    attn::index_topk(bkeys.p, kstride / 8, pos.p, rows, ratio, attn::IndexScan{}, max_scan, true, kPool, pl.p, pkey.p,
                     kPool, g_s);
  }
  Out out() const {
    CUDA_CHECK(cudaStreamSynchronize(g_s));
    return Out{keys.host(), bkeys.host(), tkey.host(), pkey.host(), top.host(), pl.host()};
  }
};

// torch.topk's choice over one row's keys (0 = no candidate): the kmax highest, ties to the lower scan index,
// in ascending scan order
std::vector<int> ref_topk(const uint16_t* keys, int n, int kmax) {
  std::vector<int> idx;
  for (int i = 0; i < n; ++i)
    if (keys[i]) idx.push_back(i);
  const int k = std::min<int>(kmax, (int)idx.size());
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return keys[a] != keys[b] ? keys[a] > keys[b] : a < b; });
  idx.resize(k);
  std::sort(idx.begin(), idx.end());
  return idx;
}

template <class T>
void npy_save(const std::string& path, const T* p, size_t n) {
  std::string h = std::string("{'descr': '") + (sizeof(T) == 2 ? "<u2" : "<i4") +
                  "', 'fortran_order': False, 'shape': (" + std::to_string(n) + ",), }";
  h += std::string((64 - (10 + h.size() + 1) % 64) % 64, ' ') + "\n";  // the data 64-byte aligned
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) die("bench_index: cannot write %s", path.c_str());
  const uint16_t hl = (uint16_t)h.size();
  std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
  std::fwrite(&hl, 2, 1, f);
  std::fwrite(h.data(), 1, h.size(), f);
  std::fwrite(p, sizeof(T), n, f);
  std::fclose(f);
}

// A case's outputs from the fused (f) and the dense or separate (d) launches, for a diagnosis afterwards: the
// first row whose keys or selections differ between them, or whose selections are not a host top-k of the
// launch's own keys (as check() takes it; block scans: positions through the row's blocks). Its keys,
// selections (positions and keys) and the host top-k of each one's keys, the pool's alike, the row's blocks,
// and meta.txt (the arguments that make the case again: its seed, context, rows, sessions, kind; the row).
void keep(const Case& c, int kind, uint32_t seed, const Out& f, const Out& d) {
  const int n = c.blk ? kPool * 8 : c.ctx / c.ratio, nb = (n + 7) / 8, ks = c.kstride, bs = c.kstride / 8;
  const std::vector<int> bl = c.blk ? c.blocks.host() : std::vector<int>(), hs = c.slot.host();
  auto host_top = [&](const std::vector<uint16_t>& keys, int stride, int r, int len, int kmax, int base) {  // base: check()'s
    const std::vector<int> w = ref_topk(&keys[(size_t)r * stride], len, kmax);
    std::vector<int> p(kmax, -1);
    for (size_t i = 0; i < w.size(); ++i) {
      const int b = c.blk ? bl[(size_t)r * kPool + w[i] / 8] : 0;
      p[i] = !c.blk ? w[i] + base : b < 0 ? -1 : b * 8 + w[i] % 8;
    }
    return p;
  };
  auto part = [](const auto& v, size_t at, size_t len) {
    return std::vector<typename std::decay_t<decltype(v)>::value_type>(v.begin() + at, v.begin() + at + len);
  };
  auto row_bad = [&](int r) {
    bool bad = part(f.keys, (size_t)r * ks, n) != part(d.keys, (size_t)r * ks, n) ||
               part(f.top, (size_t)r * kTopk, kTopk) != part(d.top, (size_t)r * kTopk, kTopk) ||
               part(f.tkey, (size_t)r * kTopk, kTopk) != part(d.tkey, (size_t)r * kTopk, kTopk) ||
               host_top(f.keys, ks, r, n, kTopk, c.base(r, hs)) != part(f.top, (size_t)r * kTopk, kTopk) ||
               host_top(d.keys, ks, r, n, kTopk, c.base(r, hs)) != part(d.top, (size_t)r * kTopk, kTopk);
    if (c.pool)
      bad = bad || part(f.bkeys, (size_t)r * bs, nb) != part(d.bkeys, (size_t)r * bs, nb) ||
            part(f.pl, (size_t)r * kPool, kPool) != part(d.pl, (size_t)r * kPool, kPool) ||
            part(f.pkey, (size_t)r * kPool, kPool) != part(d.pkey, (size_t)r * kPool, kPool) ||
            host_top(f.bkeys, bs, r, nb, kPool, 0) != part(f.pl, (size_t)r * kPool, kPool) ||
            host_top(d.bkeys, bs, r, nb, kPool, 0) != part(d.pl, (size_t)r * kPool, kPool);
    return bad;
  };
  int r = 0;
  while (r + 1 < c.rows && !row_bad(r)) ++r;
  const std::string dir = g_dump + "/bench_index_" + std::to_string(c.ctx) + "_" + std::to_string(c.rows) + "_" +
                          std::to_string(c.sessions) + "_" + std::to_string(kind) + "_seed" + std::to_string(seed);
  std::filesystem::create_directories(dir);
  for (int w = 0; w < 2; ++w) {
    const Out& o = w ? d : f;
    const std::string pre = dir + (w ? "/dense_" : "/fused_");
    npy_save(pre + "keys.npy", &o.keys[(size_t)r * ks], n);
    npy_save(pre + "top.npy", &o.top[(size_t)r * kTopk], kTopk);
    npy_save(pre + "tkey.npy", &o.tkey[(size_t)r * kTopk], kTopk);
    const std::vector<int> h = host_top(o.keys, ks, r, n, kTopk, c.base(r, hs));
    npy_save(pre + "host_top.npy", h.data(), h.size());
    if (c.pool) {
      npy_save(pre + "bkeys.npy", &o.bkeys[(size_t)r * bs], nb);
      npy_save(pre + "pool.npy", &o.pl[(size_t)r * kPool], kPool);
      npy_save(pre + "pkey.npy", &o.pkey[(size_t)r * kPool], kPool);
      const std::vector<int> hp = host_top(o.bkeys, bs, r, nb, kPool, 0);
      npy_save(pre + "host_pool.npy", hp.data(), hp.size());
    }
  }
  if (c.blk) npy_save(dir + "/blocks.npy", &bl[(size_t)r * kPool], kPool);
  FILE* m = std::fopen((dir + "/meta.txt").c_str(), "w");
  if (!m) die("bench_index: cannot write %s/meta.txt", dir.c_str());
  std::fprintf(m, "--seed0 %u --rows %d --sessions %d --kinds %d%s %d\nrow %d (%s), scan keys %d; fused_*: index_fused, "
               "dense_*: %s\n", seed, c.rows, c.sessions, kind, g_table ? " --table" : "", c.ctx, r,
               row_bad(r) ? "differs" : "every row agrees", n,
               c.rows > attn::kMaxDecodeRows ? "the separate kernels" : c.blk ? "index_dense_blocks" : "index_dense");
  std::fclose(m);
  std::printf("    kept: row %d's outputs in %s\n", r, dir.c_str());
}

// the selections of the last launch against ref_topk of its own keys; returns the rows that differ
int check(const Case& c) {
  CUDA_CHECK(cudaStreamSynchronize(g_s));
  if (c.blk) return 0;  // fused_tests checks block scans
  const auto keys = c.keys.host(), bkeys = c.bkeys.host(), tkey = c.tkey.host(), pkey = c.pkey.host();
  const auto top = c.top.host(), pl = c.pl.host(), hs = c.slot.host();
  const int n = c.ctx / c.ratio, nb = (n + 7) / 8;  // the last row sees the most
  int bad = 0;
  for (int r = 0; r < c.rows; ++r) {
    bool ok = true;
    auto sel = [&](const uint16_t* k, int len, int kmax, const int* out, const uint16_t* okey, int base) {
      const std::vector<int> want = ref_topk(k, len, kmax);
      for (int i = 0; i < kmax; ++i) {
        const int p = i < (int)want.size() ? want[i] : -1;
        const uint16_t v = i < (int)want.size() ? k[p] : 0;
        if (out[i] != (p < 0 ? -1 : p + base) || okey[i] != v) ok = false;  // a slotted row's picks are pool entries: + its base
      }
    };
    sel(&keys[(size_t)r * c.kstride], n, kTopk, &top[(size_t)r * kTopk], &tkey[(size_t)r * kTopk], c.base(r, hs));
    if (c.pool) sel(&bkeys[(size_t)r * c.kstride / 8], nb, kPool, &pl[(size_t)r * kPool], &pkey[(size_t)r * kPool], 0);
    bad += !ok;
  }
  return bad;
}

// median time of f in microseconds, each launch after an L2 flush
template <class F>
double time_us(F&& f) {
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<double> t;
  for (int i = 0; i < g_iters + 2; ++i) {
    flush_kernel<<<192, 512, 0, g_s>>>(reinterpret_cast<const uint4*>(g_flush.p), g_flush.n / 16, g_sink.p);
    CUDA_CHECK(cudaEventRecord(e0, g_s));
    f();
    CUDA_CHECK(cudaEventRecord(e1, g_s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (i >= 2) t.push_back(1e3 * ms);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(t.begin(), t.end());
  if (g_iqm) {
    double sum = 0;
    for (size_t i = t.size() / 4; i < t.size() - t.size() / 4; ++i) sum += t[i];
    return sum / (t.size() - 2 * (t.size() / 4));
  }
  return t[t.size() / 2];
}

std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  for (const char* q = s; *q;) {
    v.push_back(std::atoi(q));
    while (*q && *q != ',') ++q;
    if (*q) ++q;
  }
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> ctxs, rows{1, 6}, kinds{0, 1}, sessions{1};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) g_iters = std::atoi(argv[++i]);
    else if (a == "--iqm") g_iqm = true;
    else if (a == "--table") g_table = true;
    else if (a == "--equal") g_equal = true;
    else if (a == "--stride" && i + 1 < argc) g_stride = std::atoi(argv[++i]);
    else if (a == "--split" && i + 1 < argc) g_split = std::atoi(argv[++i]);
    else if (a == "--part" && i + 1 < argc) {
      const std::string v = argv[++i];
      if (v == "fused") g_part = 0;
      else if (v == "dense") g_part = 1;
      else if (v == "both") g_part = 2;
      else { std::fprintf(stderr, "bench_index: --part dense|fused|both\n"); return 2; }
    } else if (a == "--sweep") g_sweep = true;
    else if (a == "--dump" && i + 1 < argc) g_dump = argv[++i];
    else if (a == "--keep-all") g_keep_all = true;
    else if (a == "--seed0" && i + 1 < argc) fill::g_seed = (uint32_t)std::atoll(argv[++i]);
    else if (a == "--rows" && i + 1 < argc) rows = parse_list(argv[++i]);
    else if (a == "--kinds" && i + 1 < argc) kinds = parse_list(argv[++i]);
    else if (a == "--sessions" && i + 1 < argc) sessions = parse_list(argv[++i]);
    else ctxs.push_back(std::atoi(argv[i]));
  }
  const bool kinds_given = [&] { for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--kinds")) return true; return false; }();
  const bool rows_given = [&] { for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--rows")) return true; return false; }();
  (void)rows_given;
  if (g_sweep) {
    if (g_split < 2) g_split = 4;
    if (!kinds_given) kinds = {1};
    if (ctxs.empty()) ctxs = {65536, 131072, 262144, 524288, 1048576, 1572864, 2097152, 3145728, 4194304};
  }
  if (ctxs.empty()) ctxs = {1024, 16384, 32768, 65536, 131072, 262144};
  CUDA_CHECK(cudaStreamCreateWithFlags(&g_s, cudaStreamNonBlocking));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  g_flush = Dev<uint8_t>((size_t)std::max(prop.l2CacheSize, 1 << 20) * 4);
  g_sink = Dev<uint32_t>(1);
  std::printf("%s: %d SMs, L2 %d MB; %s of %d launches, each after an L2 flush (us)%s\n", prop.name,
              prop.multiProcessorCount, prop.l2CacheSize >> 20, g_iqm ? "interquartile mean" : "median", g_iters,
              g_table ? "; slot tables for one session too" : "");
  if (g_stride > 0)
    std::printf("score buffers of at least %d keys a row (--stride; index_dense's wide instance past 1,048,576)\n", g_stride);
  if (g_sweep) {
    std::printf("sweep: P=%d parts; us = %s of %d launches after an L2 flush; split = part 0 + merge in one stream\n", g_split,
                g_iqm ? "interquartile mean" : "median", g_iters);
    std::printf("%8s %4s %4s %5s %-10s | %9s %9s %12s %12s | %-14s %-14s | %s\n", "context", "rows", "sess", "ties", "layer", "whole 1st",
                "whole", "split,fused", "split,dense", "picks fused", "picks dense", "fastest (picks equal to the whole scan's)");
    for (int ctx : ctxs)
      for (int R : rows)
       for (int S : sessions)
        for (int tie = 0; tie < 2; ++tie)
          for (int kind : kinds) {
            g_equal = tie;
            if (R > attn::kMaxDecodeRows || kind == 2 || S < 1 || R % S) continue;
            Case c(R, kind ? 1 : 2, ctx, kind == 1, false, S);
            c.dense();  // the kernels' one-time setup, then the whole scan timed before anything else is allocated
            const double tw0 = time_us([&] { c.dense(); });
            c.fused();
            int bad = check(c);
            const Out fo = c.out();
            c.dense();
            const int dbad = check(c);
            const Out dout = c.out();
            const bool same = fo.keys == dout.keys && (!c.pool || fo.bkeys == dout.bkeys) && fo.top == dout.top && fo.pl == dout.pl;
            const double tw = time_us([&] { c.dense(); });
            c.split_init(g_split);
            double ts[2];
            int sb[2];
            for (int dp = 0; dp < 2; ++dp) {
              c.others(dp);
              c.part(0, dp);
              c.merge();
              sb[dp] = c.split_diff(dout);
              ts[dp] = time_us([&] { c.part(0, dp); c.merge(); });
            }
            const char* best = "whole";
            double bt = tw;
            if (!sb[0] && ts[0] < bt) bt = ts[0], best = "split,fused";
            if (!sb[1] && ts[1] < bt) bt = ts[1], best = "split,dense";
            std::printf("%8d %4d %4d %5s %-10s | %9.1f %9.1f %12.1f %12.1f | %-14s %-14s | %s %.1f%s\n", ctx, R, S, tie ? "on" : "off",
                        kind ? "20 (+pool)" : "2, 8, 14", tw0, tw, ts[0], ts[1], sb[0] ? "PICKS DIFFER" : "equal",
                        sb[1] ? "PICKS DIFFER" : "equal", best, bt,
                        (bad || dbad || !same) ? "  (whole scan vs fused/host top-k: DIFFERENT)" : "");
            g_bad += bad + dbad + !same + sb[0] + sb[1];
          }
    return g_bad ? 1 : 0;
  }
  std::printf("%8s %4s %4s %-14s %9s %9s | %8s %8s %8s %8s | %s\n", "context", "rows", "sess", "layer", "fused",
              "dense", "q prep", "scores", "top-k", "pool", "selections vs a host top-k; dense vs fused");
  for (int ctx : ctxs)
    for (int R : rows)
      for (int S : sessions)
        for (int kind : kinds) {
          if (S < 1 || R % S || (S > 1 && R > attn::kMaxDecodeRows)) continue;
          const uint32_t seed = fill::g_seed;  // the case's data: fills from this seed on (--seed0)
          Case c(R, kind ? 1 : 2, ctx, kind == 1, kind == 2, S);
          c.fused();  // the kernels' one-time setup
          int bad = check(c);
          const Out fo = c.out();
          const bool many = R > attn::kMaxDecodeRows;  // prefill rows: the separate path instead of index_dense
          if (many) c.separate();
          else c.dense();
          const int dbad = check(c);
          const Out dout = c.out();
          // index_dense writes block maxima for every scan, index_fused for the pool
          const bool same = fo.keys == dout.keys && (!c.pool || fo.bkeys == dout.bkeys) && fo.top == dout.top &&
                            fo.pl == dout.pl;
          const double tf = time_us([&] { c.fused(); });
          const double td = many ? time_us([&] { c.separate(); }) : time_us([&] { c.dense(); });
          double tq = 0, ts = 0, tt = 0, tp = 0;  // the separate kernels: one session
          if (S == 1 && (!g_table || many)) {
            tq = time_us([&] { c.q_prep(); });
            c.q_prep();
            ts = time_us([&] { c.score(); });
            c.score();
            tt = time_us([&] { c.topk(); });
            tp = c.pool ? time_us([&] { c.pool_topk(); }) : 0.0;
          }
          std::printf("%8d %4d %4d %-14s %9.1f %9.1f | %8.1f %8.1f %8.1f %8.1f | %s; %s\n", ctx, R, S,
                      kind == 2 ? "24-36 (pool)" : kind ? "20 (+pool)" : "2, 8, 14", tf, td, tq, ts, tt, tp,
                      bad ? "DIFFERENT" : "same", dbad || !same ? "DIFFERENT" : "same");
          g_bad += bad + dbad + !same;
          if (bad || dbad || !same || g_keep_all) keep(c, kind, seed, fo, dout);
          if (g_split >= 2 && kind != 2 && !many) {  // the same selection by positions over g_split ranks, against dense (dout)
            c.split_init(g_split);
            for (int dp = 0; dp < 2; ++dp) {
              if (g_part != 2 && g_part != dp) continue;
              c.others(dp);
              c.part(0, dp);
              c.merge();
              const int sbad = c.split_diff(dout);
              const double tp0 = time_us([&] { c.part(0, dp); }), tmg = time_us([&] { c.merge(); }),
                           tsp = time_us([&] { c.part(0, dp); c.merge(); });
              std::printf("%8d %4d %4d %-14s SPLIT %d (%s parts): whole %9.1f | part0 %8.1f merge %8.1f split %9.1f us | %s\n",
                          ctx, R, S, kind ? "20 (+pool)" : "2, 8, 14", g_split, dp ? "dense" : "fused", td, tp0, tmg, tsp,
                          sbad ? "PICKS DIFFER" : "picks equal to the whole scan");
              g_bad += sbad;
            }
          }
        }
  return g_bad ? 1 : 0;
}

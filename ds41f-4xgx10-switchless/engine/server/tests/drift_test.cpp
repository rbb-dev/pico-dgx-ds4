// The rules that keep rank 0's host memory from growing with the conversations served while requests never stop (host only: no
// engine, no GPU): ids_file.h's end_need, end_files and pick_out's `need` (a request's end sends out what the request brought in, in
// a file for each of its two conversations, then its budget), Keeper::drop (a freed conversation's files go at once, but the one the
// last index names), uncache, Keeper::cool and Keeper::settle (the ids files leave the page cache at their turns, clean ones only,
// a bounded number a call from a bounded queue); alt_map.h's forget (an alternate that leaves the session map takes its entry with
// it); mem_watch.h's standing line.
// Built three times: without a flag every case passes; with -DPICO_OLD_DRIFT (the engine without these rules) the cases marked
// "red" fail; with -DPICO_OLD_ENDWORK (the rules without the bounds on one call's work on the server's thread) those marked "work".
// The page-cache cases need a scratch directory on a filesystem that has a page cache to drop (TMPDIR, default /tmp; on tmpfs they
// are skipped and say so), the dirty-page cases a kernel with cachestat (6.5).
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../alt_map.h"
#include "../ids_file.h"
#include "../mem_watch.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
bool exists(const std::string& p) {
  struct stat s;
  return stat(p.c_str(), &s) == 0;
}
int files_in(const std::string& dir) {
  int n = 0;
  if (DIR* d = opendir(dir.c_str())) {
    while (const dirent* e = readdir(d)) n += e->d_name[0] != '.';
    closedir(d);
  }
  return n;
}
// The file's pages in the page cache now (mincore over a mapping of it); -1: it cannot be read.
long cached_pages(const std::string& p) {
  const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  struct stat s;
  if (fstat(fd, &s) != 0 || s.st_size == 0) return close(fd), -1;
  const size_t pg = (size_t)sysconf(_SC_PAGESIZE), n = ((size_t)s.st_size + pg - 1) / pg;
  void* m = mmap(nullptr, (size_t)s.st_size, PROT_NONE, MAP_SHARED, fd, 0);
  close(fd);
  if (m == MAP_FAILED) return -1;
  std::vector<unsigned char> v(n);
  long in = -1;
  if (mincore(m, (size_t)s.st_size, v.data()) == 0) {
    in = 0;
    for (const unsigned char c : v) in += c & 1;
  }
  munmap(m, (size_t)s.st_size);
  return in;
}
// The file's dirty pages written, as the kernel does within its 35 s: the test's stand-in for the wait.
void written(const std::string& p) {
  const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) fsync(fd), close(fd);
}
// The file's pages that are dirty and not yet handed to the device (cachestat's nr_dirty); -1: the kernel cannot say.
long dirty_pages(const std::string& p) {
  const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  struct {
    uint64_t off, len;
  } range{0, 0};
  struct {
    uint64_t cache, dirty, writeback, evicted, recently_evicted;
  } st{};
  const long rc = syscall(451, fd, &range, &st, 0u);
  close(fd);
  return rc == 0 ? (long)st.dirty : -1;
}
}  // namespace

int main() {
  using idsfile::Cand;
  const uint64_t MiB = 1ull << 20, cap = 1024 * MiB;

  // ---- a request's end sends out what the request brought in, in a bounded number of files ----
  {
    check(idsfile::end_need(16 * MiB, 16 * MiB) == 32 * MiB, "red: a request's need is its conversation's ids and its fork base's (16 + 16 MiB)");
    check(idsfile::end_need(3 * MiB, 0) == 3 * MiB, "red: without a base, its own");
    check(idsfile::end_files(16 * MiB, 16 * MiB) == 2 && idsfile::end_files(3 * MiB, 0) == 1 && idsfile::end_files(0, 0) == 0,
          "the need's files: one for each conversation the request brought (its own, its base)");
    // a fork of a 4M-window conversation: two histories of 16 MiB came in; ten idle ones of 16 MiB can go
    std::vector<Cand> big;
    for (int i = 0; i < 10; ++i) big.push_back({100 + i, (uint64_t)(i + 1), 4 * MiB});  // positions: 4M each, 16 MiB
    const uint64_t need = idsfile::end_need(16 * MiB, 16 * MiB);
    const std::vector<int> out = idsfile::pick_out(big, cap + 32 * MiB, cap, idsfile::kEndBudget, idsfile::kEndFiles, need, 2);
    check(out.size() == 2 && out[0] == 100 && out[1] == 101, "red: the end of a request that brought 32 MiB sends 32 MiB out (two histories; the 4 MiB budget alone sends one)");
    // a 4 MiB conversation among short idle ones: 2,000 histories of 8 KB
    std::vector<Cand> small;
    for (int i = 0; i < 2000; ++i) small.push_back({1000 + i, (uint64_t)(i + 1), 2000});
    const size_t among = idsfile::pick_out(small, cap + 16 * MiB, cap, idsfile::kEndBudget, idsfile::kEndFiles, 4 * MiB, 1).size();
    std::printf("     a request that brought 4 MiB among 8 KB histories: its end writes %zu files\n", among);
    check(among <= 1 + (size_t)idsfile::kEndFiles, "work: a request that brought 4 MiB among 8 KB histories writes at most 9 files: one for its conversation and the 8 of every end");
    // what the need does not change
    check(idsfile::pick_out(big, cap, cap, idsfile::kEndBudget, idsfile::kEndFiles, need, 2).empty(), "within the cap nothing goes, whatever the need");
    check(idsfile::pick_out(big, cap + MiB, cap, idsfile::kEndBudget, idsfile::kEndFiles, need, 2).size() == 1, "the call ends at the cap: 1 MiB over sends one history, not the need's two");
    check(idsfile::pick_out({}, cap + 64 * MiB, cap, idsfile::kEndBudget, idsfile::kEndFiles, need, 2).empty(), "no idle conversation: nothing can go");
    check(idsfile::pick_out(big, cap + 400 * MiB, cap).size() == 10, "the idle call sends everything that can go");

    // steady traffic that never idles: 200 requests, each a fork of an old 4M-window conversation (its base read back, 16 MiB, and
    // its own history, 16 MiB), every end one call. The ids over the cap after an end never pass what one request brought.
    struct Conv {
      int h;
      uint64_t used, positions;
    };
    std::vector<Conv> mem;
    uint64_t clock = 0, total = 0, worst_over = 0;
    int next_h = 1;
    for (int i = 0; i < 64; ++i) mem.push_back({next_h++, ++clock, 4 * MiB}), total += 16 * MiB;  // 1,024 MiB of idle histories: at the cap
    for (int r = 0; r < 200; ++r) {
      const int base = next_h++, own = next_h++;
      mem.push_back({base, ++clock, 4 * MiB}), mem.push_back({own, ++clock, 4 * MiB});
      total += 32 * MiB;
      std::vector<Cand> c;
      for (const Conv& x : mem)
        if (x.h != own) c.push_back({x.h, x.used, x.positions});  // the conversation that just ended stays (its next request may follow)
      for (const int h : idsfile::pick_out(c, total, cap, idsfile::kEndBudget, idsfile::kEndFiles, idsfile::end_need(16 * MiB, 16 * MiB), 2)) {
        const auto it = std::find_if(mem.begin(), mem.end(), [&](const Conv& x) { return x.h == h; });
        total -= it->positions * 4;
        mem.erase(it);
      }
      worst_over = std::max(worst_over, total > cap ? total - cap : 0);
    }
    std::printf("     200 forks of 4M-window conversations, no idle moment: the ids' highest sum after a request's end is the cap + %llu MiB\n",
                (unsigned long long)(worst_over / MiB));
    check(worst_over <= 32 * MiB, "red: under traffic that never idles the ids stay within the cap and one request's own (the budget alone: +16 MiB a request, 3,200 MiB over after 200)");

    // a backlog: 512 short idle histories (8 KB, the oldest) over a cap that 256 histories of 4 MiB fill, then 200 requests of a
    // new 4 MiB conversation each, no idle moment. No end writes more than its need's one file and the 8 of every end; the backlog
    // goes out over the next ends, and what those ends left over the cap after it.
    mem.clear(), total = 0, worst_over = 0;
    for (int i = 0; i < 512; ++i) mem.push_back({next_h++, ++clock, 2000}), total += 8000;
    for (int i = 0; i < 256; ++i) mem.push_back({next_h++, ++clock, MiB}), total += 4 * MiB;
    size_t most_files = 0;
    int cleared_at = -1;
    for (int r = 0; r < 200; ++r) {
      const int own = next_h++;
      mem.push_back({own, ++clock, MiB});
      total += 4 * MiB;
      std::vector<Cand> c;
      for (const Conv& x : mem)
        if (x.h != own) c.push_back({x.h, x.used, x.positions});
      const std::vector<int> picks = idsfile::pick_out(c, total, cap, idsfile::kEndBudget, idsfile::kEndFiles, idsfile::end_need(4 * MiB, 0), idsfile::end_files(4 * MiB, 0));
      size_t at = 0;  // the picks come oldest first, as `mem` is ordered: one pass
      for (const int h : picks) {
        while (mem[at].h != h) ++at;
        total -= mem[at].positions * 4, mem[at].positions = 0;
      }
      mem.erase(std::remove_if(mem.begin(), mem.end(), [](const Conv& x) { return x.positions == 0; }), mem.end());
      most_files = std::max(most_files, picks.size());
      worst_over = std::max(worst_over, total > cap ? total - cap : 0);
      if (cleared_at < 0 && std::none_of(mem.begin(), mem.end(), [](const Conv& x) { return x.positions == 2000; })) cleared_at = r + 1;
    }
    std::printf("     a backlog of 512 short histories, then 200 conversations of 4 MiB: at most %zu files an end, the backlog out after %d ends, "
                "highest sum the cap + %.1f MiB, after the 200 ends the cap + %.1f MiB\n",
                most_files, cleared_at, worst_over / 1048576.0, (total > cap ? total - cap : 0) / 1048576.0);
    check(most_files <= 1 + (size_t)idsfile::kEndFiles, "work: with a backlog of 512 files over the cap no end writes more than its need's file and 8 (9 files)");
    check(cleared_at > 0 && cleared_at <= 64, "the backlog goes out over the next ends (64 at most)");
    check(total <= cap + 4 * MiB, "red: and what those ends left over the cap goes out after it: back at the cap and the last request's own");
  }

  const char* tmp = std::getenv("TMPDIR");
  std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/drift_test.XXXXXX";
  const std::string dir = mkdtemp(tmpl.data()) ? tmpl : "";
  check(!dir.empty(), "fixture: a scratch directory");
  std::string why;

  // ---- a freed conversation's files go at once, but the one the last index names ----
  {
    const std::vector<int32_t> ids(1000, 7);
    check(idsfile::write(dir, 5, ids, &why, nullptr, 3), "fixture: the file the last index names (5.3.ids)");
    idsfile::Keeper k(dir, true, 10);
    k.adopt(5, 3);
    idsfile::Keeper::Ref r;
    check(k.put(5, ids, &r, &why) && k.count() == 2, "fixture: the conversation's ids written again (a newer file beside the named one)");
    k.drop(5);  // the conversation is freed (released, evicted, unused for --keep-days)
    check(!exists(idsfile::path(dir, 5, r.seq)), "red: its newer file is gone at once");
    check(exists(idsfile::path(dir, 5, 3)) && k.count() == 1, "red: the file the last index names stays, alone (a crash comes back to it)");
    k.committed({});  // an index that does not name the conversation is on the disk
    check(!exists(idsfile::path(dir, 5, 3)) && k.count() == 0, "the next index, which does not name it: that file goes too");
    // 300 conversations whose ids went to files and that were freed, with no index written meanwhile (the engine never idled)
    for (int h = 100; h < 400; ++h) {
      idsfile::Keeper::Ref x;
      k.put(h, ids, &x, &why);
      k.drop(h);
    }
    std::printf("     300 conversations written and freed with no index between: %d files on the disk, %zu entries\n", files_in(dir), k.count());
    check(files_in(dir) == 0 && k.count() == 0, "red: 300 conversations written and freed under an index that names none: no file and no entry is left");
    idsfile::Keeper plain(dir, false, 1000);  // without an index: every file of a freed conversation goes
    idsfile::Keeper::Ref a;
    check(plain.put(6, ids, &a, &why) && exists(idsfile::path(dir, 6, a.seq)), "fixture: no index, one file");
    plain.drop(6);
    check(!exists(idsfile::path(dir, 6, a.seq)) && plain.count() == 0, "no index: a freed conversation's file goes at once");
  }

  // ---- the ids files leave the page cache, at their turns, clean ones only ----
  {
    const std::vector<int32_t> ids(1 << 20, 11);  // 4 MiB: a conversation of the 1M window
    // can this filesystem drop a clean file's pages at all? (tmpfs cannot: its pages are the file)
    bool drops = false, sees_dirty = false;
    if (idsfile::write(dir, 900, ids, &why)) {
      const std::string p = idsfile::path(dir, 900);
      sees_dirty = dirty_pages(p) > 0;
      written(p);
      const long before = cached_pages(p);
      const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), close(fd);
      drops = before > 0 && cached_pages(p) == 0;
      unlink(p.c_str());
    }
    if (!drops) {
      std::printf("skip the page-cache cases: %s keeps a clean file's pages (tmpfs, or no page cache); set TMPDIR to a disk\n", dir.c_str());
    } else {
      idsfile::Keeper k(dir, false, 5000);
      const double T = idsfile::Keeper::kCoolS;
      idsfile::Keeper::Ref r;
      check(k.put(7, ids, &r, &why, 100.0), "fixture: a conversation's ids written at time 100");
      const std::string p = idsfile::path(dir, 7, r.seq);
      written(p);
      const long full = cached_pages(p);
      check(full > 1000, "fixture: the written file is in the page cache (4 MiB)");
      check(k.settle(100.0 + T - 1) == 0 && cached_pages(p) == full, "before its turn the file is left alone");
      const int n = k.settle(100.0 + T);
      std::printf("     a 4 MiB ids file, written out by the kernel: %ld pages cached after the write, %ld after its turn\n", full, cached_pages(p));
      check(n == 1 && cached_pages(p) == 0, "red: 40 s after the write the clean file's pages are out of the page cache");
      check(k.cooling() == 0, "work: a file that was clean at its turn is not looked at again");
      k.settle(1e6);
      if (!sees_dirty) {
        std::printf("skip the dirty-page cases: this kernel has no cachestat\n");
      } else {
        // a file the kernel has not written by its turn is left as it is: nothing dropped, no write-out started from this thread
        idsfile::Keeper::Ref d;
        check(k.put(8, ids, &d, &why, 1000.0), "fixture: a second file, not written out (no sync)");
        const std::string dp = idsfile::path(dir, 8, d.seq);
        const long dirty0 = dirty_pages(dp);
        check(dirty0 > 1000, "fixture: its pages are dirty");
        const int t1 = k.settle(1000.0 + T);
        std::printf("     a 4 MiB ids file still dirty at its turn: %ld dirty pages before the turn, %ld after\n", dirty0, dirty_pages(dp));
        check(dirty_pages(dp) == dirty0, "work: a file with dirty pages is left as it is at its turn (no write-out started from this thread)");
        check(t1 == 1 && k.cooling() == 1, "red: it has one more turn");
        written(dp);  // the kernel writes it meanwhile
        check(k.settle(1000.0 + 2 * T) == 1 && cached_pages(dp) == 0 && k.cooling() == 0, "red: written by the kernel meanwhile, it is out of the page cache at its second turn");
        k.settle(1e6);
        idsfile::Keeper::Ref e;
        check(k.put(9, ids, &e, &why, 2000.0), "fixture: a third file, never written out during the test");
        const std::string ep = idsfile::path(dir, 9, e.seq);
        const long dirty1 = dirty_pages(ep);
        k.settle(2000.0 + T), k.settle(2000.0 + 2 * T);
        check(k.cooling() == 0 && dirty_pages(ep) == dirty1, "work: still dirty at its second turn, it is left to the kernel (no third turn, nothing started)");
        k.settle(1e6);
        k.drop(8), k.drop(9);
      }
      // read back: the read fills the page cache again; the reader gives the file a turn, the read drops nothing itself
      std::vector<int32_t> back;
      check(idsfile::read(dir, 7, &back, &why, r.seq) && back == ids, "fixture: the ids read back equal");
      check(cached_pages(p) > 0, "work: the read-back drops nothing itself (the file is in the page cache after the read)");
      k.cool(7, r.seq, 3000.0);
      check(k.settle(3000.0 + T - 1) == 0 && k.settle(3000.0 + T) == 1 && cached_pages(p) == 0, "red: it leaves the page cache at the turn its reader gave it");
      k.settle(1e7);
      // a call takes at most its count of turns, a removed file's among them
      idsfile::Keeper::Ref q[20];
      const std::vector<int32_t> few(1000, 3);
      for (int i = 0; i < 20; ++i) k.put(200 + i, few, &q[i], &why, 5000.0), written(idsfile::path(dir, 200 + i, q[i].seq));
      unlink(idsfile::path(dir, 200, q[0].seq).c_str());
      check(k.settle(5000.0 + T, idsfile::kSettleFiles) == idsfile::kSettleFiles, "red: one call takes 16 turns");
      check(k.cooling() <= 4, "work: the turn of a removed file counts (20 queued, one removed: 4 left after a call of 16)");
      k.settle(1e7), k.settle(2e7);
      for (int i = 0; i < 20; ++i) k.drop(200 + i);
      k.drop(7);
    }
    // a backlog of 100,000 turns asked for (their files gone): the queue is bounded, and so is every pass, the idle one too
    idsfile::Keeper kb(dir, false, 9000);
    for (int i = 0; i < 100000; ++i) kb.cool(1000000 + i, 1, 0.0);
    std::printf("     100,000 turns asked for: %zu queued\n", kb.cooling());
    check(kb.cooling() <= idsfile::Keeper::kCoolMax, "work: the queue holds at most 4,096 turns (the oldest are dropped: their files are the kernel's)");
    check(idsfile::settle_cap(false) == idsfile::kSettleFiles && idsfile::settle_cap(true) == idsfile::kSettleFiles, "work: the idle pass has the cap of a request's end (16 turns)");
    size_t worst = 0, passes = 0;
    while (kb.cooling() > 0 && passes < 200000) {
      const size_t before = kb.cooling();
      kb.settle(1e9, idsfile::settle_cap(false));
      worst = std::max(worst, before - kb.cooling());
      ++passes;
    }
    std::printf("     the backlog taken by idle passes: %zu passes, at most %zu turns a pass\n", passes, worst);
    check(worst <= (size_t)idsfile::kSettleFiles, "work: no idle pass takes more than 16 turns, a removed file's turn counted");
  }
  if (DIR* d = opendir(dir.c_str())) {  // a build without the rules leaves files: none stays behind the test
    while (const dirent* e = readdir(d))
      if (e->d_name[0] != '.') unlink((dir + "/" + e->d_name).c_str());
    closedir(d);
  }
  rmdir(dir.c_str());

  // ---- an alternate that leaves the session map takes its entry with it ----
  {
    std::map<std::pair<uint64_t, int>, uint64_t> alt;
    const uint64_t K = (1ull << 63) | 1;
    alt[{7, 32}] = K;
    check(!altmap::forget(alt, 0, 16, 7) && alt.size() == 1, "a primary has no entry: nothing to erase");
    check(!altmap::forget(alt, 7, 32, K + 1) && alt.size() == 1, "an entry that names another key (the alternate made after this one) stays");
    check(altmap::forget(alt, 7, 32, K) && alt.empty(), "red: the alternate's entry goes with it");
    for (uint64_t id = 1; id <= 1000; ++id) {  // 1,000 conversations cross their window; the copies they left are evicted and never asked for again
      alt[{id, 16}] = (1ull << 63) | (id + 1);
      altmap::forget(alt, id, 16, (1ull << 63) | (id + 1));
    }
    check(alt.empty(), "red: 1,000 alternates made and evicted leave no entry (else the map holds all 1,000)");
  }

  // ---- the watch's standing line ----
  {
    check(memwatch::note_due(true, memwatch::kNoteS, 0), "red: the standing line is due every 600 s");
    check(!memwatch::note_due(true, memwatch::kNoteS - 1, 0), "not before");
    check(!memwatch::note_due(false, 1e6, 0), "never with the watch off");
    const memwatch::Sample s[4] = {{7ull << 30, 812ull << 20}, {7ull << 30, 640ull << 20}, {7ull << 30, 641ull << 20}, {6ull << 30, 640ull << 20}};
    const std::string line = memwatch::note_line(s, 4, 61ull << 20);
    std::printf("     %s\n", line.c_str());
    check(line.find("heap by rank 812 640 641 640 MiB") != std::string::npos && line.find("61.0 MiB in memory") != std::string::npos &&
              line.find("available 7.00 7.00 7.00 6.00 GiB") != std::string::npos,
          "the line names each rank's heap, the ids in memory and each rank's available memory");
  }

  std::printf("%s\n", fails ? "drift_test FAILED" : "drift_test passed");
  return fails ? 1 : 0;
}

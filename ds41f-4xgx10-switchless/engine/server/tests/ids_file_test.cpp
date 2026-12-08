// server/ids_file.h: the ids of idle conversations past their cap go to files and come back equal; which conversations go
// (the least recently used, until the sum is within the cap); a freed conversation's file is gone; a damaged file is refused;
// the directory is emptied at the start; the cap is enforced at every request's end too, a call there writes about its
// budget, a history counts what its buffer holds, and its pages go back when it goes out. Built twice: with -DPICO_OLD_RULES (the policy without the rule: nothing goes out, a
// removed conversation's file stays) the cases marked "red" fail; without it every case passes. Host only: no engine, no GPU.
#include <malloc.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../ids_file.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
size_t rss() {  // resident bytes (/proc/self/statm), as heap_test reads them
  size_t pages = 0, res = 0;
  FILE* f = std::fopen("/proc/self/statm", "r");
  if (f) {
    if (std::fscanf(f, "%zu %zu", &pages, &res) != 2) res = 0;
    std::fclose(f);
  }
  return res * (size_t)sysconf(_SC_PAGESIZE);
}
bool exists(const std::string& p) {
  struct stat s;
  return stat(p.c_str(), &s) == 0;
}
}  // namespace

int main() {
  using idsfile::Cand;
  const uint64_t MiB = 1ull << 20;

  // which conversations go: ten idle ones of 50M positions (200 MB each, 2,000 MB in all) against the real cap of 1,024 MiB
  {
    std::vector<Cand> c;
    for (int i = 0; i < 10; ++i) c.push_back({100 + i, (uint64_t)(50 - i), 50000000});  // handle 109 is the least recently used
    uint64_t total = 0;
    for (const Cand& x : c) total += x.positions * 4;
    const std::vector<int> out = idsfile::pick_out(c, total, 1024 * MiB);
    check(!out.empty(), "red: a sum of 2,000 MB over the 1,024 MiB cap sends ids out");
    uint64_t left = total;
    for (int h : out) left -= 50000000ull * 4;
    check(!out.empty() && left <= 1024 * MiB && left + 200000000ull > 1024 * MiB, "red: enough go to bring the sum within the cap, and no more");
    check(out.size() == 5 && out[0] == 109 && out[4] == 105, "red: the least recently used go first (109 down to 105)");
    // the cap's own arithmetic: 1,024 MiB is 268,435,456 positions at 4 B
    std::vector<Cand> one{{7, 1, 268435457}};
    check(idsfile::pick_out(one, 268435457ull * 4, 1024 * MiB).size() == 1, "red: one position over 268,435,456 sends the conversation out");
    check(idsfile::pick_out(one, 268435456ull * 4, 1024 * MiB).empty(), "exactly the cap sends nothing");
    std::vector<Cand> tie{{9, 5, 10}, {4, 5, 10}, {6, 5, 10}};
    const std::vector<int> t = idsfile::pick_out(tie, 120, 79);
    check(t.size() == 2 && t[0] == 4 && t[1] == 6, "red: on a tie in use the lowest handle goes first");
    check(idsfile::pick_out({}, 10 * MiB, MiB).empty(), "no idle conversation: nothing can go");
  }

  // when the cap is enforced, and how much one call at a request's end writes
  {
    check(idsfile::trim_due(true, false), "the idle engine enforces the cap (as before)");
    check(idsfile::trim_due(false, true), "red: a request's end enforces it too, so an engine that never idles keeps its cap (measured: 2.41 GiB, 0 files)");
    check(!idsfile::trim_due(false, false), "neither: nothing to do");
    // ten idle conversations of 750K positions (3 MB each, 30 MB) against a cap of 10 MB: idle sends seven, a request's end about the budget
    std::vector<Cand> c;
    for (int i = 0; i < 10; ++i) c.push_back({200 + i, (uint64_t)(10 - i), 750000});
    const uint64_t total = 10ull * 750000 * 4, cap = 10000000;
    const std::vector<int> all = idsfile::pick_out(c, total, cap);
    check(all.size() == 7 && all[0] == 209, "red: the idle call sends what brings the sum within the cap (7 of 10, least recently used first)");
    const std::vector<int> end = idsfile::pick_out(c, total, cap, idsfile::kEndBudget);
    check(end.size() == 2 && end[0] == 209 && end[1] == 208, "red: a request's end sends about its budget (4 MiB: two of 3 MB), least recently used first");
    std::vector<Cand> huge{{300, 1, 4000000}};  // one conversation of 4M positions (16 MB), over the budget alone
    check(idsfile::pick_out(huge, 16000000ull + total, cap, idsfile::kEndBudget).size() == 1, "red: at least one conversation goes, however large");
    check(idsfile::pick_out(c, cap, cap, idsfile::kEndBudget).empty(), "within the cap: a request's end sends nothing");
    std::vector<Cand> small;  // 600 idle conversations of 2,000 positions (8 KB each, 4.8 MB) over a cap of 0.8 MB
    for (int i = 0; i < 600; ++i) small.push_back({1000 + i, (uint64_t)i, 2000});
    const std::vector<int> few = idsfile::pick_out(small, 600ull * 8000, 800000, idsfile::kEndBudget, idsfile::kEndFiles);
    check((int)few.size() == idsfile::kEndFiles && few[0] == 1000, "red: a request's end writes at most 8 files (4 MiB of 8 KB histories would be 512)");
    check(idsfile::pick_out(small, 600ull * 8000, 800000).size() == 500, "the idle call has no file cap (500 go)");
    // a history counts what its buffer holds: a push_back past a power of two doubles it
    std::vector<int32_t> h(524288, 7);
    h.push_back(8);
    check(h.capacity() >= 2 * 524288 - 1, "fixture: the history's buffer doubled at its 524,289th position");
    check(idsfile::held_bytes(h) == (uint64_t)h.capacity() * 4, "red: the ids line counts the buffer (capacity), not the positions in use");
  }

  // a history that goes out gives its pages back at once, also from an arena (glibc's raised mmap threshold), where freeing alone
  // keeps them resident until malloc_trim
  {
    mallopt(M_MMAP_THRESHOLD, 32 << 20);  // glibc's highest (as after it raised its threshold): a 24 MiB history comes from the arena, not mmap
    std::vector<int32_t>* pin_lo = new std::vector<int32_t>(16, 1);  // live blocks around it, so the arena cannot shrink at its top
    std::vector<int32_t> hist(6 << 20, 3);                            // 24 MiB of ids, every page touched
    std::vector<int32_t>* pin_hi = new std::vector<int32_t>(256 << 10, 1);  // 1 MiB from the arena's top: the history is not the top chunk
    const size_t before = rss();
    idsfile::free_history(&hist);
    const size_t after = rss();
    std::printf("     a 24 MiB history from the arena: resident %.0f -> %.0f MiB\n", before / 1048576.0, after / 1048576.0);
    check(hist.empty() && hist.capacity() == 0, "the history is empty and holds no buffer");
    check(before > after + (16ull << 20), "red: its pages went back at once (at least 16 of its 24 MiB), not at the next malloc_trim");
    std::vector<int32_t> again(1 << 20, 5);  // the arena's freed range is usable again: its pages fault back in as zeros, then hold what is written
    check(again[0] == 5 && again[(1 << 20) - 1] == 5, "an allocation from the same arena range reads what it wrote");
    delete pin_lo;
    delete pin_hi;
    std::vector<int32_t> tiny(8, 1);
    check(idsfile::drop_pages(tiny.data(), tiny.size() * 4) == 0 && tiny[0] == 1 && tiny[7] == 1, "a buffer under three pages is left as it is");
  }

  // the files
  char tmpl[] = "/tmp/ids_file_test.XXXXXX";
  const std::string root = mkdtemp(tmpl) ? tmpl : "";
  check(!root.empty(), "fixture: a scratch directory");
  const std::string dir = root + "/ids";
  std::string why;
  {
    // a stale file of an earlier run goes when the directory is prepared
    mkdir(dir.c_str(), 0700);
    std::FILE* f = std::fopen(idsfile::path(dir, 5).c_str(), "wb");
    if (f) std::fputs("old", f), std::fclose(f);
    check(idsfile::prepare(dir, &why) && !exists(idsfile::path(dir, 5)), "the start empties the directory of an earlier run's files");
  }
  std::vector<int32_t> ids(1000003);
  uint32_t x = 12345;
  for (int32_t& v : ids) x = x * 1664525u + 1013904223u, v = (int32_t)(x % 129280);
  {
    check(idsfile::write(dir, 42, ids, &why), "the ids of a conversation are written");
    check(exists(idsfile::path(dir, 42)) && !exists(idsfile::path(dir, 42) + ".new"), "its file is there and no temporary is left");
    std::vector<int32_t> back;
    check(idsfile::read(dir, 42, &back, &why) && back == ids, "they read back equal");
    struct stat s;
    stat(idsfile::path(dir, 42).c_str(), &s);
    check((uint64_t)s.st_size == sizeof(idsfile::Head) + ids.size() * 4 && (s.st_mode & 0777) == 0600, "the file is a header and 4 bytes a position, mode 0600");
    std::vector<int32_t> none;
    check(!idsfile::read(dir, 43, &none, &why) && why.empty(), "a conversation with no file reads as missing, with no complaint");
    // a damaged byte, a short file
    const std::string p = idsfile::path(dir, 42);
    std::FILE* f = std::fopen(p.c_str(), "r+b");
    if (f) {
      std::fseek(f, (long)(sizeof(idsfile::Head) + 4000), SEEK_SET);
      const int was = std::fgetc(f);
      std::fseek(f, (long)(sizeof(idsfile::Head) + 4000), SEEK_SET);
      std::fputc(~was & 0xff, f);
      std::fclose(f);
    }
    std::vector<int32_t> bad;
    check(!idsfile::read(dir, 42, &bad, &why) && bad.empty() && !why.empty(), "a file with a damaged byte is refused");
    check(idsfile::write(dir, 44, ids, &why) && truncate(idsfile::path(dir, 44).c_str(), 4096) == 0 && !idsfile::read(dir, 44, &bad, &why),
          "a short file is refused");
    // freed conversations
    idsfile::write(dir, 42, ids, &why);
    idsfile::remove(dir, 42);
    check(!exists(idsfile::path(dir, 42)), "red: a freed conversation's file is gone");
  }
  // the policy and the files together: what pick_out chooses is written, freed, read back equal
  {
    std::vector<std::vector<int32_t>> mem(4, std::vector<int32_t>(250000, 7));
    std::vector<Cand> c;
    uint64_t total = 0;
    for (int i = 0; i < 4; ++i) mem[i][i] = i + 1, c.push_back({200 + i, (uint64_t)(10 - i), mem[i].size()}), total += mem[i].size() * 4;
    const std::vector<int> out = idsfile::pick_out(c, total, 2 * 1000000ull);  // 4 MB in memory against a 2 MB cap
    bool equal = !out.empty();
    for (int h : out) {
      auto& v = mem[h - 200];
      const std::vector<int32_t> copy = v;
      equal = equal && idsfile::write(dir, h, v, &why);
      v.clear(), v.shrink_to_fit();
      std::vector<int32_t> back;
      equal = equal && idsfile::read(dir, h, &back, &why) && back == copy;
      idsfile::remove(dir, h);
      equal = equal && out.size() == 2 && !exists(idsfile::path(dir, h));
    }
    check(equal, "red: the sum over the cap is written, freed, read back equal, and the files go with the conversations");
  }
  // a conversation whose ids cannot be had back is freed whole
  {
    std::vector<int32_t> v;
    std::string w;
    idsfile::write(dir, 55, ids, &w);
    const bool ok = idsfile::read(dir, 55, &v, &w);
    check(idsfile::back_verdict(ok, v.size(), ids.size()) == idsfile::Back::kUse, "a file that reads back whole with the recorded count is used");
    unlink(idsfile::path(dir, 55).c_str());  // the file is lost
    std::vector<int32_t> none;
    const bool lost = idsfile::read(dir, 55, &none, &w);
    check(idsfile::back_verdict(lost, none.size(), ids.size()) == idsfile::Back::kFree, "red: a lost file frees the conversation whole");
    idsfile::write(dir, 56, ids, &w);
    std::vector<int32_t> other;
    const bool ok2 = idsfile::read(dir, 56, &other, &w);
    check(ok2 && idsfile::back_verdict(ok2, other.size(), ids.size() + 1) == idsfile::Back::kFree, "red: a file holding another count than the recorded one frees it");
    std::FILE* f = std::fopen(idsfile::path(dir, 56).c_str(), "r+b");
    if (f) {
      std::fseek(f, (long)(sizeof(idsfile::Head) + 100), SEEK_SET);
      const int was = std::fgetc(f);
      std::fseek(f, (long)(sizeof(idsfile::Head) + 100), SEEK_SET);
      std::fputc(~was & 0xff, f);
      std::fclose(f);
    }
    std::vector<int32_t> bad;
    const bool ok3 = idsfile::read(dir, 56, &bad, &w);
    check(idsfile::back_verdict(ok3, bad.size(), ids.size()) == idsfile::Back::kFree, "red: a damaged file frees the conversation whole");
    unlink(idsfile::path(dir, 56).c_str());
  }
  // the directory belongs to one disk tag
  {
    const std::string disk = root + "/disk";
    mkdir(disk.c_str(), 0700);
    std::string w;
    const std::string da = idsfile::dir_for(disk, ".ta"), db = idsfile::dir_for(disk, ".tb");
    // tag A keeps three files; tag B (another start, no kept index) prepares its directory and sweeps with an empty set
    bool wrote = idsfile::prepare(da, &w);
    for (int h : {1, 2, 3}) wrote = wrote && idsfile::write(da, h, std::vector<int32_t>(100 + h, h), &w, nullptr, 7);
    check(wrote, "fixture: tag A's three ids files");
    check(idsfile::prepare(db, &w) && idsfile::sweep(db, {}, &w), "tag B prepares its directory and sweeps it");
    bool same = true;
    for (int h : {1, 2, 3}) {
      std::vector<int32_t> back;
      same = same && idsfile::read(da, h, &back, &w, 7) && back == std::vector<int32_t>(100 + h, h);
    }
    check(same, "red: tag B's sweep leaves tag A's three files there and equal (the shared name: it deletes them)");
    check(da != db, "red: two tags have two directories");
    check(idsfile::dir_for(disk, "") == disk + "/ids" && idsfile::dir_for(disk, ".ta") == disk + "/ids.ta", "the untagged name and the tagged one");
    // adoption: the untagged directory becomes the tag's, once
    const std::string un = disk + "/ids";
    mkdir(un.c_str(), 0700);
    idsfile::write(un, 9, std::vector<int32_t>(50, 4), &w);
    const std::string dc = idsfile::dir_for(disk, ".tc");
    check(!idsfile::adopt(disk, ".tc", false, &w) && w.empty() && exists(un) && !exists(dc), "an index that is not accepted adopts nothing");
    check(!idsfile::adopt(disk, "", true, &w) && exists(un), "no tag adopts nothing");
    check(idsfile::adopt(disk, ".tc", true, &w) && !exists(un) && exists(dc), "an accepted index renames the untagged directory to the tag's");
    std::vector<int32_t> got;
    check(idsfile::read(dc, 9, &got, &w) && got == std::vector<int32_t>(50, 4), "the files are found under the new name");
    check(!idsfile::adopt(disk, ".tc", true, &w) && exists(dc), "a second start adopts nothing (the tagged directory is there)");
    mkdir(un.c_str(), 0700);
    mkdir(idsfile::dir_for(disk, ".te").c_str(), 0700);
    check(!idsfile::adopt(disk, ".te", true, &w) && exists(un), "both exist: nothing moved");
    // the guard
    check(idsfile::dir_is_tags(disk + "/ids", "") && idsfile::dir_is_tags(da, ".ta"), "the guard accepts this start's own directory");
    check(!idsfile::dir_is_tags(disk + "/ids", ".ta") && !idsfile::dir_is_tags(db, ".ta") && !idsfile::dir_is_tags(disk + "/ids.ta", ""), "the guard refuses another tag's directory and the untagged one for a tag");
    check(!idsfile::dir_is_tags(disk + "/xids.ta", ".ta") && !idsfile::dir_is_tags(disk + "/ids.tab", ".ta"), "the guard compares the whole last name");
    for (const std::string& d : {da, db, dc, un, idsfile::dir_for(disk, ".te")}) {
      for (int h : {1, 2, 3, 9}) unlink(idsfile::path(d, h).c_str()), unlink(idsfile::path(d, h, 7).c_str());
      rmdir(d.c_str());
    }
    rmdir(disk.c_str());
  }
  for (int h : {42, 44, 200, 201, 202, 203}) unlink(idsfile::path(dir, h).c_str());
  rmdir(dir.c_str());
  rmdir(root.c_str());
  std::printf("%s\n", fails ? "ids_file_test FAILED" : "ids_file_test passed");
  return fails ? 1 : 0;
}

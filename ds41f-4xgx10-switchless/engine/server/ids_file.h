// The server's token-id histories beyond their cap (--ids-host-mib): which idle conversations' ids go to a file, the file's
// format, writing it, reading it back and removing it (host only: no engine state; tested by tests/ids_file_test.cpp).
// A conversation's ids are 4 bytes a position in rank 0's memory. When the sum passes the cap, the least recently used idle
// conversations' ids are written to <dir>/<handle>.ids and freed; they are read back before a request uses the conversation.
// A conversation freed for any reason removes its file; the directory is emptied at the start. Nothing is lost: a file that
// does not check out (length, sum) reads back as a failure and the caller treats the conversation as it treats a lost one.
// File: 8-byte magic, u64 count, u64 FNV-1a of the ids' bytes, then the ids (int32, little endian).
// The kept index (prefix.h) names a conversation's file by its count and sum: the file outlives the conversation's return to memory
// (it is removed when the conversation is freed, and replaced when the conversation's history has changed), and the files the kept
// index names survive a restart (sweep).
//
// PICO_OLD_RULES (never defined by the engine) builds the policy without the rule: nothing is moved out and a removed
// conversation's file stays, so the tests can show they fail on it.
// PICO_OLD_DRIFT (never defined by the engine either) builds it without the rules that keep the ids' memory bounded while requests
// never stop: a request's end sends out its budget whatever the request brought in (end_need), a freed conversation's files stay
// until the next index (Keeper::drop), and the files stay in the page cache (uncache, Keeper::settle).
// PICO_OLD_ENDWORK (never defined by the engine either) builds those rules without the bounds on what one call does on the server's
// thread: a request's end writes up to 512 files for its need, a read-back and a file's turn drop the file's pages without looking
// at them, a turn that finds its file removed is not counted, the idle pass has no limit and the queue of turns no length.
// tests/drift_test.cpp fails on each: the cases marked "red" on the first, those marked "work" on the second.
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../common/keepfile.h"

namespace idsfile {

constexpr char kMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'I', 'D'};
struct Head {
  char magic[8];
  uint64_t count;
  uint64_t sum;
};
constexpr uint64_t kIdBytes = 4;

// <handle>.ids (seq 0: the name the first form of this file used) or <handle>.<seq>.ids. The server writes every version of a
// conversation's ids under a new seq (Keeper), so a file a kept index names is never changed.
inline std::string path(const std::string& dir, int handle, uint64_t seq = 0) {
  return dir + "/" + std::to_string(handle) + (seq ? "." + std::to_string(seq) : std::string()) + ".ids";
}
using Named = std::set<std::pair<int, uint64_t>>;  // (handle, seq) of files to keep

// The ids directory of a disk tag (`tag` is "" or "." + the tag, as in the spill file's and the kept index's names): the files of one tag
// are swept by that tag's start alone, so two tags never share a directory.
// IDS_SHARED_DIR (a test-only wrong rule, never defined by the engine): one directory for every tag.
inline std::string dir_for(const std::string& disk_dir, const std::string& tag) {
#ifndef IDS_SHARED_DIR
  return disk_dir + "/ids" + tag;
#else
  (void)tag;
  return disk_dir + "/ids";
#endif
}

// `dir` is the directory of `tag`: its last component is "ids" + tag.
inline bool dir_is_tags(const std::string& dir, const std::string& tag) {
  const std::string want = "ids" + tag;
  const size_t cut = dir.rfind('/');
  const std::string last = cut == std::string::npos ? dir : dir.substr(cut + 1);
  return last == want;
}

inline bool dir_exists(const std::string& p) {
  struct stat s;
  return lstat(p.c_str(), &s) == 0 && S_ISDIR(s.st_mode);
}

// The directory of the untagged name `<disk_dir>/ids` taken over by the tag once: when a tag is set, its own directory is absent, the
// untagged one is there and this tag's kept index is accepted (`index_accepted`), the untagged directory is renamed to the tag's.
// A start whose index is absent or refused adopts nothing. true: renamed. false: not (why: "" when there was nothing to adopt, else
// the rename's failure).
inline bool adopt(const std::string& disk_dir, const std::string& tag, bool index_accepted, std::string* why) {
  why->clear();
  if (tag.empty() || !index_accepted) return false;
  const std::string old = disk_dir + "/ids", now = dir_for(disk_dir, tag);
  if (old == now || dir_exists(now) || !dir_exists(old)) return false;
  if (rename(old.c_str(), now.c_str()) != 0) {
    *why = old + " -> " + now + ": " + std::strerror(errno);
    return false;
  }
  return true;
}

// The directory made (0700, ours).
inline bool ensure_dir(const std::string& dir, std::string* why) {
  if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
    *why = dir + ": " + std::strerror(errno);
    return false;
  }
  return keepfile::private_dir(dir, why);
}

// The files an earlier run left removed, except those named in `keep` (the files the kept index brought back).
inline bool sweep(const std::string& dir, const Named& keep, std::string* why) {
  DIR* d = opendir(dir.c_str());
  if (!d) {
    *why = dir + ": " + std::strerror(errno);
    return false;
  }
  while (const dirent* e = readdir(d)) {
    const std::string n = e->d_name;
    const auto ends = [&](const char* tail) { const size_t k = std::strlen(tail); return n.size() >= k && n.compare(n.size() - k, k, tail) == 0; };
    if (ends(".ids.new")) {
      unlink((dir + "/" + n).c_str());
    } else if (ends(".ids")) {
      char* end = nullptr;
      const long h = std::strtol(n.c_str(), &end, 10);
      unsigned long long seq = 0;
      bool ok = end != n.c_str();
      if (ok && *end == '.' && end[1] >= '0' && end[1] <= '9') seq = std::strtoull(end + 1, &end, 10);
      ok = ok && std::strcmp(end, ".ids") == 0 && keep.count({(int)h, (uint64_t)seq});
      if (!ok) unlink((dir + "/" + n).c_str());
    }
  }
  closedir(d);
  return true;
}

// The directory made and emptied of files an earlier run left.
inline bool prepare(const std::string& dir, std::string* why) { return ensure_dir(dir, why) && sweep(dir, {}, why); }

// What the page cache holds of a file: its pages there, and those of them that are dirty or being written (cachestat, Linux 6.5).
// known false: the kernel has no such call.
struct Pages {
  bool known = false;
  uint64_t cached = 0, busy = 0;
};
inline Pages page_state(int fd) {
#ifdef SYS_cachestat
  constexpr long kCall = SYS_cachestat;
#else
  constexpr long kCall = 451;  // the same number on every architecture
#endif
  struct {
    uint64_t off, len;
  } range{0, 0};  // the whole file
  struct {
    uint64_t cache, dirty, writeback, evicted, recently_evicted;
  } st{};
  if (syscall(kCall, fd, &range, &st, 0u) != 0) return {};
  return {true, st.cache, st.dirty + st.writeback};
}

// The file's pages leave the page cache (POSIX_FADV_DONTNEED), when all of them are clean. An ids file is read once, when its
// conversation comes back, so the cache gains nothing by holding it, and the engine's own footprint then does not grow by every ids
// file it ever wrote. A file with a dirty page is left as it is (kLater): the kernel writes it in its own time, and dropping it
// meanwhile would start its write-out from this thread, free nothing and have the kernel drain every CPU's page lists.
// kDone: nothing of the file is in the cache now, or the kernel cannot say (then the pages are dropped unseen).
// PICO_OLD_DRIFT: nothing (the pages stay until the kernel wants them). PICO_OLD_ENDWORK: dropped unseen, and always kLater.
enum class Cool : uint8_t { kDone, kLater };
inline Cool uncache(int fd) {
#if defined(PICO_OLD_DRIFT)
  (void)fd;
  return Cool::kDone;
#elif defined(PICO_OLD_ENDWORK)
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  return Cool::kLater;
#else
  const Pages p = page_state(fd);
  if (p.known && p.cached == 0) return Cool::kDone;
  if (p.known && p.busy != 0) return Cool::kLater;
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  return Cool::kDone;
#endif
}

// ids written to the conversation's file (under a temporary name, then renamed: the file is whole or absent). Buffered, no sync:
// the kernel writes it in its own time and Keeper::settle then takes its pages out of the page cache.
inline bool write(const std::string& dir, int handle, const std::vector<int32_t>& ids, std::string* why, uint64_t* sum = nullptr, uint64_t seq = 0) {
  const std::string p = path(dir, handle, seq), tmp = p + ".new";
  unlink(tmp.c_str());
  const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0) {
    *why = tmp + ": " + std::strerror(errno);
    return false;
  }
  Head h{};
  std::memcpy(h.magic, kMagic, sizeof h.magic);
  h.count = ids.size();
  h.sum = keepfile::fnv(ids.data(), ids.size() * kIdBytes);
  if (sum) *sum = h.sum;
  auto all = [&](const void* data, size_t n) {
    const auto* b = static_cast<const uint8_t*>(data);
    size_t done = 0;
    while (done < n) {
      const ssize_t r = ::write(fd, b + done, n - done);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) return false;
      done += (size_t)r;
    }
    return true;
  };
  const bool ok = all(&h, sizeof h) && all(ids.data(), ids.size() * kIdBytes);
  const int err = errno;
  close(fd);
  if (!ok || rename(tmp.c_str(), p.c_str()) != 0) {
    *why = tmp + ": " + std::strerror(ok ? errno : err);
    unlink(tmp.c_str());
    return false;
  }
  return true;
}

// The file's header: its count and sum, checked against the file's size (a restart's look at a file the kept index names, without
// reading the ids). false: why says what (a missing file says "").
inline bool peek(const std::string& dir, int handle, uint64_t* count, uint64_t* sum, std::string* why, uint64_t seq = 0) {
  const std::string p = path(dir, handle, seq);
  const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    *why = errno == ENOENT ? "" : p + ": " + std::strerror(errno);
    return false;
  }
  struct stat s;
  Head h{};
  const bool ok = fstat(fd, &s) == 0 && S_ISREG(s.st_mode) && (uint64_t)s.st_size >= sizeof h && ::read(fd, &h, sizeof h) == (ssize_t)sizeof h &&
                  std::memcmp(h.magic, kMagic, sizeof h.magic) == 0 && (uint64_t)s.st_size == sizeof h + h.count * kIdBytes;
  close(fd);
  if (!ok) {
    *why = p + " is not an ids file of this server";
    return false;
  }
  *count = h.count, *sum = h.sum;
  return true;
}

// The ids back, checked against the file's own count, size and sum. false: why says what (a missing file says "").
inline bool read(const std::string& dir, int handle, std::vector<int32_t>* out, std::string* why, uint64_t seq = 0) {
  const std::string p = path(dir, handle, seq);
  const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    *why = errno == ENOENT ? "" : p + ": " + std::strerror(errno);
    return false;
  }
  struct stat s;
  Head h{};
  bool ok = fstat(fd, &s) == 0 && S_ISREG(s.st_mode) && (uint64_t)s.st_size >= sizeof h;
  auto all = [&](void* data, size_t n) {
    auto* b = static_cast<uint8_t*>(data);
    size_t done = 0;
    while (done < n) {
      const ssize_t r = ::read(fd, b + done, n - done);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) break;
      done += (size_t)r;
    }
    return done == n;
  };
  if (ok) ok = all(&h, sizeof h) && std::memcmp(h.magic, kMagic, sizeof h.magic) == 0 && (uint64_t)s.st_size == sizeof h + h.count * kIdBytes;
  if (!ok) {
    *why = p + " is not an ids file of this server";
    close(fd);
    return false;
  }
  out->resize((size_t)h.count);
  ok = all(out->data(), (size_t)(h.count * kIdBytes)) && keepfile::fnv(out->data(), (size_t)(h.count * kIdBytes)) == h.sum;
#ifdef PICO_OLD_ENDWORK
  uncache(fd);
#endif  // the read put the file in the page cache: its caller gives it a turn (Keeper::cool), nothing is dropped here
  close(fd);
  if (!ok) {
    out->clear();
    *why = p + " does not check out (a short read or a wrong sum)";
  }
  return ok;
}

// The conversation's file removed (a freed conversation leaves none behind).
inline void remove(const std::string& dir, int handle, uint64_t seq = 0) {
#ifndef PICO_OLD_RULES
  unlink(path(dir, handle, seq).c_str());
#else
  (void)dir, (void)handle, (void)seq;  // without the rule: the file stays
#endif
}

// What a conversation becomes when its ids are asked for back: kUse (they read back whole, the count the server recorded), or kFree (the file is
// gone, does not check out, or holds another count: the history cannot be trusted, so the conversation is freed whole, its state in the store
// with it; a conversation with an empty history would never be matched again and would only hold memory).
enum class Back : uint8_t { kUse, kFree };
inline Back back_verdict(bool read_ok, uint64_t got, uint64_t expected) {
#ifdef PICO_OLD_RULES
  (void)read_ok, (void)got, (void)expected;
  return Back::kUse;  // without the rule: it stays, with an empty history
#else
  return read_ok && got == expected ? Back::kUse : Back::kFree;
#endif
}

// An idle conversation whose ids are in memory: its handle, the clock of its last use, its positions.
struct Cand {
  int handle = 0;
  uint64_t used = 0;
  uint64_t positions = 0;
};

// The handles whose ids go out when the ids in memory (`in_memory_bytes`, all conversations') pass `cap_bytes`: the least
// recently used first (the lowest handle on a tie), until what is left is within the cap. Only the candidates' own bytes can
// leave; a sum that stays over the cap with every candidate out is a running request's, which the cap does not touch.
// `budget`: at most about this many bytes go out in one call (always at least one conversation), and at most `max_files` files, so a
// call at a request's end stays short (4 MiB of 8 KB histories would be 512 files); the idle call has neither.
// `need`, `need_files` (end_need, end_files): before the budget and the file count are counted, up to `need_files` conversations go
// out while fewer than `need` bytes have: what the request that just ended brought in. So one call writes at most
// `need_files` + `max_files` files. PICO_OLD_DRIFT: no need. PICO_OLD_ENDWORK: the need in up to 512 files.
inline std::vector<int> pick_out(std::vector<Cand> c, uint64_t in_memory_bytes, uint64_t cap_bytes, uint64_t budget = UINT64_MAX,
                                 int max_files = INT_MAX, uint64_t need = 0, int need_files = 0) {
  std::vector<int> out;
#ifdef PICO_OLD_DRIFT
  need = 0;
#endif
#ifdef PICO_OLD_ENDWORK
  if (need) need_files = 512;
#endif
#ifndef PICO_OLD_RULES
  std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return a.used != b.used ? a.used < b.used : a.handle < b.handle; });
  uint64_t for_need = 0, gone = 0;  // bytes out on the need's account, and on the budget's
  int n_need = 0, n = 0;            // files on each
  for (const Cand& x : c) {
    if (in_memory_bytes <= cap_bytes) break;
    if (x.positions == 0) continue;
    if (for_need < need && n_need < need_files) {
      ++n_need, for_need += x.positions * kIdBytes;
    } else {
      if ((n > 0 && gone >= budget) || n >= std::max(1, max_files)) break;
      ++n, gone += x.positions * kIdBytes;
    }
    out.push_back(x.handle);
    in_memory_bytes -= std::min(in_memory_bytes, x.positions * kIdBytes);
  }
#else
  (void)c, (void)in_memory_bytes, (void)cap_bytes, (void)budget, (void)max_files, (void)need, (void)need_files;  // without the rule: the ids stay in memory whatever their sum
#endif
  return out;
}

// When the cap is enforced: whenever the engine idles, and at every request's end, so that a server that never idles
// (steady traffic: a decoder always rotating) keeps its cap too. PICO_OLD_RULES: only when the whole engine idles (measured:
// 2.41 GiB of ids against the 1,024 MiB cap, 0 files, under traffic that never idled).
inline bool trim_due(bool idle, bool request_ended) {
#ifdef PICO_OLD_RULES
  (void)request_ended;
  return idle;
#else
  return idle || request_ended;
#endif
}
// What one call at a request's end may write: about one conversation of the 1M window (4 MiB of ids; fnv and the write cost about
// 1 ms a MiB, ESTIMATED), in at most 8 files. The idle call writes everything over the cap. One conversation larger than the budget
// (a 4M-window history, 16 MiB, ~20 ms) still goes alone: the call's line says so when it takes 5 ms or more.
constexpr uint64_t kEndBudget = 4ull << 20;
constexpr int kEndFiles = 8;
// The files whose turn one call takes (Keeper::settle), at a request's end and in the idle pass alike (the idle pass runs every
// idle tick, four times a second): more than one end writes, so the turns keep up with the writes.
// PICO_OLD_ENDWORK: the idle pass takes every turn that is due.
constexpr int kSettleFiles = 16;
inline int settle_cap(bool at_end) {
#ifdef PICO_OLD_ENDWORK
  return at_end ? kSettleFiles : INT_MAX;
#else
  (void)at_end;
  return kSettleFiles;
#endif
}
// What a request's end sends out before its budget and its file count are counted (pick_out's `need` and `need_files`): as many
// bytes as the request may have brought into memory, the buffers of its conversation's ids and of its fork base's (made for it, or
// read back from their files at its start), in at most one file for each of the two. The budget alone does not keep up with every
// request: a fork of a conversation that was in a file brings two histories, and 4 MiB send one of 4 MiB or more.
// So one end writes at most 2 + kEndFiles files and about its request's own bytes and the budget, whatever is over the cap; what
// it leaves over the cap the next ends send, kEndFiles files each, and the idle call the rest.
// PICO_OLD_DRIFT: no need.
inline uint64_t end_need(uint64_t own_bytes, uint64_t base_bytes) {
#ifdef PICO_OLD_DRIFT
  (void)own_bytes, (void)base_bytes;
  return 0;
#else
  return own_bytes + base_bytes;
#endif
}
inline int end_files(uint64_t own_bytes, uint64_t base_bytes) { return (own_bytes != 0) + (base_bytes != 0); }

// The whole pages inside a history's buffer that is about to be freed go back to the system now (MADV_DONTNEED). Freeing alone returns
// them only when malloc took the buffer from mmap: glibc raises its mmap threshold to the size of the largest mapped block freed (up to
// 32 MiB), after which buffers of a few MiB come from an arena, where a free page stays the process's until malloc_trim (which runs only
// at a checkpoint, while idle). The first and last 64 bytes are left alone (malloc's chunk headers sit next to them and its free list
// pointers in them). Returns the bytes given back. PICO_OLD_RULES: nothing (the free alone, as before).
inline size_t drop_pages(void* p, size_t bytes) {
#ifdef PICO_OLD_RULES
  (void)p, (void)bytes;
  return 0;
#else
  const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
  if (!p || pg == 0 || bytes < 128 + 2 * pg) return 0;
  const uintptr_t a = ((uintptr_t)p + 64 + pg - 1) & ~(pg - 1);
  const uintptr_t b = ((uintptr_t)p + bytes - 64) & ~(pg - 1);
  if (b <= a) return 0;
  return madvise((void*)a, (size_t)(b - a), MADV_DONTNEED) == 0 ? (size_t)(b - a) : 0;
#endif
}
// A history's memory, as the ids line counts it: what its buffer holds from malloc (its capacity), not only the positions in use. A
// history grows by push_back, which doubles the buffer: a 749K-position history can hold a buffer of 1M positions.
inline uint64_t held_bytes(const std::vector<int32_t>& v) {
#ifdef PICO_OLD_RULES
  return (uint64_t)v.size() * kIdBytes;
#else
  return (uint64_t)v.capacity() * kIdBytes;
#endif
}
// The history freed, its pages first (drop_pages).
inline void free_history(std::vector<int32_t>* v) {
  drop_pages(v->data(), v->capacity() * kIdBytes);
  std::vector<int32_t>().swap(*v);
}

// The files of the conversations' ids on one directory, and the rule that keeps a crash safe: a file a kept index names is never
// changed. Every put is a new file (<handle>.<seq>.ids, the whole history); a file leaves the disk only when no index names it: a
// conversation's superseded files at its next put, except the one the last index on the disk names (adopt, committed), which goes
// when `committed` says an index naming the survivors is on the disk. After a crash the last index finds every file it names whole.
// PICO_OLD_RULES: a put replaces the conversation's one file (<handle>.ids) in place, so an index written before it names a
// file that no longer matches.
// A freed conversation's files go at once too (drop), again but the one the last index names; and a file leaves the page cache once
// the kernel has written it (settle). PICO_OLD_DRIFT: under an index a freed conversation's files and their entries here
// stay until the next index, which is written only while the engine idles, and no file leaves the page cache.
class Keeper {
 public:
  struct Ref {
    uint64_t seq = 0;  // the file's seq (0: none)
    uint64_t sum = 0;  // its header's sum
  };
  Keeper(std::string dir, bool index_on, uint64_t seq0) : dir_(std::move(dir)), index_on_(index_on), seq_(seq0) {}

  // The ids written to a new file; *out names it. The conversation's earlier files stay until an index that does not name them is on disk.
  // `now`: the caller's clock, seconds (settle's): the file's turn to leave the page cache is kCoolS after it.
  bool put(int handle, const std::vector<int32_t>& ids, Ref* out, std::string* why, double now = 0) {
#ifndef PICO_OLD_RULES
    const uint64_t seq = ++seq_;
#else
    const uint64_t seq = 0;
#endif
    uint64_t sum = 0;
    if (!write(dir_, handle, ids, why, &sum, seq)) return false;
    auto& have = files_[handle];
    have.insert(seq);
    // the conversation's earlier files go now, but the one the last index on the disk names (with an index: a crash comes back to
    // it). Before the cap held at every request's end they went only at the next index (committed), which runs while idle: under traffic that never idles each
    // read-back, run and move out left one more whole history on the disk.
    const auto nm = named_.find(handle);
    for (auto it = have.begin(); it != have.end();) {
      if (*it != seq && !(index_on_ && nm != named_.end() && nm->second == *it)) remove(dir_, handle, *it), it = have.erase(it);
      else ++it;
    }
    out->seq = seq, out->sum = sum;
    cool(handle, seq, now);
    return true;
  }
  // A file that is in the page cache now (written, or read back) gets its turn kCoolS from `now`. The queue holds kCoolMax turns: past
  // that the oldest is dropped, and its file's pages stay until the kernel wants them.
  static constexpr double kCoolS = 40;
  static constexpr size_t kCoolMax = 4096;
  void cool(int handle, uint64_t seq, double now) {
#ifndef PICO_OLD_DRIFT
    cool_.push_back({handle, seq, now + kCoolS, 0});
#ifndef PICO_OLD_ENDWORK
    while (cool_.size() > kCoolMax) cool_.pop_front();
#endif
#else
    (void)handle, (void)seq, (void)now;
#endif
  }
  // The turns that are due, at most `max_turns` of them a call (settle_cap): each file's clean pages leave the page cache (uncache).
  // With the kernel's usual settings a dirty page is written within about 35 s, so at its turn the file is clean and goes. A file
  // with a dirty page still has one more turn, kCoolS later, and after that is the kernel's. A turn whose file is removed counts
  // like any other: a call looks at `max_turns` files at most. Returns the turns taken.
  // So the page cache holds the ids files of the last two periods and of the turns still queued, however many go out.
  int settle(double now, int max_turns = INT_MAX) {
    int n = 0;
    while (!cool_.empty() && cool_.front().due <= now && n < max_turns) {
      const Turn c = cool_.front();
      cool_.pop_front();
      const int fd = open(path(dir_, c.handle, c.seq).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
#ifndef PICO_OLD_ENDWORK
      ++n;
      if (fd < 0) continue;
#else
      if (fd < 0) continue;
      ++n;
#endif
      const Cool r = uncache(fd);
      close(fd);
      if (r == Cool::kLater && c.turn == 0) cool_.push_back({c.handle, c.seq, now + kCoolS, 1});
    }
    return n;
  }
  size_t cooling() const { return cool_.size(); }
  // A file the loaded index names (and its seq counts for the next one).
  void adopt(int handle, uint64_t seq) {
    files_[handle].insert(seq);
    named_[handle] = seq;
    seq_ = std::max(seq_, seq);
  }
  // The conversation is freed: its files go now, but the one the last index on the disk names (with an index: a crash comes back
  // to that conversation and its file), which goes with the next index. So the files on the disk and their entries here are those of
  // the conversations that live and of those the last index names, however long the engine goes without writing an index.
  void drop(int handle) {
#ifdef PICO_OLD_DRIFT
    if (index_on_) return;
#endif
    const auto it = files_.find(handle);
    if (it == files_.end()) return;
    const auto nm = named_.find(handle);
    for (auto q = it->second.begin(); q != it->second.end();) {
      if (index_on_ && nm != named_.end() && nm->second == *q) ++q;
      else remove(dir_, handle, *q), q = it->second.erase(q);
    }
    if (it->second.empty()) files_.erase(it);
  }
  // An index that names `named` (handle -> seq) is on the disk: every other file is removed.
  void committed(const std::map<int, uint64_t>& named) {
    named_ = named;
    for (auto it = files_.begin(); it != files_.end();) {
      const auto n = named.find(it->first);
      for (auto q = it->second.begin(); q != it->second.end();) {
        if (n != named.end() && n->second == *q) ++q;
        else remove(dir_, it->first, *q), q = it->second.erase(q);
      }
      it = it->second.empty() ? files_.erase(it) : std::next(it);
    }
  }
  Named names() const {
    Named n;
    for (const auto& [h, v] : files_)
      for (const uint64_t q : v) n.insert({h, q});
    return n;
  }
  size_t count() const {
    size_t n = 0;
    for (const auto& [h, v] : files_) n += v.size();
    return n;
  }
  const std::string& dir() const { return dir_; }

 private:
  std::string dir_;
  bool index_on_;
  uint64_t seq_;
  std::map<int, std::set<uint64_t>> files_;
  std::map<int, uint64_t> named_;  // the files the last index on the disk names (adopt, committed): never removed before the next
  struct Turn {
    int handle;
    uint64_t seq;
    double due;  // settle's clock at its turn
    int turn;    // 0: its first, 1: its second and last
  };
  std::deque<Turn> cool_;  // the files that may be in the page cache, in the order of their turns (settle); at most kCoolMax
};

}  // namespace idsfile

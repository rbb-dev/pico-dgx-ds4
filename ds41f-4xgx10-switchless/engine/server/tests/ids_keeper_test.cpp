// server/ids_file.h's Keeper under a kept index: a conversation's superseded ids files go at its next put, but
// the one the last index on the disk names stays until an index that does not name it is on the disk. Uses only the Keeper API of
// pico main 1dab8da (put, adopt, committed, count), so the same file builds against that header: there every put under an index
// keeps every file until the next index (4 files after 3 puts beside the named one), and the cases marked "red" fail. Host only.
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "../ids_file.h"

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
}  // namespace

int main() {
  char tmpl[] = "/tmp/ids_keeper_test.XXXXXX";
  const std::string dir = mkdtemp(tmpl) ? tmpl : "";
  check(!dir.empty(), "fixture: a scratch directory");
  std::string why;
  const std::vector<int32_t> ids(1000, 7);
  // with an index: the last index named handle 5's file of seq 3 (the start adopted it)
  {
    check(idsfile::write(dir, 5, ids, &why, nullptr, 3), "fixture: the file the last index names (5.3.ids)");
    idsfile::Keeper k(dir, true, 10);
    k.adopt(5, 3);
    idsfile::Keeper::Ref r1, r2, r3;
    check(k.put(5, ids, &r1, &why) && k.put(5, ids, &r2, &why) && k.put(5, ids, &r3, &why), "three puts of the conversation's ids (read back, run, out again)");
    check(exists(idsfile::path(dir, 5, 3)), "the file the last index names stays (a crash comes back to it)");
    check(exists(idsfile::path(dir, 5, r3.seq)), "the newest file is there");
    check(!exists(idsfile::path(dir, 5, r1.seq)) && !exists(idsfile::path(dir, 5, r2.seq)), "red: the superseded files are gone at the next put");
    check(k.count() == 2, "red: two files for the conversation (the named one and the newest), not four");
    k.committed({{5, r3.seq}});  // an index naming the newest is on the disk
    check(!exists(idsfile::path(dir, 5, 3)) && exists(idsfile::path(dir, 5, r3.seq)) && k.count() == 1, "an index naming the newest: the old named file goes");
    idsfile::Keeper::Ref r4;
    check(k.put(5, ids, &r4, &why) && exists(idsfile::path(dir, 5, r3.seq)) && k.count() == 2, "the next put keeps the newly named file");
    k.committed({});
    unlink(idsfile::path(dir, 5, r4.seq).c_str());
  }
  // without an index: one file a conversation, as before
  {
    idsfile::Keeper k(dir, false, 100);
    idsfile::Keeper::Ref a, b;
    check(k.put(6, ids, &a, &why) && k.put(6, ids, &b, &why) && !exists(idsfile::path(dir, 6, a.seq)) && exists(idsfile::path(dir, 6, b.seq)) && k.count() == 1,
          "no index: a put replaces the conversation's file");
    unlink(idsfile::path(dir, 6, b.seq).c_str());
  }
  rmdir(dir.c_str());
  std::printf("%s\n", fails ? "ids_keeper_test FAILED" : "ids_keeper_test passed");
  return fails ? 1 : 0;
}

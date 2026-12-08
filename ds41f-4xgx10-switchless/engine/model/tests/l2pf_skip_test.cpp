// DSGB10_L2PF_SKIP's parser: every accepted text means what it says; every other text is refused.
#include <cstdio>
#include "model/l2pf_skip.h"

static int fails = 0, checks = 0;
static void ok(const char* s, int lo, int hi, int wins) {
  ++checks;
  l2pf::Skip k;
  if (!l2pf::parse(s, 128, k) || k.lo != lo || k.hi != hi || k.wins != wins) {
    ++fails;
    std::printf("FAIL accept \"%s\": %d-%d wins %x\n", s, k.lo, k.hi, k.wins);
  }
}
static void bad(const char* s) {
  ++checks;
  l2pf::Skip k;
  if (l2pf::parse(s, 128, k)) {
    ++fails;
    std::printf("FAIL refuse \"%s\": read as %d-%d wins %x\n", s, k.lo, k.hi, k.wins);
  }
}
int main() {
  ok("13-16", 13, 16, 0x1e);
  ok("13-16:3", 13, 16, 0x08);
  ok("33-128:12", 33, 128, 0x06);
  ok("1-1:4", 1, 1, 0x10);
  bad("13-16:");
  bad("13-16 :3");
  bad("13-16,3");
  bad("13-16x");
  bad(" +13-16");
  bad("+13-16");
  bad("13-16:11111113x");
  bad("13-16:5");
  bad("0-4");
  bad("16-13");
  bad("13-129");
  bad("13");
  bad("-16");
  bad("13--16");
  std::printf("l2pf_skip_test: %d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}

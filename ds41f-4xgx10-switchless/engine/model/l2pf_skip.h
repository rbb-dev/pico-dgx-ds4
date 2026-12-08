#pragma once
// DSGB10_L2PF_SKIP=LO-HI[:WINDOWS]: the steps of LO..HI rows skip the L2 prefetch of the named windows (digits 1-4; none named:
// all four). The whole text is read: anything else in it refuses the value (a typo never selects other windows than written).
namespace l2pf {

struct Skip {
  int lo = 1, hi = 0, wins = 0;  // hi < lo: nothing skipped; wins: bit w set for window w
};

// false: the text is not LO-HI[:WINDOWS] with 1 <= LO <= HI <= max_rows and windows digits 1-4
inline bool parse(const char* s, int max_rows, Skip& out) {
  auto num = [](const char*& p, int& v) {
    if (*p < '0' || *p > '9') return false;
    long x = 0;
    while (*p >= '0' && *p <= '9') {
      x = x * 10 + (*p++ - '0');
      if (x > 1000000) return false;
    }
    v = (int)x;
    return true;
  };
  Skip k;
  const char* p = s;
  if (!num(p, k.lo) || *p++ != '-' || !num(p, k.hi)) return false;
  if (k.lo < 1 || k.hi < k.lo || k.hi > max_rows) return false;
  if (*p == 0) {
    k.wins = 0x1e;
  } else {
    if (*p++ != ':' || *p == 0) return false;
    for (; *p; ++p) {
      if (*p < '1' || *p > '4') return false;
      k.wins |= 1 << (*p - '0');
    }
  }
  out = k;
  return true;
}

}  // namespace l2pf

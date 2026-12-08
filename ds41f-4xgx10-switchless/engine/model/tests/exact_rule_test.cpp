// The exact shared steps' settings (model/exact_rule.h), on the host, no GPU. Holds:
//  H1  DSGB10_NORM_EXACT: unset / empty / 0 / 1 are values; 2, -1, "01x", " 1", "1 " and "on" are refused
//  H2  DSGB10_WIDE_EXACT: every value 0..95 without bit 32 is a value (and returns itself); 32..63 with bit 32, 96 and up, signs
//      and text are refused; 95 is the whole exact wide body
//  H3  DSGB10_WIDE_EXACT_MT: 1 and 2 only, default 1; GQ: 0, 2, 4 and each plus 16, default 0; R16_EXACT: 0..63
//  H3b DSGB10_WIDE_EXACT_RS: 0, 1 and 2 only, default 0; rs_runs: mode 2 puts wq_a + wkv on the row-group kernel up to 80 rows and
//      wq_b with the indexer's head up to 32, every other site and row count on the slice-serial kernel (RED with -DPICO_OLD_RULES)
//  H4  env_error names the first setting outside its range, with its text, and says 0 for a good set; unset settings are good
//  H5  the defaults are the present behaviour: every parser of an unset setting returns 0 (MT: 1)
//  H6  DSGB10_WIDE_EXACT_SH: 0 and 1 are values; unset / empty follow DSGB10_WIDE_SH (the second argument); 2, -1, "01", "on" are refused;
//      env_error names it with its text, and the five-setting overload still says 0 for a good set
//  H7  DSGB10_WIDE (wide_rows): the row limit of a start for a 64 and a 96 build: 17..build taken, above it the build's, 16 and under 0
//  H8  DSGB10_NARROW_MOE: off when unset, empty or 0; 2..16 and each plus 32 are values; 1, 17..33, 49 and up, signs and text are refused
//  H9  wide_disagree: four ranks alike agree; one rank of another build limit, another DSGB10_WIDE in force, or another DSGB10_WIDE_PRICE
//      ratio is named (rank and both values). Its RED: built with -DPICO_OLD_RULES (no comparison) H9 fails
// Every row has its control: a parser that accepts everything, or one that refuses one value too many, compiled into this test must
// FAIL the same check (reported as "control rejected").
// Command: exact_rule_test (exit 0 = all pass)
#include <cstdio>
#include <cstring>
#include <string>

#include "model/exact_rule.h"

namespace {

int fails = 0, checks = 0;
bool quiet = false;  // the controls' expected failures are not printed
void check(bool ok, const char* what, long a = 0, long b = 0) {
  ++checks;
  if (ok) return;
  if (++fails <= 40 && !quiet) std::printf("FAIL: %s (%ld, %ld)\n", what, a, b);
}

// the wrong rules the controls run
int accept_all(const char* e) { return e && *e ? std::atoi(e) : 0; }  // no range at all
int off_by_one_wide(const char* e) {                                   // refuses 95
  const int v = model::exact::wide_exact(e);
  return v == 95 ? -1 : v;
}

// each check runs against the real parser and the control: the control must fail it
template <class F>
void both(const char* what, F&& body) {
  const int before = fails;
  body(+[](const char* e) { return model::exact::wide_exact(e); }, false);
  const bool real_ok = fails == before;
  const int mid = fails, cmid = checks;
  quiet = true;
  body(accept_all, true);
  body(off_by_one_wide, true);
  quiet = false;
  const bool control_failed = fails > mid;
  fails = mid, checks = cmid;  // the controls' failures are expected: not counted
  check(control_failed, what);
  if (real_ok && control_failed) std::printf("control rejected: %s\n", what);
}

}  // namespace

int main() {
  using namespace model::exact;

  // H1
  check(norm_exact(nullptr) == 0 && norm_exact("") == 0 && norm_exact("0") == 0 && norm_exact("1") == 1, "H1 norm values");
  for (const char* bad : {"2", "-1", "01x", " 1", "1 ", "on", "10", "1.0"}) check(norm_exact(bad) == -1, bad);

  // H2
  int wide_bad = 0;
  for (int v = 0; v <= 200; ++v) {
    char t[16];
    std::snprintf(t, sizeof t, "%d", v);
    const bool allowed = v <= 95 && !(v & 32);
    if (allowed ? wide_exact(t) != v : wide_exact(t) != -1) ++wide_bad;
  }
  check(wide_bad == 0, "H2 wide values 0..200 (allowed: 0..95 without bit 32)", wide_bad);
  check(wide_exact("95") == 95 && wide_exact("95") == (kWideFamilies | kWideRowGroup), "H2 95 is the whole exact wide body");
  for (const char* bad : {"-1", "96", "127", "32", "33", "x", "9 5", "0x5f", "+95"}) check(wide_exact(bad) == -1, bad);
  check(wide_exact(nullptr) == 0 && wide_exact("") == 0, "H2 unset is 0");

  // H3
  check(wide_mt(nullptr) == 1 && wide_mt("") == 1 && wide_mt("1") == 1 && wide_mt("2") == 2, "H3 mt values");
  for (const char* bad : {"0", "3", "-1", "x", "12"}) check(wide_mt(bad) == -1, bad);
  for (const char* good : {"0", "2", "4", "16", "18", "20"}) check(wide_gq(good) == std::atoi(good), good);
  for (const char* bad : {"1", "3", "5", "6", "8", "17", "19", "32", "-2", "x"}) check(wide_gq(bad) == -1, bad);
  int r16_bad = 0;
  for (int v = 0; v <= 100; ++v) {
    char t[16];
    std::snprintf(t, sizeof t, "%d", v);
    if (v <= 63 ? r16_exact(t) != v : r16_exact(t) != -1) ++r16_bad;
  }
  check(r16_bad == 0, "H3 r16 values 0..100 (allowed 0..63)", r16_bad);

  // H4
  char msg[200];
  check(env_error(nullptr, nullptr, nullptr, nullptr, nullptr, msg, sizeof msg) == 0, "H4 all unset is good");
  check(env_error("1", "95", "2", "4", "0", msg, sizeof msg) == 0, "H4 the served set is good");
  check(env_error("2", "96", "3", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_NORM_EXACT=2"), "H4 names the first", 0, 0);
  check(env_error("1", "96", "3", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT=96"), "H4 wide", 0, 0);
  check(env_error("1", "95", "3", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_MT=3"), "H4 mt", 0, 0);
  check(env_error("1", "95", "2", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_GQ=1"), "H4 gq", 0, 0);
  check(env_error("1", "95", "2", "4", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_R16_EXACT=64"), "H4 r16", 0, 0);

  // H3b DSGB10_WIDE_EXACT_RS: 0, 1 and 2 only, default 0; env_error(msg, n) names it
  check(wide_rs(nullptr) == 0 && wide_rs("") == 0 && wide_rs("0") == 0 && wide_rs("1") == 1 && wide_rs("2") == 2, "H3b rs values");
  for (const char* bad : {"3", "-1", "x", "10", "01 "}) check(wide_rs(bad) == -1, bad);
  // the slice-serial kernel by site and rows (mode 2), every site at every row count (1), none (0)
  check(!rs_runs(2, kRsWqaWkv, 17) && !rs_runs(2, kRsWqaWkv, 64) && !rs_runs(2, kRsWqaWkv, 80) && rs_runs(2, kRsWqaWkv, 81) &&
            rs_runs(2, kRsWqaWkv, 128),
        "RED: wq_a + wkv runs the row-group kernel up to 80 rows (faster or equal), the slice-serial one above");
  check(!rs_runs(2, kRsWqbIx, 17) && !rs_runs(2, kRsWqbIx, 32) && rs_runs(2, kRsWqbIx, 33) && rs_runs(2, kRsWqbIx, 128),
        "RED: wq_b with the indexer's head runs the row-group kernel up to 32 rows");
  check(rs_runs(2, kRsWqb, 17) && rs_runs(2, kRsWob, 17) && rs_runs(2, kRsEngram, 17) && rs_runs(2, kRsWob, 128),
        "wq_b alone, wo_b and the Engram's GEMV keep the slice-serial kernel at every row count");
  for (int site = 0; site <= kRsEngram; ++site)
    for (int r : {17, 32, 64, 96, 128}) check(rs_runs(1, site, r) && !rs_runs(0, site, r), "modes 1 and 0: every site, every row count");
  setenv("DSGB10_WIDE_EXACT_RS", "3", 1);
  check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_RS=3"), "H3b env_error names RS=3", 0, 0);
  setenv("DSGB10_WIDE_EXACT_RS", "2", 1);
  check(!(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_RS")), "H3b RS=2 is a value", 0, 0);
  unsetenv("DSGB10_WIDE_EXACT_RS");

  // H5
  check(norm_exact(nullptr) == 0 && wide_exact(nullptr) == 0 && wide_gq(nullptr) == 0 && r16_exact(nullptr) == 0 && wide_mt(nullptr) == 1,
        "H5 the defaults are the present behaviour");

  // H6
  check(wide_exact_sh("1", false) == 1 && wide_exact_sh("0", true) == 0, "H6 0 and 1 are values whatever WIDE_SH says");
  check(wide_exact_sh(nullptr, true) == 1 && wide_exact_sh("", true) == 1 && wide_exact_sh(nullptr, false) == 0 && wide_exact_sh("", false) == 0,
        "H6 unset follows DSGB10_WIDE_SH");
  for (const char* bad : {"2", "-1", "01", "on", " 1", "1 ", "10", "1.0"}) check(wide_exact_sh(bad, true) == -1, bad);
  check(env_error("1", "95", "2", "4", "0", "1", msg, sizeof msg) == 0, "H6 the served set with the setting is good");
  check(env_error("1", "95", "2", "4", "0", "2", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_SH=2"), "H6 names it", 0, 0);
  check(env_error(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, msg, sizeof msg) == 0, "H6 all unset, with the setting, is good");
  {  // control: a parser with no range (any number is a value) must fail the refusals above
    auto accept_any = [](const char* e) { return e && *e ? std::atoi(e) : 0; };
    quiet = true;
    const int mid = fails, cmid = checks;
    check(accept_any("2") == -1, "control");
    const bool failed = fails > mid;
    fails = mid, checks = cmid;
    quiet = false;
    check(failed, "H6 control: a parser with no range is caught by 2");
  }

  // H7: DSGB10_WIDE, the row limit of a start (wide_rows(value, decode rows, the build's rows)): the limit's range for a 64 and a 96 build
  {
    bool clamped = true;
    check(wide_rows(nullptr, 16, 64) == 0 && wide_rows("", 16, 64) == 0 && wide_rows("0", 16, 64) == 0 && wide_rows("16", 16, 64) == 0,
          "H7 unset, empty, 0 and 16: the steps stay within 16 rows");
    check(wide_rows("17", 16, 64) == 17 && wide_rows("48", 16, 64) == 48 && wide_rows("64", 16, 64) == 64, "H7 a 64 build takes 17 to 64");
    check(wide_rows("65", 16, 64, &clamped) == 64 && clamped, "H7 a 64 build clamps 65 to 64 and says so");
    check(wide_rows("96", 16, 64, &clamped) == 64 && clamped, "H7 a 64 build clamps 96 to 64 and says so (the limit asked is not the limit in force)");
    check(wide_rows("64", 16, 64, &clamped) == 64 && !clamped, "H7 64 on a 64 build is not clamped");
    check(wide_rows("65", 16, 96) == 65 && wide_rows("80", 16, 96) == 80 && wide_rows("81", 16, 96) == 81 && wide_rows("96", 16, 96) == 96,
          "H7 a 96 build takes 65 to 96");
    check(wide_rows("96", 16, 96, &clamped) == 96 && !clamped, "H7 96 on a 96 build is not clamped");
    check(wide_rows("97", 16, 96, &clamped) == 96 && clamped && wide_rows("128", 16, 96) == 96, "H7 a 96 build clamps 97 and 128 to 96");
    check(wide_rows("64", 16, 96) == 64, "H7 the null arm: 64 on a 96 build is a 64-row limit");
  }

  // H8: DSGB10_NARROW_MOE, against the list written out
  {
    check(narrow_moe(nullptr) == 0 && narrow_moe("") == 0 && narrow_moe("0") == 0, "H8 unset, empty and 0 are off");
    int wrong = 0, wrong_all = 0;
    for (int v = 1; v <= 80; ++v) {
      const std::string t = std::to_string(v);
      const bool good = (v >= 2 && v <= 16) || (v >= 34 && v <= 48);
      wrong += narrow_moe(t.c_str()) != (good ? v : -1);
      wrong_all += accept_all(t.c_str()) != (good ? v : -1);
    }
    check(wrong == 0, "H8 1..80: 2..16 and 34..48 are values, the rest is refused", wrong);
    check(wrong_all > 0, "H8 control: a parser with no range is caught");
    for (const char* t : {"-9", "9x", " 9", "9 ", "on"}) check(narrow_moe(t) == -1, "H8 text is refused");
  }

  // H9: the wide steps' settings across the four ranks
  {
    WideAgree a[4];
    for (auto& x : a) x.build_rows = 128, x.wide_rows = 128;
    char msg[256];
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 four ranks alike agree");
    a[2].build_rows = 96, a[2].wide_rows = 96;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSK_WIDE_ROWS") && std::strstr(msg, "rank 2") && std::strstr(msg, "96"),
          "H9 a rank built for 96 beside 128 is named");
    a[2].build_rows = 128;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE") && std::strstr(msg, "rank 2"),
          "H9 a rank whose DSGB10_WIDE is 96 is named");
    a[2].wide_rows = 128, a[3].price[1] = 1.2f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_PRICE") && std::strstr(msg, "rank 3"),
          "H9 a rank with its own DSGB10_WIDE_PRICE is named");
    for (auto& x : a) x.price[1] = 1.2f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 the same prices on all four agree");
    // the gate's other per-rank inputs (RED: built with -DPICO_AGREE_LIMITS_ONLY, which compares the limits only, these FAIL)
    for (auto& x : a) x.cost[0] = 15.5f, x.cost[1] = 3.33f, x.cost[2] = 57.f, x.cost[3] = 1.1f, x.trim16 = 1, x.tc[0] = 19.f, x.tc[1] = 2.9f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 the served cost and trim on all four agree");
    a[1].cost[3] = 0.01f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_COST") && std::strstr(msg, "rank 1"),
          "H9 gate a rank with its own DSGB10_WIDE_COST is named");
    a[1].cost[3] = 1.1f, a[3].smin = 0.5f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_SMIN") && std::strstr(msg, "rank 3"),
          "H9 gate a rank with its own DSGB10_WIDE_SMIN is named");
    a[3].smin = 0.f, a[2].trim16 = 0;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_BATCH_TRIM") && std::strstr(msg, "rank 2"),
          "H9 gate a rank with the trim off is named");
    a[2].trim16 = 1, a[2].tc[1] = 3.f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_BATCH_TRIM_COST") && std::strstr(msg, "rank 2"),
          "H9 gate a rank with its own DSGB10_BATCH_TRIM_COST is named");
    // every other per-rank input of the rows, gates and draft pass, and the confidence network's file
    // (RED: built with -DPICO_AGREE_NO_ENV, which leaves them out, these FAIL)
    a[2].tc[1] = a[0].tc[1];
    for (int r = 0; r < 4; ++r) {
      for (int i = 0; i < kAgreeEnvN; ++i) a[r].env[i] = env_text_hash(i % 3 ? "4" : nullptr);
      a[r].cf_file = fnv32("weights", 7) | 1u;
    }
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 env the same settings and file on all four agree");
    a[3].env[1] = env_text_hash("6");  // DSGB10_WIDE_S=6 on rank 3 only
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_S") && std::strstr(msg, "rank 3"),
          "H9 env red: a rank with its own DSGB10_WIDE_S is named");
    a[3].env[1] = a[0].env[1], a[1].env[0] = env_text_hash("1");  // DSGB10_BUDGET set on rank 1 only
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_BUDGET") && std::strstr(msg, "rank 1"),
          "H9 env red: a setting set on one rank and unset on rank 0 is named");
    a[1].env[0] = a[0].env[0], a[2].cf_file = fnv32("weightz", 7) | 1u;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_CF_MLP") && std::strstr(msg, "rank 2"),
          "H9 env red: a rank whose confidence network file differs is named");
    check(env_text_hash("") != env_text_hash(nullptr), "H9 env an empty setting is not an unset one");
    static_assert(kAgreeEnvN == 17, "the agreement's names: each one needs its case below");
    for (const char* name : {"DSGB10_CF_TAIL", "DSGB10_WIDE_AR", "DSGB10_RING_RSBAL"}) {  // each one is compared
      int i = 0;
      while (i < kAgreeEnvN && std::strcmp(kAgreeEnv[i], name) != 0) ++i;
      check(i < kAgreeEnvN, "H9 env: the name is in the agreement");
      if (i == kAgreeEnvN) continue;
      const uint32_t keep = a[2].env[i];
      a[2].env[i] = env_text_hash("7");
      check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, kAgreeEnv[i]) && std::strstr(msg, "rank 2") &&
                std::strstr(msg, a[0].env[i] ? "another value" : "unset on rank 0"), "H9 env red: a rank's own DSGB10_CF_TAIL / _WIDE_AR / _RING_RSBAL is named");
      a[2].env[i] = keep;
    }
    a[1].env[2] = 0, a[0].env[2] = env_text_hash("1");  // set on rank 0, unset on rank 1
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "unset on that rank") && std::strstr(msg, "rank 1"),
          "H9 env red: a setting rank 0 has and another rank lacks says that rank lacks it");
  }

  // the controls: the wrong rules must fail the checks above
  both("control: no range (accept_all) is caught by 96 and 32", [](int (*f)(const char*), bool) {
    check(f("96") == -1, "96 refused");
    check(f("32") == -1, "32 refused");
  });
  both("control: refusing 95 is caught by 95", [](int (*f)(const char*), bool) { check(f("95") == 95, "95 accepted"); });

  std::printf("exact_rule_test: %d checks, %d failed\n", checks, fails);
  return fails != 0;
}

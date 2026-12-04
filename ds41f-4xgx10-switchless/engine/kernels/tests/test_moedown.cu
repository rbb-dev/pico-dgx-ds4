// k_moe_down_ra's NCH 1 (one bulk copy a unit, the code words a unit ahead, the union's first unit asked for between its two parts) and
// its pass forms (k_moe_up_rg's form 3 operands), also on today's three copies (NCH 3 + D2, DSGB10_DOWN_NCH=4), against NCH 3 (today's
// kernel) and k_moe_down_rg:
//   bits   every form's whole y (M x 5120 words) against k_moe_down_rg's and NCH 3's, on the served route and on spread unions, at 9 / 16 / 17 /
//          32 / 48 / 64 rows; the controls that must differ (the code words of the unit in place of its next one, a copy 16 bytes short,
//          the activation scale selectors swapped, on step 2 and on NCH 3 + D2)
//   time   TIME-A: k_moe_down_ra alone at 32 / 48 / 80 / 128 experts (384 picks), the four forms (NCH 3, step 1, step 2, NCH 3 + D2), each
//          twice, with the fit; warm (back to back) and cold (the L2 evicted before every timed launch)
//   attrs  registers, local (stack) bytes and blocks an SM of the NCH 1 kernels and of NCH 3 + D2
//   ncu    ncu <form 0..3> <real|U>: the workspace filled by the reference down, then the form's down kernel launched three times alone
//          (the kernel of a Nsight Compute page is the first launch matching k_moe_down_ra)
// Test only: moe.cu is built into this binary a second time with DSK_DOWNFIX_TEST (the hooks below and the controls' template values); the
// engine's moe.cu never sees it.
// usage: test_moedown [data dir, default ~/dsgb10-data/kerneltests ("" for it)] [bits|time|attrs|all|ncu <form> <route>]
// env: TK_ROUTES=<DSGB10_ROUTE_DUMP file> (required), TK_ROUTE_STEP (index among the 64-row records, default 0), TK_ROUTE_LAYER (0..39, default 20).
// Warm times are back to back, cold times have the L2 evicted (a 64 MiB write) before every launch: the median of 20 launches after 3
// warm-ups, two passes over all cases (run 1, run 2); a case's four forms run one after the other on the same route. Nothing is reset by the test: it never restores a setting by itself on a failure.
// The tests of test_kernels.cu (its helpers, its synthetic stand-ins for the weights) are included whole; its main is renamed.
#define main test_kernels_main
#include "kernels/tests/test_kernels.cu"
#undef main

namespace dsk {
// moe.cu's test hooks (compiled with DSK_DOWNFIX_TEST)
void moedown_set_fx(int fx);
int moedown_attrs(int nch, int fx, int* regs, size_t* smem_bytes, size_t* local_bytes);
}  // namespace dsk

namespace {

constexpr int kE = 384, kI = 576, kD = 5120;  // experts a layer, intermediate rows, hidden size (per rank)
constexpr int kLayersN = 40, kRows = 64, kPicks = 6;

// model/impl.h RouteRec: one record a finished step, rank 0 (the engine's header is not included here)
struct RouteRec {
  uint32_t step;
  int32_t R;
  int32_t slot[kRows], pos[kRows];
  int16_t e[kLayersN][kRows][kPicks];
};
static_assert(sizeof(RouteRec) == 8 + 2 * kRows * 4 + kLayersN * kRows * kPicks * 2, "RouteRec is packed as the engine writes it");

struct Route {
  std::vector<int> ids;  // [64 * 6]
  std::string name;
  int U = 0;
  std::vector<int> counts;  // picks of each expert
};

static void route_finish(Route* r) {
  r->counts.assign(kE, 0);
  for (int id : r->ids) r->counts[id]++;
  r->U = 0;
  for (int c : r->counts) r->U += c > 0;
}

// the served route: record TK_ROUTE_STEP (counted among the 64-row records), layer TK_ROUTE_LAYER
static Route load_route() {
  const char* path = getenv("TK_ROUTES");
  if (!path || !path[0]) die("test_moedown: TK_ROUTES=<route dump file> is required");
  long want = 0, layer = 20;
  if (const char* e = getenv("TK_ROUTE_STEP"); e && e[0]) want = atol(e);
  if (const char* e = getenv("TK_ROUTE_LAYER"); e && e[0]) layer = atol(e);
  if (want < 0 || layer < 0 || layer >= kLayersN) die("test_moedown: TK_ROUTE_STEP %ld / TK_ROUTE_LAYER %ld out of range", want, layer);
  FILE* f = fopen(path, "rb");
  if (!f) die("test_moedown: cannot open %s", path);
  std::vector<RouteRec> buf(1);
  long file_idx = 0, found = -1, nrec = 0;
  Route r;
  while (fread(buf.data(), sizeof(RouteRec), 1, f) == 1) {
    ++nrec;
    const RouteRec& rec = buf[0];
    if (rec.R == kRows) {
      if (found + 1 == want) {
        found = want;
        r.ids.resize(kRows * kPicks);
        for (int i = 0; i < kRows; ++i)
          for (int k = 0; k < kPicks; ++k) {
            const int id = rec.e[layer][i][k];
            if (id < 0 || id >= kE) die("test_moedown: expert id %d in record %ld", id, file_idx);
            r.ids[i * kPicks + k] = id;
          }
        char nm[160];
        snprintf(nm, sizeof nm, "route %s record %ld (64-row record %ld, engine step %u) layer %ld", path, file_idx, want, rec.step, layer);
        r.name = nm;
        break;
      }
      ++found;
    }
    ++file_idx;
  }
  fclose(f);
  if (r.ids.empty()) die("test_moedown: %s has no 64-row record number %ld (%ld records read)", path, want, nrec);
  route_finish(&r);
  return r;
}

// test_rg's routing 0 on U experts: 384 picks over exactly U experts (no row picks one twice for U >= 6), the ids spread over the pool
static Route spread_route(int U) {
  Route r;
  r.ids.resize(kRows * kPicks);
  for (int i = 0; i < kRows * kPicks; ++i) r.ids[i] = (int)(((long)((i * 37 + 11) % U) * 23 + 7) % kE);
  char nm[96];
  snprintf(nm, sizeof nm, "synthetic spread, %d picks over %d experts", kRows * kPicks, U);
  r.name = nm;
  route_finish(&r);
  return r;
}

static std::vector<int> hottest(const Route& r, int n) {
  std::vector<int> o(kE);
  for (int i = 0; i < kE; ++i) o[i] = i;
  std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return r.counts[a] > r.counts[b]; });
  o.resize(n);
  return o;
}

// ---- the weights, the activations and the workspaces: test_rg's MoE section on a pool of all 384 experts (code scales, 98 % coded)
struct Pool {
  dsk::MoeWeights w{};
  __nv_bfloat16* dx = nullptr;
  uint8_t *dq = nullptr, *dqs = nullptr, *ws = nullptr;
  float *y = nullptr, *yref = nullptr, *y3 = nullptr, *dwts = nullptr;
  int* didx = nullptr;
};
static Pool g_pool;

static void pool_setup() {
  Pool& P = g_pool;
  Npy x = Lr("moe_x");
  Npy shw1 = Lr("moe_shw1"), shs1 = Lr("moe_shs1"), shw3 = Lr("moe_shw3"), shs3 = Lr("moe_shs3");
  Npy shw2 = Lr("moe_shw2"), shs2 = Lr("moe_shs2");
  const int D = x.shape[1];
  if (D != kD) die("test_moedown: moe_x has %d columns, not %d", D, kD);
  auto tile8 = [&](const Npy& w, int N, int K) {
    uint8_t *dw = dev(w), *t = dev_alloc<uint8_t>(w.data.size());
    dsk::tile_fp8(dw, t, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dw);
    return (const uint8_t*)t;
  };
  const size_t w13 = (size_t)kI * D / 2, s13 = (size_t)kI * D / 32, w2b = (size_t)D * kI / 2, s2b = (size_t)D * kI / 32;
  dsk::MoeWeights pool{};
  pool.sh_w1 = tile8(shw1, kI, D), pool.sh_s1 = dev(shs1);
  pool.sh_w3 = tile8(shw3, kI, D), pool.sh_s3 = dev(shs3);
  pool.sh_w2 = tile8(shw2, D, kI), pool.sh_s2 = dev(shs2);
  uint32_t rr = 2468;
  auto rnd = [&]() { rr = rr * 1664525u + 1013904223u; return rr >> 8; };
  // [kE][per] scales, groups of 32 bytes; one group in 50 off the pair (the model's 97.97 % coded), as test_rg's pool98
  auto synth = [&](size_t per) {
    std::vector<uint8_t> h((size_t)kE * per);
    for (int e = 0; e < kE; ++e)
      for (size_t gi = 0; gi < per / 32; ++gi) {
        uint8_t* grp = &h[e * per + gi * 32];
        for (int i = 0; i < 32; ++i) grp[i] = rnd() % 5 < 3 ? 120 : 121;
        if (rnd() % 50 == 0) grp[rnd() % 32] = (uint8_t)(116 + rnd() % 4 + (rnd() & 1) * 6);
      }
    return (const uint8_t*)to_dev(h);
  };
  pool.w1 = dev_fill16((size_t)kE * w13, 1), pool.s1 = synth(s13);
  pool.w3 = dev_fill16((size_t)kE * w13, 3), pool.s3 = synth(s13);
  pool.w2 = dev_fill16((size_t)kE * w2b, 5), pool.s2 = synth(s2b);
  {
    const size_t n13 = dsk::scale_code_words(kE, kI, D / 32), n2 = dsk::scale_code_words(kE, D, kI / 32);
    uint32_t* code = dev_alloc<uint32_t>(2 * n13 + n2);
    int b1, b3, b2;
    const double f1 = dsk::scale_code(pool.s1, kE, kI, D / 32, code, &b1, 0);
    const double f3 = dsk::scale_code(pool.s3, kE, kI, D / 32, code + n13, &b3, 0);
    const double f2 = dsk::scale_code(pool.s2, kE, D, kI / 32, code + 2 * n13, &b2, 0);
    pool.c1 = {code, (uint32_t)b1 * 0x01010101u};
    pool.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
    pool.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
    printf("  pool of %d experts (synthetic bytes, as test_kernels rg's pool98): groups coded w1 %.1f %%, w3 %.1f %%, w2 %.1f %%\n", kE,
           100 * f1, 100 * f3, 100 * f2);
    (void)n2;
  }
  P.w = pool;
  P.dx = reinterpret_cast<__nv_bfloat16*>(to_dev(rows64(x.as<uint16_t>(), D)));
  P.dq = dev_alloc<uint8_t>((size_t)kRows * D);
  P.dqs = dev_alloc<uint8_t>((size_t)kRows * D / 32);
  dsk::act_quant(P.dx, kRows, D, P.dq, P.dqs, 0);
  P.ws = dev_alloc<uint8_t>(dsk::moe_rows_workspace_bytes());
  P.y = dev_alloc<float>((size_t)kRows * D);
  P.yref = dev_alloc<float>((size_t)kRows * D);
  P.y3 = dev_alloc<float>((size_t)kRows * D);
  P.didx = dev_alloc<int>(kRows * kPicks);
  P.dwts = dev_alloc<float>(kRows * kPicks);
  CUDA_CHECK(cudaDeviceSynchronize());
}

// a route to the device: the picks and their routing weights (test_rg's)
static void route_use(const Route& r) {
  std::vector<float> hw(kRows * kPicks);
  for (int i = 0; i < kRows * kPicks; ++i) hw[i] = 0.05f + 0.9f * (float)((i * 7919) % 101) / 101.f;
  CUDA_CHECK(cudaMemcpy(g_pool.didx, r.ids.data(), sizeof(int) * kRows * kPicks, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g_pool.dwts, hw.data(), sizeof(float) * kRows * kPicks, cudaMemcpyHostToDevice));
}

static void print_premise(const Route& r, int nhot) {
  const std::vector<int> hot = hottest(r, nhot);
  printf("  premise: %s: R=%d rows, U=%d experts in the union, %d picks; the %d hottest experts' picks:", r.name.c_str(), kRows, r.U,
         kRows * kPicks, nhot);
  for (int e : hot) printf(" %d:%d", e, r.counts[e]);
  printf("\n");
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static double ev_us(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms * 1000.0;
}

// The forms. nch 3: today's kernel. nch 1 with fx: 0 step 1 (one copy, code words ahead, the union in two parts), 1 step 2 (and the pass
// forms); the controls: 2 / 3 the code words of the unit in place of its next one (on 0 / 1), 4 / 5 a copy 16 bytes short (on 0 / 1), 9 the
// activation scale selectors swapped (on 1). nch 4 (set_moe_down_nch): today's three copies with the pass forms (fx 1), and its control (fx 9).
// The first kNTimed forms are the timed ones.
struct Form {
  const char* name;
  int nch, fx;
  bool must_equal;
};
static const Form kForms[] = {
    {"NCH 3 (today's)", 3, 0, true},
    {"NCH 1 step 1 (D1 + P)", 1, 0, true},
    {"NCH 1 step 2 (D1 + P + D2)", 1, 1, true},
    {"NCH 3 + D2", 4, 1, true},
    {"CONTROL step 1, code words of the unit for its next", 1, 2, false},
    {"CONTROL step 2, code words of the unit for its next", 1, 3, false},
    {"CONTROL step 1, copy 16 B short", 1, 4, false},
    {"CONTROL step 2, copy 16 B short", 1, 5, false},
    {"CONTROL step 2, activation scale selectors swapped", 1, 9, false},
    {"CONTROL NCH 3 + D2, activation scale selectors swapped", 4, 9, false},
};
constexpr int kNForms = sizeof(kForms) / sizeof(kForms[0]);
constexpr int kNTimed = 4;  // NCH 3, step 1, step 2, NCH 3 + D2

static void use_form(const Form& f) {
  dsk::set_moe_down_async(1);
  dsk::set_moe_down_nch(f.nch);
  if (f.nch == 1 || f.nch == 4) dsk::moedown_set_fx(f.fx);
}

// the whole MoE (7: the shared expert, the routed up and the down) on the route at m rows, y written to `out`, 0xFF first
static void moe_run(int m, float* out) {
  Pool& P = g_pool;
  CUDA_CHECK(cudaMemset(out, 0xFF, (size_t)kRows * kD * 4));
  CUDA_CHECK(cudaMemset(P.ws, 0xAB, dsk::moe_rows_workspace_bytes()));
  dsk::moe_rows(P.dq, P.dqs, m, P.didx, P.dwts, P.w, P.ws, out, 0, 0, 7);
  CUDA_CHECK(cudaDeviceSynchronize());
}

// ======================================================================================================================
// bits: each form's whole y against k_moe_down_rg's and against NCH 3's
// ======================================================================================================================
static void bits_route(const Route& r, const std::vector<int>& ms) {
  Pool& P = g_pool;
  print_premise(r, 4);
  route_use(r);
  for (int m : ms) {
    dsk::set_moe_down_async(0);  // the reference: k_moe_down_rg
    moe_run(m, P.yref);
    use_form(kForms[0]);  // NCH 3 as served
    moe_run(m, P.y3);
    for (int fi = 0; fi < kNForms; ++fi) {
      const Form& f = kForms[fi];
      use_form(f);
      moe_run(m, P.y);
      const size_t n = (size_t)m * kD;
      const size_t drg = diffd(P.y, P.yref, n), d3 = diffd(P.y, P.y3, n);
      const bool ok = f.must_equal ? (drg == 0 && d3 == 0) : (drg > 0 && d3 > 0);
      g_fail += !ok;
      printf("  %s %-56s U=%3d M=%2d %s %zu of %zu outputs differ from k_moe_down_rg, %zu from NCH 3%s\n", f.must_equal ? "bits   " : "CONTROL", f.name,
             r.U, m, ok ? "ok  " : "FAIL", drg, n, d3, f.must_equal ? "" : " (must be > 0, or this row cannot fail)");
    }
  }
  dsk::set_moe_down_async(1);
  dsk::set_moe_down_nch(3);
}

static void test_bits(const Route& real) {
  printf("bits: k_moe_down_ra forms against k_moe_down_rg and NCH 3, the whole y (rows x 5120 fp32 words), bit for bit\n");
  bits_route(real, {9, 16, 17, 32, 48, 64});
  for (int u : {7, 16, 39, 40, 80, 128}) bits_route(spread_route(u), {16, 32, 64});
}

// ======================================================================================================================
// time: TIME-A, k_moe_down_ra alone, by union size
// ======================================================================================================================
static void test_time(const Route& real, bool cold) {
  Pool& P = g_pool;
  printf("MD TIME-A%s: k_moe_down_ra alone, %s, median of 20 after 3 warm-ups, each case twice; 64 rows, 384 picks fixed\n", cold ? " cold" : "",
         cold ? "the L2 evicted (a 64 MiB write) before every launch" : "warm, back to back");
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  constexpr size_t kEvict = (size_t)64 << 20;
  uint8_t* evict = cold ? dev_alloc<uint8_t>(kEvict) : nullptr;
  auto launch = [&]() { dsk::moe_rows(P.dq, P.dqs, kRows, P.didx, P.dwts, P.w, P.ws, P.y, s, 0, 4); };
  auto time_down = [&](int reps = 20) {
    for (int i = 0; i < 3; ++i) {
      if (cold) CUDA_CHECK(cudaMemsetAsync(evict, i, kEvict, s));
      launch();
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      if (cold) CUDA_CHECK(cudaMemsetAsync(evict, i, kEvict, s));
      CUDA_CHECK(cudaEventRecord(e0, s));
      launch();
      CUDA_CHECK(cudaEventRecord(e1, s));
      CUDA_CHECK(cudaEventSynchronize(e1));
      t.push_back(ev_us(e0, e1));
    }
    return median(t);
  };
  const char* tag = cold ? "MD TIME-A cold" : "MD TIME-A";
  const int us[4] = {32, 48, 80, 128};
  constexpr int kT = kNTimed;
  double tt[kT][4][2];
  for (int pass = 0; pass < 2; ++pass)
    for (int i = 0; i < 4; ++i) {
      const Route r = spread_route(us[i]);
      route_use(r);
      for (int k = 0; k < kT; ++k) {
        use_form(kForms[k]);
        dsk::moe_rows(P.dq, P.dqs, kRows, P.didx, P.dwts, P.w, P.ws, P.y, s, 0, 7);  // the workspace holds a whole call's data
        CUDA_CHECK(cudaStreamSynchronize(s));
        tt[k][i][pass] = time_down();
      }
    }
  for (int k = 0; k < kT; ++k) {
    for (int i = 0; i < 4; ++i)
      printf("%s %-28s U=%3d (384 picks): k_moe_down_ra DOWN ALONE %.1f us (run 1 %.1f, run 2 %.1f)\n", tag, kForms[k].name, us[i],
             (tt[k][i][0] + tt[k][i][1]) / 2, tt[k][i][0], tt[k][i][1]);
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < 4; ++i) {
      const double y = (tt[k][i][0] + tt[k][i][1]) / 2;
      sx += us[i], sy += y, sxx += (double)us[i] * us[i], sxy += us[i] * y;
    }
    const double b = (4 * sxy - sx * sy) / (4 * sxx - sx * sx), a = (sy - b * sx) / 4;
    printf("%s fit %-28s: t = %.1f us + %.2f us an expert (the fixed part and the slope; warm record's NCH 3 on 40 / 80 / 128: 60.7 us + 6.52)\n",
           tag, kForms[k].name, a, b);
  }
  {  // the served route, for the record's 533.1 us (G3 ablation full)
    route_use(real);
    for (int k = 0; k < kT; ++k) {
      use_form(kForms[k]);
      dsk::moe_rows(P.dq, P.dqs, kRows, P.didx, P.dwts, P.w, P.ws, P.y, s, 0, 7);
      CUDA_CHECK(cudaStreamSynchronize(s));
      const double t1 = time_down(), t2 = time_down();
      printf("%s %-28s served route (U=%d): k_moe_down_ra DOWN ALONE %.1f us (run 1 %.1f, run 2 %.1f)\n", tag, kForms[k].name, real.U,
             (t1 + t2) / 2, t1, t2);
    }
  }
  dsk::set_moe_down_async(1);
  dsk::set_moe_down_nch(3);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (evict) cudaFree(evict);
}

// ======================================================================================================================
// ncu: one form's down kernel launched alone, so that a Nsight Compute page needs no launch count: the workspace is filled by the
// reference down (k_moe_down_rg: no k_moe_down_ra runs before), then the form's k_moe_down_ra is launched three times (-c 1 takes the first)
// ======================================================================================================================
static void test_ncu(const Route& real, const char* form, const char* route) {
  Pool& P = g_pool;
  char* end = nullptr;
  const long fi = strtol(form, &end, 10);
  if (!form[0] || *end || fi < 0 || fi >= kNTimed) die("test_moedown ncu: form %s (0 NCH 3, 1 step 1, 2 step 2, 3 NCH 3 + D2)", form);
  Route r;
  if (!strcmp(route, "real")) r = real;
  else {
    const long u = strtol(route, &end, 10);
    if (!route[0] || *end || u < 6 || u > kE) die("test_moedown ncu: route %s (real, or a number of experts 6..%d)", route, kE);
    r = spread_route((int)u);
  }
  print_premise(r, 4);
  route_use(r);
  dsk::set_moe_down_async(0);
  moe_run(kRows, P.yref);
  use_form(kForms[fi]);
  printf("ncu: %s, %s (U=%d): the workspace filled by k_moe_down_rg, now k_moe_down_ra x 3\n", kForms[fi].name, r.name.c_str(), r.U);
  for (int i = 0; i < 3; ++i) dsk::moe_rows(P.dq, P.dqs, kRows, P.didx, P.dwts, P.w, P.ws, P.y, 0, 0, 4);
  CUDA_CHECK(cudaDeviceSynchronize());
  dsk::set_moe_down_async(1);
  dsk::set_moe_down_nch(3);
}

// ======================================================================================================================
// attrs: what the compiler says of the NCH 1 kernels (the design: at most 255 registers, no local memory, 2 blocks an SM)
// ======================================================================================================================
static void test_attrs() {
  int regs3 = 0;
  size_t smem3 = 0;
  const int occ3 = dsk::moe_down_ra_blocks_per_sm(true, &regs3, &smem3);
  printf("MD attrs NCH 3 (today's, code):   %3d registers a thread, %zu B of static shared memory a block, %d blocks an SM\n", regs3, smem3, occ3);
  for (int fx : {0, 1}) {
    int regs = 0;
    size_t smem = 0, local = 0;
    const int occ = dsk::moedown_attrs(1, fx, &regs, &smem, &local);
    const bool ok = regs <= 255 && local == 0 && occ >= 2;
    g_fail += !ok;
    printf("MD attrs NCH 1 step %d (FX %d):     %3d registers a thread, %zu B of static shared memory a block, %zu B of local memory a thread, %d blocks an SM %s\n",
           fx + 1, fx, regs, smem, local, occ, ok ? "ok  " : "FAIL (registers <= 255, local 0, 2 blocks an SM)");
  }
  {
    int regs = 0;
    size_t smem = 0, local = 0;
    const int occ = dsk::moedown_attrs(3, 1, &regs, &smem, &local);
    const bool ok = regs <= 255 && local == 0 && occ >= 2;
    g_fail += !ok;
    printf("MD attrs NCH 3 + D2 (FX 1):       %3d registers a thread, %zu B of static shared memory a block, %zu B of local memory a thread, %d blocks an SM %s\n",
           regs, smem, local, occ, ok ? "ok  " : "FAIL (registers <= 255, local 0, 2 blocks an SM)");
  }
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  g_dir = argc > 1 && argv[1][0] ? argv[1] : std::string(getenv("HOME")) + "/dsgb10-data/kerneltests";
  const std::string only = argc > 2 ? argv[2] : "all";
  const bool bits = only == "bits" || only == "all", tm = only == "time" || only == "all", attrs = only == "attrs" || only == "all";
  const bool ncu = only == "ncu";
  if (!(bits || tm || attrs || ncu)) die("test_moedown: mode %s (bits|time|attrs|all|ncu <form> <real|U>)", only.c_str());
  if (ncu && argc < 5) die("test_moedown ncu: usage test_moedown <data dir> ncu <form 0..3> <real|U>");
  pool_setup();
  const Route real = load_route();
  if (ncu) test_ncu(real, argv[3], argv[4]);
  if (attrs) test_attrs();
  if (bits) test_bits(real);
  if (tm) {
    test_time(real, false);
    test_time(real, true);
  }
  printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
  return g_fail != 0;
}

// Collectives for the four-box ring: bootstrap, RDMA setup and the proxy thread (see ring.h).
#include "comm/gid_pick.h"
#include "comm/host_gather.h"
#include "comm/qp_retry.h"
#include "comm/ring.h"
#include "comm/flag_word.h"
#include "comm/ring_repair.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "common/check.h"

#define CU_CHECK(x)                                                         \
  do {                                                                      \
    CUresult r_ = (x);                                                      \
    if (r_ != CUDA_SUCCESS) {                                               \
      const char* s_ = "?";                                                 \
      cuGetErrorString(r_, &s_);                                            \
      die("%s:%d: %s: %s", __FILE__, __LINE__, #x, s_);                     \
    }                                                                       \
  } while (0)

namespace comm {
namespace {

// Flags per buffer set, one cache line each. A/B: first and second half of a neighbour's direct write
// (A is the half this rank relays onward, so it is sent first).
enum FlagIdx { kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1, kPost, kFlagsPerParity = 8 };

// Byte offsets inside the region; identical on every rank, so remote address = peer base + offset.
struct Layout {
  size_t cap = 0, send[kSlots], from_prev[kSlots], from_next[kSlots], opp[kSlots], flags = 0, total = 0;
  size_t flag(int p, int k) const { return flags + (size_t)(p * kFlagsPerParity + k) * sizeof(Flag); }
};

Layout make_layout(size_t cap) {
  Layout L;
  L.cap = (cap + 4095) & ~size_t(4095);
  for (int p = 0; p < kSlots; p++) {
    L.send[p] = (0 * kSlots + p) * L.cap;
    L.from_prev[p] = (1 * kSlots + p) * L.cap;
    L.from_next[p] = (2 * kSlots + p) * L.cap;
    L.opp[p] = (3 * kSlots + p) * L.cap;
  }
  L.flags = 4 * kSlots * L.cap;
  L.total = L.flags + kSlots * kFlagsPerParity * sizeof(Flag);
  return L;
}

// The relayed half of an n-byte contribution starts at h; [0, h) goes one way, [h, n) the other.
inline uint32_t split_at(uint32_t n) { return (n / 2) & ~63u; }

// Reduce-scatter: the opposite rank's quarter (q bytes) goes [0, h) through prev and [h, q) through
// next, slow_pct percent of it on the path that crosses the slow link.
inline uint32_t rs_split(int sender, uint32_t q, int slow_pct) {
  const uint32_t part = (uint32_t)((uint64_t)q * slow_pct / 100) & ~63u;
  // through next the path takes links sender and sender + 1 (link i joins ranks i and i + 1)
  const bool next_slow = sender == kSlowLink || (sender + 1) % kRanks == kSlowLink;
  return next_slow ? q - part : part;
}

// A byte range of a contribution; it lands at the same offset in the receiver's buffer.
struct Seg {
  uint32_t off, len;
};

// What `sender`'s post of kind op (n bytes) sends to one neighbour: A, the part that neighbour
// relays on to the sender's opposite rank (sent first, so the relay can start early), and B, the
// rest. All-exchange: the whole contribution; next relays [h, n), prev relays [0, h).
// Reduce-scatter: quarter k (q = n / 4 bytes) is for rank k; a neighbour gets its own quarter (B)
// and relays its share of the opposite rank's (A, rs_split).
void direct_segs(uint32_t op, int sender, bool to_next, uint32_t n, int slow_pct, Seg& a, Seg& b) {
  if (op == kOpReduceScatter) {
    const uint32_t q = n / 4, hq = rs_split(sender, q, slow_pct), opp = (sender + 2) % kRanks * q;
    if (to_next) {
      a = {opp + hq, q - hq};
      b = {(sender + 1) % kRanks * q, q};
    } else {
      a = {opp, hq};
      b = {(sender + kRanks - 1) % kRanks * q, q};
    }
  } else {
    const uint32_t h = split_at(n);
    if (to_next) {
      a = {h, n - h};
      b = {0, h};
    } else {
      a = {0, h};
      b = {h, n - h};
    }
  }
}

// The part of a neighbour's post that `rank` relays: to prev, what next sent it as A; to next,
// what prev sent it as A.
Seg relay_seg(uint32_t op, int rank, bool to_prev, uint32_t n, int slow_pct) {
  Seg a, b;
  if (to_prev)
    direct_segs(op, (rank + 1) % kRanks, false, n, slow_pct, a, b);
  else
    direct_segs(op, (rank + kRanks - 1) % kRanks, true, n, slow_pct, a, b);
  return a;
}

struct PeerInfo {
  uint32_t qpn, psn, rkey, pad;
  uint64_t base;
  uint8_t gid[16];
};

// One RC queue pair to one neighbour on one PCI domain, with the region registered on its device.
struct Link {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  ibv_mtu mtu = IBV_MTU_4096;
  PeerInfo me{}, peer{};
  uint32_t max_inline = 0;
  int unsignaled = 0;
  int gid_index = -1;  // this side's entry of the fleet address (comm/gid_pick.h), the source GID of every packet
};

enum WrKind : uint64_t { kWrDirect = 0, kWrRelayToPrev = 1, kWrRelayToNext = 2, kWrStat = 3, kWrReplay = 4 };
inline uint64_t wr_id(WrKind k, uint64_t seq) { return (uint64_t(k) << 56) | seq; }

// ---------------------------------------------------------------- TCP bootstrap

// TCP_RTO_MAX_MS from include/uapi/linux/tcp.h (Linux 6.15), for C libraries whose headers predate it.
#ifdef TCP_RTO_MAX_MS
constexpr int kTcpRtoMaxMs = TCP_RTO_MAX_MS;
#else
constexpr int kTcpRtoMaxMs = 44;
#endif

int tcp_listen(const char* ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  if (bind(s, (sockaddr*)&a, sizeof a)) die("bind %s:%d: %s", ip, port, strerror(errno));
  if (listen(s, 4)) die("listen: %s", strerror(errno));
  return s;
}

int tcp_connect(const char* ip, int port, int timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (!connect(s, (sockaddr*)&a, sizeof a)) {
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      return s;
    }
    close(s);
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s))
      die("connect %s:%d: %s", ip, port, strerror(errno));
    usleep(100 * 1000);
  }
}

int tcp_accept(int ls, int timeout_s) {
  pollfd pf{ls, POLLIN, 0};
  int r = poll(&pf, 1, timeout_s * 1000);
  if (r == 0) die("comm: the previous rank did not connect within %d s", timeout_s);
  if (r < 0) die("poll: %s", strerror(errno));
  int c = accept(ls, nullptr, nullptr);
  if (c < 0) die("accept: %s", strerror(errno));
  int one = 1;
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  return c;
}

void send_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = write(fd, c, n);
    if (w <= 0) die("socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void recv_all(int fd, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(fd, c, n);
    if (r <= 0) die("socket read: %s", r ? strerror(errno) : "peer closed");
    c += r;
    n -= r;
  }
}

// ---------------------------------------------------------------- RDMA setup

// The GID as text: a RoCE v2 GID of an IPv4 address (::ffff:a.b.c.d) as that address.
std::string gid_text(const uint8_t* g) {
  static const uint8_t v4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  char s[INET6_ADDRSTRLEN] = "?";
  if (!memcmp(g, v4, 12)) inet_ntop(AF_INET, g + 12, s, sizeof s);
  else inet_ntop(AF_INET6, g, s, sizeof s);
  return s;
}

// RESET -> INIT (ibv_modify_qp(3): RC needs STATE, PKEY_INDEX, PORT, ACCESS_FLAGS).
void qp_init(Link& L, const char* devname) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT;
  at.pkey_index = 0;
  at.port_num = 1;
  at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    die("%s: qp init", devname);
}

// The link's device must carry the fleet's address for it (`key`=`ip`) as a RoCE v2 GID: a check that the fleet
// file describes this box, before anything waits on a neighbour. The fleet's GID index is where it is looked for
// first; the kernel's table can hold it at another index (comm/gid_pick.h), and then that index is used.
void open_link(Link& L, const char* devname, int gid_index, const std::string& ip, const std::string& key,
               const std::string& fleet_file, void* region, size_t bytes, uint32_t psn) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  for (int i = 0; i < n && !L.ctx; i++)
    if (!strcmp(ibv_get_device_name(list[i]), devname)) L.ctx = ibv_open_device(list[i]);
  ibv_free_device_list(list);
  if (!L.ctx) die("RDMA device %s not found", devname);
  L.pd = ibv_alloc_pd(L.ctx);
  L.cq = ibv_create_cq(L.ctx, 4096, nullptr, nullptr, 0);
  if (!L.pd || !L.cq) die("%s: pd/cq", devname);
  ibv_qp_init_attr qia{};
  qia.send_cq = L.cq;
  qia.recv_cq = L.cq;
  qia.qp_type = IBV_QPT_RC;
  qia.sq_sig_all = 0;
  qia.cap.max_send_wr = 2048;
  qia.cap.max_recv_wr = 1;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;
  qia.cap.max_inline_data = 256;
  L.qp = ibv_create_qp(L.pd, &qia);
  if (!L.qp) die("%s: create_qp: %s", devname, strerror(errno));
  L.max_inline = qia.cap.max_inline_data;
  qp_init(L, devname);
  // No relaxed ordering: a flag written after its data must not become visible first.
  L.mr = ibv_reg_mr(L.pd, region, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!L.mr) die("%s: ibv_reg_mr(%zu bytes): %s", devname, bytes, strerror(errno));
  ibv_port_attr pa{};
  if (ibv_query_port(L.ctx, 1, &pa)) die("%s: query_port", devname);
  L.mtu = pa.active_mtu;
  uint8_t want[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  if (inet_pton(AF_INET, ip.c_str(), want + 12) != 1)
    die("comm: %s: %s=%s is not an IPv4 address", fleet_file.c_str(), key.c_str(), ip.c_str());
  auto entry = [&](int i) {
    comm::GidEntry g;
    ibv_gid_entry e{};
    const int rc = ibv_query_gid_ex(L.ctx, 1, (uint32_t)i, &e, 0);
    if (rc == ENODATA) return g;  // an empty entry
    if (rc) die("%s: query_gid %d: %s", devname, i, strerror(rc));
    g.present = true;
    g.roce_v2 = e.gid_type == IBV_GID_TYPE_ROCE_V2;
    memcpy(g.raw, e.gid.raw, 16);
    return g;
  };
  L.gid_index = comm::pick_gid(gid_index, want, pa.gid_tbl_len, entry);
  if (L.gid_index < 0) {
    char host[256] = {0};
    gethostname(host, sizeof host - 1);
    std::string at = "empty";
    if (gid_index >= 0 && gid_index < pa.gid_tbl_len) {
      const comm::GidEntry g = entry(gid_index);
      if (g.present) at = gid_text(g.raw) + (g.roce_v2 ? " (RoCE v2)" : " (not RoCE v2)");
    } else {
      at = "past the table";
    }
    die("comm: on %s, %s has no RoCE v2 GID %s among its %d (GID %d is %s), but the fleet file %s has %s=%s: this "
        "box's link is not addressed as the fleet file says, or this is not that rank's box",
        host, devname, ip.c_str(), pa.gid_tbl_len, gid_index, at.c_str(), fleet_file.c_str(), key.c_str(),
        ip.c_str());
  }
  if (L.gid_index != gid_index)
    fprintf(stderr, "comm: %s: %s=%s is GID %d, not the fleet file's %d: using %d\n", devname, key.c_str(),
            ip.c_str(), L.gid_index, gid_index, L.gid_index);
  L.me.qpn = L.qp->qp_num;
  L.me.psn = psn & 0xffffff;
  L.me.rkey = L.mr->rkey;
  L.me.base = (uint64_t)region;
  memcpy(L.me.gid, want, 16);
}

void qp_rtr(Link& L, const char* devname, uint32_t rq_psn) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTR;
  at.path_mtu = L.mtu;
  at.dest_qp_num = L.peer.qpn;
  at.rq_psn = rq_psn;
  at.max_dest_rd_atomic = 1;
  at.min_rnr_timer = 12;
  at.ah_attr.is_global = 1;
  memcpy(at.ah_attr.grh.dgid.raw, L.peer.gid, 16);
  at.ah_attr.grh.sgid_index = L.gid_index;
  at.ah_attr.grh.hop_limit = 1;
  at.ah_attr.port_num = 1;
  if (ibv_modify_qp(L.qp, &at,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    die("%s: qp rtr: %s", devname, strerror(errno));
}

void qp_rts(Link& L, const char* devname, uint32_t sq_psn, int ack_timeout) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTS;
  at.timeout = (uint8_t)ack_timeout;
  at.retry_cnt = kRetryCnt;
  at.rnr_retry = 7;
  at.sq_psn = sq_psn;
  at.max_rd_atomic = 1;
  if (ibv_modify_qp(L.qp, &at,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                        IBV_QP_MAX_QP_RD_ATOMIC))
    die("%s: qp rts: %s", devname, strerror(errno));
}

void connect_link(Link& L, const char* devname, int ack_timeout) {
  qp_rtr(L, devname, L.peer.psn);
  qp_rts(L, devname, L.me.psn, ack_timeout);
}

// Ring repair (comm/ring_repair.h): a queue pair to a state that needs only the state (ERR, RESET: allowed from any
// state, ibv_modify_qp(3), rdmamojo "QP state machine").
void qp_to(Link& L, const char* devname, ibv_qp_state st) {
  ibv_qp_attr at{};
  at.qp_state = st;
  if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE)) die("%s: qp to state %d: %s", devname, (int)st, strerror(errno));
}

// Drops every completion waiting in the link's queue (its queue pair is the only one on it).
void drain_cq(Link& L) {
  ibv_wc wc[16];
  while (ibv_poll_cq(L.cq, 16, wc) > 0) {
  }
}

// Ring repair: the link's port is ACTIVE and its device holds the fleet address (L.me.gid) as a RoCE v2 GID; the index
// can move while an address is away and back, so it is looked up again. False: not back yet (nothing is changed).
bool link_back(Link& L, int fleet_gid_index) {
  ibv_port_attr pa{};
  if (ibv_query_port(L.ctx, 1, &pa) || pa.state != IBV_PORT_ACTIVE) return false;
  const int g = comm::pick_gid(fleet_gid_index, L.me.gid, pa.gid_tbl_len, [&](int i) {
    comm::GidEntry e;
    ibv_gid_entry x{};
    if (ibv_query_gid_ex(L.ctx, 1, (uint32_t)i, &x, 0)) return e;
    e.present = true;
    e.roce_v2 = x.gid_type == IBV_GID_TYPE_ROCE_V2;
    memcpy(e.raw, x.gid.raw, 16);
    return e;
  });
  if (g < 0) return false;
  L.gid_index = g;
  return true;
}

void close_link(Link& L) {
  if (L.qp) ibv_destroy_qp(L.qp);
  if (L.mr) ibv_dereg_mr(L.mr);
  if (L.cq) ibv_destroy_cq(L.cq);
  if (L.pd) ibv_dealloc_pd(L.pd);
  if (L.ctx) ibv_close_device(L.ctx);
  L = Link{};
}

// ---------------------------------------------------------------- host region

// cuMemCreate on the host NUMA node, mapped for the GPU and the CPU at one address: GPU reads run
// at full DRAM speed (cudaHostAlloc memory reads ~25 % slower, micro/hostmem.cu) and the NIC can
// register it.
struct HostRegion {
  void* ptr = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

HostRegion alloc_region(size_t bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = 0;
  size_t gran = 0;
  CU_CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  HostRegion R;
  R.size = (bytes + gran - 1) / gran * gran;
  CU_CHECK(cuMemCreate(&R.handle, R.size, &prop, 0));
  CUdeviceptr va = 0;
  CU_CHECK(cuMemAddressReserve(&va, R.size, gran, 0, 0));
  CU_CHECK(cuMemMap(va, R.size, 0, R.handle, 0));
  CUmemAccessDesc acc[2]{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc[0].location.id = dev;
  acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  acc[1].location.id = 0;
  acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CU_CHECK(cuMemSetAccess(va, R.size, acc, 2));
  R.ptr = (void*)va;
  memset(R.ptr, 0, R.size);
  return R;
}

void free_region(HostRegion& R) {
  if (!R.ptr) return;
  cuMemUnmap((CUdeviceptr)R.ptr, R.size);
  cuMemAddressFree((CUdeviceptr)R.ptr, R.size);
  cuMemRelease(R.handle);
  R = HostRegion{};
}

inline uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}

inline uint64_t load_acquire(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint32_t load_relaxed(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
// Before handing data that another agent (GPU or NIC) wrote to the NIC: the flag load above is an
// acquire (LDAR); this also orders it against the doorbell for observers in the outer domain.
inline void io_fence() { asm volatile("dmb osh" ::: "memory"); }

}  // namespace

// ---------------------------------------------------------------- Ring

struct Ring::Impl {
  Options opt;
  const Fleet* F = nullptr;  // the fleet file (ring mode, or to find the rank)
  int rank = 0, next = 0, prev = 0;
  Layout L;
  HostRegion region;
  uint8_t* base = nullptr;
  Link to_next[kDomains], to_prev[kDomains];
  Link to_opp[kDomains];  // direct mode only: straight to the opposite rank
  bool direct = false;
  bool merge = false;  // direct mode: a small contribution goes to a neighbour as one write and one flag pair
  int rs_bal = 0;      // direct mode: how a reduce-scatter's neighbour quarters use the two domains (Options::rs_bal)
  int ack_timeout = kAckTimeoutDefault;  // the queue pairs' acknowledgement timeout exponent (Options::ack_timeout)
  // statistics (Options::stats_s): proxy thread only
  int stats_s = 0;
  struct StatPend {
    uint64_t post_ns, sent_ns, first_arr, last_arr;
    uint32_t nbytes, op;
    int chains, cqes, got;
  } sp[16]{};
  struct StatBucket {
    uint64_t n, bytes, all_ns, sent_ns, lag_ns, gap_ns, early_ns, piped, laggard;
    uint64_t gh[4], gs_ns;  // gaps under 25 us / 100 us / 1 ms / longer, and the sum of those under 1 ms
  } sb[2][33]{};
  uint64_t stat_arrival = 1, stat_fin = 1, stat_prev_last = 0, stat_last_print = 0, stat_printed_n = 0, stat_n = 0;
  void stat_sig(ibv_send_wr& w, uint64_t seq) {
    if (!stats_s) return;
    w.send_flags |= IBV_SEND_SIGNALED;
    w.wr_id = wr_id(kWrStat, seq);
    sp[seq % 16].chains++;
  }
  void stat_step();
  void stat_print();
  int sock_next = -1, sock_prev = -1, sock_listen = -1;
  // Ring repair (Options::repair, comm/ring_repair.h), proxy thread only after the start. The repair ring is its own
  // pair of sockets (never the step frames'), non-blocking; messages are fixed-size repair::Msg.
  bool repair = false;
  int repair_s = 90;
  int repair_quiet_ms = 1000;
  bool rto_capped = false;  // the repair ring's sockets took TCP_RTO_MAX_MS
  int fleet_gid = -1;
  int rsock_next = -1, rsock_prev = -1;
  repair::Machine rep;
  struct RepairHooks;
  std::unique_ptr<repair::Hooks> rh;
  std::string rout;                         // bytes not yet written to rsock_next
  uint8_t rin[sizeof(repair::Msg)]{};       // a message being read from rsock_prev
  size_t rin_n = 0;
  bool qp_failed = false;                   // poll() saw an error a repair mends; proxy_loop hands it to rep
  int replay_done = 0;                      // poll() saw resend completions
  bool replaying = false;                   // post_chain inside a resend: each chain signalled and counted
  int replay_wrs = 0;
  unsigned repair_rounds = 0;
  template <class F>
  void each_link(F f) {
    for (int d = 0; d < kDomains; d++) {
      f(to_next[d], devname_of(true, d));
      f(to_prev[d], devname_of(false, d));
      if (direct) f(to_opp[d], devname_of(true, d));
    }
  }
  const char* devname_of(bool next_side, int d) const { return (next_side ? F->next_dev[d] : F->prev_dev[d]).c_str(); }
  void repair_flush();
  void repair_step();
  DevChannel dev{};
  unsigned long long* d_seq = nullptr;
  unsigned int* d_counters = nullptr;
  std::thread proxy;
  std::atomic<bool> stop{false};
  // proxy state (proxy thread only, read racily by describe())
  uint64_t next_post = 1, next_relay_prev = 1, next_relay_next = 1;
  uint64_t done_relay_prev = 0, done_relay_next = 0;
  uint64_t held_prev = 0, held_next = 0;  // last relay counted as held back
  ProxyStats st{};
  std::vector<TraceRec> tr;
  uint64_t next_arrival = 1;

  Flag* flag(int p, int k) { return (Flag*)(base + L.flag(p, k)); }

  void bootstrap();
  void proxy_loop();
  bool post_chain(Link& l, ibv_send_wr* wrs, int n);
  int poll(Link& l);
  enum : unsigned { kPeerNext = 1, kPeerPrev = 2, kPeerOpp = 4, kPeersAll = 7 };
  void post_direct(uint64_t seq, uint32_t n, uint32_t op, unsigned peers = kPeersAll);
  void post_opp(uint64_t seq, uint32_t n, uint32_t op);
  void post_relay(bool to_prev, uint64_t seq, uint32_t n, uint32_t op);
  void loopback_loop();
};

// The ring's side of comm/ring_repair.h: verbs on this rank's queue pairs, and the repair ring's socket.
struct Ring::Impl::RepairHooks final : repair::Hooks {
  Ring::Impl& I;
  explicit RepairHooks(Ring::Impl& i) : I(i) {}
  void send(const repair::Msg& m) override {
    I.rout.append((const char*)&m, sizeof m);
    I.repair_flush();
  }
  // ERR flushes what was posted (with completions, unsignaled ones included) and drops incoming packets
  void stop_qps() override {
    I.each_link([](Link& L, const char* dev) {
      qp_to(L, dev, IBV_QPS_ERR);
      drain_cq(L);
      L.unsignaled = 0;
    });
  }
  bool ports_up() override {
    bool back = true;
    I.each_link([&](Link& L, const char*) { back = back && link_back(L, I.fleet_gid); });
    return back;
  }
  // RESET clears the queue pair's work requests; the queue pair keeps its number, the memory region its keys
  bool arm_qps(uint32_t psn) override {
    bool back = true;
    I.each_link([&](Link& L, const char*) { back = back && link_back(L, I.fleet_gid); });
    if (!back) return false;
    I.each_link([&](Link& L, const char* dev) {
      qp_to(L, dev, IBV_QPS_RESET);
      drain_cq(L);
      qp_init(L, dev);
      qp_rtr(L, dev, psn);
    });
    return true;
  }
  bool go_qps(uint32_t psn) override {
    bool back = true;
    I.each_link([&](Link& L, const char*) {
      ibv_port_attr pa{};
      back = back && !ibv_query_port(L.ctx, 1, &pa) && pa.state == IBV_PORT_ACTIVE;
    });
    if (!back) return false;
    I.each_link([&](Link& L, const char* dev) {
      qp_rts(L, dev, psn, I.ack_timeout);
      L.unsignaled = 0;
    });
    return true;
  }
  int replay(int q, uint64_t seq, uint32_t nbytes, uint32_t op) override {
    const unsigned peer = q == I.next ? Ring::Impl::kPeerNext : q == I.prev ? Ring::Impl::kPeerPrev : Ring::Impl::kPeerOpp;
    I.replaying = true;
    I.replay_wrs = 0;
    I.post_direct(seq, nbytes, op, peer);
    I.replaying = false;
    return I.replay_wrs;
  }
  void die(const char* why) override { ::die("comm: rank %d ring repair: %s", I.rank, why); }
  void log(const char* what) override { std::fprintf(stderr, "comm: rank %d ring repair: %s\n", I.rank, what); }
};

// Writes what the repair ring has queued, as far as the socket takes it now.
void Ring::Impl::repair_flush() {
  while (!rout.empty()) {
    const ssize_t w = ::send(rsock_next, rout.data(), rout.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
    if (w > 0) {
      rout.erase(0, (size_t)w);
    } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      return;
    } else {
      ::die("comm: rank %d ring repair: the socket to rank %d: %s", rank, next, w ? strerror(errno) : "closed");
    }
  }
}

// The machine's inputs, on the proxy thread: what poll() saw, the repair ring's messages, the clock.
void Ring::Impl::repair_step() {
  const double now = now_ns() * 1e-9;
  repair_flush();
  if (qp_failed) {
    qp_failed = false;
    rep.on_error(now, *rh);
  }
  if (replay_done) {
    const int k = replay_done;
    replay_done = 0;
    rep.on_replay_done(k, now, *rh);
  }
  for (;;) {
    const ssize_t r = ::recv(rsock_prev, rin + rin_n, sizeof rin - rin_n, MSG_DONTWAIT);
    if (r == 0) ::die("comm: rank %d ring repair: rank %d closed the repair ring", rank, prev);
    if (r < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
      ::die("comm: rank %d ring repair: the socket from rank %d: %s", rank, prev, strerror(errno));
    }
    rin_n += (size_t)r;
    if (rin_n == sizeof rin) {
      repair::Msg m;
      memcpy(&m, rin, sizeof m);
      rin_n = 0;
      rep.on_msg(m, now, *rh);
    }
  }
  // nothing comes back on the socket to next: readable there means next closed it (or broke the protocol)
  char c;
  const ssize_t back = ::recv(rsock_next, &c, 1, MSG_DONTWAIT | MSG_PEEK);
  if (back == 0) ::die("comm: rank %d ring repair: rank %d closed the repair ring", rank, next);
  if (back > 0) ::die("comm: rank %d ring repair: rank %d sent on the repair ring's wrong direction", rank, next);
  if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
    ::die("comm: rank %d ring repair: the socket to rank %d: %s", rank, next, strerror(errno));
  rep.tick(now, *rh);
}

int rank_from_hostname(const std::string& fleet_file) {
  char h[256] = {0};
  gethostname(h, sizeof h - 1);
  const Fleet& F = fleet(fleet_file);
  for (int r = 0; r < kRanks; r++)
    if (!F.rank[r].hostname.empty() && F.rank[r].hostname == h) return r;
  return -1;
}

Ring::Ring(const Options& o) : impl_(new Impl) {
  Impl& I = *impl_;
  I.opt = o;
  const bool net = o.mode == Options::kRing;
  if (net) {
    const char* e = std::getenv("DSGB10_RING_DIRECT");
    const int v = o.direct >= 0 ? o.direct : (e ? atoi(e) : 0);
    I.direct = v != 0;
    I.merge = v >= 2;
    const char* b = std::getenv("DSGB10_RING_RSBAL");
    I.rs_bal = o.rs_bal >= 0 ? o.rs_bal : (b ? atoi(b) : 0);
    const char* cs = std::getenv("DSGB10_COMM_STATS");
    I.stats_s = o.stats_s >= 0 ? o.stats_s : (cs ? atoi(cs) : 0);
    const char* at = std::getenv("DSGB10_RING_ACK_TIMEOUT");
    I.ack_timeout = resolve_ack_timeout(o.ack_timeout, at);
    if (I.ack_timeout < 0) die("comm: the ack timeout exponent must be a whole number in %d..%d (DSGB10_RING_ACK_TIMEOUT=%s)", kAckTimeoutMin, kAckTimeoutMax, at ? at : "");
    // each read whole: an unset or empty variable takes the default, anything but a whole number in range stops here
    auto setting = [](int opt, const char* name, long def, long lo, long hi) -> int {
      if (opt >= 0) {
        if (opt < lo || opt > hi) die("comm: %s must be a whole number in %ld..%ld, not %d", name, lo, hi, opt);
        return opt;
      }
      const char* e = std::getenv(name);
      if (!e || !*e) return (int)def;
      const long v = repair::parse_whole(e, lo, hi);
      if (v < 0) die("comm: %s must be a whole number in %ld..%ld, not \"%s\"", name, lo, hi, e);
      return (int)v;
    };
    I.repair = setting(o.repair, "DSGB10_RING_REPAIR", 0, 0, 1) != 0;
    I.repair_s = setting(o.repair_s, "DSGB10_RING_REPAIR_S", 90, 1, 3600);
    I.repair_quiet_ms = setting(o.repair_quiet_ms, "DSGB10_RING_REPAIR_QUIET_MS", 1000, 1, 60000);
    if (I.repair && !I.direct) die("comm: DSGB10_RING_REPAIR=1 needs the direct ring (DSGB10_RING_DIRECT=1 or 2): relays are not resent");
    if (I.repair && I.stats_s) die("comm: DSGB10_RING_REPAIR=1 needs DSGB10_COMM_STATS=0 (the statistics own the signalled requests)");
    if (I.repair && I.repair_quiet_ms >= I.repair_s * 1000)
      die("comm: DSGB10_RING_REPAIR_QUIET_MS (%d) must be under DSGB10_RING_REPAIR_S (%d s)", I.repair_quiet_ms, I.repair_s);
  }
  if (net || o.rank < 0) I.F = &fleet(o.fleet);
  if (o.rank >= kRanks) die("comm: rank %d, but the ring has %d", o.rank, kRanks);
  I.rank = o.rank >= 0 ? o.rank : rank_from_hostname(o.fleet);
  if (I.rank < 0) {
    char h[256] = {0};
    gethostname(h, sizeof h - 1);
    die("comm: this host, %s, is no RANK<r>_HOSTNAME in the fleet file %s (or pass --rank)", h, I.F->file.c_str());
  }
  I.next = (I.rank + 1) % kRanks;
  I.prev = (I.rank + kRanks - 1) % kRanks;
  CUDA_CHECK(cudaFree(nullptr));  // create the primary context the driver calls below use
  CU_CHECK(cuInit(0));
  I.L = make_layout(o.cap);
  I.region = alloc_region(I.L.total);
  I.base = (uint8_t*)I.region.ptr;
  if (net) {
    const Fleet& F = *I.F;
    const RankAddr& me = F.rank[I.rank];
    const std::string key = "RANK" + std::to_string(I.rank) + "_";
    std::random_device rd;
    for (int d = 0; d < kDomains; d++) {
      const std::string dd = std::to_string(d);
      open_link(I.to_next[d], F.next_dev[d].c_str(), F.gid_index, me.next_ip[d], key + "NEXT_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      open_link(I.to_prev[d], F.prev_dev[d].c_str(), F.gid_index, me.prev_ip[d], key + "PREV_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      // The opposite rank is reached through the next-facing device: in a switched fleet every peer is on it.
      if (I.direct)
        open_link(I.to_opp[d], F.next_dev[d].c_str(), F.gid_index, me.next_ip[d], key + "NEXT_IP" + dd, F.file,
                  I.region.ptr, I.region.size, rd());
    }
    I.fleet_gid = F.gid_index;
    I.bootstrap();
    if (I.repair) {
      I.rep.init(I.rank, I.repair_s, I.repair_quiet_ms * 1e-3);
      I.rh.reset(new Impl::RepairHooks(I));
    }
    for (int d = 0; d < kDomains; d++) {
      connect_link(I.to_next[d], F.next_dev[d].c_str(), I.ack_timeout);
      connect_link(I.to_prev[d], F.prev_dev[d].c_str(), I.ack_timeout);
      if (I.direct) connect_link(I.to_opp[d], F.next_dev[d].c_str(), I.ack_timeout);
    }
  }
  CUDA_CHECK(cudaMalloc(&I.d_seq, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&I.d_counters, 2 * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(I.d_seq, 0, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(I.d_counters, 0, 2 * sizeof(unsigned int)));

  DevChannel& D = I.dev;
  D.rank = I.rank;
  D.cap = (uint32_t)I.L.cap;
  for (int p = 0; p < kSlots; p++) {
    D.src[p][I.rank] = I.base + I.L.send[p];
    D.src[p][I.prev] = I.base + I.L.from_prev[p];
    D.src[p][I.next] = I.base + I.L.from_next[p];
    D.src[p][(I.rank + 2) % kRanks] = I.base + I.L.opp[p];
    D.wait[p][kWaitPrevA] = I.flag(p, kFromPrevA);
    D.wait[p][kWaitPrevB] = I.flag(p, kFromPrevB);
    D.wait[p][kWaitNextA] = I.flag(p, kFromNextA);
    D.wait[p][kWaitNextB] = I.flag(p, kFromNextB);
    D.wait[p][kWaitOpp0] = I.flag(p, kOpp0);
    D.wait[p][kWaitOpp1] = I.flag(p, kOpp1);
    D.post[p] = I.flag(p, kPost);
  }
  D.seq = I.d_seq;
  D.ready = I.d_seq + 1;
  D.arrive = I.d_counters;
  D.depart = I.d_counters + 1;

  I.tr.assign(o.trace > 0 ? o.trace + 2 : 0, TraceRec{});
  barrier();  // every QP is ready to receive before anyone sends
  if (o.mode != Options::kLoopNone) I.proxy = std::thread([&I] {
    if (I.opt.proxy_cpu >= 0) {
      cpu_set_t cs;
      CPU_ZERO(&cs);
      CPU_SET(I.opt.proxy_cpu, &cs);
      pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    if (I.opt.mode == Options::kRing) I.proxy_loop();
    else I.loopback_loop();
  });
  barrier();
  if (o.verbose || I.direct)
    std::fprintf(stderr, "comm: rank %d (%s) up, region %zu bytes, cap %zu, mtu %d%s\n", I.rank,
                 I.F ? I.F->rank[I.rank].name.c_str() : "loop", I.region.size, I.L.cap,
                 128 << I.to_next[0].mtu,
                 I.direct ? (I.merge ? ", direct to the opposite rank (no relays), merged small writes" : ", direct to the opposite rank (no relays)") : "");
  if (I.ack_timeout != kAckTimeoutDefault || I.repair)
    std::fprintf(stderr, "comm: rank %d queue pairs: ack timeout %d (%.3f s a try): an error after %.1f to %.1f s without an "
                 "acknowledgement (IBA C9-141/142: 7 tries at least, 8 expiries of up to 4x at most; the adapter may raise "
                 "the exponent to its own minimum)\n",
                 I.rank, I.ack_timeout, ack_timeout_s(I.ack_timeout), retry_budget_s(I.ack_timeout), retry_budget_max_s(I.ack_timeout));
  if (I.repair)
    std::fprintf(stderr, "comm: rank %d ring repair on: a failed queue pair is rebuilt in place (rank 0 coordinates over a second "
                 "socket ring; queue pairs re-armed after their ports have been up %d ms; the last two posts resent where they "
                 "may be missing); out of service past %d s the engine stops; repair ring TCP: user timeout %d s, %s\n",
                 I.rank, I.repair_quiet_ms, I.repair_s, I.repair_s,
                 I.rto_capped ? "resends at least every 1 s" : "TCP_RTO_MAX_MS refused (kernel before 6.15): resends back off to 120 s");
  if (I.rs_bal || I.stats_s)
    std::fprintf(stderr, "comm: rank %d reduce-scatter domain balance %d%s, stats every %d s\n", I.rank, I.rs_bal,
                 I.direct ? "" : " (ignored: not direct)", I.stats_s);
}

Ring::~Ring() {
  Impl& I = *impl_;
  barrier();
  I.stop = true;
  if (I.proxy.joinable()) I.proxy.join();
  barrier();
  for (int d = 0; d < kDomains; d++) {
    close_link(I.to_next[d]);
    close_link(I.to_prev[d]);
    if (I.to_opp[d].ctx) close_link(I.to_opp[d]);
  }
  free_region(I.region);
  cudaFree(I.d_seq);
  cudaFree(I.d_counters);
  if (I.sock_next >= 0) close(I.sock_next);
  if (I.sock_prev >= 0) close(I.sock_prev);
  if (I.sock_listen >= 0) close(I.sock_listen);
  if (I.rsock_next >= 0) close(I.rsock_next);
  if (I.rsock_prev >= 0) close(I.rsock_prev);
}

int Ring::rank() const { return impl_->rank; }
const DevChannel& Ring::dev() const { return impl_->dev; }
ProxyStats Ring::stats() const { return impl_->st; }
const TraceRec* Ring::trace() const { return impl_->tr.empty() ? nullptr : impl_->tr.data(); }

// Rank r listens on its address towards r-1 and connects to r+1's address towards r: both on the
// cable between them. The two sockets then carry the QP details for both domains.
void Ring::Impl::bootstrap() {
  sock_listen = tcp_listen(F->rank[rank].prev_ip[0].c_str(), opt.port);
  sock_next = tcp_connect(F->rank[next].prev_ip[0].c_str(), opt.port, opt.bootstrap_timeout_s);
  sock_prev = tcp_accept(sock_listen, opt.bootstrap_timeout_s);
  PeerInfo mine_next[kDomains], mine_prev[kDomains], theirs_next[kDomains], theirs_prev[kDomains];
  for (int d = 0; d < kDomains; d++) {
    mine_next[d] = to_next[d].me;
    mine_prev[d] = to_prev[d].me;
  }
  int32_t hello[4] = {rank, (int32_t)L.cap, direct ? 1 : 0, repair ? 1 : 0}, got_n[4], got_p[4];
  send_all(sock_next, hello, sizeof hello);
  send_all(sock_prev, hello, sizeof hello);
  recv_all(sock_next, got_n, sizeof got_n);
  recv_all(sock_prev, got_p, sizeof got_p);
  if (got_n[0] != next || got_p[0] != prev) die("comm: ring order mismatch (%d, %d)", got_n[0], got_p[0]);
  if (got_n[1] != (int32_t)L.cap || got_p[1] != (int32_t)L.cap) die("comm: ranks disagree on cap");
  if (got_n[2] != hello[2] || got_p[2] != hello[2]) die("comm: ranks disagree on direct mode (DSGB10_RING_DIRECT)");
  if (got_n[3] != hello[3] || got_p[3] != hello[3]) die("comm: ranks disagree on ring repair (DSGB10_RING_REPAIR)");
  send_all(sock_next, mine_next, sizeof mine_next);
  send_all(sock_prev, mine_prev, sizeof mine_prev);
  recv_all(sock_next, theirs_next, sizeof theirs_next);
  recv_all(sock_prev, theirs_prev, sizeof theirs_prev);
  for (int d = 0; d < kDomains; d++) {
    to_next[d].peer = theirs_next[d];
    to_prev[d].peer = theirs_prev[d];
  }
  if (direct) {
    // The opposite rank's queue pairs, passed two steps along the ring: each rank sends its own to next,
    // then forwards what prev sent; the second thing prev sends is the opposite rank's.
    PeerInfo mine_opp[kDomains], hop1[kDomains], hop2[kDomains];
    for (int d = 0; d < kDomains; d++) mine_opp[d] = to_opp[d].me;
    send_all(sock_next, mine_opp, sizeof mine_opp);
    recv_all(sock_prev, hop1, sizeof hop1);
    send_all(sock_next, hop1, sizeof hop1);
    recv_all(sock_prev, hop2, sizeof hop2);
    for (int d = 0; d < kDomains; d++) to_opp[d].peer = hop2[d];
  }
  if (repair) {
    // the repair ring: a second connection to next and from prev on the same addresses (only prev connects here)
    rsock_next = tcp_connect(F->rank[next].prev_ip[0].c_str(), opt.port, opt.bootstrap_timeout_s);
    rsock_prev = tcp_accept(sock_listen, opt.bootstrap_timeout_s);
    // The ring runs on the link that may have failed. TCP_USER_TIMEOUT: the connection outlives an outage up to repair_s
    // (it replaces tcp_retries2's limit, which with a 1 s RTO cap would close it after ~14 s) and fails at once after.
    // TCP_RTO_MAX_MS (Linux 6.15): a resend at least every second, so a pass crosses a link soon after it is back
    // instead of at the next backed-off resend (up to 120 s); refused by an older kernel, which the start line says.
    const unsigned user_ms = (unsigned)repair_s * 1000u;
    const int rto_max_ms = 1000;
    rto_capped = true;
    for (int fd : {rsock_next, rsock_prev}) {
      if (fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK)) die("comm: repair ring: O_NONBLOCK: %s", strerror(errno));
      if (setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_ms, sizeof user_ms))
        die("comm: repair ring: TCP_USER_TIMEOUT: %s", strerror(errno));
      if (setsockopt(fd, IPPROTO_TCP, kTcpRtoMaxMs, &rto_max_ms, sizeof rto_max_ms)) rto_capped = false;
    }
  }
}

// Token twice round the ring: the first lap proves everyone arrived, the second releases them.
void Ring::barrier() {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) return;
  char t = 0;
  for (int lap = 0; lap < 2; lap++) {
    if (I.rank == 0) {
      send_all(I.sock_next, &t, 1);
      recv_all(I.sock_prev, &t, 1);
    } else {
      recv_all(I.sock_prev, &t, 1);
      send_all(I.sock_next, &t, 1);
    }
  }
}

void Ring::allgather_host(const void* mine, void* all, size_t n, uint32_t call) {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) {
    for (int k = 0; k < kRanks; k++) memcpy((char*)all + k * n, mine, n);
    return;
  }
  if (n > 65536) die("allgather_host: %zu bytes is too large for the bootstrap sockets", n);
  host_allgather(I.rank, kRanks, I.sock_next, I.sock_prev, mine, all, n, call);  // every hop names its call: ranks in different calls stop naming both
}

std::string Ring::describe() const {
  Impl& I = *impl_;
  char b[1024];
  int o = snprintf(b, sizeof b,
                   "rank %d proxy: next_post %lu relay(prev %lu next %lu) done(prev %lu next %lu) posted %lu "
                   "relays %lu/%lu waits %lu retries %lu\n",
                   I.rank, I.next_post, I.next_relay_prev, I.next_relay_next, I.done_relay_prev,
                   I.done_relay_next, I.st.posted, I.st.relayed[0], I.st.relayed[1], I.st.relay_waits,
                   I.st.post_retries);
  if (I.repair && o < (int)sizeof b)
    o += snprintf(b + o, sizeof b - o, "  repair: state %d epoch %u last post %lu\n", (int)I.rep.state(), I.rep.epoch(),
                  (unsigned long)I.rep.last_posted());
  static const char* names[] = {"fromPrevA", "fromPrevB", "fromNextA", "fromNextB", "opp0", "opp1", "post"};
  for (int p = 0; p < kSlots && o < (int)sizeof b; p++) {
    o += snprintf(b + o, sizeof b - o, "  slot %d:", p);
    for (int k = 0; k <= kPost && o < (int)sizeof b; k++)
      o += snprintf(b + o, sizeof b - o, " %s=%lu", names[k], (unsigned long)I.flag(p, k)->seq);
    o += snprintf(b + o, sizeof b - o, "\n");
  }
  return b;
}

// ---------------------------------------------------------------- proxy

int Ring::Impl::poll(Link& l) {
  ibv_wc wc[16];
  int n = ibv_poll_cq(l.cq, 16, wc);
  if (n < 0) die("comm: poll_cq failed");
  for (int i = 0; i < n; i++) {
    // with repair on, a queue pair that ran out of resends, or one flushed into ERR, is rebuilt (proxy_loop -> rep)
    if (repair && (wc[i].status == IBV_WC_RETRY_EXC_ERR || wc[i].status == IBV_WC_WR_FLUSH_ERR)) {
      qp_failed = true;
      continue;
    }
    if (wc[i].status == IBV_WC_RETRY_EXC_ERR)
      die("comm: rank %d work completion error %s (wr_id %lx): no acknowledgement for %.1f to %.1f s (ack timeout %d, IBA "
          "C9-141/142), a link down or a peer gone", rank, ibv_wc_status_str(wc[i].status), (unsigned long)wc[i].wr_id,
          retry_budget_s(ack_timeout), retry_budget_max_s(ack_timeout), ack_timeout);
    if (wc[i].status != IBV_WC_SUCCESS)
      die("comm: rank %d work completion error %s (wr_id %lx)", rank, ibv_wc_status_str(wc[i].status),
          (unsigned long)wc[i].wr_id);
    uint64_t kind = wc[i].wr_id >> 56, seq = wc[i].wr_id & ((1ull << 56) - 1);
    if (kind == kWrRelayToPrev) done_relay_prev = seq;
    if (kind == kWrRelayToNext) done_relay_next = seq;
    if (kind == kWrReplay) replay_done++;
    if (kind == kWrStat) {
      StatPend& P = sp[seq % 16];
      if (++P.cqes == P.chains) P.sent_ns = now_ns();
    }
  }
  return n;
}

// Posts a chain of work requests; signals its last one if the queue has gone 256 without a
// completion (or the caller already asked for one).
bool Ring::Impl::post_chain(Link& l, ibv_send_wr* wrs, int n) {
  for (int i = 0; i + 1 < n; i++) wrs[i].next = &wrs[i + 1];
  wrs[n - 1].next = nullptr;
  if (replaying) {  // a resend: its completion tells the repair it has landed
    wrs[n - 1].send_flags |= IBV_SEND_SIGNALED;
    wrs[n - 1].wr_id = wr_id(kWrReplay, 0);
    replay_wrs++;
  }
  l.unsignaled += n;
  if (wrs[n - 1].send_flags & IBV_SEND_SIGNALED) {
    l.unsignaled = 0;
  } else if (l.unsignaled >= 256) {
    wrs[n - 1].send_flags |= IBV_SEND_SIGNALED;
    l.unsignaled = 0;
  }
  ibv_send_wr* bad = nullptr;
  for (;;) {
    timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t0);
    int e = ibv_post_send(l.qp, wrs, &bad);
    clock_gettime(CLOCK_MONOTONIC_RAW, &t1);
    st.post_calls++;
    st.post_ns += (t1.tv_sec - t0.tv_sec) * 1000000000ull + (t1.tv_nsec - t0.tv_nsec);
    if (!e) return true;
    if (e != ENOMEM) die("comm: post_send: %s", strerror(e));
    st.post_retries++;
    poll(l);
    if (qp_failed && !replaying) return false;  // the repair resends this post whole
    wrs = bad;  // resume from the first request that was not taken
  }
}

namespace {
struct Chain {
  ibv_send_wr wr[4];
  ibv_sge sg[4];
  Flag flag[2];  // inline sources: copied into the request at post time
  int n = 0;
  void write(const Link& l, const uint8_t* local, uint32_t len, uint64_t remote_off) {
    if (!len) return;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)local;
    s.length = len;
    s.lkey = l.mr->lkey;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = len <= l.max_inline ? IBV_SEND_INLINE : 0;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
  void set_flag(const Link& l, int slot, uint64_t seq, uint32_t nbytes, uint32_t op, uint64_t remote_off) {
    flagword::stamp(flag[slot], seq, nbytes, op);  // and the check word: the relay reader's (flag_word.h)
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)&flag[slot];
    s.length = flagword::kSendBytes;
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
  // Two flags that are neighbours in the region (remote_off is the first), in one inline write of the first
  // flag's line and the second's {seq, nbytes, op} and check word (flag_word.h).
  void set_flag_pair(const Link& l, uint64_t seq, uint32_t nbytes, uint32_t op, uint64_t remote_off) {
    for (int k = 0; k < 2; k++) {
      memset(&flag[k], 0, sizeof(Flag));
      flagword::stamp(flag[k], seq, nbytes, op);
    }
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)&flag[0];
    s.length = sizeof(Flag) + flagword::kSendBytes;
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
};
}  // namespace

// This rank's contribution to collective seq goes to both neighbours (direct_segs). Each neighbour
// relays part A onward to the opposite rank, so A is sent first, with its own flag. Large
// contributions send A on domain 0 and B on domain 1 at the same time; consumers wait for both.
void Ring::Impl::post_direct(uint64_t seq, uint32_t n, uint32_t op, unsigned peers) {
  const int p = seq % kSlots;
  const uint8_t* mine = base + L.send[p];
  const bool split = n >= opt.split_domains_from;
  struct Side {
    Link* l[2];
    size_t buf, fa, fb;
    bool to_next;
  };
  Side sides[2] = {
      {{&to_next[0], &to_next[split ? 1 : 0]}, L.from_prev[p], L.flag(p, kFromPrevA), L.flag(p, kFromPrevB), true},
      {{&to_prev[0], &to_prev[split ? 1 : 0]}, L.from_next[p], L.flag(p, kFromNextA), L.flag(p, kFromNextB), false},
  };
  for (Side& sd : sides) {
    if (!(peers & (sd.to_next ? kPeerNext : kPeerPrev))) continue;
    Seg a, b;
    direct_segs(op, rank, sd.to_next, n, opt.rs_slow_pct, a, b);
    // Direct mode: nobody relays. An all-exchange still sends each neighbour all of it (A and B); a
    // reduce-scatter sends a neighbour only its own quarter (B), with A's flag for the waiters.
    if (direct && op == kOpReduceScatter) a.len = 0;
    static_assert(kFromPrevB == kFromPrevA + 1 && kFromNextB == kFromNextA + 1, "the A and B flags must be neighbours");
    if (direct && merge && !split) {
      // nobody relays, so A need not go first: the neighbour's bytes in one write, both flags in one
      Chain c;
      if (op == kOpReduceScatter) c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);
      else c.write(*sd.l[0], mine, n, sd.buf);
      c.set_flag_pair(*sd.l[0], seq, n, op, sd.fa);
      stat_sig(c.wr[c.n - 1], seq);
      post_chain(*sd.l[0], c.wr, c.n);
    } else if (!split) {
      Chain c;
      c.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);
      c.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
      c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);
      c.set_flag(*sd.l[0], 1, seq, n, op, sd.fb);
      stat_sig(c.wr[c.n - 1], seq);
      post_chain(*sd.l[0], c.wr, c.n);
    } else {
      Chain ca, cb;
      if (direct && op == kOpReduceScatter && rs_bal) {
        // nobody relays, so A is empty and today's B (the neighbour's whole quarter) loads domain 1 with 2.5 quarters
        // against domain 0's 0.5. Spread it: in halves (1), or next's on domain 0 and prev's on domain 1 (2). The
        // bytes land where they did; flag A follows what domain 0 carries, flag B what domain 1 carries.
        const uint32_t h = rs_bal == 1 ? split_at(b.len) : sd.to_next ? b.len : 0;
        ca.write(*sd.l[0], mine + b.off, h, sd.buf + b.off);
        ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
        cb.write(*sd.l[1], mine + b.off + h, b.len - h, sd.buf + b.off + h);
        cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);
      } else {
        ca.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);
        ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
        cb.write(*sd.l[1], mine + b.off, b.len, sd.buf + b.off);
        cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);
      }
      stat_sig(ca.wr[ca.n - 1], seq);
      stat_sig(cb.wr[cb.n - 1], seq);
      post_chain(*sd.l[0], ca.wr, ca.n);
      post_chain(*sd.l[1], cb.wr, cb.n);
    }
  }
  if (direct && (peers & kPeerOpp)) post_opp(seq, n, op);
  if (!replaying) st.posted++;
}

// Direct mode: this rank's contribution (reduce-scatter: the opposite rank's quarter) straight into the
// opposite rank's opp buffer, at the offsets the relays would have used, then the two flags the relays
// would have set. Small ones go as one write on opt.relay_domain, so the two NIC functions share the
// three peers; large ones as two halves on the two domains, like the neighbours' parts.
void Ring::Impl::post_opp(uint64_t seq, uint32_t n, uint32_t op) {
  const int p = seq % kSlots;
  const uint8_t* mine = base + L.send[p];
  uint32_t off = 0, len = n;
  if (op == kOpReduceScatter) {
    len = n / 4;
    off = (rank + 2) % kRanks * len;
  }
  static_assert(kOpp1 == kOpp0 + 1, "the opp flags must be neighbours");
  if (n < opt.split_domains_from) {
    Link& l = to_opp[opt.relay_domain];
    Chain c;
    c.write(l, mine + off, len, L.opp[p] + off);
    c.set_flag_pair(l, seq, n, op, L.flag(p, kOpp0));
    stat_sig(c.wr[c.n - 1], seq);
    post_chain(l, c.wr, c.n);
  } else {
    const uint32_t h = split_at(len);
    Chain c0, c1;
    c0.write(to_opp[0], mine + off, h, L.opp[p] + off);
    c0.set_flag(to_opp[0], 0, seq, n, op, L.flag(p, kOpp0));
    c1.write(to_opp[1], mine + off + h, len - h, L.opp[p] + off + h);
    c1.set_flag(to_opp[1], 0, seq, n, op, L.flag(p, kOpp1));
    stat_sig(c0.wr[c0.n - 1], seq);
    stat_sig(c1.wr[c1.n - 1], seq);
    post_chain(to_opp[0], c0.wr, c0.n);
    post_chain(to_opp[1], c1.wr, c1.n);
  }
}

// Forward a neighbour's part A to the other neighbour, for whom it comes from the opposite rank:
// what next sent goes to prev as its opp flag 0, what prev sent goes to next as its opp flag 1.
// All-exchange relays travel on opt.relay_domain; reduce-scatter relays on the other domain, which
// then carries part A plus the relay while B has the first one to itself.
void Ring::Impl::post_relay(bool to_prev_side, uint64_t seq, uint32_t n, uint32_t op) {
  const int p = seq % kSlots;
  const Seg r = relay_seg(op, rank, to_prev_side, n, opt.rs_slow_pct);
  const int d = op == kOpReduceScatter ? 1 - opt.relay_domain : opt.relay_domain;
  Chain c;
  if (to_prev_side) {
    Link& l = to_prev[d];
    c.write(l, base + L.from_next[p] + r.off, r.len, L.opp[p] + r.off);
    c.set_flag(l, 0, seq, n, op, L.flag(p, kOpp0));
    c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
    c.wr[c.n - 1].wr_id = wr_id(kWrRelayToPrev, seq);
    post_chain(l, c.wr, c.n);
    st.relayed[0]++;
  } else {
    Link& l = to_next[d];
    c.write(l, base + L.from_prev[p] + r.off, r.len, L.opp[p] + r.off);
    c.set_flag(l, 0, seq, n, op, L.flag(p, kOpp1));
    c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
    c.wr[c.n - 1].wr_id = wr_id(kWrRelayToNext, seq);
    post_chain(l, c.wr, c.n);
    st.relayed[1]++;
  }
}

// Statistics (Options::stats_s), direct mode. Per collective, on this box's clock: `sent` = own doorbell seen -> the
// last of this rank's writes acknowledged (its data is in every peer's memory: time on the wire, with the peers'
// traffic on the same ports); `all` = own doorbell -> the last of the six arrival flags (what a kernel that posts and
// then waits sees; 0 and counted as `laggard` when everything was here before this rank posted); `lag` = all - sent
// when positive (the peers posted later than this rank, or their path was slower); `early` = how long before this
// rank's own post the last flag arrived, for the laggard ones; `gap` = the previous collective's last arrival -> this
// doorbell (the GPU side: reduce, compute, copy in; `piped` counts posts made before the previous one had arrived).
void Ring::Impl::stat_step() {
  static const int ks[kNumWait] = {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1};
  {
    StatPend& A = sp[stat_arrival % 16];
    const int p = stat_arrival % kSlots;
    for (int k = 0; k < kNumWait; k++)
      if (!(A.got >> k & 1) && load_acquire(&flag(p, ks[k])->seq) == stat_arrival) {
        A.got |= 1 << k;
        A.last_arr = now_ns();
        if (!A.first_arr) A.first_arr = A.last_arr;
      }
    if (A.got == (1 << kNumWait) - 1) {
      A.got |= 1 << kNumWait;  // complete
      stat_arrival++;
    }
  }
  while (stat_fin < next_post && stat_fin < stat_arrival && sp[stat_fin % 16].sent_ns) {
    StatPend& P = sp[stat_fin % 16];
    int b = 0;
    while (b < 32 && (1u << b) < P.nbytes) b++;
    StatBucket& B = sb[P.op == kOpReduceScatter][b];
    B.n++, B.bytes += P.nbytes;
    B.sent_ns += P.sent_ns - P.post_ns;
    if (P.last_arr > P.post_ns) {
      B.all_ns += P.last_arr - P.post_ns;
      if (P.last_arr > P.sent_ns) B.lag_ns += P.last_arr - P.sent_ns;
    } else {
      B.laggard++, B.early_ns += P.post_ns - P.last_arr;
    }
    if (stat_prev_last) {
      if (P.post_ns >= stat_prev_last) {
        const uint64_t g = P.post_ns - stat_prev_last;
        if (g < 50000000ull) B.gap_ns += g;  // not the idle time
        B.gh[g < 25000 ? 0 : g < 100000 ? 1 : g < 1000000 ? 2 : 3]++;
        if (g < 1000000) B.gs_ns += g;
      } else {
        B.piped++;
      }
    }
    stat_prev_last = P.last_arr;
    P.got = 0, P.first_arr = P.last_arr = 0;
    stat_fin++, stat_n++;
  }
  if (!(++stat_last_print & 0xfff)) {
    static uint64_t next_ns = 0;
    const uint64_t t = now_ns();
    if (!next_ns) next_ns = t + (uint64_t)stats_s * 1000000000ull;
    if (t >= next_ns) {
      next_ns = t + (uint64_t)stats_s * 1000000000ull;
      if (stat_n != stat_printed_n) stat_print();
      stat_printed_n = stat_n;
    }
  }
}

void Ring::Impl::stat_print() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  for (int o = 0; o < 2; o++)
    for (int b = 0; b <= 32; b++) {
      const StatBucket& B = sb[o][b];
      if (!B.n) continue;
      std::fprintf(stderr,
                   "comm-stats t=%ld rank=%d op=%s le=%u n=%lu bytes=%lu all_us=%.0f sent_us=%.0f lag_us=%.0f gap_us=%.0f "
                   "early_us=%.0f piped=%lu laggard=%lu g25=%lu g100=%lu g1000=%lu gmore=%lu gshort_us=%.0f\n",
                   (long)ts.tv_sec, rank, o ? "rs" : "ax", b >= 32 ? 0xffffffffu : 1u << b, (unsigned long)B.n,
                   (unsigned long)B.bytes, B.all_ns / 1e3, B.sent_ns / 1e3, B.lag_ns / 1e3, B.gap_ns / 1e3, B.early_ns / 1e3,
                   (unsigned long)B.piped, (unsigned long)B.laggard, (unsigned long)B.gh[0], (unsigned long)B.gh[1],
                   (unsigned long)B.gh[2], (unsigned long)B.gh[3], B.gs_ns / 1e3);
    }
}

// Diagnostics: answer each GPU post by setting the six wait flags locally.
void Ring::Impl::loopback_loop() {
  while (!stop.load(std::memory_order_relaxed)) {
    Flag* f = flag(next_post % kSlots, kPost);
    if (load_acquire(&f->seq) == next_post) {
      const int p = next_post % kSlots;
      for (int k : {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1}) __atomic_store_n(&flag(p, k)->seq, next_post, __ATOMIC_RELEASE);
      st.posted++;
      next_post++;
    }
  }
}

// One thread, busy-polling: the GPU's doorbell, the two neighbours' "part A arrived" flags, and the
// completion queues. A relay of collective s may only be posted once the relay of s - 1 in the
// other direction has completed. The neighbour that next overwrites the buffer relay s - 1 read
// from (with s - 1 + kSlots) must first consume s, which needs relay s: so by then this rank's NIC
// is done with that buffer. The thread spins while there is traffic; after opt.idle_backoff_ms
// without any, it polls every opt.idle_poll_us (checked every 1024 rounds, off the hot path).
void Ring::Impl::proxy_loop() {
  const uint64_t backoff_ns = (uint64_t)opt.idle_backoff_ms * 1000000ull;
  uint64_t last_work = now_ns();
  unsigned rounds = 0;
  bool worked = false;
  while (!stop.load(std::memory_order_relaxed)) {
    if (!repair || rep.running()) {
      Flag* f = flag(next_post % kSlots, kPost);
      if (load_acquire(&f->seq) == next_post) {
        io_fence();
        if (next_post < tr.size()) tr[next_post].post = now_ns();
        if (stats_s) {
          StatPend& P = sp[next_post % 16];
          P.post_ns = now_ns(), P.sent_ns = 0, P.chains = P.cqes = 0;
          P.nbytes = load_relaxed(&f->nbytes), P.op = load_relaxed(&f->op);
        }
        if (repair) rep.record_post(next_post, load_relaxed(&f->nbytes), load_relaxed(&f->op), *rh);
        post_direct(next_post, load_relaxed(&f->nbytes), load_relaxed(&f->op));
        next_post++;
        worked = true;
      }
    }
    if (!direct) {
      Flag* f = flag(next_relay_prev % kSlots, kFromNextA);
      if (flagword::arrived(f, next_relay_prev)) {  // seq and the check word: nbytes and op are this post's
        if (done_relay_next + 1 >= next_relay_prev) {
          io_fence();
          post_relay(true, next_relay_prev, load_relaxed(&f->nbytes), load_relaxed(&f->op));
          if (next_relay_prev < tr.size()) tr[next_relay_prev].relay[0] = now_ns();
          next_relay_prev++;
          worked = true;
        } else if (held_prev != next_relay_prev) {
          held_prev = next_relay_prev;
          st.relay_waits++;
        }
      }
    }
    if (!direct) {
      Flag* f = flag(next_relay_next % kSlots, kFromPrevA);
      if (flagword::arrived(f, next_relay_next)) {  // seq and the check word: nbytes and op are this post's
        if (done_relay_prev + 1 >= next_relay_next) {
          io_fence();
          post_relay(false, next_relay_next, load_relaxed(&f->nbytes), load_relaxed(&f->op));
          if (next_relay_next < tr.size()) tr[next_relay_next].relay[1] = now_ns();
          next_relay_next++;
          worked = true;
        } else if (held_next != next_relay_next) {
          held_next = next_relay_next;
          st.relay_waits++;
        }
      }
    }
    for (int d = 0; d < kDomains; d++) {
      if (poll(to_next[d])) worked = true;
      if (poll(to_prev[d])) worked = true;
      if (direct && poll(to_opp[d])) worked = true;
    }
    // the repair ring is read every 1024 rounds while the ring runs, every round otherwise
    if (repair && (qp_failed || replay_done || !rep.running() || ++repair_rounds >= 1024)) {
      repair_rounds = 0;
      repair_step();
    }
    if (backoff_ns && ++rounds == 1024) {
      rounds = 0;
      const uint64_t t = now_ns();
      if (worked) {
        last_work = t;
        worked = false;
      } else if (t - last_work > backoff_ns) {
        usleep(opt.idle_poll_us);
        rounds = 1023;  // backed off: check after every round
      }
    }
    if (stats_s) stat_step();
    if (next_arrival < tr.size()) {
      const int p = next_arrival % kSlots;
      static const int ks[kNumWait] = {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1};
      int got = 0;
      for (int k = 0; k < kNumWait; k++) {
        uint64_t& t = tr[next_arrival].arrive[k];
        if (!t && load_acquire(&flag(p, ks[k])->seq) == next_arrival) t = now_ns();
        got += t != 0;
      }
      if (got == kNumWait) next_arrival++;
    }
  }
  if (stats_s && stat_n != stat_printed_n) stat_print();
}

}  // namespace comm

// The pool's side of lend::Lender (lend.h): the numbers, who holds them, the reservations, the cut. Shared by window.cu and
// tenant.cu.
#pragma once
#include <chrono>

#include "model/impl.h"

namespace model {



struct Model::Impl::LendOps {
  Model::Impl& m;
  size_t numbers() const { return m.calloc->numbers(); }
  static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  // The room is made first (the pool's own eviction of stored conversations), then what still sits in the cut is moved below it.
  bool vacate(size_t top) {
    const bool busy = m.core->vacate((uint32_t)top) != 0;
    if (busy) m.lend_line(false);
    return busy;
  }
  bool make_room(size_t removed) {
    m.lend_evict0 = m.core->evict_steps_total;
    m.core->last_move = decltype(m.core->last_move)();
    const double t0 = now_s();
    const bool ok = m.core->make_room(removed);
    m.lend_room_ms = 1e3 * (now_s() - t0);
    m.lend_cut_ms = 0;
    return ok;
  }
  // The handle count the cut leaves is checked by the caller's proof (the pool's own count before and after, against the
  // arithmetic): a rank that disagrees is named there, and every rank answers alike.
  bool release(size_t top, int) {
    const double t0 = now_s();
    m.pool_cut(top);
    m.lend_cut_ms = 1e3 * (now_s() - t0);
    m.lend_line(true);
    return true;
  }
  bool grow_all(size_t more) { return m.pool_grow_all(more); }
};

}  // namespace model

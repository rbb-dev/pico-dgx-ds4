// Model::mirror_state (model.h): the audit's read-back of a slot's copy mirror (DSGB10_COPY_DELTA=2, server/pmirror.h audit_tail).
// Host code only, compiled by the host compiler: copy.cu's own host functions (Index::view, tokens_copy, table_copy) after the
// stream's queued work. No kernel and no served path calls it: only cmd.cpp's tokens_audit, under the audit setting.
#include "model/spec.h"

namespace model {

Model::MirrorState Model::mirror_state(int n) {
  MirrorState s;
  if (!d_->spec || !d_->spec->copy) return s;
  const copy::Index& ix = *d_->spec->copy;
  const int u = d_->cur_unit;
  if (u < 0 || u >= (int)ix.plan().size() || ix.plan()[u].cap <= 0) return s;
  CUDA_CHECK(cudaStreamSynchronize(d_->st));  // the sets and steps queued before it have written the mirror and its table
  s.on = true;
  s.len = ix.view(u).len;
  if (n > 0) s.tok = ix.tokens_copy(u, n);
  s.first = n > ix.plan()[u].cap ? n - ix.plan()[u].cap : 0;  // tokens_copy's first position: the ring holds cap positions
  s.tab = ix.table_copy(u);
  return s;
}

int Model::mirror_cap(int slot) const {
  if (!d_->spec || !d_->spec->copy || slot < 0 || slot >= kMaxSlots) return 0;
  const copy::Index& ix = *d_->spec->copy;
  const int u = d_->unit_of[slot];
  return u >= 0 && u < (int)ix.plan().size() ? ix.plan()[u].cap : 0;
}

}  // namespace model

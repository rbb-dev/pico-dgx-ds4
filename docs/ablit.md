# The runtime abliteration

A published abliteration edits two weights of each layer, `attn.wo_b` and `ffn.shared_experts.w2`, as
`W' = W - s Q Q^T W`: Q an orthonormal basis of a few directions, s a strength per layer and weight. The engine applies the
same edit to those weights' outputs, `y' = y - s Q (Q^T y)`, on the rows of the requests that ask for it. The weights
stay the checkpoint's: one set of rank files serves the model as published and its abliterated variant, in the same
batch, and a request picks per request.

## Serving it

Start every rank with `--ablit FILE` (repeatable, up to 4 slots). With one `--ablit FILE` and the services of [setup.md](setup.md), put `ablit.bin` on rank 0 only: the start helper copies it to the workers at every start. The front-end then serves two model names from the one engine:
`--model-name NAME` runs the checkpoint as published (slot 0), and `NAME-ablit` runs the same request with slot 1 applied.
With multiple `--ablit FILE` flags (slots 1..4), pass matching repeatable `--ablit-alias SUFFIX` flags on `dsfront` (for example `--ablit-alias ablit --ablit-alias derisked` serves `NAME`, `NAME-ablit` on slot 1, and `NAME-derisked` on slot 2 simultaneously in the same batch).
`GET /v1/models` lists `NAME` and every configured alias, a request picks one with its `model` field (names match exactly), and the response's
`model` is the name the request asked for; any other `model` runs as `NAME`. On the default `NAME`, `deepseek-v4.1-flash-1214`,
the names `deepseek-v4.1-flash-1017` and `deepseek-v4.1-flash-1017-ablit` are still accepted (the plain path and slot 1, the response
under the name sent), so existing clients keep working; `/v1/models` does not list them, and a front-end started with its own `--model-name` has no such names. Conversations on different slots never share
a session, since a session is keyed by its slot index (`0..=15`) in both memory and saved tables. `--no-ablit-alias` on the front-end serves `NAME` only.
The front-end does not know whether the engine has a file: without `--ablit` a request for an alias runs as published,
so serve each alias only with its corresponding slot loaded.

## The file

The file for DeepSeek-V4.1-Flash-1214 (revision `1589ebaa`) is in this repository:
`ds41f-4xgx10-switchless/tools/ablit/ablit.bin` (778,624 bytes, sha256 `79e433efc9a37eec99777a89493c1dd915a6cd1bb45e1974f0d0217946eb6361`), made from mrfakename's edit for 1214 as below. Copy it to
`~/dsgb10/ablit.bin` on rank 0; `setup.md` gives its sha256. The file made for 1017 (sha256 `42b85416...`, in this repository's history) is not for this checkpoint: it holds
`G = W2^T Q` from the checkpoint's shared experts, and 1214's differ. To make it again, or from another edit,
`tools/ablit/make_ablit.py` makes it from the edit and the checkpoint:

```bash
python3 tools/ablit/make_ablit.py --edit abliteration-edit.npz --ckpt ~/dsgb10/model --out ~/dsgb10/ablit.bin
# or straight from the Hub, reading only the 40 shared-expert w2 tensors it needs (about 470 MB):
python3 tools/ablit/make_ablit.py --edit abliteration-edit.npz \
    --hf deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522 --out ablit.bin
```

The edit used here is the `abliteration-edit.npz` in the Hub repository mrfakename/DeepSeek-V4.1-Flash-1214-abliterated at revision
`3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7` (MIT; download that file first, sha256 `a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4`; a rank-2
subspace, strength 1.6 on wo_b and on the shared expert of every layer 0-39: 80 sites. The 1017 edit had 62: wo_b on layers 0-31 and shared experts on layers 10-39, with varying strengths). Its Q, strengths and, per layer,
`G = W2^T Q` from the checkpoint's shared expert (`[2304][2]`) make a 778,624-byte file (the script prints the size and the sha256 of what it wrote). Every rank reads the same file
(`--ablit FILE`) and keeps its G rows `[576 r, 576 r + 576)`, the intermediate units it holds.

## File format (`DSGB10AB` v1 and v2)

Header (64 bytes, little-endian): magic `DSGB10AB`, six `u32` words `(version, layers, dim, inter, k, flags)`, and the 32-byte sha256 of the source edit.

- **v1** (`flags == 0`): shared `Q f32 [dim][k]`, `scales f32 [layers][2]`, `G f32 [layers][inter][k]`.
- **v2** (`flags` bitmask: `1` = per-layer `Q`, `2` = per-layer row-scale `R`, `4` = full FFN output projection):
  - `Q`: `f32 [layers][dim][k]` when bit 0 is set, else shared `f32 [dim][k]`.
  - `scales`: `f32 [layers][2]`.
  - `G`: `f32 [layers][inter][k]` when bit 2 is **clear** (omitted when bit 2 is set).
  - `R` (when bit 1 is set): `f32 [layers][dim]`, static per-row L2 norm-restoration factor `‖W_stock[i]‖₂ / ‖W_proj[i]‖₂` applied to `wo_b`'s output (`y'_i = R[L][i] * (y_i - s Q_L[i] (Q_L^T y))`). Because `diag(R_L) (I - s Q_L Q_L^T)` is linear, it commutes with TP=4 all-reduce and runs in the same single `k_rows` kernel without FP8 weight requantization.
  - Full FFN output projection (bit 2, `kFlagFfnAll`): `scales[L][1]` projects `Q` out of the combined FFN output (`ymoe` in decode/wide, `sub` in prefill — covering both shared and all routed experts simultaneously) directly via `k_rows`, with no `G` matrix or prefill all-gather.

## What the engine does

- wo_b is row-parallel: each rank's partial sum is full length before the all-reduce, so each rank projects its own
  partial (model.cu `attention`) and the sum is the projected sum.
- The shared expert's output is added inside the MoE kernels to the routed experts' sum, so it is projected through its
  input: `Q^T (W2 h) = G^T h`, h the shared expert's activations as the MoE kernels left them (`moe_routed`'s workspace,
  `moe_prefill_shared` for the wide steps and prefill). The kernels reading h and correcting the MoE's partial run
  after the MoE (model/ablit.cu); the MoE kernels are unchanged.
- Prefill (a chunk is one session's): attention's sums are projected on each rank's own rows; the shared expert's dot
  products of every row are all-gathered (8 bytes a row) and each rank corrects its rows. CED's replay goes through the
  same code.
- A row's variant slot is its session's `Sampling::ablit` (`0` = stock, `1..4` = loaded `--ablit` slot, encoded in `kFlagAblit` + bits 16..19 of `SubmitFlags`).
  One kernel launch per active layer reads the slot table and serves mixed batches of stock and all loaded variants in the same captured graph; a
  row at slot 0 keeps its bits. Prefill skips the edit's launches when the chunk's session is at slot 0.
- Without `--ablit` nothing is launched.

Cost (estimated, not timed on its own): with `--ablit` on, one launch per active site and layer and step regardless of
how many slots are loaded (up to 4), each a few microseconds; an edited row reads its 5,120 values once more.

## Tests

`model/tests/ablit_test` (one GB10): v1 per-rank G slices; v2 per-layer Q + per-row R loading; simultaneous mixed batches of stock (slot 0), v1 (slot 1), and v2 (slot 2) against a double-precision reference; rows at slot 0 bit for bit; prefill paths for both v1 and v2.

# wide64: a drafted batch step of up to 64 rows

Status: increments 1-3 + OEA on the wide MoE built on branch `wide64` and DEPLOYED 2026-11-05 17:00 UTC (4351868,
`DSGB10_WIDE=48`): code16 296 -> 350, agent 215 -> 240, c1 unchanged, qeval 71/71, needle 3/3.
Original status line: design, increment 1 (bench model) and increment 2 (wide `launch_batch` body, 4-rank verified) on branch `wide64`. Production stays on
cb61118 + `DSGB10_BUDGET=1 DSGB10_OEA=4,12,9` until a wide build passes every gate.

## Why

The live 16-row step (8 agent sessions at 80-300K, nsys) is ~63-68 ms: MoE 37.5 (expert-union bytes), dense
11.7, draft pass 11.5 (3 serial passes), collectives 7.5, attention + indexer 3.4. `kMaxRows = 16` caps a
step at one draft per session at S = 8 (budget 16 - S), even though agent drafts are accepted ~92 % of the
time (live log, OEA build: 1143 of 1247 drafts accepted, 14.8 tokens per 15.5-row step). More rows per step
are cheap in bytes: the union grows sub-linearly (16 sessions x k rows: 48 / 70 / 87 / 99 experts per layer at
k = 1 / 2 / 3 / 4), and the prefill kernels read the union once at 226-230 GB/s, where 16-row decode chunks
re-read shared experts and dense weights per chunk.

## Measured model (increment 1: bench_chain, one rank, synthetic weights)

`bench_chain --rows R --experts U --variants ...` now runs 17-64 rows: `base` = the decode kernels in chunks of
16, `wide` = dense projections as prefill GEMMs (rmsnorm + `gemm_fp8_p` / `gemm_woa_p` / `gemm_bf16_p`) and
the MoE as `router_topk` + `moe_prefill`, `hgemm` = the head as a GEMM (raw head), attention / indexer
stand-ins once per 16-row group, collective stand-ins scaled per row as before. U from the real route dump.

| rows | U/layer | base (16-chunks) ms | wide ms | wide+hgemm ms | ms per row |
|---|---|---|---|---|---|
| 16 | 48 | 58.1 | (= base) | - | 3.63 |
| 24 | 60 | 117.7 | 77.6 | 76.4 | 3.18 |
| 32 | 71 | 150.6 | 88.8 | 87.7 | 2.74 |
| 48 | 87 | - | 108.1 | 105.8 | 2.20 |
| 64 | 99 | - | 127.5 | 124.0 | 1.94 |

Split at 32 rows / 48 experts: base 111.9, wide 69.7, MoE-only wide 77.6, dense-only wide 108.5. So the MoE
gains most, and the dense GEMMs matter only once the MoE is wide. Marginal cost in the wide path is
~1.2 ms per row (24 -> 64 rows, union growth included) against ~3.6 ms per row in 16-row decode steps.
The live engine runs ~10 % above bench_chain at 16 rows (64 vs 58 ms).

### Measured on the engine (increment 2, 4 ranks, real weights, 2026-11-05)

`--mode batch --batch-tf` (8 sessions at 1-4.6K, teacher-forced) and `--mode bench --bench-groups` (ctx 4K,
natural routing; "rotated" = each session's routing shifted, the worst case for the union):

| rows | batch-tf ms (8 sess) | bench natural ms | experts/layer | bench rotated ms | ms per row (natural) |
|---|---|---|---|---|---|
| 16 (decode path) | 61.8 | 57.2-64.1 | 47-52 | 64.6-81.7 | 3.6-4.0 |
| 32 (wide) | 98.3 | 96.7-104.3 | 76-79 | 112.9-128.5 | 3.0-3.3 |
| 48 (wide) | 119.6 | 116.5-122.0 | 94-99 | 151.2-159.4 | 2.4-2.5 |
| 64 (wide) | 139.1 | 143.0 | 112 | 189.1 | 2.2 |

The engine runs 10-15 % above the bench_chain model (real collectives and attention). Correctness: each
session's samples are identical across 32-, 48- and 64-row steps (row results do not depend on the batch);
against the 16-row decode path 35 of 768 teacher-forced argmaxes differ (ulp-level drift flipping near-ties
on this synthetic code/doc text), golden-next-token matches 444 vs 446 of 768. qeval at c4/c16 is still the
gate once serve can reach the wide path.

### What that buys (estimate from the measured step times, not yet measured end to end)

| load | today | wide step | step ms (est.) | tokens/step (est.) | tok/s (est.) |
|---|---|---|---|---|---|
| 8 agent sessions | 16 rows, 14.8 tok, ~64 ms + host | 8 x 4 = 32 rows (measured 98 ms) | ~98 + draft ~12 | ~27-29 | ~245-265 (live 215) |
| code16 | 16 rows, 16 tok, ~54 ms (OEA) | 16 x 3 = 48 rows (measured 117-122 ms) | ~120 + draft ~23 | ~38-42 | ~270-300: no gain over live 296 without OEA on the wide MoE and a one-pass drafter |

Revised after the engine numbers: the wide step alone is a modest win for agent load and none for code16.
Code16 >= 400 needs both the wide drafter pass (one pass over 16 entries instead of 6 serial 3-entry
passes, ~23 ms today at 16 entries) and OEA on the wide MoE; it is not guaranteed by these numbers. Agent
load is the clearer win (more drafts per session at high acceptance). c1 never takes the wide path.

## Design

### Row buckets
Steps of 1..16 rows keep today's kernels, graphs and bits (c1, c4 and every 16-row step unchanged). Steps of
17..64 rows run the **wide body** of the bucket that holds them: 24, 32, 48 or 64 rows. The rows past R in a
bucket are **pad rows**: copies of the step's last real row (same token, position, slot), so they add no
experts to the union and compute the same values; every state writer masks rows >= `in->rows` (device
value), so a pad row never writes KV, compressed KV, index keys, carries, draft windows or samples.

### Capacity constants
- `config.h`: `kMaxRows` = 64 (step buffers, StepIn/SampleOut rows, Engram segments, route ring);
  new `kDecodeRows` = 16 (what the decode kernels take per call; `dsk::kMaxRows`, `attn::kMaxDecodeRows`
  stay 16); `kMaxSessRows` stays 8 (one session's rows, the attention contract); `ops::kMaxSess` decoupled
  from rows: 16 sessions.
- `dspark::kMaxHidden` -> 64 (the main_hidden tap of a wide step).
- Ring cap is 4 MiB per rank (`--ring-cap` default): 64 rows x 5120 fp32 = 1.25 MiB fits every collective.

### The wide body (forward_rows, R > 16)
| piece | 16-row path | wide path |
|---|---|---|
| attn_norm + wq_a + wkv | `gemv_fp8_norm` / rmsnorm + r16 GEMV | rmsnorm (+act_quant) + `gemm_fp8_p` (2 segs) |
| compressor rows | `compressor_project_rows` (<= 16) | the same in 16-row groups |
| all-gather + mixes | `allgather_attn_mix` RB 8/16 | RB 64 instance (or 16-row chunks, measured) |
| kv_write / compressor_emit | rows of the step | rows of the step, masked at `in->rows`, groups of 16 in order |
| q_norm + wq_b (+ idx wq_b) | normed GEMV | rmsnorm + `gemm_fp8_p` |
| indexer | `index_dense(_blocks)` <= 16 | in 16-row groups (pos, top-k, pool offset per group) |
| sparse_attn | rows of the step | rows of the step (no row cap; scratch sized 64) |
| wo_a + wo_b | `gemv_woa` + `gemv_fp8` | `gemm_woa_p` (+act_quant) + `gemm_fp8_p` |
| all-reduce + hc | `allreduce_hc` RB 8/16 | RB 64 instance |
| gate + routing | `gemv_bf16_norm` + routing inside `moe_routed` | rmsnorm + `gemm_bf16_p` + `router_topk` (OEA variant later) |
| MoE | `moe_routed` r16 | `moe_prefill` (grouped, ~1 ulp vs decode) |
| head | coded `gemv_bf16x_norm` | coded GEMV in 16-row groups (a coded-head GEMM later: -2..-3.5 ms at 48-64 rows) |
| sampler | `k_sample<8/16>` | `k_sample<64>` (grid 64, posted bytes 64 rows) |

Attention keeps the contract: <= 8 rows of one session per step, and groups of 16 run in row order, so a
session that straddles two groups is two consecutive calls (as two decode steps).

### Exactness
The 1..16-row bodies are untouched (bit-identical). A wide body's rows equal the same rows run in a 16-row
step only to ~1 bf16 ulp (prefill GEMM K-chains and moe_prefill vs the decode MoE). Each row is still
independent of the other rows of its step (no cross-row reductions), so outputs do not depend on batch
composition within the wide path. The operator accepted the ulp-level difference on condition that qeval holds
(>= 71 at c4 and c16).

### Spec (B3) changes
- `spec_batch_graph`: switch bodies 1..16 as today, plus 4 wide bodies (bucket index); `k_spec_in_batch`
  lays out pad rows and sets the bucket.
- `k_spec_gate_batch_all`: the row budget generalizes to 64. With `rbudget > 16` the gate keeps drafts by
  survival under a step-cost table (ms by bucket), i.e. it grows rows only while the marginal expected tokens
  beat the marginal ms (expert-budget-aware trimming without per-row expert knowledge: the bucket curve
  carries the union growth).
- Host: `kMaxSpecEnts` 8 -> 16 (entries), cap per entry 5 drafts, budget by load (S <= 4: 16 rows, the
  current path; S >= 5: up to 64).
- Draft pass: phase 1 keeps the 3-entry passes; phase 2 runs one pass over all entries through the prefill
  GEMMs (drafter rows 5 x entries <= 80).

### Increments (each with a test against the 16-row path)
1. bench_chain wide model (done, table above).
2. Capacity split (`kMaxRows` 64 / `kDecodeRows` 16 / `kMaxSess` 16), buffers, StepIn/SampleOut, sampler
   RB 64, fused collectives RB 64. Test: coll_tests at 17..64 rows vs the separate kernels; all existing
   tests unchanged; 1..16-row golden hashes unchanged.
3. Wide forward for `launch_batch` (no drafts), eager then graphs per bucket, row masking. Test: `--mode
   batch --batch-tf` with G x S rows (e.g. 6 x 8 = 48): each session's samples vs the 16-row run (allow
   ulp-level drift; logits max diff reported), plus `bench --ks` step times by bucket on 4 ranks.
4. Wide bodies in the B3 spec graph + generalized budget gate. Test: spec_batch_test, serve on 18901:
   abbench, agentload, qeval c4/c16, needle.
5. Wide drafter pass (one pass, GEMMs). 6. OEA routing for the wide MoE. 7. Coded-head GEMM.

### Gates to deploy
chat c1 >= 78, code c1 >= 134, code16 >= 400 (target) or a clear win at agent load, qeval >= 71 at c4 and
c16, needle 3/3 at 948K, health 200 and 17*23 = 391 after.

## Increments 5 and 7 and the gate re-fit (05f572f)

- One-pass drafter (`DSGB10_DRAFT1=T`, serve uses 6): a batch step of T or more entries drafts every entry in one
  pass (`Draft::draft_batch_wide`): wq_b, wo_a and wo_b as prefill GEMMs, the MoE as moe_prefill (repeat picks
  weighted 0), the FP8 head as one GEMM; wq_a + wkv, the gate and decode_prep keep the 15-row GEMV calls. Drafts are
  within ~1 ulp of the 3-entry passes; the verified tokens cannot change. Serve, code16: 48-row step GPU time
  119-120 -> 108-109 ms, code16 352 -> 387 tok/s.
- Coded-head GEMM (`dsk::gemv_bf16_norm_rows`, on by default, `DSGB10_HEADG=0` turns it off): a wide step's head in
  one read of the coded weights, bit-exact with the 16-row groups (batch-tf sample hashes identical at 32, 48 and
  64 rows). Step ms: 32 rows 98.3 -> 97.7, 48 120.1 -> 119.0, 64 139.1 -> 138.2.
- Gate cost re-fit from serve GPU ms by rows with the one-pass drafter: `DSGB10_WIDE_COST=24,2.2,57,1.1`. code16
  (two runs each): WIDE=48 382/389, WIDE=56 406/408, WIDE=64 426/433 (old cost model at 64: 421/425, code8 299 vs 335).

Serve results, 16 slots (4 at 1M), BUDGET=1, OEA=4,12,9, DRAFT1=6, WIDE=64, WIDE_COST=24,2.2,57,1.1:

| build | chat c1 | code c1 | code8 | code16 | agent load | qeval c4/c16 | needle 948K |
|---|---|---|---|---|---|---|---|
| 4351868 WIDE=48 | 79.3 (9-run med 82.2) | 136.3 (9-run med 139.5) | 295 | 349.7 | 239.5 | 71/71 | 3/3 |
| 05f572f WIDE=64 | 78.1 (9-run med 79.7) | 133.8 (9-run med 138.4) | 330.4 | 438.4 | 259.9 | 71/71 | 3/3, 9.6k tok/s |

## The 96-row build (steps of 65 to 96 rows)

`DSK_WIDE_ROWS` (the engine's top CMakeLists.txt; 96 by default, `-DDSK_WIDE_ROWS=64` builds the 64-row limit in its own build
directory) makes `model::kMaxRows` and the kernels' widest row-group call 96 rows: two more wide bodies (80 and 96 rows) join the list of `model/spec_batch.h`, and `DSGB10_WIDE` may be set up to 96.
A start with `DSGB10_WIDE=64` on a 96 build runs the same bodies as the 64 build, the steps of 17 to 64 rows on the same sampler and collective instances
(`ops::row_budget`: 8, 16, 64, else 96); a value above the build's limit is clamped and the start says so. The draft tap's piece in a prompt's
path stays 64 rows (`kFeatPiece`, `model/prefill.cu`). The start line "spec: batch step graphs: ..." ends with the row limit in force, the
build's limit and the widest body. A dump of `DSGB10_ROUTE_DUMP` of a 96 build has records of 46,856 bytes (31,240 in a 64 build): read it
with `tools/route_rows.py`.

## The 128-row build (steps of 97 to 128 rows)

`-DDSK_WIDE_ROWS=128` (the default build; `-DDSK_WIDE_ROWS=96` is a build directory of its own) makes `model::kMaxRows` and the kernels' widest row-group call
128 rows: two more wide bodies (112 and 128 rows) join the list, and `DSGB10_WIDE` may be set up to 128. A start with `DSGB10_WIDE=96` on a
128 build runs the 96 build's bodies, the steps of 65 to 96 rows on the 96-row sampler (`ops::row_budget`: 8, 16, 64, 96, else 128); the
128-row sampler runs 32 blocks of 4 rows. The kernels at 7 and 8 groups, each row's arithmetic that of its group of 16 rows:
- the slice-serial FP8 kernel (`k_gemv_fp8_rs`, served for wq_a + wkv, wq_b, wo_b) takes 7 and 8 groups in one launch, in passes of 3 groups
  over the warp's weight tile (`DSK_RS_PASS=3`, the default) or of 4 (`DSK_RS_PASS=4`); a pass after the first reads the tile again, from L2;
- the bf16 row-group kernels (the router's gate, wo_a, the head) and the FP8 row-group kernel without the slice-serial path run rows 0..95
  and then rows 96.. as two calls of the 96-row forms: the weights are read twice;
- the experts' union keeps a fourth word of row bits (rows 96..127); `k_moe_down_ra`'s block (about 55 KiB: the sums of 128 rows) is the
  launch's dynamic shared memory and an SM holds one block of 4 warps (two at 96 rows in a 96 build): its adds and their order are the same.
A dump of `DSGB10_ROUTE_DUMP` of a 128 build has records of 62,472 bytes (`tools/route_rows.py` tells the three sizes apart).

Served: `DSGB10_WIDE=128` and `DSK_DOWN128=7` (form 2 of `k_moe_down_ra` past 96 rows: 7 warps a block; it says so at its
first launch, which `DSGB10_DOWN_NCH=1` never makes). Not tuned past 96 rows: `DSGB10_WIDE_PRICE` (the measured prices of the 112- and
128-row bodies) ships off, and no measurement has used it; the step-group table (`server/turns.h` `step_table`) reads the 96-row points at
limits of 112 and 128. The measured runs (code at 32 users +6.5 to +7.6 %) used exactly these settings. At the start the four ranks compare the build's
row limit, the limit in force, the price table, the gate's cost (`DSGB10_WIDE_COST`, `DSGB10_WIDE_SMIN`) and the batch trim
(`DSGB10_BATCH_TRIM`, `DSGB10_BATCH_TRIM_COST`) (a difference ends the start: a rank that chooses other rows would wait at the first step
where the choices part), and each rank checks that the widest sampler's 32 blocks of 1,024 threads fit at once **on an idle GPU**.

What can run beside a wide step's sampler (the residency check is an idle-GPU bound, so this is what makes it sufficient; read from the
code): the sampler is the last node of the step, on the model's stream `st`, after `forward()` has joined every side stream
(`model/model.cu`: `sa` and `sb`, three fork/join pairs each; `sc`, the L2 prefetch, joined at the end of `forward()`). A prompt's chunk
runs on `st` and its comm stream `p.cs`, and every `cs_after` has its `rs_join` into `st` before the chunk ends (`model/prefill.cu`).
The image encoder's and the store's all-gathers are on `st` (`model/vit_cmd.cu`, `model/state.cu`). The decode loops queue the next
step on the same `st`. The one stream not joined into `st` is the imager's `sg` (`model/state.cu`: quarter copies and their sums). It
runs no collective and waits for nothing, so it can delay a sampler block but never block it. The ring proxies are host threads.
`k_l2pf` (one warp, `kernels/l2pf.cu`) polls the ring's words only to stop early, and its budget ends it in any case. So nothing that
spin-waits on other work is resident when the sampler runs.

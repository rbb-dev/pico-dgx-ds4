# Changes in this repository

This repository builds on [pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) by Pico (Patrick Moorhead), from its
commit `7c123ad`, which builds on [dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu. Below is every change this repository
makes to it, as the code here has it. pico-dgx-ds4's own change list is [`CHANGES-pico.md`](CHANGES-pico.md).

The code is in `ds41f-4xgx10-switchless/`. How each change works is in [`docs/`](docs/README.md); the [README](README.md) is the
user's view.

**How the numbers were measured.** Four GB10 Sparks, tensor parallel over four, one ConnectX-7 port each on one 200G switch,
serving DeepSeek-V4.1-Flash-1017 with the settings of [`deploy/pico.env.example`](deploy/pico.env.example) (a 4,194,304-token
context) and the GPU clock limited to 2,200 MHz. Speeds of the served build come from a clean boot of all four Sparks, with seeded texts (`BENCH_SEED`), each test warmed once by itself and then measured as the median of 3 runs; TG on replies of 1-2K tokens, counting only the tokens generated while every user is generating. Any
other number is the change's own before and after, and the
entry says what it was compared with. Two boots of the same build differ by up to about 5 %, so a smaller difference is
reported as equal. Prompt Processing (PP) and Token Generation (TG) are in tokens a second (t/s).

Contents: [The memory store](#the-memory-store) · [Context to 4M](#context-to-4m) ·
[The conversation cache](#the-conversation-cache) · [Prompts](#prompts) · [Weights and kernels](#weights-and-kernels) ·
[Drafting](#drafting) · [Images and video](#images-and-video) · [The dashboard](#the-dashboard) ·
[Serving and operating](#serving-and-operating) · [Fixes](#fixes)

## The memory store

[`docs/store.md`](docs/store.md) explains the whole store.

**One memory store.** At start, all the memory the weights leave on a Spark, less what you keep for the host, becomes one store
of equal chunks, the same on all four Sparks. It holds every conversation's cache, its restart points and its image rows. A
conversation that moves between a running line and the store copies nothing, and a fork shares its base's chunks.
- Setting: `--pool-free-gib` (served: 6.3 GiB kept for the host on every Spark).
- Measured: the served store is 23.81 GiB on every Spark (8,768 chunks), 28.7 million cached positions. Against the same engine with fixed
  memory per line: TG equal, outputs bit-equal; a fork of a 40K-token conversation and its base hold 58 chunks, where two copies
  would hold about 98.

**A tenant's change lands under load.** A change of the Engram cache's size, a window or the prefill loan takes whole groups off the top of
the pool. The pool first makes room by its ordinary eviction, then copies what sits in the cut to free chunks below it and renames it in
the store's records: list entries, window bookmarks, end bookmarks, image rows and the lines' rows. Before anything moves, every name of
every chunk in the cut is matched against its count; a busy answer says which chunk, its holder and why. A change that has no room is not
asked for, and STATS says why it waits (`change_wait_ms`, `change_wait_why`, `moved_numbers_total`). `DSGB10_MOVE_CHECK=1`
sums every moved pair and stops a rank whose pair differs. Fault-build seams: `DSGB10_ALLOC_TOP=1`, `DSGB10_MOVE_FAULT=rank:R[,first:img]`,
CONFIG `test_loan_gate` (`DSGB10_LOAN_GATE` in the tests' settings).
- Measured on four Sparks: a conversation forked at a bookmark crosses to factor 32 in 0.48 s and its whole reply equals a cold read bit
  for bit; an Engram grow on a full pool with seven replies running moves 50 and then 291 chunks (17-18 of running requests), 0 differing
  on four ranks, and every reply ends normally.
- Tests: `model/tests/store_core_test.cpp` (rows H2a-H2j and H9), `tenant_test.cpp` (H3, H11), `chunks_test.cpp`, `img_rows_test.cpp`,
  `four_rank_test.cpp`, `server/tests/{reclaim,lend_pace,split_pace}_test.cpp`; on four Sparks `factor_test.py e|e2|e3`,
  `engram_lend_test.py move|window|landing`, `image_store_test.py move`, `prefill_loan_test.py top`, `fill_pool.py`.

**A tenant's change and a window's opening keep what requests in flight use.** Both commands run between decode runs, where every
running request is paused, and both name every request in flight as running, paused or not: the room they make never takes a piece of a
conversation a request in flight is using. When more requests are in flight than one command can name, nothing is sent: a tenant's change
is asked again at the next pass, and a window answers wait and is asked again within a second.
- Test: `reclaim_test` (a command that takes chunks names every request in flight, paused ones too; one that takes none names the running
  requests only) and `store_core_test` (a conversation on no line that a command names keeps its pieces through the room it makes; one it
  does not name gives them up).

**Held chunks by kind.** Every chunk the store holds is counted in one kind: on lines of requests in flight (a request in flight writes
past its saved end as it goes, so all its line's chunks are its own), on idle lines, stored with an image on the SSD, stored without one,
mapped ahead and not written (what a finished line holds past its saved end), in bookmarks, in image rows, and shared (named more than
once: by conversations, bookmarks or image rows). STATS carries the eight (`held_running` to `held_shared`), the CONTEXT CACHE tile's tip
names them, and rank 0's log says them once a minute when they changed and at the end of every busy answer (`held numbers by kind:
...`), with the same eight for the chunks at or above the lend zone. A ninth count, chunks nothing names (an open quarter number, or a
fault), is in the log line only, and only when it is above 0. A stored conversation with some pieces on the SSD and some chunks still
held counts in neither `in_memory` nor `on_disk`.
- Test: `store_core_test` (a store with a conversation of each kind, a line in flight mapped past its saved end among them: each count is
  exactly its own, the eight and the chunks nothing names add up to the pool's held chunks, the lend zone's counts; four wrong-rule
  controls), the STATS round trip and the dashboard's status JSON (`cargo test`), and on four Sparks `held_kinds_test.py` (a request in
  flight counts as running, and as idle after it ends; the eight add up to the pool's held chunks, less any chunk nothing names; the
  status and the log line agree).

**A standstill parks a request on the SSD and continues it.** When every request that holds memory waits to grow and nothing can be
freed, and the standstill has lasted 2 seconds, the waiting request whose conversation holds the most chunks is parked: its turn is
saved, its pieces are imaged, its end bookmark is taken, its line is let go and its conversation goes to the SSD (`serve: req N parked at
T tokens, R of them its reply: ...`, T its prompt and reply so far, R its reply); the others go on at once. It waits as parked (the dashboard's row says WAITING) and comes back, oldest first, when no
request on a line waited to grow in the last pass and the pool holds its whole need (`serve: req N goes on from the SSD at T tokens,
R of them its reply (parked S s)`, the same two counts). Nothing is ended: a single waiting request is never parked, and with no SSD tier nothing is parked and the requests
wait. STATS `park_total`, `park_return_total`.
- Measured: four conversations of about 355K tokens in a store too small for all of them to grow (60,000-token sampled second
  turns): 7 standstills, each parking one request on the SSD for 0.6 to 0.8 s; every reply whole and equal to its run alone bit for bit
  (ids and log-probabilities); no request ended.
- Test: `reclaim_test` (which request is parked; a single waiting request and no SSD tier park nothing; when a parked one may come
  back), `store_core_test` (a park on a full pool, with and without the imager: the conversation leaves the pool and comes back whole at
  its end; a park that cannot take its end bookmark and gave nothing up changes nothing), and on four Sparks
  `split_test.py --arm imager --event ext`.

**A line that lets its conversation go gives back what it never wrote.** A line maps chunks ahead of what a request has written (a
step's reach). While the line holds the conversation they stay; when the line lets it go, the chunks past the written end go back to
the pool at once (`state: session H lets go of its line: N numbers nothing was written to back in the pool`), and a line that takes the
conversation again grows from what was written.
- Measured: 35 conversations of 32,700 tokens on 32 lines: the three that let go gave back 4 chunks each; the conversations still on
  lines hold 4 each (128), the ones that let go none.
- Test: `store_core_test` (a released line gives back the unwritten chunks and grows them again; imaged and marked, a released
  conversation holds no chunk; a fork at a released conversation's bookmark; a base whose line a fork took), and on four Sparks
  `b1_release_test.py`.

**Store traces of a served start replay on any machine.** A start with a disk tier sets three things outside every store operation:
the allocator's lend zone, the groups of the tenants that are not the store's own, and the store's settings (split, imager, mark). A
trace now carries them (`zone=` and `ten=` on each digest line, `split= imager= mark=` on the header; older traces stay valid as they
are) and the replay applies them, and the test device reads a kept file's quarter and bookmark images. The committed traces were
recorded again on this engine: twelve traces and two kept indexes from a served start's settings.
- Test: `store_core_test` (the zone, the tenants and the settings each recorded and replayed, each with a control that a missing or
  changed value is caught at its own record; a second start over a kept file; the old traces stay equal; the set must hold a recording
  of the served settings and every entry kind).

**What the host keeps, checked at every start.** The engine counts every other user of memory at its cap (its own heap, the
front-end, the media worker, request frames, the server's token ids), sizes the store from what is left after
`--pool-free-gib`, and prints the account at every start. It refuses to start when the store could not hold one conversation of
the full window, and while serving it logs any Spark whose free memory falls under the setting.
- Settings: `--front-mib` (served: 840), `--media-mib` (512), `--frame-stage-mib` (400: a larger request is refused).
- Measured: the served build at ready keeps 10.1 GiB of host memory free on rank 0.

**Up to 64 conversations live at once.** A line (`--slots`) holds only a conversation's window state, 5.8 MiB a Spark, and points
at its chunks in the store, so every line can grow to the whole context. One step decodes 16 lines; the others take turns.
- Setting: `--slots` (served: 32; at most 64).
- Measured: 32 users together 328.5 t/s, 16 users 354.0 t/s.

**Cache gives way; a running request is never cut.** Everything no running request uses is cache, and it gives way in one order:
free chunks, then stored conversations least recently used first, then idle lines. A request reserves its prompt and a stretch
of output, not its whole window. A request that finds no memory waits; if every growing request is stuck for 2 s, the waiting one
whose conversation holds the most chunks is parked on the SSD and the others go on; it comes back when there is room.
- Setting: `--grow-ahead` (131,072 tokens of output a reservation covers).

**Tenants of the store.** The store lends whole groups of 178 MiB to the engine's other users of memory: the 2M and 4M windows,
the Engram row cache, the image encoder's work area and the buffers for 16,384-row prompt passes. A loan that fails on any Spark
is undone on all four and never stops the engine.

**The Engram row cache, sized while serving.** The cache lives in memory the store lends, so it never takes from what the host
keeps. The dashboard's ENGRAM CACHE SIZE changes it between runs.
- Settings: `--engram-cache-mib` (served: 2,032); live: 2,032, 4,096 or 6,912 MiB.
- Measured: a resize lands in 1.2 s on an idle engine; outputs bit-equal at every size; PP and TG within 1 %.

**The Engram row cache in the display memory.** A GB10 sets aside about 2 GiB for a display, unused on a Spark with no screen.
The cache's slots live there, so they cost the store almost nothing.
- Setting: `--engram-vram on` (served; refused when a screen is connected).
- Measured: PP and TG within 0.6 % from 24K to 4M tokens, outputs bit-equal; the served 2,032 MiB cache takes one 178 MiB group
  from the store.

**Token ids kept once, in the engine.** The engine keeps each conversation's token ids. The front-end sends only the new part of
a prompt and keeps a small table of where earlier prompts ended (no text and no ids); when the engine no longer has the
conversation, the front-end sends it whole once.
- Setting: front-end `--no-prefix` turns it off.
- Measured: the saved index of 97 conversations of 200K ids is 10 KB, where it was 77.6 MB; a four-turn conversation gives the
  same outputs with and without.

**A smaller front-end session table, with a cap.** The table keeps a token mark every 32 tokens, is capped by `--front-mib`,
and is saved off the request path.
- Measured: 8.7 bytes a token on the serving front-end, where it was 22.8.

**Host memory bounded.** The Engram token history is kept to the prompt in flight plus its last 4,096 ids, the engine's heap
arenas are capped and trimmed, and a front-end connection with more than 64 MiB queued is closed.
- Measured: PP and TG within 0.4 %, outputs bit-equal.

**The store's rules in one testable class.** All the store's rules live in `store_core`, which runs without a GPU. The engine can
record every store operation on the Sparks, and the recordings replay against the class anywhere; with `DSGB10_STORE_CHECK=1`
the four ranks compare a digest of the store after every command.
- Measured: 20 recordings from the four Sparks replay equal; PP and TG unchanged (an 8K prompt 968 against 981 ms).

**Memory readings without a pause.** The memory reading every 10 s rides the decode step instead of pausing it, and rank 0's
bookkeeping for each request runs once a step, after the next step is queued.
- Measured: the decoders' longest gap before a long prompt 0.30 s, where the reading's pause gave 0.41 s.

**The cap on kept token ids held at every request's end.** The engine keeps each conversation's token ids under a cap; it was
checked only when a conversation was stored, so ids kept growing between stores. Now every request's end enforces it, and the
conversations past it move their ids to files.
- Measured: 12 conversations, the cap moved 7 to files; peak 4.6 MiB of the 6.6 MiB cap; ids, restart and stats tests pass.
- Test: `ids_file_test`, `ids_keeper_test`, `stats_test`.

## Context to 4M

[`docs/engine.md`](docs/engine.md) and the README's [Context to 4M](README.md#context-to-4m).

**Contexts that grow to 4M on their own.** Each request runs in the smallest window that holds it: 1M, 2M or 4M tokens, with the
matching YaRN factor. A conversation that outgrows its window is read again once at the next size and goes on, with the same
output as a cold start, and a request is never refused for its length. The dashboard's ALLOW 4M CONTEXT switch turns growth past 1M
on or off.
- Settings: `--max-ctx` (served: 4,194,304), `--extend on|off` (on).
- Measured, the served build, one cold prompt and then 256 tokens of output:

| Prompt | Prompt Processing | TG after it |
|---|---|---|
| 1M tokens | 97.3 s (10,276 t/s) | 105.5 t/s |
| 2.05M tokens | 225.0 s (9,112 t/s) | 105.0 t/s |
| 4.15M tokens | 552.6 s (7,509 t/s) | 95.8 t/s |

  Under 1M, against a build with a 1M window only: outputs bit-equal, speed equal.

**Larger windows only when needed.** A start reserves only what the 1M window needs; the 2M and 4M windows are made from the
store when a request first needs them and given back when the store is short.
- Measured: a 4M start's store is as large as a 1M start's; a 1.57M-token request opened the 2M window in 0.43 s.

**Window sizes take turns.** A step runs one window size, so each run starts with the first waiting request of another size.
- Tested on a host model of the run loop (`turns_test`): a 1M request beside two 4M requests runs in 50 of 100 runs, where it
  ran in none.

## The conversation cache

The SSD tier and keeping conversations across a planned stop are pico-dgx-ds4's; these are this repository's changes to them.
[`docs/split.md`](docs/split.md) explains the whole cache.

**The SSD tier piece by piece.** Each piece of a conversation is written to the SSDs once, in the background and off every
request's path; eviction takes the last piece first, and a piece already on disk leaves memory without a write.
- Settings: `--disk-gib` (served: 512), `--keep-days` (30).
- Measured: a 60K-token conversation evicted and read back twice: 117 MiB came back in 25.2 and 26.0 ms, bit-equal; the second
  eviction wrote nothing.

**A quarter on each SSD, and the split cache.** Each Spark writes its own quarter of every piece to its own SSD. With the split
cache on, an idle conversation's written pieces are marked free where they lie, with no copy: if it returns before the memory is
taken it costs nothing, otherwise the four Sparks read their quarters and exchange them. Memory holds a conversation whole or
not at all.
- Setting: `--kv-split off|tiered|max` (served: tiered).
- Measured on a test build of the split cache: a conversation of 64 pieces came back from the four SSDs in 28.7 to 29.4 ms
  (about 0.46 ms a piece), resuming at its last position.

**Read-backs admitted on what they need.** A conversation coming back from the SSDs is admitted on the memory it actually lacks.
- Measured: requests that had waited without end under the old count are admitted; 20 read-backs in a row each equal a cold start.

**The SSD tier's size and expiry changed while serving.** From the dashboard; a smaller size gives the disk space back at once.
- Measured: grown from 512 to 768 GiB while serving.

**Crash checkpoints.** While the engine is idle it saves the idle conversations as a planned stop does, so a crash comes back to
the last checkpoint; the front-end saves its session table the same way.
- Setting: `--ssd-flush-s` (30: the least time between two checkpoints).
- Measured: after rank 0 was killed and restarted, every conversation idle at the last checkpoint gave bit-equal outputs.

**Kept conversations in the served settings.** pico-dgx-ds4's keeping of conversations across a planned stop is switched on.
- Setting: `KEEP_GIB` (served: 64).
- Measured: the next turn of a 64K-token conversation after a planned restart: first token after 0.23 s, where the same prompt
  cold took 6.55 s. A new engine binary cannot read the kept conversations, so an upgrade starts them cold.

**Kept conversations know the image encoder.** The id a planned stop writes with its kept conversations, and a start checks before
it reuses them, also holds the image encoder's set (the vision weights' digest, the same on the four Sparks): a start with other
vision weights, or with none where there were some, starts the kept conversations cold, as their image rows came from the other
encoder.
- Test: `kept_id_test` (host: another set, or none, gives another id; built with `-DPICO_OLD_RULES` it fails).

**A request sent again gets its first reply, bit for bit.** When a prompt the engine holds comes again (a retry, a regenerate),
the positions after its restart point run as one decode step when there are at most `--small-rows` of them; the step adds
in another order than the prefill, so the state is not the cold one and a near-tie can change the reply. With the switch they
take the prefill path. Based on pico-dgx-ds4's a40eeb8 by Pico.
- Setting: `DSGB10_REUSE_EXACT=1` (served: on; `DSGB10_REUSE_EXACT=0` turns it off).
- Measured: a re-sent prompt's first reply bit-equal to the first send's (without the switch 32 of 32 log probabilities differed,
  with it 0); its first token 10 to 20 ms later (median at 2K tokens 51 against 72 ms, 8K 47 against 57 ms, 32K 56 against 73 ms);
  first sends unchanged.

**A new conversation that begins like an earlier one starts where they part.** Restart points are thinned with the distance from
a conversation's end, so a long conversation has none near its beginning. A conversation that began as a fork of another keeps a
restart point where the two part, so a new one with the same beginning (a sub-agent: the same system prompt and tools) restarts
there instead of reading that beginning again; of the conversations that share as much, the front end names one that parted
there, then the one used last.
[`docs/engine.md`](docs/engine.md)
- Measured: a 40,000-token prompt with 13,500 tokens in common with an earlier one, beside 4 decoding users: first token after 2.6 s
  instead of 9.3. What is left to read is then under `--interleave-whole-rows` and is read whole: the decoding users' longest wait is
  2.4 s instead of 0.6.
- Test: `win_snaps_test` (host; built with `-DPICO_OLD_RULES` it fails), `fork_point_test.py` (four Sparks), the front end's session tests.

## Prompts

**Interleaved prefill.** A long prompt is processed in pieces between the decoding users' steps, so they keep receiving tokens;
a short prompt that arrives meanwhile starts beside it and goes first. All of it changes live on the dashboard.
[`docs/interleave.md`](docs/interleave.md)
- Settings: `--interleave-gap-ms` (600: the longest a decoding user waits), `--interleave-share` (40), `--no-interleave`.
- Measured with synthetic token ids through rank 0's socket: one user decoding beside a cold 200K-token prompt keeps 79.3 t/s with a longest silence of 0.60 s; without it the
  user stops for 20.2 s. In the served build, beside 4 decoding users the longest silence was 0.6 s.

**Long prompts processed 16,384 rows at a pass.** A second set of prefill buffers for 16,384-row passes is made from store memory
that is free, never by moving a conversation, and is the first thing given back when the store runs short; without it the
engine processes 8,192 rows a pass.
- Setting: `--prefill-rows-max` (served: 16,384; 0 off).
- Measured against the same build without it, a clean boot each. Prompt Processing of a single cold prompt is 9 to 10 % faster
  from 28K to 1M tokens, 8.6 % at 2.05M and 7.2 % at 4.15M:

| | Without | With |
|---|---|---|
| 1M-token prompt | 106.9 s (9,357 t/s) | 97.3 s (10,276 t/s) |
| 2.05M-token prompt | 244.3 s (8,391 t/s) | 225.0 s (9,112 t/s) |
| 4.15M-token prompt | 592.5 s (7,005 t/s) | 552.6 s (7,509 t/s) |
| A prompt of about 785K tokens beside 4 decoding users, first token | 151.1 s | 139.9 s |
| A prompt of about 170K tokens beside 4 decoding users, first token | 51.0 s | 53.7 s |

  TG at 1, 16 and 32 users equal; after the 4.15M prompt 95.8 against 103.6 t/s (one run each). Outputs bit-equal.

**pico-dgx-ds4's balanced reduce-scatter and prefill tuning, switched on.** `DSGB10_RING_RSBAL=1` spreads the prompt exchange's reduce-scatter
evenly over the network card's two PCIe functions (its two rails); `DSGB10_PF_TUNE=hc,small,down` picks the prefill kernels' shapes by row count. Both are pico-dgx-ds4's code
(pico-dgx-ds4 `f2bafa4` and `a40eeb8`), each in its own commit authored by Pico; this repository switches them on.
[`docs/ring.md`](docs/ring.md)
- Measured, one setting at a time on the same build: the tuning, 16 users 4.0 % faster (334.0 to 347.2 t/s); the balanced
  reduce-scatter, equal at 16 users, and a long prompt 2.3 % shorter on the engine's own clock (not a clean boot). Outputs
  bit-equal.

**A long prompt's attention split by tokens.** In a Prompt Processing pass of 1,024 tokens or more, on the encoder's 20 layers, each
Spark computes the attention of its own quarter of the tokens with all 64 heads, instead of every token with its own 16 heads, so
the heads' outputs stay on their Spark. Each Spark holds the four quarters of those layers' `wq_b` and `wo_a`: 1,081 MiB more than its
own, which Token Generation reads there too. With `--pool-free-gib` (as served) the store is smaller by that. The design and the setting's name are bonellisystems'
(DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark, commit dcf7804); the implementation is this repository's.
- Setting: `DSGB10_PF_DP=1` (served; `0` turns it off), `DSGB10_PF_DP_ROWS` (1,024: the fewest tokens a pass needs to be split).
- Measured from a clean boot against the release before: a cold prompt of 119K tokens 11.0 to 10.4 s (10,893 to 11,461 t/s), of 464K
  tokens 43.0 to 40.9 s (10,788 to 11,346). TG at 4 and 8 users equal. Outputs bit-equal (21 prompts of 20 to 150,001 tokens). The
  store is 24.2 GiB a Spark against 25.2 in the same test.
- Test: `row_attn_rule_test` (host), `row_attn_test` (one GPU), `row_attn_bits.py` (four Sparks).

**A clock for the prompt passes' waits.** `DSGB10_PF_STALL=1` times how long each prompt pass waits at its two joins with the
exchange stream (after the attention's all-to-all and after the MoE's last column group) on layers 0 to 19, and rank 0 prints one
line after each request. Off by default; when off no timing event is made. [`docs/ring.md`](docs/ring.md)

**A long prompt's pieces sized by the decoders' measured step.** The step that sizes a piece beside decoding sessions is the last run's
measured step, carried to the number of decoders along the medians measured at 2 to 32 users (`turns::decoders_step_ms`), in place of a
line through two points that said 264 ms at 16 decoders where 143 is measured. [`docs/interleave.md`](docs/interleave.md)
- Measured: a prompt of about 170K tokens beside 16 decoders (seeded, warmed once, three runs): first token 94.2 to 85.9 s (-8.8 %), the decoders meanwhile
  +4.9 %, their longest silence while answering 0.54 to 0.57 s; the long prompt's reply bit-identical.
- Test: `interleave_test` (5 rows that fail on the older rule).

**A lone prompt beside decoders is read within the gap; prompts arriving together are read whole.** A text prompt of up to
`--interleave-whole-rows` (32,768) rows was read whole even beside decoding sessions: about 3 s of silence for them. Now, beside
decoding sessions, a prompt whose whole read would not fit `--interleave-gap-ms` is a brief reader: at least two pieces, each within
the gap, ahead of any long prompt not yet begun. Prompts arriving together (another request waiting to be admitted, or a brief reader
not yet begun) are still read whole, so their users decode together in wide steps. [`docs/interleave.md`](docs/interleave.md)
- Measured: a remainder of about 27K rows beside 4 sessions: the sessions' longest wait 0.66 s instead of 2.43 s (0.49 s beside 8),
  the prompt's own first token 4.29 s instead of 2.56 s (5.38 s beside 8). Without the burst rule 32 texts sent at once never passed
  39 rows a step; with it they reach 128. Replies equal to the build before (1,344 + 2,600 positions).
- Test: `interleave_test` (its burst cases fail without the rule), `brief_queue_test`, `fork_point_test`, `prefix_test`.

**A prompt goes to the Sparks from where their copy of the conversation stops.** With copy drafting on, every Spark keeps each
line's token history on its GPU, yet every request sent its whole prompt to every Spark from position 0 (12.6 ms a request at 1M
tokens, 51.3 ms at 4M, measured on an earlier build). With `DSGB10_COPY_DELTA=1` rank 0 sends the prompt from the first position the
Sparks may not hold, and each Spark rebuilds its copy table from its own history with the kernels a whole prompt runs, so the
history, its length and its table come out bit for bit as the whole prompt's. Rank 0 keeps a record of what each line holds and
every rank keeps the same record from the same commands; before the tokens go, every rank confirms its record agrees, and if one
does not, the whole prompt goes on every rank. The rule (from the first position not held, at most q - 3; the whole prompt for a
line that held another conversation), the check on every rank and the setting's name are from pico-dgx-ds4's `0580fe6` by Pico; its
host matcher over each rank's whole history and its stop on a mismatch are not taken.
- Setting: `DSGB10_COPY_DELTA=1` (not served; only rank 0 reads it); `=2` runs the same path and compares, on every rank, the
  history, its length and its table with the whole prompt's, one `pmirror-audit` line a rank for each request that sends a tail.
- Measured: replies bit-equal at 0, 1 and 2 (128K and 1M tokens, turns, regenerate, edit, forks); the audit equal on every rank.
- Test: `pmirror_test` (fails built with `-DPICO_OLD_PMIRROR` or `-DPICO_PMIRROR_NAIVE`), `pmaudit_test`, `copy_match_test`,
  `pmirror_ab.py`, `pmirror_ab_log_test.py`.

## Weights and kernels

**Weights loaded into place.** Each Spark loads its own quarter of the gathered weights straight into its slot of the whole
buffer, so the separate copies are gone.
- Measured: 0.75 GiB more store on every Spark; outputs bit-equal.

**The embedding cut four ways.** Each Spark keeps a quarter of the embedding table, by vocabulary. The rank files are version 3:
cut them again with `dsw_convert`.
- Measured: 0.98 GiB more free memory on every Spark; outputs equal.

**Rotary tables computed, not stored.** Each rotation is computed from its position and factor, so the table and its copies are
gone, and the 2M and 4M windows need no tables of their own (0.5 and 1 GiB a Spark).
- Measured: 0.25 GiB a Spark not taken; the computed values equal the table's bit for bit.

**The decode index scan split four ways.** Each Spark scans a quarter of a conversation's index keys and the results are merged.
- Setting: `--pscan off|ext|all` (served: all).
- Measured (rank 0's step time at 1M tokens): 3 % shorter at 2 rows a step (22.94 to 22.26 ms), equal at 6 rows and under 64K;
  the picks equal the whole scan's in 72 of 72 cases.

**Prefill MoE up kernel with a mover warp.** One warp moves the data and four compute. [`docs/kernel-trims.md`](docs/kernel-trims.md)
- Measured: the kernel 7.2 % shorter at 8,192 rows; bit-identical.

**Prefill MoE down kernel with a mover warp.** The same for the down kernel. It is not used in the served settings, where pico-dgx-ds4's
tuning picks pico-dgx-ds4's column-group down kernel, which measured better.
- Measured, without that tuning: the kernel 16 % shorter at 8,192 rows, Prompt Processing 0.7 % faster; bit-identical.

**Smaller loops in the prefill MoE kernels.** The down kernels expand the weights first, and the 4-bit expand reads its half of a
word directly.
- Measured: the routed down kernel 1.2 % shorter; bit-identical.

**Decode attention prefetch.** The next block's keys are fetched while the current block is scored.
- Measured: decode attention 10 to 27 % shorter on one Spark; bit-identical.

**Decode matrix-vector kernels fetch earlier.** The kernels right after an exchange (`wq_a` with `wkv`, and the router's) request
their second batch of weights while the exchange is still running.
- Measured: a decode step at one user 0.7 to 0.9 % shorter; outputs bit-equal.

**The certified head for sampled requests.** pico-dgx-ds4's certified LM head (it reads a coarse copy of the head and computes the exact
one only where the winner is in doubt) also serves requests sampled at temperature up to 1 with no top-k, top-p or log
probabilities. With the served default top_p of 1.0 (and top_p 1.0 whenever thinking is off), a request uses it unless it sets a
top_p below 1 with thinking on.
- Measured: a decode step at one user 0.7 % shorter; checked against the full head on 43,041 rows, 0 differences.

**Wide steps: the shared expert beside the router, a lighter all-reduce, the head on rows normalised once.** Three switches for
steps of 17 to 96 rows, each on by default, each giving the same bits as without it. `DSGB10_WIDE_SH=1` runs the shared expert on
the side stream while the gate, the router and the routed experts' first half run. `DSGB10_WIDE_AR=1` makes the attention's and
the FFN's all-reduce a reduce-scatter and an all-gather (each Spark sums one quarter) in place of every Spark receiving the other
three partials whole; `2` also rounds the FFN's reduced quarter to bf16 before the all-gather, so it carries 2 bytes an element in
place of 4. `DSGB10_HEADG=2` normalises the rows once for the wide head in place of in every CTA of the head kernel. Based on
pico-dgx-ds4's a40eeb8 / f2bafa4 by Pico. [`docs/batching.md`](docs/batching.md#wide-steps-three-switches)
- Setting: `DSGB10_WIDE_SH=1`, `DSGB10_WIDE_AR=1|2`, `DSGB10_HEADG=2` (on every Spark; the defaults; `DSGB10_WIDE_SH=0`, `DSGB10_WIDE_AR=0`
  and `DSGB10_HEADG=1` are the steps without them).
- Measured: 16 users 6.0 % faster, 16 users on three shared prompts 7.1 %, 32 users 4.9 %; 2 to 5 users unchanged (within 0.3 %);
  each switch and all three bit-equal to none (the samples hashes at 18, 32 and 64 rows).

**Exact shared steps: each row of a step of 9 to 96 rows computes what it computes alone.** A step shared by several requests
sums a row's values in another order than a step of 1 to 8 rows does, so a greedy or seeded request beside others got other bits
than it gets alone. `DSGB10_NORM_EXACT=1` makes the RMSNorm launches add a row's squares in the fused kernels' order.
`DSGB10_WIDE_EXACT=95` runs the projections, the gate, the MoE and the Engram's GEMV of a step of 17 to 96 rows through row-group
kernels: each weight is read once, and each row's outputs are those of a call of at most 16 rows. `DSGB10_WIDE_EXACT_MT=2` sets
wo_b's tile. With `DSGB10_OEA` set, a step of one session's rows is then never re-routed. The engine's defaults are the behaviour
without them; the served settings turn them on (Exact shared steps served, below). Based on pico-dgx-ds4's `0580fe6` by Pico (its kernels and tests; the copy drafting of that commit is not taken).
[`docs/batching.md`](docs/batching.md#exact-shared-steps)
- Setting: `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2` (served: on; `0` turns each off; on every Spark; a value outside its range stops the start).
- Measured: in the teacher-forced tool every shape of 12 to 64 rows gives each session its hash alone; through the service a request
  beside others gave its tokens alone (200 of 200) and its log probabilities (0 of 200 different), the abliteration included. With
  the draft gate's cost fits of the plain bodies: 16 users 8.5 % slower, 32 users 7.3 %, 2 to 5 users 1.0 to 1.7 % (the exact set
  alone; the entries below bring it to the plain body's speed).

**Exact shared steps: the shared expert beside the router.** With `DSGB10_WIDE_EXACT` bits 8 and 64, the shared expert's work of a
step of 17 to 96 rows ran inside the routed up kernel, after the gate and the router. `DSGB10_WIDE_EXACT_SH=1` launches it by
itself on the side stream from `ffn_norm` on, as `DSGB10_WIDE_SH` does for the plain body, and joins it before the down kernel;
the up kernel then runs the routed experts only. The same kernel code on the same slots, so every output has the same bits. It
changes nothing when `DSGB10_WIDE_EXACT` is off. [`docs/batching.md`](docs/batching.md#exact-shared-steps)
- Setting: `DSGB10_WIDE_EXACT_SH=1` (served: 1; unset: follows `DSGB10_WIDE_SH`; `0` is the step without it; a value outside 0 and 1 stops the start).
- Measured on four GB10 under the served settings with the exact set: a 64-row step 156.73 to 153.97 ms (the engine's own step log);
  16 sessions alone and together, three repeats, every log-probability equal. For scale, the plain body's side stream, turned off,
  costs a 64-row step 2.2 ms (150.87 against 148.7 ms).

**Exact shared steps: the FP8 GEMVs on an MMA-ready tile.** With `DSGB10_WIDE_EXACT` bit 64, the four exact wide FP8 GEMVs (wq_a +
wkv, wq_b, wo_b, the Engram's) split K across warps and added the slices through shared memory. `DSGB10_WIDE_EXACT_RS=1` first
writes the step's activations once in the tensor cores' operand order, then one warp walks every slice of its 8 weight rows in
order: no reduction, the same sums in the same order, the same bits. The GEMV follows its tile kernel by PDL and reads the tile
with `ld.global.ca`: with `ld.global.nc` ptxas scheduled the first scale load above `griddepcontrol.wait`, and a request beside 15
others then got other bits now and then. `tools/sass_pdl_check.py` checks every kernel of a build for such a read.
[`docs/batching.md`](docs/batching.md#exact-shared-steps)
- Setting: `DSGB10_WIDE_EXACT_RS=1` (served: on; `0` turns it off, the default of the other modes; a value outside 0 and 1 stops the start).
- Measured with `DSGB10_WIDE_EXACT_SH=1` and the down kernel of the next entry: a 64-row step 149.38 ms without it, 147.94 with
  it; 16 sessions alone and together, three repeats, every log-probability equal. A correction to the entries above: their service
  check ran one request beside two others, which makes only steps of 3 to 8 rows; the 16-session check (16 texts alone and
  together, three repeats) is the one that sees the wide steps.

**Exact shared steps: the MoE's down projection streams its weights.** With `DSGB10_WIDE_EXACT` bits 8 and 64, the exact MoE's
down kernel (`k_moe_down_rg`) took 1,004 us a layer at 64 rows against the plain body's 854. `DSK_MOE_DOWN=1` runs
`k_moe_down_ra`: a tile's work in one warp (no fold, no block barrier) and a unit's weights brought into shared memory by bulk
asynchronous copies, a ring of three stages a warp, two blocks an SM; the same units, MMAs and sums in the same order, the same
bits. [`docs/batching.md`](docs/batching.md#exact-shared-steps)
- Setting: `DSK_MOE_DOWN=1` (served: on; `0` turns it off, the default of the other modes; any other value stops at its first use).
- Measured on four GB10 under the served settings, 16 users, with `DSGB10_WIDE_EXACT_SH=1` and `DSGB10_WIDE_EXACT_RS=1`: a 64-row
  step 147.94 ms against the plain body's 148.50 / 148.86 (the exact set alone: 156.73); every text equal alone and together,
  three repeats; 357 to 358 tok/s, the plain body 351 to 362. Exact shared steps now cost nothing (and with the up kernel's form 3,
  the next entry, a 64-row step takes 144.84 / 145.46 ms).

**Exact shared steps: the MoE's up kernel feeds its MMAs with fewer instructions.** `k_moe_up_rg` unpacked each 32-bit word of
e2m1 weights as two 16-bit halves, a mask and a shift first, and gave each MMA its scale byte by a shift and a mask: about 27
instructions around each MMA, and half of the kernel's stall samples sat on the first of them, waiting for the weights. It now
expands the word at once (`e2m1x8_split`, in common.cuh: two masked shifts and two byte permutes), hands the scale words to the
MMA whole with the byte selector (`mma_e4m3_e2m1_sel`, moved from prefill.cu to common.cuh), and reads a step's two activation
scale bytes as one 16-bit word. The operand registers are the same, so every output has the same bits.
- Setting: `DSK_MOE_UPF` (unset: 3; `0` to `2` are the steps before, kept for the tests; another value stops the start).
- Measured on four GB10 under the served settings, 16 users: 837 to 609 instructions a loop turn (ncu, the served variant at 64
  rows); alone the kernel takes the same time (it waits for its weights); in serving the 64-row step 147.94 to 144.84 and
  145.46 ms in two runs (two runs of the same code differ by 0.63 ms); every text equal alone and together (48 of 48).
- Test: `test_kernels upx` (the new expansion against the old on every 32-bit word, with a control that must differ) and
  `test_kernels rg` (each form against form 0 and against the 8-row calls, bit for bit; `TIME-U` lines).

**A request alone: the decode MoE kernels feed their MMAs with fewer instructions.** Every kernel in moe.cu that calls `mma4` or
`mma4h` (the decode path's `k_moe_up` and `k_moe_down` up to 8 rows, the 16-row ones) now expands each 32-bit word of e2m1 weights
at once with `e2m1x8_split` instead of as two 16-bit halves. `k_moe_down` also hands its scale words to the MMA whole with the byte
selector and reads a step's two activation scale bytes as one 16-bit word; in `k_moe_up` that form pushed two more pointers out of
the 512-thread block's 128 registers (spill stack 192 to 208 bytes), so `k_moe_up` keeps the shift and mask. The operand registers
are the same, so every output has the same bits.
- Measured on four GB10 under the served settings: at one row `k_moe_up` 4.56 M to 3.65 M instructions and `k_moe_down` 2.04 M to
  1.50 M (ncu), the down kernel 70.4 to 66.6 us alone; one user (chat and code, 55 requests), the step by rows in it: 1 row 19.230
  to 19.094 ms, 2 rows 21.871 to 21.804, 3 rows 24.731 to 24.641, 4 rows 27.511 to 27.409, 5 rows 30.022 to 30.034, 6 rows 33.286
  to 33.245 (about 0.07 ms a step, near what separates two runs).
- Test: `TK_ONEROW=1 test_kernels rg`: the single request's MoE timed (`TIME-1`) and its outputs at 1 to 8 rows hashed (`HASH-1`,
  raw and coded scales) with a control that must differ; `upx` and `rg` as before.

**Prompts: the prefill MoE kernels expand each weight word at once.** `k_moe_up_ws`, `k_moe_down_g`, `k_moe_up_p` and
`k_moe_down_p` expanded each 32-bit word of e2m1 weights as two halves (`e2m1x4_lo`, `e2m1x4_hi`: about ten instructions, twelve
with the mask and shift that split the word); they now use `e2m1x8_split` (six), the form the decode kernels use. The mover-warp
down kernel `k_moe_down_ws` (not served) keeps its own copy of the same expansion. The operand registers are the same, so every output has the same bits.
- Measured on four GB10 under the served settings: a cold prompt read 11,122 / 11,142 -> 11,178 / 11,164 tokens/s at 131,072
  tokens and 10,742 / 10,763 -> 10,795 / 10,788 at 524,288 (+0.35 %, two runs each, alternated); the greedy golden through the
  prefill path unchanged.
- Test: the split against both halves on every half-word (CPU), the golden; `mma_pad_probe` (kernels/tests) asks the e4m3 x e2m1
  MMA which padding bits of the e2m1 container it reads (on these GPUs bits 1:0 change the product, bits 7:6 do not) and holds
  the unpack forms' snippets for `cuobjdump -sass`.

**Long copy steps: a request alone verifies 31 or 63 copy drafts in one step.** When a reply repeats text the conversation already
holds, the tokens that followed there are the drafts. Our copy drafting offered at most 7 of them in a step of one session; with
`DSGB10_COPY_ROWS=32|64` the step graph of one session also holds exact bodies of 32 and 64 rows (the row-group kernels of the exact
shared steps, so a long step's rows compute what a step of at most 8 rows computes), and a unit's cursor walks the source while the
reply equals it: after `DSGB10_COPY_ENTER` matching tokens the step grows from 7 to 31 to 63 drafts, falls back to 7 at the first
draft that is not accepted, and waits longer before the next entry. The matcher stays the one on the device; nothing is sent from the
host. Based on pico-dgx-ds4's `0580fe6` by Pico (its row-group kernels and the copy tail of its graph; its host matcher, its second
step graph and the `prediction` field are not taken). [`docs/batching.md`](docs/batching.md#long-copy-steps)
- Setting: `DSGB10_COPY_ROWS=32|64`, `DSGB10_COPY_ENTER=N` (on every Spark; a value outside its range stops the start; 64 by default,
  `DSGB10_COPY_ROWS=8` turns long steps off).
- Measured: rewrites of 1K, 4K and 8K-token passages 47 %, 41 % and 37 % shorter, bit-equal to the run without it (4 of 4 at each
  length); one session's steps of 16, 32 and 64 rows give its 1-row samples hash, also at an odd context and with slot tables. Not
  measured: a long step accepted only in part, and the wait of a request that arrives during a long step.

**The router gate ends before the MoE starts in steps of 2 to 4 rows.** At 2-4 rows the MoE's first kernel is launched to
overlap the router gate's GEMV and shares its SMs while the gate streams its rows; a kernel that does nothing, launched between
the two without the overlap, lets the gate end first. No arithmetic changes. Based on pico-dgx-ds4's 1fcae63 by Pico.
- Setting: `DSGB10_GATE_SEP=1` (`MODE[,LO,HI]`, rows 2 to 4 by default; off unless set).
- Measured: one user 1.4 % faster, inside the spread of the measurement (4 to 5 %).

**A block of 7 drafts for a request alone.** The draft module is trained for 5 drafts a pass; with `DSGB10_DRAFT_MAX=7` the pass of
one session runs 7 block rows, so a step of text the drafter predicts well may verify up to 7 drafts (rows past the 5 it was trained
for keep the shipped head's confidence logit, scaled by `DSGB10_CF_TAIL=A,B`). With `DSGB10_DRAFT_DYN=L` the step graph holds two
draft passes and a step takes the long block only after a step that accepted at least L drafts; with copy rows on, the block also
waits while a copy cursor is live at the bonus, so copy rows 6 and 7 keep their place. The passes over several entries stay at 5
rows. Every draft is verified, so the replies are the model's own. Based on pico-dgx-ds4's a40eeb8 by Pico (the block rows of the
draft pass and the confidence tail; its batch-pass variable and its other levers are not taken); the cursor rule is ours.
- Setting: `DSGB10_DRAFT_MAX=6|7`, `DSGB10_DRAFT_DYN=L`, `DSGB10_CF_TAIL=A,B` (on every Spark; a `DSGB10_DRAFT_MAX` outside 5..7 or a malformed `DSGB10_CF_TAIL` stops the start; off unless set).
- Measured: greedy replies bit-equal with the block on; its speed could not be read apart from the long copy steps (the edit bench's
  runs gave different replies).

**The MoE all-reduce hides the next weight load at one row.** At a one-row step the MoE down kernel and the FFN's closing
all-reduce ask for the large-shared carveout and the all-reduce runs 64 threads, so the next GEMV's weight ring fills while the
all-reduce waits on its partners. It is the MoE half of the Experiment A in pico-dgx-ds4's docs/engine.md (by Pico), which left
this site alone as not measured (its −0.37 ms came from nsys charges, not a run); the attention site keeps its launches (there the
fill cost more than it hid). On because it is bit-equal and costs nothing at other row counts.
- Setting: `DSK_AMOE` (served: on; `DSK_AMOE=0` turns it off).
- Measured: a one-row step 17.300 to 17.243 ms (32k context, 60 steps, two runs each way: 0.3 %, both runs with it under both
  without; `DSK_PERSIST` and `DSK_PRE2` already hide most of that load); three-row steps unchanged; the same tokens.

**Weight loads hidden behind the collectives at 2 to 8 rows, and in the draft pass.** At a step of 2 to 8 rows, wq_b (with the
indexer's segment) runs on two MMA tiles a warp, so its first wave requests twice the bytes before it waits for the all-reduce
ahead of it. The draft pass, whose collectives had no prefetch window, prefetches the next weights into L2 behind them (one warp
on the L2 prefetch's side stream, at the pass's start and under each block's attention and MoE all-reduces; under the last block's, the head). Both change the launch configuration and the prefetch plan only, so every
output keeps its bits. Two further parts, the all-reduces' carveout at 2 to 8 rows and longer prefetch windows into the shared
expert, gained nothing beyond the controls' spread and are not in the code.
- Setting: `DSK_HIDE2` (served: 10; `DSK_HIDE2=0` turns both parts off; 2 and 8 are the parts; any other value stops the start).
- Measured on four Sparks under the served settings, one binary, the mask set per run: wq_b on two tiles, three alternations, step
  means at 1 / 2 / 3 / 4 / 6 rows 17.253 / 20.332 / 23.343 / 26.683 / 31.020 ms off against 17.253 / 20.202 / 23.290 / 26.652 /
  30.875 ms on (-0.13 ms at 2 rows, -0.15 at 6, none at 1); the draft pass's prefetch, three decode pairs, -0.08 ms a step at 2
  rows and -0.12 ms at 4 rows, 1, 3 and 6 rows unchanged (about -0.2 % of a decode step); tokens equal at every mask tried.
- Test: `test_kernels wqb2` (wq_b on two tiles equals one tile bit for bit at 2 to 8 rows, with a control), `l2pf_plan_test`
  (the prefetch plan's windows and the draft pass's sites; the setting's values).

**The exact down kernel in three forms.** `k_moe_down_ra`, the exact MoE's down projection, takes a unit's weights in three bulk
copies (`DSGB10_DOWN_NCH=3`), in one (`1`: the unit's 9 steps, 4,608 contiguous bytes, are one stage), or in three with the up kernel's
operand forms (`4`). The same units, rows, MMAs and sums: the same bits. [`docs/batching.md`](docs/batching.md#exact-shared-steps)
- Setting: `DSGB10_DOWN_NCH=3|1|4` (unset: 3; served: 4; any other value stops the start).
- Measured: the kernel test -13.8 % warm and -11.5 % cold; in serving the down kernel of a 64-row step takes 34.4 ms in place of 35.4
  (nsys captures of rank 0, 126 steps each), at the up kernel's byte rate; 246 of 246 replies identical.
- Test: `test_moedown`, the `rg` bit rows of `test_kernels` with a control that must differ.

**Steps of up to 128 rows.** Bodies of 112 and 128 rows, their prices, collectives and sampler; the engine's row tiers are 8, 16,
64, 96 and 128. `DSK_WIDE_ROWS` is 128 by default (`96` builds the 96-row limit). Past 96 rows the exact down kernel runs in 7 warps a
block (`DSK_DOWN128=7`), which says so at its first launch. Two checks: every wide sampler instance must fit at once on an idle GPU
or the start stops; the four ranks compare the build's row limit and the wide settings in force and refuse to start if they differ.
[`docs/batching.md`](docs/batching.md#steps-of-up-to-128-rows)
- Setting: `DSK_WIDE_ROWS=128|96` (build), `DSGB10_WIDE=128` and `DSK_DOWN128=7` (served).
- Measured: gate B bits at 97-128 rows, 1,934 rows ok; the 7-warp down kernel equal to the 8-row calls in 144 of 144 cases and 25 %
  faster at 112 / 128 rows; collectives at 17-128 rows, 1,332 checks; 32 texts alone = together in 3 repeats with 133 steps of 97-128
  rows. Against 96-row steps: code at 32 users +6.3 to +7.6 % (tokens a wall millisecond), 24 users +0.6 to +1.5 %, chat within
  0.5 %. The limit costs 128 more chunks (0.35 GiB, 0.5M positions) of each Spark's store.
- Test: `test_kernels` at 97-128 rows (including the residency fit), `coll_tests`, `exact_rule_test` (the ranks' agreement),
  `wide_res_check.py`, `batch_matrix` at 17 / 24 / 32 texts.

**The experts' down kernel of 9-16-row steps with one warp a tile.** `k_moe_down_t16` gives each tile to one warp, with no
shared-memory fold and no block barrier. `DSGB10_NARROW_MOE=9` (not a default) instead sends a 9-16-row step through the router
and the wide experts' kernels, the same bits; it bypasses this kernel and saves less, and the two do not stack.
- Setting: `DSK_DOWN16=1` (served).
- Measured: the same bits (48 of 48 kernel cases, replies equal); steps of 9-16 rows -1.16 and -1.01 ms in two runs against the
  kernel before (`DSGB10_NARROW_MOE=9`: -0.58 and -0.60 ms).
- Test: `test_kernels` nmoe (the served form must fit: 224 registers, 2 blocks an SM), `served_test`.

**Steps of up to 96 rows.** The exact kernels have bodies of 80 and 96 rows beside those of 64 and fewer; the engine's row tiers are
8, 16, 64 and 96 (the sampler and the mix all-reduce have a 96-row instance, the 64-row one is kept). `DSK_WIDE_ROWS` (96 by default;
`64` builds the older limit) sets the build's limit and `DSGB10_WIDE` the step's, up to it. [`docs/batching.md`](docs/batching.md#steps-of-up-to-96-rows)
- Setting: `DSK_WIDE_ROWS=96|64` (build), `DSGB10_WIDE=96` (served; a value above the build's limit is clamped and the start says so).
- Measured: the kernel gate 0.38 ms a row, 1,868 bit rows ok; a step's body 139.5 / 165.1 / 185.8 ms at 64 / 80 / 96 rows; 16 / 32 users
  377.3 / 443.7 against 371.4 / 378.1 tok/s with steps of 64 rows (+1.6 / +17.4 %); the limit costs 64 pool chunks (0.17 GiB) a rank.
  Replies identical (216 of 216), every text equal at 17, 21, 24 and 32 sessions.
- Test: `test_kernels rg` and `headrg` at 65, 80, 81 and 96 rows, `spec_batch_test`, `wide_test.sh`.

**The experts' up kernel takes its tasks from a queue in steps of 2 to 16 rows.** The up kernel's 48 blocks took fixed shares of the
tasks. When the FFN's small mix exchange took an SM before the up kernel had all 48, one block started only when another ended and
then did its share alone, and the experts ended up to 170 µs late (on one Spark, in 15 to 42 % of the layers at 9 to 16 rows). Now
past the first wave a block takes the next task when it is free, so a late block finds little left. [`docs/engine.md`](docs/engine.md#the-step)
- Setting: `DSGB10_MOE_QUEUE=0` turns it off (a test control); on by default.
- Measured: the kernel alone with one SM held for its length (16 rows), fixed shares 149 µs longer, the queue 3 to 5 µs. On four
  Sparks with the same greedy texts at 1, 2, 4 and 8 users: 0.35 to 1.28 ms less a step at every row count from 9 to 16 rows, 0.46 ms
  less on average at 2 to 16 rows; Token Generation 115.0 / 150.0 / 206.2 / 276.5 to 115.5 / 151.3 / 209.0 / 277.1 t/s. Outputs
  bit-identical.
- Test: `test_kernels nmoe` (the queue against fixed shares on the engine's kernels at 2 to 16 rows, also in a replayed graph, with a
  control that must differ); `TK_NARROW=1` times it beside a held SM.

**The FFN's mixes are posted by `hc_project` and finished behind it.** In steps of 1 to 16 rows `hc_project`'s last block sums this
Spark's part of the mixes and posts it with no wait, and a one-block kernel behind it on the side stream waits for the other Sparks'
and works the mixes out; the FFN's all-reduce is unchanged. Before, the one-block exchange posted only once it had an SM, which on a
Spark whose experts' up kernel held them all came only when an up block ended, while the other Sparks' exchange blocks held an SM
their own up kernel wanted for that whole time. The finishing kernel still waits on its SM, but only for the spread of the four Sparks'
`hc_project` ends (typically 20 to 30 µs); with the queue above, a block whose SM it holds costs little. [`docs/engine.md`](docs/engine.md#the-step)
- Setting: `DSGB10_MIX_SPLIT=0` turns it off (a test control; every Spark must have the same value, and the start checks it).
- Measured on four Sparks: the pair alone within 0.5 µs of the old exchange; with the queue above and the same greedy texts at 1, 2, 4
  and 8 users, steps 0.07 ms longer on average at 1 to 16 rows (by step size -0.25 to +0.45 ms); Token Generation 115.3 / 151.0 /
  208.7 / 276.9 t/s.
  Outputs bit-identical.
- Test: `coll_tests posted` (the posted pair against the old one, bit for bit, at 1 to 16 rows, on one Spark and on four, with a
  control that must differ).

**Skipping the L2 prefetch in steps of chosen sizes, to measure it.** `DSGB10_L2PF_SKIP=LO-HI[:WINDOWS]` turns the L2 weight
prefetch off in steps of LO to HI rows, in the listed windows (1 the FFN's all-reduce, 2 the attention's all-gather, 3 the
attention, 4 its all-reduce; none listed: all four). A prefetch writes nothing the model reads, so the output keeps its bits. The
idea of no prefetch in steps of more than 16 rows is bonellisystems' ([DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark),
commit `8fdcb2b`); here it is a control over any range, and no skip is served.
- Setting: `DSGB10_L2PF_SKIP` (unset: the prefetch runs in every step, as served; a value that does not parse stops the start).
- Test: `l2pf_skip_test` (the parser).

## Drafting

Every drafted token is checked by the model before it counts, so the output is the model's own. [`docs/batching.md`](docs/batching.md)

**Copy drafting.** When a conversation's last 8 tokens appeared earlier in it, the tokens that followed are offered as extra drafts.
Agents editing code repeat much of what they read, so these drafts are often right.
- Setting: `DSGB10_COPY=1` (served: on).
- Measured on an earlier build with a table fitted from real traffic, on rank 0's own clock: agent edit sessions 3.6 % faster
  (inside the spread), one user and 16 users unchanged; outputs bit-equal.

**Copy drafting that learns from the traffic.** How many copied drafts a step checks is learned from which ones were accepted,
for each match length and for each conversation, the same on every Spark.
- Setting: on with copy drafting (`DSGB10_COPY_ADAPT=0` turns it off).
- Measured: equal to the built-in table alone on every bench (within 1.5 %), with no table to fit.

**Drafting for several users.** In steps shared by several users, pico-dgx-ds4's confidence network estimates each draft's chance, and
drafts are kept in order of expected accepted tokens per millisecond of step time.
- Settings: `DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1` (served: on).
- Measured: 2 to 5 users at temperature 1.0, on average 0.8 % faster (inside the spread), from 5.3 % slower to 9.6 % faster.

**Drafts chosen with the request's noise.** A sampled request without a client seed draws through the Gumbel-max sampler, which
gives the same distribution as before, and the drafter's Markov chain picks each draft with the noise of the position that will
verify it, so a draft is accepted whenever the sampler would pick that token. Greedy requests and requests with a seed are
untouched. The settings are checked to be one set on the four Sparks at the start.
- Settings: `DSGB10_GSAMPLE=1`, `DSGB10_GCOUPLE=0.8` (off unless set; the certified head keeps serving a flagged request that samples
  with the temperature alone).
- Measured: sampled at temperature 1.0 and top_p 0.95 with the same seeded requests in both runs (`DSGB10_GSAMPLE=2`), the coupling
  against none: one user 80.0 against 80.9 tok/s, 16 users within 0.5 %, drafts accepted per verify step 2.19 against 2.20 (no
  speed difference). The Gumbel-max draws equal their replay on 8,360 of 8,360 rows.

**Deeper drafts for one user and the measured prices.** `DSGB10_DRAFT_MAX=7` lets a request that decodes alone check up to 7 drafts of the
draft heads, `DSGB10_DRAFT_DYN=4` runs the long block only after a step that accepted at least 4; `DSGB10_DRAFT1=4` drafts a step of 4 or
more sessions in one pass; the one-user gate's prices (`--spec-cost`) are the measured step's, 16.06, 2.77 and 2.73 ms.
[`docs/batching.md`](docs/batching.md#the-measured-settings)
- Setting: `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=4`, `DSGB10_DRAFT1=4`, `--spec-cost 16.06,2.77,2.73` (all served).
- Measured (seeded, warm): code at one user +3.7 %, chat equal; `DSGB10_DRAFT1=4` +1.8 % at 4 and 5 users; the one-user prices code -0.47 %
  decode time, chat +0.06 % (the instrument's null 0.15 %); replies identical (54 of 54).
- Test: `served_test`.

## Images and video

[`docs/vision.md`](docs/vision.md) explains the whole change, with the path of an image and a clip; [`docs/media.md`](docs/media.md)
the media worker.

**The image encoder inside the engine, split four ways.** Each Spark holds a quarter of the vision tower's weights and runs its share of every image over the ring, in units
that fit between the decoding users' steps.
- Setting: `--vision-weights` (each Spark's quarter, made by `dsw_convert --vision`).
- Measured through the API with 8 users decoding (medians of five), against pico-dgx-ds4's separate encoder (two builds:
  [`docs/vision.md`](docs/vision.md#measured) says which):

| | Separate encoder | Inside the engine |
|---|---|---|
| One image, first token | 0.737 s | 0.443 s |
| 32 video frames, first token | 12.56 s | 10.20 s |
| Users' longest pause during the 32 frames | 2.01 s | 0.58 s |
| Users' longest pause during one image | 0.33 s | 0.51 s |

  Every image's rows equal the unsplit encoder's, byte for byte.

**The separate encoder no longer started.** With the engine encoding, rank 0 runs no encoder container (`--vision container`
still selects it).
- Result: rank 0's memory counted outside the store is the media worker's 512 MiB cap instead of the container's 1,260 MiB cap.

**Pixels in the request, read by a media worker.** A small worker with no model and no GPU (Pillow, numpy and PyAV) fetches and
decodes images and clips; the front-end sends their pixels to the engine, which checks them before it keeps anything.
- Settings: front-end `--media-addr` (served: 127.0.0.1:18951); engine `--media-mib` (512).
- Measured: the worker's pixels equal the checkpoint's reference bit for bit on 11 images in 4 formats.

**Image rows in the store.** A request's image rows live in store chunks on every Spark from its first pass until it ends, so a
resumed request encodes nothing again.
- Measured: first token equal (+0.5 %); a cancel or a client that leaves gives every chunk back.

**Smaller loading of the vision weights.** The loader sizes its staging to its reads.
- Measured: loading the vision weights costs the store 104 chunks, where it cost 292.

**Image conversations reuse their cache.** Images are keyed by content and place, so a later turn processes only its new tokens.
- Measured (with the separate encoder): the second turn of an image conversation answered in 0.25 s, the first in 1.40 s.

## The dashboard

`/dashboard` on the front-end. [`docs/dashboard.md`](docs/dashboard.md)

**A live status page.** The decode and prefill rates; ten tiles (first token, tokens generated, context cache, max context, conversations, shared
prefixes, Engram cache, lent memory, SSD cache, cache hits); decode, prefill and cache charts; one row a request with its phase
and progress; one row a Spark with memory, temperatures, GPU, SSD wear, both links and fans; and the settings that change live.
- Measured with the first version of the page on an earlier build: one user 79.3 t/s with it open, 79.8 with it closed.

**Sign-in.** Every data route needs the front-end's API key; the page asks once and keeps it until SIGN OUT. Settings changes
must be JSON, so another site's form cannot change them.

**COOLING AND CLOCK.** One fan profile for all four Sparks, and each Spark's GPU clock limit at 2,400, 2,200, 2,000 or 1,800 MHz,
never unlocked. Needs the external tool `dgx-fan-fleet` (`--fan-tool`).

**Two looks.** LIGHT, paper and ink (the default: serif headings and large figures, monospace for the rest, thin rules, colour only where it means
something), and DARK, the earlier board; the switch sits beside SIGN OUT and the browser keeps the choice. LIGHT's fonts (Newsreader, by The Newsreader Project Authors,
and IBM Plex Mono, by IBM Corp.; SIL Open Font License 1.1) are served by dsfront itself, so the page asks no other site for anything. The switch past
1M sits in the header beside SPEED PROFILE.

**Counts keep their width.** A count of things (tokens generated, Engram rows looked up, conversations saved to the SSD) shows
0 to 99 as it is, then two decimals with K, M, B or T in thousands, never three digits before the point (100 is 0.10 K), so a
tile does not grow as its count does; token positions keep their binary K and M (4M is 4,194,304 tokens). The Engram rows were
shown in binary M before, 4.9 % below the count.

**A degraded PCIe link on a network rail flashes red.** Each Spark's sampler reads the PCIe link of both network rails (lanes and speed, now
and at most). When a link comes up with fewer lanes or a lower speed than it supports, a red banner flashes under the header
naming the Spark and the rail, and that rail's cell in NODE HEALTH flashes. Such a link slows generation without any error: one
rail at x1 instead of x4 sent over a million pause frames and cost 16 users about 8 % of TG (387 against 420 t/s on the same
texts), while prompt reading did not change. Rebooting that Spark fixed it.

## Serving and operating

**A request that waits for memory says so, and waiting never ends it.** A request that waits for a window, for the pool, for a line, or
parked on the SSD says why in the log when the wait begins (`req N WAITS for window: ...`), again when its reason changes (a reason whose
only change is its counts is the same reason) and every 30 seconds while it lasts (`req N still waits (S s) ...`), and once when it goes
on or its client leaves, with how long it waited. The front-end gets the same as a `WAIT` frame (protocol version 6; it still speaks
versions 5 and 4 to an engine that closes at 6), and the dashboard's row of that request shows WAITING and what for. No wait has a limit.
- Test: `wait_note_test` (when a wait is said; the frame's layout; only a version-6 connection gets the frame), `prefix_test` (HELLO
  accepts 4, 5 and 6), the front-end's `cargo test` (the frame, the requests API and the row of a waiting request, the version ladder
  against engines of 6, 5 and 4), and on four Sparks `wait_say_test.py` on a fault build whose windows cannot be made
  (`DSGB10_VACATE_BUSY=1`): a request of about 1,048,300 tokens whose reply crosses 1M waits; its row says WAITING for the window; its wait is said at
  its start, at 30 and at 60 seconds and at nothing between; another request completes meanwhile; when its client leaves, the wait's end is
  logged and its row is gone.

**Loop Repair.** A repetition loop the front-end's guard finds in the reasoning ends the reasoning, not the reply: the engine's job
is cancelled, and one more request on the same conversation (the prompt, the reasoning the client got, `</think>`, at top_p 1.0) writes
the answer into the same response; the looped span is cut out of that turn's reasoning before the next turn is rendered. Every route
(chat, `/v1/messages`, `/v1/responses`), streamed and whole, text and images; the follow-up goes the way its request went (a text
request continues the entry the engine holds with one or two ids; a request with images carries its whole prompt and its images).
The idea is xCreate's (Inferencer's "Thinking Detection"). [README, Loop Repair](README.md#loop-repair)
- Settings: front-end `--loop-repair on|off` (on); the dashboard's LOOP REPAIR switch, kept in `front-settings.json` beside the session
  table; the counts in the status (`loop_repair`).
- Measured: a recorded 749,363-token agent conversation's 10 first loops, 10 trials each: 100 of 100 answered at the first attempt
  (continuing the loop as it was: 35; a bridge sentence: 52); the next turn with the loop's lines: 16-17 of 100 looped, without: 0.
  Served, that conversation (with a screenshot) drawn 64 times: 0 without an answer (10 with Loop Repair off); each follow-up computed
  one or two ids from the engine's live state, 58-63 ms.
- Test: `server_repair_test` (12: off as before; text, images as rows and as pixels, the three routes, streamed and whole; the follow-up
  naming the held entry; `--no-prefix`; the conversation dropped before the follow-up; an engine that ran on past the cancel; seed and
  `-ablit`; a looping answer; the history cleanup) and `repair.rs`'s 4 (the looped-span detector, the three formats, the switch's file).

**Continuing a reply's reasoning (DeepSeek's prefix continuation).** On `/v1/chat/completions`, a last assistant message with
`"prefix": true`, empty `content` and `tool_calls`, and the reasoning so far in `reasoning_content` is continued, not closed: the prompt
is the conversation's own, ending in `<think>`, then that reasoning (as deepseek-recipe renders a message marked `prefix`). With `"close_reasoning": true` as well, the reasoning ends where it stands (`</think>` follows it) and the reply is the
answer, streamed as `content`: the reply's parser starts in the answer whenever the prompt already ends the reasoning. Anything else
about a marked message (content, tool calls, thinking off, nothing before it) is refused with 400. Loop Repair builds on both.
- Test: `prefix_continues_the_reasoning` (the rendering, `close_reasoning`, the refusals) and `a_closed_reasoning_streams_the_answer_as_content`.

**Anthropic's Messages API and OpenAI's Responses API.** The front-end serves `/v1/messages` (with `/v1/messages/count_tokens`)
and `/v1/responses` beside `/v1/chat/completions`. DeepSeek's deepseek-recipe (MIT; the DeepSeek-V4.1-Flash-1017 model card names it
for production use) converts each request and renders its prompt, and its stream processor writes the protocol's events from the
reply's text; the session table, prefix reuse, the engine, stop strings, the loop guard and the image path are the chat route's.
`x-api-key` is taken as `Authorization: Bearer` is. [README, The front-end](README.md#the-front-end)
- Settings: none; the routes follow the front-end's served settings where a request names none.
- Measured: deepseek-recipe's prompt equals the chat route's byte for byte on 30 request shapes (real agent requests of 245,000 to
  281,000 characters with 93 tools among them); 40 of 40 recorded Claude Code requests answered as complete Messages streams; the
  chat route's prompts unchanged on the same 37 requests; the front-end's binary 62 MB (23 MB before); resident 89 MiB a minute after
  its start, against the previous build's 118 MiB after a day of serving.
- Test: `server_recipe_test` (9: whole and streamed replies, tool use and results, Responses, a conversation rendered alike by
  `/v1/messages` and `/v1/chat/completions`, `x-api-key`, `count_tokens`, errors and images in each protocol's shape).

**Sampling follows DeepSeek's rules for this model.** On `/v1/chat/completions`, `/v1/messages` and `/v1/responses` the engine samples
as DeepSeek documents for deepseek-flash ([thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)) and as deepseek-recipe
resolves it (`src/protocol/validation.rs`, `ModelVersion::resolve_top_p`): with thinking on, temperature 1.0 whatever the request
names and top_p at least 0.95; with thinking off, top_p 1.0 and the request's temperature (0 is greedy). Ignored values are accepted,
as DeepSeek's API accepts them; a temperature outside 0 to 2 or a top_p outside (0, 1] is a 400, so top_p 0 is no longer greedy
sampling. The model's thinking mode is evaluated at temperature 1.0 and these top_p ranges; a low temperature makes its reasoning
more repetitive and more likely to loop. [README, The front-end](README.md#the-front-end)
- Settings: `--temperature` and `--top-p` are the defaults for a request that names none, now checked at start against the same
  ranges. The `--top-p` default is now 1.0 (it was 0.95), DeepSeek's documented default for deepseek-flash in thinking mode
  ([API reference](https://api-docs.deepseek.com/api/create-chat-completion): "In thinking mode, the default is 1.0"); a top_p a
  request sends below 0.95 is still raised to 0.95.
- Test: `server_recipe_test` (`thinking_samples_at_temperature_one_on_every_route`, `thinking_raises_top_p_to_its_floor_on_every_route`,
  `without_thinking_top_p_is_one_and_the_temperature_is_the_requests`, `top_p_zero_is_refused_on_every_route`,
  `a_temperature_outside_deepseeks_range_is_refused`: each on all three routes, the engine's values from the mock's record);
  `served::sampling_defaults_in_deepseeks_ranges`.

**Runtime abliteration as a second model name.** The engine serves `NAME-ablit` beside `NAME` from the same weights: the published
abliteration edit (by mrfakename, for this checkpoint) is applied at run time, only to the requests that ask for that name, and both
names run in one batch. The file is in this repository: `ds41f-4xgx10-switchless/tools/ablit/ablit.bin`.
[`docs/ablit.md`](docs/ablit.md)
- Settings: engine `--ablit FILE`; front-end `--no-ablit-alias` serves the plain name only.
- Measured: the plain name's outputs are unchanged; 16 users at the same speed with and without the edit (321.9 t/s).

**The served settings are the defaults.** A `--mode serve` start of the engine with no settings, and a `dsfront serve` with only
its machine's values, run the configuration the measurements are of: the engine's window, lines, memory, SSD tier, drafters, copy,
wide-step, exact-shared-step, ring and prefill switches and the split cache (`engine/server/served.h`), and the front-end's encoding 1017, served
name, thinking on at effort 75, temperature 1.0, top_p 1.0, an output cap of 1,048,576 tokens and a memory cap of 840 MiB.
`deploy/pico.env.example` keeps only the files and addresses of one machine. A named setting wins over its default, and each
switch turns off with its off value (`DSGB10_X=0`, `--no-draft-head4`, `--no-draft-markov8`, `--no-thinking`).
- Settings: none new; `--no-draft-head4` and `--no-draft-markov8` are the off forms of the two drafter flags.
- Test: `served_test` (the served list against the tables; its wrong-rule control is the `-DPICO_OLD_RULES` build) and the front-end's
  `serve_without_settings_is_the_served_configuration`.

**The served settings in a test mode.** `--served` gives a test mode (`bench`, `decode`, `spectf`, ...) every served environment variable
and the served flags that change the step graphs there (`--engram-vram on`, `--engram-cache-mib 2032`, `--pscan all`, `--draft-head4`,
`--draft-markov8`); without it a test mode runs none of them, so its timings are not the served engine's. Rank 0 prints the settings in
force. A named flag or a variable already set keeps its value.
- Setting: `--served` (off unless named).
- Test: `served_test` (what each mode takes with and without `--served`).

**Exact shared steps served.** The six settings of exact shared steps (`DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`,
`DSGB10_WIDE_EXACT_MT=2`, `DSGB10_WIDE_EXACT_SH=1`, `DSGB10_WIDE_EXACT_RS=1`, `DSK_MOE_DOWN=1`) are in the served settings: a greedy
or seeded request gets the same bits alone and beside others, at the plain body's speed (the entries under Weights and kernels;
[`docs/batching.md`](docs/batching.md#exact-shared-steps)). pico-dgx-ds4 serves these kernels only in the copy steps of a request
alone; its shared steps run the plain body, where a reply's wording depends on who shares its steps.
- Measured on four GB10 under the served settings: 16 sessions alone and together, three repeats, every text equal (48 of 48);
  a 64-row step 147.94 ms against the plain body's 148.50 / 148.86; 357 to 358 tok/s, the plain body 351 to 362.
- Test: `served_test` (the six among the served variables).

**The lossy MoE re-route, switched while serving.** pico-dgx-ds4's batch-aware re-route (`DSGB10_OEA`, lossy: in a shared step
each row keeps its top 4 experts and takes its other 2 from those the step already reads, so a reply depends on who shares its
steps) was read once at start and recorded into the step graphs. Its setting now lives in device memory and the kernels read it
when a step runs (`moe_routed` for 9 to 16 rows, `router_topk_oea` for the wide steps, which both wide bodies now launch: off, it
computes `router_topk`'s selection row by row with the same `router_row`), so one set of graphs serves both. The dashboard's
SPEED PROFILE switch in the header asks for it; the engine applies it after the step that is running (the run pauses for it as for any
setting, one command goes to every rank, and the run's requests go on in the new mode) and shows "Applying" until then. The context past 1M became the MAX CONTEXT tile's "Allow 4M context" box (since moved to the header as ALLOW 4M CONTEXT). Off as
served.
[`docs/batching.md`](docs/batching.md#the-lossy-moe-re-route)
- Setting: `CONFIG` `lossy` (the 16th field; the front-end now sends 16, fields 10 to 14 as -1); `STATS` `lossy` and `lossy_want`
  (fields 100 and 101); `DSGB10_OEA` / `DSGB10_WIDE_OEA` at start as before.
- Measured on four GB10 (the same binary as served, clean boots): with it on, 16 users 420.0 t/s against 370.9 exact (+13.2 %),
  copies 493.9 against 420.2 (+17.5 %), 32 users 401.0 against 347.0 (+15.6 %). The switch's own build, a clean boot each way:
  off 369.8 / 420.8 / 348.1 t/s (16 users, copies, 32 users; the build before it 370.9 / 420.2 / 347.0: the router that reads the
  setting costs nothing measurable), on 430.1 / 486.4 / 397.0. The greedy golden under
  the served settings equals the control (`dbd430935e85c4fa`); switched on and off live: applied within 1 s, every rank's line.
- Test: `test_kernels "" oea` (one captured graph replayed off, on, off: `router_topk_oea` against `router_topk` at 17, 32 and 64
  rows, one and two sessions; `moe_routed` at 16 rows on random experts against direct calls), its wrong-rule control built with
  `-DPICO_OLD_RULES` in the CUDA flags (the kernels keep the start's value) failing the four "must differ" lines; the front-end's
  protocol and settings tests.

**A quiet serving log.** A serving engine prints its start-up lines, one closing line per request (prompt, reuse, prefill, tokens
and rate, the stop, the store), errors and rare events; nothing per step. `DSGB10_LOG_DETAIL=1` adds the per-request detail lines,
the per-step timeline and the spill, checkpoint and split-settled lines; the tools' modes print them without it. pico-dgx-ds4's
measurement tools (the step log, the hidden-state dump, the certified head's check) build only with `cmake -DDSGB10_DEV=ON`.
- Settings: `DSGB10_LOG_DETAIL=1`; the build option `DSGB10_DEV` (off).
- Measured: on the serving engine with real traffic, 875 log lines (86 KB) in 10 minutes before; 35 in 10 minutes after (27
  requests' closing lines, 8 rare-event lines).

**A served installation in `deploy/`.** The settings file, the systemd units for the engine, front-end and media worker, and
`pico-ctl.sh`, which drops every Spark's page cache before a start, refuses a start when a Spark has too little memory free, and
sets the GPU clock limit on every Spark. [`docs/setup.md`](docs/setup.md) goes from a clone to a running service;
[`docs/operations.md`](docs/operations.md) covers start, stop, upgrade and rollback.

**Tool calls streamed as they are written.** A streamed reply names each tool call as soon as its name has parsed (`index`, one
`id`, `type`, `function.name`, empty `arguments`), then sends the arguments in fragments that join to exactly the JSON the whole
call carried (a value that holds `/｜DSML｜ parameter` without a `<` before it is the one input where the two differ), so a
client shows a long Write while it is being written. One id stays with an index; a call cut off by the length
limit, a stop string, the repetition guard or a malformed call after its name comes with its arguments closed as valid JSON and
the reply ends with `finish_reason` `length`, not `tool_calls`, so a client does not run it as a finished call. A reply that is not streamed is unchanged. The
design is from zhuacloud's fork ([zhuacloud/pico-dgx-ds4](https://github.com/zhuacloud/pico-dgx-ds4)), ported onto this
front-end.
- Settings: none; always on.
- Test: a call is named before its closing tag arrives; the fragments of every case join to the whole-call arguments with the text
  fed one character at a time, one token-like piece at a time, in six fixed pseudo-random chunkings and whole; two calls and a namespaced
  call on the wire; a cut-off call, a malformed one, a stop string and the repetition guard inside a call (each ends `length`); and the answers of a reply that is not streamed equal to those of the code before.

**The network, reproducible.** The switch's configuration (RoCE with flow control on one priority) and each Spark's flow control at
boot. [`NETWORK.md`](NETWORK.md)
- Measured: three Sparks sending to one at line rate, engine stopped: 0 drops, 0 retransmissions.

**Turns by one wait bound.** When more requests decode than a step holds, the request longest without a token decodes first (of equals, the
one that waited more recently), a turn ends on the clock when the request longest without a token would pass the bound, a seat freed
inside a run is refilled when that pays, and a pause keeps the tokens of the step already queued. An entry that ends by its length in a
run's last step is finished at once. [`docs/batching.md`](docs/batching.md#turns)
- Setting: `--wait-bound-ms N` (2,000; 0: no turns; otherwise 100 or more); `--slice N` is a test control that runs the older rule.
- Measured: 24 users 357 against 322 tok/s, the longest gap 2.16 against 5.73 s; with the margin rule and up to 16 sessions a step the longest gap 1.996 s at 32 users,
  1.936 s at 24 and 1.923 s at 24 copies of one prompt, none past the bound; 17 `serve: BUG` finishes of the older rule, none now; replies
  equal (387 of 387).
- Test: `turns_test` (rows that fail on the older rule), `turns_gap_test.py`.

**Every session in the step.** A step takes up to 32 entries (`ops::kMaxSess`, 32): the control word is 64 bits (the cancel bit of entry k
at 32 + k), the draft pass has a body for 1 to 32 entries, the gather block is sized from the row limit, and each Engram row is laid out
for the body that runs the step, so a step of 17 to 31 entries that is not a bucket's count reads its cells where they lie. [`docs/batching.md`](docs/batching.md#every-session-in-the-step)
- Measured (seeded): 16 / 24 / 32 users 371.1 / 386.9 / 382.0 tok/s against 371.4 / 378.8 / 378.1 with 16 entries; texts equal alone and
  together at 17, 21, 24 and 32 sessions; replies identical (216 of 216).
- Test: `ctl_word_test`, `spec_batch_test`, `sessions_gpu.sh`, `batch_matrix.py` at 17, 21, 24 and 32 sessions.

**The measured settings served.** `DSGB10_WIDE_S=3` (a step of 3 or more sessions may take the wide rows), `DSGB10_WIDE_COST=15.5,3.33,57,1.1`,
`DSGB10_WIDE=96`, `DSGB10_DOWN_NCH=4`, `DSGB10_DRAFT1=4`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=4` and `--spec-cost
16.06,2.77,2.73` are the served defaults. [`docs/batching.md`](docs/batching.md#the-measured-settings)
- Measured (seeded, warm): `DSGB10_WIDE_S=3` 5 users +8.6 %, exact; with `DSGB10_WIDE_COST` 4 / 5 / 6 users +7.0 / +16.8 / +4.4 %; the
  entries above give the others.
- Test: `served_test` (29 served variables).

**Seeded bench texts.** `tools/bench/bench.py` draws every request's prefix from a generator seeded by `BENCH_SEED`, so two runs or two
builds send the same prompts; `BENCH_DUMP=FILE` appends a line a request (seed, index, the hash of the reply text, first token, longest gap,
end), which shows two builds decoding the same texts. It holds 32 chat and 32 code prompts, so up to 32 users each have a prompt of
their own (`chat N`, `distinct N`; more is refused), and with several users it prints the TG: the tokens that arrive while every user
is generating (from the last user's first token to the first user's last), over that time. `BENCH_LONG=1` asks each chat prompt for about
1,500 words, so chat replies run 1-2K tokens as the code prompts' do as they are.
- Setting: `BENCH_SEED=N`, `BENCH_DUMP=FILE`, `BENCH_LONG=1`, `BENCH_MAX_TOKENS=N` (the bench's environment).

**Every reply's end in the log, with who ended it.** dsfront writes one line when a reply ends: "req N session S: stream ended
by the client | the front | the loop guard | the engine (its reason)", so a cut reply shows at once where it was cut.
- Test: `server_cancel_test` (a client that closes its stream), `server_repair_test`.

**The front end waits for its addresses at boot.** At boot dsfront could start before its LAN or WireGuard address existed and
fail with "Cannot assign requested address" until systemd gave up. `tools/wait-addr` waits, up to a limit, for every address
dsfront listens on, and the unit runs it first (`ExecStartPre`).
- Measured: after a reboot of all four Sparks the addresses came after 6 s and the front started once, with no failures.
- Test: `tools/test-wait-addr.sh`.

## Fixes

Fixes to code this repository builds on; each was shown failing before the fix.

| Fix | Before | After |
|---|---|---|
| A request that ends inside a batch gets its end at once | beside two long outputs, a 20-token answer came back after 12.1 s | 0.35 s |
| A client that leaves ends its request wherever it waits | a queued or non-streaming request ran to its end for nobody | it ends at once, streaming or not |
| Engram look-ahead used only by its own conversation | a prompt cancelled between pieces could give another conversation a wrong output (4 of 5 in the test) | 5 of 5 equal |
| A full session store keeps every restart point | under a squeezed store, agents resumed from nothing or an old point | every agent resumes at its end |
| Batch cancel marks index the batch's entries | a request on line 31 would have paused the whole batch | marks only its own entry |
| The abliterated name applies in steps shared with other drafting sessions | beside another drafting session, a `NAME-ablit` request ran the published checkpoint from its second token on | the same tokens as alone, in either order (the batch spec steps carry each session's abliteration strength) |
| The sampler's noise stays inside (0, 1) | the largest of 16,777,216 noise values rounded to 1.0 in float32, where the Gumbel noise is infinite, and that token won whatever its logit: a request sampling with no top-k and no top-p got an arbitrary token in about 0.8 % of places (an English essay at temperature 1, 2,000 tokens: 26 fragments of other scripts) | that value takes the float just under 1 and every other noise value keeps its bits: greedy replies are unchanged, and a top-p request differs only where one of its kept tokens draws that value; the same essay: no fragments of other scripts. Found by ofan ([PR #3](https://github.com/Picom-code/pico-dgx-ds4/pull/3)) and ajclark ([PR #40](https://github.com/Picom-code/pico-dgx-ds4/pull/40)); the fix is #3's |
| A link is found by its address, not only at `GID_INDEX` | a rank looked for its link's address only at the fleet file's `GID_INDEX`, and refused to start when the kernel numbered that RoCE v2 entry differently (reported after a neighbouring box lost power: the entry at 4 instead of 3) | the rank takes the RoCE v2 entry that holds the address, wherever it is, says so when it is not `GID_INDEX`, and still refuses when no RoCE v2 entry holds it (RoCE v1 entries are never taken); a host test of 11 tables, where the rule before gets 7 wrong. Found by SvangenStudios ([PR #10](https://github.com/Picom-code/pico-dgx-ds4/pull/10)) |
| A conversation's base stays while a fork of it runs | with the front-end's session table full, the plan that forked a conversation, or another request's plan while the fork waited for a slot, could release that conversation on the engine before the fork read it: the fork then read its whole prompt cold | the base is not released while a fork's request reads it; once that request ends it is an idle session like any other; a host test of both ways, where the rule before loses the base in each. Found by sayyidfareed ([PR #29](https://github.com/Picom-code/pico-dgx-ds4/pull/29)) |
| A prompt of even length sent again whole reuses its cache | it was read again from the start (624 of 624 ids) | it restarts 128 positions before its end |
| A kept conversation keeps its images over a planned stop | a later turn reused only up to its first image (1,024 positions) | it reuses past them |
| After a start that lost its conversations, the front end gives way to the next entry | a turn naming a conversation the engine no longer held was read whole, cold, though another entry held most of its prompt | the entry is forgotten and the turn continues the next one |
| Two settings sent before the loop reads them are both applied | the first was lost (2 of 2 runs) | both are applied |
| A request the engine will never run is the client's error, not the server's | a prompt past the context the engine allows (with `extend` 0), a request its pool cannot hold, a value out of range or an image the encoder cannot take answered 500, which the clients' SDKs retry | 400 `invalid_request_error` on every route (a prompt past what the engine holds: `prompt is too long`, and `context_length_exceeded` on the OpenAI routes), 503 with `Retry-After` while the engine stops; the engine says which in protocol version 7 ([protocol.md](docs/protocol.md#a-request-the-engine-will-not-run)); mock-engine tests of each route, whole and streamed, and a host test of the engine's choice |
| A fork that restarts from its base's older end bookmark gets that bookmark's state | the base's save moved the end bookmark to the base's live end first, so the fork restored those rings and carries over a cache cut at the older position: 64 of 64 log-probabilities differed from the same fork of a conversation checkpointed there | the save leaves the bookmark where it is: bit-equal, 64 of 64. Found by ajclark ([ajclark/pico-dgx-ds4 `333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) |
| The Engram reader's io_uring submits what an earlier call left in the ring | SQEs an enter answered with EAGAIN or EBUSY, or left by a short count, were never submitted again, and a wait on their reads never returned (an injected EAGAIN: 0 of 3 reads) | every SQE published and not yet consumed is submitted, as liburing counts them: 3 of 3 reads complete with the file's bytes. Found by ajclark ([ajclark/pico-dgx-ds4 `333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) |
| A relayed collective carries the size its sender wrote | in relay mode (`DSGB10_RING_DIRECT` unset), a proxy that saw a neighbour's new sequence number could read the slot's previous size and operation, which the card places before it, and relay the wrong length | the sender also writes a check word after them and the proxy reads the size only once it has landed; the flag's layout, which the GPU reads, is unchanged; the served direct ring never relays; a host test lands the flag in pieces. Found by Rikka-Sei ([Rikka-Sei/pico-dgx-ds4 `df76db3`](https://github.com/Rikka-Sei/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)); the fix there reorders the struct |
| A very small temperature samples as DeepSeek's reference does | the sampler divided by the temperature as sent: at 1e-38 every logit above 3.4 became infinite, the lowest such id won and the log-probabilities were NaN (ids 0, 3, 0, 3, ... with 64 NaN log-probabilities) | a temperature above 0 samples at max(T, 1e-5), the rule of DeepSeek's reference sampler ([`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py), `sample()`); 1e-38 replies as 1e-5 with the same seed, and every temperature from 1e-5 up keeps its bits. Found by Rikka-Sei ([`df76db3`](https://github.com/Rikka-Sei/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) and ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) |
| A row with no finite logit never sends a token | the argmax of a row whose every logit is NaN or -inf is 2,147,483,647, which went out as a token | the request ends with an error at that row, every rank stops after the step that reads it, and its conversation is not kept; a host test of the rule. Found by Rikka-Sei ([`df76db3`](https://github.com/Rikka-Sei/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) and ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) |
| Image rows with a value that is not finite are refused | image rows sent as rows were copied unchecked, and one inf or NaN turned every later position into NaN through attention | the frame is refused (400) before anything runs; a host test |

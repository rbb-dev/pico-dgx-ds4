<h1 align="center">DeepSeek-V4.1-Flash on four DGX Sparks</h1>

<p align="center"><b>One memory store, contexts that grow to 4M on their own, images and video inside the engine, a conversation cache on the SSDs, and long prompts that do not stall other users: on the pico-dgx-ds4 engine</b></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
    <img src="assets/header-light.svg" width="100%" alt="At a glance: context up to 4M tokens; KV cache 28.7M tokens; prompts 11,021 t/s; beside a 170K-token prompt the decoders' longest pause 0.62 s. Token Generation, tokens a second, exact (served) / lossy MoE re-route* (not recommended): one user chat 84.2, code 147.6; 16 users chat 276.4 / 319.4*, code 418.7 / 494.2*, copies 460.2 / 552.9*; 32 users chat 365.9 / 419.3*, code 528.3 / 611.5*, copies 573.6 / 668.0*">
  </picture>
</p>

<p align="center"><sub>* <b>exact / lossy</b>: the first number is the engine as served here, where every reply is bit-identical alone and beside others (<a href="#exact-replies">Exact replies</a>). The second is the same build with pico-dgx-ds4's lossy MoE re-route on (<code>DSGB10_OEA=4,12,9</code>, which pico-dgx-ds4 serves; not recommended): in a step shared by two or more users each row keeps its own top 4 experts and takes its other 2 from those the step already reads, so the step reads fewer weights, but a reply then depends on who else is being served. One user is the same either way. Both on the same binary, each from a clean boot. The dashboard's SPEED PROFILE switch turns it on and off while the engine serves.</sub></p>

This repository builds on **[pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4)** by Pico (Patrick Moorhead), which builds
on [dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu: DeepSeek-V4.1-Flash-1017 on four NVIDIA DGX Sparks (GB10), tensor
parallel over four, linked through their ConnectX-7 ports and served through an OpenAI-compatible front-end. The engine, its
kernels, the RoCE ring, the DSpark drafter, multi-user batching, the 1M-token context and the disk tier come from pico-dgx-ds4 and from dsgx10
([Built on](#built-on)). What this repository adds is under [What you get](#what-you-get); the code of both is in
`ds41f-4xgx10-switchless/`. The folder keeps upstream's name: "switchless" is dsgx10's cabled-ring configuration, and
the same engine runs on one switch with `DSGB10_RING_DIRECT=2`, as served here.

To run it: [What you need](#what-you-need), then [Running it](#running-it) and the step-by-step
[setup](docs/setup.md). [`README-pico.md`](README-pico.md) is pico-dgx-ds4's README; its settings and
numbers describe pico-dgx-ds4's own setup.

**Terms.** A **line** is one session slot (`--slots`): a conversation whose state stays on the GPU between turns. **The store**
is the memory the engine takes at start for conversations: one pool of equal **chunks** (the engine's start lines call them
`numbers`), from which it also lends whole groups to its other users of memory (the Engram row cache, the image encoder's work
area, the larger context windows). A **piece** is one chunk's contents. **Prompt Processing (PP)** is prefill and **Token
Generation (TG)** is decode, in t/s (tokens a second). Paths are relative to `ds41f-4xgx10-switchless/`, except `docs/`,
`tools/bench/bench.py`, `deploy/` and `network/`, which are at the repository root. [`docs/`](docs/README.md) holds this
repository's documents; pico-dgx-ds4's are in `ds41f-4xgx10-switchless/docs/`.

## What you get

A four-Spark DeepSeek-V4.1-Flash-1017 server with OpenAI's Chat Completions and Responses APIs and Anthropic's Messages API,
contexts to 4M tokens, images and video, and one page to watch and tune it. Each item links to the section that explains it.

- **Three APIs.** The front-end serves `/v1/chat/completions`, `/v1/responses` and `/v1/messages` (with
  `/v1/messages/count_tokens`), so Claude Code and other Anthropic or Responses clients need no translating proxy. The last two
  are converted and rendered by DeepSeek's [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe); a conversation renders
  the same prompt by any of them, so it reuses its cached prefix whichever API it comes by ([The front-end](#the-front-end)).

- **One memory store, sized at start.** You choose how much memory each Spark leaves to the host (`--pool-free-gib`). At start
  the engine sets aside the most its other users of memory may take, makes one store from the rest, the same size on all four
  Sparks, and keeps that size while it runs. Every conversation's cache, its restart points and the images' rows live in that
  store as equal chunks: forks share chunks, nothing fragments, and a running request is never taken from
  ([The memory store](#the-memory-store)).
- **Contexts that grow on their own, to 4M.** A request runs in the smallest window that holds it: 1M, 2M or 4M tokens (YaRN).
  When a conversation outgrows its window, even in the middle of a response, the engine moves it to the next window and carries
  on; the request is never refused for its length
  ([Context to 4M](#context-to-4m)).
- **Images and video inside the engine.** The model's own vision encoder runs in the engine, split over the four Sparks like
  the rest of the model. Send up to 100 images, or a video clip sampled into frames, in an ordinary chat request; a small media
  worker with no GPU and no model turns them into pixels. A conversation that sends the same images again processes only its
  new text ([Images and clips](#images-and-clips)).
- **A conversation cache on the SSDs.** Idle conversations are written to the SSDs in the background, each Spark keeping one
  quarter of each on its own drive, so their memory can be reused without losing them. A conversation that returns comes back
  from memory if nothing used its space, otherwise from the four SSDs at once. Idle conversations are also checkpointed, so after a
  crash they come back where they stood, the last reply included (and, with pico-dgx-ds4's kept sessions, after a planned restart of
  the same build)
  ([The SSD tier](#the-ssd-tier-the-split-cache-and-crash-checkpoints)).
- **Long prompts that do not stall other users.** A long prompt is processed in pieces between the decoding users' steps, so
  they keep generating while it runs; the piece size follows the decoders' measured step time
  ([Interleaved prefill](#interleaved-prefill)). A request that needs memory waits for it
  instead of taking it from a running one ([Requests that wait for memory](#requests-that-wait-for-memory)).
- **Every user in the step.** Up to 32 decoding sessions share one step of up to 128 rows, so with the 32 served lines no user
  waits for a turn. When more requests decode than a step holds (or they differ in window), the request longest without a token
  goes first and a turn ends on the clock, so no request waits longer than `--wait-bound-ms` (2,000) for its next token
  ([Every user in the step](#every-user-in-the-step)).
- **Long prompts processed 16,384 rows at a time.** A long cold prompt is processed 16,384 rows at a pass on a second set of
  prefill buffers that the store lends while it is free; the set goes back first when the store needs the room, and the engine
  processes 8,192 rows at a pass while it is given back ([Long prompts processed 16,384 rows at a time](#long-prompts-processed-16384-rows-at-a-time)).
- **Token ids kept once, in the engine.** The front-end sends only the new part of a prompt; the engine already holds the rest
  ([Token ids kept once](#token-ids-kept-once)).
- **The Engram row cache, resized live.** Its memory is lent by the store, it can sit in the display memory the headless Sparks
  leave unused, and its size changes from the dashboard while serving ([The Engram row cache](#the-engram-row-cache)).
- **More tokens per step.** Besides the model's own draft heads, the engine copies text the conversation already contains (an
  agent rewriting a file repeats most of it), and when several users share a step, pico-dgx-ds4's confidence network also
  decides how many of each user's drafted tokens are worth checking. A request that decodes alone checks up to 7 drafts of the
  draft heads a step. All are on by default ([Drafting](#drafting)).
- **The same reply alone and beside others.** A greedy or seeded request gets the same reply bit for bit whether it runs alone
  or shares its steps with others, is sent again, comes back from the SSDs or a restart, grows into a larger window, or is
  processed in pieces beside other users. In pico-dgx-ds4's served settings a request beside others runs another step body, so its
  wording depends on who shares its steps; here the shared steps compute each row as a request alone does, at the plain
  body's speed, and are served by default ([Exact replies](#exact-replies)).
- **Runtime abliteration.** A second model name with the `-ablit` suffix, served from the same weights: the published
  abliteration edit is applied at run time, only to the requests that ask for that name
  ([Runtime abliteration](#runtime-abliteration)).
- **Leaner weights, faster kernels.** The embedding is cut by vocabulary over the four Sparks, gathered weights load in place
  and the rotary table is computed on the fly: the engine keeps one copy of each weight, so about 2 GiB a Spark of the
  memory is the store's. A faster prefill up kernel, pico-dgx-ds4's balanced reduce-scatter (`DSGB10_RING_RSBAL`) and prefill tuning
  (`DSGB10_PF_TUNE`) switched on in the served settings, the exact down kernel's forms and smaller decode changes
  ([Weights and copies](#weights-and-copies), [Kernels](#kernels)).
- **A dashboard with fans and GPU clock.** Live speed and cache charts, every line, every Spark's health, the settings that
  change while serving, and the fan profile and GPU clock limit of all four Sparks
  ([Dashboard, fans and GPU clock](#dashboard-fans-and-gpu-clock)).
- **The network, reproducible.** The switch's configuration and each Spark's flow control at boot, with the tests that show
  no drops under load ([`NETWORK.md`](NETWORK.md)).

![The dashboard over about three minutes of real use, shown at the speed it happened, one frame each time the page redraws: coding agents (Claude Code, and a Kilo Code turn on a 950K-token conversation found in the cache), a note-taking agent and a monitoring agent sharing the lines; the DECODE and PREFILL rates, the engine tiles, every line with its phase and progress, the decode, prefill and cache charts, NODE HEALTH with each Spark's memory, temperatures, fans, GPU clock and rails, and the settings that change while serving](assets/dashboard.gif)

## At a glance

Measured on four Dell Pro Max GB10 systems on one switch, from a clean boot, GPU clock limited to 2,200 MHz, with the settings
of [Running it](#running-it), with `tools/bench/bench.py`: seeded texts (`BENCH_SEED`: the same prompts in every run and build, each with a prefix of its own,
so no cache helps), each test warmed once by itself, then the median of 3 measured runs (one user: of 27 chat and 27 code
requests). TG is the generation alone, on replies of 1-2K tokens: with several users, the tokens generated while every one of them
is generating; PP is a cold prompt read alone. Each user has a prompt of its own (chat or code), or, for copies, 3 code prompts
repeated.
The runs behind the numbers are in [`tools/bench/readme-run-1208/`](tools/bench/readme-run-1208/) for the tests this release's changes
reach (16 users' copies, 24 and 32 users, the long prompts beside decoders, the agent edit sessions) and
[`tools/bench/readme-run/`](tools/bench/readme-run/) for the others (each test's output and the run's log; `tools/bench/summary.py
RUN/exact RUN/lossy-moe-reroute` rebuilds a run's table), and
[`tools/bench/readme-bench.sh`](tools/bench/readme-bench.sh) takes the same measurements on your Sparks.

| | |
|---|---|
| **Model** | DeepSeek-V4.1-Flash-1017 with its vision encoder (images and video), tensor parallel over four Sparks, served as `deepseek-v4.1-flash-1017` and `deepseek-v4.1-flash-1017-ablit` |
| **One user (TG)** | chat 84.2 / code 147.6 t/s |
| **16 users at once (TG)** | chat 276.4 / code 418.7 / copies 460.2 t/s in total; with the lossy MoE re-route (not recommended) 319.4 / 494.2 / 552.9 |
| **32 users at once (TG)** | chat 365.9 / code 528.3 / copies 573.6 t/s in total; with the lossy MoE re-route (not recommended) 419.3 / 611.5 / 668.0 |
| **12 and 24 users at once (TG, code)** | 382.3 / 494.7 t/s in total |
| **One cold prompt (PP)** | 28K tokens in 2.8 s (10,203 t/s), 119K in 11.0 s (10,893 t/s), 228K in 20.7 s (11,021 t/s), 464K in 43.0 s (10,788 t/s), 778K in 74.5 s (10,447 t/s) |
| **Long prompts beside decoders** | a cold prompt of about 170K tokens beside 4 decoders: its first token after 43.3 s, the decoders' longest silence while answering 0.62 s, short prompts' first token 0.58 s median; one of about 785K tokens: 129.1 s; the 170K prompt beside 16 decoders (median of 3): its first token after 85.4 s, the decoders' longest silence while answering 0.57 s, short prompts' first token 0.66 s median |
| **Exact replies** | a greedy or seeded request gets the same bits alone and beside others: 17, 24 and 32 sessions each alone, then together, every text equal, 0 differing positions ([Exact replies](#exact-replies)) |
| **Agent edit sessions** | 121.2 t/s with thinking high, 127.6 with thinking off; 66 and 66 of 72 tasks passed with thinking high and off |
| **Context** | 1M, growing to 2M and 4M as a conversation needs it (`--max-ctx 4194304`) |
| **Lines** | 32 (`--slots 32`), each able to grow to the whole context |
| **The store** | one pool of equal chunks on every Spark, made once at start from the memory `--pool-free-gib` does not leave to the host: as served, 8,768 chunks of 2.78 MiB (23.81 GiB), 28.7M positions of KV cache ([The memory store](#the-memory-store)) |

## What you need

- **Four NVIDIA GB10 systems** (DGX Spark class; the numbers here ran on Dell Pro Max GB10, 121 GB of memory each, 4 TB of
  NVMe each: a rank takes about 90 GiB of memory, its weight file about 71.4 GiB, the SSD tier whatever `--disk-gib` allows) with
  one ConnectX-7 port each, ranks 0 to 3. Rank 0 serves the API and reaches the other three over ssh with a key.
- **One 200G switch** forwarding RoCE v2 with priority flow control, one cable to each Spark; two rails per Spark
  (`mlx5_0` and `mlx5_2`). The configuration, the Spark's addresses and flow control, and the tests: [`NETWORK.md`](NETWORK.md).
  The engine's cabled-ring mode is pico-dgx-ds4's; leave `DSGB10_RING_DIRECT=2` out on a ring.
- **The checkpoint:** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) at
  revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, cut into per-rank files (version 3) with `dsw_convert`; the front-end
  needs the checkpoint's `tokenizer.json`. For images, each rank's `vision.rank{rank}.dsw`; for the
  `-ablit` name, the abliteration file in this repository (`ds41f-4xgx10-switchless/tools/ablit/ablit.bin`).
- **Software:** DGX OS or Ubuntu 24.04 with NVIDIA driver 580 and CUDA 13.0, a C++20 compiler (g++ 13.3), CMake 3.28 or later,
  a Rust toolchain, Python 3.12 and, for the media worker, Docker. The measured Sparks run DGX OS 7.6 with kernel 7.0 and
  driver 580.178.04 ([`NETWORK.md`](NETWORK.md#3-the-mikrotik-crs812-measured-here-from-its-factory-state)). The full list is in
  [setup, section 1](docs/setup.md).
- **The settings that matter first:** `--max-ctx`, `--slots`, `--pool-free-gib` with `--front-mib` on both the engine and the
  front end, and the front end's `--tokenizer` ([Running it](#running-it)).

## Install

On four Sparks as [What you need](#what-you-need) describes, with the switch set up by [`NETWORK.md`](NETWORK.md), rank 0
reaching ranks 1-3 with ssh keys, and sudo without a password on all four:

1. **Download the checkpoint on rank 0** (about 510 GB):

   ```bash
   pip install -U huggingface_hub
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --revision 1bae0e1088993b9b82de08f59de5be5a34e42170
   ```

   It prints the folder it saved to, by default
   `~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170`.

2. **Clone this repository on rank 0 and describe your four Sparks:**

   ```bash
   git clone https://github.com/rbb-dev/pico-dgx-ds4.git && cd pico-dgx-ds4
   cp deploy/setup.conf.example deploy/setup.conf      # the checkpoint's folder, each Spark's hostname and addresses
   ```

3. **Run the setup:**

   ```bash
   deploy/setup.sh
   ```

   It checks all four Sparks, sets up and checks the rails (asking first), builds the engine and the front-end, cuts each Spark's
   weight file, image-encoder quarter and Engram shards from the checkpoint and checks them against it, sends them over both
   rails over RDMA ([`deploy/fabric-xfer`](deploy/fabric-xfer/)), writes the settings, runs the engine's ring check, builds the media
   worker, enables the three services, starts them and checks a first answer, the `-ablit` name and an image: about 25 minutes,
   each step printing what it does and how long it takes as it starts. When something is
   missing it stops with a sentence naming the fix; run it again afterwards and the finished work is kept.
   `deploy/setup.sh STEP` runs one step; [setup](docs/setup.md) explains each one.

## Contents

- [Install](#install)
- [Running it](#running-it)
- [The memory store](#the-memory-store)
- [Long prompts processed 16,384 rows at a time](#long-prompts-processed-16384-rows-at-a-time)
- [Context to 4M](#context-to-4m)
- [The SSD tier, the split cache and crash checkpoints](#the-ssd-tier-the-split-cache-and-crash-checkpoints)
- [Images and clips](#images-and-clips)
- [The Engram row cache](#the-engram-row-cache)
- [Drafting](#drafting)
- [Every user in the step](#every-user-in-the-step)
- [Exact replies](#exact-replies)
- [Interleaved prefill](#interleaved-prefill)
- [Requests that wait for memory](#requests-that-wait-for-memory)
- [Runtime abliteration](#runtime-abliteration)
- [Dashboard, fans and GPU clock](#dashboard-fans-and-gpu-clock)
- Inside the engine: [The shared KV chunk pool](#the-shared-kv-chunk-pool), [Token ids kept once](#token-ids-kept-once),
  [Weights and copies](#weights-and-copies), [Kernels](#kernels)
- [Tests and tools](#tests-and-tools)
- [pico-dgx-ds4's design records](#pico-dgx-ds4s-design-records)
- [Built on](#built-on)
- [License](#license)

## Running it

[`setup`](docs/setup.md) takes four Sparks from a clone to the settings below: the network
([`NETWORK.md`](NETWORK.md)), the build, the files each Spark needs, the settings, the services, the media worker, the fans and
the clock, the first start and its checks. [`operations`](docs/operations.md) is the guide for the running
service: start, stop, upgrade, rollback, logs. The files of a served installation are in [`deploy/`](deploy/) (the settings
file, the fleet file, the `pico-engine`, `pico-front` and `pico-media` systemd user units and `pico-ctl.sh`, which the units call)
and the GPU clock tool in [`ds41f-4xgx10-switchless/tools/gpu-clock`](ds41f-4xgx10-switchless/tools/gpu-clock). `README-pico.md` describes pico-dgx-ds4's own setup for a cabled ring; its
run block uses `DSGB10_OEA`, the lossy MoE re-route (not recommended) that this repository's served settings leave out.

The engine runs on all four Sparks and the front-end, `dsfront`, on rank 0. Two ways start and supervise them: the units of
`deploy/` (the served way), or `engine/server/service.sh start|stop|status|restart` without systemd. Use one, never both on a set
of Sparks. `service.sh` takes the engine's arguments from `DSGB10_ENGINE_ARGS` and the front-end's more arguments from
`DSGB10_FRONT_ARGS` (the front-end's API key from the file named by `DSGB10_KEY_FILE`); it starts the engine with
`--mode serve --disk-tag service --keep-gib` (`DSGB10_KEEP_GIB`, 4 by default) and does not start the media worker. Without
`DSGB10_ENGINE_ARGS` it starts the engine with no settings, which runs the served configuration (the settings below). `service.sh` lends the ring to a waiting test job after `DSGB10_YIELD_IDLE_S` seconds
(600) without a request and holds requests meanwhile (`DSGB10_HOLD_S`); its header lists every setting.
`engine/server/run4.sh` is a development launcher for a ring job (fleet file, ring lock).

### As served

The settings below are the defaults of `--mode serve`: a start with no settings of them runs this configuration, and
the speeds in [At a glance](#at-a-glance) are of these defaults. `ENGINE_ARGS` of
`deploy/pico.env.example` (every rank gets the same) therefore holds only what describes one machine: the files
(`--weights`, `--ablit`, `--vision-weights`, `DSGB10_CF_MLP`). A setting turns off with its off value (`--no-draft-head4`,
`--no-draft-markov8`, `--kv-split off`, `--pscan off`, `--engram-vram off`, `DSGB10_X=0`), and a start that names a setting keeps
its own value; the other modes (the golden checks, the benches) take none of these defaults unless the start says `--served`, which gives them every variable of this list and the flags that change the step graphs
(`--engram-vram`, `--engram-cache-mib`, `--pscan`, `--draft-head4`, `--draft-markov8`). The units add `--mode serve`,
`--socket`, `--disk-tag service` and `--keep-gib` (from `KEEP_GIB`, 64 here); with `service.sh` leave `--mode serve` and
`--disk-tag` out and give the kept-session size as `DSGB10_KEEP_GIB=64`. In `pico.env` write full paths (systemd does not expand
`~`; the engine expands a leading `~/` in `--weights` itself). The GPU clock limit of 2,200 MHz is `GPU_CLOCK` in `pico.env`,
applied at every start, or set with `ds41f-4xgx10-switchless/tools/gpu-clock`. The same served line, written out, is:

```
--max-ctx 4194304 --slots 32 --big-slots 0 --pool-free-gib 6.3 \
  --engram-vram on --engram-cache-mib 2032 --disk-gib 512 --front-mib 840 --media-mib 512 --pscan all --kv-split tiered \
  --prefill-rows-max 16384 \
  --draft-head4 --draft-markov8 --ablit /home/<user>/dsgb10/ablit.bin --vision-weights /home/<user>/dsgb10/vision/vision.rank{rank}.dsw \
  --weights ~/dsgb10/weights/rank{rank}.dsw \
  --setenv DSGB10_COPY=1 --setenv DSGB10_BUDGET=1 --setenv DSGB10_DRAFT1=4 \
  --setenv DSGB10_WIDE=128 --setenv DSGB10_WIDE_S=3 --setenv DSGB10_WIDE_COST=15.5,3.33,57,1.1 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=4 --setenv DSGB10_DOWN_NCH=4 \
  --setenv DSGB10_CF_MLP=/home/<user>/dsgb10/bin/cfmlp_cml.bin --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_BATCH_CF=1 \
  --setenv DSGB10_BATCH_TRIM=1 --setenv DSGB10_BATCH_TRIM_COST=19,2.9 --setenv DSGB10_CERT=1 --setenv DSGB10_RING_DIRECT=2 \
  --setenv DSGB10_RING_RSBAL=1 --setenv DSGB10_PF_TUNE=hc,small,down \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 --setenv DSGB10_HEADG=2 --setenv DSGB10_COPY_ROWS=64 --setenv DSGB10_REUSE_EXACT=1 \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_WIDE_EXACT_SH=1 \
  --setenv DSGB10_WIDE_EXACT_RS=1 --setenv DSK_MOE_DOWN=1 --setenv DSK_DOWN16=1 --setenv DSK_DOWN128=7 \
  --setenv DSGB10_MOVE_CHECK=1 --setenv DSGB10_PF_DP=1
```

Of these, `--big-slots`, `--draft-head4`, `--draft-markov8`, `DSGB10_BUDGET`, `DSGB10_DRAFT1`, `DSGB10_WIDE`,
`DSGB10_WIDE_COST`, `DSGB10_WIDE_S`, `DSGB10_DRAFT_MAX`, `DSGB10_DRAFT_DYN`, `DSGB10_HEAD4_C1`, `DSGB10_CF_MLP`, `DSGB10_CF_ALPHA`, `DSGB10_CERT`, `DSGB10_REUSE_EXACT` and `DSGB10_RING_DIRECT` are pico-dgx-ds4's
options, and the code behind `DSGB10_RING_RSBAL` and `DSGB10_PF_TUNE` is pico-dgx-ds4's too; the others are this repository's.
`DSGB10_CF_MLP` names a file, so it has no default: without it the confidence network is not loaded, and `DSGB10_BATCH_CF` has
nothing to read.

| Default (set in a start with no settings) | What it does |
|---|---|
| `--max-ctx 4194304` | the largest window, 4M tokens (1M, 2M and 4M open on demand) |
| `--slots 32 --big-slots 0` | 32 lines, every one able to grow to the whole context |
| `--pool-free-gib 6.3` | the engine leaves 6.3 GiB to the host on every Spark, counting every outside user of memory at its cap ([Memory left to the host](#memory-left-to-the-host---pool-free-gib)) |
| `--engram-vram on` | the Engram cache's first slots sit in the display reservation; with 2,032 MiB the whole cache is there, and a larger size puts its first 2,032 MiB there (the engine's user must own `/dev/dri/card0` and no screen may be connected; `off` otherwise) |
| `--engram-cache-mib 2032` | the Engram cache's size at start |
| `--disk-gib 512` | the SSD tier's size at most (each Spark offers its free space less 32 GiB) |
| `--front-mib 840` | the front-end process's memory cap, one of the outside users the store is sized around |
| `--media-mib 512` | the media worker's container cap, another of them |
| `--pscan all` | the decode index scan split by positions over the four ranks, in every window |
| `--kv-split tiered` | the split cache's mode |
| `--prefill-rows-max 16384` | long prompts are processed 16,384 rows at a pass on a second set of row buffers lent by the store while it is free; 0 processes 8,192 rows at a pass only ([Long prompts processed 16,384 rows at a time](#long-prompts-processed-16384-rows-at-a-time)) |
| `--draft-head4`, `--draft-markov8` | the drafter's head as 4-bit and its Markov head as FP8 (`--no-draft-head4`, `--no-draft-markov8` turn them off) |
| `--ablit FILE` (a file: no default) | the abliteration file the `-ablit` name serves (in this repository: `tools/ablit/ablit.bin`) |
| `--vision-weights FILE` (a file: no default) | each rank's quarter of the image encoder (made by `dsw_convert --vision`) |
| `--weights FILE` (a file: no default) | each rank's weight file (version 3) |
| `--setenv NAME=VALUE` | sets an environment variable of the engine process on every rank; it wins over the default of the same variable |
| `DSGB10_COPY=1` | copy drafting on (`0` off) |
| `DSGB10_GSAMPLE=1`, `DSGB10_GCOUPLE=0.8` (not a default) | sampled requests without a client seed draw through the Gumbel-max sampler (the same distribution), and the drafter picks its drafts with the request's own noise, so more of them are accepted. Greedy and seeded requests are untouched. Off unless set; every Spark must have the same settings ([`docs/batching.md`](docs/batching.md#sampled-requests-the-gumbel-path-and-coupled-drafts)) |
| `DSGB10_COPY_ADAPT=0` (not a default) | the learning copy drafter is on whenever copy drafting is: the table is its starting values, and the engine counts how often copies of each length are accepted and uses its own counts; each conversation also gets a quick correction. `0` turns it off (the table alone decides). With `DSGB10_RELAX` or `DSGB10_RELAX_P` set it stays off unless set to `1`, and then the start is refused. Every Spark must have the same copy settings and table file: a start where they differ stops |
| `DSGB10_COPY_TABLE=FILE` (not a default) | optional: a copy-drafting survival table (4 lines of 7 numbers in (0, 1], one a match bucket), the same path on every Spark; a start whose file cannot be read on one rank stops. This repository does not ship one: without the setting the engine uses its built-in table, which is what At a glance, the long-context table and the learner comparison were measured with; the first two rows of [Drafting](#drafting) and the interleave table were measured on an earlier build with a table fitted from real traffic |
| `DSGB10_BUDGET=1` | every session may draft up to the rows left after one for each, so drafts are shared across sessions (lossless) |
| `DSGB10_DRAFT1=4` | batch steps of 4 or more sessions draft them in one pass (measured against 6: +1.8 % at 4 and 5 users, seeded) |
| `DSGB10_WIDE=128` | steps of 17 to 128 rows run through the prefill GEMMs (the build's limit, `DSK_WIDE_ROWS`, is 128 by default; `-DDSK_WIDE_ROWS=96` builds the 96-row limit): against 96-row steps code at 32 users +6.3 to +7.6 %, 24 users +0.6 to +1.5 %, chat within 0.5 %; 96 against 64-row steps was 16 users +1.6 %, 32 users +17.4 %. The body costs 139.5 / 165.1 / 185.8 ms at 64 / 80 / 96 rows; the 128-row limit takes 128 more chunks (0.35 GiB, 0.5M positions) of each Spark's store. Every wide sampler instance must fit at once on an idle GPU or the start stops, and the four ranks refuse to start if their row limit or wide settings differ |
| `DSGB10_WIDE_S=3` | a step of 3 or more sessions may take the wide rows (a step of fewer is held to 16): +8.6 % at 5 users, exact (0 of 200 positions differ) |
| `DSGB10_WIDE_COST=15.5,3.33,57,1.1` | the cost model that takes the wide step only when the drafts pay for it, in ms: 15.5 + 3.33 a row up to 16 rows, 57 + 1.1 a row above, fitted on measured step times; with `DSGB10_WIDE_S=3`: +7.0 / +16.8 / +4.4 % at 4 / 5 / 6 users |
| `DSGB10_WIDE_SH=1` | steps of 17 to 128 rows run the shared expert on the side stream, beside the gate, the router and the routed experts' first half. `0` turns it off; same bits ([`docs/batching.md`](docs/batching.md#wide-steps-three-switches)) |
| `DSGB10_WIDE_AR=2` | steps of 17 to 128 rows all-reduce as a reduce-scatter and an all-gather; `2` carries the FFN's gather in bf16 (`1` in fp32, `0` the all-reduce of before). Same bits; every Spark must have the same setting |
| `DSGB10_HEADG=2` | the wide head reads rows normalised once (`1` is the head in one read of its weights; `0` the 16-row groups). Same bits; every Spark must have the same setting |
| `DSGB10_NORM_EXACT=1` | the separate RMSNorm launches of a step of 9 to 16 rows (and of 17 to 128 with `DSGB10_WIDE_EXACT`) add a row's squares in the order of the fused kernels of a step of at most 8 rows, so a row's normed input has the same bits in a step of any size. `0` turns it off; every Spark must have the same setting ([`docs/batching.md`](docs/batching.md#exact-shared-steps)) |
| `DSGB10_WIDE_EXACT=95` | steps of 17 to 128 rows compute each row with the arithmetic of a step of at most 16 rows (bits: 1 wq_a, wkv and wq_b, 2 wo_a and wo_b, 4 the gate, 8 the MoE, 16 the Engram's GEMV, 64 the row-group kernels that read each weight once; 95 all of them). `0` turns it off; every Spark must have the same setting |
| `DSGB10_WIDE_EXACT_MT=2` | with `DSGB10_WIDE_EXACT` bit 64: wo_b's row-group kernel takes 2 tiles of 8 weight rows a warp (`1`: one tile); the same bits |
| `DSGB10_WIDE_EXACT_SH=1` | with `DSGB10_WIDE_EXACT` bits 8 and 64: the shared expert's tasks of the row-group MoE run on the side stream beside the gate and the router, as `DSGB10_WIDE_SH` does for the plain body. Unset it follows `DSGB10_WIDE_SH`; `0` keeps them inside the routed up kernel. The same bits; a value other than 0 or 1 stops the start ([`docs/batching.md`](docs/batching.md#exact-shared-steps)) |
| `DSGB10_WIDE_EXACT_RS=1` | with `DSGB10_WIDE_EXACT` bit 64: the four exact wide FP8 GEMVs write the step's activations once as a tile in the tensor cores' operand order and run the slice-serial kernel (no split-K reduction); the same bits; `0` turns it off. `2` (not a default) chooses per site and step size whichever of the two kernels the kernel test timed faster (past 96 rows every site takes the slice-serial one, as `1` does); the same bits, and each Spark's own choice |
| `DSK_MOE_DOWN=1` | with `DSGB10_WIDE_EXACT` bits 8 and 64: the exact MoE's down projection with a tile's work in one warp and its weights brought into shared memory by bulk asynchronous copies, two blocks an SM; the same bits; `0` turns it off |
| `DSGB10_MOVE_CHECK=1` | the store's move check: when the store moves a conversation's chunks, every moved pair is summed on the device and the rank stops if a pair differs, instead of going on with wrong data; it costs time only inside a move, never in a step. `0` turns it off |
| `DSK_DOWN16=1` | the experts' down kernel of steps of 9 to 16 rows with one warp a tile, no shared-memory fold and no block barrier (`k_moe_down_t16`); the same bits (48 of 48 kernel cases). Steps of 9 to 16 rows -1.0 to -1.2 ms (two runs against the kernel before) |
| `DSK_DOWN128=7` | the exact down kernel past 96 rows in 7 warps a block (form 2): the same bits as the 8-row calls (144 of 144 cases), 25 % faster at 112 and 128 rows; the start line says when it first runs |
| `DSGB10_NARROW_MOE=9` (not a default) | steps of 9 to 16 rows through the router and the wide experts' kernels; the same bits. Off as served: it bypasses `DSK_DOWN16`'s kernel, which saves more (-1.1 against -0.6 ms a step), and the two do not stack |
| `DSGB10_DOWN_NCH=4` | the form of that down kernel: `4` three bulk copies a unit with the up kernel's operand forms, `1` one bulk copy a unit, `3` three copies with the form of the other kernels; the same bits. The kernel test: -13.8 % warm, -11.5 % cold; in serving -1.0 ms of a 64-row step (35.4 to 34.4 ms of down kernel) |
| `DSK_MOE_UPF` (unset: 3) | with `DSGB10_WIDE_EXACT` bits 8 and 64: how the exact MoE's up kernel gives its MMAs their operands; 3 (the default) the whole-word e2m1 expansion and the scale bytes picked by the MMA's selectors, `0` to `2` the earlier steps (for the tests); the same bits ([`docs/batching.md`](docs/batching.md#exact-shared-steps)) |
| `DSGB10_COPY_ROWS=64` | with copy drafting on, a request that decodes alone and repeats text it holds may verify up to 31 (`32`) or 63 (`64`) copy drafts in one step, run as an exact body of the one-session step graph (the arithmetic of a step of at most 8 rows, so the reply's bits do not change). `8`: the steps as before (`32` verifies up to 31). A value other than 8, 32 or 64 stops the start; every Spark must have the same setting ([`docs/batching.md`](docs/batching.md#long-copy-steps)) |
| `DSGB10_COPY_ENTER=N` (not a default) | with `DSGB10_COPY_ROWS`, the match length (8 to 72, default 32) a source needs before the first long step; every long step that was not accepted whole doubles it for the next entry, at most three times |
| `DSGB10_REUSE_EXACT=1` | a reused prompt's remainder of at most `--small-rows` positions takes the prefill path, so the same request sent again gets its first reply bit for bit (as a step it matched only to numerics). A whole prompt that short, and a resume, keep the step. Set in the served settings; `DSGB10_REUSE_EXACT=0` turns it off |
| `DSGB10_PF_DP=1` | a long prompt's attention split by tokens (bonellisystems' design): in Prompt Processing passes of 1,024 tokens or more each Spark computes the attention of its own quarter of the tokens with every head, instead of every token with its own quarter of the heads, so less crosses the network. Same bits. It holds 1,081 MiB more weights a Spark, which with `--pool-free-gib` come out of the store. `0` turns it off |
| `DSGB10_GATE_SEP=1[,LO,HI]` (not a default) | in steps of 2 to 4 rows (LO..HI), a kernel that does nothing runs between the router gate and the MoE, so the MoE's first kernel does not share the SMs with the gate while it streams. Off unless set; same bits |
| `DSGB10_OEA=4,12,9` (not a default; lossy; not recommended) | pico-dgx-ds4's batch-aware lossy MoE re-route: in a step of 9 or more rows holding two or more requests each row keeps its top 4 experts and takes its other 2 from those the step already reads (among its top 12), so shared steps read fewer weights and a reply depends on who shares its steps; one request alone is never re-routed. The dashboard's SPEED PROFILE switch turns it on or off while serving, applied after the step that is running, no restart. Measured on the served build: 16 users +13.2 %, copies +17.5 %, 32 users +15.6 % ([`docs/batching.md`](docs/batching.md#the-lossy-moe-re-route)) |
| `DSGB10_DRAFT_MAX=7` (6 or 7) | the draft pass of a request that decodes alone runs 6 or 7 block rows instead of the model's 5, so a step may verify up to 7 drafts of the draft module; every draft is still verified, so the replies do not change. The rows past the 5 the draft module was trained with have no confidence network: their confidence is the shipped head's logit scaled `A c + B` (`DSGB10_CF_TAIL=A,B`, default 1,0). Unset: the draft pass and the graphs as before; every Spark must have the same setting; the passes over several entries stay at 5 rows |
| `DSGB10_DRAFT_DYN=4` | with `DSGB10_DRAFT_MAX` above 5: the long block runs only after a step that accepted at least L drafts, otherwise the pass of 5 rows; with copy rows on it also does not run while a copy cursor is live at the bonus, so copy rows keep their place. Two bodies in the step graph; unset: one pass of `DSGB10_DRAFT_MAX` rows in every step |
| `DSGB10_HEAD4_C1=1` | the 4-bit draft head serves one-user drafts only; batches use the FP8 copy |
| `DSGB10_CF_MLP=FILE` (a file: no default), `DSGB10_CF_ALPHA=1.0` | the small network that decides how many drafts a step verifies (`tools/stack4/cfmlp_cml.bin`, copied to the same path on every Spark; a start with the variable set and the file missing or of the wrong size stops), and the scale of its threshold |
| `DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1`, `DSGB10_BATCH_TRIM_COST=19,2.9` | the draft count for several sessions ([Drafting](#drafting)) |
| `DSGB10_CERT=1` | greedy rows read a coarse head and the exact head only where the winner can lie (the certified head; sampled rows too, [Kernels](#kernels)) |
| `DSGB10_RING_DIRECT=2` | on one switch every rank writes to every other rank itself, with no relays; leave it out on a cabled ring |
| `DSGB10_RING_RSBAL=1` | pico-dgx-ds4's balanced reduce-scatter: the prefill exchange's reduce-scatter spreads each neighbour's share of the data evenly over the card's two PCIe functions. pico-dgx-ds4's code, switched on in the served settings ([Kernels](#kernels)) |
| `DSGB10_PF_TUNE=hc,small,down` | pico-dgx-ds4's prefill tuning: the prefill kernels' shapes per row count (the split of the hyper-connection step for passes of up to 344 rows a Spark, small-row passes, and pico-dgx-ds4's column-group down kernel from 4,096 rows). pico-dgx-ds4's code, switched on in the served settings ([Kernels](#kernels)) |

`DSGB10_OEA` and `DSGB10_RELAX*` are pico-dgx-ds4's lossy speed settings; they are off unless set and the served settings leave them
out; with either of `DSGB10_RELAX` and `DSGB10_RELAX_P` set the copy drafting learner is off.

### The front-end

```
dsfront serve --listen 127.0.0.1:18890 --api-key-file KEYFILE --engine-socket /path/engine.sock --table-file TABLE \
  --tokenizer CHECKPOINT/tokenizer.json --media-addr 127.0.0.1:18951 \
  --node-stats RANK0:9760,RANK1:9760,RANK2:9760,RANK3:9760 --dashboard-host NAME --fan-tool PATH
```

The served settings are the front end's defaults, so the line above names only what describes one machine. The chat format is
DeepSeek-V4.1-Flash-1017's, rendered and read by DeepSeek's deepseek-recipe on every route; `--model-name deepseek-v4.1-flash-1017` (the name
`/v1/models` lists; the same name with `-ablit` is served beside it), thinking on when a request does not say (`--no-thinking`
turns it off; a request that names no effort gets deepseek-recipe's default, `high`), `--temperature 1.0`, `--top-p 1.0` (DeepSeek's
documented default for this model in thinking mode, [API reference](https://api-docs.deepseek.com/api/create-chat-completion)), `--max-tokens 1048576` and `--front-mib 840` are each the default, and the measurements of this
README are of them, except that they were taken while the top_p default was 0.95. `--tokenizer` is the checkpoint's
`tokenizer.json` (its default path exists only on the machine the front-end was written on, so a start without it fails).
`--api-key-file` makes `/v1` and the dashboard require the key (without it requests are not authenticated), `--listen` is the
address and port (repeat it), `--engine-socket` is rank 0's socket, `--table-file` is where the session table is kept across a
restart (`--table-save-s` and `--table-days` do nothing without it), and `--front-mib` is the cap the front-end watches itself
against: the kernel's resident count of the `dsfront` process, read every 10 seconds (0: not watched). It is the same number as
the engine's `--front-mib` (840 in both), which should be what the front-end holds at most. `--media-addr` is the media worker's
address: the worker script `tools/vision/media_worker.py` listens on 18950 unless given `--port`, and the container's command
uses 18951, which is what the served line names; `service.sh` does not start it.

The front-end serves three APIs on the same port and key (`Authorization: Bearer KEY`, or Anthropic's `x-api-key: KEY`):

| Route | API |
|---|---|
| `/v1/chat/completions` | OpenAI Chat Completions, rendered with the checkpoint's chat encoding (`encoding.rs`, a port of DeepSeek's `encoding.py`) |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages, streamed or whole: thinking blocks, tool use and tool results, Claude Code's deferred tools and tool references, images (URLs or data URLs, through the media worker) |
| `/v1/responses` | OpenAI Responses, streamed or whole: reasoning items, function calls, images. Stateless: each request carries the whole conversation; a `previous_response_id` is not read (ignored, not refused) |

`/v1/messages` and `/v1/responses` go through DeepSeek's [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
(`frontend/src/recipe_routes.rs`): it converts the request and renders its prompt, and its stream processor writes the reply's
events from the generated text. Everything between is the chat route's: the session table, prefix reuse, the engine, stop strings,
the loop guard, images through the media worker. deepseek-recipe's rendering was compared byte for byte with the chat route's on
30 request shapes through its Chat Completions conversion, among them real agent requests of 245,000 to 281,000 characters with 93
tools, and all 30 were equal; for `/v1/messages` the test `messages_render_as_chat_does` holds a conversation's two renderings
equal. What a request does not name follows the served settings, as on the chat route: temperature and top_p (`--temperature`,
`--top-p`), thinking (`--no-thinking`), the output cap (`--max-tokens`). Sampling follows DeepSeek's documented rules for this model
([thinking mode](https://api-docs.deepseek.com/guides/thinking_mode), deepseek-recipe's `resolve_top_p`) on all three routes: with
thinking on the temperature is 1.0 whatever the request names and top_p is at least 0.95 (a lower value is taken as 0.95); with
thinking off top_p is 1.0 and the temperature is the request's (0 is greedy). A value the mode ignores is accepted, not refused, as
DeepSeek's API accepts it; a temperature outside 0 to 2 or a top_p outside (0, 1] is refused with a 400, so top_p 0 is an error, not
greedy sampling. The Responses object echoes the temperature and top_p the request named. In the engine a temperature above 0
samples at max(T, 1e-5), as DeepSeek's reference sampler does ([`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py),
`sample()`), so a very small temperature no longer overflows the sampler. A row whose logits are none of them finite (a numerical
fault) sends no token: the request ends with an error at that row and its conversation is not kept. Any `model` value runs the served model, and `NAME-ablit`
the abliterated one. A web-search server tool in a request is dropped, not run. `count_tokens` counts the prompt the request would
render (system, tools, messages); an image counts as one token there, though once the media worker has read it it takes many rows.

A request the engine will not run is answered as the client's error or as a wait, not as a server fault (500), so clients do not
send it again unchanged: a prompt past the context the engine allows, or one the store cannot hold, is a 400 that says "prompt is
too long: N tokens > M maximum" (`context_length_exceeded` on the OpenAI routes); a value out of range or an image the encoder cannot
take is a 400 `invalid_request_error`; an engine that is stopping, has no room for a larger window or has no image work area answers
503 with `Retry-After`. A stream's headers wait up to a second for the engine's first answer, so a refusal that comes at once gets
its own status; a later one ends the open stream with the route's error event
([`docs/protocol.md`](docs/protocol.md#a-request-the-engine-will-not-run)).

Log-probabilities: on `/v1/chat/completions` `logprobs: true`, with `top_logprobs` 0 to 20, gives each answer token's in
`choices[].logprobs.content` and each reasoning token's in `logprobs.reasoning_content` (DeepSeek's name), whole or streamed; on
`/v1/responses` `include: ["message.output_text.logprobs"]` or a `top_logprobs` over 0 gives the answer's on the output text. They are the
engine's, after the temperature and before top-k and top-p. A tool call's tokens have none, nor does `</think>`.

### Loop Repair

The front-end's loop guard (on by default) cancels a reply that repeats itself: a sentence or a token run over and over, as DeepSeek
models sometimes do in their reasoning ("The final answer. The final answer. ..."). Cancelling alone leaves the client a reasoning full
of the repeated line and no answer. With **Loop Repair** (on by default; `--loop-repair off`, or the LOOP REPAIR switch in the
dashboard's header, kept across restarts) a loop the guard finds **in the reasoning** ends the reasoning instead of the reply:

1. the engine's job is cancelled; what was streamed stays with the client;
2. one more request goes on the same conversation: the prompt, the reasoning the client got, then `</think>`, sampled at top_p 1.0
   (a client's seed becomes a derived one, the same every time), with what is left of the reply's `max_tokens`;
3. its output reaches the client in the same response as the answer (on `/v1/messages` and `/v1/responses` too: `</think>` is fed to
   deepseek-recipe's stream first); the usage counts both parts;
4. an answer that loops, or a loop after the reasoning ended, ends the reply as before (one repair a reply);
5. on the conversation's next turn the looped span is cut out of that turn's reasoning before the model reads it (one sentence repeated
   at least 8 times and making up at least 80 % of the rest of the turn); the client's copy is not touched.

The follow-up goes the way its request went, so only `</think>` and the answer are computed: a text request continues the
conversation the engine holds (it names the entry the engine reported and carries one or two ids); a request with images carries its
whole prompt with its images, as every request with images does (the front-end keeps them from the encoder until the reasoning ends);
against an engine of the older protocol, or when the engine dropped the conversation meanwhile, the whole prompt. Every route,
streamed or whole, seeded or not, and the `-ablit` name take the same path. The dashboard's switch shows the counts since the
front-end started (`repaired`, `still_looped`, `cleaned` in `/dashboard/api/v1/status`).

Measured on a recorded 749,363-token agent conversation whose reasoning looped (10 of its first loops, 10 trials each): ending the
reasoning there answered 100 of 100 at the first attempt, every answer with the tool result's numbers (continuing the looped reasoning
as it was: 35 of 100; a written bridge sentence: 52 of 100). On the next turn, the loop's lines left in the history: 16-17 of 100
looped again; cut out: 0 of 100 (a turn that never looped: 1 of 100). Served, the same conversation (it holds a screenshot, so it takes
the image path) drawn 64 times: none without an answer (10 of 64 with Loop Repair off); the guard fired 10 times and each repaired answer
carried the tool result's numbers as the others did; each follow-up restarted from the engine's live state and computed one or two ids
(58-63 ms at 749,363 tokens).

The idea of ending the thinking when a loop is detected is xCreate's: their Inferencer app's "Thinking Detection", "to stop thinking
loops and gracefully continue the response" (Inferencer 2.2.2).

### The code's defaults and the other options

The defaults in this table are those of a `--mode serve` start, which are the served line above; in brackets, the value of the other modes where it differs. Every other
engine option, including the test and benchmark modes, is in pico-dgx-ds4's [`engine.md`](ds41f-4xgx10-switchless/docs/engine.md); what this
repository changed in the engine is [`docs/engine.md`](docs/engine.md).

| Flag or variable | |
|---|---|
| `--slots N` (32; 1 in the other modes; the code allows up to 64, tested at 32) | lines; with the store, `--big-slots 0` (every line can grow to the whole context) |
| `--pool-free-gib G` (6.3 unless `--pool-tokens` is named; unset in the other modes), `--pool-tokens N` (unset), `--pool-pick smaller\|larger` (smaller) | the store's size: what leaves G GiB of device and of available host memory to the host on every Spark with every outside user of memory at its cap, or a store of N positions, or the smaller or larger of both ([The memory store](#the-memory-store)) |
| `--front-mib N` (840 in the engine's serve mode and in the front-end; at 0 an engine start with `--pool-free-gib` is refused and a front-end does not watch itself), `--media-mib N` (512), `--encoder-mib N` (1,260), `--frame-stage-mib N` (400), `--ids-host-mib N` (1,024), `--pool-slack-gib G` (0.75) | the most each user of memory outside the store may take |
| `--prefill-rows N` (8,192), `--prefill-rows-max N` (16,384; 0: off; not defaulted when `--prefill-rows` is named), `--prefill-loan-low-groups N` (2), `--prefill-loan-high-groups N` (8) | the rows a prefill pass takes with the standing buffers; the rows a pass takes on the lent set (0 or equal to `--prefill-rows`: no lent set); the free groups under which the lent set goes back, and how many free groups above the set's own are needed before it is asked for again ([Long prompts processed 16,384 rows at a time](#long-prompts-processed-16384-rows-at-a-time)) |
| `--grow-ahead N` (131,072) | the output horizon a request reserves |
| `--wait-bound-ms N` (2,000; 0: no turns) | the longest a request goes without a token while others decode. When more requests decode than a step holds, the request longest without a token goes first and a turn ends on the clock so that this bound holds: at 32 users the longest gap is 1.996 s, at 24 users 1.936 s |
| `--slice N` (unset) | a test control: the older turn rule, turns of N tokens (0: no turns). Without it the turn rule of `--wait-bound-ms` runs |
| `--spec-cost C1,dC,Cdraft` (16.06,2.77,2.73) | the one-user gate's prices in ms: a step of one row, each further row, the draft pass; measured on the served step (18.79 ms with the draft pass): code at one user -0.47 % decode time |
| `--kv-split off\|tiered\|max` (tiered), `--kv-split-high N`, `--kv-split-low N`, `--kv-split-after-s S` (0), `--kv-split-budget N` (16; at least 2, one end bookmark), `--kv-split-ride-ms N` (250), `--kv-split-ride-pieces N` (4) | the split cache ([The SSD tier, the split cache](#the-ssd-tier-the-split-cache-and-crash-checkpoints)) |
| `--disk-gib G` (512; 32 in the other modes; 0: no tier), `--ssd-flush-s S` (30), `--keep-days D` (30), `--keep-gib G` (0; the units pass `KEEP_GIB`, 64 here) | the SSD tier: its size at most (each rank offers its free space less 32 GiB), the spacing of crash checkpoints, how long an unused conversation is kept, how much a planned stop keeps; size and expiry live on the dashboard |
| `--table-file PATH`, `--table-save-s S` (30), `--table-days N` (7) (front-end) | the session table's file, kept across a restart so the front-end finds its conversations; how often a changed table is saved, and how long an unused session is kept. The last two do nothing without `--table-file` |
| `--max-ctx N` (4,194,304; 65,536 in the other modes), `--extend on\|off` (on), `--window-idle-s S` (0) | the window: to 4M, whether a conversation may go past 1M (live on the dashboard), after how many seconds with no request of its factor a larger window's memory goes back to the store (0: only when the store needs it) |
| `--engram-cache-mib N` (2,032), `--engram-cache-max-mib N` (16,384), `--engram-cache-min-mib N` (the start size), `--engram-vram off\|on\|require` (on) | the Engram row cache: its size at start, the most and the least it holds, and whether its first slots sit in the display reservation (the engine's user must own the card) |
| `--vision-weights FILE` (engine) | the image encoder's weights; without them the engine answers "this engine has no image encoder" |
| `--media-addr ADDR:PORT`, `--vision engine\|container` (engine), `--vision-addr ADDR:PORT` (front-end) | the media worker the front-end takes pixels from (without `--media-addr` image requests are refused); `container` with `--vision-addr` is the container encoder |
| `--snap-every N` (1,024) | positions between window bookmarks |
| `--kv-split-pass-ms N` (50) | the longest a pass of split commands runs while requests are in flight, at the highest pressure; down to a fifth of it as the pressure falls, 250 ms with nothing in flight |
| `--kv-join-pieces N` (64), `--kv-join-whole-ms N` (250) | the size of one return command, and the estimated time under which a return goes back to back |
| `--copy-mib N` (512) | copy drafting's memory on every Spark |
| `--engram-vram-card PATH` (`/dev/dri/card0`), `--engram-vram-mib N` (2,032) | the DRM device the Engram cache's reservation is made on, and the most it asks for |
| `--listen ADDR:PORT` (127.0.0.1:18890), `--api-key-file PATH`, `--engine-socket PATH`, `--top-p P` (1.0), `--temperature T` (1.0) (front end; the engine's own `--top-p` is a different option, default 1.0) | where the front-end listens (repeat for more), the bearer key it requires, rank 0's socket, and the sampling defaults for a request that names none (DeepSeek's rules apply to them: with thinking on the temperature is 1.0 and top_p at least 0.95, with thinking off top_p is 1.0) |
| `--tokenizer PATH` (no usable default), `--model-name NAME` (`deepseek-v4.1-flash-1017`), `--thinking` / `--no-thinking` (thinking on) (front end) | the checkpoint's `tokenizer.json`; the served name, with `NAME-ablit` beside it; whether thinking is on when a request does not say |
| `--hold-s N` (600), `--no-loop-guard`, `--tokenize-threads N` (8), `--dump-dir DIR`, `--admin-socket PATH` (front-end) | how long a request waits while the engine restarts, then is answered 503 with `Retry-After: 60`; the repetition guard off; tokenizer threads; request dumps for debugging; the supervisor's socket (`service.sh` uses it) |
| `--max-image-rows N` (40,000), `--max-image-rows-in-flight N` (80,000), `--front-image-mib N` (400), `--max-body-mb N` (front-end) | the image limits |
| `--no-prefix` (front-end) | every request sends its whole prompt (token ids kept once, off) |
| `--pscan off\|ext\|all` (all) | the decode index scan split by positions over the four ranks: `ext` in the 2M and 4M windows, `all` in the 1M window too |
| `DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1`, `DSGB10_BATCH_TRIM_COST=a,b` | the draft count for several sessions: the MLP's survival in batch steps, the trim within 16 rows and its step cost, a + b x rows ms (19, 2.9 measured for batch steps) |
| `--node-stats-port N` (engine, 9760), `--node-stats ADDR:PORT,...` (front-end) | each rank's node sampler and where the dashboard reads them; without the second the node-health panel is empty |
| `DSGB10_COPY=1`, `DSGB10_COPY_TABLE=FILE`, `DSGB10_COPY_ADAPT=0` | copy drafting: rows on, the survival table (the same file on every Spark; the learner's starting values), the learner off (it is on with copy drafting) |
| `DSGB10_COPY_DELTA=1` (off by default; rank 0's environment is enough) | with copy drafting on, a request's prompt goes to the Sparks from the first position their copy of its conversation's tokens may not hold, where every request sent the whole prompt (measured for the whole prompt on an earlier build: 12.6 ms a request at 1M tokens, 51.3 ms at 4M). Each Spark rebuilds the copy's lookup table from its own copy with the kernels the whole prompt runs, so the drafts and the reply do not change. Every rank checks its record of the line before the tokens go, and if one does not agree the whole prompt goes on every rank; a conversation on another line than its last, a fork on a line of its own and the first request after a restart send the whole prompt. `2` audits it: `1`'s path runs, then every Spark compares what it left (the length, the tokens, the table) with the whole prompt sent beside it, one `pmirror-audit` line a rank, and the request goes on with the whole prompt's state. The rule, the check on every rank and the setting's name are from pico-dgx-ds4's `0580fe6` by Pico ([`server/pmirror.h`](ds41f-4xgx10-switchless/engine/server/pmirror.h)) |
| `--fan-tool PATH` (front-end) | the dashboard's COOLING AND CLOCK box runs this tool, which is `dgx-fan-fleet` (`status --json`, `set --json PROFILE`, `clock set --json LIMIT`); without it the box is absent |
| `--dashboard-host NAME` (front-end) | a host name the dashboard answers to, besides its own addresses and localhost |
| `--interleave-share P` (40), `--interleave-gap-ms N` (600), `--interleave-whole-rows N` (32,768), `--interleave-push-rows N` (131,072), `--interleave-burst-max-ms N` (1,000), `--no-interleave` | interleaved prefill; all live on the dashboard ([`docs/interleave.md`](docs/interleave.md#settings)) |
| `--ablit FILE` | the abliteration the `-ablit` name serves; the front-end's `--no-ablit-alias` leaves the name out |
| `--max-tokens N` (front-end; 1,048,576) | the output cap for a request that sets none; the default cuts long outputs |
| `DSGB10_NO_GATHER_ALIAS=1`, `DSGB10_ALIAS_CHECK=1` | gathered weights: keep the separate copies, or check every slot's checksum in place |
| `DSGB10_STORE_CHECK=1` | prints the store's digest after each window, state and reservation command; the four ranks' lines must agree |
| `DSGB10_LOG_DETAIL=1` | a serving engine prints its start-up lines, one closing line per request, errors and rare events; with this it also prints the per-request detail lines (restart, turn, joins, images, drafts, the run's line, the chunk pool), the per-step timeline and the spill, checkpoint and split-settled lines. Every mode but `serve` prints them without it; tests and benchmarks that read those lines set it |
| `cmake -DDSGB10_DEV=ON` (build) | a development build: pico-dgx-ds4's step log (`DSGB10_STEP_LOG`), hidden-state dump (`DSGB10_MH_DUMP`), certified-head check (`DSGB10_CERT_CHECK`, `DSGB10_CERT_FORCE`) and `DSGB10_FORCE_NTOP`; a serving build carries none of their code |
| `DSGB10_VMM_POISON=1` | test mode: freed chunks are filled, so a stale read shows |
| `PrefillTuning::upk` (`kUpKernel`) | the prefill up kernel: 1 the producer/consumer one (default), 0 `k_moe_up_p` |
| `DSK_PRE2=<mask>` | the decode GEMVs' second weight batch before the wait: 1 wq_a + wkv, 2 the router gate; 3 (default) both, 0 neither |
| `DSK_AMOE=0` | at one row, the MoE down kernel and the FFN's closing all-reduce keep their 8-row launches (by default they ask for the large-shared carveout and the all-reduce runs 64 threads, so the next weight ring fills during it) |
| `DSK_HIDE2=<mask>` | the weight loads behind the collectives: 2 wq_b on two MMA tiles a warp at 2 to 8 rows, 8 an L2 prefetch behind the draft pass's collectives; 10 (default) both, 0 neither; any other value stops the start |
| `DSGB10_CERT_SAMPLED=0` | with `DSGB10_CERT=1` (pico-dgx-ds4's): sampled rows keep the full head (by default they take the certified one) |
| `DSK_SEL16=1`, `DSK_DOWN_F2=1`, `DSK_DOWN_F3=1` (off by default) | other forms of the expert kernels, each with the served form's bits: the 16-row up kernel with selector MMAs and 16-bit scale loads; the down kernel (`DSGB10_DOWN_NCH=4`) with the shared half-units first, or with a unit's scale groups loaded in one batch. Any value other than 0 or 1 stops the start |
| `DSGB10_L2PF_SKIP=LO-HI[:WINDOWS]` (unset) | a measuring control: the L2 weight prefetch off in steps of LO to HI rows, in the windows listed (1 the FFN's all-reduce, 2 the attention's all-gather, 3 the attention, 4 its all-reduce; none: all four). Unset, the prefetch runs in every step, as served; a prefetch writes nothing the model reads, so the bits do not change; a value that does not parse stops the start. The idea is bonellisystems' (no prefetch in steps of more than 16 rows); here it is a control, not a served rule |
| `DSGB10_RING_ACK_TIMEOUT=N` (14) | the ring's queue pairs' acknowledgement timeout exponent, 1 to 31: a try waits 4.096 µs x 2^N (14: 67 ms, about 0.47 s for all seven tries; 20: about 30 s). A link down longer than that with traffic in flight stops the engine; a larger value rides out a longer outage |
| `DSGB10_RING_REPAIR=1` (off by default), `DSGB10_RING_REPAIR_S=S` (90), `DSGB10_RING_REPAIR_QUIET_MS=N` (1,000) | when a queue pair fails, the four ranks rebuild every queue pair in place and resend what may not have landed, instead of stopping; rank 0 leads the repair over a second, TCP ring. The ports must have been up for the quiet period before traffic resumes, and a rank out of service longer than S seconds stops. It needs the direct ring (`DSGB10_RING_DIRECT=1` or `2`) and the ring statistics off (`DSGB10_COMM_STATS` unset or 0); every rank must have the same setting, checked at the start |
| `--front-now-mib N`, `--encoder-now-mib N` (0) | what the front-end and the image process hold when the engine reads memory at start; 0 takes their whole caps off the store |
| `DSGB10_CKPT_STOP=1` | test only: the engine stops between the ranks' indexes and the server's at a crash checkpoint, to test the recovery |

Other `DSGB10_*` names in the code are test dumps, traces and fault injection (`*_DUMP`, `*_TRACE`, `*_FAIL`, `*_POISON`, `*_BREAK`, `*_SHORT`, `*_SLOW`, `*_OUTSIDE`, `*_TAG`, `PF_*`); the documents in `docs/` and pico-dgx-ds4's `engine.md` name the ones they use.

## The memory store

The GB10 has one memory for the CPU and the GPU, so everything competes for the same bytes: the weights, the conversations'
caches, the images, the Engram row cache, the front-end, the kernel's own page cache. The engine takes the memory that is
not weights as one **store**: a pool of equal chunks, made once at start, the same size on every Spark. The whole account is
in [`docs/store.md`](docs/store.md).

What lives in the store:

- **Conversations' caches.** The compressed KV and index keys of every conversation, in chunks, with a list per
  conversation. Forks share their base's chunks.
- **Restart points.** The snapshots a conversation restarts from (two chunks each, three for the last one).
- **Images.** A request's image rows are taken from the store when it starts, filled as the image is encoded, and given back
  when the request ends, however it ends.
- **Memory lent to the engine's other users.** Whole groups of 64 chunks (178 MiB) lent to the larger context windows
  ([Context to 4M](#context-to-4m)), the Engram row cache ([below](#the-engram-row-cache)) and the image encoder's work area
  ([Images and clips](#images-and-clips)). The start prints one line for each. A borrower gives its groups back when the
  store needs them, and every Spark checks that the memory really moved.

So the Engram cache, the images and the larger windows take their memory from the store and never from what is left to the
host. Everything in the store that no running request uses is cache and gives way to whatever needs room, in one order; a
running request is never taken from ([Requests that wait for memory](#requests-that-wait-for-memory)).

### Memory left to the host (`--pool-free-gib`)

`--pool-free-gib G` is how much memory the engine leaves to the host when it starts. It is a reservation made once, at
start: the store keeps its size while the engine runs, and the engine neither hands memory back nor takes more later.

At start, on every Spark, the engine reads the free memory, takes away G and the most each of its other users of memory may
take, and makes the store from the rest. The Spark with the least decides, rounded down to whole groups, so all four hold the
same store. These are the only users of memory outside the store, each with the most it may take; they can grow while the
engine runs, up to these caps:

| Outside the store | Up to | Set by |
|---|---|---|
| the engine's own heap | 1 GiB | fixed |
| the front-end process (rank 0) | what you give it | `--front-mib`, on the engine and the front-end both (a start with `--pool-free-gib` needs it) |
| the media worker (rank 0) | 512 MiB | `--media-mib` |
| the front-end's output queue (rank 0) | 64 MiB | fixed |
| request frames (rank 0) | 800 MiB | `--frame-stage-mib` (400, twice; a larger request is answered `too-large`) |
| the server's token ids (rank 0) | 1 GiB | `--ids-host-mib` (past it, idle conversations' ids go to files and come back with the conversation) |
| buffers of the split cache and of the state transfer | computed from the chunk size | fixed |
| the kernel's own growth | 0.75 GiB, not enforced | `--pool-slack-gib` |

So with every one of these at its cap, a Spark keeps G free; while they hold less, which is usual, it keeps more. What a
given cluster keeps depends on its machines and on what else runs on them, so the start prints a table: each line with its
cap and what it holds, the store's size, and what each Spark would keep with the store full and every line at its cap. The
start is refused, with the reason, when the store could not hold one conversation of the full window together with the
Engram cache, the largest image request and the largest window, or when one of the engine's own lines already holds more
than its cap; it warns when a Spark would be left under 2 GiB. While serving, each Spark reads its available memory every 10
seconds and rank 0 logs `memory: rank R has X GiB available, under the G GiB left to the host; ...` at each new low under G.
Every 10 minutes rank 0 also prints each rank's heap in use, its own token ids in memory and the available memory, so two lines
an hour apart show where a rank's memory went; under steady traffic rank 0's host memory no longer grows with the number of
conversations served ([`docs/operations.md`](docs/operations.md)).

Without `--pool-free-gib`, `--pool-tokens N` sizes the store by a number of positions instead, and leaves nothing aside by
this rule (no `--front-mib` needed).

## Long prompts processed 16,384 rows at a time

A long cold prompt is processed a number of rows at a time, each a pass over the whole model (a row is one token of the prompt). The
engine's standing prefill buffers hold 8,192 rows. With `--prefill-rows-max 16384` the engine also keeps a second, complete set of row buffers for 16,384 rows, made in
memory the store lends while it is free, and processes a long prompt on it 16,384 rows at a time. A pass of 16,384 rows keeps
its window restart points at the same spacing as before (a pass may hold up to 16 of them, `kMaxSnaps`). The lent set is a
tenant of the store ([Tenants](docs/store.md#tenants): device memory, on demand, the first to give
way), so what each Spark leaves to the host does not change. Rules:

- **A second set, never a grown one.** The standing 8,192-row buffers are made at start and never touched. The lent set is a
  second, complete copy of the row-sized buffers (device arrays and the pinned host buffers of the Engram lookups): 23 groups
  of the store, about 4,065 MiB a Spark. While it is held the standing set idles. No buffer is ever grown or remade in place,
  because the Engram lookups of the next pass write into them between commands.
- **One set for a request, the same on all four Sparks.** Rank 0 picks the set when a prompt's processing starts and keeps it for
  every piece of that request. Prompts with more than 8,192 rows to process use the lent set while it is held; the others use the
  standing one.
- **Taken only when it moves nothing.** After start, the lent set is asked for when the store's top 23 groups (the groups at
  the end of the store, which a take would have to empty) hold nothing in use and the free groups are at least the set's 23
  plus the high mark (`--prefill-loan-high-groups`, 8), so 8 stay free after the take. A conversation is never evicted for it.
- **The first to give way.** When the store's free groups fall under the low mark, the set goes back at the first moment no
  prompt is processed on it, before any cached conversation is evicted for room; a prompt being processed when it is asked back
  finishes at 16,384 rows a pass first. Once the set is going back it is withdrawn only if the free groups rise to the set's groups plus the
  high mark again, so a store hovering at the low mark does not flap between held and given back.
- **A failed allocation is undone everywhere.** If one Spark cannot make the set, every Spark frees what it made, the groups go
  back to the store, Prompt Processing stays at 8,192 rows a pass and the engine does not ask again for 300 s.
- **Off is the engine as it was.** `--prefill-rows-max 0` (or a value equal to `--prefill-rows`) makes no tenant and no
  second set. A kept session saved with one setting is still valid with the other, because outputs are bit-equal at either.

| Option | Default | |
|---|---|---|
| `--prefill-rows-max N` | 16,384 (0: off) | the rows a pass takes on the lent set |
| `--prefill-loan-low-groups N` | 2 | the free groups under which the set goes back |
| `--prefill-loan-high-groups N` | 8 | the free groups above the set's own that are needed before it is asked for again |

Measured on the four Sparks, GPU clock limited to 2,200 MHz, the dashboard open, the served settings; the same build with and
without the loan, each from a clean boot, one run each. Single cold prompts: 9 to 10 % faster from 28K to 1M tokens (1M: 9,357 to
10,276 t/s), 8.6 % at 2.05M (8,391 to 9,112) and 7.2 % at 4.15M (7,005 to 7,509). Token Generation after the prompt: equal
after 1M and 2.05M (104.7 and 105.5, 103.6 and 105.0 t/s, without and with); after 4.15M 103.6 without and 95.8 with, so not
shown to be equal. Beside 4 decoders: a prompt of about 785K tokens got its first token 7.4 % sooner (151.1 to 139.9 s), one of
about 170K tokens 5.3 % later (51.0 to 53.7 s). Bit for bit:
with the loan off, on, and on with the served settings, two cold 150,000-token prompts of 200 tokens each equal the 8,192-row
record (`bit_probe.py`).

Tests, `engine/server/tests`: `prefill_loan_test.py` with the modes `chunks` (a cold prompt processed in the expected number of
passes of 16,384 rows and the start line's 23 groups), `cycle` (conversations fill the store until the set goes back with none of
them evicted first, then are released and the set returns), `asked` (the set is asked back while a prompt is processed, also with the
request cancelled mid-prompt), `fault` (one Spark's allocation refused: every Spark at 8,192 rows a pass, the groups back) and `digests`
(with `DSGB10_STORE_CHECK=1` the four ranks' store digests agree, the loan's commands included); `rows_loan_test` (host, no GPU)
checks the policy as a pure function over its table of cases and fails against a policy that asks whenever numbers are free.

## Context to 4M

A conversation's context grows on its own, from 1M to 2M to 4M tokens, in the middle of the conversation or even of a
response, and the call is not rejected: when the conversation outgrows its window the engine moves it to the next window and
carries on. The rest of this section is how that works.

DeepSeek-V4.1-Flash's rotary scaling is YaRN with a factor of 16, which holds 1,048,576 positions. YaRN's frequency
interpolation depends on the factor, and rotary is applied before a key is stored (the write path runs `kv_norm`, RoPE,
then FP8), so keys cached at one factor are wrong at another. A conversation's cache is therefore valid for one factor
only, and a crossing processes the conversation again instead of re-rotating its keys, which keeps the result equal to a cold
start. One running engine serves 2M and 4M by choosing the factor per request. With `--max-ctx` at or below 1,048,576
every request runs at factor 16 and none of this code path is taken. Reference: [`docs/engine.md`](docs/engine.md#context-past-1m-a-yarn-factor-per-request).

- **A factor per request.** A request runs at the smallest factor whose window holds it: 16 to 1,048,576 positions, 32
  to 2,097,152, 64 to 4,194,304. The factor is part of every cache match key (a continuation, a longest common prefix, a
  fork, a read-back from the SSD, the front-end's prefix index). A step holds rows of any factors, each rotated by its own, so
  requests of every factor decode together; captured graphs are keyed by (rows, context, window level), the level being the
  largest factor of the step's rows. `DSGB10_YARN_MIX=0` (a test control) keeps one factor a run, the factors taking turns
  (`turns_test`).
- **Recompute at a boundary.** A conversation whose next prompt does not fit its window gets a new session, processed from
  the start at the next factor. The replaced session stays as a resident alternate, kept at its own factor, so forks and regenerations
  whose prompts are still under the boundary match it; with a disk tier it leaves the pool at once. An output that
  reaches its window pauses at the last position, the prompt and the output so far are processed again at the next factor (in pieces when other requests decode), and decoding continues from
  the sampled token. Both paths process the tokens again, so the result equals a cold start on the same prompt bit for bit
  (tokens and log-probabilities); nothing is approximated. An output past 4,194,304 ends with reason `context`.
- **Rotary values computed in the kernels.** Factor 16 reads the table built at start. In a prompt pass factors 32 and 64
  compute each cos and sin from (position, factor) with the code that builds the table (`rope_calc.cuh`), which saves tables
  of 0.5 and 1 GiB per rank. In a decode step a row of factor 32 or 64 rotates at two positions only (its own and the one
  before it): the step first writes them, with the same code, into two rows of its own past the table's end (`rope_tail`,
  64 KiB a rank), and the row reads them there through an offset (factor-16 rows: offset 0, the table's own rows). The
  kernels' values equal the table's bit for bit (`rope_factor_test`; `rope_kernels_test`: computed equals table).
- **Selection above 1M.** The dense index scan has two instantiations. At or below 1,048,576 keys it is the scan of a
  1M-window build: the same instructions and bits. Above that a wide path lists selected blocks in segments of 65,536 and
  flushes its packed 16-bit histogram counters every 64 chunks, because a counter holds 65,535 and a 4M scan can
  overflow it (`sel_tests`: selection against a host top-k at 256K, 1M, 2M and 4M).
- **Windows opened on demand.** The engine starts with what factor 16 needs: step graphs and index-scan score buffers
  sized for 1,048,576 keys, so the pool of a `--max-ctx 4194304` start equals that of a 1M start at the same
  `--pool-free-gib`. The graphs and score buffers of factors 32 and 64 (about a GiB of graphs for each, and score buffers
  that grow with the window) are created when a request first needs the factor. Rank 0 broadcasts a window command before the request's first step and every rank sizes the window alike.
  The pool then gives up whole groups of 64 chunks (178 MiB, the smallest set whose slices of all four arrays are whole
  2 MiB physical allocations) from its end: the conversations holding them evict their pieces, least recently used first; the
  allocator and the arrays shrink without moving anything that stays mapped, so factor 16's captured graphs remain valid;
  the freed physical allocations go back to the driver for the new buffers. Idle and paused lines holding one of those
  chunks are detached first; a running request holding one makes the window wait for it. If any rank lacks the memory
  the open is undone on every rank. A window's graphs and buffers are freed, and the pool re-creates its chunks, when
  something is short of chunks and no request needs the window (also by time with `--window-idle-s`, off by default).
- **Extend context.** `--extend on|off` (live from the dashboard's ALLOW 4M CONTEXT switch, in its header) turns growth past 1M on or
  off; off keeps the 1M window and refuses longer requests.

Measured on four GB10 through the front-end, the engine as served (`--max-ctx 4194304`): one conversation,
a cold prompt of Python source asking for a long answer, then 256 tokens of greedy output.

| Prompt | Window | Prompt Processing, cold | Token Generation after it |
|---|---|---|---|
| 1M tokens | 1M (factor 16) | 98.1 s (10,196 t/s) | 114.6 t/s |
| 2.05M tokens | 2M (factor 32) | 225.4 s (9,096 t/s) | 103.9 t/s |
| 4.15M tokens | 4M (factor 64) | 553.0 s (7,504 t/s) | 97.4 t/s |

A crossing costs one Prompt Processing pass over the whole conversation at the new factor; through rank 0's socket, one
conversation of real text took about 115 s to cross from 1M into 2M and about 256 s to cross from 2M into 4M (measured on the earlier build, before prompts were processed 16,384 rows at a time). At or under 1M, outputs
are bit-equal to a 1M-window build, PP is equal and the TG median differs by -0.6 %, inside
the bench's spread. A 1.1M request at factor 32 is bit-equal to a build with whole-window tables.

Tests, `engine/server/tests`: `factor_test.py` (a 1.1M request at factor 32; a crossing equals a cold start bit for bit; a
crossing in mid-output; extend off refuses past 1M), `kept_factor_test.py` (two phases around a restart: a 1.1M
conversation at factor 32 and a 20K one at factor 16 each restart from their kept state, equal bit for bit),
`lazy_window_test.py` (a 4M start's pool equals a 1M start's; the window opens, closes back exactly and reopens),
`needles_boundary.py` (needle retrieval across the 1M and 2M boundaries).

## The SSD tier, the split cache and crash checkpoints

The disk tier as a mechanism is pico-dgx-ds4's: each rank writes its own file on its own NVMe, opened `O_DIRECT`, sized to the
smallest rank's offer of free space less 32 GiB and at most `--disk-gib` (32; 0 turns the tier off), with pinned staging
and a writer thread; kept sessions across a planned stop (`--keep-gib`, 0: none) are pico-dgx-ds4's too. What the tier stores here
is the piece, and it is written as each Spark's own quarter. Reference:
[`docs/split.md`](docs/split.md) and [`docs/engine.md`](docs/engine.md#the-disk-tier-piece-by-piece)
(the disk tier, piece by piece).

### Quarter images, written in the background

A piece is a cache entry (one chunk's four slices) or a bookmark (window or end). Each Spark writes only its own quarter of
a piece, on a second
CUDA stream, and never waits for it. A decode step, a prefill chunk or an admission shares no stream with it, and nothing
is written on a request's path. The images are queued when nothing is in flight (an idle command of `--kv-split-budget`
pieces, 16) and, inside a decoding run, by a ride: one bit of the step's control word, one host all-gather and the store's
bookkeeping between two steps, at most every `--kv-split-ride-ms` (250) and `--kv-split-ride-pieces` (4) pieces, 64 when
the store is short. Nothing is done between a prompt's chunks, at an admission, at a request's end or when a line is let go.
The four Sparks agree each command's budget and queue the same images, and each settles only up to the slowest of the four
image streams, so nothing is marked early anywhere.

A piece is **plain** (no image yet), **clean** (its quarter image is on the SSD and the chunk still holds the same bytes) or,
in the split modes, a **ghost** (the conversation says "on the SSD"; the chunk is free and its bytes are intact). A piece
goes stale only where its conversation writes again (a cut, a drop, a cold start, a turn's write into an entry, a bookmark
taken again), and exactly those images are cleared. Each image carries a checksum, checked at read-back; a mismatch cuts
the conversation below it.

### The split: a mark

`--kv-split off|tiered|max` (default `off`; `cache` is a name for `max`).

- **`off`** writes the images but marks nothing: a conversation keeps its chunks until a take evicts them, and a chunk
  with an image is given back with no write.
- **`tiered`** and **`max`** also **mark** a conversation that is on no line and has no request in flight: every clean
  piece becomes a ghost. The mark is host bookkeeping, with no device call, no copy and no stream. To the rest of the
  engine a marked conversation is a conversation on the SSD whose chunks are free. `tiered` rides only while the chunks that
  can be given back without a write are under `--kv-split-high` (default: the larger of 256 MiB and 1/16 of the store, in chunks,
  printed on the start line), so on a store that is not short a run's steps are untouched; `off` images by the same rule and marks nothing; `max` rides
  whenever images are pending.
  In every mode a request that waits for clean chunks makes the imager ride. `--kv-split-after-s` (default 0) is the idle age
  before a conversation is imaged; `--kv-split-low` (default: half of the high mark) is the mark under which a ride queues 64 pieces.
- **A return.** A ghost nobody took comes back with no read and no exchange: the conversation names the same chunk again.
  A ghost something took is read back: the four Sparks each read their quarter from their own SSD and exchange them (on a test
  build of the split cache, 64 pieces in 28.7 to 29.4 ms, about 0.46 ms a piece). RAM holds a conversation whole or not at all; the
  four-fold saving is on the SSDs, where each Spark keeps a quarter. A return that finds no room while others decode waits for
  the pool as a queued prompt does: the decoders run meanwhile, arrivals are held back so they do not take the room, and past a
  bounded wait it is read at once; with nobody decoding it is read back to back ([`docs/split.md`](docs/split.md)).
- **Eviction never writes.** Under pressure the allocator takes clean pieces only, last piece first (the end bookmark, then
  window bookmarks from the latest, then cache entries from the latest position down), and admission counts only chunks
  whose images exist. A take that still finds only plain pieces writes the piece's image first and waits for it
  (`image_waits_total` in STATS, which stays 0).

Tests, `engine/server/tests`: `split_test.py` (cases for the imager, the return, the wait, the reader), `split_pace_test.cpp`,
`split_return_selftest.py`, `split_wait_selftest.py`; `engine/model/tests`: `store_core_test.cpp` (the host core, with its
controls), `quarter_test.cu` and `quarter_map_test.cpp` (a quarter made on a second stream beside a busy one is byte-equal to
the as-built image).

### The SSD tier's size and expiry

The size limit and `--keep-days` (30) change live from the dashboard's ENGINE SETTINGS box. A larger size grows every
Spark's file while the engine idles, as far as each Spark's free space less 32 GiB allows (the ranks agree on the smallest
offer, so all four stay alike); a smaller size gives up the images past the new end and cuts the file, so the disk's space
comes back at once. Measured on four GB10: a live grow from 512 to 768 GiB, with the file sizes read back on each Spark. The
space is a pool of 64 KiB blocks and every rank runs the same operations on it, so images land at the same offsets.

### Read-back

A request whose conversation or fork base has a piece only on disk brings it back before it plans its restart: entries from
the first position, then the end bookmark, then window bookmarks from the latest, as far as the store has room. A
conversation coming back from the SSD is admitted on what it needs (the lists not already in the store or the lists on the
disk, whichever is more), not on a sum that counted its lists twice; the read-back stops when the store is full, and a
waiting request is rescued in three steps (its own window bookmarks, a fork without its base, an error with the numbers).
Measured on four GB10: a conversation evicted and read back is bit-equal at its restart point. With a 256 GiB tier, read-back ran
at 4.0 to 4.7 GB/s, so a 1M-token session (about 0.9 GB a rank) reads back in about 0.2 s, estimated from the rate, where
Prompt Processing of a cold 1M-token prompt takes about 97 s ([Context to 4M](#context-to-4m)). With `--keep-gib` 64, the next turn of a 64K-token
conversation after a planned restart takes 0.23 s instead of 6.55 s cold, bit-identical (`kept_test.py`, from pico-dgx-ds4's engine:
four turns across the stop and start). Kept sessions belong to the engine that wrote them: a start with another engine
binary, other weights or other options, paths included, reads none of them and starts empty. The kept index is
`DSGB10K5`: an index of another layout is not read and the engine starts clean. Tests, `engine/server/tests`: `ssd_test.py`,
`disk_test.py`, `disk_full_test.py`, `squeeze_test.py` and `fork_test.py` with `DSGB10_VMM_POISON=1`.

### Crash checkpoints

While nothing runs and the tier has changed (at most every `--ssd-flush-s`, 30 seconds), the engine saves the idle lines'
conversations as a planned stop does: every rank writes its index and the server its histories, under one generation, and
the images an index names are held until the next. A checkpoint also images the end bookmark it makes, so from the first
checkpoint after a turn a crash restarts the conversation where it stood, its last reply kept; a crash within one `--ssd-flush-s`
of the turn restarts it at its prompt's end, and the reply's positions are computed again. A damaged piece cuts its conversation at
the same position on every rank (an allgather of the first bad position). The front-end saves its conversation table when it changes
(`--table-save-s`, 30; atomic, off the request path; a busy conversation is saved as its last finished turn).

Measured on four GB10 by killing rank 0 (SIGKILL) and letting the service manager restart it: every conversation idle at the last checkpoint answers bit-equal to the reference, and
after SIGKILL of the front-end the next turn reuses its cache. A checkpoint runs only while idle. In this repository, `kept_test.py` (pico-dgx-ds4's) runs its two phases around a planned stop
and compares the turns bit for bit, and the front-end's table has cargo tests.

## Images and clips

The engine can take images and video in a chat request. The model's own vision encoder runs inside the engine, split over the
four Sparks like the rest of the model, and what it makes goes straight into the conversation's chunks of the store, so nothing
has to cross the fabric afterwards. A small **media worker** opens the images and the video clips and turns them into pixels; it
holds no model and uses no GPU. To turn this on, start the engine with `--vision-weights` and give `dsfront serve`
`--media-addr` (the media worker); without `--media-addr` image requests are refused. Reference: [`docs/vision.md`](docs/vision.md)
(where each part of vision runs and the path of an image or a clip from the client to the first token) and [`docs/media.md`](docs/media.md)
(the media worker, the request frame and the engine's encoder).

```
client --image_url / base64 / video_url--> dsfront --> media worker (127.0.0.1, container, no model, no GPU)
                                                        <-- padded pixels, rows, hash and grid per image --
dsfront --one request: the prompt, the pixels--> engine rank 0 --> ranks 1-3
engine: the tower on four ranks (bf16 tensor-core GEMM, dense attention) --> rows in the request's store chunks
```

- **Pixels in the request.** `dsfront serve --media-addr HOST:PORT` (with `--vision engine`, the default) fetches and decodes
  the images through the media worker and sends their pixels in the request. The engine checks the frame before it keeps
  anything (at most 1,024 rows an image and 9,216 patches); an image over the worker's pixel limit is answered 413 and
  never reaches the engine. An engine started without `--vision-weights` answers "this engine has no image encoder". Image rows
  a request sends already encoded (bf16) are refused with a 400 when any value is not finite, before anything runs: one inf or NaN
  would turn every later position into NaN through attention.
- **The encoder's weights.** `--vision-weights FILE` (each rank's own quarter of the tower, made by
  `dsw_convert --vision` from the checkpoint; the four files are checked to be one set). They are loaded before the store is
  sized, so the memory left to the host accounts for them.
- **The work area.** The encoder's buffers are a tenant of the store: device memory, two groups (356 MiB), taken once at
  start and held while the engine runs. If any Spark cannot give it, all four serve text and answer a pixel request with a
  503 until the next start.
- **Paced beside the decoders.** An image is encoded in units sized from the measured step, so a decode step is never held
  longer than the interleave gap (`--interleave-gap-ms`, 600). One image's blocks never interleave with another's; a text
  request is never held. With nobody decoding, images are encoded back to back. Four ranks compare a sum of each image's
  rows, and a difference ends the request with an error.
- **Held for a resume.** A request's rows stay in the store while it runs, so a resume (a paused request, a restart inside an
  image) reads the rows it holds and encodes nothing again.
- **Limits.** Up to 100 images across all messages of a request, clips' frames included; `--max-image-rows` (40,000 rows;
  `dsfront serve` sends its own with each request and the worker's `--max-rows` is the same default, the lower applies) and `--max-image-rows-in-flight` (80,000 across requests; a request that does not
  fit is answered 429 with `Retry-After`); the worker reads images up to 40,000,000 pixels and fetches up to 32 MiB each
  (`--max-image-pixels`, `--max-bytes`); `--front-image-mib` (400) counts the pixel bytes a request holds in the front-end;
  the JSON body limit is 64 MiB (`--max-body-mb`).
- **Clips.** `video_url` parts (a public http(s) URL or a base64 data URL) are sampled to up to 32 frames by default
  (`max_frames` 1 to 100), uniformly from the start through the end, each frame at most 768x768 with its timestamp, in a
  separate process with a 60-second limit (`--video-timeout-s`); clips are limited to 128 MiB (`--max-video-bytes`). Frames
  count as images against the 100 and the row cap. Audio is ignored.
- **The worker's container.** `tools/vision/Dockerfile.media-worker` (build line in its header; the setup's media-worker section runs it): Python, Pillow, numpy and PyAV pinned by hash, no
  PyTorch, running as an unprivileged user on 127.0.0.1; image decoders and the video demuxer stay out of the engine's
  process. Its memory cap is `--media-mib` (512) on the engine's start table.
- **Image conversations.** Images are keyed by content hash and place in the prompt, and the encoder's kind is part of the
  hash. A session is reused only if every image in the shared prefix is identical (a changed image is not reused), so a later
  turn of an image conversation processes only its new tokens.
- **The container encoder.** `--vision container --vision-addr HOST:PORT` uses pico-dgx-ds4's encoder container (`tools/vision/vision_encoder.py`,
  PyTorch) instead; its cap is `--encoder-mib` (1,260).

Measured on four GB10 through the front-end's API, eight users decoding and one image request among them, medians of five
runs, the engine's encoder against the encoder container (two builds of this engine; [`docs/vision.md`](docs/vision.md#measured)
says which): one 768 x 768 image's first token after 0.443 s against 0.737 s; 32 frames of 768 x 768 sent as one request, first
token after 10.20 s against 12.56 s, with the users' longest pause 0.58 s against 2.01 s; for one image their longest pause was
0.51 s against 0.33 s, inside the 600 ms gap. Every image the four ranks encoded was byte-equal to the unsplit run. On one Spark
with the engine stopped, a rank's share of the 32-block tower took 12.8 ms for a small image and 141.8 ms for a large one (1,521
to 9,189 patches, `bench_vit`). On an earlier build that encoded with the container, the second turn of an image conversation
took nearly all of its prompt from cache and started in 0.25 s (the first turn, cold: 1.40 s; through the front-end).

Tests: `engine/vision/tests` (`vit_test`: the split tower against the unsplit run in bytes, with ten deliberately wrong builds;
`vit_ring_test`, `vit_gather_test`, `bench_vit`), `engine/server/tests/vit_engine_test.py`, `vit_sched_test.cpp`,
`pixels_test.cpp`, `pixel_client.py`, `image_store_test.py`, `img_rows_test.cpp` (`engine/model/tests`),
`tools/vision/test_media_worker.py` (the grid and the pixels equal the checkpoint's reference), `test_video_frames.py`,
`test_video_errors.py`, `test_encoder_limits.py`, `smoke_100.py` and `smoke_video.py` against a running endpoint (they need the front-end's `--media-addr` and its API key).

## The Engram row cache

The model's two Engram tables are n-gram embedding tables, sharded across the ranks and kept on each rank's NVMe
(pico-dgx-ds4's [`engram.md`](ds41f-4xgx10-switchless/docs/engram.md)). A hot-row cache (`RowCache`, `engram/rowcache.h`; 264-byte rows)
keeps recently used rows in host memory; an insert writes a row, a hit reads one, and only the CPU worker touches it.

**A tenant of the store.** The store is sized without the cache. At start each Spark lends the cache whole groups of 64
chunks (178 MiB each), and the cache's block is committed and populated over those same bytes as plain host memory, so the
bytes the cache holds are bytes the store gave up, never memory taken from what the host keeps. A proof on every
Spark compares the pool's handles and the box's available memory before and after (the tolerance is the larger of a
measured null and 256 MiB); a failed hand-over leaves the cache empty and the engine serving, and is tried again.

- `--engram-cache-mib N` (4,096): the size asked for at start. `--engram-cache-max-mib` (16,384) is the largest the engine
  will ever hold; `--engram-cache-min-mib` (default: the start size) is the floor the cache gives way down to.
  `--lend-null-mib` (0) is the proof's null reading, in MiB, for tests.
- **Live size.** The dashboard's ENGRAM CACHE SIZE (2,032, 4,096 or 6,912 MiB) resizes it while the engine serves. The
  store lends or takes groups back at a run boundary, when no step is running. A size the store cannot lend is cut to what
  fits (the room keeps one conversation of the longest window `--max-ctx` allows, plus each allowed window's groups); a
  size that failed is not tried again for five minutes unless the setting changes.
- The ENGRAM CACHE and LENT OUT tiles of the dashboard show the size, the groups it borrows, the hit rate over the last
  minute and the evictions.

**The display reservation.** The GB10 has no separate video memory: CPU and GPU share one pool of system memory. This option
uses the firmware's display reservation, about 2 GiB of system memory set aside for a display that a headless Spark never
uses and that `MemAvailable` does not count. A DRM dumb buffer created on `/dev/dri/card0` (`CREATE_DUMB`, width 4096, 32
bits per pixel, at most 2,032 MiB, lower in 16 MiB steps) is that memory, and `MAP_DUMB` plus `mmap` give the CPU a mapping
of it (`engine/engram/display.{h,cpp}`).

What this memory can hold was measured on a Spark. The CPU mapping is write-combined: writes post, reads go to the device
uncached and are far slower than ordinary memory. A GPU kernel reading the buffer through `cuImportExternalMemory`
reads it uncached too, so no weights or KV go there. `O_DIRECT` transfers into or out of the mapping fail with `EFAULT`,
so the disk tier's staging cannot use it. Only memory the CPU alone touches fits: the cache's slot array. With
`--engram-vram on` the cache's first slots, up to the reservation's size, are in the mapping and the rest in ordinary
memory under one slot numbering; the CLOCK index stays in ordinary memory.

`--engram-vram off|on|require`: off (the default) never opens the card. Otherwise, before the store is made, each rank
opens the card, refuses when a display output is connected (a screen uses the reservation), makes the largest buffer it
is given up to the cache's size, and all ranks use the smallest size. If any rank cannot, all keep the cache in ordinary
memory and print one start line saying why; `require` stops instead. The engine's user must own `/dev/dri/card0`. The
buffer and mapping are released at exit.

Measured on four GB10 through rank 0's socket after an engine start, one conversation, real text, 4 lines, with `on` and
with `off`: PP and TG at 24K, 1M, 2M and 4M within 0.6 % of off, so the slower reads of the write-combined
mapping do not show; outputs are bit-equal. With `--engram-cache-mib 2032` and `--engram-vram on` the whole cache sits in
the reservation and one group (178 MiB) leaves the store for it: the start line reads "Engram cache 0 -> 2032
MiB: 1 groups (178 MiB) left the pool", the block 134 MiB resident and 100 % in huge pages.
Tests: `engine/engram/tools/rowcache_test.cpp` (the split cache equals an all-ordinary cache through inserts, hits and
evictions; the refusals), `engine/server/tests/engram_vram_test.py` (placement, bit equality),
`engine/server/tests/engram_lend_test.py` and `engine/model/tests/lend_test.cpp` (the hand-over, its proof, the resize).

Each pending set of Engram look-ahead lookups carries its unit and the token epoch it was hashed from, so only its own
conversation uses it, also when its prompt is cancelled between chunks (`lookahead_test.py`). Each unit's token history for
the n-gram hash is kept as a window: the prompt in flight whole, then trimmed at command boundaries to its last 4,096 ids.

## Drafting

The engine checks several tokens in one step when it can guess them in advance. Every guess is verified by the model before
it counts, so the output is the model's own. The guesses come from three places:

- **The model's draft heads** (DeepSeek's DSpark drafter, as dsgx10 runs it), with pico-dgx-ds4's confidence network, a small
  learned model that estimates how likely each drafted token is to be accepted; that estimate decides how many drafts a step
  checks.
- **Copy drafting.** Coding-agent output repeats text already in the conversation: edits quote the old code and tool calls
  repeat paths. In an offline count over 40 recorded coding-agent sessions (users' data, not shipped; 4.68M output tokens), 31.1 % of the output tokens sat in runs of 8
  or more that a copy of the conversation predicts. When the conversation's last 8 tokens appeared earlier, the tokens that
  followed their latest earlier appearance are offered as up to 7 extra drafts after the draft heads' own. How many of them are
  worth checking comes from a small table of how often copies of each length turn out right: the engine's built-in table, or a
  table file named with `DSGB10_COPY_TABLE`. The table is only the starting point (`DSGB10_COPY_ADAPT=0`
  makes it the whole rule; it is off by itself beside a relaxed accept, `DSGB10_RELAX` or `DSGB10_RELAX_P`): the engine counts, on every Spark alike, how many copied tokens were accepted after matches of each length
  and follows its own counts, and each conversation gets a quick correction on top, so one whose copies keep failing does
  not make the engine trust everyone else's copies less. The matcher runs on the GPU inside the step and is
  identical on every Spark. On by default (`DSGB10_COPY=0` turns it off); `--copy-mib` (512 MiB a rank) is its working memory, counted by
  the store's sizing.
- **Drafting for several users at once.** When several users share a step, the same learned estimate decides how many of
  each user's drafts to check: drafts are added in order of expected accepted tokens per millisecond of added step time, and
  the rest are dropped (`DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1`, with the step-time cost `DSGB10_BATCH_TRIM_COST`; in the
  served settings, `0` turns each off). A step of 4 or more sessions drafts them in one pass (`DSGB10_DRAFT1`).
- **Deeper drafts for one user.** A request that decodes alone checks up to 7 drafts of the draft heads in a step
  (`DSGB10_DRAFT_MAX=7`); the long block runs only after a step that accepted at least 4 (`DSGB10_DRAFT_DYN=4`). Code at one
  user decodes 3.7 % faster, chat is unchanged. The one-user gate prices a step from the measured step, `--spec-cost`
  16.06,2.77,2.73 ms.

Reference: [`docs/batching.md`](docs/batching.md#copy-drafting).

Measured on four GB10 from a clean boot, GPU clock limited to 2,200 MHz, the dashboard open, the engine as served. The first
two rows were measured on an earlier build with a copy table fitted from real traffic: the first row's decode rate read from
rank 0's own log (`tools/engine_rate.py`), the second row's the bench client's totals, the mean of each case's runs; the third
on a later build with the built-in table, timed by the bench client, so its agent-edit speeds do not compare with the first
row's.

| | With | Without |
|---|---|---|
| Copy drafting: agent edit sessions one at a time (`bench/editbench.py`, pico-dgx-ds4's bench; temperature 1.0) | 141.1 t/s, 3.63 drafts accepted a step | 136.2 t/s, 3.34 drafts accepted a step |
| Drafting for several users: 2 to 5 sessions on three sets of coding prompts (`tools/gate/bench_seeded.py`, temperature 1.0) | on average +0.8 % over twelve combinations of session count and prompt set, inside the bench's spread; from 5.3 % slower to 9.6 % faster | |
| Copy drafting that learns from the traffic, against the table alone: one user, 16 users, 16 copy-friendly users, agent edit sessions (same build, a clean boot each) | every bench within 1.5 % of the table alone (one user 83.1 / 145.8 against 82.9 / 146.6 t/s; agent edit sessions 116.5 against 116.0) | |

The first row's difference (3.6 %) and the second row's average are inside the 4 to 5 % spread between two boots of this bench. Prompts with nothing earlier to copy run as
without copy drafting. With greedy decoding one session's output is bit-equal with and without either feature; sampled output
keeps the model's distribution, since every draft is verified. With several users drafting together, the output depends on
how positions are grouped into steps (pico-dgx-ds4's [`stack4.md`](ds41f-4xgx10-switchless/docs/stack4.md)
and [`wide64.md`](ds41f-4xgx10-switchless/docs/wide64.md)) unless the steps are exact, as they are in the served settings
([Exact replies](#exact-replies)). Tests, `engine/model/tests`:
`copy_match_test` (the matcher against a plain reference), `copy_kernel_test` (device equal to host, bit for bit),
`spec_batch_test`.

## Every user in the step

Decoding users share each step. A step holds up to 32 sessions and up to 128 rows (a row for each session and the drafts the
step verifies), so with the 32 served lines every decoding request rides every step and nobody waits for a turn. Reference:
[`docs/batching.md`](docs/batching.md#every-session-in-the-step).

- **Rows.** The engine takes a step of 17 to 128 rows through the prefill GEMMs when the drafts pay for it, by the cost model
  `DSGB10_WIDE_COST`, from 3 sessions up (`DSGB10_WIDE_S`). A body of 64 / 80 / 96 rows costs 139.5 / 165.1 / 185.8 ms. 16 / 32
  users' Token Generation runs at 377.3 / 443.7 t/s against 371.4 / 378.1 t/s with steps of 64 rows (+1.6 / +17.4 %). Steps of 97 to
  128 rows (the build's default limit): code at 32 users +6.3 to +7.6 % against steps of 96 rows (tokens a wall
  millisecond, three runs), 24 users +0.6 to +1.5 %, chat within 0.5 %; the replies are the same ([`docs/batching.md`](docs/batching.md#steps-of-up-to-128-rows)).
- **Sessions.** Up to 32 entries a run, with draft-pass bodies for 1 to 32 entries. 16 / 24 / 32 users decode 371.1 / 386.9 /
  382.0 t/s against 371.4 / 378.8 / 378.1 t/s with 16 entries.
- **Turns.** When more requests decode than a run holds, or they differ in window, the request longest without a token decodes
  first (of equals, the one that waited more recently), and a turn ends on the clock: when the request longest without a token
  would pass `--wait-bound-ms` (2,000) before its next token. A seat freed inside a run is refilled when that pays, and a pause
  keeps the tokens of the step already queued. `--slice N` is the test control that runs the older rule, turns of N tokens. With
  24 users (steps of 16 entries) the rule gives 357 against 322 t/s and a longest gap of 2.16 against 5.73 s; with the margin
  rule and up to 16 sessions a step the longest gap was 1.996 s at 32 users and 1.936 s at 24, inside the bound; with every session in the step the steady-state gap is 0.14 s at 24 users and 0.26 s at 32.
- **Exact.** Every text is equal alone and in the shared steps at 17, 21, 24 and 32 sessions ([Exact replies](#exact-replies)).

## Exact replies

A greedy request, or a sampled one with a seed, gets the same reply bit for bit however the engine serves it. A seeded draw is
keyed by the seed and the position, so equal logits give the same tokens; the proofs below are greedy, with every token's
log-probability compared bit for bit.

pico-dgx-ds4 gives a request that runs alone the same bits every time. A request beside others rides steps of 9 to 64 rows,
where a row's values are added in other orders than in a step of 1 to 8 rows, and pico-dgx-ds4's served settings add a lossy
MoE re-route (`DSGB10_OEA`) to those steps: a reply's wording then depends on who shares its steps (its CHANGES.md: the same
build run twice with 16 closed-loop clients gave 33 of 103 replies equal). Its exact row-group kernels (`0580fe6`) serve only the
copy steps of a request alone (`DSGB10_EXACT_SOLO`). This repository leaves the re-route out and serves exact shared steps:

| | How | Measured, test |
|---|---|---|
| A request beside others | Six settings served (`DSGB10_NORM_EXACT`, `DSGB10_WIDE_EXACT=95`, `_MT=2`, `_SH`, `_RS=1`, `DSK_MOE_DOWN`, with the down kernel's form `DSGB10_DOWN_NCH=4`): every row of a shared step of up to 96 rows is computed with the arithmetic of the 1 to 8-row kernels. Three new pieces (the shared expert on the side stream, the FP8 GEMVs on an activation tile in the MMA's operand order, the MoE's down projection with bulk copies) and the up kernel's whole-word unpack made the exact body as fast as the plain one | 17, 24 and 32 sessions each alone, then all together, with the served defaults alone: every text equal, 0 differing positions, every log-probability's bits compared (16 sessions, three repeats: 48 of 48); on the build with steps of 64 rows, a 64-row step 144.84 / 145.46 ms against the plain body's 148.50 / 148.86 ([`docs/batching.md`](docs/batching.md#exact-shared-steps)) |
| A wrong read found on the way | A GEMV launched by programmatic dependent launch read its first scales with `ld.global.nc`, which ptxas placed above the dependency wait: now and then it read the previous call's scales, so a request beside 15 others got other bits. It reads with `ld.global.ca`, and a checker fails any kernel of a build that reads its predecessor's output before the wait | the 16-session check; `engine/tools/sass_pdl_check.py` on every build (target `sass_pdl_check`), its host test `sass_pdl_check_test` |
| 9 to 16 rows | The separate RMSNorm launches add a row's squares in the fused kernels' order (`DSGB10_NORM_EXACT`); the 16-row kernels already give each row an 8-row call's bits | `test_kernels "" rg` and `rows16`: each row equal to an 8-row call |
| The same request sent again | pico-dgx-ds4's `DSGB10_REUSE_EXACT=1`, served: a reused prompt's short remainder takes the prefill path | `serve_test.py --reuse-exact`: a regenerate equals the first reply bit for bit |
| A long prompt beside decoders | Processed in pieces between the decoders' steps | tokens and log-probabilities of its run alone, with cancels and image prompts ([Interleaved prefill](#interleaved-prefill)) |
| A conversation that outgrows its window | It is processed again at the next YaRN factor instead of its keys being re-rotated | `factor_test.py`: a crossing equals a cold start, tokens and log-probabilities ([Context to 4M](#context-to-4m)) |
| Back from the SSDs, a restart or a crash | The conversation's cache is written out and read back as it was computed | read back bit-equal at its restart point; `kept_test.py` across a planned restart; after SIGKILL of rank 0 every conversation idle at the last checkpoint answers bit-equal ([The SSD tier](#the-ssd-tier-the-split-cache-and-crash-checkpoints)) |
| Copy drafting and the store | Drafts are verified rows of the same kernels; forks and the chunk pool change where the cache lives, not its values | greedy output bit-equal with and without copy drafting; outputs bit-equal to fixed per-line slot memory ([Drafting](#drafting), [The shared KV chunk pool](#the-shared-kv-chunk-pool)) |

Exact shared steps cost nothing measurable: 16 users 357 to 358 t/s against the plain body's 351 to 362 (measured before the up
kernel's whole-word unpack, which made the exact step shorter still). Each setting turns off with `0` for a comparison (every
Spark the same). Against pico-dgx-ds4's lossy MoE re-route the price is real: with it on, the same build gives 16 users 494.2 t/s
of code (418.7 exact), copies 552.9 (460.2), 32 users 611.5 (528.3) (TG). It is off as served and not recommended (a reply's text then depends on who shares its steps); the dashboard's SPEED PROFILE switch
turns it on for whoever prefers throughput to the same bits, at the next moment no request is in flight
([`docs/batching.md`](docs/batching.md#the-lossy-moe-re-route)).

## Interleaved prefill

Prompt Processing in one piece stops every decoding session for its whole duration: about 20 s for a cold 200K-token prompt
(the interleave tests below, synthetic token ids, four GB10). Interleaved prefill processes a prompt in pieces between the decoding
sessions' windows, counting its rows to compute after what its session, fork base or SSD tier gives back: with nobody decoding,
one with more than `--interleave-whole-rows` (32,768); beside decoding sessions, one whose whole read would not fit
`--interleave-gap-ms` (about 3,900 rows beside four sessions), so nobody decoding waits longer than the gap for a lone prompt.
Prompts that arrive together (a burst) are read whole, so the users who sent them decode together in wide steps. Reference:
[`docs/interleave.md`](docs/interleave.md).

- **Piece size follows the gap.** A piece of R rows takes about k x (76 ms + 0.092 ms x R) on the device (k a running
  correction from timed pieces). The piece is the largest multiple of 1,024 rows whose time plus one decode step fits
  `--interleave-gap-ms` (600): 5,120 rows with one session decoding, 4,096 with 16. The decoders' step is the last run's measured
  step, carried to the number of decoding sessions (143 ms at 16 decoders until a run is measured): a prompt of about 170K tokens beside 16
  decoders gets its first token 8.8 % sooner (94.2 to 85.9 s), the decoders' Token Generation runs 4.9 % faster, their longest silence while answering 0.54 to 0.57 s.
- **Window follows the share.** After a piece of T ms the decoders get T x share / (100 - share) ms of decode
  (`--interleave-share` 40, so 0.67 x T), at most `--interleave-burst-max-ms` (1,000).
- **Queue.** Long prompts wait in a first-come queue holding no slot and no memory. A queued prompt with at most
  `--interleave-push-rows` (131,072) rows to compute starts beside the one being processed and processes its pieces first, so a 60K
  prompt does not wait behind a 300K one. With nobody decoding, pieces are 16,384 rows while the lent set is held (8,192 otherwise, while it is given back: [Long prompts processed 16,384 rows at a time](#long-prompts-processed-16384-rows-at-a-time)), back to back, as fast as one piece. A resume that must process more than the one-piece limit is processed in pieces too, each conversation's image set
  stays with its slot, and a long prompt's wait is reported as queue time.
- **How many prompts are read at once.** At most two long prompts: the front of the queue and one second reader of at
  most `--interleave-push-rows` rows; the others wait, holding nothing. The GPU runs one prefill pass at a time and one pass
  already keeps it busy (about 11,000 tokens a second), so the two take turns with their pieces, the second reader's first. A
  third reader would not read faster; it would only make every prompt in flight wait longer for its first token, and each
  reader holds a line and its memory while it is read. With nobody decoding, a prompt of at most `--interleave-whole-rows` rows
  is read whole, in one pass. Beside decoding sessions a lone prompt whose whole read would pass the gap is a brief reader: at
  least two pieces, each within the gap, ahead of any long prompt not yet begun (a remainder of about 27K rows beside four
  sessions: the sessions' longest wait 0.66 s instead of 2.43 s, its own first token 4.3 s instead of 2.6 s). Prompts arriving
  together (another request waiting to be admitted, or a brief reader not yet begun) are read whole, in arrival order, while
  the decoders wait for them, so they decode together in wide steps: 16 short prompts arriving together are 16 passes of about 0.1 s,
  so the last gets its first token about 1.6 s after it arrived (measured, 16 users of the bench). One pass for prompts that
  arrive together was designed and not built: on the gateway's real traffic, 4.9 % of requests arrive within 0.2 s of the
  previous one.
- **Live settings.** All parameters change from the dashboard without a restart.
- **The decode time the decoders are due is settled by every run.** After a piece the decoders are due a window of decode time. A run of decoders
  pays that debt down whether the interleaver gave it a window or the loop started it with no long prompt waiting, never
  below zero, so a debt does not carry into the next window; while a long prompt only waits for the store and nobody is being processed,
  the decoders get no window at all.
- **A run with no window still lets a long prompt in.** A decode run the pass gave no window (the loop's own run of the turns,
  or a burst's step) ends at once for a queued long prompt that is being read or can begin, and an arrival during it is looked
  at; before, such a prompt, or a resume queued by the run's own pass, waited for the run's end, which could take minutes.
- **Arrivals are not held behind running replies.** Before an arrival is taken the loop may run one decode step so the decoders
  do not stall behind it: one such step for each arrival, after which the arrival is taken. Before, when a prompt's estimate
  alone passed the bound (a prompt of about 1M tokens read whole in an idle engine, or `--wait-bound-ms` under the estimate's
  start), steps were forced for as long as anyone decoded, and requests that came meanwhile began one after another, each after
  the one before it finished.

Measured on four GB10 with `--slots 32` and synthetic token ids, through rank 0's socket; the last row through the front-end on
the served build:

| Case | In one piece (`--no-interleave`) | Interleaved |
|---|---|---|
| One session decoding beside a cold 200K prompt | stopped for 20.2 s | 79.3 t/s, longest silence 0.60 s |
| The 200K prompt itself | 20.2 s | 36.6 s |
| A 60K prompt behind a 300K prompt | 57.5 s | 11.9 s |
| Three decoders and a cold 200K prompt, with a 4K prompt arriving every second | not measured | 42.8 / 36.6 / 29.0 t/s, silences at most 0.80 s, time to first token of the 4K prompts 0.97 to 1.12 s, the 200K prompt 62.0 s |
| Decoders' share set live to 20 % / 80 % (`config_test.py`) | not measured | 47.0 / 159.4 t/s; the 200K prompt takes 35.7 s and 94.2 s |
| One prompt alone | the reference | within 0.2 % of `--no-interleave` (393K / 200K cold) |
| Through the front-end with the dashboard open, real text: four sessions generating code, a short prompt every 2 s, and a cold prompt of about 170K, then about 785K tokens | not measured | the short prompts' first token 0.6 / 0.84 s median, 1.08 / 1.79 s slowest; the long prompt's own first token 53.7 / 139.9 s |

A prompt processed beside decoders (interleave) and then decoded alone has the tokens and log-probabilities of its run alone, with
cancels, a second long prompt and two image prompts. Without the exact shared steps ([Exact replies](#exact-replies), served on),
sessions decoding together in one batch do not reproduce their runs alone exactly: the logits of the plain batch path depend on
how positions are grouped into steps, the same with interleave off; with them every text is equal alone and together (48 of 48,
three repeats). Measured on the plain batch path: on synthetic text the difference is in the last bits (the largest log-probability
difference 0.0032, token ids equal). On real text a request alone and in a batch of three agreed token for token until token 42
of 200, where a near tie went the other way; while the tokens still agreed, log-probabilities differed by up to 0.36 (a
150,000-token prompt beside four decoding sessions).
Tests, `engine/server/tests`: `overlap_test.py`, `stream_test.py`, `cancel_test.py`, `push_test.py`, `queue_test.py`,
`config_test.py`, `image_overlap.py` (its negative control fails as it should); `interleave_test` covers the scheduling
decisions as pure functions without a GPU.

## Requests that wait for memory

A request is **running** while it is in flight and not paused between turns (`--wait-bound-ms`); a queued long prompt is
running from its admission. Everything else the store holds is cache. The rules for a request that needs more memory than is
free:

- **Nothing running is taken from.** A growth, a copy at a restart point, a window or a read-back that is short only of
  what running requests hold waits, and the log names those requests. A request that waits says so: in the log when the wait begins,
  when its reason changes and every 30 seconds, and in its row on the dashboard (WAITING, with the reason); no wait has a limit, and
  waiting never ends a request. A bookmark or a read-back from the SSD never closes a
  window and takes only what the steps before give.
- **Cache gives way first**, in one order: free chunks; stored conversations, least recently used first (their pieces go
  back to the allocator; a piece whose quarter is already on the SSDs returns its chunk at once, and with no SSD tier the
  pieces are freed); then the conversations on idle or paused lines (the line is detached and the conversation is stored);
  then, for a request's growth, a copy or a window, a window no request needs.
- **A request let in that finds no line or no room waits at its start and is asked again.** It never stops the engine.
- **A response's reservation.** A response that reaches its reservation ends its run and the reservation goes a horizon
  further at the next run (`--grow-ahead`, 131,072 positions). When the store cannot extend it, the request waits as a paused
  one does. A refused extension puts a request back only when its reservation is used up; until then it runs on with what
  it holds.
- **When every request that holds memory is waiting to grow** and nothing can be freed (nothing is being imaged, no
  conversation is coming back, no prompt is being processed), the engine logs `serve: BUG: every flight waits for an extension` once the
  standstill has lasted 2 seconds and parks one request on the SSD: the waiting one whose conversation holds the most chunks. Its turn
  is saved, its conversation goes to the SSD (`serve: req N parked at T tokens, R of them its reply: ...`, T its prompt and reply so far, R its reply) and the others
  go on at once. A parked request waits (its row on the dashboard says WAITING; its tip names the wait, parked) and comes back, oldest
  first, when no request on a line waits to grow and the store holds its whole need (`serve: req N goes on from the SSD at T tokens,
  R of them its reply (parked S s)`, the same two counts); its output is the same as if it had never been parked. When its end bookmark did not fit, the
  park line says so and the request goes on from an earlier restart point. Nothing is ended: a single waiting request is never parked,
  and with no SSD tier the requests wait. At most one request is parked in 2 seconds.
- **A client that left** ends its request wherever it waits (for a line, for its session, to run, or for memory), and a
  cancelled request makes no window and takes no line.

Measured on four GB10, with a store too small for four conversations of about 355K tokens each to grow together (second turns
reusing their first, 60,000 tokens each): 7 standstills, each of which parked one request on the SSD for 0.6 to 0.8 seconds; every
reply ended with all its tokens and equal to its run alone, bit for bit; no request was ended. Tests: `engine/server/tests/reclaim_test.cpp`, `pool_rules_test.cpp`, `resv_test.cpp`, `admit_test.cpp` (host);
`split_test.py --arm imager --event ext` (GPU).

## Runtime abliteration

A published abliteration edits two weights of each layer, `attn.wo_b` and `ffn.shared_experts.w2`, as
`W' = W - s Q Q^T W`. The engine loads the abliteration file (`--ablit FILE`; it is in this repository as
`tools/ablit/ablit.bin`, made by `tools/ablit/make_ablit.py` from the edit by mrfakename) and applies the same edit to those weights'
outputs, `y' = y - s Q (Q^T y)`, only on the requests that ask for it. The weights stay the checkpoint's, a request for the stock
name gets exactly the checkpoint's output, and both variants run in the same batch from one set of rank files.
The front-end serves the edited variant as a second model beside the stock one, its name with the `-ablit` suffix
(`GET /v1/models` lists both, and a request picks one with its `model` field); how it is served, including
`--no-ablit-alias`, is in [`docs/ablit.md`](docs/ablit.md#serving-it). The speeds of
[At a glance](#at-a-glance) were measured with the edit loaded and the stock model requested.

## Dashboard, fans and GPU clock

The image under [What you get](#what-you-get) is this page with 16 users generating.

`/dashboard` on the front-end shows the engine's decode (TG) and prefill (PP) rates in its header and, below it:

- **The ENGINE strip, ten tiles**, each a value, a short qualifier and, on hover, its detail. FIRST TOKEN (the median and the
  slowest time to first token of recent requests); GENERATED (every token generated since the front-end started); CONTEXT CACHE (the chunks taken of the whole store, the tokens they hold
  of the tokens the pool holds); MAX CONTEXT (the longest context one request may use now: it follows the header's ALLOW 4M CONTEXT switch);
  CONVERSATIONS (in memory, and on the SSD only); SHARED PREFIXES (the memory kept once for beginnings conversations share);
  ENGRAM CACHE (its size on each Spark, the groups it borrows from the store and its hit rate over the last minute); LENT OUT
  (what the store lent to each borrower: the Engram cache, the images, the windows past 1M); SSD CACHE (used of its size on
  each Spark, and the four together; the bytes written since the engine started are in the tip, because they wear the drive);
  CACHE HITS (of the prompt tokens that arrived in the last 15 minutes, the share found in memory and the share read back
  from the SSDs).
- **The CACHE chart** beside DECODE and PREFILL. Three lines on the left scale, in per cent: the share of prompt tokens that
  were already in memory, the share read back from the SSDs, and the share of Engram rows found. Each is a **running rate**:
  a ratio of sums over the last 15 minutes of requests ending at that point, never a mean of buckets' shares, so a quiet
  engine's lines hold still instead of falling to zero. The stepped dashed line is the **context cache's fill as a level**,
  per cent of the store (the CONTEXT CACHE tile's figure). Faint bars on the right scale are the prompt tokens that arrived
  in each 10 seconds, split into memory, SSD and computed.
- **Hover boxes** on the three charts show the bucket's values (for DECODE and PREFILL the bucket's average and peak, idle
  seconds counted as 0; for CACHE the three running rates, the fill with its bytes, when the last request was, the bucket's prompt tokens split into memory, SSD and computed, and what was read from the SSDs and how long requests waited). A box sits to the right of
  the hairline when it fits inside the plot and to the left when it does not, never outside it, and wraps inside a phone's
  width.
- **LINES**, one row per line with its phase, rate and progress; **NODE HEALTH**, a table with one row per Spark (memory split
  into weights, work and the store, temperatures, GPU, SSD wear, the two rails, fans); **ENGINE SETTINGS**, the settings that
  change live: SPLIT LONG PROMPTS, TIME FOR OTHERS, MAX PAUSE FOR OTHERS, JUMP THE QUEUE UP TO, NO SPLIT UP TO (interleaved
  prefill), SSD CACHE SIZE, FORGET UNUSED AFTER and ENGRAM CACHE SIZE. In the header, **SPEED PROFILE \*** (\* lossy output: the lossy MoE
  re-route, not recommended, [Exact replies](#exact-replies); it applies after the step that is running, a reply in flight going on in the new mode, and shows
  "Applying" until then), and beside it **ALLOW 4M CONTEXT** (growth past 1M). A change applies at once and lasts until
  the engine restarts; the start flags set it again.
- **Two looks**: LIGHT, paper and ink (the default), and DARK, the earlier dark board, switched beside SIGN OUT and kept by
  the browser. The page's fonts are served by dsfront itself ([docs/dashboard.md](docs/dashboard.md)).

Every data route takes the front-end's API key (compared in constant time, as `/v1` is); open
`http://<rank 0 address>:<port>/dashboard`, enter the key from `--api-key-file` (made with `(umask 077; openssl rand -hex 24 > ~/api-key)`),
and the page keeps it in the browser until sign-out; a front-end started without a key leaves it open. The speeds of
[At a glance](#at-a-glance) were measured with the page open. Reference:
[`docs/dashboard.md`](docs/dashboard.md); test `frontend/tools/dashboard_smoke.py`.

The COOLING AND CLOCK box drives an external tool (`--fan-tool PATH`: `dgx-fan-fleet`, from
[rbb-dev/dgx-spark-fan-control](https://github.com/rbb-dev/dgx-spark-fan-control), built on dgx-spark-fan-control by
christopherowen; its `docs/fleet.md`) with `status --json`, `set --json PROFILE` and `clock set --json LIMIT`. The
front-end only runs the tool, with fixed arguments and no shell.

- **Fans.** One profile applies to the fans of all four Sparks: Stock (Dell's embedded controller alone), Medium,
  Performance (the page's default), Max, or a held speed of 4,500, 6,300 or 9,000 RPM that rises with heat. No profile cools less than Stock.
  The tool writes one profile name to a small file on each Spark, and each Spark's own fan daemon (dgx-spark-fan-control,
  outside this repository) sets the fans from it. A failure of the front-end, the tool or ssh leaves every fan as
  it was. Each Spark's row shows both fans' RPM and the profile.
- **GPU clock.** The same box sets every Spark's GPU clock limit to 2,400, 2,200, 2,000 or 1,800 MHz, never unlocked (the
  page, the route and the helper each refuse it). It runs the clock tool named by `DGX_FAN_CLOCK_TOOL`, which `dgx-fan-fleet`
  calls as `TOOL LIMIT [ssh-target ...]`; this repository ships one, [`ds41f-4xgx10-switchless/tools/gpu-clock`](ds41f-4xgx10-switchless/tools/gpu-clock) (the four limits,
  or `unlocked` from a shell; every Spark keeps its own record in `$GPU_CLOCK_STATE`). A lock lasts until the Spark reboots. The engine does not set a limit at its
  start: `deploy/pico-ctl.sh` sets the configured `GPU_CLOCK` at every start it makes, and `service.sh` sets none.

Neither the fan profile nor the clock limit changes the engine's settings, and without `--fan-tool` the box is absent.
Each Spark's memory split counts the whole store as its KV part, from the status's pool size, and the maximum context
follows the header's ALLOW 4M CONTEXT switch (the engine reports its live limit and ranks in STATS). Tests:
`frontend/tools/dashboard_smoke.py` with `frontend/tools/fake_fan_tool.py` (each limit set and read back; refusals never
reach the tool), cargo tests.

## Inside the engine

The sections below are internals: how the store is laid out, how token ids are kept, how many copies of the weights there are, and the kernels.

### The shared KV chunk pool

Every conversation's compressed caches live in one chunk pool per rank, made once at start: the core of the store
([The memory store](#the-memory-store)). Memory goes to a
conversation in equal-size chunks as it grows, so a slot count does not cap the conversations, a conversation that moves
to another line or goes idle copies no cache, and forks share their base's chunks. Reference:
[`docs/engine.md`](docs/engine.md#the-chunk-pool).

#### Layout

The state that grows with context is the compressed KV cache, and four layers keep one: layers 2, 8 and 14 compress at
ratio 2 (one entry for every two positions) and layer 20 at ratio 1. A **source** is one such layer's stream of entries.
Each entry holds a compressed KV vector, its scales, an index key for the sparse-attention selector and the key's scale
(356 B). The pool holds one pool-wide array for each of these four kinds of data, cut into slices of 8,192 entries, and
a chunk is one slice of each of the four arrays. The compressed-KV slice is 8,192 entries x 256 B = 2 MiB, one physical
allocation of the CUDA virtual memory API; the other three slices are 1/8, 1/4 and 1/64 of that, so only the KV slice
fills a whole allocation, and memory goes back to the driver in groups of 64 chunks (see Context to 4M):

| Slice | Size on each rank |
|---|---|
| compressed KV | 2 MiB |
| KV scales | 256 KiB |
| index keys | 512 KiB |
| index-key scales | 32 KiB |
| **one chunk** | **2,916,352 B (2.78 MiB)** |

A slice of 8,192 entries covers 16,384 positions of a ratio-2 source and 8,192 positions of the ratio-1 source. A
conversation therefore takes 3 chunks (one for each of layers 2, 8 and 14) plus 2 (layer 20), 5 chunks per 16,384
positions: 5 x 2,916,352 B / 16,384 = about 890 B per position per rank, for the four layers together. Window bookmarks
(2 chunks each, one every `--snap-every` = 1,024 positions, thinned further back) and the end bookmark (3 chunks) are
also pool chunks, used as raw bytes. Chunk 0 is a guard: it is never allocated, every list entry past a list's end names
it, and it reads zero (0xFF under `DSGB10_VMM_POISON=1`).

#### Creation and size

Every chunk is created and mapped before the engine serves, through the CUDA virtual memory API (`cuMemCreate`
physical allocations mapped at fixed addresses; backend in `engine/model/vmm.h`). Nothing is
created, mapped or unmapped on the serving path, so captured CUDA graphs keep their addresses and conversations
arriving and leaving change only the allocator's free list. The exceptions are the store's tenants, which take and give back
whole groups of 64 chunks ([The memory store](#the-memory-store)).

Each rank offers a count from what it can give and still leave `--pool-free-gib G` GiB of device memory and of
available host memory free, with every line outside the store at its cap (the table in [Memory left to the
host](#memory-left-to-the-host---pool-free-gib)), and/or from a position target (`--pool-tokens N`: N x 5 / 16,384 chunks); with both,
`--pool-pick smaller` (the default, so every Spark keeps what `--pool-free-gib` leaves) or `larger` decides. The count is rounded down to
whole groups of 64 chunks, and all ranks take the smallest offer (an allgather at start), so every rank holds the same
chunks.

#### Lists and the per-line table

A conversation holds one list of chunk ids per source. Its entry `e` of a source is the pool entry
`(list[e >> 13] << 13) | (e & 8191)`. A line owns the sliding-window rings (one per layer, 40 layers, 256 positions
deep, FP8) and the compressor carry state. The pool holds the four compressed caches, the only per-position state, which
all 40 layers read. A window bookmark is a snapshot of the ring slots at a position (every `--snap-every` positions); the
end bookmark holds the whole rings and carries. The pool's arrays are replicated on every rank, since tensor parallelism
does not shard them, so every per-position cost below is per rank.

A line's rows of a device table (`lists_d`: one row per unit and source, 136
entries at 1M) are its conversation's lists, padded with the guard; kernels find a row through the step's slot table.
Index scans and cache writes look entries up one at a time. The selector writes each key pick as a pool entry, so
attention reads the picks as given and one lookup serves the 4 to 6 layers that share a top-k list. Measured cost of the
indirection: a decode step 0.03 % longer, PP within 0.6 %.

Attaching a conversation to a line writes that line's rows (after waiting on the stream, so no queued copy reads a row
being rewritten). Releasing the line points the rows back at the guard and the conversation keeps its chunks. A
conversation that moves to another line, goes idle or returns copies no cache: only its window rings and carries (5.8 MiB
per line) come back, from its end bookmark.

#### Allocation and eviction

Chunks are taken lowest id first, a deterministic order every rank reproduces. Rank 0 decides and sends each command
with its state operations (up to 12: take, give, share, evict; operations, not chunk ids) to all ranks; every rank
applies the same operations in the same order and derives the ids itself. Decisions read only the allocator and the
store's records, never timing or free memory, so all ranks allocate identically without exchanging allocation messages.
`chunks_test` checks this: it replays one operation stream on four allocator instances, which agree, while an instance
that skips an operation differs. A line's conversation grows its lists 4,096 positions ahead of what the next step
needs, as a 4-byte list-entry copy queued before the step that reads it.

Everything in the pool that no running request uses is cache, and it gives way to whatever needs chunks: a request's
line, its growth, a copy on write, a bookmark, a read-back from the SSD or a window. Free chunks go first. Then the least recently
used conversation that no line holds and the current command does not use is evicted, one at a time and the same one on
every rank: its pieces give their chunks back, last piece first, so the beginnings other turns share stay resident
longest. With an SSD tier, a piece whose quarter image is already written returns its chunk at once and nothing is written
on the request's path ([The SSD tier and the split cache](#the-ssd-tier-the-split-cache-and-crash-checkpoints)); with no
tier the pieces are freed. Then the conversations on idle or paused lines are detached, least recently used
first, and evicted the same way. A request, its growth, a copy on write or a window that is still short then closes a
window no request needs; a bookmark or a read-back from the SSD takes only what the steps before give. Something short only of
what running requests hold waits, and the log names those requests ([Requests that wait for memory](#requests-that-wait-for-memory); `reclaim_test`, `pool_rules_test`).

#### Reservation horizon

A request reserves its prompt plus an output horizon of `--grow-ahead` positions (131,072 by default, capped by its
`max_new`), not every token it may generate; a request that names no `max_tokens` would otherwise reserve a whole 1M
window. An output that reaches its horizon ends its run and extends the reservation by another horizon at
its next run if the pool can hold it; otherwise it waits in the turns queue like a paused request and its line's memory
counts as idle for the others. A reservation ends with its request: a finished request's conversation stays on its line
as cache, with nothing reserved for it (`resv_test`). Bookmarks (a window bookmark takes 2 chunks, the end bookmark 3) take only room that
leaves every line's reservation covered, counting free chunks and what eviction can return; with none to spare a
bookmark is skipped and a later restart begins from an earlier one, so a line's lists are never left short. Six 1M-token
outputs on a small pool decode in one batch (`growth_test.py`): a request holds its horizon, not its whole window.

#### Forks by reference, copy on write

Every chunk has a count of the lists and bookmarks that name it. A fork takes its base's chunks wholly below its
restart point by count and copies only the one chunk that holds the restart point (kilobytes to 2.78 MiB); window
bookmarks at or below it are shared the same way. Nothing writes a chunk another list names: a cut of a conversation's
own history, a drop and a cold start first make the chunks from the cut on private (`own_tail`), and a bookmark written
again takes fresh chunks when it is shared. A base can be freed before its forks; its chunks stay while any fork names
them. A fork of a 40K-token conversation and its base together hold about 60 % of the chunks two full copies would.

#### Why it does not fragment

Every allocation unit has the same size, so any free chunk satisfies any request and there is no hole to search for. A
conversation's list maps its positions to chunks anywhere in the pool, so it never needs contiguous space and can grow
while one chunk is free. External fragmentation cannot occur. Internal waste is bounded by one partly filled chunk per
list, and a request's reservation grows 4,096 positions ahead inside it. The backing memory is created once and neither returned to nor
requested from the driver during serving, except when a tenant takes or gives back whole groups.

#### Lines

A line holds only its window rings and carries (5.8 MiB of real memory per rank), so lines are cheap and `--slots` can go to
64 (served and tested at 32). One step decodes up to 32 lines. With 32 live sessions, all resume from their slots with no disk
read, and 24 can decode together (`lines_test.py`); 32 users together, each with a different request, generate 528.3 t/s
of code (TG, the median of 3 runs, [At a glance](#at-a-glance)). A cancel reaches its own request with any number of lines:
the batch's cancel bits index its entries, not its lines (`batch_test.py`). A client that leaves ends its request
wherever it waits: for a line, for its session or to run; the front-end notices it gone while the engine sends nothing
(queued, waiting for memory, in a long Prompt Processing pass), not only at the next failed send (`cancel_test.cpp` for the queues and
the cancel marks, `server_cancel_test.rs` for the front-end).

#### Checks

Outputs are bit-equal to a build with fixed per-line slot memory, the reference of the exactness tests.
`DSGB10_VMM_POISON=1` fills freed chunks so a stale read shows.

Properties each with a test: a fork continuing in its base's line keeps that line's memory, bit-identical to a build with
per-line slot memory (`serve_test.py --exact`); a request takes its own line only through the pool check, and one that
cannot fit moves to a line that can (`room_test.py`); a session returning from disk is counted in admission, so a request
that does not fit waits; a paused request whose state went to disk counts as releasable, so it gets a line back under
time-slicing; a squeezed session store keeps every agent's restart point, each agent resuming at its end (`squeeze_test.py`).
`engine/model/tests`: `chunks_test.cpp`, `vmm_test.cpp` (host), `vmm_probe.cu` (graphs replay over new maps; 400 map and
unmap rounds beside a captured graph, 0 wrong values). `engine/server/tests`: `fork_test.py` (the same requests twice, the
second with the base rolled back inside the shared chunks and freed; a build without copy on write,
`-DDSGB10_POOL_NOCOW`, fails it), `growth_test.py`, `squeeze_test.py`, `stats_test.py`, `lines_test.py`, `pool_soak.py`.

### Token ids kept once

The engine keeps a conversation's token ids once. The front-end does not send a whole prompt on every turn: it keeps, for
each conversation, a table of **cut points** (the byte offset in the text, the id count and a 128-bit hash; no text and no
ids), sends only the text after the last cut it can prove, and names the engine's epoch and count for the rest. The engine
builds the prompt from its own ids. When the epoch or the count does not hold (the conversation was evicted, cut or the
engine restarted) the engine answers "prefix gone" and the front-end sends the whole prompt once. The epoch changes only
when a conversation's history loses or rewrites a position, so a continuing conversation keeps it.

- Host memory for the ids is one of the outside users the store is sized around: `--ids-host-mib` (1,024). Past it, the least recently used idle
  conversations' ids go to files under the disk tier's directory (`ids/`) and come back before a request uses the
  conversation. A file that does not check out (length, sum) is treated as a lost conversation.
- A conversation's index entry in the kept index names its ids file by count and sum, so the ids survive a restart.
- `dsfront serve --no-prefix` turns the suffix protocol off (every request sends its whole prompt).
- The front-end's session table is smaller for it: token end offsets are a mark every 32 tokens (8.7 B a token, measured live). `--front-table-mib` caps it: 0 derives the cap from `--front-mib` (the cap divided by
  1.1, less 107 MiB and `--front-image-mib`) and, with `--front-mib` also 0, sets no limit.

Measured: the kept index of 97 conversations of 200K ids each is 10 KB (with the ids in it, 77.6 MB); through the front-end a four-turn conversation answers equal with and without the suffix, turn
by turn. Tests: `engine/server/tests/prefix_test.cpp` (49
rows), `ids_file_test.cpp`, `prefix_test.py`; the front-end's `session.rs` and `server_prefix_test.rs`.

### Weights and copies

The model's weights are the checkpoint's; the engine keeps one copy of each where it can.

- **Gathered weights load into place.** A rank loads its own quarter of `wq_a`, `wkv`, `wo_b`, the Engram `wkv` and the
  router gate straight into its slot of the whole buffer they are gathered into, so the gather copies nothing it already
  holds. Every rank prints a line saying so and checks each slot's checksum there. `DSGB10_NO_GATHER_ALIAS=1` turns it off; `DSGB10_ALIAS_CHECK=1` checks every
  slot in place.
- **The router projection** that decode reads is the rank's own quarter, which is the weight file's tensor itself; the whole
  is built once for prefill, in one pair of buffers reused by every layer, then freed.
- **The plain rotary table is computed**, not stored (the same function the longer windows already used); the start line says
  "plain RoPE computed, no table: 0.25 GiB a rank not taken".
- **The embedding is cut by vocabulary.** Each rank keeps a quarter of the embedding and of the drafter's Markov embedding
  (token ids `[32,320 r, 32,320 (r+1))`); a token's row is written by its owner and summed over the ranks in one all-reduce
  (the others write bf16 -0.0, so the sum is exact); prefill's rows travel in the all-to-all it already makes. The rank files
  are version 3: an engine refuses a file of another version, so the weights are cut again with `dsw_convert`.
- **Vision weights** are loaded without the loader's staging.

Measured on four GB10 at start with the same settings, against the same build with the copies kept (`DSGB10_NO_GATHER_ALIAS=1`):
the first two items give the store 0.75 GiB a rank, the embedding cut 0.98 GiB; outputs are bit-equal and the store's digests equal on the four ranks. Tests: `fused_tests`, `dsw_dest_test`, `rope_factor_test`, `embed_shard_test`, `argmax_row_test`,
`alloc_audit_test`.

### Kernels

The prefill and attention kernels are checked bit for bit against their reference kernels. The certified head for
sampled rows is checked by running the full head beside it: its winner matched on every row compared. Detail and the
bit-check design: [`docs/kernel-trims.md`](docs/kernel-trims.md).

| Change | Mechanism | Measured | Check |
|---|---|---|---|
| Prefill MoE up kernel, producer/consumer | One warp moves each chunk of activations, weights and scale words into a two-stage shared-memory ring (`cp.async`, completion counted on `mbarrier`s); four warps only compute, in `k_moe_up_p`'s MMA order. No block-wide barrier in the loop, no weights held ahead in registers (238 to 155 registers; 148 to 150 since the whole-word weight expansion), full tiles without branches between MMAs | One Spark, engine stopped, GPU 2,190 MHz (`bench_kernels`): up kernel 7.2 % shorter than `k_moe_up_p` at 8,192 rows (7.20 to 6.68 ms), 8.5 % at one row; a cold 1M-token prompt 102.9 against 105.1 s, within the run-to-run spread of 4 to 5 %; decode does not run this kernel | `bench_kernels upws`: the whole MoE against `k_moe_up_p` bit for bit, 1 to 8,192 rows, uniform and skewed routes, raw and coded scales; `serve_test --exact` |
| Prefill MoE down kernels | Weight operands expanded first; an activation quad's MMAs issued together | One Spark, engine stopped, GPU 2,190 MHz: routed down 6.424 to 6.349 ms at 8,192 rows (1.2 % shorter) | `serve_test --exact`, `batch_test` |
| Prefill MoE down kernel with a mover warp | Selected from 4,096 rows when `DSGB10_PF_TUNE` has no `down` item (`k_moe_down_ws`; `DSGB10_PF_DWS=0` selects the previous down kernel): one warp moves the next tile of weights and activations while the other warps compute, as the up kernel does. With the served `DSGB10_PF_TUNE=hc,small,down`, pico-dgx-ds4's column-group down kernel takes those sizes instead, so this kernel does not run in the served settings | Measured without the `down` item: the kernel 16 % faster at 8,192 rows; in the engine 0.7 % faster, because the exchange after the down kernel (the rows are summed and exchanged between the Sparks) takes longer than the kernel's saving, so it sets the pace of each layer | `bench_feed --check`: bit-identical |
| pico-dgx-ds4's balanced reduce-scatter and prefill tuning, switched on in the served settings | `DSGB10_RING_RSBAL=1` is pico-dgx-ds4's balanced reduce-scatter: the prefill exchange spreads each neighbour's share of the data evenly over the card's two PCIe functions. `DSGB10_PF_TUNE=hc,small,down` is pico-dgx-ds4's prefill tuning: kernel shapes per row count (the split of the hyper-connection step for passes of up to 344 rows a Spark, small-row passes, and pico-dgx-ds4's column-group down kernel from 4,096 rows). Both are pico-dgx-ds4's code | Tuning alone, against the same binary without it, from a clean boot: 16 users +4.0 % with different prompts (334.0 to 347.2 t/s), +3.7 % with the same 3 prompts repeated (377.1 to 391.1). Balanced reduce-scatter alone: equal at 16 users, a long cold prompt 2.3 % shorter (engine clock, not a clean boot) | `bit_probe.py`: bit-equal; the engine's start line names the tuning in force |
| Decode attention prefetch | The next block's keys are gathered while the current block is scored | One Spark, engine stopped, GPU 2,190 MHz (`bench_attn`): attention call time 27 % shorter with one key-range split of a row's attention, 10 % with ten | `slot_tests`, `fused_tests`, `serve_test --exact` |
| Decode GEMVs, second weight batch before the dependency wait | After a collective, `wq_a` + `wkv` and the router gate (2 to 8 rows) request their second weight batch before waiting on the preceding kernel (programmatic dependent launch, PDL), so both register buffers fill while the collective runs; a template flag on kernels of their own, applied only where `ptxas` spills nothing; `DSK_PRE2` mask. The technique follows pico-dgx-ds4's note on a second weight batch (`ds41f-4xgx10-switchless/docs/engine.md`) | Four GB10, GPU clock 2,200 MHz, a decode step at one user 0.7 to 0.9 % shorter (4 rows 2.1 %, 3 rows 1.2 %, 2 rows 0.8 %) | `bit_probe.py`: 1,600 tokens' ids, log-probabilities and top two bit-equal with and without; a build that reverses a split-K sum differs in 8 of 8 prompts |
| The MoE all-reduce hides the next weight load at one row (`DSK_AMOE`, on) | At a one-row step the MoE down kernel and the FFN's closing all-reduce ask for the large-shared carveout and the all-reduce runs 64 threads, so the next GEMV's weight ring fills while the all-reduce waits on its partners (the MoE half of the Experiment A in pico-dgx-ds4's docs/engine.md) | Four GB10, 32k context, 60 steps, two runs each way: a one-row step 17.300 to 17.243 ms (0.3 %); three-row steps unchanged | a greedy decode's tokens equal with it and without; the all-reduce's item-to-thread mapping does not depend on the block size |
| Certified LM head for sampled rows | The certified head (pico-dgx-ds4's `DSGB10_CERT=1`: a coarse FP8 read of the whole head with a rigorous error bound, then the exact head only where the winner can lie) is extended to sampled rows. For a row sampled at temperature up to 1 (above 1 the scores flatten, more of the head survives, and the full head is kept) with no top-k, top-p or log-probabilities (top_p 1, the front-end's default; a request that sets a lower top_p with thinking on keeps the full head), the logit bounds become bounds of the sampler's Gumbel score `l/T - log(-log(u))` (the sampler's own hash of seed, position and id), so the exact head runs only on the row groups that could hold the winner | Four GB10, GPU clock 2,200 MHz, a decode step at one user, sampled at temperature 1.0, 0.7 % shorter (1 row 1.5 %) | check mode with the full head beside it on every rank: 0 mismatches over every row compared |
| The MoE kernels expand each weight word at once (`e2m1x8_split`) | Each 32-bit word of eight e2m1 weights becomes the MMA's two operand registers with two masked shifts and two byte permutes (six instructions) in place of two 16-bit halves (twelve), in the decode MoE kernels, the exact shared steps' up kernel and the prefill MoE kernels; the decode down kernel and the exact up kernel also hand their scale words to the MMA whole, the byte picked by the instruction's selector | Four GB10, served settings: one row `k_moe_up` 4.56 M to 3.65 M instructions, `k_moe_down` 2.04 M to 1.50 M, a one-row step 19.230 to 19.094 ms; the exact up kernel 837 to 609 instructions a loop turn, a 64-row step 147.94 to 144.84 / 145.46 ms; a cold prompt +0.35 % ([`docs/kernel-trims.md`](docs/kernel-trims.md#7-the-moe-kernels-expand-each-weight-word-at-once-e2m1x8_split)) | `test_kernels "" upx` (every 32-bit word against the two halves, with a control); `rg` and `TK_ONEROW=1 ... rg` (`HASH-1` at 1 to 8 rows); the greedy golden |
| The exact shared steps at the plain body's speed | The shared expert's tasks on the side stream (`DSGB10_WIDE_EXACT_SH`), the four FP8 GEMVs on an activation tile in the MMA's operand order with no split-K reduction (`DSGB10_WIDE_EXACT_RS`), the MoE's down projection a tile to a warp with its weights brought in by bulk copies (`DSK_MOE_DOWN`) | Four GB10, 16 users, a 64-row step: the exact set alone 156.73 ms, with the three pieces 147.94, with the up kernel's whole-word unpack 144.84 / 145.46; the plain body 148.50 / 148.86 ([Exact replies](#exact-replies)) | `test_kernels "" rg` (every row-group kernel against 8-row calls at 9 to 64 rows); 16 sessions alone and together, 48 of 48 texts equal; `sass_pdl_check` |
| The exact down kernel in three forms (`DSGB10_DOWN_NCH`, served 4) | `k_moe_down_ra` keeps its units, rows, MMAs and sums and takes the weights of a unit in one bulk copy (`1`), in three (`3`), or in three with the up kernel's operand forms (`4`) | One Spark, engine stopped: -13.8 % warm, -11.5 % cold. In serving, the down kernel's time in a 64-row step 35.4 to 34.4 ms (-1.0 ms), at the byte rate of the up kernel | `test_moedown`, `test_kernels rg` bit rows with a control that must differ; replies identical in serving (246 of 246) |
| Steps of up to 128 rows | The 112- and 128-row bodies, prices, collectives and sampler (`DSK_WIDE_ROWS=128`, `DSGB10_WIDE=128`), the 97-128-row down kernel in 7 warps (`DSK_DOWN128=7`), the residency and rank-agreement checks | Code at 32 users +6.3 to +7.6 % against 96-row steps; the down kernel 25 % faster at 112 / 128 rows | gate B bits at 97-128 rows (1,934 rows), collectives at 17-128 rows (1,332 checks), 32 texts alone = together in 3 repeats with 133 steps of 97-128 rows |
| Steps of up to 96 rows | The exact kernels' 80- and 96-row bodies, the engine's row tiers (8, 16, 64, 96), the 96-row sampler and mix all-reduce (`DSK_WIDE_ROWS=96`, `DSGB10_WIDE=96`) | Kernel gate 0.38 ms a row; 16 / 32 users +1.6 / +17.4 % against 64-row steps | `test_kernels rg` and `headrg` at 65, 80, 81 and 96 rows (1,868 bit rows ok), `spec_batch_test`, `wide_test.sh` |
| Every session in the step | Up to 32 entries a run: a 64-bit control word (the cancel bit of entry k at 32 + k), draft-pass bodies for 1 to 32 entries, the gather block sized from the row limit, and each Engram row padded to the body that runs the step | 16 / 24 / 32 users 371.1 / 386.9 / 382.0 tok/s against 371.4 / 378.8 / 378.1 with 16 entries | `ctl_word_test`, `spec_batch_test`, `sessions_gpu.sh`, texts equal alone and together at 17, 21, 24 and 32 sessions |
| Decode index scan split by positions (`--pscan ext\|all`, default `all`) | With `ext` each rank scans a quarter of the keys of the four scanning layers (2, 8, 14, 20) with the same dense kernel, the four ranks' candidates are gathered in place in one collective a layer and merged into the picks the whole scan would make; only in the 2M and 4M windows. `all` does it in the 1M window too | One rank's part plus the merge against the whole scan, on an idle GPU: layer 20 at 1M 349 to 130 us (1 row), at 4M 1,440 to 410 us (1 row); in the engine (`all` as served, rank 0's step time at 1M): 3 % shorter at 2 rows a step (22.94 to 22.26 ms), equal at 6 rows and under 64K | Picks equal in 72 of 72 cases; tokens and log-probabilities equal to the whole scan in 8 of 8 turns |

Nsight Compute on `k_moe_up_p`, the one-role up kernel (selectable with `PrefillTuning::upk` 0), shows a latency-bound
kernel: no eligible warp in 67 % of cycles, occupancy 16.7 %, two block-wide barriers per chunk. The producer warp removes
the barriers and the register-held weight prefetch.

Correctness: `bench_kernels` bit checks use signed inputs and check the output's spread, so a kernel fed a wrong scale
cannot compare equal (a wrong scale byte differs in 99.99 % of outputs).

## Tests and tools

- `engine/server/tests/`: `squeeze_test.py`, `room_test.py`, `lines_test.py`, `fork_test.py`, `growth_test.py`,
  `stats_test.py`, `pool_soak.py` (every chunk taken and given back, with `DSGB10_VMM_POISON=1`), `free_at_start_test.py` (the
  memory `--pool-free-gib` leaves, under load), `prefill_loan_test.py` (the lent prefill set: chunks, cycle, asked, fault, digests), `split_test.py`, `disk_test.py`, `prefix_test.py`, `vit_engine_test.py`,
  `image_store_test.py`, `hot_path_selftest.py` (the once-a-step bookkeeping), `turns_gap_test.py` (every request's longest gap between tokens stays inside the wait bound at 24 and 32 users),
  `resend_test.py` and `fork_end_test.py` (a regenerate, an edit and a fork restart where they should, bit for bit),
  `pmirror_ab.py` (`DSGB10_COPY_DELTA` at each setting, replies compared bit for bit), `promise_test.py` (every Spark keeps
  `--pool-free-gib` available beside a load).
- `engine/server/tests/*.cpp` (host, no GPU): `pool_rules_test`, `reclaim_test`, `resv_test`, `admit_test`, `mem_watch_test`,
  `split_pace_test`, `interleave_test`, `turns_test` (the turn rule and the decoders' step), `served_test` (the served variables), `prefix_test`, `ids_file_test`, `pixels_test`, `vit_sched_test`, `tenant_test`, `rows_loan_test` (the lent prefill set's policy), `refusal_test` (each reason a request
  is not run and what each protocol version reads), `resend_point_test`, `join_wait_test`, `drift_test` (rank 0's host memory
  under steady traffic), `pmirror_test`, `pmaudit_test`; `engine/comm/tests/`: `qp_retry_test`, `ring_repair_test`,
  `flag_order_test`; `engine/engram/tools/uring_resubmit_test`; `engine/model/tests/l2pf_skip_test`.
- `engine/model/tests/`: `chunks_test.cpp`, `vmm_test.cpp` (host), `vmm_probe.cu` (GPU), `store_core_test.cpp` (the store's
  bookkeeping, replayed against traces recorded on the Sparks), `lend_test.cpp`, `quarter_test.cu`, `coll_tests.cu posted` (the FFN's
  posted mixes against `hc_project` + `mix_allreduce`, bit for bit, at 1 to 16 rows, on one Spark and on four, with a control that
  must differ).
- `engine/vision/tests/`: the split image encoder against the unsplit run, byte for byte.
- `engine/kernels/tests/bench_kernels.cu`: `bench_kernels upws` (env `PF_UPK`, `PF_M`, `PF_ROUNDS`) times the up kernel's
  shapes against `k_moe_up_p` after comparing the whole MoE's output with it bit for bit.
- `engine/kernels/tests/test_kernels.cu`: `rg` (the exact shared steps' row-group kernels against 8-row calls, bit for bit, at 9
  to 64 rows, each up-kernel form against form 0, timed), `upx` (the whole-word e2m1 expansion against the two halves on every
  32-bit word, with a control), `TK_ONEROW=1` with `rg` (the single request's MoE timed, `TIME-1`, and hashed at 1 to 8 rows,
  `HASH-1`, with a control), `nmoe` (the experts of steps of 2 to 16 rows as the engine launches them: the task queue against fixed
  shares, also in a replayed graph, and the 9-16-row kernels against 8-row calls, each with a control; `TK_NARROW=1` times them
  beside a held SM). `engine/kernels/tests/mma_pad_probe.cu`: which padding bits of the e2m1 byte the e4m3 x e2m1 MMA
  reads (on GB10 bits 1:0 change the product, bits 7:6 do not).
- `engine/tools/sass_pdl_check.py` (target `sass_pdl_check`, needs `cuobjdump`): fails a build in which a kernel launched by
  programmatic dependent launch reads its predecessor's output before its wait; `sass_pdl_check_test` is its host test on SASS
  excerpts.
- `engine/model/tests/exact_rule_test` (host): the exact settings' ranges and refusals; `engine/server/tests/served_test`: the
  served settings against their tables and what each test mode takes with and without `--served`.
- `tools/gate/`: `compare_dumps.py` (two runs' output hashes), `bench_seeded.py` (pico-dgx-ds4's `tools/bench/bench.py` with each
  request's prefix and seed fixed), `bench_maxtok.py` (the same bench with the replies' cap as `BENCH_MAX_TOKENS`, for the
  2,048-token row of [At a glance](#at-a-glance)).
- `tools/bench/bench.py`: `BENCH_SEED=N` draws every request's prefix from a generator seeded with N, so two runs, or two builds,
  send the same prompts; `BENCH_DUMP=FILE` appends a line a request: the seed, its index, the hash of its reply text, its first
  token, its longest gap between two pieces and its end. `chat N` sends N users a different chat prompt each, `distinct N` a
  different code prompt each (32 of each kind), `copies N` 3 code prompts repeated; `BENCH_LONG=1` asks each chat prompt for about 1,500
  words (code prompts run 1-2K tokens as they are) and `BENCH_MAX_TOKENS=N` caps a reply at N tokens. With several users it prints the TG: the tokens that arrive between the
  last user's first token and the first user's last, over that time.
- `engine/server/tests/bit_probe.py`: two engine builds or settings compared bit for bit on the decode path (prompts cut
  from a tokenized text, greedy with drafts; every token's id, logprob and top two).
- `engine/engram/tools/rowcache_test.cpp` and `engine/server/tests/engram_vram_test.py`: the split Engram row cache and
  its placement.
- `tools/vision/`: the media worker and its tests, `smoke_100.py`, `smoke_video.py` (against a running endpoint: they need `--media-addr` and the API key).

## pico-dgx-ds4's design records

`ds41f-4xgx10-switchless/docs/` holds pico-dgx-ds4's own records of the engine this one builds on: `c1fast.md`, `drafter2.md`,
`stack4.md`, `stack5.md`, `wide64.md`, `ced.md`, `engram.md`, `findings.md`, `experiments.md`, `batching.md`, `engine.md`,
`layout.md`, `operations.md`, `protocol.md`, `ring.md`, `vision.md` and `review/`. Each describes pico-dgx-ds4 as it stood when
it was written, with its own settings, checkpoints, numbers and paths (some of the settings it names are lossy and are left out
of this repository's served settings). This repository's documents are in [`docs/`](docs/README.md): pages written for it, and
for each subject of those records that it changed, a page of what it changed or added (`batching.md`, `engine.md`,
`layout.md`, `protocol.md`, `ring.md`), or a whole page of its own (`operations.md`, `vision.md`). Where a record and this
README differ, this README describes this repository. The engine README in that folder is pico-dgx-ds4's, kept as it is
there except for the rows this repository changed.

## Built on

- **[dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu** (MIT): the engine, its kernels, the RoCE ring and the drafter.
- **[pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4)** by Pico (Patrick Moorhead): multi-user serving, the 1M
  context and the wide step, on top of dsgx10. See [`README-pico.md`](README-pico.md) for both and for the ideas it
  drew on (DeepSeek's DSpark, Carryover Drafting, certhead, CSV-Decode, FR-Spec, TVP).
- **Pull requests #4 to #6 to pico-dgx-ds4 by [MiaAI-Lab](https://github.com/MiaAI-Lab)** (merged upstream): thinking options (`reasoning_effort` validated, `thinking: {"type": ...}` read, `--thinking` for a default of on), up to 100 images in one chat request, and video
  input through timestamped frame sampling.
- **The coding agent pi** (MIT): its system prompt, tool definitions and tool texts in the agentic edit bench; `NOTICE`
  lists this and the other third-party material.
- **DeepSeek**: DeepSeek-V4.1-Flash and its DSpark drafter; reference code and chat encoding under MIT (see
  [`NOTICE`](NOTICE)).
- **[deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) by DeepSeek** (MIT): the request conversion, prompt
  rendering and reply events of `/v1/messages` and `/v1/responses`; a Rust dependency of the front-end, fetched from crates.io at
  build time (`frontend/Cargo.toml`).
- **[DeepSeek-V4.1-Flash-1017-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-abliterated)** by
  mrfakename (MIT): the published abliteration edit (`abliteration-edit.npz`) that `tools/ablit/make_ablit.py` turns into the file
  the engine applies at run time, `tools/ablit/ablit.bin`.
- **[dgx-spark-fan-control](https://github.com/christopherowen/dgx-spark-fan-control)** by christopherowen: the fan driver and
  daemon that apply the dashboard's fan profiles on each Spark (outside this repository).

## License

MIT: [`LICENSE`](LICENSE), unchanged, and [`NOTICE`](NOTICE), which lists the third-party material, including the
abliteration file.

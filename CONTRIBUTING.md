# Contributing

Thanks for your interest. This repository runs DeepSeek-V4.1-Flash on four GB10 systems; changes are judged by two things:
the replies stay exact, and nothing gets slower.

## Before you start

- For anything larger than a small fix, open a discussion (Ideas) or an issue first, so the approach can be agreed.
- Read the README section of the area you change, and [`docs/`](docs/README.md).

## Making a change

- One change per pull request, with a message that says what it does.
- **A test that fails without the change and passes with it.** Host tests live in `engine/*/tests/*.cpp`, GPU tests in
  `engine/*/tests/*.cu`, end-to-end tests through rank 0's socket in `engine/server/tests/*.py` (README, "Tests and tools").
- **Exact replies.** A request's tokens must not depend on what else is in its step. If your change touches the decode or
  prefill path, show the replies unchanged (`engine/server/tests/bit_probe.py`, or the area's own test), or explain why
  they change.
- **Speed.** A change on the hot path comes with before and after numbers from the same bench and settings, each run from a
  clean boot (`tools/bench/bench.py` with `BENCH_SEED`), and with the kernels' registers and stack checked (`cuobjdump
  -res-usage`) when device code changes.
- Build and test on the GB10 systems themselves (`deploy/setup.sh build`).
- Comments say what the code does and why, not its history.

## Reporting

Bugs and performance problems: the issue forms. Questions: Discussions (Q&A). Security problems: privately, see
[`SECURITY.md`](SECURITY.md).

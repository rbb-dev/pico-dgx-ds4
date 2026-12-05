#!/usr/bin/env bash
# tools/bench/readme-bench.sh: the README's measurements (At a glance), taken the way they were taken, against a running pico.
#
#   tools/bench/readme-bench.sh OUT_DIR
#
# Run it on rank 0 after a clean boot of all four Sparks, with nothing else using the engine (the README's numbers: a boot of
# all four, the GPU clock at 2,200 MHz, the served settings). Each test runs once to warm (into OUT_DIR/warm: the Engram cache,
# the copy learner and the step graphs fill), then is measured: three times for the tests with several users, once for the
# others. Every test sends the same seeded prompts as the README's run (its seed comes from its name), so another engine
# decodes the same texts. At the end tools/bench/summary.py prints the README's table. About 2 hours.
# The lossy MoE re-route's column: turn on LOSSY MoE RE-ROUTE on the dashboard, then run the 16- and 32-user tests into
# another folder with TESTS="chat16 distinct16 copies16 chat32 distinct32 copies32".
# Settings: PICO_URL (http://127.0.0.1:8000/v1), PICO_KEY_FILE (~/dsgb10/api-key), PICO_MODEL (deepseek-v4.1-flash-1017), TESTS.
# tools/bench/readme-run/ holds the README's own run, made this way.
set -euo pipefail

OUT=${1:?usage: tools/bench/readme-bench.sh OUT_DIR}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TB=$REPO/tools/bench                          # bench.py (the users' tests), interleave_bench.py, summary.py
BENCH=$REPO/ds41f-4xgx10-switchless/bench     # bench.py's cold-prompt and edit-session modes
URL=${PICO_URL:-http://127.0.0.1:8000/v1}
KEY=${PICO_KEY_FILE:-$HOME/dsgb10/api-key}
MODEL=${PICO_MODEL:-deepseek-v4.1-flash-1017}
TESTS=${TESTS:-c1 chat16 distinct16 distinct12 distinct24 copies16 chat32 distinct32 copies32 interleave16 interleave prefill edit}
export DSGB10_KEY_FILE=$KEY DSGB10_MODEL=$MODEL BENCH_LONG=1 BENCH_MAX_TOKENS=2048   # replies of 1-2K tokens

say() { printf '%s  %s\n' "$(date +%T)" "$*" | tee -a "$OUT/run.log"; }
[[ -r $KEY ]] || { echo "no API key file at $KEY (PICO_KEY_FILE)" >&2; exit 1; }
curl -sf "${URL%/v1}/health" > /dev/null || { echo "pico does not answer at $URL (PICO_URL)" >&2; exit 1; }
mkdir -p "$OUT/warm"

# one test: once into warm/ (not counted), then measured; BENCH_SEED = the test's own number times 10 plus the run (0 = warm)
measure() {  # name runs command...
  local name=$1 runs=$2 base r label; shift 2
  base=$(( $(printf %s "$name" | cksum | cut -d' ' -f1) % 100000 ))
  say "$name: warming"
  BENCH_SEED=$(( base * 10 )) BENCH_DUMP=$OUT/warm/texts.txt "$@" > "$OUT/warm/$name.txt" 2>&1
  for (( r = 1; r <= runs; r++ )); do
    label=$name; (( runs == 1 )) || label=$name-$r
    BENCH_SEED=$(( base * 10 + r )) BENCH_DUMP=$OUT/texts.txt "$@" > "$OUT/$label.txt" 2>&1
    say "$label: $(grep -v '^\s*$' "$OUT/$label.txt" | tail -1 | cut -c1-160)"
  done
}

for t in $TESTS; do
  case $t in
    c1)            measure c1 1 python3 "$TB/bench.py" "$URL/chat/completions" c1 27 ;;
    chat*)         measure "$t" 3 python3 "$TB/bench.py" "$URL/chat/completions" chat "${t#chat}" ;;
    distinct*)     measure "$t" 3 python3 "$TB/bench.py" "$URL/chat/completions" distinct "${t#distinct}" ;;
    copies*)       measure "$t" 3 python3 "$TB/bench.py" "$URL/chat/completions" copies "${t#copies}" ;;
    interleave16)  measure interleave16 3 python3 "$TB/interleave_bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" \
                     --bench-dir "$BENCH" --decoders 16 --dec-tokens 4096 --long-k 200 ;;
    interleave)    measure interleave 1 python3 "$TB/interleave_bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" \
                     --bench-dir "$BENCH" --long-k 200,900 --out "$OUT/interleave.json" ;;
    prefill)       measure prefill 1 python3 "$BENCH/bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" --modes prefill \
                     --prefill-lens 32,128,256,512,900 --reps 2 --out "$OUT/prefill.json" ;;
    edit)          measure edit 1 python3 "$BENCH/bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" --modes edit \
                     --edit-spec "$BENCH/edit_bench_f211791.json" --edit-repo "$REPO" --edit-thinking off,high --edit-repeats 3 \
                     --edit-temperature 1.0 --edit-seed 100000 --edit-out "$OUT/edit" ;;
    *)             say "no test named $t"; exit 1 ;;
  esac
done
python3 "$TB/summary.py" "$OUT"

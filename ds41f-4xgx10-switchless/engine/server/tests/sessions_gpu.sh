#!/bin/bash
# The sessions build's GPU tests (WIDE-DESIGN 14.8, point 6). NOT RUN when written: they need the four Sparks, the engine stopped for
# the front-end (dsfront stopped), no user on it, and one start per arm. Run on node1 from the work folder under ~/claude/; ARMS below
# say which start each block needs. Every figure it prints is MEASURED on the engine it ran against; none is quoted before the null
# control (the head's own answers, DSGB10_SESS_MAX=16) has run the same block.
#
#   sessions_gpu.sh exact  SOCKET TOKENS TESTS_DIR OUTDIR   texts alone and together at 24 and 32 (and 16 with the limit), three repeats
#   sessions_gpu.sh seeded RUN_TEXTS                        the serve path: the seeded bench's replies against the head's, by sha256
#   sessions_gpu.sh gaps   SOCKET JOURNAL                   the longest gap at 24 and 32 users, no turns, no BUG line
#   sessions_gpu.sh graph  JOURNAL [BEFORE_JOURNAL]         the step graphs' memory report of the start, and its difference from the 16-entry start
set -u
mode=${1:?exact|gaps|graph}
shift
here=$(cd "$(dirname "$0")" && pwd)
repo_batch_matrix=${BATCH_MATRIX:-$here/../../../../../mgllm/pico/batch_matrix.py}  # the cluster's instrument (mgllm/pico/batch_matrix.py), with the verdict patch of 14.11 (set BATCH_MATRIX to it until placed)
case $mode in
exact)
  sock=$1 tokens=$2 tests=$3 out=$4
  mkdir -p "$out"
  # The patched batch_matrix.py (a VERDICT line and a non-zero exit when any text differs; WIDE-DESIGN 14.11): texts alone, then all together, three
  # repeats, at 17 and 21 texts (a run's first step of 17 or 21 rows, a wide body with pad rows, hit by construction) and at 24 and 32. READ THE VERDICT LINE.
  # ARM A: the engine as served (every line an entry, DSGB10_SESS_MAX unset). Pass: "PASS: N of N texts equal alone and together, every repeat" at every N.
  rc=0
  for n in 17 21 24 32; do
    python3 "$repo_batch_matrix" --socket "$sock" --tokens "$tokens" --tests "$tests" --n $n --reps 3 --out "$out/matrix.n$n.json" |
      tee "$out/matrix.n$n.txt" | grep "^VERDICT"
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
  done
  echo "exact: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
  exit $rc ;;
exact16)
  sock=$1 tokens=$2 tests=$3 out=$4
  # ARM B (restart with DSGB10_SESS_MAX=16, the comparison): 16 texts, alone and together
  python3 "$repo_batch_matrix" --socket "$sock" --tokens "$tokens" --tests "$tests" --n 16 --reps 3 --out "$out/matrix.n16.json" |
    tee "$out/matrix.n16.txt" | grep "^VERDICT"
  exit "${PIPESTATUS[0]}" ;;
seeded)
  # The serve path: the seeded bench through dsfront (distinct24 and distinct32, three runs each, the settings of arm-comb2), then this: every reply's
  # sha256 against the head's (records/seeded-1204/arm-comb2/texts.txt). Pass: "PASS: 168 of 168" (24 of 24 and 32 of 32 every run); 16 users 16 of 16.
  python3 "$here/seeded_sha_check.py" "${REF_TEXTS:-$here/../../../../../mgllm/ds41/records/seeded-1204/arm-comb2/texts.txt}" "$1" --users 24 32 ;;
gaps)
  sock=$1 journal=$2
  # DSGB10_LOG_DETAIL=1 on the engine. Rows: 4a (no gap past the bound), S (the longest gap at most two steps, 400 ms), 4b and 9 from the journal.
  # ARMS (each a start): as served; DSGB10_STEP_GROUPS=2; DSGB10_STEP_GROUPS=2 with DSGB10_NO_AHEAD=1 (no step queued behind the running one: every pause
  # meets a loop with nothing queued, the case of resting entries). Row 9 (no "serve: BUG" line in the journal) must hold in every arm, at 24 and 32
  # users, and every reply's token count equal to the one-group arm's.
  for u in 24 32; do
    python3 "$here/turns_gap_test.py" --socket "$sock" --users $u --max-new 512 --bound-ms 2000 --max-gap-ms 400 --journal "$journal"
  done ;;
graph)
  journal=$1 before=${2:-}
  # The start line "spec: batch step graphs: X MiB a rank for N graphs; each graph holds R row bodies, P draft-pass bodies ..." (spec.cu)
  # and the line before it, on every rank (rank 0's journal; the workers' logs have it too when --quiet is off).
  grep -h "spec: batch step graph" "$journal" | tail -4
  if [ -n "$before" ]; then
    # the engine before this build prints only the GiB of its "batch step graph" line: its figure x 1024
    a=$(grep -h "spec: [0-9]* batch step graph" "$before" | tail -1 | sed -n 's/.*(CPU), \([0-9.]*\) GiB.*/\1/p' | awk '{ printf "%.1f", $1 * 1024 }')
    b=$(grep -h "spec: batch step graphs:" "$journal" | tail -1 | sed -n 's/.*graphs: \([0-9.]*\) MiB.*/\1/p')
    echo "graph memory a rank: before ${a:-?} MiB, after ${b:-?} MiB"
    [ -n "$a" ] && [ -n "$b" ] && awk -v a="$a" -v b="$b" 'BEGIN { d = b - a; printf "difference %.1f MiB (a figure over 100 MiB goes back to the coordinator before anything is installed)\n", d; exit (d > 100) }'
  fi ;;
*) echo "unknown mode $mode" >&2; exit 2 ;;
esac

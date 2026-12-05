#!/usr/bin/env bash
# gpu-clock with ssh, sudo and nvidia-smi stood in: four "Sparks" (this one and three ssh
# targets). Checks: only the presets are applied (anything else exit 2, nothing run); each Spark gets
# "sudo -n nvidia-smi -lgc 0,LIMIT" (or "-rgc" for unlocked), judged by exit code AND output; a Spark that fails is
# named and the others are still set; the exit says whether every Spark applied the limit; each Spark's record
# (limit, at, ok, error) is written to its state file; a Spark ssh cannot reach yet is asked again within one deadline.
#   bash tools/test-gpu-clock.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
C="$HERE/gpu-clock"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin"

# sudo: run the command as is (logged)
cat > "$T/bin/sudo" <<'EOS'
#!/usr/bin/env bash
printf '%s %s\n' "${FAKE_HOST:-here}" "$*" >> "$LOGDIR/sudo.argv"
[[ ${1:-} == -n ]] && shift
exec "$@"
EOS
# ssh [-n] [-o opt ...] TARGET CMD: run CMD through a shell here as that Spark (FAKE_HOST), unless the target is in
# FAIL_SSH; $LOGDIR/down.<host> holds how many more tries find the Spark unreachable (exit 255)
cat > "$T/bin/ssh" <<'EOS'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$LOGDIR/ssh.argv"
while (( $# )); do case $1 in -o) shift 2;; -n) shift;; *) break;; esac; done
target=$1; shift
[[ " ${FAIL_SSH:-} " == *" $target "* ]] && { echo "ssh: connect to host $target: Connection refused" >&2; exit 255; }
if [[ -f $LOGDIR/down.$target ]]; then
  n=$(cat "$LOGDIR/down.$target")
  if (( n > 0 )); then echo $((n - 1)) > "$LOGDIR/down.$target"; echo "ssh: connect to host $target: Connection refused" >&2; exit 255; fi
fi
FAKE_HOST=$target exec bash -c "$*"
EOS
# nvidia-smi: log the arguments; answer as the driver does: $LOGDIR/smi.<host> ("RC text") if present, else success
cat > "$T/bin/nvidia-smi" <<'EOS'
#!/usr/bin/env bash
host=${FAKE_HOST:-here}
printf '%s %s\n' "$host" "$*" >> "$LOGDIR/smi.argv"
if [[ -f $LOGDIR/smi.$host ]]; then read -r rc text < "$LOGDIR/smi.$host"; echo "$text"; exit "$rc"; fi
case $1 in
  -lgc) echo "GPU clocks set to \"(gpuClkMin 0, gpuClkMax ${2#0,})\" for GPU 0000000F:01:00.0"; echo "All done.";;
  -rgc) echo "All done.";;  # driver 580.178.04: -rgc prints only this
  *) echo "bad args: $*"; exit 2;;
esac
EOS
chmod +x "$T/bin/"*
fails=0
ok()  { echo "ok:   $1"; }
bad() { echo "FAIL: $1"; fails=$((fails + 1)); }
# each Spark's record: <GPU_CLOCK_STATE_DIR>/<its label>/state
run() {
  rm -rf "$T/log" "$T/st"; mkdir -p "$T/log" "$T/st"
  for h in "${ANSWERS[@]:-}"; do [[ -n $h ]] && printf '%s\n' "${h#*=}" > "$T/log/smi.${h%%=*}"; done
  LOGDIR="$T/log" PATH="$T/bin:$PATH" GPU_CLOCK_STATE_DIR="$T/st" bash "$C" "$@" > "$T/out" 2>&1
  echo $? > "$T/rc"; touch "$T/log/smi.argv" "$T/log/ssh.argv" "$T/log/sudo.argv"
}
rc() { cat "$T/rc"; }
state() { cat "$T/st/${1:-$(hostname -s)}/state" 2>/dev/null; }

ANSWERS=(); run
[[ $(rc) == 2 && ! -s $T/log/smi.argv ]] && ok "no limit: usage error, nothing run" || bad "no limit: rc $(rc): $(cat "$T/out")"

run 2300 w1
[[ $(rc) == 2 && ! -s $T/log/smi.argv && ! -s $T/log/ssh.argv ]] && grep -q 'unlocked 2400 2200 2000 1800' "$T/out" &&
  ok "a limit outside the presets: refused (exit 2), the presets named, nothing run" || bad "2300: rc $(rc): $(cat "$T/out")"

run 2200 w1 w2 w3
[[ $(rc) == 0 ]] && ok "four Sparks set: exit 0" || bad "all set: rc $(rc): $(cat "$T/out")"
[[ $(grep -c 'GPU clock 2200' "$T/out") == 4 ]] && grep -q '^w2: GPU clock 2200' "$T/out" &&
  ok "one line a Spark, each naming the limit" || bad "lines: $(cat "$T/out")"
[[ $(grep -c -- ' -lgc 0,2200$' "$T/log/smi.argv") == 4 && $(grep -c -- '-rgc' "$T/log/smi.argv") == 0 ]] &&
  ok "nvidia-smi -lgc 0,2200 on each of the four" || bad "smi: $(cat "$T/log/smi.argv")"
[[ $(grep -c -- 'sudo.* -n nvidia-smi\|^[a-z0-9]* -n nvidia-smi' "$T/log/sudo.argv") == 4 ]] &&
  ok "through sudo -n" || bad "sudo: $(cat "$T/log/sudo.argv")"
[[ $(grep -c . "$T/log/ssh.argv") == 3 ]] && ok "three ssh targets, this Spark without ssh" || bad "ssh: $(cat "$T/log/ssh.argv")"
for h in $(hostname -s) w1 w2 w3; do
  python3 - "$(state "$h")" <<'EOP' || bad "state of $h: $(state "$h")"
import json, sys, time
v = json.loads(sys.argv[1])
assert v["limit"] == "2200" and v["ok"] is True and v["error"] is None and abs(v["at"] - time.time()) < 60, v
EOP
done
[[ $(ls "$T/st"/*/state 2>/dev/null | wc -l) == 4 ]] && ok "a state record on each of the four" || bad "records: $(ls "$T/st"/*)"

ANSWERS=("w2=1 Failed to set clocks: Not Supported"); run 2200 w1 w2 w3
[[ $(rc) == 1 ]] && grep -q '^w2: FAILED.*Not Supported' "$T/out" && [[ $(grep -c 'GPU clock 2200' "$T/out") == 3 ]] &&
  ok "a driver that refuses: named with its words, exit 1, the other three set" || bad "refused: rc $(rc): $(cat "$T/out")"
state w2 | grep -q '"ok": false' && state w2 | grep -q 'Not Supported' && ok "the failure recorded (ok false, the error)" || bad "failed record: $(state w2)"

ANSWERS=("w1=0 something unexpected"); run 2200 w1 w2
[[ $(rc) == 1 ]] && grep -q '^w1: FAILED' "$T/out" && ok "exit 0 but output of no clock being set: failed (the output is checked too)" ||
  bad "odd output: rc $(rc): $(cat "$T/out")"
ANSWERS=("w1=0 GPU clocks set to (0, 2200). Warning: ignored Error: not supported"); run 2200 w1
[[ $(rc) == 1 ]] && ok "an error word in the output: failed" || bad "error word: rc $(rc): $(cat "$T/out")"

ANSWERS=(); FAIL_SSH=w3 run 2200 w1 w2 w3
[[ $(rc) == 1 ]] && grep -q '^w3: FAILED' "$T/out" && [[ $(grep -c 'GPU clock 2200' "$T/out") == 3 ]] &&
  ok "a Spark ssh cannot reach: named, exit 1, the other three set" || bad "ssh down: rc $(rc): $(cat "$T/out")"

# an unreachable Spark (a worker still booting): asked again every RETRY_S within WAIT_S, then named
rm -rf "$T/log" "$T/st"; mkdir -p "$T/log" "$T/st"; echo 2 > "$T/log/down.w2"; echo 999 > "$T/log/down.w3"
LOGDIR="$T/log" PATH="$T/bin:$PATH" GPU_CLOCK_STATE_DIR="$T/st" GPU_CLOCK_WAIT=4 GPU_CLOCK_RETRY_S=1 \
  bash "$C" 2200 w1 w2 w3 > "$T/out" 2>&1; echo $? > "$T/rc"
[[ $(rc) == 1 ]] && grep -q '^w2: GPU clock 2200' "$T/out" && grep -q '^w3: FAILED.*no answer' "$T/out" &&
  grep -q 'not answering yet' "$T/out" && ok "an unreachable Spark: asked again until it answers; one that never does: named at the deadline" ||
  bad "retry: rc $(rc): $(cat "$T/out")"
[[ $(grep -c 'GPU clock 2200\|FAILED' "$T/out") == 4 && $(sed -n 1p "$T/out" | cut -d: -f1) == "$(hostname -s)" ]] &&
  ok "one line a Spark, in order, though they are set at once" || bad "order: $(cat "$T/out")"

echo 1 > "$T/log/down.w1"
LOGDIR="$T/log" PATH="$T/bin:$PATH" GPU_CLOCK_STATE_DIR="$T/st" GPU_CLOCK_WAIT=0 bash "$C" 2200 w1 > "$T/out" 2>&1
[[ $? == 1 ]] && grep -q '^w1: FAILED.*no answer' "$T/out" && ok "GPU_CLOCK_WAIT=0: one try" || bad "one try: $(cat "$T/out")"

ANSWERS=(); run unlocked w1
[[ $(rc) == 0 && $(grep -c -- ' -rgc$' "$T/log/smi.argv") == 2 && $(grep -c -- '-lgc' "$T/log/smi.argv") == 0 ]] &&
  grep -q 'GPU clock unlocked' "$T/out" && state w1 | grep -q '"limit": "unlocked"' &&
  ok "unlocked: nvidia-smi -rgc, recorded as unlocked" || bad "unlocked: rc $(rc): $(cat "$T/out") $(cat "$T/log/smi.argv")"

# the record cannot be written: the clock is applied, but the dashboard would be blind, so it is said and fails
rm -rf "$T/log" "$T/st"; mkdir -p "$T/log" "$T/st"; touch "$T/st/here-blocker"
LOGDIR="$T/log" PATH="$T/bin:$PATH" GPU_CLOCK_STATE_DIR="$T/st/here-blocker/x" bash "$C" 2200 > "$T/out" 2>&1
[[ $? == 1 ]] && grep -q 'FAILED.*record' "$T/out" && ok "an unwritable record: named, exit 1" || bad "no record: $(cat "$T/out")"

# an ssh session that stalls after it connected: the try is bounded too
cat > "$T/bin/ssh-stall" <<'EOS'
#!/usr/bin/env bash
sleep 30
EOS
chmod +x "$T/bin/ssh-stall"; mkdir -p "$T/stallbin"; ln -sf "$T/bin/ssh-stall" "$T/stallbin/ssh"
rm -rf "$T/log" "$T/st"; mkdir -p "$T/log" "$T/st"; t0=$(date +%s)
LOGDIR="$T/log" PATH="$T/stallbin:$T/bin:$PATH" GPU_CLOCK_STATE_DIR="$T/st" GPU_CLOCK_WAIT=3 GPU_CLOCK_RETRY_S=1 \
  bash "$C" 2200 w1 > "$T/out" 2>&1; echo $? > "$T/rc"; took=$(( $(date +%s) - t0 ))
[[ $(rc) == 1 ]] && (( took <= 25 )) && grep -q '^w1: FAILED' "$T/out" && ok "a stalled ssh session: named within its bound (${took} s)" ||
  bad "ssh stall: rc $(rc) after ${took} s: $(cat "$T/out")"

echo "test-gpu-clock: $fails failed"
exit $((fails > 0))

#!/usr/bin/env bash
# wait-addr with `ip` stood in (its addresses from a file the test writes), and pico-front.service + pico-ctl.sh install as they
# must use it. Checks: every address present -> exit 0 at once; one missing -> exit 1 after the timeout, naming it; one that comes
# 2 s late -> exit 0; FRONT_ARGS: only the --listen values (ADDR:PORT, [v6]:PORT) are waited for, never loopback, the node
# samplers' list or paths; the unit waits (ExecStartPre with a timeout under TimeoutStartSec) and install puts the tool in place.
#   bash tools/test-wait-addr.sh [UNIT [PICO_CTL]]    (the RED: a unit and pico-ctl.sh without the wait must FAIL)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W="$HERE/wait-addr"
UNIT=${1:-$HERE/../../deploy/pico-front.service}
CTL=${2:-$HERE/../../deploy/pico-ctl.sh}
T=$(mktemp -d); trap 'kill $(jobs -p) 2>/dev/null; rm -rf "$T"' EXIT
mkdir -p "$T/bin"
cat > "$T/bin/ip" <<'EOF'
#!/usr/bin/env bash
# ip -o addr show: one line an address, "N: IF inet ADDR/LEN ...", from $ADDRS
n=1; while read -r a; do [ -n "$a" ] || continue; f=inet; [[ $a == *:* ]] && f=inet6; echo "$n: eth0    $f $a/24 scope global eth0"; n=$((n + 1)); done < "$ADDRS"
EOF
chmod +x "$T/bin/ip"
export PATH="$T/bin:$PATH" ADDRS="$T/addrs"
fails=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; fails=$((fails + 1)); }
printf '127.0.0.1\n192.0.2.33\n198.51.100.11\nfd00::7\n' > "$ADDRS"
FRONT='--listen 198.51.100.11:8000 --tokenizer /home/u/model/tokenizer.json --node-stats 203.0.113.33:9760,203.0.113.34:9760 --media-addr 127.0.0.1:18951 --fan-tool /usr/local/bin/dgx-fan-fleet'
out=$("$W" 5 192.0.2.33 $FRONT 2>&1); rc=$?
[ $rc = 0 ] && [[ $out == *"assigned: 192.0.2.33 198.51.100.11 "* ]] && ok "all present: exit 0 ($out)" || bad "all present: exit $rc ($out)"
out=$("$W" 5 192.0.2.33 --listen '[fd00::7]:8000' 2>&1); rc=$?
[ $rc = 0 ] && [[ $out == *"fd00::7"* ]] && ok "an IPv6 --listen value is waited for: ($out)" || bad "IPv6: exit $rc ($out)"
printf '127.0.0.1\n192.0.2.33\n' > "$ADDRS"
s=$SECONDS; out=$("$W" 2 192.0.2.33 $FRONT 2>&1); rc=$?; d=$((SECONDS - s))
[ $rc = 1 ] && [[ $out == *"still not assigned here: 198.51.100.11"* ]] && [ $d -ge 2 ] && ok "one missing: exit 1 after ${d} s, named ($out)" || bad "one missing: exit $rc after ${d} s ($out)"
( sleep 2; echo 198.51.100.11 >> "$ADDRS" ) &
s=$SECONDS; out=$("$W" 10 192.0.2.33 $FRONT 2>&1); rc=$?; d=$((SECONDS - s))
[ $rc = 0 ] && [ $d -ge 1 ] && [ $d -lt 10 ] && ok "a late address: exit 0 after ${d} s ($out)" || bad "a late address: exit $rc after ${d} s ($out)"
out=$("$W" 1 127.0.0.1 --listen 127.0.0.1:8000 --media-addr 127.0.0.1:1 2>&1); rc=$?
[ $rc = 0 ] && [[ $out == *"nothing to wait for"* ]] && ok "loopback only: nothing to wait for" || bad "loopback only: exit $rc ($out)"
"$W" x 1.2.3.4 > /dev/null 2>&1; [ $? = 2 ] && ok "a bad timeout: exit 2" || bad "a bad timeout is not refused"
printf '127.0.0.1\n192.0.2.33\n198.51.100.11\n' > "$ADDRS"
out=$("$W" 2 192.0.2.33 --listen 198.51.100.11:8000 --dashboard-host 203.0.113.9 --media-addr 127.0.0.1:1 2>&1); rc=$?
[ $rc = 0 ] && [[ $out != *"203.0.113.9"* ]] && ok "red: an option's address value (--dashboard-host) is not waited for ($out)" || bad "red: an option's address value is waited for: exit $rc ($out)"
out=$("$W" 2 192.0.2.33 --tokenizer /x fd00::9 2>&1); rc=$?
[ $rc = 0 ] && ok "red: a bare IPv6 word after an option is not waited for ($out)" || bad "red: a bare IPv6 word after an option is waited for: exit $rc ($out)"
# the unit and the install (the RED: files without the wait)
pre=$(grep -E '^ExecStartPre=%h/dsgb10/bin/wait-addr [0-9]+ \$\{LAN_ADDR\} \$FRONT_ARGS$' "$UNIT")
ts=$(grep -E '^TimeoutStartSec=[0-9]+$' "$UNIT" | cut -d= -f2); wt=$(echo "$pre" | awk '{print $2}')
[ -n "$pre" ] && [ -n "$ts" ] && [ "$ts" -gt "${wt:-0}" ] && ok "the unit waits for its addresses ($pre; TimeoutStartSec=$ts)" ||
  bad "the unit does not wait for its addresses with a timeout under TimeoutStartSec ($UNIT)"
grep -q 'install -m 755 "$src/tools/wait-addr" "$BIN/wait-addr"' "$CTL" && ok "pico-ctl.sh install puts wait-addr in ~/dsgb10/bin" || bad "pico-ctl.sh install does not install wait-addr ($CTL)"
echo "test-wait-addr: $fails failed"
exit $((fails > 0))

#!/usr/bin/env python3
"""The host reserve: every Spark keeps at least --pool-free-gib of available memory while the engine runs.

The engine sizes its chunk pool at start so that each rank keeps --pool-free-gib free after the pool and everything the start
table counts as growing later (the ids line, the frames, the output queue, the image process, the Engram cache's growth). Nothing it
takes after its start may come out of that reserve. This test reads the reserve from rank 0's start line and every host's
MemAvailable, once or every --every seconds for --for seconds (run it beside a load: a soak, a long-context run, image requests).

  promise_test.py --log RANK0.log [--hosts h1,h2,h3,h4] [--for 0] [--every 10]     exit 0 PASS, 1 FAIL, 2 VOID

--log: rank 0's output from its start (e.g. `journalctl --user -u pico-engine -b -o cat > rank0.log`); the line read is
"chunk pool: ... (--pool-free-gib G: ...". --hosts: ssh targets of the other ranks' hosts, rank 0's host first ("local" reads this
host's /proc/meminfo); default: this host only. VOID when the engine was started without --pool-free-gib (the pool was sized by
--pool-tokens alone: no reserve was promised) or a host cannot be read.
"""
import argparse, re, subprocess, sys, time

POOL = re.compile(r"chunk pool: \d+ numbers of .*? on every rank \(.*?--pool-free-gib (\d+(?:\.\d+)?):")


def reserve_gib(log_path):
    with open(log_path, errors="replace") as f:
        for line in f:
            m = POOL.search(line)
            if m:
                return float(m.group(1))
    return None


def mem_available_gib(host):
    if host == "local":
        text = open("/proc/meminfo").read()
    else:
        r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, "cat /proc/meminfo"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return None
        text = r.stdout
    m = re.search(r"^MemAvailable:\s+(\d+) kB", text, re.M)
    return int(m.group(1)) / 1048576 if m else None


def main():
    ap = argparse.ArgumentParser(description="every Spark keeps --pool-free-gib available while the engine runs")
    ap.add_argument("--log", required=True, help="rank 0's output from its start")
    ap.add_argument("--hosts", default="local", help="comma-separated ssh targets, rank 0's host first; 'local' = this host")
    ap.add_argument("--for", dest="dur", type=float, default=0, help="seconds to keep reading (0: one reading)")
    ap.add_argument("--every", type=float, default=10, help="seconds between readings")
    a = ap.parse_args()
    keep = reserve_gib(a.log)
    if keep is None:
        print("promise_test: VOID: no '--pool-free-gib' in rank 0's chunk pool line (no reserve promised, or not the start's log)")
        return 2
    hosts = [h for h in a.hosts.split(",") if h]
    lowest: dict[str, float] = {}
    end = time.time() + a.dur
    readings = 0
    while True:
        for h in hosts:
            v = mem_available_gib(h)
            if v is None:
                print(f"promise_test: VOID: {h}'s MemAvailable could not be read")
                return 2
            lowest[h] = min(lowest.get(h, v), v)
        readings += 1
        if time.time() >= end:
            break
        time.sleep(a.every)
    bad = [h for h in hosts if lowest[h] < keep]
    for h in hosts:
        print(f"promise_test: {h}: lowest MemAvailable {lowest[h]:.2f} GiB over {readings} reading(s), reserve {keep:.1f} GiB"
              f"{'  BELOW' if h in bad else ''}")
    print(f"promise_test: {'FAIL' if bad else 'PASS'}: {len(hosts) - len(bad)} of {len(hosts)} hosts kept the reserve")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

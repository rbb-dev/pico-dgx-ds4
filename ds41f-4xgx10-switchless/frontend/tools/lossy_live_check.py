#!/usr/bin/env python3
"""The lossy MoE re-route switched while requests run (the dashboard's LOSSY MoE RE-ROUTE), checked through the front-end's own API.

Run it with nothing else on the engine (no users), the key on stdin:
  python3 -I lossy_live_check.py http://HOST:8000 [--streams 8] [--tokens 1200] [--limit-s 5] < KEY_FILE

  1. control: GET settings shows the re-route off and nothing pending; four copies of one greedy prompt sent together give the
     reference text (exact shared steps: the four are equal);
  2. `--streams` streaming requests of different prompts start and produce tokens;
  3. POST lossy true while they run: GET settings must show it in force, not pending, within `--limit-s` seconds (an engine
     that applies it only when no request is in flight shows it pending until the streams end: this check fails there);
     every stream must go on producing tokens after it;
  4. with the re-route on and the streams running, the four copies again: reported, not required, as the control that the
     comparison in 6 can see a change (they may differ from the reference);
  5. POST lossy false while the streams still run, the same limit;
  6. every stream ends with a finish reason and no error; the four copies once more must equal the reference text (off is off).
The re-route is put back off at the end whatever happened (waiting up to 300 s). Prints PASS / FAIL per check; exit 1 on a FAIL.
"""
import json, sys, threading, time, urllib.request

args = sys.argv[1:]
if not args or args[0].startswith("-"):
    sys.exit(__doc__)
URL = args[0].rstrip("/")
opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
STREAMS, TOKENS, LIMIT = opt("--streams", 8), opt("--tokens", 1200), opt("--limit-s", 5.0)
KEY = sys.stdin.readline().strip()
H = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
fails = 0


def check(ok, what):
    global fails
    fails += 0 if ok else 1
    print(("PASS  " if ok else "FAIL  ") + what, flush=True)


def call(method, path, body=None, timeout=60):
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), H, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def settings():
    s = call("GET", "/dashboard/api/v1/settings", timeout=10)
    return bool(s.get("lossy")), bool(s.get("lossy_pending"))


def switch(on, limit):
    """POST the re-route, then the seconds until GET settings shows it in force and not pending (None past `limit`)."""
    t0 = time.time()
    call("POST", "/dashboard/api/v1/settings", {"lossy": on}, timeout=10)
    while time.time() - t0 < limit:
        if settings() == (on, False):
            return time.time() - t0
        time.sleep(0.1)
    return None


MODEL = call("GET", "/v1/models", timeout=10)["data"][0]["id"]
COPY = {"model": MODEL, "temperature": 0, "max_tokens": 160,
        "messages": [{"role": "user", "content": "Explain in plain words how a ring buffer works, then give one use of it."}]}


def text(r):
    m = r["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")  # the front-end's field names (server.rs)


def four_copies():
    out = [""] * 4

    def one(i):
        out[i] = text(call("POST", "/v1/chat/completions", COPY, timeout=300))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out


class Stream(threading.Thread):
    TOPICS = ["a lighthouse keeper", "a bridge engineer", "a desert caravan", "a submarine cook", "a mountain rescue team",
              "a clockmaker's apprentice", "a night train", "a library at the end of the world", "a beekeeper", "a radio operator",
              "a glassblower", "a cartographer", "a ferry captain", "an orchard in winter", "a chess tournament", "a power cut"]

    def __init__(self, i):
        super().__init__(daemon=True)
        self.i, self.chunks, self.finish, self.error = i, 0, None, None

    def run(self):
        body = {"model": MODEL, "stream": True, "temperature": 0, "max_tokens": TOKENS,
                "messages": [{"role": "user", "content": f"Write a long story about {self.TOPICS[self.i % 16]}, in many short chapters."}]}
        try:
            req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), H, method="POST")
            with urllib.request.urlopen(req, timeout=1800) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    ev = json.loads(line[5:])
                    if "error" in ev:
                        self.error = str(ev["error"])[:200]
                        return
                    for c in ev.get("choices", []):
                        d = c.get("delta") or {}
                        if d.get("content") or d.get("reasoning_content"):
                            self.chunks += 1
                        if c.get("finish_reason"):
                            self.finish = c["finish_reason"]
        except Exception as e:  # noqa: BLE001: any failure of a stream is a FAIL of the check
            self.error = repr(e)[:200]


def wait_for(cond, limit, step=0.2):
    t0 = time.time()
    while time.time() - t0 < limit:
        if cond():
            return True
        time.sleep(step)
    return cond()


try:
    check(settings() == (False, False), "control: the lossy MoE re-route is off and nothing is pending")
    ref = four_copies()
    check(len(set(ref)) == 1, "control: four copies of one greedy prompt sent together are equal (exact shared steps)")
    ss = [Stream(i) for i in range(STREAMS)]
    [s.start() for s in ss]
    check(wait_for(lambda: all(s.chunks >= 20 for s in ss), 300), f"{STREAMS} streams are producing tokens")
    before = [s.chunks for s in ss]
    t_on = switch(True, LIMIT)
    check(t_on is not None, f"on while {STREAMS} streams run: in force, not pending, within {LIMIT:g} s"
          + (f" ({t_on:.2f} s)" if t_on is not None else " (still pending)"))
    check(wait_for(lambda: all(s.chunks >= b + 10 or s.finish for s, b in zip(ss, before)), 120),
          "every stream goes on after the switch (10 more chunks each)")
    on_copies = four_copies()
    print(f"INFO  with the lossy MoE re-route on beside the streams, the four copies {'differ from' if on_copies[0] != ref[0] else 'equal'}"
          " the reference (the control that the last comparison can see a change; not required)", flush=True)
    t_off = switch(False, LIMIT)
    check(t_off is not None, f"off while the streams run: in force, not pending, within {LIMIT:g} s"
          + (f" ({t_off:.2f} s)" if t_off is not None else " (still pending)"))
    check(wait_for(lambda: all(not s.is_alive() for s in ss), 1800, 1.0), "every stream ended")
    bad = [f"stream {s.i}: finish {s.finish}, error {s.error}" for s in ss if s.error or not s.finish]
    check(not bad, "every stream ended with a finish reason and no error" + ("" if not bad else ": " + "; ".join(bad)))
    after = four_copies()
    check(len(set(after)) == 1 and after[0] == ref[0], "after off: the four copies equal the reference text (off is off)")
finally:
    try:
        if settings() != (False, False):
            t = switch(False, 300)
            print(f"INFO  the lossy MoE re-route put back off: {'in force after %.1f s' % t if t is not None else 'STILL NOT OFF after 300 s'}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"INFO  could not read or set the lossy MoE re-route at the end: {e!r}"[:200], flush=True)
print("lossy_live_check: " + ("FAILED" if fails else "passed"), flush=True)
sys.exit(1 if fails else 0)

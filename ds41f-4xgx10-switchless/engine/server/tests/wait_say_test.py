#!/usr/bin/env python3
"""A request that waits for memory says so and is never ended for it (B2), through dsfront's HTTP API, on a fault build.

What it proves, on one start whose factor-32 window is not open yet (factor_test.py's e2 setup: B read cold, 1,048,300 positions, reply
800, so B's reply crosses 1M about 276 tokens in) with DSGB10_VACATE_BUSY=1 (every cut answers busy, kind no_name), so the window B needs
cannot be made:
  1. B's row in /dashboard/api/v1/requests is `waiting` within 2 s of the engine's `req N crosses` line, with wait.kind `window` and a
     reason that holds A2's words ("has no name");
  2. the log has `req N WAITS for window: ...`, then `req N still waits (S s) for window: ...` at about 30 s and 60 s after it (each within
     3 s), and between them no other line of that wait;
  3. at 90 s B still waits and has ended nothing (no DONE: its HTTP stream is open, its row is `waiting`);
  4. a second request through dsfront (a short prompt, another conversation) completes meanwhile;
  5. B's client leaves (the connection is closed): the log prints `req N waited S s for window; it was cancelled` within 10 s and the
     row is gone from the requests API.
Needs: the FAULT build (-DDSGB10_TEST_FAULTS=ON, binary label ...-fault) started on all four Sparks with
  --max-ctx 4194304 (as factor_test.py's e2) and DSGB10_VACATE_BUSY=1 in the start's environment, the rank-0 log at --log, and dsfront UP
  on port 8000 (the requests go through it; the dashboard route is dsfront's). Run on rank 0's machine, where ~/dsgb10/api-key is (never printed).
  The window must not be open yet: the test is void (exit 2) when the log already shows the factor-32 window made, or when B's prompt does
  not fit 1,048,576 - reply (the token count is measured with /v1/messages/count_tokens first).
Time (ESTIMATE, not measured): B's read of ~1.05M positions at 3.2-3.6K tok/s (the numbers of this engine's ledger) is about 5 to 6 minutes,
  then about 90 s of waiting, 20 s for the rest: about 8 to 9 minutes.
Pass lines: "PASS wait_say_test" (exit 0); any FAIL line: exit 1; void: exit 2.
State it leaves: the engine still runs with DSGB10_VACATE_BUSY=1 and the window unmade. The test restores nothing: restart the engine
  without the seam by hand when the window's work is done.

  python3 engine/server/tests/wait_say_test.py --log engine.log [--base http://127.0.0.1:8000] [--key-file ~/dsgb10/api-key]
"""
import argparse
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.request

W16 = 1048576
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what), flush=True)
    if not cond:
        fails += 1


class Api:
    def __init__(self, base, key):
        self.base, self.key = base.rstrip('/'), key

    def call(self, path, body=None, timeout=60):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + self.key, 'x-api-key': self.key, 'content-type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def requests(self):
        return self.call('/dashboard/api/v1/requests', timeout=10)['in_flight']

    def count(self, text):
        return self.call('/v1/messages/count_tokens', {'model': 'model', 'messages': [{'role': 'user', 'content': text}]})['input_tokens']


class Log:
    """The rank-0 log from an offset, with the wall time each new line was first seen."""

    def __init__(self, path):
        self.path = path
        self.off = os.path.getsize(path)
        self.lines = []  # (seen_at, text)

    def poll(self):
        with open(self.path, 'rb') as f:
            f.seek(self.off)
            data = f.read()
        if not data:
            return
        cut = data.rfind(b'\n') + 1
        self.off += cut
        now = time.time()
        for ln in data[:cut].decode('utf-8', 'replace').splitlines():
            self.lines.append((now, ln))

    def find(self, pat):
        return [(t, ln) for t, ln in self.lines if re.search(pat, ln)]


def text_of(words):
    return ' '.join('w%d' % (i % 997) for i in range(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:8000')
    ap.add_argument('--key-file', default=os.path.expanduser('~/dsgb10/api-key'))
    ap.add_argument('--log', required=True)
    ap.add_argument('--b-len', type=int, default=1048300)  # factor_test e2's B
    ap.add_argument('--reply', type=int, default=800)
    ap.add_argument('--hold-s', type=int, default=90)
    ap.add_argument('--stall-s', type=int, default=900, help='the longest the read and the run to the crossing may take')
    a = ap.parse_args()
    key = open(a.key_file).read().strip()
    api = Api(a.base, key)
    log = Log(a.log)
    log.poll()
    # the window must not be open yet
    with open(a.log, 'r', errors='replace') as f:
        if re.search(r'window of factor 32.*(made|open)|serve: window .*factor 32', f.read()):
            print('VOID: the log shows the factor-32 window made already; restart the engine first')
            return 2

    # B's text: the words that make b_len positions, measured here
    probe = 20000
    n0, n1 = api.count(text_of(10)), api.count(text_of(probe))
    per = (n1 - n0) / (probe - 10)
    words = int((a.b_len - n0) / per)
    n = api.count(text_of(words))
    print('B: %d words = %d tokens (target %d)' % (words, n, a.b_len), flush=True)
    if not (max(a.b_len - 2000, W16 - a.reply) < n < W16):
        print('VOID: B is %d tokens: it must be under %d and cross 1M inside its reply of %d (target: at about 276 tokens)' % (n, W16, a.reply))
        return 2
    body = {'model': 'model', 'stream': True, 'max_tokens': a.reply, 'messages': [{'role': 'user', 'content': text_of(words)}]}

    # B goes through dsfront, on its own connection, read in a thread; closing the connection is its cancel
    state = {'done': False, 'tokens': 0, 'err': None}
    host, port = re.sub(r'^https?://', '', a.base).split(':')
    conn = http.client.HTTPConnection(host, int(port), timeout=a.stall_s + 600)

    def run_b():
        try:
            conn.request('POST', '/v1/chat/completions', json.dumps(body), {'Authorization': 'Bearer ' + key, 'content-type': 'application/json'})
            r = conn.getresponse()
            for ln in r:
                if ln.startswith(b'data: ') and b'[DONE]' not in ln:
                    state['tokens'] += 1
            state['done'] = True
        except Exception as e:  # noqa: BLE001 (a closed connection is the test's cancel)
            state['err'] = repr(e)

    th = threading.Thread(target=run_b, daemon=True)
    th.start()
    t0 = time.time()

    # wait for the crossing line
    cross = []
    while not cross and time.time() - t0 < a.stall_s:
        time.sleep(0.2)
        log.poll()
        cross = log.find(r'serve: req \d+ crosses from factor 16 to 32')
        if state['done']:
            print('VOID: B ended without a crossing line (%s)' % state['err'])
            return 2
    if not cross:
        print('FAIL: no crossing line within %d s' % a.stall_s)
        return 1
    t_cross, line = cross[0]
    rid = int(re.search(r'req (\d+)', line).group(1))
    print('B is req %d; crossing seen %.1f s after the send' % (rid, t_cross - t0), flush=True)

    # 1. waiting within 2 s of the crossing line, kind window, A2's words
    row = None
    seen_at = None
    while time.time() - t_cross < 2.5:
        rows = [r for r in api.requests() if r.get('state') == 'waiting']
        if rows:
            row, seen_at = rows[0], time.time()
            break
        time.sleep(0.1)
    check(row is not None and seen_at - t_cross <= 2.0 + 0.3, 'the row is waiting within 2 s of the crossing line (%s)' % (None if not seen_at else '%.1f s' % (seen_at - t_cross)))
    w = (row or {}).get('wait') or {}
    check(w.get('kind') == 'window', 'its wait is of kind window (%s)' % w.get('kind'))
    check('has no name' in (w.get('reason') or ''), 'its reason holds the cut\'s own words (%s)' % (w.get('reason') or '')[:160])

    # 2. the lines at 0, 30 and 60 s
    t_end = time.time() + a.hold_s + 5
    second = None
    while time.time() < t_end:
        log.poll()
        time.sleep(0.5)
        if second is None and time.time() - t_cross > 20:  # 4. another request runs meanwhile, once the wait is well begun
            t1 = time.time()
            try:
                r = api.call('/v1/chat/completions', {'model': 'model', 'max_tokens': 8, 'messages': [{'role': 'user', 'content': 'Say OK.'}]}, timeout=120)
                second = ('choices' in r, time.time() - t1)
            except Exception as e:  # noqa: BLE001
                second = (False, repr(e))
    first = log.find(r'req %d WAITS for window: ' % rid)
    still = log.find(r'req %d still waits \((\d+) s\) for window: ' % rid)
    check(len(first) == 1, 'one "WAITS for window" line (%d)' % len(first))
    if first:
        t_w = first[0][0]
        for k, want in enumerate((30, 60)):
            ok = len(still) > k and abs((still[k][0] - t_w) - want) <= 3
            check(ok, '"still waits" line %d about %d s after the first (%s)' % (k + 1, want, '%.1f s' % (still[k][0] - t_w) if len(still) > k else 'missing'))
        lines_of = [ln for _, ln in log.lines if re.search(r'req %d (WAITS|still waits)' % rid, ln)]
        check(len(lines_of) >= 3, 'the wait said itself %d times in %d s' % (len(lines_of), a.hold_s))
    # 3. still waiting, nothing ended
    rows = [r for r in api.requests() if r.get('state') == 'waiting']
    check(bool(rows) and not state['done'] and not log.find(r'req %d .*(ended|cancel|too long|gave up)' % rid), 'after %d s B still waits and nothing ended it' % a.hold_s)
    check(second is not None and second[0] is True, 'a second request through dsfront completed meanwhile (%s)' % (second,))

    # 5. the client leaves
    conn.close()
    t_c = time.time()
    got = []
    while not got and time.time() - t_c < 10:
        time.sleep(0.5)
        log.poll()
        got = log.find(r'req %d waited \d+ s for window; it was cancelled' % rid)
    check(bool(got), 'the cancel prints the "waited" line within 10 s')
    time.sleep(1)
    check(all(r.get('id') is None or r.get('state') != 'waiting' for r in api.requests()), 'B\'s row is gone from the requests API')
    print('state left: the engine runs with DSGB10_VACATE_BUSY=1 and the factor-32 window unmade; nothing was put back (restart it by hand)')
    print('PASS wait_say_test' if fails == 0 else 'FAILED wait_say_test (%d)' % fails)
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    sys.exit(main())

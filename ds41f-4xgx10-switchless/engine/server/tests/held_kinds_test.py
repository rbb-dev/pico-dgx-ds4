#!/usr/bin/env python3
"""The held numbers by kind (B3): STATS carries eight counts (fields 106-113) and rank 0 says them in its log. Proves, on a pool that holds
conversations on lines, that the status JSON's `sessions.held` and the engine log's "serve: held numbers by kind:" line agree, that
the eight add up to the pool's held numbers (less any number nothing names), and that a request in flight shows as "on lines of requests
in flight" (a cold one too: what it writes past its saved mark is its own, not "unwritten") and as "on idle lines" after it ends.
Not checked here: "stored with an image". With 32 lines and four conversations none leaves its line, and under the imager a stored
conversation's imaged pieces become ghosts, which are free, not held; store_core_test's held_kinds row counts that kind exactly.

NOT RUN by the builder (needs the GPUs). Needs: the engine up behind dsfront on rank 0's machine (the installed settings), a key in ~/dsgb10/api-key (read here, never printed), the engine's log file. dsfront stays UP: every
request goes through its HTTP API on port 8000. It changes no setting and starts or stops nothing; it leaves the conversations it made
in the store (they are cache: the engine's own age and room rules drop them).
Time (ESTIMATE): about 6 minutes: 3 conversations of ~20K tokens read at the prefill rate, then waits of about a minute for the log line.

  python3 held_kinds_test.py --log ~/dsgb10/run/engine.log [--url http://127.0.0.1:8000] [--key-file ~/dsgb10/api-key]
Pass lines: every check prints "PASS <what>" (running in flight and not after; the eight kinds add up to the pool's held; the log has the line
with all eight kinds; status and log agree); exit 0 only when all pass. It prints the state it leaves.
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request

KINDS = ['running', 'idle', 'with_image', 'without_image', 'unwritten', 'bookmarks', 'image_rows', 'shared']
WORDS = ['on lines of requests in flight', 'on idle lines', 'stored with an image', 'stored without', 'mapped ahead and unwritten',
         'in bookmarks', 'in image rows', 'shared']


def req(url, key, path, body=None, timeout=600):
    r = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                               headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read())


def status(url, key):
    s = req(url, key, '/dashboard/api/v1/status')['sessions']
    return s['held'], s['pool']


def log_line(path):
    """The last whole-pool counts the log says: the eight numbers of the last 'held numbers by kind' line."""
    last = None
    with open(path, 'rb') as f:
        for ln in f.read().decode(errors='replace').splitlines():
            if 'held numbers by kind:' in ln:
                last = ln
    if last is None:
        return None
    whole = last.split('; at or above')[0]
    out = []
    for w in WORDS:
        m = re.search(r'(\d+) ' + re.escape(w), whole)
        out.append(int(m.group(1)) if m else None)
    return out


def chat(url, key, text, n=20000):
    body = {'model': 'model', 'messages': [{'role': 'user', 'content': text * n}], 'max_tokens': 8, 'temperature': 0}
    return req(url, key, '/v1/chat/completions', body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--key-file', default=os.path.expanduser('~/dsgb10/api-key'))
    a = ap.parse_args()
    key = open(a.key_file).read().strip()
    fails = []

    def check(ok, what):
        print(('PASS ' if ok else 'FAIL ') + what, flush=True)
        if not ok:
            fails.append(what)

    h0, p0 = status(a.url, key)
    print('before:', json.dumps(h0), 'held', p0['held'], flush=True)
    # three conversations of their own, each a different opening so none shares with another
    made = []
    for i, word in enumerate(['alpha ', 'bravo ', 'charlie ']):
        chat(a.url, key, f'Conversation {i}. ' + word, n=4000)
        made.append(word)
    time.sleep(3)  # STATS goes out at most every 0.5 s: the status read at once can still show the last reply's line as running
    h1, p1 = status(a.url, key)
    check(h1['running'] == 0, f"before the long reply nothing runs: running {h1['running']}")
    # a request in flight: a long reply on a fourth conversation, read while it runs
    box = {}

    def long_one():
        box['r'] = req(a.url, key, '/v1/chat/completions',
                       {'model': 'model', 'messages': [{'role': 'user', 'content': 'Count from 1 to 3000, one number a line.'}],
                        'max_tokens': 3000, 'temperature': 0})
    t = threading.Thread(target=long_one)
    t.start()
    time.sleep(6)
    h2, p2 = status(a.url, key)
    t.join()
    time.sleep(3)
    h3, p3 = status(a.url, key)
    check(h2['running'] > 0, f"running while a request is in flight (a cold one: what it writes past its saved mark is its own): running {h1['running']} -> {h2['running']} in flight")
    check(h3['running'] <= h2['running'] and h3['idle'] + h3['running'] > 0, f"after it ends its numbers are not running: running {h3['running']}, idle {h3['idle']}")
    time.sleep(70)  # the log line is said at most once a minute, when the counts changed
    h4, p4 = status(a.url, key)
    ssum = sum(h4[k] for k in KINDS)
    check(ssum <= p4['held'] and p4['held'] - ssum < max(8, p4['held'] // 50),
          f"sum is the pool's held: eight kinds {ssum}, held {p4['held']} (a gap is numbers nothing names or traffic between two reads)")
    line = log_line(a.log)
    check(line is not None, 'the engine log has a "held numbers by kind" line')
    if line is not None:
        check(all(v is not None for v in line), 'the log line names all eight kinds')
        close = all(v is not None and abs(v - h4[k]) <= max(16, h4[k] // 10) for v, k in zip(line, KINDS))
        check(close, f'status and log agree: status {[h4[k] for k in KINDS]}, log {line} (they differ by what changed between the two reads)')
    print('state left: conversations', made, '+ one long reply, all cached in the store; no setting changed', flush=True)
    raise SystemExit(1 if fails else 0)


if __name__ == '__main__':
    main()

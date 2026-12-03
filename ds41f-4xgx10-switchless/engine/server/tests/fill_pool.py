#!/usr/bin/env python3
"""G2's premise for D417 (design 6.2, start 3): fill the engine's pool with stored conversations until fewer than --free-under numbers
are free, so the Engram grow that follows must evict and move. Each conversation is a slice of the token file (a different start for
each, so no two share a prefix), --len tokens, one new token, kept (F_KEEP). Prints the STATS pool_free after each and the end state.
Exit 0: the pool is under --free-under; 2: --max conversations sent and it is not (the premise does not hold: G2 is void).
The fill ends only when STATS image_pending is 0 (no image job still queued: the free numbers left are the top ones); exit 2 when it is not.
The last line names the conversation count (`landing --fillers N`).
usage: fill_pool.py --socket S --tokens T.npy [--len 60000] [--free-under 100] [--max 60]
Needs the tests' directory on sys.path (serve_test.py, move_lib.py beside it, or PYTHONPATH)."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the tests' folder (python3 -I leaves it off sys.path)
from move_lib import stats_by_name  # noqa: E402
from serve_test import DONE, Engine, load_npy_i32  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--len', type=int, default=60000)
    ap.add_argument('--free-under', type=int, default=100, dest='free_under')
    ap.add_argument('--max', type=int, default=60)
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    s = stats_by_name(e)
    print('start: pool_free %d, conversations on lines %d' % (s['pool_free'], s['conv_on_lines']), flush=True)
    n = 0
    for i in range(a.max):
        if s['pool_free'] < a.free_under:
            break
        off = (i * 7919) % max(1, len(T) - a.len)
        prompt = [int(x) for x in T[off:off + a.len]]
        rid, _ = e.submit(0x0f17_0000 + i, prompt, max_new=1, keep=True, stop=())
        while True:  # this request's DONE (other frames are dropped)
            t, p = e.frame()
            if t == DONE and int.from_bytes(p[:8], 'little') == rid:
                break
        n += 1
        s = stats_by_name(e)
        print('conversation %d stored: pool_free %d, conversations on lines %d' % (i + 1, s['pool_free'], s['conv_on_lines']), flush=True)
    for _ in range(240):  # image_pending 0: the imager has settled everything it queued
        s = stats_by_name(e)
        if s['image_pending'] == 0:
            break
        time.sleep(0.5)
    ok = s['pool_free'] < a.free_under and s['image_pending'] == 0
    print('conversations stored: %d (landing --fillers %d --fill-len %d); image_pending %d' % (n, n, a.len, s['image_pending']))
    print('%s: pool_free %d (under %d needed), conversations on lines %d' % ('FULL' if ok else 'NOT FULL', s['pool_free'], a.free_under, s['conv_on_lines']))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())

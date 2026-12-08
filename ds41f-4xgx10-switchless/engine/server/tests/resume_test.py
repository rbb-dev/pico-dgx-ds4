#!/usr/bin/env python3
"""Interleaved prefill and resumes: more sessions decode than there are slots (--slots 2), taking turns, with a small pool
(--pool-tokens small, --disk-gib 0). Checks that every session's response equals the same session decoding alone (greedy).
It aims at a resume that reads its whole context again in pieces; whether a run reached that branch shows only in the
engine's log ("resumes in pieces"). Through rank 0's socket.

  resume_test.py --socket S --tokens T.npy [--ctx 40000] [--new 400]      exit 0 when every response is bit-equal

Gap-rule row: --ctx 20000 --want-pieces 1 --log-cmd 'cat RANK0_LOG': a context under --interleave-whole-rows, whose resumes beside the
other sessions are read in pieces only with the gap rule (before it, whole); judged: rank 0's log gains at least that many "resumes in
pieces" lines during the run (red on an engine without the gap rule, or started with --no-interleave: 0), and every response is
still bit-equal to the session alone. A resume reads its context again only when its session has left the store, so the sessions must
outnumber what the slots and the store hold together (--sessions N, --stride: e.g. 8 sessions of 20,000 tokens, 21,000 apart, beside
--slots 2 and a store of a few dozen chunks for conversations); with 3 sessions and 2 slots one finishes first and none ever leaves.
"""
import argparse
import shlex
import struct
import subprocess
import sys
import time

from serve_test import DONE, PROGRESS, REASONS, TOKENS, Engine, load_npy_i32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--ctx', type=int, default=40000)
    ap.add_argument('--new', type=int, default=400)
    ap.add_argument('--sessions', type=int, default=3, help='sessions decoding together (more than the slots and the store hold: '
                    'a paused one then leaves the store, and its resume reads its context again)')
    ap.add_argument('--stride', type=int, default=50000, help='where each session\'s prompt starts in the tokens, apart')
    ap.add_argument('--log-cmd', default='', help="a command printing rank 0's log (for --want-pieces)")
    ap.add_argument('--want-pieces', type=int, default=0, help='"resumes in pieces" lines the run must add to the log (0: not judged)')
    a = ap.parse_args()

    def pieces():
        if not a.log_cmd:
            return None
        return subprocess.run(shlex.split(a.log_cmd), capture_output=True, text=True).stdout.count('resumes in pieces')
    p0 = pieces()
    T = list(load_npy_i32(a.tokens))
    e = Engine(a.socket)
    S = 0x7265736d00000000 | (int(time.time() * 1000) & 0xffffffff) << 8
    N = a.sessions
    if (N - 1) * a.stride + a.ctx > len(T):
        raise SystemExit('resume_test: %d sessions of %d tokens %d apart need %d tokens; the file has %d' % (N, a.ctx, a.stride, (N - 1) * a.stride + a.ctx, len(T)))
    prompts = [T[i * a.stride:i * a.stride + a.ctx] for i in range(N)]
    alone = [e.run(S + 10 + i, p, max_new=a.new, n_top=2, keep=False, stop=()) for i, p in enumerate(prompts)]
    reqs = {e.submit(S + 1 + i, p, max_new=a.new, n_top=2, keep=False, stop=())[0]: i for i, p in enumerate(prompts)}
    out = {i: {'ids': [], 'lp': [], 'top': []} for i in range(N)}
    done = set()
    while len(done) < N:
        t, p = e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            o = out[reqs[r]]
            o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
            off = 16 + 4 * n
            if fl & 1:
                o['lp'] += struct.unpack('<%df' % n, p[off:off + 4 * n])
                off += 4 * n
            if fl & 2:
                pairs = struct.unpack('<' + 'If' * (n * 2), p[off:off + 16 * n])
                for i in range(n):
                    o['top'].append(list(zip(pairs[4 * i::2][:2], pairs[4 * i + 1::2][:2])))
        elif t == DONE:
            r, reason = struct.unpack('<QI', p[:12])
            done.add(r)
            print('session %d: %s, %d tokens' % (reqs[r], REASONS[reason], len(out[reqs[r]]['ids'])))
        elif t != PROGRESS:
            raise RuntimeError('frame %#x' % t)
    ok = True
    for i in range(N):
        eq = out[i]['ids'] == alone[i]['ids'] and out[i]['lp'] == alone[i]['lp'] and out[i]['top'] == alone[i]['top']
        n = 0
        while n < min(len(out[i]['ids']), len(alone[i]['ids'])) and out[i]['ids'][n] == alone[i]['ids'][n]:
            n += 1
        print('session %d together vs alone: %s (tokens equal %d/%d)' % (i, 'BIT-EQUAL' if eq else 'DIFFER', n, len(alone[i]['ids'])))
        ok = ok and eq
    if a.want_pieces:
        p1 = pieces()
        got = None if p0 is None or p1 is None else p1 - p0
        print('"resumes in pieces" lines during the run: %s (want at least %d)' % (got, a.want_pieces))
        ok = ok and got is not None and got >= a.want_pieces
    print('resume_test: %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Copy drafting past the mirror's cap (model/copy.h: each slot's mirror is a ring of its latest cap positions), through rank 0's
socket. With --slots 32 --max-ctx 4194304 the copy arena (512 MiB) gives each slot a ring of 2,097,152 positions, so a conversation
of 2,200,000 positions is past it. The prompt is the tokens file tiled (its period, the file's length, is far below the cap), so the
reply goes on copying text whose source lies within the last cap positions: the copy drafter must find it there.

  F: --len positions (default 2,200,000), prefilled once (kept, one token); then a run forked from it decodes --max-new tokens.
  The engine's log line for that run, "serve: req R drafts: N verify steps, V drafts verified and A accepted per step", must say
  A >= --min-accept (default 20). Measured on 186142b, whose mirror stopped at cap: 5.01 accepted per step over 170 steps (the
  neural drafter alone), against 47.67 for the same text at 1,000,000 positions. With --below N a conversation of N positions
  (under the cap) runs the same way first, as the reference of what copying gives there.

  --save-ref FILE writes the run's tokens and log-probabilities (run it on the engine before this change); --ref FILE checks
  this engine's run equals them bit for bit (the ring changes which drafts are verified, never a token).

  python3 ring_copy_gpu.py --socket S --tokens T.npy --log ENGINE_LOG [--len 2200000] [--below 1000000] [--max-new 1024]
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x72696e6700000000  # 'ring'
fails = 0
DRAFTS = re.compile(r'serve: req (\d+) drafts: (\d+) verify steps, ([0-9.]+) drafts verified and ([0-9.]+) accepted per step')


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def tile(T, n, shift=0):
    return [T[(i + shift) % len(T)] for i in range(n)]


def drafts_of(log, rid, timeout=30):
    """(verify steps, verified, accepted per step) of request rid in the engine's log; None when the line never came"""
    t_end = time.time() + timeout
    while time.time() < t_end:
        with open(log, errors='replace') as f:
            for line in f:
                m = DRAFTS.search(line)
                if m and int(m.group(1)) == rid:
                    return int(m.group(2)), float(m.group(3)), float(m.group(4))
        time.sleep(1)
    return None


def run(e, name, sid, prompt, max_new, log):
    t0 = time.time()
    r = e.start(name + '0', sid, prompt, max_new=1, n_top=0)
    e.pump(lambda: e.finished(r), timeout=3600)
    print('  %s: %d positions prefilled, %s, %.1f s' % (name, len(prompt), e.recs[r]['done']['reason'], time.time() - t0))
    r = e.start(name, sid + 0x100, prompt, base=sid, max_new=max_new, n_top=0, keep=False)
    e.pump(lambda: e.finished(r), timeout=1800)
    d = e.recs[r]['done']
    tps = (d['completion'] - 1) / max(1e-9, d['decode_us'] / 1e6)
    st = drafts_of(log, r)
    print('  %s: %d tokens, %s, decode %.1f tok/s; drafts: %s' % (
        name, d['completion'], d['reason'], tps,
        'no line for req %d in %s' % (r, log) if st is None else '%d verify steps, %.2f verified and %.2f accepted per step' % st))
    return r, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True, help='an int32 .npy of real text, far shorter than the cap (its length is the period)')
    ap.add_argument('--log', required=True, help="rank 0's engine log (engine-test.sh: ~/dsgb10/logs/engine-ring_copy_gpu.log)")
    ap.add_argument('--len', type=int, default=2200000, help='the conversation past the cap')
    ap.add_argument('--below', type=int, default=0, help='a conversation under the cap first, for reference (0: none)')
    ap.add_argument('--max-new', type=int, default=1024)
    ap.add_argument('--min-accept', type=float, default=20.0, help='drafts accepted per step past the cap, at least')
    ap.add_argument('--save-ref', help="write the run's tokens and log-probabilities here (the engine before this change)")
    ap.add_argument('--ref', help='the --save-ref file: the run must equal it')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)
    print('engine: %s, context %d; tokens file %d (the period)' % (e.name, e.max_ctx, len(T)))
    if e.max_ctx < a.len + a.max_new + 64 or len(T) > 1000000:
        print('ring_copy_gpu: needs --max-ctx above --len + --max-new and a tokens file under 1,000,000 tokens')
        return 2
    if a.below:
        print('1. under the cap (the reference)')
        run(e, 'B', S0 + 1, tile(T, a.below, 3), a.max_new, a.log)
    print('2. past the cap')
    r, st = run(e, 'F', S0 + 2, tile(T, a.len, 3), a.max_new, a.log)
    check(st is not None, "the engine's log has the run's drafts line (started with DSGB10_LOG_DETAIL=1, --log the right file)")
    if st is not None:
        check(st[2] >= a.min_accept, 'past the cap (%d positions): %.2f drafts accepted per step, at least %.1f (186142b: 5.01, the '
              'neural drafter alone)' % (a.len, st[2], a.min_accept))
    rec = e.recs[r]
    if a.save_ref:
        json.dump({'ids': rec['ids'], 'lp': rec['lp']}, open(a.save_ref, 'w'))
        print('ring_copy_gpu: the run saved to %s' % a.save_ref)
    if a.ref:
        old = json.load(open(a.ref))
        check(rec['ids'] == old['ids'], 'the run\'s tokens equal the reference\'s (%d tokens)' % len(rec['ids']))
        check(rec['lp'] == old['lp'], 'and so do its log-probabilities')
    for s in (S0 + 1, S0 + 2):
        try:
            e.release(s)
        except Exception:  # a session that was never made
            pass
    print('ring_copy_gpu: %s' % ('PASS' if not fails else '%d FAILED' % fails))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

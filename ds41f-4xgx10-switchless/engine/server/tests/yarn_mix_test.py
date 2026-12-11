#!/usr/bin/env python3
"""Rows of different YaRN factors in one decode step (docs/engine.md, "Batching and graphs"), through rank 0's socket: each
request must give what it gives alone, bit for bit (tokens and log-probabilities, greedy), whether its steps hold rows of its
own factor only or rows of another factor too. Needs a server with --slots 4 or more and --max-ctx 2097152 or more (4194304
for --long64), started with --log.

  A: a conversation of --a-len positions at factor 16 (under 1,048,576), L: one of --l-len at factor 32 (past 1,048,576),
  F (--long64): one of --f-len at factor 64 (past 2,097,152), S: a short one at factor 16. A, L and F are prefilled once
  (kept, one token); every run then forks its own session from that one (base) with the same prompt, so its reads are short
  and the runs differ only in what decodes beside them.

  1. A alone; L alone; (F alone)                 the references
  2. A beside S (a step of factor-16 rows only)   A equals its run alone
  3. A beside L (a step holding factors 16 and 32) A and L equal their runs alone
  4. (--long64) A beside L beside F               each equals its run alone

With DSGB10_YARN_MIX=0 on the server (the control) the factors take turns: the bits must be the same; the overlap counts
(tokens of one request while the other was in flight) are printed, not checked.

  python3 engine/server/tests/yarn_mix_test.py --socket S --tokens T.npy [--a-len N] [--l-len N] [--long64] [--max-new N]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x79726d7800000000  # 'yrmx'
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def tile(T, n, shift=0):
    """n tokens of T from `shift` on, wrapping (prompts longer than the tokens file)"""
    return [T[(i + shift) % len(T)] for i in range(n)]


def same(name, rec, ref):
    d = next((i for i, (a, b) in enumerate(zip(rec['ids'], ref['ids'])) if a != b), None)
    check(rec['ids'] == ref['ids'], '%s: its tokens equal its run alone (%d tokens, %s)%s' % (
        name, len(rec['ids']), rec['done']['reason'], '' if rec['ids'] == ref['ids'] else
        ': first difference at %s of %d' % (d, len(ref['ids']))))
    check(rec['lp'] == ref['lp'], '%s: and so do its log-probabilities' % name)


def overlap(e, r, o):
    """tokens of r that came while o was between its first token and its end"""
    t0, t1 = e.recs[o]['t_tok'][0], e.recs[o]['done']['t']
    return sum(t0 < t < t1 for t in e.recs[r]['t_tok'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--a-len', type=int, default=1000000, help="A's prompt: factor 16, near the 1M window's end")
    ap.add_argument('--l-len', type=int, default=1100000, help="L's prompt: factor 32 (past 1,048,576)")
    ap.add_argument('--f-len', type=int, default=2200000, help="F's prompt: factor 64 (past 2,097,152), with --long64")
    ap.add_argument('--long64', action='store_true', help='run F too (a server with --max-ctx 4194304)')
    ap.add_argument('--max-new', type=int, default=256, help='tokens each run decodes')
    ap.add_argument('--save-ref', help='write each run alone (tokens, log-probabilities) to this JSON file and stop: run on the '
                    'engine before this change, whose factor-32/64 rows compute their rotation (no table tail)')
    ap.add_argument('--ref', help="the --save-ref file: each run alone must equal it (catches a tail fault every run shares)")
    ap.add_argument('--expect-mix', action='store_true', help='each request decoded tokens while the other was in flight')
    ap.add_argument('--wide', type=int, default=20, help='5. L beside this many short factor-16 rows (steps past 16 rows: the '
                    'wide steps, whose groups of 16 read the offsets from r0 > 0); 0: skip')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    if a.l_len <= 1048576 or a.a_len >= 1048576 or (a.long64 and a.f_len <= 2097152):
        print('yarn_mix_test: --a-len under 1,048,576, --l-len past it, --f-len past 2,097,152')
        return 2
    P = {'A': tile(T, a.a_len, 7), 'L': tile(T, a.l_len, 99)}
    if a.long64:
        P['F'] = tile(T, a.f_len, 3)
    S = tile(T, 3000, 55)
    sid = {'A': S0 + 1, 'L': S0 + 2, 'F': S0 + 3}
    used = list(sid.values()) if a.long64 else [sid['A'], sid['L']]
    nxt = [100]

    def fork(name, **kw):
        """a run of `name`: a session of its own forked from the prefilled one, the same prompt"""
        nxt[0] += 1
        return e.start(name, S0 + nxt[0], P[name], base=sid[name], max_new=a.max_new, n_top=0, keep=False, **kw)

    print('0. the conversations, prefilled once (kept, one token each)')
    for name in P:
        t0 = time.time()
        r = e.start(name + '0', sid[name], P[name], max_new=1, n_top=0)
        e.pump(lambda: e.finished(r), timeout=3600)
        print('  %s: %d positions, %s, %.1f s' % (name, len(P[name]), e.recs[r]['done']['reason'], time.time() - t0))

    print('1. each alone')
    ref = {}
    for name in P:
        r = fork(name)
        e.pump(lambda: e.finished(r))
        ref[name] = e.recs[r]
        d = ref[name]['done']
        print('  %s alone: %d tokens, %s, decode %.1f tok/s' % (name, d['completion'], d['reason'],
                                                                (d['completion'] - 1) / max(1e-9, d['decode_us'] / 1e6)))

    if a.save_ref:
        json.dump({n: {'ids': ref[n]['ids'], 'lp': ref[n]['lp']} for n in ref}, open(a.save_ref, 'w'))
        print('yarn_mix_test: references saved to %s (%s)' % (a.save_ref, ', '.join(ref)))
        for s_ in used:
            e.release(s_)
        return 0
    if a.ref:
        old = json.load(open(a.ref))
        for n in ref:
            check(n in old, '%s: in the reference file' % n)
            if n in old:
                same('%s alone against the engine before this change' % n, ref[n], old[n])

    print('2. A beside S (factor 16 only)')
    rs = e.start('S', S0 + 50, S, max_new=4 * a.max_new, n_top=0, keep=False)
    e.pump(lambda: e.ntok(rs) >= 1)
    ra = fork('A')
    e.pump(lambda: e.finished(ra, rs))
    same('A beside S', e.recs[ra], ref['A'])
    print('    A decoded %d of its tokens while S was in flight' % overlap(e, ra, rs))

    def together(names, title):
        print(title)
        rids = [fork(n) for n in names]
        e.pump(lambda: e.finished(*rids), timeout=1800)
        for n, r in zip(names, rids):
            same('%s beside %s' % (n, ', '.join(x for x in names if x != n)), e.recs[r], ref[n])
        for n, r in zip(names, rids):  # the pace beside the others: tokens over the wall time from its first token to its end
            rec = e.recs[r]
            span = rec['done']['t'] - rec['t_tok'][0]
            print('    %s beside the others: %d tokens in %.1f s from its first token: %.1f tok/s (alone %.1f)' % (
                n, len(rec['ids']), span, (len(rec['ids']) - 1) / max(1e-9, span),
                (ref[n]['done']['completion'] - 1) / max(1e-9, ref[n]['done']['decode_us'] / 1e6)))
        for n, r in zip(names, rids):
            for m, o in zip(names, rids):
                if o != r:
                    ov = overlap(e, r, o)
                    print('    %s decoded %d of its tokens while %s was in flight' % (n, ov, m))
                    if a.expect_mix:
                        check(ov > 0, '%s decoded while %s was in flight (the steps held both factors)' % (n, m))

    together(['A', 'L'], '3. A beside L (factors 16 and 32 in one step)')
    if a.long64:
        together(['A', 'L', 'F'], '4. A beside L beside F (factors 16, 32 and 64)')
    if a.wide:
        print('5. L beside %d short factor-16 rows (wide steps)' % a.wide)
        shorts = [e.start('W%d' % i, S0 + 60 + i, tile(T, 3000, 200 + 17 * i), max_new=8 * a.max_new, n_top=0, keep=False)
                  for i in range(a.wide)]
        e.pump(lambda: all(e.ntok(x) >= 1 for x in shorts))
        rl = fork('L')
        e.pump(lambda: e.finished(rl, *shorts), timeout=3600)
        same('L beside %d short rows' % a.wide, e.recs[rl], ref['L'])
        print('    L decoded %d of its tokens while the first short row was in flight' % overlap(e, rl, shorts[0]))
    for s in used:
        e.release(s)
    print('yarn_mix_test: %s' % ('FAILED (%d)' % fails if fails else 'passed'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

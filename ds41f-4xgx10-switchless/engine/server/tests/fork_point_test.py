#!/usr/bin/env python3
"""The fork point (server/win_snaps.h), through rank 0's socket (serve_test.py's client): a conversation that began as a fork
keeps a restart point where it left its base, so the next one that begins the same way starts there.

  1. A, long. B, a fork of A at --p: A's first window snapshot is past --p, so B reads its prompt cold (under both rules).
     B's prompt is so long that the thinning rule alone would not take a snapshot at the fork point; then B grows.
  2. C, a fork of B at --p. Without the rule B has no snapshot at or below --p: reused 0. With it: reused the fork point.
     C's reply against the same prompt read cold and, with the rule, against K2: the same prompt restarted at the same position
     from K1, a short conversation that keeps that snapshot under either rule (were C to differ from cold and not from K2, a
     restart there would differ from a cold read without the fork point too).
  3. C, whose point came with B's snapshots, grows past where the thinning rule would drop it. D, a fork of C at --p.
  4. C goes back below its fork point and grows again: a fork of it there finds only what the thinning rule keeps.
  5. A fork of B while B decodes, and 6. one while a 60,000-position turn of B is read in pieces. Each fork's first token against
     the cold read's, its next turn against that prompt read cold, and B's next turn goes on from its history's end. A check of
     the path, which is there without the rule too: only what the forks reuse differs. (B's reply is not compared with B alone:
     a batch's logprobs are not a single request's.)
  7. Measured, not judged: four conversations decode and a 40,000-position prompt arrives, as a fork of B and as one that names no
     base: its time to the first token and the decoders' longest wait for a token meanwhile. Each runs twice, the second is the
     reading. Both are read in pieces beside the decoders (the gap rule: beside decoding sessions the gap decides); the fork's rest (under
     --interleave-whole-rows) as a brief reader, whose decoders get the run's edge between its pieces. Before the gap rule the fork's rest
     was read whole (measured: first token 2.56 s, the decoders' longest wait 2.43 s; the cold one 9.31 s and 0.59 s).
     --gap-rule on judges it: every reading's decoders' longest wait at most --wait-max (0.75 s), a cold prompt of --under (3,000) rows
     too, and (with --logs and DSGB10_LOG_DETAIL=1) rank 0's line names the fork's read a brief reader; --gap-rule off (an engine
     without the gap rule) wants the fork's wait over 1.5 s. --decoders 8 runs step 7 beside eight.

--expect new: an engine with the rule; --expect old: one without it (the forks of B and D reuse less). An engine without it fails
--expect new at what they reuse, and one with it fails --expect old there.

  python3 engine/server/tests/fork_point_test.py --expect old|new --socket S --tokens T.npy [--logs rank0.log ... rank3.log]
exit 0 when every check passes. --logs: the four ranks' logs from the start of an engine started with --setenv DSGB10_STORE_CHECK=1:
their digests of the store must be equal line by line. About 490,000 positions are prefilled.
"""
import argparse
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from move_lib import digests_equal, wait_logs  # noqa: E402
from serve_test import PROGRESS, bits, load_npy_i32, show  # noqa: E402
from slice_test import Mux  # noqa: E402
from snap_test import bound  # noqa: E402

S0 = 0x666f726b70740000  # 'forkpt'
fails = 0


class Rig(Mux):
    """Mux that also keeps how many rows of each request's prompt have been read."""

    def __init__(self, path):
        self.read = {}
        super().__init__(path)

    def frame(self):
        t, p = super().frame()
        if t == PROGRESS:
            rid, rows, _ = struct.unpack('<QII', p[:16])
            self.read[rid] = rows
        return t, p


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def turn(e, name, sid, prompt, **kw):
    o = e.run(sid, prompt, max_new=16, n_top=2, stop=(), **kw)
    show(name, o)
    check(not o['error'] and len(o['ids']) == 16, '%s: 16 tokens, no error' % name)
    return o


def cut_to(T, at, n, differ):
    """n ids of T from `at` on (or a little later), the first of them none of `differ`: the prompts part exactly there."""
    while T[at] in differ:
        at += 1
    return T[at:at + n]


def turn_and_fork(e, B, prompt, max_new, begun, F, pf):
    """B's turn and, once begun(its request), the fork F of B with the prompt pf: both requests' records."""
    rb = e.start('B', B, prompt, max_new=max_new)
    e.pump(lambda: begun(rb) or e.finished(rb))
    rf = e.start('F', F, pf, base=B, max_new=1, n_top=2)
    e.pump(lambda: e.finished(rb, rf))
    for x in (e.recs[rb], e.recs[rf]):
        d = x['done']
        check(d['reason'] == 'length' and not d['error'], '%s: prompt %d, reused %d, %d tokens, %s %s' % (
            x['name'], d['prompt'], d['cached'], len(x['ids']), d['reason'], d['error']))
    return e.recs[rb], e.recs[rf]


def arrival(e, dec, name, sid, prompt, base):
    """`prompt` arrives while `dec` decode: prints its time to the first token and the decoders' longest wait for a token; returns
    (its request id, the time to its first token, the decoders' longest wait)."""
    t0 = time.time()
    rid = e.start(name, sid, prompt, base=base, max_new=1)
    e.pump(lambda: e.finished(rid))
    t1 = e.recs[rid]['t_tok'][0] if e.recs[rid]['t_tok'] else time.time()
    e.pump(lambda: all(e.recs[r]['t_tok'][-1] > t1 or e.recs[r]['done'] for r in dec))
    e.release(sid)
    d = e.recs[rid]['done']
    print('  MEASURED %s: reused %d, %d read; first token after %.2f s; the decoders\' longest wait %.2f s, %d tokens between them meanwhile%s' % (
        name, d['cached'], d['prompt'] - d['cached'], t1 - t0, longest_wait(e, dec, t0, t1),
        sum(t0 < t < t1 for r in dec for t in e.recs[r]['t_tok']), ' ' + d['error'] if d['error'] else ''))
    sys.stdout.flush()
    return rid, t1 - t0, longest_wait(e, dec, t0, t1)


def longest_wait(e, rids, t0, t1):
    """The longest time between two tokens of one of the requests that has any part in [t0, t1]."""
    w = 0.0
    for r in rids:
        t = e.recs[r]['t_tok']
        w = max([w] + [y - x for x, y in zip(t, t[1:]) if y > t0 and x < t1])
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--expect', choices=('old', 'new'), required=True)
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--p', type=int, default=13500, help='where the conversations part')
    ap.add_argument('--a', type=int, default=100000, help="A's prompt")
    ap.add_argument('--b', type=int, default=60000, help="B's first prompt")
    ap.add_argument('--b2', type=int, default=100000, help='what B grows to')
    ap.add_argument('--c2', type=int, default=25000, help='what C grows to')
    ap.add_argument('--cut', type=int, default=9000, help='where C goes back to')
    ap.add_argument('--every', type=int, default=1024, help="the engine's --snap-every")
    ap.add_argument('--turn', type=int, default=60000, help="what B's turn of step 6 adds")
    ap.add_argument('--long', type=int, default=40000, help="step 7's prompt")
    ap.add_argument('--logs', nargs=4, help="the four ranks' logs (DSGB10_STORE_CHECK=1)")
    ap.add_argument('--decoders', type=int, default=4, help="step 7's decoding conversations (at most 16)")
    ap.add_argument('--gap-rule', choices=('none', 'on', 'off'), default='none',
                    help="step 7 judged: on = an engine with the gap rule (every reading's decoders' wait at most --wait-max), off = one without it")
    ap.add_argument('--wait-max', type=float, default=0.75, help='the gap rule: the gap (0.6 s) and an allowance for the run edge and the client')
    ap.add_argument('--under', type=int, default=3000, help="the gap rule: a cold prompt under the whole-read line (about 3,900 rows beside four)")
    a = ap.parse_args()
    t_start = time.time()
    T = [int(x) for x in load_npy_i32(a.tokens)]
    assert len(T) >= 250000, 'the token file is too short'
    p, every, fp = a.p, a.every, a.p // a.every * a.every
    new = a.expect == 'new'

    def kept(n):
        """The restart point at or below p that the thinning rule alone leaves a conversation whose last prompt was n long (16 new tokens)."""
        return bound(p, n + 15, every)

    # the sizes must tell the two rules apart
    assert a.cut < fp and fp >= 2 * every and a.b < a.b2
    assert kept(a.a) == 0, 'A has a restart point under --p: B would not read cold'
    assert bound(fp, a.b, every) != fp, "B's prompt would leave the fork point's snapshot anyway"
    assert kept(a.b2) == 0, 'B keeps a restart point under --p anyway'
    assert 0 < kept(a.c2) < fp, 'C keeps the fork point anyway'

    e = Rig(a.socket)
    A, B, C, D, F, K1, K2 = [S0 + i for i in range(1, 8)]
    X = S0 + 0xff  # the cold read (not kept)
    print('engine: %s, context %d; expecting the %s rule; the fork point is %d' % (e.name, e.max_ctx, a.expect, fp))

    print('1. A, and B that forks it')
    turn(e, 'A cold', A, T[:a.a])
    pb = T[:p] + cut_to(T, 100000, a.b - p, {T[p]})
    b1 = turn(e, 'B fork of A', B, pb, base=A)
    check(b1['cached'] == 0, 'B read its prompt cold (reused %d)' % b1['cached'])
    pb2 = pb + list(b1['ids'])
    pb2 += T[150000:150000 + a.b2 - len(pb2)]
    b2 = turn(e, 'B grows', B, pb2)
    check(b2['cached'] >= len(pb), 'B went on from its own history (reused %d)' % b2['cached'])

    print('2. C forks B')
    pc = T[:p] + cut_to(T, 200000, 2000, {T[p], pb[p]})
    c = turn(e, 'C fork of B', C, pc, base=B)
    want = fp if new else 0
    check(c['cached'] == want, 'C reused %d (the %s rule: %d)' % (c['cached'], a.expect, want))
    cold = turn(e, 'C cold', X, pc, keep=False)
    check(cold['cached'] == 0 and bits('C vs cold', c, cold), "C's tokens and logprobs are the cold read's")
    if new:
        turn(e, 'K1 cold', K1, T[:p] + cut_to(T, 204000, 2000, {T[p], pc[p]}))
        k2 = turn(e, 'K2 fork of K1', K2, pc, base=K1)
        check(k2['cached'] == fp and bits('C vs K2', c, k2), 'C is what a restart at %d without a fork point gives (K2 reused %d)' % (fp, k2['cached']))

    print('3. C grows, and D forks it')
    pc2 = pc + list(c['ids'])
    pc2 += T[208000:208000 + a.c2 - len(pc2)]
    turn(e, 'C grows', C, pc2)
    d = turn(e, 'D fork of C', D, T[:p] + cut_to(T, 220000, 2000, {T[p], pc[p]}), base=C)
    want = fp if new else kept(a.c2)
    check(d['cached'] == want, 'D reused %d (the %s rule: %d)' % (d['cached'], a.expect, want))

    print('4. C goes back to %d, below its fork point' % a.cut)
    pc3 = T[:a.cut] + cut_to(T, 224000, a.c2 - a.cut, {T[a.cut]})
    c3 = turn(e, 'C back', C, pc3)
    check(c3['cached'] <= a.cut, 'C restarted at or below %d (reused %d)' % (a.cut, c3['cached']))
    f = turn(e, 'F fork of C', F, pc3[:p] + cut_to(T, 244000, 2000, {pc3[p]}), base=C)
    check(f['cached'] == kept(a.c2), 'F reused %d: the fork point went with the history (under either rule %d)' % (f['cached'], kept(a.c2)))

    hist = pb2 + list(b2['ids'])
    pn = pc + cut_to(T, 246000, 300, set())
    cold_n = turn(e, 'C +300 cold', X, pn, keep=False)
    G1, G2 = S0 + 8, S0 + 9
    for what, sid, new_ids, max_new, begun, flying in (
            ('5. a fork of B while B decodes', G1, T[247000:247200], 200, lambda r: e.ntok(r) >= 20, lambda b: b['done']['t']),
            ('6. a fork of B while a turn of B is read in pieces', G2, T[20000:20000 + a.turn], 16, lambda r: e.read.get(r, 0) > 0,
             lambda b: b['t_tok'][0] if b['t_tok'] else 0)):
        print(what)
        prompt = hist + new_ids
        b, f = turn_and_fork(e, B, prompt, max_new, begun, sid, pc)
        check(f['done']['t'] < flying(b), 'B was in flight all the while: the fork was answered %.2f s before that ended' % (flying(b) - f['done']['t']))
        want = fp if new else 0
        check(f['done']['cached'] == want, 'the fork reused %d (the %s rule: %d)' % (f['done']['cached'], a.expect, want))
        check(f['ids'] == cold['ids'][:1] and f['lp'] == cold['lp'][:1], "the fork's first token and its logprob are the cold read's")
        g = turn(e, 'the fork +300', sid, pn)
        check(g['cached'] >= len(pc) - 1 and bits('the fork +300 vs cold', g, cold_n), "the fork's next turn is the cold read's (reused %d)" % g['cached'])
        hist = prompt + list(b['ids'])
        b2 = turn(e, "B's next turn", B, hist + T[248000:248200])
        # the last token of a reply is sampled and not yet in the history, and a restart is at an even position
        check(b2['cached'] >= len(hist) - 2, 'B went on from the end of its %d positions (reused %d)' % (len(hist) - 1, b2['cached']))
        hist += T[248000:248200] + list(b2['ids'])

    print('7. a prompt of %d arrives while %d conversations decode' % (a.long, a.decoders))
    pl = T[:p] + cut_to(T, 150000, a.long - p, {T[p], pb[p]})
    ds = [S0 + 16 + i for i in range(a.decoders)]
    dec = [e.start('decoder %d' % i, ds[i], T[30000 + 3000 * i:31000 + 3000 * i], max_new=20000) for i in range(a.decoders)]
    e.pump(lambda: all(e.ntok(r) >= 50 for r in dec))
    t0 = time.time()
    e.pump(lambda: time.time() > t0 + 2)
    print("  MEASURED nothing arriving for 2 s: the decoders' longest wait %.3f s" % longest_wait(e, dec, t0, t0 + 2))
    got = {}
    arrivals = [('a fork of B', B, pl, 32), ('no base', 0, pl, 32)]
    if a.gap_rule != 'none':  # a prompt just under the whole-read line, read in one run, also within the gap
        arrivals.append(('under the line', 0, cut_to(T, 200000, a.under, set()), 40))
    for name, base, prompt7, off in arrivals:
        for k, run in enumerate(('to warm', 'the reading')):
            got[name, run] = arrival(e, dec, '%s, %s' % (name, run), S0 + off + k, prompt7, base)
            t0 = time.time()
            e.pump(lambda: time.time() > t0 + 1)
    if a.gap_rule == 'on':  # judged: beside decoding sessions no prompt keeps them waiting past the gap and an allowance
        for name, _, _, _ in arrivals:
            rid, ttft, wait = got[name, 'the reading']
            check(wait <= a.wait_max, "red: %s: the decoders' longest wait %.2f s is at most %.2f s (before the gap rule a fork's remainder of up to "
                  "32,768 rows was read in one run: 2.43 s measured)" % (name, wait, a.wait_max))
        if a.logs:
            rid = got['a fork of B', 'the reading'][0]
            text = open(a.logs[0], errors='replace').read()
            check(('req %d read in pieces beside decoders, a brief reader' % rid) in text,
                  "rank 0's log says the fork's remainder was read as a brief reader (req %d; needs DSGB10_LOG_DETAIL=1)" % rid)
    elif a.gap_rule == 'off':  # the engine before the gap rule: the fork's remainder is read whole and the decoders wait for it
        check(got['a fork of B', 'the reading'][2] > 1.5, "the engine before the gap rule: the fork's remainder kept the decoders waiting %.2f s (over 1.5 s)"
              % got['a fork of B', 'the reading'][2])
    print('  the decoders ran throughout' if not any(e.recs[r]['done'] for r in dec) else '  VOID: a decoder ended before the last reading')
    for r in dec:
        e.cancel(r)
    e.pump(lambda: e.finished(*dec))

    for s in [A, B, C, D, F, K1, K2, G1, G2] + ds:
        e.release(s)
    if a.logs:
        wait_logs(a.logs)
        eq, counts = digests_equal(a.logs)
        check(eq and counts[0] > 0, "the four ranks' store digests are equal line by line (%s lines)" % counts)
    else:
        print("  (no --logs: the ranks' store digests were not compared)")
    print('%.0f s' % (time.time() - t_start))
    print('fork_point_test: %s' % ('%d failed' % fails if fails else 'all checks pass'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

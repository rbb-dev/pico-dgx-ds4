#!/usr/bin/env python3
"""A fork that restores its base's OLDER end bookmark (serve.cpp admit, resend::save_moves_end), through rank 0's socket.

The path: a fork B of a base A that is idle on its line takes A's line (src_live); choose() plans B's restart from A's end bookmark
(kEnd) when it lies at end_pos < A's history end E (a checkpoint saved A's line at end_pos, then A decoded further), B's common
prefix p is in [end_pos, E - 128) (A's live ring no longer covers it) and no window snapshot lies in (end_pos, p]. Before 12-08 the
base's save in B's own command moved A's end bookmark to E (kStSnapEnd) before B's kStRestoreEnd: B got E's rings and carries over
a cache cut at end_pos.

  1. A1: A's first turn (prompt --a, greedy, --m1 tokens): its history is E0 = the DONE's n_hist. Idle --flush-s seconds: the
     engine's checkpoint (served config: --keep-gib, --ssd-flush-s) saves A's line with its end bookmark at E0, the line kept.
  2. A2: A goes on (its history, a short user turn, --m2 tokens): A's history ends at E > E0 + 128; no multiple of --every lies in
     (E0, E0 + --d].
  3. K: a conversation with A1's prompt and reply (the same greedy ids), checkpointed the same way: its end bookmark at E0 is true.
  4. B: a fork of A whose prompt is A's ids up to E0 + --d, then text A never had. B2: the same prompt as a fork of K. Both must
     restore at E0 (the DONE's cached tokens = E0: the kEnd path is taken) and B must equal B2 bit for bit (ids and logprobs).
  5. C: the same prompt read cold (no base): compared to numerics (close), information only.

If "B restarts at A's end bookmark E0" fails, the precondition was missed (a checkpoint fell between A2 and B and moved A's bookmark
to E): run again; it is not the defect's RED.
RED, an engine before 12-08: step 4's "B against B2" DIFFERs (B restored E's state). GREEN: BIT-EQUAL.
  python3 engine/server/tests/fork_end_test.py --socket S --tokens T.npy [--flush-s 35]
The engine must run with its served settings (DSGB10 served.h: --keep-gib, the SSD tier) so that checkpoint() runs while idle;
--flush-s must exceed its --ssd-flush-s (30 by default). exit 0 when every check passes.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine, bits, close, load_npy_i32, show  # noqa: E402

S0 = 0x666b656e64000000  # 'fkend'
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--a', type=int, default=5 * 1024 + 100, help="A's first prompt (E0 = a + m1 - 1 lands just past a multiple of --every)")
    ap.add_argument('--m1', type=int, default=64)
    ap.add_argument('--m2', type=int, default=300, help="A's second turn, short so that no checkpoint falls between it and B: E > E0 + 128 + --d")
    ap.add_argument('--d', type=int, default=20, help="B's common prefix past E0")
    ap.add_argument('--every', type=int, default=1024, help="the engine's --snap-every")
    ap.add_argument('--flush-s', type=float, default=35.0, help="idle wait for the engine's checkpoint (> its --ssd-flush-s)")
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    A, K, B, B2, C = S0 + 1, S0 + 2, S0 + 3, S0 + 4, S0 + 5
    for s in (A, K, B, B2, C):
        e.release(s)

    print('1. A1 and K: the same first turn; idle for the checkpoint')
    p1 = list(T[0:a.a])
    a1 = e.run(A, p1, max_new=a.m1, n_top=2, stop=())
    show('A1', a1)
    k1 = e.run(K, p1, max_new=a.m1, n_top=2, stop=())
    show('K', k1)
    check(a1['ids'] == k1['ids'], 'K replies as A1 (its history is A1\'s)')
    E0 = a1['n_hist']
    check(E0 == len(p1) + len(a1['ids']) - 1, 'A\'s history after its first turn: %d positions' % E0)
    nxt = (E0 // a.every + 1) * a.every
    check(E0 + a.d < nxt, 'no window snapshot in (E0 %d, p %d]: the next multiple of %d is %d' % (E0, E0 + a.d, a.every, nxt))
    time.sleep(a.flush_s)

    print('2. A2: A decodes on past its bookmark')
    histA = p1 + list(a1['ids'][:-1])
    user = list(T[200000:200050])
    p2 = histA + [a1['ids'][-1]] + user
    a2 = e.run(A, p2, max_new=a.m2, n_top=2, stop=())
    show('A2', a2)
    E = a2['n_hist']
    check(E > E0 + a.d + 128, 'A\'s history ends at %d, past p + 128 (A\'s live ring does not reach p)' % E)
    seqA = p2 + list(a2['ids'])

    print('3/4. B (a fork of A) and B2 (a fork of K, whose bookmark at E0 is true): the same prompt')
    p = E0 + a.d
    tail = list(T[230000:230300])
    while tail[0] == seqA[p]:
        tail = tail[1:]
    pb = seqA[:p] + tail
    b = e.run(B, pb, base=A, max_new=64, n_top=2, stop=())
    show('B (fork of A)', b)
    b2 = e.run(B2, pb, base=K, max_new=64, n_top=2, stop=())
    show('B2 (fork of K)', b2)
    check(b['cached'] == E0, 'B restarts at A\'s end bookmark E0 = %d (the kEnd path): reused %d' % (E0, b['cached']))
    check(b2['cached'] == b['cached'], 'B2 restarts where B does: reused %d' % b2['cached'])
    check(bits('B against B2', b, b2), 'B equals the same restart from a true bookmark at E0, bit for bit')

    print('5. C: the same prompt read cold (information)')
    c = e.run(C, pb, max_new=64, n_top=2, stop=(), keep=False)
    show('C (cold)', c)
    close('B against cold', b, c)
    for s in (A, K, B, B2):
        e.release(s)
    print('fork_end_test: %s' % ('FAILED' if fails else 'all ok'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

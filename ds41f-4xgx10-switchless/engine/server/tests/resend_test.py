#!/usr/bin/env python3
"""A prompt sent again, through rank 0's socket (serve_test.py's client): the same prompt of n ids twice in its own session (a
regenerate: the second request rewinds into the session's own reply), then once more as a fork of that session (another conversation
that begins with the same prompt), then cold in a fresh session.

The common prefix is n - 1 ids (the last prompt position runs again for its logits). An odd n restarts at n - 1, from the window
snapshot at the prompt's end. An even n needs an odd restart point, which a window snapshot cannot give (it keeps no ratio-2 carry),
and with CED the decoder's rings hold only the replay's last 128 positions, so it restarts at n - 128 from the encoder's snapshot there
(serve.cpp pe_enc_snap): 128 positions read again, never the whole prompt and never only the last window snapshot below it.

Checks, for each n:
  - the regenerate and the fork restart at n - 1 (odd n) or n - 128 (even n), or later;
  - every reply bit for bit the cold one's (serve_test.bits: every token and every token's logprob).
The lengths include 1,758 and 1,770, the two regenerates that reused 1,024 ids, and odd neighbours of each even one.

Engine settings: the served ones (served.h: CED on, not --exact; DSGB10_REUSE_EXACT=1, so the one-position remainder of an odd n takes
the prefill path and its reply is the cold one's), production or engine-test.sh; tokens file of at least 3,000 ids.
  python3 engine/server/tests/resend_test.py --socket S --tokens T.npy [--lengths 624,625,1758,1770,1771,2048,2049]
Exit 0: every check passes; 1: a restart point or a reply differs.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine, bits, load_npy_i32, show  # noqa: E402

S0 = 0x7265736e00000000  # 'resn'


def want_at_least(n):
    return n - 1 if n % 2 else n - 128


def one(e, T, i, n):
    S = S0 + 16 * i
    p = T[:n]
    a = e.run(S, p, max_new=32, n_top=2)
    show('n %d first' % n, a)
    b = e.run(S, p, max_new=32, n_top=2)
    show('n %d sent again' % n, b)
    f = e.run(S + 1, p, max_new=32, n_top=2, base=S)
    show('n %d fork, same prompt' % n, f)
    c = e.run(S + 2, p, max_new=32, n_top=2, keep=False)
    show('n %d cold' % n, c)
    res = []
    w = want_at_least(n)
    for name, o in (('sent again', b), ('fork', f)):
        ok = w <= o['cached'] <= n - 1
        print('  %-26s restart at %d (want %d to %d): %s' % (name, o['cached'], w, n - 1, 'ok' if ok else 'NOT REUSED (%d of %d ids read again)' % (n - o['cached'], n)))
        res.append(ok)
    res.append(bits('first vs cold', a, c))
    res.append(bits('sent again vs cold', b, c))
    res.append(bits('fork vs cold', f, c))
    e.release(S + 1)
    e.release(S)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--lengths', default='624,625,1758,1770,1771,2048,2049')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    res = []
    for i, n in enumerate(int(x) for x in a.lengths.split(',')):
        res += one(e, T, i, n)
    print('resend_test: %d of %d checks pass' % (sum(res), len(res)))
    return 0 if all(res) else 1


if __name__ == '__main__':
    sys.exit(main())

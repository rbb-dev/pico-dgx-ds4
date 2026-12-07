#!/usr/bin/env python3
"""The prompt attention by rows (DSGB10_PF_DP) on the four Sparks, bit for bit: one cold prompt of each length in --lens through rank 0's
socket, one at a time, greedy; then one with the runtime abliteration (the engine needs --ablit; --no-ablit leaves it out) and a conversation
of two turns, whose second is read on from the first's kept state. Every token's id, logprob and top two are recorded, in bit_probe.py's
format. Run it on an engine started with --setenv DSGB10_PF_DP=0 (it is served on), then on the same binary with
  --setenv DSGB10_PF_DP=1 --setenv DSGB10_PF_DP_ROWS=1     (every pass by rows, the short ones too)
and compare the two files. Run with no front-end connected.

  row_attn_bits.py --socket S --tokens T.npy --out A.json [--lens N,N,..] [--new 64] [--no-ablit]
  bit_probe.py --compare A.json B.json         exit 0 when every token, logprob and top-two pair is the same

The lengths cover a pass in which rank 3 owns no rows (20), under and over the 128-row replay, the default threshold (1,023 / 1,024), the MoE's
two forms (2,520 / 2,521), a whole pass of 8,192 and of 16,384 rows and one token more, passes of unequal size, and two long prompts.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LENS = '20,100,128,130,1001,1023,1024,1025,2520,2521,4099,8192,8193,16384,16385,20000,150000,150001'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True, help='an int32 .npy of token ids (real text)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--lens', default=LENS)
    ap.add_argument('--new', type=int, default=64)
    ap.add_argument('--no-ablit', action='store_true')
    args = ap.parse_args()
    from serve_test import Engine, load_npy_i32, show  # noqa: E402
    toks = load_npy_i32(args.tokens)
    lens = [int(x) for x in args.lens.split(',')]
    if max(lens + [4600]) + 17011 > len(toks):
        ap.error('%d tokens in %s: too few for a prompt of %d' % (len(toks), args.tokens, max(lens)))
    e = Engine(args.socket)
    base = 0x7261740000000000 | (int(time.time() * 1000) & 0xffffffffff) << 8  # 'rat', then fresh ids per run
    out, bad = [], 0

    def one(name, session, prompt, warm=False, **k):
        nonlocal bad
        o = e.run(session, prompt, max_new=args.new, n_top=2, **k)
        show(name, o)
        if o['reason'] not in ('stop', 'length') or bool(o['cached']) != warm:
            print('FAIL: %s ended %s with %d tokens cached (%s expected)' % (name, o['reason'], o['cached'], 'some' if warm else 'none'))
            bad += 1
        out.append({'i': len(out), 'name': name, 'ids': list(o['ids']), 'lp': list(o['lp']), 'top': [[list(p) for p in t] for t in o['top']],
                    'cached': o['cached'], 'reason': o['reason'], 'completion': o['completion'], 'decode_us': o['decode_us'],
                    'prefill_us': o['prefill_us']})
        return o

    def text(i, n):  # its own text: no prompt begins as another does
        at = (i * 17011) % (len(toks) - n)
        return toks[at:at + n]

    for i, n in enumerate(lens):
        one('%d tokens' % n, base + i, text(i, n), keep=False)
    i = len(lens)
    if not args.no_ablit:
        one('abliterated, 4099', base + i, text(i, 4099), keep=False, ablit=True)
    first = text(i + 1, 3000)
    o = one('turn 1, 3000', base + i + 1, first, keep=True)
    one('turn 2, + 1500', base + i + 1, first + list(o['ids']) + text(i + 2, 1500), warm=True, keep=True)
    e.release(base + i + 1)
    json.dump(out, open(args.out, 'w'))
    print('%d prompts recorded in %s; %d failed' % (len(out), args.out, bad))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""A conversation with an image kept over a planned stop (docs/engine.md, kept sessions), through rank 0's socket (serve_test.py's
client, pixel_client.py's image frame), in two phases with fixed session ids, as kept_test.py:
  --phase before   I: 2,000 text ids, an image of 39 x 39 patches (184 rows), 300 text ids; T: the same text without the image.
                   Their prompts and replies go to --state.
  --phase after    each one's next turn: its first prompt, its reply, 200 new text ids (I with the same image again); the turns
                   (ids, logprobs, the prefix each reused) go to --out. each turn's prompt cold in a fresh session too, for the log only.
  --compare REF TEST   the turns of TEST bit for bit those of REF: every token, every logprob, and the same prefix reused.
The reference runs both phases on one engine; the test runs "before", a planned stop and a start of the same build (the caller's,
as for kept_test.py), then "after". A turn that continues a history past its reply is compared with the same turn on an engine that
never stopped, never with a cold read: the reply's positions were written by decode steps, so a restart past them is not the cold
state (ENGINE-FACTS, CED restart paths), with or without a stop.
The engine keeps the images a history holds (Session::img) with the conversation, so after the start I's turn reuses past its image,
as on the reference engine. Without them the history stops at its first image: I's turn reuses at most its 2,000 text ids.

Checks: phase after: T came back (its turn reuses at least its first prompt; else the start was clean and the run proves nothing:
exit 2) and I's turn reuses at least its first prompt (past its image). --compare: every turn bit for bit the reference's
(serve_test.bits), with the same prefix reused.

Engine settings: the served ones, kept sessions on (KEEP_GIB above 0), the image encoder in the engine; each run its own disk tag.
  python3 engine/server/tests/kept_image_test.py --socket S --tokens T.npy --phase before --state ref-st.json     (reference engine)
  python3 engine/server/tests/kept_image_test.py --socket S --tokens T.npy --phase after --state ref-st.json --out ref.json
  python3 engine/server/tests/kept_image_test.py --socket S --tokens T.npy --phase before --state st.json         (test engine)
  (planned stop of rank 0, start of the same build, the same disk tag)
  python3 engine/server/tests/kept_image_test.py --socket S --tokens T.npy --phase after --state st.json --out test.json
  python3 engine/server/tests/kept_image_test.py --compare ref.json test.json
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine, bits, load_npy_i32, show  # noqa: E402
from pixel_client import pixel_submit, rows_of  # noqa: E402

S0 = 0x6b696d6700000000  # 'kimg'
I, TXT, COLD = S0 + 1, S0 + 2, S0 + 0xfff
H = W = 39
HEAD, TAIL, NEW = 2000, (3000, 3300), (4000, 4200)


def image():
    r = random.Random(0x5eed)
    return (H, W, bytes(r.getrandbits(8) for _ in range(588 * H * W)))


def run_image(e, sid, tail, max_new=24):
    o = e.collect(pixel_submit(e, sid, e.T[:HEAD], [image()], max_new=max_new, top=2, tail=tail))
    return o


def before(e, st):
    tail = list(e.T[TAIL[0]:TAIL[1]])
    a = run_image(e, I, tail)
    show('I first (image)', a)
    t = e.run(TXT, list(e.T[:HEAD]) + tail, max_new=24, n_top=2)
    show('T first (text)', t)
    st.update(i_reply=list(a['ids']), i_prompt=a['prompt'], t_reply=list(t['ids']), t_prompt=t['prompt'])
    return a['reason'] in ('stop', 'length') and t['reason'] in ('stop', 'length')


def rec_of(o):
    return {'ids': list(o['ids']), 'lp': list(o['lp']), 'cached': o['cached'], 'prompt': o['prompt']}


def after(e, st, out):
    tail = list(e.T[TAIL[0]:TAIL[1]])
    new = list(e.T[NEW[0]:NEW[1]])
    rec = {}
    t = e.run(TXT, list(e.T[:HEAD]) + tail + st['t_reply'] + new, max_new=24, n_top=2)
    show('T turn (text)', t)
    rec['T turn'] = rec_of(t)
    if t['cached'] < st['t_prompt']:
        print('kept_image_test: the text conversation did not come back (cached %d < %d): the start was clean; nothing proven' % (t['cached'], st['t_prompt']))
        return 2
    tc = e.run(COLD + 1, list(e.T[:HEAD]) + tail + st['t_reply'] + new, max_new=24, n_top=2, keep=False)
    show('T turn cold (log only)', tc)
    bits('T turn vs cold (log only)', t, tc)  # text only: a restart past the reply is not the cold state either
    i = run_image(e, I, tail + st['i_reply'] + new)
    show('I turn (image)', i)
    rec['I turn'] = rec_of(i)
    ok_i = i['cached'] >= st['i_prompt']
    print('  %-26s reused %d: %s' % ('I past its image', i['cached'], 'ok' if ok_i else 'NOT PAST ITS IMAGE (the image starts at %d, ends at %d)' % (HEAD, HEAD + rows_of(H, W))))
    c = run_image(e, COLD, tail + st['i_reply'] + new)
    show('I turn cold (log only)', c)
    bits('I turn vs cold (log only)', i, c)
    e.release(COLD)
    json.dump(rec, open(out, 'w'))
    print('kept_image_test --phase after: %s' % ('pass' if ok_i else 'FAIL'))
    return 0 if ok_i else 1


def compare(ref, test):
    r, t = json.load(open(ref)), json.load(open(test))
    ok = True
    for name in sorted(r):
        if name not in t:
            print('  %-26s missing in the test' % name)
            ok = False
            continue
        b = bits(name, r[name], t[name])
        c = r[name]['cached'] == t[name]['cached']
        print('  %-26s prefix reused %d vs %d: %s' % ('', r[name]['cached'], t[name]['cached'], 'same' if c else 'DIFFERS'))
        ok = ok and b and c
    print('kept_image_test --compare: %s' % ('pass' if ok else 'FAIL'))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--phase', choices=['before', 'after'])
    ap.add_argument('--state', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--compare', nargs=2, metavar=('REF', 'TEST'))
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    if not a.phase or not a.state or (a.phase == 'after' and not a.out):
        ap.error('--phase before --state F, or --phase after --state F --out F, or --compare REF TEST')
    e = Engine(a.socket, 5)
    e.T = load_npy_i32(a.tokens)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    if a.phase == 'before':
        st = {}
        ok = before(e, st)
        json.dump(st, open(a.state, 'w'))
        return 0 if ok else 1
    return after(e, json.load(open(a.state)), a.out)


if __name__ == '__main__':
    sys.exit(main())

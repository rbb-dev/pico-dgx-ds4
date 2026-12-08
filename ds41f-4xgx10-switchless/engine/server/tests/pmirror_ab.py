#!/usr/bin/env python3
"""DSGB10_COPY_DELTA on the Sparks (server/pmirror.h): the same conversations through rank 0's socket (serve_test.py's client) on an
engine started with the variable 0, 1 and 2, the replies compared bit for bit and the time of each request's token set read from
the engine's log. Run by hand, with nothing else on the engine (no front-end connected, no other request).

The conversations, at each size N (prompt positions; default 131,072 and 1,000,000), greedy unless said:
  cold            a prompt of N ids in a new session (the whole prompt goes with any setting)
  turn 2          the history and its reply, 300 new ids
  turn 3          16 new ids (a short turn)
  again           turn 3's prompt once more (a regenerate)
  edit            the text changed at 7N/8, 500 new ids from there
  fork            another session from this one, the text kept to 3N/4, 400 new ids
  fork turn 2     the fork goes on, 100 new ids
  base after      the first session goes on after its fork, 100 new ids
  other           a second conversation of 8,192 ids, cold
  back            the first session again, 100 new ids
  sampled         the first session, 100 new ids, temperature 1.0, top-p 0.95, seed 7
Every prompt ends with the first 64 ids of a passage the prompt holds earlier, so the model goes on repeating it and copy drafting
has rows to propose. A tokens file shorter than N is used in pieces, in a seeded order.

  1. start the engine with the served settings (copy drafting on), DSGB10_LOG_DETAIL=1 (the line of each set is a detail line,
     printed with any setting) and no DSGB10_COPY_DELTA, then
       pmirror_ab.py run --socket S --tokens T.npy --out off.json        and keep the engine's log as off.log
  2. the same with DSGB10_COPY_DELTA=1 in rank 0's environment  -> on.json, on.log
  3. the same with DSGB10_COPY_DELTA=2 (the audit)              -> audit.json, audit.log (every rank's log, or the one that holds them all)
  4. pmirror_ab.py compare off.json on.json ; pmirror_ab.py compare off.json audit.json
     pmirror_ab.py log off.log ; pmirror_ab.py log on.log ; pmirror_ab.py log audit.log

Pass:
  - compare: every reply BIT-EQUAL (ids, every token's logprob and its top two), sha256 equal, in both comparisons;
  - log on.log: turn 2, turn 3, again, edit, fork turn 2 and sampled sent a tail (from > 0); no line says a rank's record differed;
  - log audit.log: every pmirror-audit line says "equal", on all four ranks, and there are four a request that would send a tail;
    none says DIFFERS. This is the proof on the device that each rank's mirror held the prompt below the position sent from, so
    the mirror and its table, and with them the copy proposals, are the whole prompt's;
  - the time: "tokens sent ... in X ms" of the same turn, off against on, at each size (the whole prompt's 4 bytes a token through
    the host all-gather against the tail's and one 16-byte all-gather).
Controls: off.log's lines all say "from 0" under copy drafting (the instrument prints the old path); a second run of step 1
compared with the first says BIT-EQUAL (the test's own repeatability; if it does not, the comparison above proves nothing).
"""
import argparse
import hashlib
import json
import os
import random
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

S0 = 0x706d697200000000  # 'pmir'


def doc(T, n, rng):
    """n ids of the tokens file: whole when it is long enough, else its pieces of 4,096 in a seeded order."""
    if len(T) >= n:
        a = rng.randrange(0, len(T) - n + 1)
        return list(T[a:a + n])
    out = []
    while len(out) < n:
        a = rng.randrange(0, max(1, len(T) - 4096))
        out += T[a:a + 4096]
    return out[:n]


def new_text(T, hist, k, rng):
    """k new ids: k - 64 of the file, then the first 64 ids of a passage the history holds (the model repeats it)."""
    a = rng.randrange(0, max(1, len(hist) - 4096))
    return doc(T, max(0, k - 64), rng) + list(hist[a:a + min(64, k)])


def digest(o):
    h = hashlib.sha256()
    h.update(struct.pack('<%dI' % len(o['ids']), *o['ids']))
    ids = h.hexdigest()
    h.update(struct.pack('<%df' % len(o['lp']), *o['lp']))
    for row in o['top']:
        for i, lp in row:
            h.update(struct.pack('<If', i, lp))
    return ids, h.hexdigest()


def run(a):
    from serve_test import Engine, load_npy_i32, show
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    res = []
    for si, N in enumerate(int(x) for x in a.sizes.split(',')):
        if N + 4096 > e.max_ctx:
            sys.exit('size %d needs a context of %d' % (N, N + 4096))
        rng = random.Random(1000 + N)
        A, F, B = S0 + 16 * si, S0 + 16 * si + 1, S0 + 16 * si + 2
        hist = {}

        def go(name, sid, prompt, base=0, **k):
            o = e.run(sid, prompt, max_new=a.new, n_top=2, base=base, **k)
            show('%d %s' % (N, name), o)
            if o['reason'] not in ('stop', 'length'):
                sys.exit('%s: the request ended with %s %s' % (name, o['reason'], o['error']))
            hist[sid] = list(prompt) + list(o['ids'])
            ids, bits_ = digest(o)
            res.append(dict(size=N, name=name, prompt=len(prompt), cached=o['cached'], tokens=len(o['ids']), reason=o['reason'],
                            sha_ids=ids, sha_bits=bits_, prefill_us=o['prefill_us'], decode_us=o['decode_us'],
                            ids=o['ids'], lp=[struct.unpack('<I', struct.pack('<f', x))[0] for x in o['lp']]))

        p = doc(T, N - 64, rng)
        p += p[N // 3:N // 3 + 64]
        go('cold', A, p)
        go('turn 2', A, hist[A] + new_text(T, hist[A], 300, rng))
        p3 = hist[A] + new_text(T, hist[A], 16, rng)
        go('turn 3', A, p3)
        go('again', A, p3)
        go('edit', A, p3[:7 * N // 8] + new_text(T, p3[:7 * N // 8], 500, rng))
        go('fork', F, hist[A][:3 * N // 4] + new_text(T, hist[A][:3 * N // 4], 400, rng), base=A)
        go('fork turn 2', F, hist[F] + new_text(T, hist[F], 100, rng))
        go('base after', A, hist[A] + new_text(T, hist[A], 100, rng))
        go('other', B, doc(T, 8192, rng))
        go('back', A, hist[A] + new_text(T, hist[A], 100, rng))
        go('sampled', A, hist[A] + new_text(T, hist[A], 100, rng), temp=1.0, top_p=0.95, seed=7)
        for s in (F, B, A):
            e.release(s)
    json.dump(res, open(a.out, 'w'))
    print('%s: %d replies' % (a.out, len(res)))


def compare(a):
    x, y = json.load(open(a.files[0])), json.load(open(a.files[1]))
    if [(r['size'], r['name'], r['prompt']) for r in x] != [(r['size'], r['name'], r['prompt']) for r in y]:
        sys.exit('the two files do not hold the same requests')
    bad = 0
    for r, s in zip(x, y):
        ok = r['sha_bits'] == s['sha_bits'] and r['ids'] == s['ids'] and r['lp'] == s['lp']
        bad += not ok
        same = sum(1 for i, j in zip(r['ids'], s['ids']) if i == j)
        print('%8d %-12s prompt %8d  cached %8d / %8d  %s  %d/%d tokens equal  sha256 %s %s  prefill %.1f / %.1f ms' % (
            r['size'], r['name'], r['prompt'], r['cached'], s['cached'], 'BIT-EQUAL' if ok else 'DIFFER', same,
            max(len(r['ids']), len(s['ids'])), r['sha_bits'][:16], s['sha_bits'][:16], r['prefill_us'] / 1e3, s['prefill_us'] / 1e3))
    print('%d replies, %d differ' % (len(x), bad))
    sys.exit(1 if bad else 0)


SET = re.compile(r'serve: req (\d+) pmirror: slot (\d+), prompt (\d+), restart (\d+): tokens sent from (\d+) \((\d+) ids\) in ([0-9.]+) ms(.*)')
AUDIT = re.compile(r'pmirror-audit: rank (\d+) slot (\d+): a tail from (\d+): the mirror(.*)')


def log(a):
    sets, equal, differs, votes = [], [0] * 4, [], 0
    for line in open(a.files[0], errors='replace'):
        m = SET.search(line)
        if m:
            sets.append(m)
            continue
        m = AUDIT.search(line)
        if m:
            if 'DIFFERS' in m.group(4):
                differs.append(line.strip())
            elif int(m.group(1)) < 4:
                equal[int(m.group(1))] += 1
        elif 'pmirror: slot' in line and 'the whole prompt goes' in line:
            votes += 1
            print(line.strip())
    print('%8s %10s %10s %10s %10s %9s' % ('req', 'prompt', 'restart', 'from', 'ids sent', 'ms'))
    for m in sets:
        print('%8s %10s %10s %10s %10s %9s%s' % (m.group(1), m.group(3), m.group(4), m.group(5), m.group(6), m.group(7), m.group(8)))
    tails = sum(1 for m in sets if int(m.group(5)) > 0)
    print('%d sets: %d sent a tail, %d the whole prompt; %d lines of a rank whose record differed' % (len(sets), tails, len(sets) - tails, votes))
    if any(equal) or differs:
        print('audit: lines that say equal, ranks 0-3: %s; lines that say DIFFERS: %d' % (' / '.join(str(x) for x in equal), len(differs)))
        for d in differs[:20]:
            print('  ' + d)
    sys.exit(1 if differs else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    r.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    r.add_argument('--out', required=True)
    r.add_argument('--sizes', default='131072,1000000')
    r.add_argument('--new', type=int, default=200, help='reply tokens at most')
    c = sub.add_parser('compare')
    c.add_argument('files', nargs=2)
    g = sub.add_parser('log')
    g.add_argument('files', nargs=1)
    a = ap.parse_args()
    {'run': run, 'compare': compare, 'log': log}[a.cmd](a)


if __name__ == '__main__':
    main()

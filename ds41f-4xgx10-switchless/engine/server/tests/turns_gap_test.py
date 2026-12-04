#!/usr/bin/env python3
"""The turn rule (engine/server/turns.h, serve.cpp run()) through rank 0's socket, for a server with --slots >= users. NOT RUN
when written: it needs the four Sparks, the engine stopped for the front-end (dsfront stopped), and one start per arm.

  1. burst: USERS requests submitted at once (short prompts, MAX_NEW tokens each, greedy, no stop ids). Per request: first token,
     longest gap between two token frames, end (seconds from the submit), printed as the seeded bench's BENCH_DUMP lines are
     ("<idx> <first> <gap> <end>"). Row 4a: the longest gap of every request is at most the bound, with NO allowance (the first token's
     wait is not a gap: a request has no token yet). Row 4c (--copies: every user sends the same prompt with the same seed, equal speeds):
     the median end of the first half of the arrivals is at most the last half's plus one turn (the bound). Row 4b (--journal FILE: the
     engine's journal with DSGB10_LOG_DETAIL=1, its "serve: batch of N: ... req, tokens, end:" lines): per part of the test, for every pair
     of requests, the runs each received while both were in flight differ by at most one. Row 4a also needs no "a turn passed the bound"
     line in the journal. Row 9 (the same journal): no "serve: BUG" line. Tokens equal
     across the requests' repeats are exactness's job (batch_matrix.py).
  2. lone: one request's first token beside 16 decoders and beside none; with --control FILE (written by a run on the engine
     before this change: `--write-control FILE`) it must equal that control within one step (--step-ms, default 200).
  3. burst beside decoders: 8 decoders, then a burst of 32 prompts: the decoders' longest gap within the bound.

Row S, the steady-state gap (WIDE-DESIGN 14.10): only gaps whose earlier token is at or after T count, T being the first token any request
receives after the last prompt of the part has given its first token (the first step of the full run). Every part prints the longest gap
before T (rows 4a and B1/B2: at most the bound; the first burst step between the bound less one step and the bound) and after T (row S).
  part 1: after T at most --max-gap-ms (default 400); the full run starts within one prompt read plus one step of the last first token (B3);
          with --journal, the part's last batch line holds all the users (one batch of N to the end of the part).
  part 2: the 16 decoders' gap across the arrival at most 500 ms (--across-ms); after the arrival's first token at most --max-gap-ms.
  part 3: row S does not apply while more requests decode than there are lines (--lines, 32): the bound is the row (4a); from the moment at
          most --lines requests are left, at most --max-gap-ms.

  python3 engine/server/tests/turns_gap_test.py --socket S --users 32 --bound-ms 2000 [--max-new 512] [--control F | --write-control F]

The engine's own closing lines ("serve: req N session ...; longest gap G s") are read from its journal by the caller (bench-arms.sh's
filter takes "serve: req N session"); on one run the client's longest gap of a request and the engine's agree to within one
step (the instrument's validation, before any figure is quoted). A null control: --users 16 (no turns) shows no gap above 2 steps.
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slice_test import Mux  # noqa: E402
from serve_test import load_npy_i32  # noqa: E402

S0 = 0x7475726e00000000  # 'turn'
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def gaps(rec):
    """the longest time between two token frames of a request, s (its first token is the prompt's: not a gap)"""
    t = rec['t_tok']
    return max((b - a for a, b in zip(t, t[1:])), default=0.0)


T0_WALL = __import__('time').time()  # the test's start: the journal is read from here


def journal_checks(path):
    """rows 4b, 4a and 9 from the engine's journal. Returns (worst pair difference, BUG lines, "passed the bound" lines, runs, parts).
    Parts of the test are the stretches of batch lines between which every request seen so far has ended (the next part's requests are new).
    Row 4b, per part, for every pair of requests: the runs each received while both were in flight differ by at most one."""
    runs = []
    bugs = passed = 0
    for line in open(path, errors='replace'):
        if 'serve: BUG' in line:
            bugs += 1
        if 'a turn passed the bound' in line:
            passed += 1
        if 'serve: batch of' in line and 'req, tokens, end:' in line:
            body = line.split('req, tokens, end:', 1)[1].split(';')[0]
            ids = []
            for part in body.split(','):
                f = part.split()
                if len(f) >= 3 and f[0].isdigit():
                    ids.append(int(f[0]))
            runs.append(ids)
    first, last = {}, {}
    for k, ids in enumerate(runs):
        for r in ids:
            first.setdefault(r, k)
            last[r] = k
    parts, cur, reach = [], [], -1  # runs of the current part; the last run any request seen so far appears in
    for k, ids in enumerate(runs):
        if k > reach and cur:
            parts.append(cur)
            cur = []
        cur.append(k)
        reach = max([reach] + [last[r] for r in ids])
    if cur:
        parts.append(cur)
    worst = 0
    for part in parts:
        reqs = sorted({r for k in part for r in runs[k]})
        for x in range(len(reqs)):
            for y in range(x + 1, len(reqs)):
                a, b = reqs[x], reqs[y]
                lo, hi = max(first[a], first[b]), min(last[a], last[b])
                if lo > hi:
                    continue  # never in flight together
                na = sum(1 for k in range(lo, hi + 1) if a in runs[k])
                nb = sum(1 for k in range(lo, hi + 1) if b in runs[k])
                worst = max(worst, abs(na - nb))
    return worst, bugs, passed, len(runs), len(parts)


def gap_split(recs, t_from, reqs=None):
    """(longest gap whose earlier token is before t_from, longest gap whose earlier token is at or after t_from), s, over the records"""
    before = after = 0.0
    for rec in recs:
        t = rec['t_tok']
        for x, y in zip(t, t[1:]):
            if x < t_from:
                before = max(before, y - x)
            else:
                after = max(after, y - x)
    return before, after


def steady_start(recs):
    """(last first token, T): the time the last request gave its first token, and the first token any request receives after it"""
    last_first = max(r['t_tok'][0] for r in recs)
    later = [t for r in recs for t in r['t_tok'] if t > last_first]
    return last_first, (min(later) if later else last_first)


def burst(e, T, n, max_new, base, label, copies=False):
    t0 = time.time()
    rids = [e.start('%s%d' % (label, i), S0 + base + i, T[0:30] if copies else T[3000 * i:3000 * i + 30 + i % 7], max_new=max_new, n_top=0,
                    **(dict(temp=0.7, seed=5) if copies else {}))
            for i in range(n)]
    e.pump(lambda: e.finished(*rids))
    rows = []
    for i, r in enumerate(rids):
        rec = e.recs[r]
        rows.append((i, rec['t_tok'][0] - t0, gaps(rec), rec['done']['t'] - t0))
    return rids, rows


def final_batches(path):
    """per part of the journal (stretches of batch lines between which every request seen so far has ended): the request count of the
    part's last batch line and whether it is the only line of the part to hold that many requests"""
    runs = []
    for line in open(path, errors='replace'):
        if 'serve: batch of' in line and 'req, tokens, end:' in line:
            body = line.split('req, tokens, end:', 1)[1].split(';')[0]
            runs.append([int(p.split()[0]) for p in body.split(',') if p.split() and p.split()[0].isdigit()])
    last = {}
    for k, ids in enumerate(runs):
        for r in ids:
            last[r] = k
    parts, cur, reach = [], [], -1
    for k, ids in enumerate(runs):
        if k > reach and cur:
            parts.append(cur)
            cur = []
        cur.append(k)
        reach = max([reach] + [last[r] for r in ids])
    if cur:
        parts.append(cur)
    return [(len(runs[p[-1]]), sum(1 for k in p if len(runs[k]) == len(runs[p[-1]]))) for p in parts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--users', type=int, default=32)
    ap.add_argument('--max-new', type=int, default=512)
    ap.add_argument('--bound-ms', type=float, default=2000, help="the server's --wait-bound-ms")
    ap.add_argument('--step-ms', type=float, default=200, help='slack: one step and the client')
    ap.add_argument('--max-gap-ms', type=float, default=400, help='row S: the steady-state gap (after T) of any request is at most this, ms (two steps of the widest body, 400); 0: not checked')
    ap.add_argument('--across-ms', type=float, default=500, help='part 2: the decoders\' longest gap across the arrival, ms (one prompt read plus two steps)')
    ap.add_argument('--lines', type=int, default=32, help='the engine\'s session lines (part 3: row S applies once at most this many requests are left)')
    ap.add_argument('--copies', action='store_true', help='row 4c: the burst is one prompt and one seed, sent by every user')
    ap.add_argument('--journal', help='the engine journal of this run (rows 4b and 9)')
    ap.add_argument('--control', help='the lone arrival\'s first token on the engine before the change (JSON)')
    ap.add_argument('--write-control')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)
    bound = a.bound_ms / 1e3
    slack = a.step_ms / 1e3

    print('1. burst of %d requests of %d tokens' % (a.users, a.max_new))
    t_sub1 = time.time()
    rids, rows = burst(e, T, a.users, a.max_new, 100, 'u', a.copies)
    for i, first, gap, end in rows:
        print('  req %d first %.3f gap %.3f end %.3f' % (i, first, gap, end))
    worst = max(g for _, _, g, _ in rows)
    check(worst <= bound, 'row 4a: the longest gap of any request %.3f s is at most the bound %.2f s, no allowance' % (worst, bound))
    recs1 = [e.recs[r] for r in rids]
    last_first, t_steady = steady_start(recs1)
    before1, after1 = gap_split(recs1, t_steady)
    firsts = sorted(r['t_tok'][0] for r in recs1)
    read = statistics.median(y - x for x, y in zip(firsts, firsts[1:])) if len(firsts) > 1 else 0.0  # one prompt read
    print('  steady state from T = %.3f s after the submit (the last first token at %.3f s): longest gap before T %.3f s, after T %.3f s' %
          (t_steady - t_sub1, last_first - t_sub1, before1, after1))
    check(before1 <= bound, 'B1: every gap during the burst (before T) %.3f s is at most the bound %.2f s' % (before1, bound))
    if last_first - t_sub1 > bound:  # the burst's reading took longer than the bound: a burst step must have run, neither early nor late
        check(bound - slack <= before1 <= bound, 'B2: the first burst step: the longest gap before T %.3f s lies between the bound less one step %.2f s and the bound %.2f s' % (before1, bound - slack, bound))
    check(t_steady - last_first <= read + slack, 'B3: the full run starts %.3f s after the last prompt\'s first token, within one prompt read (%.3f s) plus one step (%.2f s)' % (t_steady - last_first, read, slack))
    if a.max_gap_ms > 0:
        check(after1 * 1e3 <= a.max_gap_ms, 'row S: the steady-state gap of every request %.0f ms (after T) is at most %.0f ms (two steps)' % (after1 * 1e3, a.max_gap_ms))
    h = a.users // 2
    m1 = statistics.median(end for i, _, _, end in rows if i < h)
    m2 = statistics.median(end for i, _, _, end in rows if i >= h)
    if a.copies:
        check(m1 <= m2 + bound, 'row 4c: the first %d arrivals do not end after the last %d by more than one turn (median end %.1f s against %.1f s)' % (h, a.users - h, m1, m2))
    else:
        print('  (distinct texts: the halves\' ends compare the texts\' speeds; row 4c needs --copies)')
    print('  total: %d tokens in %.1f s' % (sum(len(e.recs[r]['ids']) for r in rids), max(end for *_, end in rows)))

    print('2. a lone arrival: its first token beside 16 decoders and beside none')
    ttft = {}
    for label, nd in (('alone', 0), ('beside16', 16)):
        dec = [e.start('d%d' % i, S0 + 300 + i, T[3000 * i:3000 * i + 30], max_new=400, n_top=0) for i in range(nd)]
        if dec:
            e.pump(lambda: all(e.ntok(r) >= 10 for r in dec))
        t0 = time.time()
        r = e.start('lone', S0 + 400 + nd, T[90000:90030], max_new=8, n_top=0)
        e.pump(lambda: e.ntok(r) >= 1)
        ttft[label] = e.recs[r]['t_tok'][0] - t0
        e.pump(lambda: e.finished(r, *dec))
        print('  first token %s: %.3f s' % (label, ttft[label]))
        if dec:  # row S, part 2: the decoders' gap across the arrival, and after the arrival's first token
            t_first = e.recs[r]['t_tok'][0]
            across = max((y - x for rr in dec for x, y in zip(e.recs[rr]['t_tok'], e.recs[rr]['t_tok'][1:]) if y > t0 and x < t_first), default=0.0)
            _, after2 = gap_split([e.recs[rr] for rr in dec], t_first)
            print('  the %d decoders: longest gap across the arrival %.3f s, after its first token %.3f s' % (nd, across, after2))
            check(across * 1e3 <= a.across_ms, 'row S, part 2: the decoders\' gap across the arrival %.0f ms is at most %.0f ms (one prompt read plus two steps)' % (across * 1e3, a.across_ms))
            if a.max_gap_ms > 0:
                check(after2 * 1e3 <= a.max_gap_ms, 'row S, part 2: the decoders\' gap after the arrival\'s first token %.0f ms is at most %.0f ms' % (after2 * 1e3, a.max_gap_ms))
    if a.write_control:
        json.dump(ttft, open(a.write_control, 'w'))
        print('  control written to %s' % a.write_control)
    elif a.control:
        ctl = json.load(open(a.control))
        for k in ttft:
            check(abs(ttft[k] - ctl[k]) <= slack, 'lone arrival %s: first token %.3f s, the control %.3f s (within one step)' % (k, ttft[k], ctl[k]))
    else:
        print('  (no --control: nothing to compare with)')

    print('3. a burst of 32 beside 8 decoders')
    dec = [e.start('d%d' % i, S0 + 500 + i, T[3000 * i:3000 * i + 30], max_new=300, n_top=0) for i in range(8)]
    e.pump(lambda: all(e.ntok(r) >= 10 for r in dec))
    t_burst = time.time()
    b = [e.start('b%d' % i, S0 + 600 + i, T[60000 + 700 * i:60000 + 700 * i + 30], max_new=16, n_top=0) for i in range(32)]
    e.pump(lambda: e.finished(*b, *dec))
    g = [max((y - x for x, y in zip(e.recs[r]['t_tok'], e.recs[r]['t_tok'][1:]) if y > t_burst), default=0.0) for r in dec]
    check(max(g) <= bound, 'the 8 decoders\' longest gap across the burst %.2f s is within the bound %.2f s + one step' % (max(g), bound))
    # row S does not apply while more requests decode than there are lines (turns remain by design; the bound is the row): from the
    # moment at most --lines are left (the (n - lines)th request's end), at most --max-gap-ms for the requests still running
    allr = [e.recs[r] for r in (*b, *dec)]
    ends = sorted(rec['done']['t'] for rec in allr)
    if len(allr) > a.lines:
        t_lines = ends[len(allr) - a.lines - 1]
        run = [rec for rec in allr if rec['done']['t'] > t_lines]
        _, after3 = gap_split(run, t_lines)
        print('  from %.3f s after the burst (at most %d requests left): longest gap %.3f s' % (t_lines - t_burst, a.lines, after3))
        if a.max_gap_ms > 0:
            check(after3 * 1e3 <= a.max_gap_ms, 'row S, part 3: from the step at which at most %d requests are left, the longest gap %.0f ms is at most %.0f ms' % (a.lines, after3 * 1e3, a.max_gap_ms))
    if a.journal:
        import os, subprocess
        if not os.path.exists(a.journal):  # the engine's journal since this test began, unless the caller wrote one
            with open(a.journal, 'w') as jf:
                subprocess.run(['journalctl', '--user', '-u', 'pico-engine', '--since', '@%d' % int(T0_WALL), '-o', 'cat'], stdout=jf)
        worst, bugs, passed, nruns, nparts = journal_checks(a.journal)
        check(nruns > 0, 'the journal holds batch lines (%d runs): DSGB10_LOG_DETAIL=1 was set' % nruns)
        check(worst <= 1, 'row 4b: per part of the test (%d parts), for every pair of requests, the runs each received while both were in flight differ by at most one (worst %d)' % (nparts, worst))
        check(passed == 0, 'row 4a: no "a turn passed the bound" line in the journal (%d)' % passed)
        check(bugs == 0, 'row 9: no "serve: BUG" line in the journal (%d)' % bugs)
        fb = final_batches(a.journal)
        if fb:  # part 1: one batch of N (the users) is the last line of its part, and the only one with that many requests
            n_last, n_same = fb[0]
            check(n_last == a.users and n_same == 1, 'row S, part 1: the journal\'s first part ends with one batch of %d requests (its last line holds %d, %d such line(s))' % (a.users, n_last, n_same))
    print('turns_gap_test %s' % ('FAILED' if fails else 'passed'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

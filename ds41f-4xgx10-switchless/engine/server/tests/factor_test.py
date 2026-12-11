#!/usr/bin/env python3
"""The YaRN factor per request, through rank 0's socket, on an engine started with --max-ctx 2097152 or more (4194304 for
the full range) and --log: (0) HELLO and a short prompt at factor 16; (a) a prompt past 1M at factor 32; (b) a conversation
continued past 1M becomes a new session at factor 32, equals a cold run bit for bit, and its sibling reuses the old
session; (c) a response that reaches its window crosses and completes; (d) Extend context off refuses a prompt over the window.

(e) A FORKED conversation crosses 1M mid-reply, on a fresh start (the default --only leaves it out; it needs its own start).
A: a conversation of --a-len (1,040,000) positions, kept, one new token: its window bookmarks within 8,192 of its end are all kept
(thinned by serve.cpp keep_snap), among them the one at --fork-at (1,034,240, a multiple of --snap-every 1024). B: A's tokens up to
that bookmark and --b-len (1,048,300) positions in all, so under 1,048,576, with base = A and max_new --b-reply (800): the engine
forks A at the bookmark (`state: session N forks M at 1034240: ... numbers shared`, the lists of the two share numbers by count)
and B's reply crosses to factor 32 about 276 tokens in. Pass: B completes with all its tokens (reason length), the log has no
line of B waiting for its window, the window of factor 32 is open within 10 s of the crossing line, and B's tokens and log-probabilities
equal a cold run of the same prompt (C: a new session, no base: the comparison mode b makes). Stall: B has not completed
--stall-s (120) s after the crossing line: the test prints "stalled at the crossing" and the log's window lines of B
(`serve: req N waits for the window of factor 32 (...)`, and `serve: BUG: the window of factor 32 answered busy though its room was
counted: req N, G groups (the cut from F: number C, ... session H on line L: <why>; ...)`, which names the holder), cancels B,
releases what it kept and exits 1.
(e2) the control: the same B read cold (no A, no fork) crossing alike; it should land on today's build. Its pass checks are
B's, with no `forks` line and no C (B is the cold run).
(e3) the proof that no fork is needed: D (--d-len 60,000 tokens, kept, idle) is made first and, with DSGB10_ALLOC_TOP, sits at the
top of the pool; then B is read COLD (no A, no fork) and crosses: predicted to stall on today's build like (e), and to land where
vacate can give a piece that has no image. Equality with the cold run is not asked (no C: B is cold).
A at 1,040,000 + 1 token leaves its list of kv source 3 with number 127 unwritten (a line maps 4,096 positions ahead), at the top
under ALLOC_TOP: the RED is predicted to hold the whole --stall-s. If the window opens after a few BUG lines instead, the cause
was plain pieces the idle rescue then imaged: report which.
RED and GREEN are void (exit 2, not 0 or 1) without BOTH the `forks` and the `crosses` log lines of the request (e3: `crosses`).
--green (a fault build, -DDSGB10_TEST_FAULTS=ON, with DSGB10_ALLOC_TOP=1 DSGB10_MOVE_CHECK=1 DSGB10_STORE_CHECK=1): CONFIG
engram_mib --engram-mib (4096; the start's is 2032) at B's token --engram-at (100), before the crossing, so numbers move while the
fork's are still shared with A (refs 2) under a running request. The premise (else void, exit 2): before the crossing line, the
grow's line `store: Engram cache: N numbers moved below the cut (L on lines, K of them running requests, ...)` with N > 0 and K > 0.
The checks: every `move check: N numbers, D differ` line says 0 differ, on rank 0 and on --rank-logs L1,L2,L3 (ranks 1-3). The
window's take after the crossing moves only what is taken in its own cut, which lies below the grow's (lend.h cut_top: n0 - 64 x
every group out); the grow moved what sat at or above its cut to the lowest free numbers (chunks Alloc::take_below), so when every
number A and B held lay at or above the grow's cut (ALLOC_TOP hands out the highest free numbers first) the window's cut is empty
and it moves nothing: the count after the crossing is reported, not asked. B equals C before the crossing (token index
W16 - --b-len) as a check, and after it as a report (a restart from a bookmark is its own question).
Both need a start whose factor-32 window is not open yet (the first crossing that lands leaves it open, so a later one needs
no cut): run (e) on one start and (e2) on another (or the other order after a restart); the test refuses (exit 2) when the log
already shows the window open. The engine serves one front-end connection at a time: stop dsfront first.
Start: --max-ctx 4194304 --log engine.log with DSGB10_LOG_DETAIL=1 (the `factor N (window W)` lines (0), (a), (b) and (c)
read are detail lines); for the RED a fault build (-DDSGB10_TEST_FAULTS=ON) started with DSGB10_ALLOC_TOP=1
(take() hands out the highest free number, so the conversations sit in the cut); the GREEN needs the build that moves them.

  python3 engine/server/tests/factor_test.py --socket S --tokens T.npy --log engine.log [--only 0,a,b,c,d]
  python3 engine/server/tests/factor_test.py --socket S --tokens T.npy --log engine.log --only e     (or e2, e3; add --green on the relocation build)
"""
import argparse
import os
import re
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine, load_npy_i32, show  # noqa: E402
from move_lib import MOVE_RE  # noqa: E402

S0 = 0x6663743000000000  # 'fct0'
W16 = 1048576
CONFIG, STATS_REQ, STATS = 0x06, 0x05, 0x85
EXTEND = 31  # STATS field index of `extend`
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def tile(T, n, shift=0):
    """n ids from the token file, repeated to length: the same text at a different shift is a different prompt"""
    return [T[(i + shift) % len(T)] for i in range(n)]


def log_line(path, pattern, wait_s=10.0):
    """A line of rank 0's log matching pattern (buffered writes: waits up to wait_s)."""
    pat = re.compile(pattern)
    t_end = time.time() + wait_s
    while True:
        with open(path, errors='replace') as f:
            if any(pat.search(line) for line in f):
                return True
        if time.time() >= t_end:
            return False
        time.sleep(0.5)


def log_has(path, rid, text, wait_s=10.0):
    """rank 0's log has a line of request rid containing text: read again for up to wait_s, as the engine's output
    reaches the file in blocks (a request that ends quickly can end before its lines are written)"""
    pat = re.compile(r'serve: req %d\b.*%s' % (rid, text))
    t_end = time.time() + wait_s
    while True:
        with open(path, errors='replace') as f:
            if any(pat.search(line) for line in f):
                return True
        if time.time() >= t_end:
            return False
        time.sleep(0.5)


def set_extend(e, on):
    """CONFIG extend (the other fields not sent), then STATS until it shows the value (published at most twice a second)"""
    e.send(CONFIG, struct.pack('<II', 3, 9) + struct.pack('<9q', *([-1] * 8 + [1 if on else 0])))
    t_end = time.time() + 10
    while time.time() < t_end:
        time.sleep(0.7)
        e.send(STATS_REQ, struct.pack('<II', 0, 0))
        while True:
            t, p = e.frame()
            if t == STATS:
                break
        n = struct.unpack('<I', p[4:8])[0]
        if n > EXTEND and struct.unpack('<Q', p[8 + 8 * EXTEND:16 + 8 * EXTEND])[0] == (1 if on else 0):
            return True
    return False


def log_from(path, off):
    """the log's lines from byte offset `off` on"""
    with open(path, errors='replace') as f:
        f.seek(off)
        return f.read().splitlines()


def wait_line(path, off, pattern, wait_s):
    """the first line from `off` on matching pattern, waiting up to wait_s for it (None: none came)"""
    pat = re.compile(pattern)
    t_end = time.time() + wait_s
    while True:
        for line in log_from(path, off):
            if pat.search(line):
                return line
        if time.time() >= t_end:
            return None
        time.sleep(0.5)


MOVE = re.compile(r'move check: (\d+) numbers, (\d+) differ')


def move_lines(lines):
    """(numbers, differ) of every `move check` line"""
    return [(int(m.group(1)), int(m.group(2))) for m in (MOVE.search(x) for x in lines) if m]


def void(what, e=None, rid=None):
    print('  VOID: %s: the run proves nothing (exit 2)' % what)
    if e is not None and rid is not None:
        e.send(0x03, struct.pack('<Q', rid))  # CANCEL
    return 2


def fork_crossing(e, a, T, log, name):
    """(e) / (e2) / (e3): see the header. Returns 0 (checks done: `fails` counts), 1 (stalled), 2 (void)."""
    global fails
    fork, d_first = name == 'e', name == 'e3'
    print('(%s) %s crosses 1M mid-reply (prompt %d, max_new %d)' % (
        name, {'e': 'a forked conversation', 'e2': 'a cold-read conversation', 'e3': 'a cold-read conversation beside an idle stored one'}[name],
        a.b_len, a.b_reply))
    off = os.path.getsize(log)
    with open(log, errors='replace') as f:
        text = f.read()
    if re.search(r'window: factor 32 open in', text) and not re.search(r'window: factor 32 closed in', text):
        print('  SKIP: the log already shows the factor-32 window open: a crossing needs no cut then. Restart the engine for (%s).' % name)
        return 2
    A, B, C, D = S0 + 8, S0 + 9, S0 + 10, S0 + 11
    PA = tile(T, a.a_len, 7)
    tail = tile(T, a.b_len - a.fork_at, 99)
    if tail[0] == PA[a.fork_at]:  # B must differ from A at the fork point itself, or the common prefix runs on
        tail = tile(T, a.b_len - a.fork_at, 101)
    check(tail[0] != PA[a.fork_at], 'B differs from A at position %d' % a.fork_at)
    PB = PA[:a.fork_at] + tail if fork else tile(T, a.b_len, 99)
    check(a.b_len < W16 < a.b_len + a.b_reply, 'B starts under 1,048,576 and its reply crosses it (%d + %d)' % (a.b_len, a.b_reply))
    kept = []
    try:
        if fork:
            ridA, oA = submit(e, A, PA, max_new=1, n_top=1)
            kept.append(A)
            show('A (kept)', oA)
            check(not oA['error'] and oA['completion'] == 1, 'A answered: %s' % oA['reason'])
        if d_first:
            ridD, oD = submit(e, D, tile(T, a.d_len, 3), max_new=1, n_top=1)
            kept.append(D)
            show('D (kept, idle)', oD)
            check(not oD['error'] and oD['completion'] == 1, 'D answered: %s' % oD['reason'])
        rq = e.submit(B, PB, max_new=a.b_reply, base=A if fork else 0, stop=(), n_top=1)
        kept.append(B)
        rid = rq[0]
        res, grown = {}, []

        def on_tokens(n):
            if a.green and fork and not grown and n >= a.engram_at:
                grown.append(n)
                e.send(CONFIG, struct.pack('<II', 3, 10) + struct.pack('<10q', *([-1] * 9 + [a.engram_mib])))

        th = threading.Thread(target=lambda: res.setdefault('o', e.collect(rq, on_tokens=on_tokens)), daemon=True)
        th.start()
        forks = wait_line(log, off, r'state: session \d+ forks \d+ at %d: ' % a.fork_at, 600) if fork else None
        if fork and forks is None:
            return void('no `forks A at %d` line' % a.fork_at, e, rid)
        print('  log: %s' % forks) if forks else None
        cross = wait_line(log, off, r'serve: req %d crosses from factor 16 to 32' % rid, 900)
        if cross is None:
            return void('no `crosses from factor 16 to 32` line for B', e, rid)
        t_cross = time.time()
        while th.is_alive() and time.time() - t_cross < a.stall_s:
            th.join(1.0)
        lines = log_from(log, off)
        bug = [x for x in lines if re.search(r'serve: (req %d waits for the window of factor |BUG: the window of factor \d+ answered busy .*: req %d,)' % (rid, rid), x)]
        if th.is_alive():
            print('  FAIL: stalled at the crossing: B had not completed %d s after the crossing line' % a.stall_s)
            for x in bug[:3]:
                print('    ' + x)
            print('    (%d window lines for B in all)' % len(bug))
            fails += 1
            e.send(0x03, struct.pack('<Q', rid))  # CANCEL
            th.join(60)
            return 1
        o = res['o']
        show('B (crossing)', o)
        check(not o['error'] and o['reason'] == 'length' and o['completion'] == a.b_reply,
              'B completed with %d tokens, reason %s, error "%s"' % (o['completion'], o['reason'], o['error']))
        check(not bug, 'no line of B waiting for its window (%d)' % len(bug))
        opened = wait_line(log, off, r'window: factor 32 open in', 10)
        check(opened is not None, 'the window of factor 32 opened (within 10 s of the crossing line, or earlier): %s' % (opened or 'no line'))
        if a.green and fork:
            check(bool(grown), 'the Engram grow (CONFIG engram_mib %d) went out at B\'s token %s' % (a.engram_mib, grown[0] if grown else '-'))
            ci0 = next((i for i, x in enumerate(lines) if re.search(r'serve: req %d crosses' % rid, x)), len(lines))
            gm = [m for m in (MOVE_RE.search(x) for x in lines[:ci0]) if m and m.group('who') == 'Engram cache']
            if not any(int(m.group('n')) > 0 and int(m.group('K')) > 0 for m in gm):
                return void('the premise: no `store: Engram cache: N numbers moved below the cut` line with N > 0 and running requests\' '
                            'numbers among them before the crossing (%s)' % [(m.group('n'), m.group('K')) for m in gm])
            print('  premise: the grow moved %s numbers, %s of them running requests\' (the fork shared)' % (gm[-1].group('n'), gm[-1].group('K')))
            logs = [lines] + [log_from(p, 0) for p in a.rank_logs.split(',') if p]
            for r, ls in enumerate(logs):
                ci = next((i for i, x in enumerate(ls) if re.search(r'serve: req %d crosses' % rid, x)), len(ls)) if r == 0 else None
                mv = move_lines(ls)
                check(bool(mv) and all(d == 0 for _, d in mv) and any(n > 0 for n, _ in mv),
                      'rank %d: %d move check lines, all 0 differ, with numbers moved (%s)' % (r, len(mv), mv[:6]))
                if r == 0 and ci < len(ls):
                    before, after = move_lines(ls[:ci]), move_lines(ls[ci:])
                    check(any(n > 0 for n, _ in before), 'rank 0: numbers moved before the crossing (the Engram grow, fork shared)')
                    # The window's take (window.cu window_open, through the same Lender::take as the grow) vacates its own cut,
                    # cut_top(n0, every group out + its own), which lies below the grow's; the grow moved what it found at or above its
                    # cut to the lowest free numbers (Alloc::take_below), far under both. So the window moves only what was taken
                    # between the two cuts, and nothing when the conversations' numbers all lay within the grow's cut; a move check
                    # line appears only when vacate moves numbers (store_core.cpp, StoreCore::vacate). Asked: what it moves is exact.
                    check(all(d == 0 for _, d in after),
                          'rank 0: every move check line after the crossing (the window) says 0 differ (%d lines, %d numbers moved)' % (
                              len(after), sum(n for n, _ in after)))
                    if not after:
                        print('  report: the window moved nothing: its cut was empty after the grow')
        if fork:
            check(o['cached'] >= a.fork_at - 2048, 'B reused A: cached %d of %d' % (o['cached'], len(PB)))
            ridC, oC = submit(e, C, PB, max_new=a.b_reply, stop=(), n_top=1)  # cold, another session, no base
            kept.append(C)
            show('the same prompt, cold (C)', oC)
            check(oC['cached'] == 0, 'C read cold (cached %d)' % oC['cached'])
            k = max(0, W16 - a.b_len)  # the tokens before the crossing, and after (a restart from a bookmark is its own question)
            check(list(o['ids'][:k]) == list(oC['ids'][:k]) and list(o['lp'][:k]) == list(oC['lp'][:k]),
                  'B equals the cold run before the crossing: %d tokens and log-probabilities bit for bit' % k)
            same = list(o['ids'][k:]) == list(oC['ids'][k:]) and list(o['lp'][k:]) == list(oC['lp'][k:])
            print('  report: after the crossing (%d tokens) B %s the cold run' % (len(o['ids']) - k, 'equals' if same else 'DIFFERS from'))
        return 0
    finally:
        for sid in kept:
            e.release(sid)


def submit(e, *a, **k):
    rq = e.submit(*a, **k)
    return rq[0], e.collect(rq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--log', required=True, help="rank 0's log (the factor lines)")
    ap.add_argument('--only', default='0,a,b,c,d')
    ap.add_argument('--long', type=int, default=1100000, help="(a)'s prompt, past 1M")
    ap.add_argument('--first', type=int, default=1040000, help="(b)'s first turn, under 1M")
    ap.add_argument('--second', type=int, default=1100000, help="(b)'s second turn, past 1M")
    ap.add_argument('--near', type=int, default=1046000, help="(c)'s prompt, shortly under 1M")
    ap.add_argument('--over', type=int, default=1050000, help="(d)'s prompt, past 1M")
    ap.add_argument('--reply', type=int, default=6000, help="(c)'s max_new: takes it past 1,048,576")
    ap.add_argument('--a-len', type=int, default=1040000, help="(e)'s A: positions of the conversation that is forked")
    ap.add_argument('--fork-at', type=int, default=1034240, help="(e)'s fork point: one of A's window bookmarks (a multiple of --snap-every, within 8,192 of A's end)")
    ap.add_argument('--b-len', type=int, default=1048300, help="(e)'s B: its prompt, under 1,048,576")
    ap.add_argument('--b-reply', type=int, default=800, help="(e)'s B: max_new, taking it past 1,048,576")
    ap.add_argument('--d-len', type=int, default=60000, help="(e3)'s D: the idle stored conversation")
    ap.add_argument('--green', action='store_true', help="(e): the relocation build: move-check lines and an Engram grow before the crossing")
    ap.add_argument('--engram-mib', type=int, default=4096, help='(e --green): CONFIG engram_mib at --engram-at')
    ap.add_argument('--engram-at', type=int, default=100, help="(e --green): B's token count at which the Engram grows")
    ap.add_argument('--rank-logs', default='', help='(e --green): ranks 1-3 logs, comma-separated')
    ap.add_argument('--stall-s', type=int, default=120, help="(e): B must complete within this many seconds of its crossing line")
    a = ap.parse_args()
    only = set(a.only.split(','))
    T = [int(x) for x in load_npy_i32(a.tokens)]
    e = Engine(a.socket)

    if '0' in only:
        print('(0) the window and a short prompt')
        check(e.max_ctx > W16, 'HELLO max_context %d is past 1,048,576 (start the engine with --max-ctx 2097152 or more)' % e.max_ctx)
        rid, o = submit(e, S0 + 1, T[:3000], max_new=8, n_top=1)
        show('short prompt', o)
        check(o['reason'] in ('stop', 'length') and not o['error'], 'it answers: %s' % o['reason'])
        check(log_has(a.log, rid, r'factor 16 \(window 1048576\)'), 'rank 0 log: factor 16')

    if 'a' in only:
        print('(a) a prompt of %d positions runs at factor 32' % a.long)
        rid, o = submit(e, S0 + 2, tile(T, a.long, 1), max_new=8, n_top=1)
        show('long prompt', o)
        check(not o['error'] and o['completion'] > 0, 'it answers: %s' % o['reason'])
        check(log_has(a.log, rid, r'factor 32 \(window 2097152\)'), 'rank 0 log: factor 32')

    if 'b' in only:
        print('(b) a conversation continued past 1M')
        B = S0 + 3
        P1 = tile(T, a.first, 7)
        rid1, o1 = submit(e, B, P1, max_new=16, n_top=1)
        show('first turn', o1)
        check(log_has(a.log, rid1, r'factor 16 '), 'the first turn ran at factor 16')
        P2 = P1 + list(o1['ids']) + tile(T, a.second - len(P1) - len(o1['ids']), 99)
        rid2, o2 = submit(e, B, P2, max_new=16, n_top=1)
        show('second turn (past 1M)', o2)
        check(o2['cached'] == 0, 'a new session read whole at the new factor (cached %d)' % o2['cached'])
        check(log_has(a.log, rid2, r'factor 32 '), 'the second turn ran at factor 32')
        check(log_line(a.log, r'serve: conversation %016x goes on past its factor-16 window: that copy .* to the disk tier' % B),
              'the factor-16 copy it left went to the disk tier at the crossing')
        rid3, o3 = submit(e, S0 + 4, P2, max_new=16, n_top=1)  # cold, another session, no base
        show('the same prompt, cold', o3)
        check(o3['cached'] == 0 and log_has(a.log, rid3, r'factor 32 '), 'cold at factor 32')
        check(list(o2['ids']) == list(o3['ids']) and list(o2['lp']) == list(o3['lp']),
              'the crossing turn equals the cold run: %d tokens and log-probabilities bit for bit' % len(o2['ids']))
        # a sibling whose prompt still fits the window matches the factor-16 session the conversation left
        P3 = P1 + list(o1['ids']) + tile(T, 100, 5)
        rid4, o4 = submit(e, S0 + 5, P3, base=B, max_new=8, n_top=1)
        show('sibling under 1M (base = the conversation)', o4)
        check(o4['cached'] >= a.first - 2048 and log_has(a.log, rid4, r'factor 16 '),
              'the sibling reused the old factor-16 session (read back from the disk tier): cached %d of %d' % (o4['cached'], len(P3)))

    if 'c' in only:
        print('(c) a reply that reaches its window (prompt %d, max_new %d)' % (a.near, a.reply))
        rid, o = submit(e, S0 + 6, tile(T, a.near, 3), max_new=a.reply, stop=(), n_top=0)
        show('mid-reply crossing', o)
        check(not o['error'] and o['reason'] == 'length', 'reason %s, error "%s"' % (o['reason'], o['error']))
        check(o['completion'] == a.reply, 'all %d tokens sent (%d)' % (a.reply, o['completion']))
        check(a.near + o['completion'] > W16, 'positions went past 1,048,576 (%d)' % (a.near + o['completion']))
        check(log_has(a.log, rid, r'crosses from factor 16 to 32'), 'rank 0 log: the request crossed')
        check(log_has(a.log, rid, r'factor 32 '), 'rank 0 log: it was read again at factor 32')

    if 'd' in only:
        print('(d) Extend context off: a prompt of %d positions is refused' % a.over)
        check(set_extend(e, False), 'STATS shows extend 0')
        try:
            t0 = time.time()
            rid, o = submit(e, S0 + 7, tile(T, a.over, 11), max_new=8, n_top=1)
            show('prompt over the window', o)
            check(o['error'] != '' and o['reason'] == 'error', 'refused: reason %s, error "%s"' % (o['reason'], o['error']))
            check('> %d maximum' % W16 in o['error'], 'the window it names is %d' % W16)
            check(o['completion'] == 0 and o['cached'] == 0, 'no prefill: %d tokens, cached %d' % (o['completion'], o['cached']))
            check(time.time() - t0 < 60, 'it came back at once (%.1f s)' % (time.time() - t0))
        finally:
            check(set_extend(e, True), 'STATS shows extend 1 again')

    for m in ('e', 'e2', 'e3'):
        if m in only:
            if fork_crossing(e, a, T, a.log, m) == 2:
                return 2

    print('%s (%d failures)' % ('FAIL' if fails else 'PASS', fails))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

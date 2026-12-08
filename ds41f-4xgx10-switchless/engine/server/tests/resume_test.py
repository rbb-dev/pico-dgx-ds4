#!/usr/bin/env python3
"""Resumes: more sessions decode than a run holds, taking turns. Two rows; through rank 0's socket.

Turns row (the default): --sessions N decode together beside --slots 2 and a small pool (--pool-tokens small, --disk-gib 0).
Checks that every session's response equals the same session decoding alone (greedy). A paused request keeps its line (a
newcomer never takes it) and the store never evicts a conversation a line holds, so these resumes go on from their own lines and
read nothing again.

  resume_test.py --socket S --tokens T.npy [--ctx 40000] [--new 400] [--sessions 3] [--stride 50000]      exit 0 when every response is bit-equal

Crossing row (the brief-reader resume, judged after another flight of its pass): a resume reads its context again only after its
reply crosses its window (the whole conversation, read again at the next factor) or after a park on the SSD; the crossing is the one
that happens on demand. The lead session (--lead-ctx, from the tokens' start, factor 16) is read alone; at its first token the other
session is submitted: --sessions 2, its prompt --ctx 1048832 tokens (at least 1,048,576: factor 32 from its start). The lead's reply
crosses to factor 32 at 1,048,576 - --lead-ctx tokens; the row needs the other session decoding by then (its ~1M prompt is read in
pieces beside the lead first), so --lead-ctx leaves room for that read. What run() does with it then (serve.cpp run()):
  - the run in which the lead crosses is the lead's alone: its rows are factor 16, the other's 32 (a step's rows share one factor),
    so the other was set aside to the front of the turns and the lead goes back behind it (the turn rule: it has just had a token);
  - the next pass: order_by_gap puts the other first (longest without a token); lead_other_factor (the last run's factor 16) leads
    with the first flight of another factor, the other again; the pass takes the other (factor 32, its line: live), then the lead
    (factor 32 now, no session at it: a resume), with the turns empty. The resume is judged last in its pass, beside one decoder
    the pass already took (il::decoders_beside), none in the turns.
With --interleave-whole-rows at or above the crossing's rows, the gap rule reads that resume in pieces as a brief reader: rank 0's
log gains "resumes in pieces: R rows to read again, judged beside D decoders (K of them taken this pass)" with R <= --whole-rows.
Judged: at least --want-pieces such lines, at least --want-taken of them with K >= 1 (0: not judged), at least one "crosses from
factor" line during the run, and every session ends with its whole reply (length or stop). Together-vs-alone is not judged in this
row (sessions decoded in a batch differ from their runs alone in the last bits). Void (exit 2): no crossing line; the other session's
first token after the lead's reply reached the crossing (its resume was judged with nobody decoding); lines of the brief reader with
no K >= 1 (the resume was judged first in its pass).

  engine: --max-ctx 2097152 --interleave-whole-rows 2097152 --slots 3 --log RANK0_LOG
  resume_test.py --socket S --tokens T.npy --lead-ctx 1040384 --lead-new 9000 --ctx 1048832 --new 12000 --sessions 2 --stride 0 \\
      --whole-rows 2097152 --want-pieces 1 --want-taken 1 --log-cmd 'cat RANK0_LOG'

RED: the same build with -DPICO_DECODERS_V1 (the turns only: the resume judged last in its pass is judged as if nobody decoded and
read whole: 0 lines, exit 1), or -DPICO_OLD_RULES (before the gap rule a resume of at most --interleave-whole-rows rows is read whole:
0 lines, exit 1), or the engine started with --no-interleave (0 lines). The same row with the default --interleave-whole-rows prints
the line with R over --whole-rows (a long prompt's resume, not a brief reader): exit 1, as it must be. The tokens file holds at least
--stride + --ctx and --lead-ctx tokens.
"""
import argparse
import re
import shlex
import struct
import subprocess
import sys
import time

from serve_test import DONE, PROGRESS, REASONS, TOKENS, Engine, load_npy_i32

PIECES = re.compile(r'resumes in pieces: (\d+) rows(?: to read again, judged beside (\d+) decoders \((\d+) of them taken this pass\))?')
WINDOW_16 = 1048576  # the window of factor 16: the lead's reply crosses when its prompt and reply reach it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--ctx', type=int, default=40000)
    ap.add_argument('--new', type=int, default=400)
    ap.add_argument('--sessions', type=int, default=3, help='sessions decoding together (the crossing row: the lead and the others)')
    ap.add_argument('--stride', type=int, default=50000, help='where each session\'s prompt starts in the tokens, apart')
    ap.add_argument('--lead-ctx', type=int, default=0, help='the crossing row: the lead session\'s prompt (0: the turns row)')
    ap.add_argument('--lead-new', type=int, default=600, help='the crossing row: the lead\'s reply (past its window)')
    ap.add_argument('--whole-rows', type=int, default=0, help='count only "resumes in pieces" lines of at most these rows '
                    '(the engine\'s --interleave-whole-rows: the brief readers); 0: every line')
    ap.add_argument('--log-cmd', default='', help="a command printing rank 0's log (for --want-pieces)")
    ap.add_argument('--want-pieces', type=int, default=0, help='"resumes in pieces" lines the run must add to the log (0: not judged)')
    ap.add_argument('--want-taken', type=int, default=0, help='the crossing row: of those lines, at least this many judged after another '
                    'flight of their pass (0: not judged)')
    a = ap.parse_args()

    def log_counts():
        if not a.log_cmd:
            return None
        text = subprocess.run(shlex.split(a.log_cmd), capture_output=True, text=True).stdout
        lines = [(int(m.group(1)), int(m.group(3) or 0)) for m in PIECES.finditer(text)]
        brief = [k for r, k in lines if not a.whole_rows or r <= a.whole_rows]
        return len(brief), len(lines), text.count('crosses from factor'), sum(1 for k in brief if k >= 1)
    c0 = log_counts()
    T = list(load_npy_i32(a.tokens))
    e = Engine(a.socket)
    S = 0x7265736d00000000 | (int(time.time() * 1000) & 0xffffffff) << 8
    N = a.sessions
    lead = a.lead_ctx > 0
    if lead and N < 2:
        raise SystemExit('resume_test: the crossing row needs the lead and at least one other session (--sessions 2 or more)')
    need = max(a.lead_ctx, (N - 1) * a.stride + a.ctx)
    if need > len(T):
        raise SystemExit('resume_test: the prompts need %d tokens; the file has %d' % (need, len(T)))
    prompts = [T[i * a.stride:i * a.stride + a.ctx] for i in range(N)]
    news = [a.new] * N
    if lead:
        prompts[0], news[0] = T[:a.lead_ctx], a.lead_new
    alone = None if lead else [e.run(S + 10 + i, p, max_new=news[i], n_top=2, keep=False, stop=()) for i, p in enumerate(prompts)]
    reqs = {}

    def submit(i):
        reqs[e.submit(S + 1 + i, prompts[i], max_new=news[i], n_top=2, keep=False, stop=())[0]] = i
    for i in ([0] if lead else range(N)):
        submit(i)
    out = {i: {'ids': [], 'lp': [], 'top': [], 'reason': None, 'first': None} for i in range(N)}
    crossing_at = None  # the crossing row: when the lead's reply reached its window (its next token goes on at factor 32)
    done = set()
    while len(done) < N:
        t, p = e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            o = out[reqs[r]]
            if o['first'] is None:
                o['first'] = time.time()
            o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
            if lead and reqs[r] == 0 and crossing_at is None and a.lead_ctx + len(o['ids']) >= WINDOW_16:
                crossing_at = time.time()
            off = 16 + 4 * n
            if fl & 1:
                o['lp'] += struct.unpack('<%df' % n, p[off:off + 4 * n])
                off += 4 * n
            if fl & 2:
                pairs = struct.unpack('<' + 'If' * (n * 2), p[off:off + 16 * n])
                for i in range(n):
                    o['top'].append(list(zip(pairs[4 * i::2][:2], pairs[4 * i + 1::2][:2])))
            if lead and len(reqs) == 1:  # the lead's first token: the others join it and decode beside it
                for i in range(1, N):
                    submit(i)
        elif t == DONE:
            r, reason = struct.unpack('<QI', p[:12])
            done.add(r)
            out[reqs[r]]['reason'] = REASONS[reason]
            print('session %d: %s, %d tokens' % (reqs[r], REASONS[reason], len(out[reqs[r]]['ids'])))
        elif t != PROGRESS:
            raise RuntimeError('frame %#x' % t)
    ok = True
    for i in range(N):
        if lead:
            whole = out[i]['reason'] in ('length', 'stop') and (out[i]['reason'] == 'stop' or len(out[i]['ids']) == news[i])
            print('session %d: %s, %d of %d tokens' % (i, 'WHOLE REPLY' if whole else 'CUT SHORT', len(out[i]['ids']), news[i]))
            ok = ok and whole
            continue
        eq = out[i]['ids'] == alone[i]['ids'] and out[i]['lp'] == alone[i]['lp'] and out[i]['top'] == alone[i]['top']
        n = 0
        while n < min(len(out[i]['ids']), len(alone[i]['ids'])) and out[i]['ids'][n] == alone[i]['ids'][n]:
            n += 1
        print('session %d together vs alone: %s (tokens equal %d/%d)' % (i, 'BIT-EQUAL' if eq else 'DIFFER', n, len(alone[i]['ids'])))
        ok = ok and eq
    if a.want_pieces or lead:
        c1 = log_counts()
        if c0 is None or c1 is None:
            print('resume_test: VOID (no --log-cmd: the log is the only witness of a resume read in pieces)')
            sys.exit(2)
        got, every, crossed, taken = c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]
        print('"resumes in pieces" lines during the run: %d of at most %s rows, %d in all (want at least %d), %d judged after another flight '
              'of their pass (want at least %d); crossings %d' % (got, a.whole_rows or 'any', every, a.want_pieces, taken, a.want_taken, crossed))
        if lead and crossed < 1:
            print('resume_test: VOID (the lead did not cross its window: --max-ctx past 1,048,576, and --lead-ctx within --lead-new of it)')
            sys.exit(2)
        if a.want_taken:
            others = [out[i]['first'] for i in range(1, N)]
            if crossing_at is None or any(t is None or t > crossing_at for t in others):
                print('resume_test: VOID (another session was not decoding when the lead crossed: a larger --lead-new and a smaller --lead-ctx '
                      'leave its prompt the time to be read)')
                sys.exit(2)
            if got >= a.want_pieces and taken < a.want_taken:
                print('resume_test: VOID (the resume was judged first in its pass, not after another flight: see the row\'s premise)')
                sys.exit(2)
        ok = ok and got >= a.want_pieces
    print('resume_test: %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

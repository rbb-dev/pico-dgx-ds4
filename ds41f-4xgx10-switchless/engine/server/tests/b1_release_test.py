#!/usr/bin/env python3
"""B1 (the store): a line that lets its conversation go gives back the numbers nothing was written to (STORE-DESIGN, D421 section 3 B1).

PROVES, on the engine: (1) conversations whose prompts end just under a number's edge (so the line maps one number past what it writes
in every list) leave their line when more conversations than lines are made, and for each one that does the log says
"state: session H lets go of its line: N numbers nothing was written to back in the pool" with N >= 4 (one number in each of the four
lists); (2) STATS held_unwritten (the mapped-ahead numbers nothing was written to) is the lines' own: N for each conversation still on a
line, none for those that let go (a line keeps its reach while it holds a conversation; the trim is at the let-go); (3) after every conversation is released, pool_held
is back at its start value.

WHY THE SOCKET: the last step is a RELEASE frame per conversation, which dsfront's HTTP API cannot send, and the sessions are named by
this test so it can release them. The engine's socket serves ONE front-end connection at a time: DSFRONT MUST BE STOPPED. Nothing else
may run on the engine (no users, no agents); the engine is the normal pico start, no extra env (it needs no fault seam).

START SETTINGS: pico-ctl start with the served settings (K lines = its --slots; `--lines` below must equal it), PROMPT_CACHE_GIB, SPILL_GIB
and ABLIT as the head's ENGINE-CONFIG.env; this test changes none of them and changes nothing else. It takes ESTIMATE 6 to 10 minutes
(K+3 prompts of ~32,700 tokens at the served prefill speed, plus K+3 short replies).

  python3 b1_release_test.py --socket ~/dsgb10/run/engine.sock --tokens ~/dsgb10/testdata/docs-real.npy --lines K --log JOURNAL_FILE
      JOURNAL_FILE: rank 0's log as a file that grows while the test runs (journalctl --user -u pico-engine -o cat -f > FILE &, started
      by hand before the test and stopped by hand after it).

PASS LINES: "pass: N conversations let go of their line, each said it", "pass: the conversations that let go hold no number nothing was written to", "pass: held back at
its start value"; exit 0. Any "FAIL:" line and exit 1 otherwise.

NO AUTOMATIC RESET: the test restores nothing. It ends by releasing its own conversations (the step it tests) and prints the state it
leaves (STATS free, held, conversations); a failure leaves the conversations where they are for the person to read and release by hand.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from move_lib import stats_by_name  # noqa: E402
from serve_test import Engine, load_npy_i32  # noqa: E402

S0 = 0x6231000000000000  # 'b1'
LET_GO = re.compile(r'state: session (-?\d+) lets go of its line: (\d+) numbers nothing was written to back in the pool')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--lines', type=int, required=True, help="the engine's --slots")
    ap.add_argument('--log', required=True)
    ap.add_argument('--len', type=int, default=32700, help="prompt length: 128 positions or fewer under a number's edge (32,768)")
    ap.add_argument('--extra', type=int, default=3, help="conversations beyond the lines")
    a = ap.parse_args()
    T = [int(x) for x in load_npy_i32(a.tokens)]
    n = a.lines + a.extra
    if len(T) < n * 1000 + a.len:
        print('FAIL: the token file is too short for %d distinct prompts' % n)
        return 1
    fails = 0

    def fail(msg):
        nonlocal fails
        fails += 1
        print('FAIL: ' + msg)

    log_from = os.path.getsize(a.log)
    e = Engine(a.socket)
    s0 = stats_by_name(e)
    print('start: free %d, held %d, on lines %d, in memory %d, on disk %d' % (
        s0['pool_free'], s0['pool_held'], s0['conv_on_lines'], s0['conv_in_memory'], s0['conv_on_disk']), flush=True)
    sids = [S0 + 1 + i for i in range(n)]
    held_after = []
    for i, sid in enumerate(sids):
        prompt = T[i * 1000:i * 1000 + a.len]  # distinct starts: no shared prefix between the conversations
        o = e.run(sid, prompt, max_new=8, n_top=1)
        if o['error']:
            fail('conversation %d: %s' % (i, o['error']))
        held_after.append(stats_by_name(e)['pool_held'])
        print('conversation %d made: held %d' % (i, held_after[-1]), flush=True)
    s1 = stats_by_name(e)
    with open(a.log, 'r', errors='replace') as f:
        f.seek(log_from)
        said = LET_GO.findall(f.read())
    gave = [int(x[1]) for x in said]
    if len(said) >= a.extra and all(g >= 4 for g in gave):
        print('pass: %d conversations let go of their line, each said it (numbers: %s)' % (len(said), gave))
    else:
        fail('the log says %d lets-go lines with numbers %s; wanted at least %d, each >= 4' % (len(said), gave, a.extra))
    # A conversation still on a line keeps the numbers its line mapped ahead of what it wrote (the step's reach: legitimate while the line
    # holds it); one that let go of its line holds none of them. STATS held_unwritten (B3's count of mapped-ahead numbers nothing was
    # written to) after the conversations are made is therefore the lines' own: each let-go line names how many its line had mapped ahead,
    # and every conversation here is the same length, so each line on a conversation holds that many. Without the trim the conversations
    # that let go would add theirs too.
    per_line = gave[0] if gave else -1
    unwritten = s1['held_unwritten']
    print('mapped ahead and unwritten: %d held, %d conversations on lines, %d let go (%d each)' % (
        unwritten, s1['conv_on_lines'], len(said), per_line))
    if per_line > 0 and unwritten == per_line * s1['conv_on_lines']:
        print('pass: the conversations that let go hold no number nothing was written to (%d = %d lines x %d)' % (
            unwritten, s1['conv_on_lines'], per_line))
    else:
        fail('mapped ahead and unwritten %d, not %d lines x %d: a conversation that let go still holds numbers nothing was written to' % (
            unwritten, s1['conv_on_lines'], per_line))
    for sid in sids:
        e.release(sid)
    s2 = stats_by_name(e)
    if s2['pool_held'] == s0['pool_held']:
        print('pass: held back at its start value (%d)' % s2['pool_held'])
    else:
        fail('held is %d after the release, started at %d' % (s2['pool_held'], s0['pool_held']))
    print('state left: free %d, held %d, on lines %d, in memory %d, on disk %d' % (
        s2['pool_free'], s2['pool_held'], s2['conv_on_lines'], s2['conv_in_memory'], s2['conv_on_disk']))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""The gap rule: a brief reader never waits behind a long prompt that has not begun (--case queue: il::queue_at, first_that_begins), nor behind a
second reader that is reading (--case third: il::third_reader).

--case queue (the default):
Every line is held by a decoding conversation (--slots 4 --big-slots 0, four decoders), so a long cold prompt (--long rows) cannot
begin and waits in the queue of long prompts. A short cold prompt (--short rows: under --interleave-whole-rows, over the whole-read
line beside decoders, so a brief reader) arrives after it. Then one decoder ends and its line is free. Judged: the short prompt is
read first (its first token before the long one's) and within --short-max s of the line coming free, and the decoders' longest wait
while it is read is at most --wait-max. A guard of the queue order: a brief reader queued behind the long prompt (the order without
the rule) would wait for the whole long read. Through rank 0's socket; nothing is kept (keep off).

  dsgb10_rank --mode serve --slots 4 --big-slots 0 ...
  python3 engine/server/tests/brief_queue_test.py --socket S --tokens T.npy [--long 400000] [--short 8000]   exit 0 when every check passes

--case third: four decoders, a long cold prompt (--long) reading, a second one of --second rows (at most --interleave-push-rows) reading
beside it, then a short cold one (--short, a brief reader) arrives. Judged: its first token within --short-max s of its arrival and
before the second reader's, and the decoders' longest wait at most --wait-max. A brief reader queued behind the second reader (without
il::third_reader) would wait for all of its read (about 20 s at 120K rows with the share's windows). Seven lines:

  dsgb10_rank --mode serve --slots 7 --big-slots 0 ...
  python3 engine/server/tests/brief_queue_test.py --case third --socket S --tokens T.npy [--long 400000] [--second 120000] [--short 6000]

The host cases of interleave_test (queue_at, first_that_begins, third_reader) are the RED under -DPICO_OLD_RULES; these runs guard
the order on the GPU (an engine without the rules reads the short prompt whole in its Admit pass instead, and passes them).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x6271756500000000  # 'bque'
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def longest_wait(e, rids, t0, t1):
    w = 0.0
    for r in rids:
        t = e.recs[r]['t_tok']
        w = max([w] + [y - x for x, y in zip(t, t[1:]) if y > t0 and x < t1])
    return w


def third(e, T, a):
    dec = [e.start('decoder %d' % i, S0 + 1 + i, T[30000 + 3000 * i:31000 + 3000 * i], max_new=20000, keep=False) for i in range(4)]
    e.pump(lambda: all(e.ntok(r) >= 20 for r in dec))
    lng = e.start('long', S0 + 10, T[100000:100000 + a.long], max_new=1, keep=False)
    t0 = time.time()
    e.pump(lambda: time.time() > t0 + 3 or e.finished(lng))
    sec = e.start('second', S0 + 12, T[60000:60000 + a.second], max_new=1, keep=False)
    t0 = time.time()
    e.pump(lambda: time.time() > t0 + 3 or e.finished(sec))
    check(not e.recs[lng]['t_tok'] and not e.recs[sec]['t_tok'], 'both long prompts are still being read when the short one arrives')
    t_arr = time.time()
    sht = e.start('short', S0 + 11, T[40000:40000 + a.short], max_new=1, keep=False)
    e.pump(lambda: e.finished(sht, sec), timeout=3600)
    ts, t2 = e.recs[sht]['t_tok'][0], e.recs[sec]['t_tok'][0]
    print('  MEASURED the short prompt\'s first token %.2f s after its arrival, the second reader\'s after %.2f s' % (ts - t_arr, t2 - t_arr))
    check(ts < t2, 'red: the brief reader was read before the second reader (it began beside it, third)')
    check(ts - t_arr <= a.short_max, 'its first token %.2f s after it arrived (at most %.1f)' % (ts - t_arr, a.short_max))
    w = longest_wait(e, dec, t_arr, ts)
    check(w <= a.wait_max, "the decoders' longest wait while it was read %.2f s (at most %.2f)" % (w, a.wait_max))
    for r in dec:
        e.cancel(r)
    e.cancel(lng)
    e.pump(lambda: e.finished(*dec, lng), timeout=3600)
    print('brief_queue_test --case third: %s' % ('%d failed' % fails if fails else 'all checks pass'))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--case', choices=('queue', 'third'), default='queue')
    ap.add_argument('--second', type=int, default=120000, help='--case third: the second reader')
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--long', type=int, default=400000, help='the long cold prompt that waits for a line')
    ap.add_argument('--short', type=int, default=8000, help='the brief reader that arrives after it')
    ap.add_argument('--first-ends', type=int, default=400, help='tokens the first decoder decodes before it ends and frees its line')
    ap.add_argument('--short-max', type=float, default=15.0, help='the brief reader\'s first token at most this many s after the line is free')
    ap.add_argument('--wait-max', type=float, default=0.75, help="the decoders' longest wait while it is read")
    a = ap.parse_args()
    T = list(load_npy_i32(a.tokens))
    e = Mux(a.socket)
    if a.case == 'third':
        return third(e, T, a)
    dec = [e.start('decoder %d' % i, S0 + 1 + i, T[30000 + 3000 * i:31000 + 3000 * i], max_new=a.first_ends if i == 0 else 20000, keep=False)
           for i in range(4)]
    e.pump(lambda: all(e.ntok(r) >= 20 for r in dec))
    lng = e.start('long', S0 + 10, T[100000:100000 + a.long], max_new=1, keep=False)
    t0 = time.time()
    e.pump(lambda: time.time() > t0 + 2 or e.finished(lng))
    check(not e.recs[lng]['t_tok'], 'the long prompt has not begun: every line is held by a decoder')
    sht = e.start('short', S0 + 11, T[60000:60000 + a.short], max_new=1, keep=False)
    e.pump(lambda: e.finished(dec[0]))
    t_free = e.recs[dec[0]]['done']['t']
    e.pump(lambda: e.finished(sht, lng), timeout=3600)
    ts, tl = e.recs[sht]['t_tok'][0], e.recs[lng]['t_tok'][0]
    print('  MEASURED the line came free at 0; the short prompt\'s first token after %.2f s, the long one\'s after %.2f s' % (ts - t_free, tl - t_free))
    check(ts < tl, 'red: the brief reader was read before the long prompt that had not begun')
    check(ts - t_free <= a.short_max, 'its first token %.2f s after the line came free (at most %.1f)' % (ts - t_free, a.short_max))
    w = longest_wait(e, dec[1:], t_free, ts)
    check(w <= a.wait_max, "the decoders' longest wait while it was read %.2f s (at most %.2f)" % (w, a.wait_max))
    for r in dec[1:]:
        e.cancel(r)
    e.pump(lambda: e.finished(*dec[1:]))
    print('brief_queue_test: %s' % ('%d failed' % fails if fails else 'all checks pass'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

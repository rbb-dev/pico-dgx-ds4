#!/usr/bin/env python3
"""The session store's disk tier (docs/engine.md, Serving), through rank 0's socket (serve_test.py's client). A session's turns,
each after a filler request in another session; two arms.

ARM compare (the default): the same requests on two servers, compared bit for bit.
  - a store-only server (--disk-gib 0 --kv-split off): the session waits in the store, whatever the pool;
  - a spilling server: a pool that holds the longest conversation's turn, or the filler, but not the filler beside the shortest
    conversation's stored pieces; one line, so the filler takes the conversation's line. With a disk tier the server spills nothing
    at a request's end (the imager writes every piece in the background; serve.cpp evict() returns): the stored conversation's pieces
    are imaged and stay in the pool as ghosts, which a take hands out only after every plain free number (chunks.h take()). The
    filler is as long as the context allows, so its take reaches the conversation's ghosts, and the conversation's next turn reads
    those pieces back from the disk.
  --out writes each request's tokens, logprobs, `cached` and prompt; --compare A B checks them equal, ids and logprobs and `cached`:
  a session back from the disk continues exactly as if it had stayed. The turns: a long one (CED replays the decoder), a short one
  (an exact continuation), a regenerate, a divergence far back (a window snapshot), and a fork of the spilled session. The divergence
  and the fork restart inside the prompt and add 300 positions, so they are also checked against the same prompt prefilled cold (CED:
  bit for bit) in the same run. The +300 turn is compared with cold too, for information only: its history holds decoded positions,
  whose roundings a cold prefill does not reproduce (docs/engine.md, Exact reuse).
  The test proves its premise before it compares (--log, on the spilling server): from STATS, the sizes below; from rank 0's log,
  each turn after the first is followed by its read-back with something read ("back from disk ... restart point N of N": nothing
  lost, every checksum equal), and the +300 and +40 turns restart at the history's end (`cached` = the history's size). A premise
  that did not hold ends the run with exit 2, "did not reach the path", and the numbers; never DIFFER, never 0.

SPLIT (the store-only server in a split mode): the same requests on a server with no disk tier and --kv-split max (cache is
  max: server/main.cpp), compared 12 of 12 with the store-only record of --kv-split off. With --disk-gib 0 the imager is off
  (server/main.cpp mo.imager), so an idle conversation is split into quarter slots by the server's split commands (serve.cpp
  split_tick, kStSplit; max splits at every level, split_pace.h level) and its next turn takes them back by exchange (join_back /
  join_unit, kStJoin). The premise is proved from STATS around every turn after the first (no --log needed): after the filler, the
  split went quiet with the conversation split (conv_split >= 1, quarter_slots > 0); over the turn, joins_total rose (its return was
  a join: only a split conversation's quarter slots are joined); nothing was dropped from L2 (l2_dropped_total 0: the pool was never
  short, so no piece was cut). A premise that did not hold: exit 2. A store-only server in --kv-split tiered splits nothing while the pool is above
  its high mark: it is neither the record nor this arm, and exits 2 here: give the record --kv-split off.
  What the step-C CACHE section also named is not reachable by any start and is not run: quarter images on the disk tier read back
  and exchanged (with a disk tier the imager is on, no quarter slot exists and a join there stops the rank: store_core.cpp join,
  "reached under the imager"). The spilling and tight servers in max run the same store path as with the served default tiered
  (both mark: state.cu make_store g.mark = imager && kv_split; the two modes differ in the rides inside a decoding run only,
  split_pace.h ride_due, and here nothing else is idle while a turn decodes): the spilling server's compare covers them.
      MAXCTX=70000 engine-test.sh BIN "--slots 1 --big-slots 0 --snap-every 4096 --disk-gib 0 --kv-split max --disk-tag g5split" \\
          disk_test.py --out split.json      then   disk_test.py --compare store.json split.json

ARM tight (--arm tight): the admission feature's own arm. A pool of 35 numbers holds one long conversation and nothing else: its window
  bookmarks leave no number for the end bookmark, so a turn after the disk restarts at the prompt's end (it equals cold, not the live
  continuation) and the run is NOT compared with the store-only server. It must run to its end (no wait, no stop of the engine) and
  pass its checks against cold: 4 of 4.

The arithmetic of the spilling server (the engine's constants: 8,192 entries a number, a lookahead of 4,096 positions, 64 entries of
slack, a window bookmark 2 numbers, an end bookmark 3, a snapshot every --snap-every positions; path_proof.py computes each):
  longest conversation 64,000 positions, its longest turn 64,436 with the response:
    reservation  numbers_for(64,436 - 1 + 4,096 + 64 = 68,595) = 5 + 5 + 5 + 9 = 24 numbers (sources 0-2: 4.2 entries' worth -> 5 each;
                 source 3: 8.4 -> 9)
    the cold prefill's bookmarks, --snap-every 4096: 15 (4,096 .. 61,440) + 1 at the prompt's end = 16 -> 32 numbers
    the end bookmark 3 numbers: 24 + 32 + 3 = 59 numbers at the peak
  the shortest conversation, 20,000 positions, stored after its first turn (20,024): lists 9 + 5 kept bookmarks of 2 + end 3 = 22
  the filler, --max-ctx less 100 = 69,900 positions with 2 new: reservation 25 + 18 prefill bookmarks of 2 + end 3 = 64 at its peak;
    25 + 13 kept bookmarks of 2 + 3 = 54 at the least (keep_snap thins the bookmarks as the history grows)
  --pool-tokens 240000 = 74 numbers, 73 takeable (one is the guard): 59 <= 73 and 64 <= 73 (a turn and the filler each fit alone);
  beside the 20,000-position conversation's 22 ghosts 51 numbers are plain free, under the filler's least 54, so the filler takes at
  least 3 of the conversation's numbers and its next turn reads them back (the 64,000-position one's 47 leave 26 plain free).
  (The tight arm's pool of 35 numbers is under the 59: that is why it cannot be compared.)

Engine settings (engine-test.sh takes them as one string; give both servers the same lines and snapshot spacing):
  store-only : MAXCTX=70000 engine-test.sh BIN "--slots 1 --big-slots 0 --snap-every 4096 --disk-gib 0 --kv-split off --disk-tag g5store" \\
                   disk_test.py --out store.json
  spilling   : MAXCTX=70000 engine-test.sh BIN "--slots 1 --big-slots 0 --snap-every 4096 --pool-tokens 240000 --disk-gib 32 --disk-tag g5disk" \\
                   disk_test.py --out disk.json --log ~/dsgb10/logs/engine-disk_test.log
  split      : the SPLIT section's start, disk_test.py --out split.json
  compare    : python3 engine/server/tests/disk_test.py --compare store.json disk.json        (12 of 12 requests equal; split.json the same)
  tight arm  : MAXCTX=110000 engine-test.sh BIN "--slots 4 --big-slots 0 --pool-tokens 110000 --disk-gib 32 --disk-tag g5tight" disk_test.py --arm tight

  python3 engine/server/tests/disk_test.py --out store.json                                     # against a store-only server
  python3 engine/server/tests/disk_test.py --out disk.json --log engine.log                     # against the spilling server
  python3 engine/server/tests/disk_test.py --compare store.json disk.json
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_proof import END_NUMBERS, SNAP_NUMBERS, Log, NotReached, back_re, need, reservation, snaps_kept, spill_re, stored_lists  # noqa: E402
from serve_test import Engine, load_npy_i32, same, show  # noqa: E402
from stats_test import stats  # noqa: E402


SNAP_EVERY = 4096    # --snap-every of both servers
FILLER_OFF = 100000  # the filler's text starts here in the token file (the conversations' prompts and tails lie under 76,000)
FILLER_NEW = 2       # the filler's reply


def filler_len(max_ctx):
    """The filler's prompt: as long as the context allows, so its take reaches the conversation's ghosts."""
    return max_ctx - 100


def filler_need(n, least):
    """Numbers the filler of n positions takes: at its peak every prefill bookmark is held; `least`: only those keep_snap keeps."""
    snaps = len(snaps_kept(n + FILLER_NEW, SNAP_EVERY, n)) if least else (n - 1) // SNAP_EVERY + 1
    return reservation(n + FILLER_NEW) + SNAP_NUMBERS * snaps + END_NUMBERS


def stored_need(n):
    """Numbers a conversation of n positions holds stored after its first turn (24 new): lists, kept bookmarks, end bookmark."""
    return stored_lists(n + 24) + SNAP_NUMBERS * len(snaps_kept(n + 24, SNAP_EVERY, n)) + END_NUMBERS


class Proof:
    """The premise of the compare arm, read from rank 0's log: what each compared turn must have been preceded and followed by."""

    def __init__(self, log):
        self.log = log
        self.mark = None  # where the log stood when the conversation's last turn ended
        self.hist = {}    # session -> positions its history holds
        self.whole = 0    # compared turns preceded by a whole spill of their conversation (a server without the imager spills)

    def after_turn(self, session, o, prompt_len):
        self.hist[session] = prompt_len + len(o['ids'])
        self.mark = self.log.mark()

    def before(self, name, key, expect_continuation):
        """Called after the turn: the conversation's pieces left the pool since its last turn and came back whole: its read-back
        line, something read (the store's line before it), restart point N of N, every checksum equal. A stored conversation
        leaves piece by piece as the filler's take reaches its ghosts; a whole spill ("serve: spill session ...") is counted,
        not required (with a disk tier the server spills nothing at a request's end)."""
        m = re.search(spill_re(key), self.log.text(self.mark), re.M)
        if m and int(m.group(2)) == self.hist[key]:
            self.whole += 1
            print('  log: %s (whole)' % m.group(0).strip())
        b = self.log.wait_for(back_re(key), 'the read-back before "%s"' % name, since=self.mark)
        text = self.log.text(self.mark)
        reads = re.findall(r'state: session \d+ back from disk: ([\d.]+) MiB in', text[:text.find(b.group(0))])
        need(bool(reads) and float(reads[-1]) > 0, '"%s": pieces of the conversation came back from the disk (%s MiB read)' % (
            name, reads[-1] if reads else 'nothing'))
        need(int(b.group(4)) == int(b.group(5)), '"%s": every piece came back (restart point %s of %s)' % (name, b.group(4), b.group(5)))
        need(not re.search(r'state: session \d+: ERROR', text), '"%s": every piece read back matched its checksum' % name)
        return int(b.group(5))

    def pre(self, name, key):
        """Called after the filler, before the turn: nothing to read here (the log is read after the turn)."""

    def done(self):
        print('  log: %d compared turns came after a whole spill of their conversation (none is expected with a disk tier)' % self.whole)


class SplitProof:
    """The premise of the SPLIT section (a store-only server in --kv-split max), from STATS: before each compared turn the split was quiet
    with a conversation split, over the turn the conversation was joined back (a join takes quarter slots back: only a split
    conversation has them), and no conversation was dropped from L2."""

    def __init__(self, e, quiet_s=30):
        self.e = e
        self.quiet_s = quiet_s
        self.hist = {}    # session -> positions its history holds
        self.s_pre = None
        self.turns = 0

    def after_turn(self, session, o, prompt_len):
        self.hist[session] = prompt_len + len(o['ids'])

    def pre(self, name, key):
        """After the filler: wait (at most quiet_s) for the split to go quiet (split_pieces_total the same in two readings) with a
        conversation split. The split may begin while the conversation is still on its line (store_core.cpp split skips only a
        pinned or running one), so the count since its last turn is not asked: the join over the turn proves the slots existed."""
        end = time.time() + self.quiet_s
        s = stats(self.e)[2]
        while time.time() < end:
            t = stats(self.e)[2]
            quiet = t['split_pieces_total'] == s['split_pieces_total'] and t['conv_split'] >= 1
            s = t
            if quiet:
                break
        print('  stats: %d conversations split, %d quarter slots, %d pieces split in all, level %d' % (
            s['conv_split'], s['quarter_slots'], s['split_pieces_total'], s['split_level']))
        need(s['conv_split'] >= 1 and s['quarter_slots'] > 0, '"%s": the conversation is split before its turn (%d conversations split, '
             '%d quarter slots)' % (name, s['conv_split'], s['quarter_slots']))
        self.s_pre = s

    def before(self, name, key, expect_continuation):
        """Called after the turn: it was a join (joins_total rose), and nothing was dropped from L2."""
        s = stats(self.e)[2]
        need(s['joins_total'] > self.s_pre['joins_total'], '"%s": the return was a join: %d join commands, %d pieces taken back, %d MiB '
             'exchanged' % (name, s['joins_total'] - self.s_pre['joins_total'], s['revives_total'] - self.s_pre['revives_total'],
                           (s['join_bytes_total'] - self.s_pre['join_bytes_total']) >> 20))
        need(s['l2_dropped_total'] == 0, '"%s": no conversation was dropped from L2 (%d): the pool was never short' % (name, s['l2_dropped_total']))
        self.turns += 1
        return self.hist[key]

    def done(self):
        print('  stats: %d compared turns came after a split of their conversation and were joined back' % self.turns)


def run(e, T, n, proof):
    S = 0x5d15000000000000 + (n << 20)
    F = S + 0x80000
    k = [0]
    res, rec = [], {}

    def filler():  # another session's request: it takes the conversation's line. It is as long as the context allows: a take
        # hands out the plain free numbers before any ghost (chunks.h take()), so only a request that needs more numbers than are
        # plain free overwrites the conversation's ghosts, and the conversation's next turn then reads them back from the disk
        k[0] += 1
        f = e.run(F + k[0], T[FILLER_OFF + 100 * k[0]:FILLER_OFF + 100 * k[0] + filler_len(e.max_ctx)], max_new=FILLER_NEW)
        e.release(F + k[0])
        return f

    def turn(name, sid, prompt, cold_check, spilled=None, continuation=False, **kw):
        filler()
        before = proof.hist.get(spilled) if proof and spilled else None
        if proof and spilled:
            proof.pre(name, spilled)
        o = e.run(sid, prompt, max_new=24, n_top=2, **kw)
        show(name, o)
        if o['error']:
            raise NotReached('"%s": the engine answered with an error: %s' % (name, o['error']))
        if proof:
            if spilled:
                proof.before(name, spilled, continuation)
                if continuation:
                    need(o['cached'] == before, '"%s" restarted at the history\'s end: cached %d, history %d' % (name, o['cached'], before))
            if sid == A:
                proof.after_turn(A, o, len(prompt))
        rec[name] = {'ids': o['ids'], 'lp': o['lp'], 'cached': o['cached'], 'prompt': o['prompt']}
        if cold_check:
            c = e.run(S + 0xfff, prompt, max_new=24, n_top=2, keep=False)
            eq = same(name + ' vs cold' + (' (information)' if cold_check == 'info' else ''), o, c)
            if cold_check != 'info':
                res.append(eq)
        return o

    A = S + 1
    t1 = turn('cold %d' % n, A, T[:n], False)
    h = T[:n] + list(t1['ids'])
    p2 = h + T[n + 5000:n + 5300]
    t2 = turn('+300 (CED)', A, p2, 'info', spilled=A, continuation=True)
    p3 = p2 + list(t2['ids']) + T[n + 7000:n + 7040]
    turn('+40 (exact)', A, p3, False, spilled=A, continuation=True)
    turn('regenerate', A, p3, False, spilled=A)
    q = n - 8000
    turn('diverge %d back' % (n - q), A, T[:q] + T[n + 9000:n + 9300], True, spilled=A)
    q = n - 15000 if n > 20000 else n // 2
    turn('fork at %d' % q, A + 1, T[:q] + T[n + 11000:n + 11300], True, spilled=A, base=A)
    e.release(A)
    e.release(A + 1)
    return res, rec


def compare(files):
    x, y = (json.load(open(f)) for f in files)
    ok = 0
    for name in x:
        eq = name in y and x[name] == y[name]
        ok += eq
        print('  %-34s %s' % (name, 'EQUAL' if eq else 'DIFFER: %s' % (
            {k: (x[name][k][:6], y.get(name, {}).get(k, [])[:6]) if isinstance(x[name][k], list) else (x[name][k], y.get(name, {}).get(k))
             for k in x[name] if y.get(name, {}).get(k) != x[name][k]})))
    print('disk_test --compare: %d of %d requests equal' % (ok, len(x)))
    return 0 if ok == len(x) == len(y) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--n', default='20000,64000', help='session lengths')
    ap.add_argument('--out', default='')
    ap.add_argument('--compare', nargs=2, default=None)
    ap.add_argument('--arm', choices=('compare', 'tight'), default='compare')
    ap.add_argument('--log', default='', help="rank 0's log from the engine's start: the premise's proof, needed on the spilling server")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    proof = None
    try:
        if a.arm == 'compare':
            s = stats(e)[2]
            if s['disk_cap_bytes'] > 0:
                if not a.log:
                    raise NotReached('the spilling server needs --log (the premise is proved from rank 0\'s log)')
                need(s['lines'] == 1, 'the engine runs with 1 line, so the filler takes the conversation\'s line (%d)' % s['lines'])
                ns = [int(x) for x in a.n.split(',')]
                take = s['pool_numbers'] - 1  # one number is the guard
                fl = filler_len(e.max_ctx)
                need(len(T) >= FILLER_OFF + 100 * 6 + fl, 'the token file holds the filler (%d of %d)' % (FILLER_OFF + 100 * 6 + fl, len(T)))
                longest = max(ns)
                snaps = (longest - 1) // SNAP_EVERY + 1  # the prefill's, at every --snap-every, and one at the prompt's end
                peak = reservation(longest + 436) + SNAP_NUMBERS * snaps + END_NUMBERS
                need(peak <= take and filler_need(fl, False) <= take,
                     'the pool holds the longest turn (%d numbers: reservation %d + %d bookmarks of %d + end %d) and the filler of %d '
                     'positions (%d) each alone: %d takeable' % (peak, reservation(longest + 436), snaps, SNAP_NUMBERS, END_NUMBERS, fl,
                                                                 filler_need(fl, False), take))
                short = min(ns)
                need(filler_need(fl, True) > take - stored_need(short),
                     'the filler reaches the ghosts of the shortest conversation (%d positions, %d numbers stored): it needs %d at the '
                     'least, %d are plain free beside them' % (short, stored_need(short), filler_need(fl, True), take - stored_need(short)))
                proof = Proof(Log(a.log))
            elif s['kv_split']:
                print('  (a store-only server in a split mode: the SPLIT section; its premise is proved from STATS)')
                proof = SplitProof(e)
            else:
                print('  (a store-only server, --kv-split off: nothing to prove, the requests are recorded)')
        res, rec = [], {}
        for n in (int(x) for x in a.n.split(',')):
            r, c = run(e, T, n, proof)
            res += r
            rec.update({'%d: %s' % (n, k): v for k, v in c.items()})
        if proof:
            proof.done()
    except NotReached as x:
        print('disk_test: the test did not reach the path: %s' % x)
        return 2
    if a.out:
        json.dump(rec, open(a.out, 'w'))
    print('disk_test: %d of %d checks against cold pass; %d requests recorded' % (sum(res), len(res), len(rec)))
    return 0 if all(res) else 1


if __name__ == '__main__':
    sys.exit(main())

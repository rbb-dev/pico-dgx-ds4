#!/usr/bin/env python3
"""A full disk tier (docs/engine.md, Serving): when the file has no free space for an image, the least recently used conversation that
no command uses gives its images up (a conversation only on the disk is dropped whole: "dropped from the disk tier to make room"; one
whose pieces are in the pool loses its images alone). The sequence, through rank 0's socket (serve_test.py's client), on a pool so
small that two conversations do not fit and the smallest disk tier:
  1. Conversations of 60,000 positions, one after the other, each in a session of its own and kept. The imager writes every
     conversation's pieces and bookmarks to the file in the background (each Spark its own quarter); with two lines the third one's
     request takes the least recently used line, and the first conversation's pieces leave the pool as the next requests need numbers
     (store_core.cpp take_nums -> evict_step -> evict_piece, giving up imaged pieces). The server spills nothing at a request's end
     (serve.cpp evict() returns with a disk tier), so no "serve: spill session" line is to be expected; the images accumulate until the
     file is full, and the next image finds no free space (disk_take): the least recently used conversation is dropped whole. The run adds conversations until the log says
     "dropped from the disk tier to make room" (at most --conversations), and proves the file's fill from STATS (disk bytes in use
     against the cap) before it claims the drop.
  2. The log shows conversations "evicted to make room" (the dropped ones' ids) and STATS the file near full.
  3. A turn on a dropped conversation: the engine no longer holds it, so the turn is cold (`cached` 0) and equals the same prompt
     prefilled in a fresh session.
  4. A turn on a survivor, a conversation that was not dropped and no line holds (not one of the last two): its prompt diverges 8,000
     positions back; it comes back from the disk ("back from disk" in the log) and must equal the same prompt prefilled cold (CED: bit
     for bit). Its window bookmarks may have been dropped for want of room in this pool, so it may restart at 0; the read-back and the
     equality are what is proved.
  5. A fork of another survivor with the file still full: its own images need room beside the base's, and the base, whose command
     pins it, must not be the one that gives up its images; the fork equals cold, and the base's next turn comes back from the disk.
With --log the run proves each step from rank 0's log and STATS; a step that did not happen ends the run with exit 2 ("did not reach
the path"), never 0. Exit 0: every step ran and every turn equals cold. Exit 1: it ran and a turn differs.

The arithmetic (the engine's constants: 8,192 entries a number, a number 2,916,352 B, a window bookmark 2 numbers, an end bookmark 3;
a snapshot every --snap-every 4096 positions, thinned by serve.cpp keep_snap; on the disk tier every image is this Spark's quarter
with its trailer, store_geom.h: a list piece 786,432 B (0.75 MiB), a window bookmark 786,432 B, the end bookmark 1,572,864 B):
  --pool-tokens 250000 = 77 numbers (STATS says so), 214 MiB, the store's budget between requests 0.
  one conversation of 60,000 positions (60,024 with its response): lists 3 x 4 + 8 = 20 numbers (reservation 20); the cold prefill's
     bookmarks at 4,096 .. 57,344 = 14 and one at its prompt's end = 15 -> 30 numbers (a recorded run: several are refused for want of room,
     "no room for a bookmark of session N at 40960 / 45056 / 49152"); end bookmark 3: 20 + 30 + 3 = 53 numbers at the peak, within 77.
  what a conversation leaves on a rank's file is between its 20 lists (every bookmark refused) and its whole record (20 lists, 12 kept
     bookmarks, the end): 20 x 0.75 = 15.0 MiB at the least, 15.0 + 9.0 + 1.5 = 25.5 MiB whole (measured: 25.5 MiB a rank).
     --disk-gib 1 = 1,024 MiB = 68.3 conversations at 15.0 MiB, 40.2 at 25.5 MiB: the default of 72 conversations passes the file in
     every case; the run stops at the first drop (about the 41st).
Engine settings (engine-test.sh takes them as one string):
  MAXCTX=100000 engine-test.sh BIN "--slots 2 --big-slots 0 --pool-tokens 250000 --disk-gib 1 --snap-every 4096 --disk-tag g5full" \\
      disk_full_test.py --log ~/dsgb10/logs/engine-disk_full_test.log

  python3 engine/server/tests/disk_full_test.py --socket S --tokens T.npy --log engine.log [--conversations 72]
  --arm flush: the victim that only loses its images (a pool that keeps every conversation, --kv-split off); its premise, checks and
  settings are run_flush's.
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_proof import END_NUMBERS, SNAP_NUMBERS, Log, NotReached, back_re, need, reservation, snaps_kept, spill_re, stored_lists  # noqa: E402
from serve_test import Engine, load_npy_i32, same, show  # noqa: E402
from stats_test import stats  # noqa: E402

S0 = 0x6469736b66756c00  # 'diskful'
N = 60000
EVERY = 4096
# the images on a rank's file (model/store_geom.h): every image is this Spark's quarter and its trailer, 12 grains of 64 KiB
DISK_PIECE = 786432       # a list piece (kQuarterDiskBytes)
DISK_SNAP = 786432        # a window bookmark (kBookmarkImageBytes)
DISK_END = 2 * 786432     # the end bookmark (kEndImageBytes)


def sid(k):
    return S0 + k


def offset(k):
    return (k * 17000) % 120000  # the token file holds 270,000: a window of 60,000 from here and 400 more past 150,000 are inside it


def turn(e, name, session, prompt, **kw):
    o = e.run(session, prompt, max_new=24, n_top=2, **kw)
    show(name, o)
    if o['error']:
        raise NotReached('%s: the engine answered with an error: %s' % (name, o['error']))
    return o


def run(a):
    T = [int(x) for x in load_npy_i32(a.tokens)]
    assert len(T) >= 200000, 'the token file is too short'
    e = Engine(a.socket)
    log = Log(a.log)
    print('engine: %s, context %d' % (e.name, e.max_ctx))

    s = stats(e)[2]
    total = s['pool_numbers']
    need(s['lines'] == 2, 'the engine runs with 2 lines (%d)' % s['lines'])
    need(0 < s['disk_cap_bytes'] <= 2**30, 'the disk tier is %.2f GiB (at most 1)' % (s['disk_cap_bytes'] / 2**30))
    need(total * s['number_bytes'] < 256 * 2**20, 'the pool is %d numbers = %.0f MiB, under 256 MiB: the store keeps nothing between requests'
         % (total, total * s['number_bytes'] / 2**20))
    peak = reservation(N + 24) + SNAP_NUMBERS * ((N - 1) // EVERY + 1) + END_NUMBERS
    need(peak <= total, 'a conversation of %d positions needs %d numbers at its peak, within the pool of %d' % (N, peak, total))
    kept = snaps_kept(N + 24, EVERY, N)
    per = stored_lists(N + 24) * DISK_PIECE + len(kept) * DISK_SNAP + DISK_END
    least = stored_lists(N + 24) * DISK_PIECE
    need(least * a.conversations > s['disk_cap_bytes'],
         'a conversation leaves %d list images on a rank\'s file (%.2f MiB each), and with its whole record %d bookmarks and the end: %.1f to %.1f MiB: '
         '%d of them pass the file (%.0f MiB) even at the least' % (
             stored_lists(N + 24), DISK_PIECE / 2**20, len(kept), least / 2**20, per / 2**20, a.conversations, s['disk_cap_bytes'] / 2**20))

    print('1. conversations of %d positions, until the log says one was dropped for room (at most %d)' % (N, a.conversations))
    prompts = {}
    hist = {}
    peak = 0
    made = 0
    for k in range(1, a.conversations + 1):
        prompts[k] = T[offset(k):offset(k) + N]
        o = turn(e, 'C%d cold' % k, sid(k), prompts[k])
        hist[k] = list(prompts[k]) + list(o['ids'])
        made = k
        s = stats(e)[2]
        peak = max(peak, s['disk_used_bytes'])
        print('  disk: %.0f of %.0f MiB in use' % (s['disk_used_bytes'] / 2**20, s['disk_cap_bytes'] / 2**20))
        if re.search(r'state: session \d+ dropped from the disk tier to make room', log.text()):
            break

    print('2. the file filled: conversations were dropped for room')
    need(peak * 10 >= s['disk_cap_bytes'] * 9, 'the file held %.0f MiB of its %.0f MiB at the most: the next image found no free space' % (
        peak / 2**20, s['disk_cap_bytes'] / 2**20))
    need(bool(re.search(r'state: session \d+ dropped from the disk tier to make room', log.text())),
         'the log says "dropped from the disk tier to make room" (after %d conversations)' % made)
    # the server names the dropped conversation when it next reads the store's evicted list (a request's start or its idle pass),
    # a moment after the store's own line: wait for it
    log.wait_for(r'serve: session [0-9a-f]{16} evicted to make room', 'the server naming the dropped conversation', seconds=120)
    dropped = [int(x, 16) for x in re.findall(r'serve: session ([0-9a-f]{16}) evicted to make room', log.text())]
    dropped = [d for d in dict.fromkeys(dropped) if S0 < d <= S0 + made]
    need(len(dropped) >= 1, '%d conversation(s) dropped: %s' % (len(dropped), ', '.join('C%d' % (d - S0) for d in dropped)))
    survivors = [sid(k) for k in range(1, made - 1) if sid(k) not in dropped]  # the last two hold the lines
    need(len(survivors) >= 2, '%d survivors no line holds: %s' % (len(survivors), ', '.join('C%d' % (d - S0) for d in survivors)))

    print('3. a turn on a dropped conversation: cold')
    kd = dropped[0] - S0
    p = hist[kd] + T[150000:150300]
    d1 = turn(e, 'C%d (dropped) +300' % kd, sid(kd), p)
    need(d1['cached'] == 0, 'the dropped conversation C%d starts cold (cached %d)' % (kd, d1['cached']))
    c1 = turn(e, 'same prompt cold', sid(200), p, keep=False)
    ok = [same('dropped conversation vs cold', d1, c1)]

    def on_disk():  # the survivors not dropped since (each request of a full file drops the least recently used), oldest first
        gone = set(int(x, 16) for x in re.findall(r'serve: session ([0-9a-f]{16}) evicted to make room', log.text()))
        return [d for d in survivors if d not in gone]

    print('4. a turn on a survivor: back from the disk')
    alive = on_disk()
    need(len(alive) >= 2, '%d survivors still on the disk after step 3: %s' % (len(alive), ', '.join('C%d' % (d - S0) for d in alive)))
    ks = alive[-1] - S0  # the most recently used: the requests before its turn take the least recently used first
    mark = log.mark()
    q = N - 8000
    p = prompts[ks][:q] + T[150500:150800]
    s1 = turn(e, 'C%d (survivor) diverge %d back' % (ks, N - q), sid(ks), p)
    b = log.wait_for(back_re(sid(ks)), 'the read-back of the survivor C%d' % ks, since=mark)
    need(not re.search(r'state: session \d+: ERROR', log.text(mark)), 'every piece read back matched its checksum')
    print('  it restarted at %d' % s1['cached'])
    c2 = turn(e, 'same prompt cold', sid(201), p, keep=False)
    ok.append(same('survivor vs cold', s1, c2))

    print('5. a fork of another survivor with the file still full')
    alive = [d for d in on_disk() if d != sid(ks)]
    need(len(alive) >= 1, '%d other survivor(s) still on the disk for the fork' % len(alive))
    kb = alive[-1] - S0
    mark = log.mark()
    s = stats(e)[2]
    need(s['disk_used_bytes'] * 10 >= s['disk_cap_bytes'] * 7, 'the file is still near full: %.0f of %.0f MiB' % (s['disk_used_bytes'] / 2**20, s['disk_cap_bytes'] / 2**20))
    q = 32768
    p = prompts[kb][:q] + T[151000:151400]
    f1 = turn(e, 'fork of C%d at %d' % (kb, q), sid(300), p, base=sid(kb))
    log.wait_for(back_re(sid(kb)), 'the read-back of the base C%d' % kb, since=mark)
    c3 = turn(e, 'same prompt cold', sid(202), p, keep=False)
    ok.append(same('fork vs cold', f1, c3))
    mark = log.mark()
    b2 = turn(e, "C%d's next turn" % kb, sid(kb), prompts[kb][:N - 8000] + T[151500:151800])
    log.wait_for(back_re(sid(kb)), "the read-back of the base for its own next turn", since=mark)
    c4 = turn(e, 'same prompt cold', sid(203), prompts[kb][:N - 8000] + T[151500:151800], keep=False)
    ok.append(same("the base's next turn vs cold", b2, c4))
    for k in list(range(1, made + 1)) + [300, 200, 201, 202, 203]:
        e.release(sid(k))
    return 0 if all(ok) else 1


def settle(e, seconds=60):
    """STATS once the imager has nothing queued and the images counter stopped moving (it works whenever nothing is in flight:
    serve.cpp imager_tick), at most `seconds`."""
    end = time.time() + seconds
    s = stats(e)[2]
    while time.time() < end:
        time.sleep(1)
        t = stats(e)[2]
        if t['image_pending'] == 0 and t['spill_bytes_total'] == s['spill_bytes_total']:
            return t
        s = t
    return s


def run_flush(a):
    """ARM flush: the disk victim that keeps its pieces (`disk-victim-any`, STORE-DESIGN 5.13 item 11), on today's engine.
    A pool that KEEPS every conversation (nothing is evicted from it) and the smallest disk tier. Each conversation is made and left
    idle; the imager writes its pieces and bookmarks to the file in the background, each Spark its own quarter (server/main.cpp
    mo.imager: on whenever --disk-gib > 0; --ssd-flush-s does nothing under it: serve.cpp sends kStFlush only without the imager).
    When the file is full, the next image's room comes from the least recently used conversation that no command uses
    (store_core.cpp disk_take; never the conversation being imaged nor one a request runs on: pool_rules.h disk_victim_ok); one whose
    pieces are all in the pool only loses its images (drop_images), it is dropped whole only when a piece of it is only on the disk
    (pool_rules.h disk_victim_frees: out && off its line).
    The start must say --kv-split off: under tiered or max the imager also marks an idle conversation (state.cu make_store
    g.mark = imager && kv_split), its clean pieces become ghosts and its entries say "on the SSD" (store_core.cpp mark_conv), so every
    idle conversation is `out` and a victim is freed whole: that is the full arm's path, not this one.
    PREMISE (exit 2 when it does not hold, from STATS): STATS kv_split 0; the pool holds every conversation the file needs to overflow
    by one whole conversation (computed: lists, kept bookmarks and end in numbers, x the conversations, + the start's 192 + one
    prefill's peak); after every conversation no conversation is on the disk (the pool evicted nothing); the images written since the
    start exceed the file by at least one conversation's whole record (the space was given back by victims: nothing else drops an
    image here, no turn returns, nothing is released).
    PASS (each a FAIL line when it does not hold): (1) no conversation was dropped whole: no "dropped from the disk tier" line and every
    conversation made is still held; (2) the newest conversation's next turn reuses its whole history (`cached` = its history less
    one at the least) and reads nothing from the disk; (3) the oldest conversation, the first victim (the least recently used), still
    has its pieces in the pool: a turn that diverges inside its prompt restarts above 0, reads nothing from the disk (STATS
    restores_total unchanged) and equals the same prompt prefilled cold (its history below the cut is prompt only: bit for bit).
    Settings (engine-test.sh takes them as one string; --prefill-rows-max 0: the prefill's second row set would hold 23 groups of the
    pool while it is free, the arithmetic leaves it out; --pool-tokens 10,000,000 = 3,052 numbers):
      MAXCTX=100000 engine-test.sh BIN "--slots 2 --big-slots 0 --pool-tokens 10000000 --disk-gib 1 --snap-every 4096 --kv-split off \\
          --prefill-rows-max 0 --disk-tag g5flush" disk_full_test.py --arm flush --log ~/dsgb10/logs/engine-disk_full_test.log"""
    T = [int(x) for x in load_npy_i32(a.tokens)]
    assert len(T) >= 200000, 'the token file is too short'
    e = Engine(a.socket)
    log = Log(a.log)
    s0 = stats(e)[2]
    cap = s0['disk_cap_bytes']
    need(0 < cap <= 2**30, 'the disk tier is %.2f GiB (at most 1)' % (cap / 2**30))
    need(s0['kv_split'] == 0, 'the start runs --kv-split off (STATS kv_split %d): with a split mode every idle conversation is marked, '
         'its entries are on the SSD and a victim is dropped whole (the full arm)' % s0['kv_split'])
    kept = snaps_kept(N + 24, EVERY, N)
    per_num = stored_lists(N + 24) + SNAP_NUMBERS * len(kept) + END_NUMBERS
    per_disk = stored_lists(N + 24) * DISK_PIECE + len(kept) * DISK_SNAP + DISK_END
    peak = reservation(N + 24) + SNAP_NUMBERS * ((N - 1) // EVERY + 1) + END_NUMBERS
    convs = cap // per_disk + 3  # the file holds cap // per_disk whole records; one more passes it, one more passes it by a whole record
    want = convs * per_num + (peak - per_num) + 192
    need(want <= s0['pool_numbers'], 'the pool keeps %d conversations (%d numbers each stored, %d at a prefill\'s peak, 192 the start\'s): '
         '%d numbers wanted, %d in the pool' % (convs, per_num, peak, want, s0['pool_numbers']))
    need(a.conversations >= convs, '--conversations %d reaches the %d the file needs' % (a.conversations, convs))
    print('flush arm: a conversation leaves %.1f MiB of images on a rank\'s file of %.0f MiB; %d conversations overflow it by one' % (
        per_disk / 2**20, cap / 2**20, convs))
    prompts, hist = {}, {}
    made = 0
    s = s0
    for k in range(1, a.conversations + 1):
        prompts[k] = T[offset(k):offset(k) + N]
        o = turn(e, 'C%d cold' % k, sid(k), prompts[k])
        hist[k] = list(prompts[k]) + list(o['ids'])
        made = k
        s = settle(e)
        written = s['spill_bytes_total'] - s0['spill_bytes_total']
        print('  disk: %.0f of %.0f MiB in use, %.1f MiB written since the start; %d on the disk, %d in memory, %d on lines; %d image jobs queued' % (
            s['disk_used_bytes'] / 2**20, cap / 2**20, written / 2**20, s['conv_on_disk'], s['conv_in_memory'], s['conv_on_lines'], s['image_pending']))
        need(s['conv_on_disk'] == 0, 'after C%d no conversation is on the disk: the pool evicted nothing (%d on the disk)' % (k, s['conv_on_disk']))
        if written >= cap + per_disk:
            break
    written = s['spill_bytes_total'] - s0['spill_bytes_total']
    need(written >= cap + per_disk, 'the images written since the start (%.1f MiB) pass the file (%.0f MiB) by a whole conversation (%.1f MiB) '
         'after %d conversations: victims gave their images up' % (written / 2**20, cap / 2**20, per_disk / 2**20, made))
    need(made >= 3, 'at least 3 conversations were made (%d)' % made)
    ok = []

    def judge(cond, what):
        ok.append(bool(cond))
        print('  %s: %s' % ('ok' if cond else 'FAIL', what))

    held = s['conv_in_memory'] + s['conv_on_lines'] + s['conv_on_disk']
    judge(not re.search(r'dropped from the disk tier', log.text()) and held >= made,
          'no conversation was dropped whole: no "dropped from the disk tier" line, %d conversations held of %d made' % (held, made))
    last = made
    r0 = stats(e)[2]['restores_total']
    o1 = turn(e, "C%d's next turn (the newest)" % last, sid(last), hist[last] + T[150000:150040])
    r1 = stats(e)[2]['restores_total']
    judge(o1['cached'] >= len(hist[last]) - 1 and r1 == r0,
          'the newest conversation reused its history: cached %d of %d, %d read-backs' % (o1['cached'], len(hist[last]), r1 - r0))
    q = N - 8000
    p = prompts[1][:q] + T[150100:150400]
    o2 = turn(e, "C1's turn diverging %d back (the oldest: its images were given up)" % (N - q), sid(1), p)
    r2 = stats(e)[2]['restores_total']
    below = [b for b in kept if b <= q]
    judge(0 < o2['cached'] <= q and r2 == r1,
          'the oldest conversation kept its pieces in the pool: restarted at %d (its latest kept bookmark under %d: %s), %d read-backs' % (
              o2['cached'], q, below[-1] if below else 'none', r2 - r1))
    c = turn(e, 'same prompt cold', sid(200), p, keep=False)
    ok.append(same("the oldest's turn vs cold", o2, c))
    for k in list(range(1, made + 1)) + [200]:
        e.release(sid(k))
    return 0 if all(ok) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--log', required=True, help="rank 0's log from the engine's start (engine-test.sh keeps it)")
    ap.add_argument('--conversations', type=int, default=72)
    ap.add_argument('--arm', choices=['full', 'flush'], default='full')
    a = ap.parse_args()
    try:
        rc = run_flush(a) if a.arm == 'flush' else run(a)
    except NotReached as x:
        print('disk_full_test: the test did not reach the path: %s' % x)
        return 2
    print('disk_full_test: %s' % ('passed' if rc == 0 else 'FAILED'))
    return rc


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""The Engram row cache handed over from the chunk pool (model/tenant.cu), from outside, on the four Sparks. The engine is started
by the caller (rank 0's socket, dsfront stopped); the host tests (lend_test, engram_block_test) cover the rules. Every check
prints ok / FAIL; the exit status is 0 only when all hold. MemAvailable is read over ssh from /proc/meminfo on each Spark: an
instrument independent of the engine's own counters.

  null     the null control: MemAvailable on every Spark every --interval s for --rounds rounds, the engine idle; prints the
           spread (max - min) per Spark, the proof's tolerance is max(spread, 256 MiB) (the engine takes --lend-null-mib)
             engram_lend_test.py null --hosts user@rank0-host ... [--rounds 12] [--interval 10]
  flat     MemAvailable is flat from ready on while requests run (a fall by the cache's ordinary part during the first
           requests fails it): the fall over --seconds against the start, per Spark
             engram_lend_test.py flat --socket S --tokens T.npy --hosts ... [--seconds 600] [--tol-mib 256]
  resize   CONFIG engram_mib through --sizes in turn; each change must land (STATS engram_cache_bytes, engram_groups, no pending
           change, ok total up, failed total unchanged) with MemAvailable on every Spark moved by what the change's arithmetic
           says, within the tolerance: the groups that left or came back to the pool (--group-mib each) minus the change in the
           block's bytes (the slots above the display reservation, --display-mib, and the index); whole groups move, so the
           cache's own change is not what MemAvailable shows. The time it took, and the STATS the engine reports (rank 0's log
           carries the proof's lines: check-log)
             engram_lend_test.py resize --socket S --hosts ... --sizes 2048,6912,4096 [--tol-mib 256] [--group-mib 178] [--display-mib 2032]
  load     the same sizes while --sessions requests decode; the longest gap between a session's tokens in each change's window,
           against the longest gap of a window of the same length with no change (the control), and the first request's TTFT
           after each change; not above the control's longest gap (+ --gap-slack-ms)
           The control window is as long as the longest change window (--window, 300 s), so both windows look for a maximum over
           the same time
             engram_lend_test.py load --socket S --tokens T.npy --sizes 4096,2048,6912,4096 --sessions 8 [--window 300]
  identity replies equal whatever the cache's size: the probe (bit_probe.py) at the starting size, at 4 MiB (the working set
           overflows it: STATS evictions must rise), grown back to the start size, shrunk to 4 MiB again; every pair must be
           bit-equal. With --break the engine was started from a build with -DDSGB10_TEST_FAULTS=ON and DSGB10_ENGRAM_BREAK=
           <layer>:<row> naming a row the prompts read (the log shows "test break"): the control, which must DIFFER (exit 1 from
           the compare) so that the probe is known to see a flipped row
             engram_lend_test.py identity --socket S --tokens T.npy [--small-mib 4] [--n 8] [--len 2048] [--new 200] [--out-dir D]
  check-log  rank logs: every rank made the cache at the start (its line), rank 0's lend lines, no "failed" unless --expect-fail,
           the four ranks' store-check digests (DSGB10_STORE_CHECK=1) equal line by line
             engram_lend_test.py check-log --logs rank0.log rank1.log rank2.log rank3.log [--expect-fail]
  fault    after a change was made to fail by DSGB10_LEND_FAIL=rank:R,step:B|C,skip:1 or rank:R,step:back (a
           -DDSGB10_TEST_FAULTS=ON build, set in the engine's environment; skip:1 leaves the start's hand-over alone, the first
           CONFIG fails): CONFIG to --mib, then the engine's refusal is waited for (failed total +1; the change itself stays pending for the
           engine's back-off, 300 s, and is not waited for) and the cache must stay at its old size (B, C); for back the grow
           lands, the CONFIG back to the starting size is the shrink whose give-back fails, the groups owed and then returned
           within --settle s; the engine serving (a request is answered), and a probe equal to the one before (--before A.json
           from bit_probe.py)
             engram_lend_test.py fault --socket S --tokens T.npy --mib 6912 --step B|C|back [--before A.json] [--settle 30]
  timing   decode and prefill at each size for the timing arm: --sizes 4096,2032,6912; one decode arm (1 and 3 streams) and one
           128K prefill per size, rates printed; compare with the S1 build's record of the same arm (the 4-5 % floor)
             engram_lend_test.py timing --socket S --tokens T.npy --sizes 4096,2032,6912
  move     (D417, mgllm/ds41/design/d417-relocate/DESIGN.md section 6.2, starts 1 and 2: P0 and G1 and, with --null, G1-null.)
           A change lands while sessions decode and the numbers it needs are in use: the pool moves them. PROVES, with --save REF.json,
           the reference: sessions A1..A8 (4,096-token prompts, 1,500 tokens, raw log-probability bits), B1 (an 8,192-token prompt, 64
           tokens) stored, one-token sessions until B1 has left its line, B1's next turn (its history + 256 tokens, 64 new: ids, bits,
           `cached`), and C1..C4 (600 tokens); the longest token gap of the window with no change. With --ref REF.json, G1: the same
           under new session ids with CONFIG engram 2032 -> 4096 at 10 s, -> 2032 at 25 s, -> 4096 at 35 s of the decoders' run:
           each landing is timed inside the run (STATS asked every 0.25 s) and is within 1.5 s of its CONFIG (+0.5 s resolution); B1 is a
           conversation left on an idle line (no one-token sessions); the first grow's move line has K > 0 (a running request's numbers),
           L - K > 0 (an idle line's) and B > 0 (else the run is void: exit 2; S is reported); every rank prints `move check: N numbers,
           0 differ` once for each moving take (the same count on four ranks, equal to rank 0's move lines); every row releases what it kept; the four ranks' store-check digests equal; every A's bits
           equal the reference's; B1's next turn equal in ids, bits and `cached`; the longest token gap in a change's window at most the
           reference window's + 400 ms. With --null (start 2, DSGB10_MOVE_FAULT=rank:2,first:img, check stop off): the first grow must
           show `D differ` > 0 on rank 2 and 0 on the others and at least one A's bits different from the reference's (a pass that
           differs nowhere means the sums or the replies cannot see a skipped copy: the row is void). Settings (start 1): the fault
           build, served settings + DSGB10_ALLOC_TOP=1 DSGB10_MOVE_CHECK=1 DSGB10_STORE_CHECK=1 DSGB10_LOAN_GATE=1 (no loan).
             engram_lend_test.py move --socket S --tokens T.npy --logs rank0.log rank1.log rank2.log rank3.log (--save REF.json | --ref REF.json) [--null]
  window   (W1, start 1) C1..C4 decode, then a 1,048,600-token request is submitted: "window: factor 32 open" in the log within 3 s of
           it and before any C ends, no "waits for the window" line, the window's move line has K > 0 (void otherwise) and L > 0, `0 differ`
           on every rank, the four digests equal; the long request is cancelled (CANCEL, 0x03); the C's bits equal the reference's (--ref REF.json from `move --save`)
             engram_lend_test.py window --socket S --tokens T.npy --logs rank0.log rank1.log rank2.log rank3.log --ref REF.json
  landing  (G2 and F1, read from rank 0's journal) after a take the test did not make: CONFIG engram to --mib (when the pool is full: STATS
           pool_free under --free-under and conversations on lines at least --lines), the pass line of the design's F1: the take landed in
           1.5 s, its move line has N > 0, L > 0 and E > 0 (else it was not a full landing: exit 2), room + copy + cut at most --budget-ms (400),
           a `0 differ` line from each of the four ranks, the digests equal, no "take waited for an image" line, at most 5 "paused for a tenant's change" lines since the CONFIG, STATS
           change_wait_ms 0 and lend_busy_total unchanged after it; with --fillers N (fill_pool.py's count) the first and the last filler answer their
           next turn. One connection: it is for G2, not for F1 (dsfront holds the engine's connection there)
             engram_lend_test.py landing --socket S --tokens T.npy --logs rank0.log rank1.log rank2.log rank3.log --mib 4096 [--free-under 900] [--lines 8]
                 [--budget-ms 400] [--fillers N] [--fill-len 60000]
"""
import argparse
import json
import os
import re
import select
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import CANCEL, DONE, PROGRESS, TOKENS, Engine, load_npy_i32  # noqa: E402

CONFIG, STATS_REQ, STATS = 0x06, 0x05, 0x85
# STATS field indexes of the Engram fields (common/frontend_protocol.h, after `ranks`)
F = dict(cache_bytes=35, groups=36, pending_mib=37, lookups=38, hits=39, ok=40, failed=41, owed=42, huge=43, evictions=44)
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


CHANGE_WINDOW = 300  # the longest a change may take to land (wait_landed, load's windows), and the control window's length
REFUSAL_WINDOW = 60  # the longest the engine may take to refuse a change made to fail (wait_refused)
ASKED = [None]  # the size the last CONFIG asked for


def mib_asked(cache_bytes):
    """the MiB a cache of this many bytes was asked for: the cache is whole slots of one row (264 bytes), the slots a size of M
    MiB holds are floor(M MiB / 264), so its bytes are up to 263 under M MiB and a shift by 20 reads M - 1"""
    return int(round(cache_bytes / 1048576.0))


def config_mib(e, mib):
    ASKED[0] = mib
    e.send(CONFIG, struct.pack('<II', 3, 10) + struct.pack('<10q', *([-1] * 9 + [mib])))


def stats(e):
    time.sleep(0.6)  # the engine publishes at most twice a second; a CONFIG makes the next one current
    e.send(STATS_REQ, struct.pack('<II', 0, 0))
    while True:
        t, p = e.frame()
        if t == STATS:
            version, n = struct.unpack('<II', p[:8])
            v = struct.unpack('<%dQ' % n, p[8:8 + 8 * n])
            if n <= F['evictions']:
                raise SystemExit('the engine reports %d STATS fields: it has no Engram hand-over' % n)
            return {k: v[i] for k, i in F.items()}


def meminfo(hosts):
    """MemAvailable in MiB on each host (ssh; one number per host)"""
    out = []
    for h in hosts:
        # 'local': this box's own /proc/meminfo (rank 0's Spark cannot ssh to itself)
        r = subprocess.run(['awk', '/MemAvailable/ {print $2}', '/proc/meminfo'] if h == 'local' else
                           ['ssh', '-o', 'BatchMode=yes', h, "awk '/MemAvailable/ {print $2}' /proc/meminfo"], capture_output=True, text=True, timeout=30)
        out.append(int(r.stdout.split()[0]) / 1024.0)
    return out


def landed(s, before):
    """a change finished (ok or failed total moved), or the size asked for is the size already (the engine counts no change
    for it), and none is pending; the cache's bytes are whole slots, within 1 MiB of the MiB asked"""
    same = ASKED[0] is not None and abs(s['cache_bytes'] / 1048576.0 - ASKED[0]) <= 1.0
    return s['pending_mib'] == 0 and (s['ok'] + s['failed'] > before['ok'] + before['failed'] or same)


def wait_landed(e, before, timeout=CHANGE_WINDOW):
    """until landed(); returns (seconds, STATS)"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = stats(e)
        if landed(s, before):
            return time.time() - t0, s
    raise SystemExit('the change did not land in %d s' % timeout)


def wait_refused(e, before, timeout=REFUSAL_WINDOW):
    """after a change made to fail: until the failed total moved (the engine answered the change with its refusal); returns
    (seconds, STATS). The change stays pending afterwards: the engine does not try the same size again until its back-off has
    passed (300 s) or the setting changes, so no landing is waited for"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = stats(e)
        if s['failed'] > before['failed']:
            return time.time() - t0, s
    raise SystemExit('the engine did not refuse the change in %d s' % timeout)


def prompt_of(T, i, n):
    return T[i * n:(i + 1) * n]


def cmd_null(a):
    rounds = []
    for r in range(a.rounds):
        rounds.append(meminfo(a.hosts))
        if r + 1 < a.rounds:
            time.sleep(a.interval)
    for i, h in enumerate(a.hosts):
        col = [x[i] for x in rounds]
        print('%s: MemAvailable %.0f .. %.0f MiB, spread %.1f MiB' % (h, min(col), max(col), max(col) - min(col)))
    spread = max(max(x[i] for x in rounds) - min(x[i] for x in rounds) for i in range(len(a.hosts)))
    print('tolerance = max(spread %.1f, 256) = %.1f MiB' % (spread, max(spread, 256)))
    return 0


def cmd_flat(a):
    T = list(load_npy_i32(a.tokens))
    e = Engine(a.socket)
    base = meminfo(a.hosts)
    t0 = time.time()
    worst = [0.0] * len(a.hosts)
    i = 0
    while time.time() - t0 < a.seconds:
        o = e.run(0x666c6174 + i, prompt_of(T, i % 48, 8192), max_new=64, keep=False)  # 48 distinct prompts: the cache keeps growing
        check(not o['error'], 'request %d answered' % i) if o['error'] else None
        now = meminfo(a.hosts)
        for k in range(len(a.hosts)):
            worst[k] = max(worst[k], base[k] - now[k])
        i += 1
    for k, h in enumerate(a.hosts):
        check(worst[k] <= a.tol_mib, '%s: MemAvailable fell by at most %.0f MiB over %d requests (tolerance %.0f)' % (h, worst[k], i, a.tol_mib))
    return 0


def block_mib(cache_bytes, display_mib):
    """the block's MiB for a cache of `cache_bytes`: the slots above the display reservation and the index (keys, reference
    bits, a table of the power of two at least twice the slots, 4 bytes an entry)"""
    slots = cache_bytes // 264
    if not slots:
        return 0.0
    table = 1
    while table < slots * 2:
        table <<= 1
    return max(0.0, cache_bytes / 1048576.0 - display_mib) + (slots * 9 + table * 4) / 1048576.0


def cmd_resize(a):
    e = Engine(a.socket)
    s = stats(e)
    print('at start: %s' % s)
    for mib in [int(x) for x in a.sizes.split(',')]:
        before_mem = meminfo(a.hosts)
        config_mib(e, mib)
        sec, s2 = wait_landed(e, s)
        after_mem = meminfo(a.hosts)
        got = s2['cache_bytes'] / 1048576.0
        print('-> %d MiB landed in %.1f s: cache %.0f MiB, %d groups, huge pages %d %%, ok %d failed %d owed %d' %
              (mib, sec, got, s2['groups'], s2['huge'], s2['ok'], s2['failed'], s2['owed']))
        check(s2['failed'] == s['failed'], '%d MiB: no change failed' % mib)
        check(abs(got - mib) <= 1.0 or got < mib, '%d MiB: the cache is %.0f MiB (a size the pool cannot lend is cut, never past the setting)' % (mib, got))
        # whole groups move: the groups that changed hands, less the change in the block's bytes
        want = (s2['groups'] - s['groups']) * a.group_mib - (block_mib(s2['cache_bytes'], a.display_mib) - block_mib(s['cache_bytes'], a.display_mib))
        for k, h in enumerate(a.hosts):
            d = after_mem[k] - before_mem[k]
            check(abs(d - want) <= a.tol_mib, '%s: MemAvailable moved by %+.0f MiB, the arithmetic says %+.0f (%+d groups of %.0f MiB less the block) (within %.0f)' %
                  (h, d, want, s2['groups'] - s['groups'], a.group_mib, a.tol_mib))
        check(s2['owed'] == 0, '%d MiB: no groups owed after it' % mib)
        s = s2
    return 0


def cmd_load(a):
    """One connection carries the sessions, STATS and the first-token probe, so every frame goes through one handler: the
    sessions' token gaps are recorded whatever else is read (a STATS that dropped them would stretch the gaps it hid), and a
    frame is read only when the socket has one (select), never cut by a timeout. The control window polls STATS the same way
    the change windows do."""
    T = list(load_npy_i32(a.tokens))
    e = Engine(a.socket)
    s = stats(e)
    rids = [e.submit(0x6c6f6100 + k, prompt_of(T, k, 4096), max_new=100000, keep=False, stop=())[0] for k in range(a.sessions)]
    last = {r: None for r in rids}
    gaps = []  # (time, gap) of every session's token arrivals
    marks = []  # (label, t_start, t_end)
    pr = {'rid': None, 't0': 0.0, 'first': None, 'done': False, 'done_at': None}
    got = {}
    post = {r: 0 for r in rids}  # each session's token arrivals since the probe's DONE

    def handle(t, p):
        now = time.time()
        if t == TOKENS:
            r = struct.unpack('<Q', p[:8])[0]
            if r in last:
                if last[r] is not None:
                    gaps.append((now, now - last[r]))
                last[r] = now
                if pr['done_at'] is not None:
                    post[r] += 1
            elif r == pr['rid'] and pr['first'] is None:
                pr['first'] = now - pr['t0']
        elif t == DONE:
            if struct.unpack('<Q', p[:8])[0] == pr['rid']:
                pr['done'] = True
                pr['done_at'] = now
        elif t == STATS:
            n = struct.unpack('<II', p[:8])[1]
            v = struct.unpack('<%dQ' % n, p[8:8 + 8 * n])
            got['s'] = {k: v[i] for k, i in F.items()}

    def pump(until, stop=lambda: False):
        while time.time() < until and not stop():
            if select.select([e.s], [], [], max(0.0, min(0.2, until - time.time())))[0]:
                handle(*e.frame())

    def stats_live():
        got.pop('s', None)
        e.send(STATS_REQ, struct.pack('<II', 0, 0))
        pump(time.time() + 10, lambda: 's' in got)
        return got.get('s')

    def window(seconds):  # the sessions decode, STATS asked once a second (as while a change lands)
        end = time.time() + seconds
        while time.time() < end:
            pump(min(end, time.time() + 1.0))
            stats_live()

    def probe_then_settle(tag):
        """The first-token probe (a 2,048-token prompt: the interleaver stops the decoders while it prefills), then until every
        session has had two token arrivals after the probe's DONE: the probe's silence ends before the next window starts, so no
        window holds a gap that is the probe's. Returns the probe's time to its first token."""
        pr.update(rid=None, t0=time.time(), first=None, done=False, done_at=None)
        for r in post:
            post[r] = 0
        pr['rid'] = e.submit(tag, prompt_of(T, 9, 2048), max_new=1, keep=False)[0]
        pump(time.time() + 120, lambda: pr['done'])
        pump(time.time() + 120, lambda: all(v >= 2 for v in post.values()))
        pr['done_at'] = None
        return pr['first']

    window(20)  # the sessions settle
    pump(time.time() + 2)
    probes = [probe_then_settle(0x70726f00)]  # the control window's probe: the same one every change window is preceded by
    t = time.time()
    window(a.window)
    marks.append(('control (no change)', t, time.time()))
    for mib in [int(x) for x in a.sizes.split(',')]:
        config_mib(e, mib)
        t = time.time()
        done = None
        while time.time() < t + CHANGE_WINDOW and done is None:
            pump(time.time() + 1.0)
            s2 = stats_live()
            if s2 and landed(s2, s):
                done = s2
        marks.append(('-> %d MiB' % mib, t, time.time()))
        check(done is not None, '%d MiB landed while %d sessions decode' % (mib, a.sessions))
        if done:
            s = done
        probes.append(probe_then_settle(0x70726f00 + mib))
    ctrl = max((g for ts, g in gaps if marks[0][1] <= ts <= marks[0][2]), default=0)
    print('control window %.0f s: longest gap between a session\'s tokens %.0f ms' % (a.window, ctrl * 1000))
    for k, (label, t0, t1) in enumerate(marks[1:]):
        g = max((g for ts, g in gaps if t0 <= ts <= t1), default=0)
        pp = probes[k] if 1 <= k < len(probes) else None  # the probe that came before this window (the first change follows the control)
        check(g <= ctrl + a.gap_slack_ms / 1000.0, '%s (%.0f s): the longest gap %.0f ms, the control\'s %.0f ms (the probe before it: prefill %.0f ms, -1000: none)' %
              (label, t1 - t0, g * 1000, ctrl * 1000, (pp if pp is not None else -1) * 1000))
    for k, tt in enumerate(probes):
        print('probe %d (%s): TTFT %.2f s' % (k, 'before the control window' if k == 0 else 'after the window of %s' % marks[k][0], tt if tt is not None else -1))
    for r in rids:
        e.send(CANCEL, struct.pack('<Q', r))
    return 0


def probe(a, out, extra=()):
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, 'bit_probe.py'), '--socket', a.socket, '--tokens', a.tokens, '--out', out,
           '--n', str(a.n), '--len', str(a.len), '--new', str(a.new)] + list(extra)
    return subprocess.run(cmd).returncode == 0


def compare(x, y):
    here = os.path.dirname(os.path.abspath(__file__))
    return subprocess.run([sys.executable, os.path.join(here, 'bit_probe.py'), '--compare', x, y]).returncode == 0


def cmd_identity(a):
    os.makedirs(a.out_dir, exist_ok=True)
    e = Engine(a.socket)
    s = stats(e)
    start_mib = mib_asked(s['cache_bytes'])
    print('start: cache %d MiB, evictions %d' % (start_mib, s['evictions']))
    arms = {}

    def arm(name, mib=None):
        nonlocal s, e
        if mib is not None:
            config_mib(e, mib)
            _, s = wait_landed(e, s)
        out = os.path.join(a.out_dir, name + '.json')
        ev0 = s['evictions']
        at = mib_asked(s['cache_bytes'])
        e.s.close()  # the probe connects on its own, and the engine serves one front-end connection at a time
        ok = probe(a, out)
        e = Engine(a.socket)
        check(ok, 'probe %s at %d MiB' % (name, at))
        s = stats(e)
        arms[name] = out
        return s['evictions'] - ev0

    arm('A_start')
    ev = arm('B_small', a.small_mib)
    check(ev > 0, 'the %d MiB arm evicted rows (%d): the working set overflows it' % (a.small_mib, ev))
    arm('C_grown', start_mib)
    arm('D_shrunk', a.small_mib)
    for n in ('B_small', 'C_grown', 'D_shrunk'):
        ok = compare(arms['A_start'], arms[n])
        if a.brk:
            check(not ok, 'control: A_start against %s DIFFERS (a flipped cached row is seen by the probe)' % n)
        else:
            check(ok, 'A_start against %s: bit-equal' % n)
    return 0


def cmd_check_log(a):
    texts = [open(p, errors='replace').read() for p in a.logs]
    for r, t in enumerate(texts):
        m = re.search(r'rank %d: engram row cache: (\d+) MiB asked for, (\d+) MiB made \((\d+) groups of the pool, ([\d.]+) MiB resident in the block, (\d+) %% in huge pages\)' % r, t)
        check(m is not None, 'rank %d made its cache at the start: %s' % (r, m.group(0) if m else 'no line'))
    t0 = texts[0]
    changes = re.findall(r'store: Engram cache (\d+) -> (\d+) MiB[^\n]*', t0)
    print('rank 0: %d changes' % len(changes))
    for line in re.findall(r'store: Engram cache [^\n]*', t0):
        print('   ' + line)
    failed = re.findall(r'store: Engram cache [^\n]*failed[^\n]*', t0)
    check(bool(failed) == a.expect_fail, 'failed hand-overs %s' % ('expected and present' if a.expect_fail else 'none'))
    # the proof's three readings are inside the engine (tenant.cu): a change that landed passed them on every rank
    check(not re.search(r'did not add up', ''.join(texts)) or a.expect_fail, 'no proof reported a mismatch')
    # the same digest on the same line on every rank
    lines = [re.findall(r'store-check: rank \d lend command \(phase (\d), (\d+) MiB\) status (\d) digest ([0-9a-f]+)', t) for t in texts]
    if all(lines):
        n = min(len(x) for x in lines)
        check(all(x[:n] == lines[0][:n] for x in lines), 'the four ranks agree on %d lend commands (phase, size, status, digest)' % n)
    else:
        print('  (no store-check lines: start the engine with DSGB10_STORE_CHECK=1 for the digest comparison)')
    return 0


def cmd_fault(a):
    T = list(load_npy_i32(a.tokens))
    e = Engine(a.socket)
    s0 = stats(e)
    mem0 = meminfo(a.hosts) if a.hosts else None
    config_mib(e, a.mib)
    # B and C: the engine refuses the change and keeps the old size, and the same size is not tried again for its back-off, so
    # the change never lands: its refusal is what is waited for. back: the grow lands
    sec, s1 = wait_refused(e, s0) if a.step in ('B', 'C') else wait_landed(e, s0)
    print('after the injected %s fault: cache %d MiB (was %d), failed %d -> %d, owed %d, groups %d, pending %d MiB' %
          (a.step, mib_asked(s1['cache_bytes']), mib_asked(s0['cache_bytes']), s0['failed'], s1['failed'], s1['owed'], s1['groups'], s1['pending_mib']))
    if a.step in ('B', 'C'):
        check(s1['failed'] == s0['failed'] + 1, 'the change failed once (failed total %d -> %d)' % (s0['failed'], s1['failed']))
        check(s1['cache_bytes'] == s0['cache_bytes'], 'the cache stays at its old size (%d MiB)' % mib_asked(s0['cache_bytes']))
        check(s1['groups'] == s0['groups'] or s1['owed'] > 0, 'the groups are back in the pool (or owed)')
    else:
        # the grow made no give-back; the shrink to the starting size is the give-back whose pool grow fails once: the groups
        # are owed, then settle
        check(s1['failed'] == s0['failed'] and s1['cache_bytes'] > s0['cache_bytes'], 'the grow landed (cache %d MiB)' % mib_asked(s1['cache_bytes']))
        config_mib(e, mib_asked(s0['cache_bytes']))
        sec, s2 = wait_landed(e, s1)
        print('after the shrink (the give-back fails): cache %d MiB, ok %d failed %d owed %d' % (mib_asked(s2['cache_bytes']), s2['ok'], s2['failed'], s2['owed']))
        check(s2['cache_bytes'] == s0['cache_bytes'], 'the cache is back at its starting size (%d MiB)' % mib_asked(s0['cache_bytes']))
        check(s2['owed'] > 0 or s2['groups'] == s0['groups'], 'the failed give-back left the groups owed (%d) or the pool took them back at once' % s2['owed'])
        t0 = time.time()
        while s2['owed'] > 0 and time.time() - t0 < a.settle:
            time.sleep(1)
            s2 = stats(e)
        check(s2['owed'] == 0, 'the owed groups came back within %d s' % a.settle)
        s1 = s2
    o = e.run(0x66617574, prompt_of(T, 0, 2048), max_new=16, keep=False)
    check(not o['error'] and len(o['ids']) > 0, 'the engine serves after the fault')
    if a.before:
        out = os.path.join(os.path.dirname(os.path.abspath(a.before)), 'after_fault.json')
        check(probe(a, out) and compare(a.before, out), 'the probe after the fault is bit-equal to the one before')
    if mem0 and a.step in ('B', 'C'):
        mem1 = meminfo(a.hosts)
        for k, h in enumerate(a.hosts):
            check(abs(mem1[k] - mem0[k]) <= a.tol_mib, '%s: MemAvailable within %.0f MiB of before' % (h, a.tol_mib))
    return 0


def cmd_timing(a):
    """each size its own token slices (no arm reads rows an earlier arm cached), the hit rate over the arm alone"""
    T = list(load_npy_i32(a.tokens))
    e = Engine(a.socket)
    s = stats(e)
    pf = 120000  # 3 arms x (3 x 4,096 decode prompts + 120,000 prefill) fit the 400K-token file
    for arm, mib in enumerate(int(x) for x in a.sizes.split(',')):
        config_mib(e, mib)
        _, s = wait_landed(e, s)
        base = arm * (3 * 4096 + pf)
        rates = []
        for streams in (1, 3):
            rids = [e.submit(0x74696d00 + 16 * arm + 4 * streams + k, T[base + k * 4096:base + (k + 1) * 4096], max_new=a.decode_tokens,
                             keep=False, stop=())[0] for k in range(streams)]
            n, t0 = 0, None
            done = set()
            while len(done) < streams:
                t, p = e.frame()
                if t == TOKENS:
                    r, c = struct.unpack('<QI', p[:12])
                    if t0 is None:
                        t0 = time.time()
                    n += c
                elif t == DONE:
                    done.add(struct.unpack('<Q', p[:8])[0])
            rates.append(n / max(1e-9, time.time() - t0))
        r = e.submit(0x74696d99 + arm, T[base + 3 * 4096:base + 3 * 4096 + pf], max_new=1, keep=False)
        o = e.collect(r)
        s2 = stats(e)
        look, hit = s2['lookups'] - s['lookups'], s2['hits'] - s['hits']
        print('%d MiB (cache %d MiB): decode 1 stream %.1f tok/s, 3 streams %.1f tok/s aggregate, %dK prefill TTFT %.2f s, '
              'hit rate over the arm %.1f %% (%d of %d rows), evictions %d' %
              (mib, mib_asked(s2['cache_bytes']), rates[0], rates[1], pf // 1000, o['t_first'], 100.0 * hit / max(1, look), hit, look,
               s2['evictions'] - s['evictions']))
        s = s2
    return 0


# ---- D417: a change lands while the numbers it needs are in use (the pool moves them) --------------------------------------------------

def _need_logs(a):
    from move_lib import line_count
    return [line_count(p) for p in a.logs]


A_SIDS = lambda tag: [0x6d760000 + 100 * tag + i for i in range(8)]
B_SID = lambda tag: 0x6d7600b0 + tag
C_SIDS = lambda tag: [0x6d7600c0 + 10 * tag + i for i in range(4)]


def _a_set(e, T, tag, n_dec=8, new=1500):
    """A1..A8: eight sessions of 4,096 tokens decoding together (raw log-probability bits kept)"""
    return [e.submit(sid, [int(x) for x in T[i * 5000:i * 5000 + 4096]], max_new=new, keep=True, n_top=2, stop=()) for i, sid in enumerate(A_SIDS(tag)[:n_dec])]


def _b_first(e, T, tag):
    """B1's first turn: an 8,192-token prompt, 64 new, kept on its line (an idle line afterwards); returns its history"""
    from move_lib import run_many
    b = [int(x) for x in T[60000:60000 + 8192]]
    r = e.submit(B_SID(tag), b, max_new=64, keep=True, n_top=2, stop=())
    return b + list(run_many(e, [r])[r[0]]['ids'])


def _b_next(e, T, tag, hist):
    """B1's next turn: its history + 256 tokens, 64 new: ids, bits, cached"""
    from move_lib import run_many
    r = e.submit(B_SID(tag), hist + [int(x) for x in T[80000:80000 + 256]], max_new=64, keep=True, n_top=2, stop=())
    return run_many(e, [r])[r[0]]


def _c_set(e, T, tag):
    return [e.submit(sid, [int(x) for x in T[90000 + i * 700:90000 + i * 700 + 600]], max_new=200, keep=False, n_top=2, stop=()) for i, sid in enumerate(C_SIDS(tag))]


def _tops(x):
    x['top'] = [[tuple(p) for p in t] for t in x['top']]
    return x


def cmd_move(a):
    """P0 (--save): B1's first turn, the eight A's, B1's next turn, C1..C4, no change. G1 (--ref): the same order, the three CONFIGs inside the A's
    run, each landing timed inside it. Every row frees what it kept."""
    import json
    from move_lib import (Landings, bits_equal, check_counts, checks, digests_equal, longest_gap, moves, release_all, run_many, stats_by_name,
                          wait_logs, wait_size, send_config)
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    tag = 0 if a.save else 1
    since = _need_logs(a)
    if a.ref:  # the cache is at 2032 before the run, whatever an earlier row left (the null row follows I1-null at 4096)
        send_config(e, engram_mib=2032)
        if wait_size(e, 2032, window=30.0) is None:
            print('G1 void: the Engram cache did not come to 2032 MiB before the run')
            return 2
        since = _need_logs(a)
    try:
        hist = _b_first(e, T, tag)
        reqs = _a_set(e, T, tag)
        L = Landings(e, [(10, 4096), (25, 2032), (35, 4096)]) if a.ref else None
        o = run_many(e, reqs, hook=L.hook if L else None, other=L.other if L else None)
        nb = _b_next(e, T, tag, hist)
        cs = _c_set(e, T, tag)
        co = run_many(e, cs)
        if a.save:
            flaws = []
            for name, x, want in ([('A%d' % i, o[r], 1500) for i, (r, _) in enumerate(reqs)] + [('B', nb, 64)] + [('C%d' % i, co[r], 200) for i, (r, _) in enumerate(cs)]):
                if x.get('reason') not in ('length', 'stop') or len(x['ids']) != want:
                    flaws.append('%s: %d tokens (%d asked for), reason %s' % (name, len(x['ids']), want, x.get('reason')))
            if flaws:
                print('reference NOT saved: ' + '; '.join(flaws))
                return 2
            keep = ('ids', 'lp', 'top')
            ref = {'A': [{k: o[r][k] for k in keep} for r, _ in reqs], 'gap_s': max(longest_gap(o[r]['times']) for r, _ in reqs),
                   'window_s': max(o[r]['times'][-1] for r, _ in reqs), 'B': {k: nb[k] for k in keep + ('cached',)},
                   'C': [{k: co[r][k] for k in keep} for r, _ in cs]}
            json.dump(ref, open(a.save, 'w'))
            print('reference saved: %d A, window %.1f s, longest gap %.3f s, B1 cached %d' % (len(ref['A']), ref['window_s'], ref['gap_s'], ref['B']['cached']))
            return 0
    finally:
        release_all(e, A_SIDS(tag) + [B_SID(tag)] + C_SIDS(tag))
    ref = json.load(open(a.ref))
    for x in ref['A'] + ref['C'] + [ref['B']]:
        _tops(x)
    if any(t is None for t in L.sent):
        print('G1 void: the run ended before every CONFIG was sent (%s)' % L.sent)
        return 2
    wait_logs(a.logs)
    mv = moves(a.logs[0], since[0])
    eng = [m for m in mv if m['who'].startswith('Engram') and m['n'] > 0]
    first = eng[:1]
    if not first or not (first[0]['K'] > 0 and first[0]['L'] - first[0]['K'] > 0 and first[0]['B'] > 0):
        print('G1 void: the first grow moved no running request, no idle line and no bookmark (K > 0, L - K > 0, B > 0 needed): %s' % (first or 'no move line'))
        return 2
    f = first[0]
    print('first grow: %d numbers (%d on lines, %d of them running requests, %d stored, %d bookmark numbers, %d image rows; %d ghost targets), %d evicted; '
          'room %.1f wait %.1f copy %.1f check %.1f rows %.1f cut %.1f ms (S is reported, not required)' %
          tuple(f[k] for k in ('n', 'L', 'K', 'S', 'B', 'R', 'G', 'E', 'room', 'wait', 'copy', 'check', 'rows', 'cut')))
    ck = [checks(p, s) for p, s in zip(a.logs, since)]
    if a.null:
        bad = [c for c in ck[2] if c[2] > 0]
        others = [c for r in (0, 1, 3) for c in ck[r] if c[2] > 0]
        check(bool(bad) and not others, 'null: rank 2 reports differing pairs (%d lines) and ranks 0, 1 and 3 none (%d)' % (len(bad), len(others)))
        differ = [i for i, ((r, _), y) in enumerate(zip(reqs, ref['A'])) if not bits_equal(o[r], y)]
        check(bool(differ), 'null: at least one A reply differs from the reference (%s)' % differ)
        return 0
    ok, n, moved = check_counts(ck, mv)
    check(ok and all(x[2] == 0 for c in ck for x in c), 'every rank printed `move check ... 0 differ` once for each of rank 0\'s %d moving takes (counts %s)' % (moved, n))
    eq, counts = digests_equal(a.logs)
    check(eq, 'the four ranks\' store-check digests are equal line by line (%s lines)' % counts)
    for i, (at, mib) in enumerate(L.plan):
        check(L.landed[i] is not None and L.landed[i] <= 1.5 + 0.5, 'the change to %d MiB (CONFIG at %d s) landed %s s after its CONFIG (1.5 s; STATS asked every 0.25 s)' %
              (mib, at, '%.2f' % L.landed[i] if L.landed[i] is not None else 'never'))
    for i, ((rid, _), r0) in enumerate(zip(reqs, ref['A'])):
        check(bits_equal(o[rid], r0), 'A%d: ids and raw log-probability bits equal the reference\'s' % (i + 1))
    check(bits_equal(nb, ref['B']) and nb['cached'] == ref['B']['cached'], 'B1\'s next turn: ids, bits and cached (%d) equal the reference\'s (%d)' % (nb['cached'], ref['B']['cached']))
    for i, ((rid, _), r0) in enumerate(zip(cs, ref['C'])):
        check(bits_equal(co[rid], r0), 'C%d: ids and bits equal the reference\'s' % (i + 1))
    worst = max(longest_gap(o[r]['times']) for r, _ in reqs)
    check(worst <= ref['gap_s'] + 0.4, 'the longest token gap %.3f s is at most the reference window\'s %.3f s + 400 ms' % (worst, ref['gap_s']))
    return 0


def cmd_window(a):
    import json
    from move_lib import bits_equal, checks, digests_equal, log_has, moves, release_all, run_many, wait_logs
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    since = _need_logs(a)
    ref = json.load(open(a.ref))
    for x in ref['C']:
        _tops(x)
    big = [int(T[i % len(T)]) for i in range(1048600)]
    state = {'opened': None, 'cancelled': False, 'last': 0.0}
    try:
        cs = _c_set(e, T, 2)
        t0 = time.time()
        rl = e.submit(0x6d7600d0, big, max_new=1, keep=False, stop=())

        def hook(t):  # the C's keep decoding while the window opens; the long request is cancelled once it is open
            if state['opened'] is None and t - state['last'] >= 0.25:
                state['last'] = t
                if log_has(a.logs[0], r'window: factor 32 open', since[0]):
                    state['opened'] = time.time() - t0
            if state['opened'] is not None and not state['cancelled']:
                e.send(CANCEL, struct.pack('<Q', rl[0]))
                state['cancelled'] = True
        co = run_many(e, cs, hook=hook)
    finally:
        release_all(e, C_SIDS(2) + [0x6d7600d0])
    opened = state['opened']
    ended = min(max(o['times']) for o in co.values())
    check(opened is not None and opened <= 3.0 + 0.5, 'window: factor 32 open within 3 s of the request (%s s)' % ('%.1f' % opened if opened is not None else 'never'))
    check(opened is not None and opened < ended, 'and before any C ended (%.1f s against the first end at %.1f s)' % (opened or -1, ended))
    check(not log_has(a.logs[0], r'waits for the window', since[0]), 'no "waits for the window" line')
    wait_logs(a.logs)
    mv = [m for m in moves(a.logs[0], since[0]) if 'window' in m['who']]
    if not mv or not (mv[0]['K'] > 0):
        print('W1 void: the window\'s move line has no running request\'s numbers (K > 0 needed): %s' % (mv or 'no line'))
        return 2
    check(mv[0]['L'] > 0, 'the window\'s move line has L > 0 (%d, K %d)' % (mv[0]['L'], mv[0]['K']))
    ck = [checks(p, s) for p, s in zip(a.logs, since)]
    check(all(x[2] == 0 for c in ck for x in c) and all(len(c) > 0 for c in ck), '`0 differ` on every rank')
    eq, counts = digests_equal(a.logs)
    check(eq, 'the four digests are equal (%s)' % counts)
    for i, ((rid, _), r0) in enumerate(zip(cs, ref['C'])):
        check(bits_equal(co[rid], r0), 'C%d: ids and bits equal the reference\'s' % (i + 1))
    return 0


def cmd_landing(a):
    """G2: a full pool (fill_pool.py), one connection (no decoders: the running requests' bits are G1's). The change must move stored numbers
    (E > 0 beside L > 0), every rank must print `0 differ`, and the first and the last filler must answer their next turn."""
    from move_lib import checks, digests_equal, line_count, log_has, moves, release_all, stats_by_name, wait_logs
    from serve_test import DONE, REASONS
    e = Engine(a.socket)
    s0 = stats_by_name(e)
    if s0['pool_free'] >= a.free_under or s0['conv_on_lines'] < a.lines:
        print('NOT A FULL LANDING: pool_free %d (needs under %d), conversations on lines %d (needs %d): wait for a fuller pool' %
              (s0['pool_free'], a.free_under, s0['conv_on_lines'], a.lines))
        return 2
    since = [line_count(p) for p in a.logs]
    pauses0 = sum(1 for ln in open(a.logs[0], errors='replace') if "paused for a tenant's change" in ln)
    t0 = time.time()
    config_mib(e, a.mib)
    sec = None
    t_end = time.time() + 60
    while time.time() < t_end:
        s = stats_by_name(e)
        if s['engram_pending_mib'] == 0 and abs(s['engram_cache_bytes'] / 1048576.0 - a.mib) <= 1.0:
            sec = time.time() - t0
            break
    wait_logs(a.logs)
    mv = [m for m in moves(a.logs[0], since[0]) if m['who'].startswith('Engram')][:1]
    if not mv or not (mv[0]['n'] > 0 and mv[0]['L'] > 0 and mv[0]['E'] > 0):
        print('NOT A FULL LANDING (L > 0 and E > 0 needed: a take that evicted and moved): %s' % (mv or 'no move line'))
        return 2
    m = mv[0]
    print('landed in %s s (asked to stats); N %d L %d K %d S %d B %d R %d G %d E %d; room %.1f wait %.1f copy %.1f check %.1f rows %.1f cut %.1f ms' %
          ('%.1f' % sec if sec else '?', m['n'], m['L'], m['K'], m['S'], m['B'], m['R'], m['G'], m['E'], m['room'], m['wait'], m['copy'], m['check'], m['rows'], m['cut']))
    check(sec is not None and sec <= 1.5 + 0.6, 'landed in 1.5 s of the CONFIG (the stats poll reads in 0.6 s steps: 2.1 s allowed here; the journal\'s stamps are exact)')
    check(m['room'] + m['copy'] + m['cut'] <= a.budget_ms, 'room + copy + cut %.1f ms at most %d ms' % (m['room'] + m['copy'] + m['cut'], a.budget_ms))
    ck = [checks(p, s) for p, s in zip(a.logs, since)]
    check(all(len(c) >= 1 for c in ck) and all(x[2] == 0 for c in ck for x in c), 'a `0 differ` line from each of the four ranks (%s)' % [len(c) for c in ck])
    eq, counts = digests_equal(a.logs)
    check(eq, 'the four digests are equal (%s lines)' % counts)
    check(not log_has(a.logs[0], r'take waited for an image', since[0]), 'no "take waited for an image" line')
    pauses = sum(1 for ln in open(a.logs[0], errors='replace') if "paused for a tenant's change" in ln) - pauses0
    check(pauses <= 5, 'at most 5 pause lines since the CONFIG (%d)' % pauses)
    s2 = stats_by_name(e)
    check(s2['change_wait_ms'] == 0 and s2['lend_busy_total'] == s0['lend_busy_total'], 'change_wait_ms 0 and lend_busy_total unchanged (%d, %d)' % (s2['change_wait_ms'], s2['lend_busy_total']))
    # the next turn of the first and of the last filler (fill_pool.py's sessions and prompts): answered, from the pool or from the SSD
    if a.fillers:
        T = load_npy_i32(a.tokens)
        sids = []
        for i in (0, a.fillers - 1):
            off = (i * 7919) % max(1, len(T) - a.fill_len)
            sid = 0x0f170000 + i
            sids.append(sid)
            r = e.submit(sid, [int(x) for x in T[off:off + a.fill_len]] + [int(x) for x in T[3000:3008]], max_new=4, keep=True, stop=())
            o = e.collect(r)
            check(o['reason'] in ('stop', 'length') and len(o['ids']) > 0, 'filler %d\'s next turn is answered (%s, %d tokens, cached %d)' % (i, o['reason'], len(o['ids']), o['cached']))
        release_all(e, sids)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, sock=True, hosts=False, tokens=False):
        if sock:
            p.add_argument('--socket', required=True)
        if tokens:
            p.add_argument('--tokens', required=True)
        if hosts:
            p.add_argument('--hosts', nargs='*', default=[])
    p = sub.add_parser('null')
    common(p, sock=False, hosts=True)
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--interval', type=float, default=10)
    p = sub.add_parser('flat')
    common(p, hosts=True, tokens=True)
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--tol-mib', type=float, default=256)
    p = sub.add_parser('resize')
    common(p, hosts=True)
    p.add_argument('--sizes', default='2048,6912,4096')
    p.add_argument('--tol-mib', type=float, default=256)
    p.add_argument('--group-mib', type=float, default=178.0)  # 64 numbers of the pool: what a group is worth in MemAvailable
    p.add_argument('--display-mib', type=float, default=2032)  # the cache's slots that sit in the display reservation, not the block
    p = sub.add_parser('load')
    common(p, tokens=True)
    p.add_argument('--sizes', default='4096,2048,6912,4096')
    p.add_argument('--sessions', type=int, default=8)
    p.add_argument('--window', type=int, default=CHANGE_WINDOW)
    p.add_argument('--gap-slack-ms', type=float, default=0)
    p = sub.add_parser('identity')
    common(p, tokens=True)
    p.add_argument('--small-mib', type=int, default=4)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--len', type=int, default=2048)
    p.add_argument('--new', type=int, default=200)
    p.add_argument('--out-dir', default='identity-out')
    p.add_argument('--break', dest='brk', action='store_true')
    p = sub.add_parser('check-log')
    p.add_argument('--logs', nargs=4, required=True)
    p.add_argument('--expect-fail', action='store_true')
    p = sub.add_parser('fault')
    common(p, hosts=True, tokens=True)
    p.add_argument('--mib', type=int, required=True)
    p.add_argument('--step', choices=['B', 'C', 'back'], required=True)
    p.add_argument('--before', default='')
    p.add_argument('--settle', type=int, default=30)
    p.add_argument('--tol-mib', type=float, default=256)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--len', type=int, default=2048)
    p.add_argument('--new', type=int, default=200)
    p = sub.add_parser('timing')
    common(p, tokens=True)
    p.add_argument('--sizes', default='4096,2032,6912')
    p.add_argument('--decode-tokens', type=int, default=400)
    p = sub.add_parser('move')
    common(p, tokens=True)
    p.add_argument('--logs', nargs=4, required=True)
    p.add_argument('--save')
    p.add_argument('--ref')
    p.add_argument('--null', action='store_true')
    p = sub.add_parser('window')
    common(p, tokens=True)
    p.add_argument('--logs', nargs=4, required=True)
    p.add_argument('--ref', required=True)
    p = sub.add_parser('landing')
    common(p)
    p.add_argument('--logs', nargs=4, required=True)
    p.add_argument('--mib', type=int, required=True)
    p.add_argument('--free-under', type=int, default=900, dest='free_under')
    p.add_argument('--lines', type=int, default=8)
    p.add_argument('--budget-ms', type=int, default=400, dest='budget_ms')
    p.add_argument('--tokens', default='')
    p.add_argument('--fillers', type=int, default=0, help='the conversations fill_pool.py stored (its last line says): the first and the last answer their next turn')
    p.add_argument('--fill-len', type=int, default=60000, dest='fill_len')
    a = ap.parse_args()
    rc = {'null': cmd_null, 'flat': cmd_flat, 'resize': cmd_resize, 'load': cmd_load, 'identity': cmd_identity,
          'check-log': cmd_check_log, 'fault': cmd_fault, 'timing': cmd_timing, 'move': cmd_move, 'window': cmd_window,
          'landing': cmd_landing}[a.cmd](a)
    print('%s: %d check(s) failed' % ('FAIL' if fails else 'PASS', fails))
    return 1 if fails else rc


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""What the D417 GPU rows share (engram_lend_test.py `move`, `window`, `landing`; image_store_test.py `move`; prefill_loan_test.py `top`):
a STATS read by field name, the CONFIG frame (the Engram size and the fault build's loan gate), the rank logs' lines of a take that moved
numbers ("store: <tenant>: N numbers moved below the cut (L on lines, S stored, B of bookmarks, R image rows; G targets were ghosts), E pieces
evicted for room; room X ms, wait Q ms, copy Y ms, check C ms, rows W ms, cut Z ms") and of the move check ("rank R: move check: N numbers, D
differ"), and a reply's bits (ids and raw log-probabilities) for the equality checks. Nothing here runs the engine: it is imported by the modes.

Every mode that uses it needs the engine started by the caller (rank 0's socket, dsfront stopped) in the build and with the settings the
design's section 6.2 names for that start (mgllm/ds41/design/d417-relocate/DESIGN.md).
"""
import re
import struct
import time

from stats_test import NAMES

CONFIG, STATS_REQ, STATS = 0x06, 0x05, 0x85
MOVE_RE = re.compile(r'store: (?P<who>[^:]+): (?P<n>\d+) numbers moved below the cut \((?P<L>\d+) on lines, (?P<K>\d+) of them running requests, (?P<S>\d+) stored, (?P<B>\d+) of bookmarks, '
                     r'(?P<R>\d+) image rows; (?P<G>\d+) targets were ghosts\), (?P<E>\d+) pieces evicted for room; room (?P<room>[\d.]+) ms, '
                     r'wait (?P<wait>[\d.]+) ms, copy (?P<copy>[\d.]+) ms, check (?P<check>[\d.]+) ms, rows (?P<rows>[\d.]+) ms, cut (?P<cut>[\d.]+) ms')
CHECK_RE = re.compile(r'rank (?P<rank>\d): move check: (?P<n>\d+) numbers, (?P<d>\d+) differ')


def stats_by_name(e):
    """one fresh STATS as {name: value}; the engine publishes at most twice a second, a change that lands makes the next one current"""
    time.sleep(0.6)
    e.send(STATS_REQ, struct.pack('<II', 0, 0))
    while True:
        t, p = e.frame()
        if t == STATS:
            _, n = struct.unpack('<II', p[:8])
            v = struct.unpack('<%dQ' % n, p[8:8 + 8 * n])
            return dict(zip(NAMES, v))


def config_frame(engram_mib=-1, loan_gate=-1):
    """CONFIG with every field kept (-1) but the Engram size (the 10th) and test_loan_gate (the 17th, a fault build's)"""
    f = [-1] * 17
    f[9] = engram_mib
    f[16] = loan_gate
    return struct.pack('<II', 3, 17) + struct.pack('<17q', *f)


def send_config(e, engram_mib=-1, loan_gate=-1):
    e.send(CONFIG, config_frame(engram_mib, loan_gate))


def wait_size(e, mib, window=10.0, poll=0.1):
    """seconds until STATS shows the Engram cache at `mib` MiB with no change pending; None when it did not within `window`.
    stats_by_name sleeps 0.6 s, so the reading is as fine as the engine's own publication (it publishes at once when a change lands)"""
    t0 = time.time()
    while time.time() - t0 < window:
        s = stats_by_name(e)
        if s['engram_pending_mib'] == 0 and abs(s['engram_cache_bytes'] / 1048576.0 - mib) <= 1.0:
            return time.time() - t0
        time.sleep(poll)
    return None


def moves(log, since=0):
    """the move lines of a rank log from line `since` on: [dict of the line's numbers, the line index]"""
    out = []
    for i, ln in enumerate(open(log, errors='replace')):
        if i < since:
            continue
        m = MOVE_RE.search(ln)
        if m:
            d = {k: (float(v) if '.' in v else int(v)) if k != 'who' else v for k, v in m.groupdict().items()}
            d['line'] = i
            out.append(d)
    return out


def checks(log, since=0):
    """the move check lines of a rank log: [(rank, numbers, differ, line index)]"""
    out = []
    for i, ln in enumerate(open(log, errors='replace')):
        if i < since:
            continue
        m = CHECK_RE.search(ln)
        if m:
            out.append((int(m.group('rank')), int(m.group('n')), int(m.group('d')), i))
    return out


def line_count(log):
    return sum(1 for _ in open(log, errors='replace'))


def log_has(log, pat, since=0):
    return any(re.search(pat, ln) for i, ln in enumerate(open(log, errors='replace')) if i >= since)


def digests_equal(logs):
    """DSGB10_STORE_CHECK=1: the four ranks' `store-check` lines equal line by line (as the other tests' check-log reads them)"""
    rows = [[re.sub(r'^:?\s*rank \d+ ', '', ln.split('store-check', 1)[1].strip()) for ln in open(p, errors='replace') if 'store-check' in ln] for p in logs]  # each line names its own rank
    return len(set(len(r) for r in rows)) == 1 and all(r == rows[0] for r in rows), [len(r) for r in rows]


def bits_equal(a, b):
    """two replies' ids and raw log-probabilities (and top pairs) equal bit for bit"""
    return a['ids'] == b['ids'] and a['lp'] == b['lp'] and a.get('top') == b.get('top')


def longest_gap(times):
    return max((y - x for x, y in zip(times, times[1:])), default=0.0)


def run_many(e, reqs, hook=None, timeout=900.0, other=None):
    """Collect several requests at once (submitted before): {rid: reply}, each reply with `ids`, `lp`, `top`, `times` (the arrival time of each
    TOKENS frame), `cached` and `reason`; `hook(elapsed_s)` is called after every frame, so a CONFIG goes out on a schedule;
    `other(type, payload, elapsed_s)` gets every frame that is neither TOKENS nor DONE (a STATS the hook asked for)."""
    from serve_test import DONE, REASONS, TOKENS  # noqa: E402
    out = {rid: {'ids': [], 'lp': [], 'top': [], 'times': []} for rid, _ in reqs}
    ntop = dict(reqs)
    t0 = time.time()
    left = set(out)
    while left:
        if time.time() - t0 > timeout:
            raise SystemExit('the requests did not finish in %d s' % timeout)
        t, p = e.frame()
        if hook:
            hook(time.time() - t0)
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            if r not in out:
                continue
            o = out[r]
            o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
            off = 16 + 4 * n
            if fl & 1:
                o['lp'] += struct.unpack('<%df' % n, p[off:off + 4 * n])
                off += 4 * n
            if fl & 2 and ntop[r]:
                k = ntop[r]
                pairs = struct.unpack('<' + 'If' * (n * k), p[off:off + 8 * n * k])
                for i in range(n):
                    o['top'].append(list(zip(pairs[2 * k * i::2][:k], pairs[2 * k * i + 1::2][:k])))
            o['times'].append(time.time() - t0)
        elif t != DONE:
            if other:
                other(t, p, time.time() - t0)
        elif t == DONE:
            (r, reason, pt, cached, comp, q_us, p_us, d_us, el, _) = struct.unpack('<QIIIIQQQII', p[:56])
            if r in out:
                out[r].update(reason=REASONS[reason], prompt=pt, cached=cached, completion=comp, prefill_us=p_us,
                              error=p[len(p) - el:].decode())
                left.discard(r)
    return out


def wait_logs(logs, timeout=10.0):
    """The logs are read while the engine runs: ranks 1-3 arrive through `tail -F` over ssh. Wait until the four ranks' `store-check` counts
    are equal and unchanged for a second (`timeout` s at most); returns the counts. Call it before a row reads the logs."""
    def counts():
        return [sum(1 for ln in open(p, errors='replace') if 'store-check' in ln) for p in logs]
    end = time.time() + timeout
    last, since = counts(), time.time()
    while time.time() < end:
        time.sleep(0.25)
        now = counts()
        if now != last:
            last, since = now, time.time()
        elif len(set(now)) == 1 and time.time() - since >= 1.0:
            break
    return last


def release_all(e, sessions):
    """a row frees what it kept: with DSGB10_ALLOC_TOP the next row's sessions and image rows must find the top free"""
    for s in sessions:
        e.release(s)
    time.sleep(0.5)


def check_counts(ck, mv):
    """the take's check lines: one or more a rank, the same count on the four ranks, equal to rank 0's move lines that moved something"""
    n = [len(c) for c in ck]
    moved = len([m for m in mv if m['n'] > 0])
    return len(set(n)) == 1 and n[0] >= 1 and n[0] == moved, n, moved


class Landings:
    """CONFIG Engram sizes sent at set times of a run, each landing timed inside it: `hook` is run_many's hook (sends the CONFIGs and asks STATS
    every 0.25 s), `other` its STATS reader. landed[i] is seconds from CONFIG i to the first STATS that shows the size with no change pending
    (a resolution of 0.25 s plus the engine's publication), None when none came inside the run."""

    def __init__(self, e, plan):
        self.e, self.plan = e, plan
        self.sent = [None] * len(plan)
        self.landed = [None] * len(plan)
        self.ask = -1.0

    def hook(self, t):
        for i, (at, mib) in enumerate(self.plan):
            if t >= at and self.sent[i] is None:
                send_config(self.e, engram_mib=mib)
                self.sent[i] = time.time()
        if t - self.ask >= 0.25:
            self.e.send(STATS_REQ, struct.pack('<II', 0, 0))
            self.ask = t

    def other(self, t, p, el):
        if t != STATS:
            return
        n = struct.unpack('<II', p[:8])[1]
        s = dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))
        for i, (at, mib) in enumerate(self.plan):
            if self.sent[i] is not None and self.landed[i] is None and s['engram_pending_mib'] == 0 and abs(s['engram_cache_bytes'] / 1048576.0 - mib) <= 1.0:
                self.landed[i] = time.time() - self.sent[i]

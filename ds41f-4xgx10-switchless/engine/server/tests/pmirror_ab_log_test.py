#!/usr/bin/env python3
"""pmirror_ab.py's `log` judge on made-up engine logs (no engine, no GPU): what it must pass and what it must fail.

  pmirror_ab_log_test.py [PMIRROR_AB]     PMIRROR_AB: the script judged (default: pmirror_ab.py beside this file)

Exit 0 when every case gives the exit it must. Against 8aa2c0d's pmirror_ab.py (whose `log` takes one file, no --mode, and fails only
on DIFFERS) the cases marked RED fail: it passed a switch-on log with no tail, an audit log with a rank's line missing, a 0-position
audit, an EMPTY audit and an audit engine that sent the whole prompt.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'pmirror_ab.py')


def st(req, frm, n=5000, q=4800, note=''):
    return 'serve: req %d pmirror: slot 0, prompt %d, restart %d: tokens sent from %d (%d ids) in 0.250 ms%s' % (req, n, q, frm, n - frm, note)


def au(req, rank, frm, k=5000, kind='equal'):
    head = 'pmirror-audit: req %d rank %d slot 0: a tail from %d: the mirror' % (req, rank, frm)
    if kind == 'equal':
        return head + "'s first %d positions equal the prompt's; length %d, mirror 0123456789abcdef, table fedcba9876543210 (4096 words): " \
                      "the same as the whole prompt's set from 0" % (k, k)
    if kind == 'EMPTY':
        return head + ' holds no position to compare (EMPTY: copy drafting off or no mirror on this rank)'
    return head + ' DIFFERS at position 12 (it holds 5, the prompt 6); length %d / %d, table 1 / 2 (the tail\'s / the whole prompt\'s set)' % (k, k)


def audit_log(skip=None, zero=False, kind=None, whole=False, same_from=False, swap=False):
    out = [st(1, 0)]
    for req, frm in ((2, 4797), (3, 4797 if same_from else 4500)):
        if whole:  # 8aa2c0d's audit: the whole prompt sent, the old line compared below the tail's start
            out.append(st(req, 0, note='; the audit'))
            out += ["pmirror-audit: rank %d slot 0: a tail from %d: the mirror's first %d positions equal the prompt's" % (r, frm, frm)
                    for r in range(4)]
            continue
        out.append(st(req, frm, note='; the audit'))
        for r in range(4):
            if skip == (req, r):
                continue
            if zero and (req, r) == (3, 2):
                out.append("pmirror-audit: req 3 rank 2 slot 0: a tail from %d: the mirror's first 0 positions equal the prompt's" % frm)
            elif kind and (req, r) == (3, 1):
                out.append(au(req, r, frm, kind=kind))
            elif swap and (req, r) == (3, 2):  # rank 2: request 2's line twice, none for request 3 (the same position)
                out.append(au(2, r, frm))
            else:
                out.append(au(req, r, frm))
    return out


CASES = [  # name, mode, files (lists of lines), the exit it must give, RED (8aa2c0d's script gives another)
    ('off: every prompt from 0', 'off', [[st(1, 0), st(2, 0), st(3, 0)]], 0, False),
    ('off: a tail with the switch off', 'off', [[st(1, 0), st(2, 4797)]], 1, True),
    ('on: tails sent', 'on', [[st(1, 0), st(2, 4797), st(3, 4500)]], 0, False),
    ('on: no tail sent', 'on', [[st(1, 0), st(2, 0)]], 1, True),
    ('on: a rank\'s record differed', 'on', [[st(1, 0), 'pmirror: slot 0: the prompt\'s tail from 4797 is for mirrors that hold set 1; '
                                              'rank 2\'s record is set 0, 0 positions: the whole prompt goes', st(2, 0, note='; a rank\'s record of the slot differed')]], 1, True),
    ('audit: every rank equal, one line a tail', 'audit', [audit_log()], 0, False),
    ('audit: rank 3\'s line of a tail missing', 'audit', [audit_log(skip=(3, 3))], 1, True),
    ('audit: a 0-position audit', 'audit', [audit_log(zero=True)], 1, True),
    ('audit: an EMPTY audit', 'audit', [audit_log(kind='EMPTY')], 1, True),
    ('audit: a DIFFERS line', 'audit', [audit_log(kind='DIFFERS')], 1, True),  # RED: 8aa2c0d's regex does not read a line with req
    ('audit: the whole prompt sent (8aa2c0d\'s engine)', 'audit', [audit_log(whole=True)], 1, True),
    ('audit: no tail at all', 'audit', [[st(1, 0), st(2, 0)]], 1, True),
    ('audit: two tails from one position, rank 2 has one request\'s line twice and none of the other\'s', 'audit',
     [audit_log(same_from=True, swap=True)], 1, True),
    ('audit: two tails from one position, every line there', 'audit', [audit_log(same_from=True)], 0, False),
    ('audit: lines that name no request (an engine before H9)', 'audit',
     [[l.replace('pmirror-audit: req 2 ', 'pmirror-audit: ').replace('pmirror-audit: req 3 ', 'pmirror-audit: ') for l in audit_log()]], 1, True),
    ('audit: ranks 1-3 in another file', 'audit', [[l for l in audit_log() if 'rank 1 ' not in l and 'rank 2 ' not in l and 'rank 3 ' not in l],
                                                   [l for l in audit_log() if 'rank 1 ' in l or 'rank 2 ' in l or 'rank 3 ' in l]], 0, True),
    ('audit: only rank 0\'s file given', 'audit', [[l for l in audit_log() if 'rank 1 ' not in l and 'rank 2 ' not in l and 'rank 3 ' not in l]], 1, True),
]


def main():
    help_ = subprocess.run([sys.executable, '-I', SCRIPT, 'log', '-h'], capture_output=True, text=True).stdout
    modes = '--mode' in help_  # 8aa2c0d's script has no --mode: it is called as it was then (one file)
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        for i, (name, mode, files, want, red) in enumerate(CASES):
            paths = []
            for j, lines in enumerate(files):
                p = os.path.join(d, 'c%d-%d.log' % (i, j))
                with open(p, 'w') as f:
                    f.write('\n'.join(lines) + '\n')
                paths.append(p)
            cmd = [sys.executable, '-I', SCRIPT, 'log'] + (['--mode', mode] if modes else []) + paths
            got = subprocess.run(cmd, capture_output=True, text=True).returncode
            ok = got == want
            bad += not ok
            print('%s %s%s: exit %d, must be %d' % ('ok  ' if ok else 'FAIL', 'RED ' if red else '', name, got, want))
    print('%d cases, %d failed' % (len(CASES), bad))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()

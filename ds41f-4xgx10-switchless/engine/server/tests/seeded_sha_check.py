#!/usr/bin/env python3
"""The serve-path exactness check (WIDE-DESIGN 14.11, test 1): the seeded bench's replies of a run against a reference run's, by sha256.
Both files are the bench's texts.txt: one line a reply, "<seed> <user index> <sha256> <first token s> <gap s> <end s>" (records/seeded-1204/arm-comb2/texts.txt
is the head's). A reply is equal when the same (seed, index) has the same sha256 in both. One line a seed: "N of M identical"; a seed of the reference
that the run lacks, or a reply missing, counts as different. Exit 1 when any reply differs (the verdict is also printed: read the line, not the code).
  seeded_sha_check.py REF_TEXTS RUN_TEXTS [--users 24 32 ...]   (--users: only the seeds whose reply count is one of these)"""
import argparse
import collections
import sys

ap = argparse.ArgumentParser()
ap.add_argument('ref')
ap.add_argument('run')
ap.add_argument('--users', type=int, nargs='*', default=[])
a = ap.parse_args()


def load(p):
    d = collections.OrderedDict()
    for line in open(p):
        f = line.split()
        if len(f) >= 3 and f[0].isdigit() and f[1].isdigit():
            d.setdefault(int(f[0]), {})[int(f[1])] = f[2]
    return d


ref, run = load(a.ref), load(a.run)
bad = total = 0
for seed, texts in ref.items():
    if a.users and len(texts) not in a.users:
        continue
    got = run.get(seed)
    if got is None:
        print('seed %d (%d users): not in the run' % (seed, len(texts)))
        bad += len(texts)
        total += len(texts)
        continue
    same = sum(1 for i, h in texts.items() if got.get(i) == h)
    print('seed %d (%d users): %d of %d identical to the reference' % (seed, len(texts), same, len(texts)))
    bad += len(texts) - same
    total += len(texts)
print('%s: %d of %d replies identical to the reference' % ('PASS' if total and not bad else 'FAIL', total - bad, total))
sys.exit(1 if bad or not total else 0)

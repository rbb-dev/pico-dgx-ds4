"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b>   (a = reference)
"""
import argparse
import json

import numpy as np


def lsm(x):
    """Log-softmax along the last axis."""
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_runs(a_dir, b_dir):
    """Load run a's manifest and both runs' logits, aligned on the last n rows."""
    ma = json.load(open(f"{a_dir}/manifest.json"))
    A = np.load(f"{a_dir}/logits_full.npy").astype(np.float64)
    B = np.load(f"{b_dir}/logits_full.npy").astype(np.float64)
    n = min(len(A), len(B))
    A, B = A[-n:], B[-n:]
    return ma["L"], ma["n_prompt"], A, B


def compare_rows(label, rows, first, la, lb, top):
    """Print per-position agreement/drift stats for the given absolute positions."""
    agree, d5, kl, clear, near = 0, [], [], [], 0
    for p in rows:
        a, b = la[p - first], lb[p - first]
        oa, ob = np.argsort(-a)[:top], np.argsort(-b)[:2]
        d5.extend(np.abs(b[oa] - a[oa]))
        pa = np.exp(a)
        kl.append(float((pa * (a - b)).sum()))
        if oa[0] == ob[0]:
            agree += 1
        else:
            ma_, mb_ = a[oa[0]] - a[ob[0]], b[ob[0]] - b[oa[0]]
            if ma_ > 1.0 and mb_ > 1.0:
                clear.append((p, int(oa[0]), int(ob[0]), round(float(ma_), 3), round(float(mb_), 3)))
            else:
                near += 1
    d5 = np.array(d5)
    print(f"{label}: {len(rows)} rows, argmax agree {agree}/{len(rows)} (near-tie flips {near}, "
          f"clear flips {len(clear)}); |d logprob| over a's top-{top}: mean {d5.mean():.4f} median "
          f"{np.median(d5):.4f} p95 {np.percentile(d5, 95):.4f} max {d5.max():.4f}; "
          f"KL(a||b) mean {np.mean(kl):.5f} max {np.max(kl):.4f}")
    for c in clear:
        print("  clear flip (pos, a_top, b_top, a_margin, b_margin):", c)


def compare(a_dir, b_dir, top=5):
    """Compare run a (reference) against run b, printing per-range stats."""
    L, n_prompt, A, B = load_runs(a_dir, b_dir)
    n = len(A)
    first = L - n

    la, lb = lsm(A), lsm(B)
    for label, lo in (("all positions", first),
                      ("completion positions", max(first, n_prompt - 1))):
        rows = list(range(lo, L - 1))
        compare_rows(label, rows, first, la, lb, top)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Compare two golden runs' next-token distributions position by position.")
    ap.add_argument("run_a", help="reference run directory")
    ap.add_argument("run_b", help="run directory to compare against the reference")
    ap.add_argument("--top", type=int, default=5,
                    help="size of a's top-N used for the |d logprob| stats (default: 5)")
    args = ap.parse_args(argv)
    if args.top < 1:
        ap.error("--top must be >= 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    compare(args.run_a, args.run_b, args.top)


if __name__ == "__main__":
    main()

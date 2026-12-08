"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b> [--top N]   (a = reference)
"""
import argparse
import json

import numpy as np


def lsm(x):
    """Log-softmax over the last axis."""
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_run(run_dir):
    """Load a run's manifest and its logits_full as float64."""
    with open(f"{run_dir}/manifest.json") as f:
        manifest = json.load(f)
    logits = np.load(f"{run_dir}/logits_full.npy").astype(np.float64)
    return manifest, logits


def align(A, B):
    """Trim both runs to their common (most recent) length; return (A, B, n)."""
    n = min(len(A), len(B))
    return A[-n:], B[-n:], n


def compare_positions(la, lb, first, L, n_prompt, top=5):
    """Compare aligned log-prob rows and print per-range stats plus clear flips."""
    for label, lo in (("all positions", first), ("completion positions", max(first, n_prompt - 1))):
        agree, d5, kl, clear, near = 0, [], [], [], 0
        rows = list(range(lo, L - 1))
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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare two golden runs' next-token distributions.")
    ap.add_argument("run_a", help="reference run directory")
    ap.add_argument("run_b", help="run directory to compare against the reference")
    ap.add_argument("--top", type=int, default=5,
                    help="compare the reference's top-N logprobs (default: 5)")
    args = ap.parse_args(argv)
    if args.top < 1:
        ap.error("--top must be >= 1")

    ma, A = load_run(args.run_a)
    _, B = load_run(args.run_b)
    A, B, n = align(A, B)
    L, n_prompt = ma["L"], ma["n_prompt"]
    first = L - n

    compare_positions(lsm(A), lsm(B), first, L, n_prompt, args.top)


if __name__ == "__main__":
    main()

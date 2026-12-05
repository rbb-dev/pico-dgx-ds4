"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b> [--top N]   (a = reference)
"""
import argparse
import json

import numpy as np

# Rank of b used for the argmax / flip check (b's top-1 is index 0).
B_TOP = 2


def lsm(x):
    """Log-softmax over the last axis."""
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_run(run_dir):
    """Load a run's manifest and logits as float64."""
    with open(f"{run_dir}/manifest.json") as f:
        manifest = json.load(f)
    logits = np.load(f"{run_dir}/logits_full.npy").astype(np.float64)
    return manifest, logits


def compare(la, lb, first, L, n_prompt, top=5):
    """Print agreement / logprob / KL stats for each position range."""
    for label, lo in (("all positions", first), ("completion positions", max(first, n_prompt - 1))):
        agree, d5, kl, clear, near = 0, [], [], [], 0
        rows = list(range(lo, L - 1))
        for p in rows:
            a, b = la[p - first], lb[p - first]
            oa, ob = np.argsort(-a)[:top], np.argsort(-b)[:B_TOP]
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a", help="reference run directory")
    ap.add_argument("run_b", help="run directory to compare against the reference")
    ap.add_argument("--top", type=int, default=5, help="rank for the top-N logprob delta (default: 5)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ma, A = load_run(args.run_a)
    _, B = load_run(args.run_b)
    n = min(len(A), len(B))
    A, B = A[-n:], B[-n:]
    L, n_prompt = ma["L"], ma["n_prompt"]
    first = L - n

    la, lb = lsm(A), lsm(B)
    compare(la, lb, first, L, n_prompt, top=args.top)


if __name__ == "__main__":
    main()

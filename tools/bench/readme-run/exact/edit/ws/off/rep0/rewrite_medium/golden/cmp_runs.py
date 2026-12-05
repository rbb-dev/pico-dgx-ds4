"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b> [--top 5]   (a = reference)
"""
import argparse
import json

import numpy as np


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_run(run_dir):
    manifest = json.load(open(f"{run_dir}/manifest.json"))
    logits = np.load(f"{run_dir}/logits_full.npy").astype(np.float64)
    return manifest, logits


def compare_rows(la, lb, rows, first, top):
    """Compare aligned log-prob rows for `rows`; returns the printed summary pieces."""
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
    return agree, np.array(d5), kl, clear, near


def report(label, lo, L, la, lb, first, top):
    rows = list(range(lo, L - 1))
    agree, d5, kl, clear, near = compare_rows(la, lb, rows, first, top)
    print(f"{label}: {len(rows)} rows, argmax agree {agree}/{len(rows)} (near-tie flips {near}, "
          f"clear flips {len(clear)}); |d logprob| over a's top-{top}: mean {d5.mean():.4f} median "
          f"{np.median(d5):.4f} p95 {np.percentile(d5, 95):.4f} max {d5.max():.4f}; "
          f"KL(a||b) mean {np.mean(kl):.5f} max {np.max(kl):.4f}")
    for c in clear:
        print("  clear flip (pos, a_top, b_top, a_margin, b_margin):", c)


def compare_runs(a_dir, b_dir, top=5):
    ma, A = load_run(a_dir)
    _, B = load_run(b_dir)
    n = min(len(A), len(B))
    A, B = A[-n:], B[-n:]
    L, n_prompt = ma["L"], ma["n_prompt"]
    first = L - n

    la, lb = lsm(A), lsm(B)
    report("all positions", first, L, la, lb, first, top)
    report("completion positions", max(first, n_prompt - 1), L, la, lb, first, top)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare two golden runs' next-token distributions (logits_full) "
                    "position by position. Run a is the reference."
    )
    parser.add_argument("run_a", help="reference run directory")
    parser.add_argument("run_b", help="run directory to compare against run_a")
    parser.add_argument("--top", type=int, default=5,
                        help="number of top tokens to measure |d logprob| over (default: 5)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    compare_runs(args.run_a, args.run_b, args.top)


if __name__ == "__main__":
    main()

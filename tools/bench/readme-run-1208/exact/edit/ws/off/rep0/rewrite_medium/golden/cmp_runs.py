"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b>   (a = reference)
"""
import argparse
import json

import numpy as np


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_runs(a_dir, b_dir):
    ma = json.load(open(f"{a_dir}/manifest.json"))
    A = np.load(f"{a_dir}/logits_full.npy").astype(np.float64)
    B = np.load(f"{b_dir}/logits_full.npy").astype(np.float64)
    n = min(len(A), len(B))
    A, B = A[-n:], B[-n:]
    return ma, A, B


def compare_positions(la, lb, first, L, top):
    """Compare log-softmax arrays `la`/`lb` for positions first..L-2.

    `la`/`lb` are indexed from 0 == position `first`.
    """
    agree, d5, kl, clear, near = 0, [], [], [], 0
    rows = list(range(first, L - 1))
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
    return rows, agree, np.array(d5), kl, clear, near


def report(label, la, lb, first, L, n_prompt, top):
    lo = first if label == "all positions" else max(first, n_prompt - 1)
    rows, agree, d5, kl, clear, near = compare_positions(la, lb, lo, L, top)
    print(f"{label}: {len(rows)} rows, argmax agree {agree}/{len(rows)} (near-tie flips {near}, "
          f"clear flips {len(clear)}); |d logprob| over a's top-{top}: mean {d5.mean():.4f} median "
          f"{np.median(d5):.4f} p95 {np.percentile(d5, 95):.4f} max {d5.max():.4f}; "
          f"KL(a||b) mean {np.mean(kl):.5f} max {np.max(kl):.4f}")
    for c in clear:
        print("  clear flip (pos, a_top, b_top, a_margin, b_margin):", c)


def main():
    ap = argparse.ArgumentParser(
        description="Compare two golden runs' next-token distributions (logits_full).")
    ap.add_argument("run_a", help="reference run directory")
    ap.add_argument("run_b", help="run directory to compare against the reference")
    ap.add_argument("--top", type=int, default=5,
                    help="number of top tokens for the |d logprob| statistic (default: 5)")
    args = ap.parse_args()

    ma, A, B = load_runs(args.run_a, args.run_b)
    L, n_prompt = ma["L"], ma["n_prompt"]
    first = L - len(A)

    la, lb = lsm(A), lsm(B)
    report("all positions", la, lb, first, L, n_prompt, args.top)
    report("completion positions", la, lb, first, L, n_prompt, args.top)


if __name__ == "__main__":
    main()

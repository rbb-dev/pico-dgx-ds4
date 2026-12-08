"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b>   (a = reference)
"""
import argparse
import json

import numpy as np


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_logits(run_dir):
    return np.load(f"{run_dir}/logits_full.npy").astype(np.float64)


def load_manifest(run_dir):
    with open(f"{run_dir}/manifest.json") as f:
        return json.load(f)


def compare(a_dir, b_dir, top=5):
    ma = load_manifest(a_dir)
    A = load_logits(a_dir)
    B = load_logits(b_dir)
    n = min(len(A), len(B))
    A, B = A[-n:], B[-n:]
    L, n_prompt = ma["L"], ma["n_prompt"]
    first = L - n

    la, lb = lsm(A), lsm(B)
    for label, lo in (("all positions", first),
                      ("completion positions", max(first, n_prompt - 1))):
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
                    clear.append((p, int(oa[0]), int(ob[0]),
                                  round(float(ma_), 3), round(float(mb_), 3)))
                else:
                    near += 1
        d5 = np.array(d5)
        print(f"{label}: {len(rows)} rows, argmax agree {agree}/{len(rows)} "
              f"(near-tie flips {near}, clear flips {len(clear)}); "
              f"|d logprob| over a's top-{top}: mean {d5.mean():.4f} median "
              f"{np.median(d5):.4f} p95 {np.percentile(d5, 95):.4f} max {d5.max():.4f}; "
              f"KL(a||b) mean {np.mean(kl):.5f} max {np.max(kl):.4f}")
        for c in clear:
            print("  clear flip (pos, a_top, b_top, a_margin, b_margin):", c)


def main():
    ap = argparse.ArgumentParser(
        description="Compare two golden runs' next-token distributions "
                    "(logits_full) position by position.")
    ap.add_argument("run_a", help="reference run directory")
    ap.add_argument("run_b", help="run directory to compare against the reference")
    ap.add_argument("--top", type=int, default=5,
                    help="number of top tokens to report |d logprob| over (default: 5)")
    args = ap.parse_args()
    compare(args.run_a, args.run_b, top=args.top)


if __name__ == "__main__":
    main()

"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b> [--top N]   (a = reference)
"""
import argparse
import json

import numpy as np


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_run(run_dir):
    with open(f"{run_dir}/manifest.json") as f:
        manifest = json.load(f)
    logits = np.load(f"{run_dir}/logits_full.npy").astype(np.float64)
    return manifest, logits


def compare_positions(label, la, lb, rows, first, top):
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


def compare_runs(a_dir, b_dir, top=5):
    ma, A = load_run(a_dir)
    _, B = load_run(b_dir)
    n = min(len(A), len(B))
    A, B = A[-n:], B[-n:]
    L, n_prompt = ma["L"], ma["n_prompt"]
    first = L - n

    la, lb = lsm(A), lsm(B)
    for label, lo in (("all positions", first),
                      ("completion positions", max(first, n_prompt - 1))):
        compare_positions(label, la, lb, list(range(lo, L - 1)), first, top)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a", help="reference run directory")
    ap.add_argument("run_b", help="run directory to compare against")
    ap.add_argument("--top", type=int, default=5,
                    help="top-k used for the |d logprob| statistic (default: 5)")
    args = ap.parse_args(argv)
    compare_runs(args.run_a, args.run_b, top=args.top)


if __name__ == "__main__":
    main()

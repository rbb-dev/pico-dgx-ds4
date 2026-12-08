"""Compare two golden runs' next-token distributions (logits_full) position by position.

  cmp_runs.py <run_a> <run_b>   (a = reference)
"""
import argparse
import json

import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Compare two golden runs' next-token distributions position by position."
    )
    p.add_argument("run_a", help="reference run directory (contains manifest.json, logits_full.npy)")
    p.add_argument("run_b", help="run directory to compare against the reference")
    p.add_argument(
        "--top", type=int, default=5,
        help="number of top tokens used for the |d logprob| spread (default: 5)",
    )
    return p.parse_args(argv)


def load_run(run_dir):
    manifest = json.load(open(f"{run_dir}/manifest.json"))
    logits = np.load(f"{run_dir}/logits_full.npy").astype(np.float64)
    return manifest, logits


def log_softmax(x):
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def compare_rows(la, lb, rows, first, top):
    """Compare positions `rows` (absolute indices into the full run) and return stats."""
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
    return {
        "n_rows": len(rows),
        "agree": agree,
        "d5": d5,
        "kl": kl,
        "clear": clear,
        "near": near,
    }


def print_stats(label, stats, top):
    d5, kl = stats["d5"], stats["kl"]
    n_rows = stats["n_rows"]
    print(f"{label}: {n_rows} rows, argmax agree {stats['agree']}/{n_rows} (near-tie flips "
          f"{stats['near']}, clear flips {len(stats['clear'])}); |d logprob| over a's top-{top}: "
          f"mean {d5.mean():.4f} median {np.median(d5):.4f} p95 {np.percentile(d5, 95):.4f} "
          f"max {d5.max():.4f}; KL(a||b) mean {np.mean(kl):.5f} max {np.max(kl):.4f}")
    for c in stats["clear"]:
        print("  clear flip (pos, a_top, b_top, a_margin, b_margin):", c)


def main(argv=None):
    args = parse_args(argv)
    top = args.top

    ma, A = load_run(args.run_a)
    _, B = load_run(args.run_b)

    n = min(len(A), len(B))
    A, B = A[-n:], B[-n:]
    L, n_prompt = ma["L"], ma["n_prompt"]
    first = L - n

    la, lb = log_softmax(A), log_softmax(B)
    for label, lo in (("all positions", first), ("completion positions", max(first, n_prompt - 1))):
        rows = list(range(lo, L - 1))
        stats = compare_rows(la, lb, rows, first, top)
        print_stats(label, stats, top)


if __name__ == "__main__":
    main()

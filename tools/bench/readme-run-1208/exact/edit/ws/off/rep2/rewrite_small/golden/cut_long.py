"""long.tokens.json minus the json task (tokens 566..12902): the same textwrap/heapq/DESIGN.md content
~12.3k tokens earlier, to tell content from context length. Optionally only its first N tokens.

  python3 golden/cut_long.py golden/long.tokens.json golden/long-cut.tokens.json           (16,152 tokens)
  python3 golden/cut_long.py golden/long.tokens.json golden/long-cut5120.tokens.json 5120  (collapse ~4,527)
"""
import argparse
import json

LO, HI = 566, 12903


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", help="input tokens json")
    p.add_argument("out", help="output tokens json")
    p.add_argument("n", nargs="?", type=int, default=None, help="keep only the first N tokens")
    a = p.parse_args()

    with open(a.src) as f:
        t = json.load(f)["tokens"]
    cut = t[:LO] + t[HI:]
    if a.n is not None:
        cut = cut[: a.n]
    with open(a.out, "w") as f:
        json.dump({"tokens": cut, "n_prompt": len(cut), "text": f"long.tokens.json with tokens {LO}..{HI - 1} removed, "
                   f"first {len(cut)}", "shift": HI - LO}, f)
    print(len(t), "->", len(cut))


if __name__ == "__main__":
    main()

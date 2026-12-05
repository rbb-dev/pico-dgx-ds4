"""long.tokens.json minus the json task (tokens 566..12902): the same textwrap/heapq/DESIGN.md content
~12.3k tokens earlier, to tell content from context length. Optionally only its first N tokens.

  python3 golden/cut_long.py golden/long.tokens.json golden/long-cut.tokens.json           (16,152 tokens)
  python3 golden/cut_long.py golden/long.tokens.json golden/long-cut5120.tokens.json -n 5120  (collapse ~4,527)
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description="Remove the json task (tokens 566..12902) from long.tokens.json.")
    p.add_argument("src", help="input .tokens.json file")
    p.add_argument("out", help="output .tokens.json file")
    p.add_argument("-n", type=int, default=None, help="keep only the first N tokens of the cut")
    args = p.parse_args()

    with open(args.src) as f:
        t = json.load(f)["tokens"]

    cut = t[:566] + t[12903:]
    if args.n is not None:
        cut = cut[: args.n]

    with open(args.out, "w") as f:
        json.dump({"tokens": cut, "n_prompt": len(cut), "text": f"long.tokens.json with tokens 566..12902 removed, "
                   f"first {len(cut)}", "shift": 12903 - 566}, f)

    print(len(t), "->", len(cut))


if __name__ == "__main__":
    main()

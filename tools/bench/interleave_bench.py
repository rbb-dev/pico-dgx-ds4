#!/usr/bin/env python3
"""A long cold prompt arriving while other sessions generate, through an OpenAI-compatible endpoint (stdlib only).

S decoders start (the bench's coding prompts, a random prefix each, greedy, thinking off, up to --dec-tokens each);
after --lead-s the long prompt arrives (a cold document of --long-k thousand tokens from ds41f-4xgx10-switchless/bench/bench.py's
make_doc, its own random prefix, 32 output tokens), and from then on a short prompt every --short-every-s seconds
until the long prompt's first token. Reports, per long prompt: its time to first token; the decoders' tokens/s over
the long prompt's read (its arrival to its first token) and their longest silence in that span; every short prompt's
time to first token (median, slowest).

  interleave_bench.py --url http://HOST:8000/v1 --key-file F --model M --bench-dir DIR [--long-k 200,1000] [--out J]
"""
import argparse, hashlib, json, os, random, statistics, sys, threading, time, urllib.request

CODE = ["Write a Python LRU cache class with get/put, type hints, docstrings and unit tests.",
        "Write a Rust function that parses a CSV line with quoted fields, plus tests.",
        "Implement Dijkstra's algorithm in TypeScript with a binary heap, with comments.",
        "Write a Go HTTP server with graceful shutdown, a /health route and middleware for request logging."]
SHORT = "Explain how a refrigerator works, in plain language, with a few paragraphs."


def stream(a, prompt, max_tokens, rec):
    """POST one streamed chat request; append (time, n_text_chunks) to rec['t'] for every content chunk."""
    body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0.0, "stream": True, "chat_template_kwargs": {"thinking": False}}).encode()
    req = urllib.request.Request(a.url.rstrip('/') + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + a.key})
    rec['sent'] = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                if rec.get('stop'):
                    break
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                ch = json.loads(line[5:]).get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    rec['t'].append(time.time())
                    rec.setdefault('txt', []).append(ch[0]["delta"]["content"])
    except Exception as e:  # a decoder cut off when the run ends is expected
        rec['err'] = str(e)[:200]
    rec['done'] = time.time()


def answering_silences(decs, t_arr, span_end):
    """Per decoder: when its answer ended inside the span (None if it was still answering at the span's end) and its
    longest silence counted only while it was answering (None if it ended before the long prompt arrived). A decoder
    that has finished is not silent: decoders_longest_silence_s counts that time, this does not."""
    ended, live = [], []
    for d in decs:
        done = d.get('done')
        e = done if done is not None and done < span_end else None
        end = e if e is not None else span_end
        ended.append(e)
        if end <= t_arr:
            live.append(None)
            continue
        edge = [t_arr] + [t for t in d['t'] if t_arr <= t <= end] + [end]
        live.append(max(b - a_ for a_, b in zip(edge, edge[1:])))
    return ended, live


def one(a, long_k, make_doc):
    decs = [{'t': []} for _ in range(a.decoders)]
    th = [threading.Thread(target=stream, args=(a, "[%08x] " % random.getrandbits(32) + CODE[i % len(CODE)],
                                                a.dec_tokens, decs[i]), daemon=True) for i in range(a.decoders)]
    for t in th:
        t.start()
    time.sleep(a.lead_s)
    doc = make_doc(int(long_k * 1000 * 3.6), seed=random.getrandbits(31))
    longr = {'t': []}
    lt = threading.Thread(target=stream, args=(a, "[%08x] Summarise this file in one sentence.\n\n" % random.getrandbits(32)
                                               + doc, 32, longr), daemon=True)
    lt.start()
    shorts = []
    while not longr['t'] and lt.is_alive():
        s = {'t': []}
        threading.Thread(target=stream, args=(a, "[%08x] " % random.getrandbits(32) + SHORT, 32, s), daemon=True).start()
        shorts.append(s)
        time.sleep(a.short_every_s)
    lt.join()
    t_arr, t_first = longr['sent'], (longr['t'][0] if longr['t'] else None)
    for d in decs:
        d['stop'] = True
    time.sleep(2)
    span_end = t_first or time.time()
    rates, gaps = [], []
    for d in decs:
        ts = [t for t in d['t'] if t_arr <= t <= span_end]
        rates.append(len(ts) / max(1e-6, span_end - t_arr))
        edge = [t_arr] + ts + [span_end]
        gaps.append(max(b - a_ for a_, b in zip(edge, edge[1:])))
    ended, live = answering_silences(decs, t_arr, span_end)
    sttft = [s['t'][0] - s['sent'] for s in shorts if s['t']]
    return {"long_k": long_k, "decoders": a.decoders, "long_ttft_s": (t_first - t_arr) if t_first else None,
            "decoders_chunks_per_s_during": [round(r, 1) for r in rates],
            "decoders_longest_silence_s": [round(g, 2) for g in gaps],
            "decoders_answer_ended_s": [None if e is None else round(e - t_arr, 2) for e in ended],
            "decoders_longest_silence_answering_s": [None if g is None else round(g, 2) for g in live],
            "decoders_chunk_times_s": [[round(t - t_arr, 3) for t in d['t']] for d in decs],
            "short_ttft_s": [round(x, 2) for x in sttft], "short_sent": len(shorts),
            "short_ttft_median_s": round(statistics.median(sttft), 2) if sttft else None,
            "short_ttft_max_s": round(max(sttft), 2) if sttft else None, "long_err": longr.get('err'),
            # the long prompt's reply (greedy, 32 tokens): equal across runs on the same seed when the piece size leaves the bits alone
            "long_reply_sha256": hashlib.sha256("".join(longr.get('txt', [])).encode()).hexdigest()[:16]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench-dir", required=True, help="the folder of ds41f-4xgx10-switchless/bench/bench.py (its make_doc)")
    ap.add_argument("--long-k", default="200,1000")
    ap.add_argument("--decoders", type=int, default=4)
    ap.add_argument("--dec-tokens", type=int, default=16384)
    ap.add_argument("--lead-s", type=float, default=8)
    ap.add_argument("--short-every-s", type=float, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.key = open(a.key_file).read().strip()
    sys.path.insert(0, a.bench_dir)
    from bench import make_doc  # noqa: E402  the bench's document generator, so every run reads the same kind of text
    if os.environ.get("BENCH_SEED"):  # seeded texts: every run draws the same prefixes and the same document (tools/bench/readme-bench.sh sets it)
        random.seed(int(os.environ["BENCH_SEED"]))
    res = []
    for k in [float(x) for x in a.long_k.split(",")]:
        r = one(a, k, make_doc)
        res.append(r)
        print(f"long {k:g}K: first token {r['long_ttft_s']:.1f} s; decoders {r['decoders_chunks_per_s_during']} chunks/s, "
              f"longest silence {max(r['decoders_longest_silence_s']):.2f} s, while answering "
              f"{max([g for g in r['decoders_longest_silence_answering_s'] if g is not None], default=0):.2f} s, answers ended "
              f"{r['decoders_answer_ended_s']} s; short prompts ({len(r['short_ttft_s'])} of "
              f"{r['short_sent']}) first token median {r['short_ttft_median_s']} s, slowest {r['short_ttft_max_s']} s; long reply {r['long_reply_sha256']}",
              flush=True)
        time.sleep(10)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

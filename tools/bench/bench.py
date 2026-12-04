#!/usr/bin/env python3
"""The bench behind the README numbers. Streams an OpenAI-compatible /v1/chat/completions.

  bench.py URL c1 [RUNS]        one user: RUNS chat + RUNS code requests (default 9), medians
  bench.py URL distinct N       N users at once, a different coding prompt each (N <= 32)
  bench.py URL chat N           N users at once, a different chat prompt each (N <= 32)
  bench.py URL copies N         N users at once, 3 coding prompts repeated

512 output tokens per request, temperature 0, thinking off. BENCH_MAX_TOKENS=N caps a reply at N tokens instead, and BENCH_LONG=1 asks
each CHAT prompt for about 1,500 words, so chat replies run 1-2K tokens as the code prompts' do on their own (a code prompt is never
changed: asking it for words turns code into prose, which drafts worse, and the code test would no longer be the same work). With N users the bench prints, beside the burst (all replies' tokens over
the time from the first submit to the last end), the Token Generation while all N decode: the tokens that arrive between the last user's
first token and the first user's last token, over that window (no prompt reading, no users joining or leaving). Each prompt gets a random prefix so
the prefix cache cannot help. BENCH_SEED=N draws the prefixes from a generator seeded with N, one per request in its
index order, so two runs with the same seed send the same prompts (two builds compared on identical texts); a run's
prefixes still all differ. Unset: a random prefix each request. BENCH_DUMP=FILE appends one line a request: the seed,
its index, the sha256 of its reply text (no text, to show two runs decoded the same texts), then its first token, its
longest gap between two pieces and its end, in seconds from the request's send.
The API key is read from $DSGB10_KEY, or from the file named by
$DSGB10_KEY_FILE. Run it with no other traffic on the endpoint. Chat medians of one build
swing by about +-3 tok/s between runs, so compare builds with many runs.
"""
import hashlib, json, os, random, statistics, sys, threading, time, urllib.request

URL, MODE = sys.argv[1], sys.argv[2]
ARG = int(sys.argv[3]) if len(sys.argv) > 3 else 9
MODEL = os.environ.get("DSGB10_MODEL", "deepseek-v4.1-flash")
SEED = os.environ.get("BENCH_SEED")
MAXTOK = int(os.environ.get("BENCH_MAX_TOKENS", "512"))
LONG = " Answer in about 1,500 words." if os.environ.get("BENCH_LONG") else ""
RNG = random.Random(int(SEED)) if SEED else random
DUMP = os.environ.get("BENCH_DUMP")
KEY = os.environ.get("DSGB10_KEY") or (
    open(os.path.expanduser(os.environ["DSGB10_KEY_FILE"])).read().strip() if os.environ.get("DSGB10_KEY_FILE") else "")

CHAT = ["Explain how a refrigerator works, in plain language, with a few paragraphs.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Compare the Roman and Han empires: government, economy, military, legacy.",
        "Explain how vaccines train the immune system, for a curious teenager.",
        "Write a letter from a ship's captain in 1850 to her family, describing a storm at sea.",
        "Describe the water cycle and how climate change affects it, in several paragraphs.",
        "Explain how a bill becomes law in a parliamentary system, step by step.",
        "Write a short story about a robot gardener who learns the names of flowers.",
        "Explain why the sky is blue and sunsets are red, without equations.",
        "Give practical advice for someone starting to run, from the first week to a 10 km race.",
        "Describe daily life in a medieval European village through the seasons of one year.",
        "Explain how compound interest works, with a worked example and common mistakes.",
        "Write a short story about two strangers who share an umbrella at a bus stop.",
        "Explain how the internet routes a message from one computer to another across the world.",
        "Compare cats and dogs as pets: temperament, care, cost and lifespan.",
        "Describe the life cycle of a star, from a gas cloud to its end, in plain language.",
        "Explain the causes of the First World War and how they interacted.",
        "Write a travel guide for a weekend in Kyoto: what to see, eat and avoid.",
        "Explain how bread rises and what each ingredient does, for a home baker.",
        "Write a short story about a child who discovers a hidden door in a library.",
        "Explain how batteries store and release energy, and why they wear out.",
        "Describe how coral reefs form, why they matter and what threatens them.",
        "Give advice on preparing for a job interview, from research to follow-up.",
        "Explain the difference between weather and climate, with everyday examples.",
        "Write a short story about an old musician playing one last concert in a small town.",
        "Explain how the human eye sees colour and why some people are colour-blind.",
        "Describe the history of the printing press and how it changed Europe.",
        "Explain how earthquakes happen and how buildings are designed to survive them.",
        "Write a short story about a mapmaker who charts an island that keeps changing shape.",
        "Explain how a jet engine works, in plain language, from intake to exhaust.",
        "Compare living in a big city and in the countryside: work, cost, health and community.",
        "Explain how tides work and why there are two high tides a day in most places."]
CODE = ["Write a Python LRU cache class with get/put, type hints, docstrings and unit tests.",
        "Write a Rust function that parses a CSV line with quoted fields, plus tests.",
        "Implement Dijkstra's algorithm in TypeScript with a binary heap, with comments.",
        "Write a Go HTTP server with graceful shutdown, a /health route and middleware for request logging.",
        "Implement a thread-safe bounded blocking queue in Java with put/take and timeouts.",
        "Write a C function that reverses a singly linked list in place, plus a small test harness.",
        "Write a SQL schema for a library system (books, members, loans) with indexes and three example queries.",
        "Implement a trie in C++ with insert, search, prefix count and delete.",
        "Write a bash script that rotates log files older than 7 days and compresses them with gzip.",
        "Write a React component in TSX for a paginated, sortable table with a search box.",
        "Implement the A* pathfinding algorithm in Python on a 2D grid with obstacles.",
        "Write a Kotlin data class and repository for a todo app using coroutines and Flow.",
        "Implement a token-bucket rate limiter in Rust that is safe across threads.",
        "Write a Python asyncio web scraper that fetches 50 URLs with a concurrency limit of 5 and retries.",
        "Implement a Swift struct for a matrix with addition, multiplication and transpose, plus tests.",
        "Write a Haskell function for run-length encoding and decoding of strings with QuickCheck properties.",
        "Write a Python CLI tool with argparse that deduplicates files in a directory by content hash.",
        "Implement a min-heap priority queue in C# with generic keys, plus unit tests.",
        "Write a Node.js Express REST API for notes with validation, error handling and tests.",
        "Implement a union-find (disjoint set) structure in Java with path compression and union by rank.",
        "Write a Go program that counts word frequencies across many files concurrently with a worker pool.",
        "Implement an interval tree in Python that answers overlap queries, with tests.",
        "Write a Rust command-line tool that tails a file and prints lines matching a regex.",
        "Implement a simple JSON parser in TypeScript without libraries, with tests.",
        "Write a C++ class for a fixed-size ring buffer that is safe with one producer and one consumer.",
        "Implement Kruskal's minimum spanning tree in Python with a union-find, plus an example graph.",
        "Write a Ruby class for a bank account with deposits, withdrawals, interest and RSpec tests.",
        "Implement a Bloom filter in Go with configurable size and hash count, plus tests.",
        "Write a PostgreSQL function and trigger that keeps an audit log of row changes on a table.",
        "Implement a markdown-to-HTML converter in Python for headings, lists, links and emphasis.",
        "Write a Scala program that reads a CSV of sales and prints totals by region and month.",
        "Implement an LFU cache in Java with O(1) get and put, plus tests."]


def req(prompt, max_tokens=None, pre=None, idx=None, ts=None, long=False):
    pre = RNG.random() if pre is None else pre
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"[{pre:.8f}] " + prompt + (LONG if long else "")}],
            "max_tokens": MAXTOK if max_tokens is None else max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False}}
    head = {"Content-Type": "application/json"}
    if KEY:
        head["Authorization"] = "Bearer " + KEY
    r = urllib.request.Request(URL, json.dumps(body).encode(), head)
    t0 = time.time(); first = None; n = 0; usage = None; text = []; last = None; gap = 0.0
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                piece = (c.get("delta", {}).get("content") or "") + (c.get("delta", {}).get("reasoning_content") or "")
                if piece:
                    now = time.time(); first = first or now; n += 1; text.append(piece)
                    if ts is not None: ts.append(now)
                    gap = max(gap, now - last) if last else gap; last = now
    t1 = time.time()
    toks = (usage or {}).get("completion_tokens", n)
    if ts is not None: ts.append(toks / max(1, n))  # the tokens a streamed piece carries, on average (the last entry)
    if DUMP and idx is not None:
        with open(DUMP, "a") as f:
            f.write(f"{SEED} {idx} {hashlib.sha256(''.join(text).encode()).hexdigest()} "
                    f"{(first or t1) - t0:.3f} {gap:.3f} {t1 - t0:.3f}\n")
    return toks, (toks - 1) / max(1e-6, t1 - (first or t0))


if MODE in ("distinct", "chat") and ARG > len(CODE if MODE == "distinct" else CHAT):  # each user a different prompt, never one twice
    sys.exit(f"{MODE} {ARG}: only {len(CODE if MODE == 'distinct' else CHAT)} different prompts")
req("hi", 8, pre=0.0 if SEED else None)  # warm (seeded: a fixed prefix, so it draws nothing from the generator)
if MODE == "c1":
    for kind, P in (("chat", CHAT), ("code", CODE[:3])):
        v = [round(req(P[i % 3], idx=f"{kind}{i}", long=kind == "chat")[1], 1) for i in range(ARG)]
        print(f"{kind} 1 user: median {statistics.median(v):.1f} tok/s  {v}", flush=True)
else:
    P = {"distinct": CODE, "chat": CHAT}.get(MODE, CODE[:3])
    res = [0] * ARG
    pres = [RNG.random() for _ in range(ARG)]  # drawn before the threads start, so request i always gets prefix i
    TS = [[] for _ in range(ARG)]  # each user's piece arrival times, then the tokens a piece carries
    def w(i): res[i] = req(P[i % len(P)], pre=pres[i], idx=i, ts=TS[i], long=MODE == "chat")[0]
    th = [threading.Thread(target=w, args=(i,)) for i in range(ARG)]
    t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
    print(f"{MODE} {ARG} users: {sum(res) / wall:.1f} tok/s total  ({sum(res)} tokens in {wall:.1f} s)", flush=True)
    a, b = max(v[0] for v in TS), min(v[-2] for v in TS)  # all ARG decoding: from the last first piece to the first last piece
    inside = sum(v[-1] * sum(1 for x in v[:-1] if a < x <= b) for v in TS)
    print(f"{MODE} {ARG} users: TG {inside / max(1e-6, b - a):.1f} tok/s while all {ARG} decode ({b - a:.1f} s of the {wall:.1f} s run)", flush=True)

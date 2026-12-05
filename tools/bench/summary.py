#!/usr/bin/env python3
"""The README's table from tools/bench/readme-bench.sh runs: one column a run folder, one row a measurement (the median of the
measured runs; the warm runs are not counted). Writes SUMMARY.md beside the first folder's parent and prints it.
  tools/bench/summary.py RUN_DIR [RUN_DIR ...]"""
import json, os, re, statistics, sys

RUNS = sys.argv[1:]


def rd(run, name):
    p = os.path.join(run, name)
    return open(p).read() if os.path.exists(p) else ''


def med(xs):
    return statistics.median(xs) if xs else None


def f1(x):
    return '-' if x is None else f'{x:,.1f}'


def run_rows(d):
    r = {}
    c1 = rd(d, 'c1.txt')
    m = re.search(r'chat 1 user: median ([\d.]+)', c1); r['chat'] = float(m.group(1)) if m else None
    m = re.search(r'code 1 user: median ([\d.]+)', c1); r['code'] = float(m.group(1)) if m else None
    for key, name in (('h12', 'chat12'), ('d12', 'distinct12'), ('h16', 'chat16'), ('d16', 'distinct16'), ('c16', 'copies16'),
                      ('d24', 'distinct24'), ('h32', 'chat32'), ('d32', 'distinct32'), ('c32', 'copies32')):
        texts = [rd(d, f'{name}-{i}.txt') for i in (1, 2, 3)]
        r[key + '_tg'] = med([float(m.group(1)) for t in texts for m in [re.search(r'users: TG ([\d.]+) tok/s while all', t)] if m])
        r[key] = med([float(m.group(1)) for t in texts for m in [re.search(r'users: ([\d.]+) tok/s total', t)] if m])
    r['prefill'] = [(int(t), float(s), float(rate)) for _, t, s, rate in
                    re.findall(r'prefill ~(\w+): prompt_tokens=(\d+) cached=0 total=([\d.]+)s -> (\d+) tok/s', rd(d, 'prefill.txt'))]
    try:
        r['il'] = json.load(open(os.path.join(d, 'interleave.json')))
    except Exception:
        r['il'] = []
    il16 = []
    for i in (1, 2, 3):
        m = re.search(r'long 200K: first token ([\d.]+) s;.*?while answering ([\d.]+) s.*?first token median ([\d.]+) s', rd(d, f'interleave16-{i}.txt'))
        if m: il16.append([float(x) for x in m.groups()])
    r['il16'] = [med([x[k] for x in il16]) for k in range(3)] if il16 else None
    ed, passed = {}, {}
    turns, tasks = os.path.join(d, 'edit', 'turns.jsonl'), os.path.join(d, 'edit', 'tasks.jsonl')
    if os.path.exists(turns):
        for line in open(turns):
            t = json.loads(line)
            e = ed.setdefault(t['thinking'], {'tok': 0, 's': 0.0, 'ttft': [], 'n': 0})
            e['tok'] += t.get('completion_tokens') or 0; e['s'] += t.get('t_end') or 0.0; e['n'] += 1
            if t.get('t_first') is not None: e['ttft'].append(t['t_first'])
    if os.path.exists(tasks):
        for line in open(tasks):
            t = json.loads(line); p = passed.setdefault(t['thinking'], [0, 0]); p[1] += 1; p[0] += bool(t.get('passed'))
    r['edit'] = {k: (v['tok'] / v['s'] if v['s'] else None, med(v['ttft']), v['n'], passed.get(k)) for k, v in ed.items()}
    return r


def main():
    if not RUNS:
        sys.exit(__doc__)
    R = {os.path.basename(os.path.normpath(d)): run_rows(d) for d in RUNS}
    cols = list(R)
    L = ['| measurement | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]

    def row(label, fn):
        cells = [fn(R[c]) for c in cols]
        if any(c != '-' for c in cells):  # a row no run measured is left out
            L.append(f'| {label} | ' + ' | '.join(cells) + ' |')

    row('one user, chat: TG (median of 27, tok/s)', lambda r: f1(r['chat']))
    row('one user, code: TG (median of 27, tok/s)', lambda r: f1(r['code']))
    for key, label in (('h12', '12 users, chat'), ('d12', '12 users, code'), ('h16', '16 users, chat'), ('d16', '16 users, code'),
                       ('c16', '16 users, copies'), ('d24', '24 users, code'), ('h32', '32 users, chat'), ('d32', '32 users, code'),
                       ('c32', '32 users, copies')):
        row(f'{label}: TG while all users decode (median of 3, tok/s)', lambda r, key=key: f1(r[key + '_tg']))
        row(f'{label}: all tokens over the whole run (median of 3, tok/s)', lambda r, key=key: f1(r[key]))
    for i in range(max((len(r['prefill']) for r in R.values()), default=0)):
        row(f'one cold prompt (PP) {i + 1} (tokens: time, tok/s)',
            lambda r, i=i: f"{r['prefill'][i][0]:,}: {r['prefill'][i][1]:.1f} s, {r['prefill'][i][2]:,.0f}" if i < len(r['prefill']) else '-')
    for k in sorted({x['long_k'] for r in R.values() for x in r['il']}):
        def il(r, k=k):
            x = next((y for y in r['il'] if y['long_k'] == k), None)
            if x is None: return '-'
            live = [g for g in x.get('decoders_longest_silence_answering_s') or [] if g is not None]
            return (f"first token {x['long_ttft_s']:.1f} s; the decoders' longest silence while answering {max(live, default=0):.2f} s; "
                    f"short prompts' first token {x['short_ttft_median_s']} s median, {x['short_ttft_max_s']} s slowest")
        row(f'a {k:g}K-token cold prompt arriving beside 4 decoders', il)
    row('a 200K-token cold prompt arriving beside 16 decoders (median of 3)',
        lambda r: '-' if not r['il16'] else (f"first token {r['il16'][0]:.1f} s; the decoders' longest silence while answering "
                                            f"{r['il16'][1]:.2f} s; short prompts' first token {r['il16'][2]:.2f} s median"))
    for mode in sorted({m for r in R.values() for m in r['edit']}):
        def er(r, mode=mode):
            e = r['edit'].get(mode)
            if not e or e[0] is None: return '-'
            return f"{e[0]:.1f} tok/s, first token {e[1]:.2f} s median, {e[2]} turns, tasks passed {e[3][0]}/{e[3][1]}" if e[3] else f"{e[0]:.1f} tok/s"
        row(f'agent edit sessions, thinking {mode}', er)
    text = '\n'.join(L) + '\n'
    open(os.path.join(os.path.dirname(os.path.normpath(RUNS[0])), 'SUMMARY.md'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()

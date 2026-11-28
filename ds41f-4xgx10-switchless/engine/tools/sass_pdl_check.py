#!/usr/bin/env python3
"""No kernel reads before its PDL wait what its PDL predecessor may still be writing.

A kernel launched with PDL starts while the kernel before it runs; `griddepcontrol.wait` (`pdl_wait()`, ACQBULK in the SASS)
is where that kernel's output becomes safe to read. ptxas moves an ld.global.nc (`__ldg`, a `const __restrict__` read) above
the wait when it likes, whatever the source order; the slice-serial GEMV read its tile's scales there and now and then got the
previous call's. So this check reads the SASS (`cuobjdump -sass`) and, for every kernel with a wait, follows each global load
scheduled before it (but the weights' streaming loads, `.NA`) back to the kernel parameters its address comes from. A load that
reaches a parameter holding the predecessor's output fails, unless the kernel's family is on ALLOW with the reason.

Which parameters hold a predecessor's output: the kernels here take them first, at c[0x0][0x380] and 0x388 (the activations
or the tile: x, xq / xs, NormIn's x, G16Args' x, at / sc); FAMILIES names other offsets where a family differs. Parameters
start at 0x380 on this target. The register slice is by name (a .64 / .WIDE / LDC.64 result writes the next register too, an
LDCU.128 the next three); predicates are not followed.

  sass_pdl_check.py OBJECT_OR_SASS [--cuobjdump PATH] [-v]   exit 0 clean, 1 an early read, 2 no kernel with a wait
"""
import argparse
import re
import subprocess
import sys

PRODUCED = {'0x380', '0x388'}  # parameters that hold the predecessor's output, unless FAMILIES says otherwise
# name regex -> its own set (moe.cu's Params: xq 0x380, xs 0x388, idx 0x390, wts 0x398, M, MoeWeights w at 0x3a8 (12 pointers,
# 3 ScaleCodes: to 0x438), hq 0x438, hs 0x440). The up kernels read the norm's xq / xs and the router's idx / wts; the down kernels
# read the up kernel's hq / hs. The down kernels' early reads of idx / wts are not counted: the router finished before the up
# kernel let the down grid start (kernels/moe.cu build_union_w), and they read them with coherent loads.
FAMILIES = {
    r'k_moe_up': {'0x380', '0x388', '0x390', '0x398'},
    r'k_moe_down': {'0x438', '0x440'},
}
ALLOW = {}  # name regex -> why its early reads of those parameters are safe (none today)

ap = argparse.ArgumentParser()
ap.add_argument('path')
ap.add_argument('--cuobjdump', default='/usr/local/cuda/bin/cuobjdump')
ap.add_argument('-v', action='store_true')
a = ap.parse_args()
text = open(a.path, errors='replace').read() if a.path.endswith('.sass') else subprocess.run(
    [a.cuobjdump, '-sass', a.path], capture_output=True, text=True, check=True).stdout

kernels, cur = {}, None
for line in text.splitlines():
    m = re.search(r'Function : (\S+)', line)
    if m:
        cur = m.group(1)
        kernels[cur] = []
    elif cur and re.search(r'/\*[0-9a-f]{4}\*/', line):
        kernels[cur].append(line.split(';')[0].split('*/', 1)[-1].strip())

REG = re.compile(r'\b(U?R\d+)\b')


def dests(ins):
    body = re.sub(r'^@!?U?P\w+\s+', '', ins)
    parts = body.split(None, 1)
    if len(parts) < 2:
        return set(), ''
    op, rest = parts
    if op.startswith(('ST', 'RED', 'ATOM', 'BRA', 'BAR', 'EXIT', 'ISETP', 'FSETP', 'PLOP3', 'BSSY', 'BSYNC')):
        return set(), rest
    first = rest.split(',')[0].strip()
    m = re.match(r'(U?R)(\d+)', first)
    if not m:
        return set(), rest
    w = 4 if ('LDCU.128' in op or 'LDC.128' in op) else 2 if ('.64' in op or '.WIDE' in op) else 1
    return {'%s%d' % (m.group(1), int(m.group(2)) + k) for k in range(w)}, rest[len(rest.split(',')[0]):]


def params_of(ins, idx):
    m = re.search(r'(?:desc\[U?R\d+\])?\[(U?R)(\d+)(?:\.64)?[^\]]*\]\s*$', ins[idx].split(',', 1)[-1])  # the address, not desc[..]
    if not m:
        return set()
    regs = {'%s%d' % (m.group(1), int(m.group(2)) + k) for k in range(2)}
    found = set()
    for j in range(idx - 1, -1, -1):
        d, srcs = dests(ins[j])
        if d & regs:
            regs = (regs - d) | set(REG.findall(srcs))
            found |= set(re.findall(r'c\[0x0\]\[(0x[0-9a-f]+)\]', srcs))
            # an LDCU.128 / LDC.64 of 0x380 reads 0x380 .. 0x38f / 0x387: count the offsets it covers
            m2 = re.search(r'LDCU?\.(64|128)', ins[j])
            if m2:
                for o in re.findall(r'c\[0x0\]\[(0x[0-9a-f]+)\]', srcs):
                    found |= {hex(int(o, 16) + 8 * k) for k in range(int(m2.group(1)) // 64)}
    return found


checked = bad = 0
for name, ins in kernels.items():
    w = next((i for i, x in enumerate(ins) if 'ACQBULK' in x), None)
    if w is None:
        continue
    checked += 1
    produced = next((s for p, s in FAMILIES.items() if re.search(p, name)), PRODUCED)
    hits = []
    for i in range(w):
        if re.search(r'\bLDG\.', ins[i]) and '.NA.' not in ins[i]:
            p = params_of(ins, i) & produced
            if p:
                hits.append('%s <- %s' % (ins[i].split()[1] if ins[i].startswith('@') else ins[i].split()[0], ','.join(sorted(p))))
    if not hits:
        continue
    why = next((r for p, r in ALLOW.items() if re.search(p, name)), None)
    if why:
        if a.v:
            print('allowed  %s: %d (%s)' % (name, len(hits), why))
        continue
    bad += 1
    print('EARLY    %s: reads the predecessor\'s output before its wait: %s' % (name, ' | '.join(hits[:3])))
print('sass_pdl_check: %d kernels with a PDL wait; %d read their predecessor\'s output before it' % (checked, bad))
sys.exit(2 if checked == 0 else 1 if bad else 0)

#!/usr/bin/env python3
"""The 96-row gate's pass line 2: registers, stack and local memory of every kernel instantiation.
usage: wide_res_check.py LIB_OR_OBJECT...   (e.g. build96/kernels/libdsk_kernels.a)
Runs `cuobjdump -res-usage`, prints one line per kernel of the row-group families (k_gemv_fp8_rg, k_gemv_fp8_rs, k_atile_fp8,
k_gemv16_rg, k_gemv16_rgx, k_gemv16_prenorm, k_moe_up_rg, k_moe_down_rg, k_moe_down_ra) and exits 1 when one has more than
255 registers, a stack frame or local memory. The instantiations with 5 and 6 groups are marked WIDE."""
import re, subprocess, sys

FAM = re.compile(r"k_gemv_fp8_rg|k_gemv_fp8_rs|k_atile_fp8|k_gemv16_rg|k_gemv16_rgx|k_gemv16_prenorm|k_moe_up_rg|k_moe_down_rg|k_moe_down_ra")
bad = 0
for path in sys.argv[1:]:
    out = subprocess.run(["cuobjdump", "-res-usage", path], capture_output=True, text=True, check=True).stdout
    name = None
    for line in out.splitlines():
        m = re.match(r"\s*Function (\S+):", line)
        if m:
            name = m.group(1)
            continue
        m = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", line)
        if m and name and FAM.search(name):
            reg, stack, shared, local = map(int, m.groups())
            ok = reg <= 255 and stack == 0 and local == 0
            bad += not ok
            dem = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip() or name
            print(f"{'ok  ' if ok else 'FAIL'} reg {reg:3d} stack {stack} local {local} shared {shared:6d}  {dem[:150]}")
            name = None
sys.exit(1 if bad else 0)

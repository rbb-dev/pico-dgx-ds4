#!/usr/bin/env python3
"""The wide gates' pass line 2 (96 and 128 rows): registers, stack and local memory of every kernel instantiation.
usage: wide_res_check.py LIB_OR_OBJECT...   (e.g. build96/kernels/libdsk_kernels.a)
       wide_res_check.py --selftest         (the rule on made-up lines: exit 0 when every case comes out as it must)
Runs `cuobjdump -res-usage`, prints one line per kernel of the row-group families (k_gemv_fp8_rg, k_gemv_fp8_rs, k_atile_fp8,
k_gemv16_rg, k_gemv16_rgx, k_gemv16_prenorm, k_moe_up_rg, k_moe_down_rg, k_moe_down_ra, and the served 9..16-row down kernel
k_moe_down_t16) and exits 1 when one has more than 255 registers, local memory, or a stack frame. k_moe_down_t16 has a stack frame by
design (the served k_moe_down_r16's, 176 bytes, measured): for it the rule is at most
T16_STACK bytes (a grown frame fails), and its fit is test_kernels nmoe's F2-FIT 5 line (two blocks an SM, no more stack than
k_moe_down_r16). Every other kernel still fails on any stack frame."""
import re, subprocess, sys

FAM = re.compile(r"k_gemv_fp8_rg|k_gemv_fp8_rs|k_atile_fp8|k_gemv16_rg|k_gemv16_rgx|k_gemv16_prenorm|k_moe_up_rg|k_moe_down_rg|k_moe_down_ra|k_moe_down_t16")
T16 = re.compile(r"k_moe_down_t16")
T16_STACK = 176  # bytes: k_moe_down_t16's designed frame (= k_moe_down_r16<8, 4, true>'s)


def judge(name, reg, stack, local):
    """(ok, note) for one instantiation."""
    if T16.search(name):
        ok = reg <= 255 and local == 0 and stack <= T16_STACK
        return ok, "stack: F2-FIT 5's rule (designed frame <= %d B)" % T16_STACK
    return reg <= 255 and stack == 0 and local == 0, ""


def selftest():
    cases = [  # name, reg, stack, local, must be ok
        ("k_moe_down_t16<0, 9>", 224, 176, 0, True),     # the served form as designed
        ("k_moe_down_t16<0, 9>", 224, 208, 0, False),    # its frame grew
        ("k_moe_down_t16<0, 9>", 224, 176, 8, False),    # it spills to local memory
        ("k_moe_down_t16<0, 9>", 256, 176, 0, False),    # too many registers
        ("k_moe_down_ra<true, 3, 0, 1>", 168, 0, 0, True),
        ("k_moe_down_ra<true, 3, 0, 1>", 168, 16, 0, False),  # a NEW stack on any other kernel still fails
        ("k_gemv_fp8_rs<true, 7, 2, 3>", 200, 768, 0, False),
        ("k_moe_up_rg<2, true, 3>", 255, 0, 0, True),
    ]
    bad = 0
    for name, reg, stack, local, want in cases:
        ok, _ = judge(name, reg, stack, local)
        bad += ok != want
        print("%s %-32s reg %3d stack %3d local %d: %s (must be %s)" % ("case ok " if ok == want else "CASE BAD", name, reg, stack, local,
                                                                       "ok" if ok else "FAIL", "ok" if want else "FAIL"))
    print("wide_res_check selftest: %d of %d cases as they must be" % (len(cases) - bad, len(cases)))
    return 1 if bad else 0


def main(paths):
    bad = 0
    for path in paths:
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
                dem = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip() or name
                ok, note = judge(dem, reg, stack, local)
                bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'} reg {reg:3d} stack {stack} local {local} shared {shared:6d}  {dem[:150]}{'  (' + note + ')' if note else ''}")
                name = None
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(selftest() if sys.argv[1:] == ["--selftest"] else main(sys.argv[1:]))

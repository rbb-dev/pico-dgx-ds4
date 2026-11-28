#!/usr/bin/env python3
"""Host test of sass_pdl_check.py on SASS excerpts (testdata/sass_pdl): the slice-serial GEMV with its tile read by __ldg (ptxas
moved the first step's scale load above the wait: must fail), the same kernel read by __ldca (must pass), a down kernel whose early
loads are its routes and weights (must pass), a bf16 GEMV that prefetches its weights before the wait (must pass), and two
hand-made down kernels: one reading the up kernel's output (Params.hq, 0x438) before its wait (must fail), one reading the router's
idx (0x390) there as the down kernels do by design (must pass)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(HERE, "sass_pdl_check.py")
DATA = os.path.join(HERE, "testdata", "sass_pdl")
CASES = [("rs_ldg.sass", 1), ("rs_ldca.sass", 0), ("down_ra.sass", 0), ("gemv16_rg.sass", 0), ("down_hq_early.sass", 1),
         ("down_idx_early.sass", 0)]
bad = 0
for name, want in CASES:
    r = subprocess.run([sys.executable, CHECK, os.path.join(DATA, name)], capture_output=True, text=True)
    good = r.returncode == want
    bad += not good
    print("%s %-22s exit %d (want %d): %s" % ("ok  " if good else "FAIL", name, r.returncode, want,
                                             (r.stdout.strip().splitlines() or ["(no output)"])[-1]))
sys.exit(1 if bad else 0)

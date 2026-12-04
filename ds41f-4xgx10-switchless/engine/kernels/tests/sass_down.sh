#!/bin/bash
# The SASS check of k_moe_down_ra's instantiations in a binary (test_moedown, or dsgb10_rank): per instantiation, the instruction counts that
# the NCH 1 design promises. Reads the binary with cuobjdump only; compiles nothing.
# usage: sass_down.sh <binary>
# Expected (NCH 1, one UBLKCP a unit): UBLKCP 2 (the first unit's request and the loop's), ELECT 2 (the elect.sync of each), no BRA.U.ANY
# thread loop around a copy, STL/LDL 0 (no stack), and in the pass's ORDER line, for step 2 (FX 1), 36 + 9 loads before the first QMMA
# of a routed pass; no L before the A (ACQBULK, the wait for the up kernel: an activation load above it would read the up kernel's output early:
# ENGINE-FACTS, "ptxas moves an ld.global.nc above griddepcontrol.wait"). NCH 3 (today's): UBLKCP 8 (4 at the first unit's request and 4 in the loop), each wrapped in ELECT / BRA.U.ANY.
set -u
bin=${1:?usage: sass_down.sh <binary>}
cuobjdump -sass "$bin" | awk '
  /Function : / { if (name != "") report(); name = $3; for (k in n) delete n[k]; ord = ""; last = ""; run = 0; first_q = 0; nldg = 0; seen_q = 0; total = 0; next }
  name == "" { next }
  {
    ins = $0
    sub(/^[ \t]*\/\*[0-9a-f]+\*\/[ \t]*/, "", ins)   # the address
    if (ins !~ /;/) next
    total++
    if (ins ~ /UBLKCP/) n["UBLKCP"]++
    if (ins ~ /ELECT/) n["ELECT"]++
    if (ins ~ /BRA\.U\.ANY/) n["BRA.U.ANY"]++
    if (ins ~ /(STL|LDL)/) n["STL/LDL"]++
    if (ins ~ /SYNCS\.ARRIVE/) n["SYNCS.ARRIVE"]++
    if (ins ~ /TRYWAIT/) n["TRYWAIT"]++
    if (ins ~ /QMMA/) n["QMMA"]++
    if (ins ~ /LDG\.E\.(64|U16|U8)/ && ins !~ /STRONG/) n["LDG act"]++
    cls = ""
    if (ins ~ /ACQBULK/) cls = "A"; else if (ins ~ /QMMA/) cls = "Q"; else if (ins ~ /LDG\.E\.(64|U16|U8)/ && ins !~ /STRONG/) cls = "L"
    if (cls != "") { if (cls == last) run++; else { if (last != "") ord = ord " " last run; last = cls; run = 1 } }
  }
  END { report() }
  function report(   k) {
    if (name !~ /k_moe_down_ra/) return
    if (last != "") ord = ord " " last run
    printf("%s\n  instructions %d\n", name, total)
    for (k in n) printf("  %-13s %d\n", k, n[k])
    printf("  ORDER (L = an activation load, Q = a QMMA, A = ACQBULK; runs): %s\n", substr(ord, 1, 600))
  }'
echo "demangle the names above with c++filt; the template arguments are <CS, NCH, CTL, FX>"

#!/bin/bash
# The wide gates' pass line 5: built with the same wide limit as the head (64 for the 96-row gate, 96 for the 128-row gate), every
# kernel's SASS is the head's.
# usage: wide_sass_compare.sh HEAD_BUILD_DIR THIS_BUILD_DIR   (two build trees of the engine, configured with the same DSK_WIDE_ROWS)
# Dumps `cuobjdump -sass` of the kernel objects in each, with the anonymous-namespace hash normalised and the identifier lines dropped,
# and diffs them. Prints SASS EQUAL, or the first lines of the difference and exits 1.
set -u
a=${1:?head build dir}; b=${2:?this build dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/wide-sass.XXXXXX")
rc=0
for o in gemv_fp8 gemv16 moe norm_router; do
  for d in "$a" "$b"; do
    f=$(find "$d" -name "$o.cu.o" | head -1)
    [ -n "$f" ] || { echo "no $o.cu.o under $d"; exit 2; }
    cuobjdump -sass "$f" | sed -E 's/_GLOBAL__N__[0-9a-f]+_/_GLOBAL__N__X_/g; /identifier = /d' > "$tmp/$(basename "$d")-$o.sass" 2>&1
  done
  if cmp -s "$tmp/$(basename "$a")-$o.sass" "$tmp/$(basename "$b")-$o.sass"; then echo "$o: SASS EQUAL"
  else echo "$o: SASS DIFFERS"; diff "$tmp/$(basename "$a")-$o.sass" "$tmp/$(basename "$b")-$o.sass" | head -40; rc=1; fi
done
echo "listings kept in $tmp"
exit $rc

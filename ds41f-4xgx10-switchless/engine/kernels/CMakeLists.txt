# DSK_WIDE_ROWS (64, 96 or 128: the most rows of a wide, row-group call) is set in the engine's top CMakeLists.txt and reaches every
# target, this folder's included: the library, the tests and the second moe.cu object agree with the model on one limit.
# Kernels' gate for steps of 65 to 96 rows and of 97 to 128 rows: tests/wide_sass_compare.sh, tests/wide_res_check.py; configure a
# separate build directory with -DDSK_WIDE_ROWS=96 or 128.

add_library(dsk_kernels STATIC
  act_quant.cu
  gemv_fp8.cu
  moe.cu
  gemv16.cu
  gemv_fp4.cu
  l2pf.cu
  norm_router.cu
  prefill.cu
  prefill_attn.cu
  prefill_index.cu
  prefill_comp.cu
  prefill_mhc.cu
)
target_include_directories(dsk_kernels PUBLIC ${CMAKE_SOURCE_DIR})

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels dsk_kernels)

# k_moe_down_ra's NCH 1 (one bulk copy a unit, ...) against NCH 3 and k_moe_down_rg: bits, the controls that must differ, TIME-A (tests/test_moedown.cu);
# moe.cu built a second time with its test hooks (DSK_DOWNFIX_TEST) into this binary only; the engine's moe.cu object is the library's, unchanged.
# Built on request only.
add_library(dsk_moe_down OBJECT EXCLUDE_FROM_ALL moe.cu)
target_compile_definitions(dsk_moe_down PRIVATE DSK_DOWNFIX_TEST=1)
add_executable(test_moedown EXCLUDE_FROM_ALL tests/test_moedown.cu $<TARGET_OBJECTS:dsk_moe_down>)
target_link_libraries(test_moedown dsk_kernels)

# The RED run of the 80- and 96-row gate: the test asks for 65 to 96 rows of the library built for 64 (the kernels refuse the call).
# Built on request only, in the 64-row build directory.
add_executable(test_kernels_red EXCLUDE_FROM_ALL tests/test_kernels.cu)
target_compile_definitions(test_kernels_red PRIVATE TK_RG_MAX=96)
target_link_libraries(test_kernels_red dsk_kernels)
# The RED run of the 112- and 128-row gate: the test asks for 97 to 128 rows of the library built for 96. Built on request only, in the
# 96-row build directory.
add_executable(test_kernels_red128 EXCLUDE_FROM_ALL tests/test_kernels.cu)
target_compile_definitions(test_kernels_red128 PRIVATE TK_RG_MAX=128)
target_link_libraries(test_kernels_red128 dsk_kernels)

add_executable(bench_kernels tests/bench_kernels.cu)
target_link_libraries(bench_kernels dsk_kernels)
# whether the e4m3 x e2m1 MMA ignores the e2m1 container's padding bits, and the unpack forms' SASS (not run by the build)
add_executable(mma_pad_probe tests/mma_pad_probe.cu)
target_link_libraries(mma_pad_probe dsk_kernels)

# what feeds the expert kernels' tensor cores (memory, MMA or unpack: arms of the up and down kernels beside the unchanged ones);
# it includes prefill.cu itself, so it links nothing of ours; built on request only
add_executable(bench_feed EXCLUDE_FROM_ALL tests/bench_feed.cu)

# the prefill attention side (M5, part 2), checked against engine/attn's kernels and reference cases
add_executable(test_pattn tests/test_pattn.cu)
target_link_libraries(test_pattn dsk_kernels dsattn)
add_executable(bench_pattn tests/bench_pattn.cu)
target_link_libraries(bench_pattn dsk_kernels dsattn)
add_executable(bench_chain tests/bench_chain.cu)
target_link_libraries(bench_chain dsk_kernels dsattn)

# lossless weight compression benches (docs/engine.md; stack5.md): bench only
add_executable(bench_wcomp tests/bench_wcomp.cu)
target_link_libraries(bench_wcomp dsk_kernels)

# every YaRN-rotating kernel: the table and the computed rotation give the same bits (tests/rope_kernels_test.cu)
add_executable(rope_kernels_test tests/rope_kernels_test.cu)
target_include_directories(rope_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/attn/tests)
target_link_libraries(rope_kernels_test dsk_kernels dsattn)

# the L2 prefetch's plan on known inputs (l2pf_plan, l2pf_draft_plan); host only, no GPU
add_executable(l2pf_plan_test tests/l2pf_plan_test.cu)
target_link_libraries(l2pf_plan_test dsk_kernels)

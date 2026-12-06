# FINAL-3 phase 1 on one B300 (sm103): the GPU tests new or changed since cc82208f, at opt-gemma-final (427eefed + W + MoE).
# Every row is nproc=1. Compile-heavy tests run alone, the small new kernel tests two at a time.
# DRYRUN=1: tree check and test files only.
set -u
T0=$(date +%s)
log() { echo "[p1 +$(( $(date +%s) - T0 ))s] $*"; }
HEAD_TREE=59e52738dce57079767abb81144565fbb71e53c4
L=/tmp/p1-logs; mkdir -p $L
got=$(git write-tree)
[ "$got" = "$HEAD_TREE" ] || { log "tree mismatch: $got"; exit 97; }
log "tree $got = the head tree"
TESTS="kernels/test_tensor_norms kernels/test_rms_norm_weight_grad kernels/test_index_gather kernels/test_router_input_norm
kernels/test_sandwich_norms kernels/test_head_norm_rotary kernels/test_gemma4_warm_up kernels/test_short_sliding_attention
kernels/test_moe_permute parallelism/ep/test_ep_sort_sync_free"
for t in $TESTS; do [ -f tests/gpu/$t.py ] || { log "missing tests/gpu/$t.py"; exit 3; }; done
if [ "${DRYRUN:-0}" = 1 ]; then log "DRYRUN ok"; exit 0; fi

nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
run_test() {  # run_test <dir/name> <seconds>
  local n=${1//\//_}
  log "START $1"
  timeout --kill-after=15 $2 torchrun --standalone --nproc_per_node=1 tests/gpu/$1.py > $L/$n.log 2>&1
  echo "rc=$?" >> $L/$n.log
  log "END $1 $(tail -1 $L/$n.log)"
}
run_test kernels/test_tensor_norms 420 &
run_test kernels/test_index_gather 420 &
wait
run_test kernels/test_rms_norm_weight_grad 480 &
run_test kernels/test_router_input_norm 480 &
wait
run_test kernels/test_sandwich_norms 600
run_test kernels/test_head_norm_rotary 600
run_test kernels/test_gemma4_warm_up 500
run_test kernels/test_short_sliding_attention 420
run_test kernels/test_moe_permute 600
run_test parallelism/ep/test_ep_sort_sync_free 1500
for t in $TESTS; do n=${t//\//_}; echo "==================== FULL LOG $t"; cut -c1-600 $L/$n.log | tail -150; done
echo "==================== FALLBACK / WARNING GREP"
grep -n -i -E "runs upstream|differs from|bits differ|_foreach_norm's bits|exact and slower|without the kernel's speed|unfused softmax|traceback" $L/*.log | cut -c1-300 | head -40
echo "==================== SUMMARY"
for t in $TESTS; do n=${t//\//_}; echo "$t: $(tail -1 $L/$n.log) pass=$(grep -c 'PASS' $L/$n.log) fail=$(grep -c 'FAIL' $L/$n.log) $(grep -o '__HALO_TEST_RESULT__ {"status": "[a-z]*"' $L/$n.log | head -1)"; done
mkdir -p /cache/final3/p1 && cp $L/*.log /cache/final3/p1/
log DONE

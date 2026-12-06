# FINAL-3 on 2x B300: opt-gemma-final = 427eefed + W (memoized top-level unwrap) + MoE (sort tiling, Triton row copy); 427eefed = cc82208f + bitwise tensor-norm, RMSNorm weight-grad, index-gather and
# router kernels; short sliding route off; no prefetch) against base db5cca3f, row gemma4-26b-a4b-sft-ep2, the kit
# exactly as the judges run it. Fallback (pre-registered): any failed check other than a step-2-only loss_band failure
# keeps cc82208f as the submission.
#   A1. compare.py run --points 4096xmax,2048xmax,8192xmax (the riskiest; same per-point verdicts as inside A).
#   A.  compare.py run --points <every past-budget point per the coordinator> --repeats 3, A1 read back.
#       A failed check in A1 or A stops the kit: the pre-registered fallback trigger. No result: one identical resume
#       (reads back finished launches), then stop and report.
#   B. compare.py run --points all in the same --root/--out: A's launches and max-batch probes are read back
#      (launch(): job.resume holds for probes and measured launches), so B writes one complete result.json.
#   Then: route and fused-path verification, report, copies to the Volume.
# No new GPU test row of this branch needs 2 GPUs (all are nproc=1, run in phase 1), so none runs here.
# DRYRUN=1 runs only the setup checks (CPU container).
set -u
TIMEOUT_MIN=${TIMEOUT_MIN:-150}        # must equal --timeout-min
T0=$(date +%s)
el() { echo $(( $(date +%s) - T0 )); }
log() { local e; e=$(el); echo "[final +$((e / 60))m$(printf %02d $((e % 60)))s] $*"; }
JOB_END=$(( TIMEOUT_MIN * 60 - 120 ))  # the runner kills the job at TIMEOUT_MIN*60-90
GPU_END=$(( JOB_END - 300 ))           # no GPU work past this; the rest verifies and copies
ROW=gemma4-26b-a4b-sft-ep2
BASE=db5cca3f2f529557a50dc9c76d116469dfbbdb32
HEAD_SHA=9c962e9d51a752c089ef87a8a1efe48bdda9b310
HEAD_TREE=59e52738dce57079767abb81144565fbb71e53c4
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
SNAP=/cache/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV
ROOT=/tmp/ref
OUT=$ROOT/results/$ROW
W=/tmp/final
V=/cache/final3r/$(date +%Y%m%d-%H%M%S)
LAUNCH_TIMEOUT=600
SQS="1024 2048 4096 8192 16384 32768"
POINTS_A1=${POINTS_A1:-4096xmax,2048xmax,8192xmax}
POINTS_A=${POINTS_A:-4096xmax,2048xmax,8192xmax,8192x1,16384x1,16384xmax,32768x1,32768xmax,1024xmax}
RUN_B=${RUN_B:-1}
DRYRUN=${DRYRUN:-0}
mkdir -p $W $V

# ------------------------------------------------------------------ setup
# RESUME of FINAL-3 (ap-8tmQXFVdhOaIYKlTfujSyC): the same in-job commit, so the kit's run identity matches and every
# launch that run finished is read back from the Volume copy instead of run again.
GIT_AUTHOR_DATE="1796579046 +0000" GIT_COMMITTER_DATE="1796579046 +0000"   git -c user.name=final2 -c user.email=final2@local commit -qm "opt-gemma-final at $HEAD_SHA (tree verified)"
[ "$(git rev-parse HEAD)" = 351b612fff859441c3989bb18af8dc574b95ed6b ] || { log "in-job commit differs from FINAL-3's"; exit 95; }
got=$(git rev-parse 'HEAD^{tree}')
[ "$got" = "$HEAD_TREE" ] || { log "tree mismatch after the in-job commit: $got"; exit 97; }
log "in-job commit $(git rev-parse HEAD): tree $got = tree of $HEAD_SHA; base $BASE; git status: $(git status --short | wc -l) entries"
unset PYTORCH_CUDA_ALLOC_CONF  # match whitehalo 1.3.0 (CUDA_DEVICE_MAX_CONNECTIONS=1 only); the runner image sets expandable_segments
sysctl -w net.ipv4.ip_local_port_range="32768 60999"  # gVisor starts at 16000; tests.common.ports refuses that
export HF_HOME=/tmp/halo/hf HF_DATASETS_CACHE=/tmp/halo/hf/datasets HALO_DATA_ROOT=/tmp/halo
env | grep -E "^(PYTORCH|CUDA|NCCL|HALO|HF_|TORCH|OMP)" | grep -v TOKEN | sort
n_route_env=$(env | grep -c -E "^HALO_(TILED_GLOBAL|SHORT_SLIDING|FUSED)" || true)
[ "$n_route_env" = 0 ] || { log "a route variable is set: the judges set none"; exit 94; }
python -B - "$POINTS_A" <<'PY'
import sys
from halo.models.attention.sdpa_flex_sliding import uses_tiled_global_attention, uses_short_sliding_attention, uses_fused_global_softmax
print("ROUTES (defaults) tiled", uses_tiled_global_attention(), "short_sliding", uses_short_sliding_attention(), "fused_softmax", uses_fused_global_softmax())
from scripts.benchmarks.reference.rows import load_rows, ROWS_FILE, REPO_ROOT, select_points, resolve_largest_batch
row = load_rows(ROWS_FILE, REPO_ROOT)["gemma4-26b-a4b-sft-ep2"]
print("POINTS_A", [p.key for p in select_points(row, sys.argv[1])])
print("POINTS_ALL", [p.key for p in select_points(row, "all")])
print("max_batch_probe", row["max_batch_probe"], "min_batch", row.get("min_batch", 1), "max_batch_tokens", row.get("max_batch_tokens"),
      "steps", row["steps"], "loss_band_floor", row.get("loss_band_floor"),
      "largest batch per length", {s: resolve_largest_batch(row, s) for s in (1024, 2048, 4096, 8192, 16384, 32768)})
assert uses_tiled_global_attention() and not uses_short_sliding_attention() and uses_fused_global_softmax()
import importlib.util
assert importlib.util.find_spec('halo.distributed.fsdp') is not None
import halo.distributed.fsdp as f
assert not hasattr(f, 'uses_fsdp_forward_prefetch'), 'prefetch code present'
print('PREFETCH code: absent')
PY
[ $? -eq 0 ] || { log "route/point check failed"; exit 96; }
n=$(ls $SNAP/*.safetensors 2>/dev/null | wc -l)
for sq in $SQS; do [ -d /cache/ref/data/$ROW/s$sq ] || { log "Volume missing data s$sq"; exit 3; }; done
[ "$n" -gt 0 ] || { log "Volume missing weights"; exit 3; }
log "Volume: $n weight shards, data for $SQS present"; du -sh /cache/ref/data/$ROW/* 2>/dev/null
python -B -c "
import json; c = json.load(open('$SNAP/config.json')); t = c.get('text_config', c)
h = t['num_attention_heads']
from halo.models.attention.sdpa_flex_sliding import _SAVED_BYTES_PER_SCORE as S, MATMUL_GLOBAL_BUDGET_BYTES as B
for b, s in [(1,1024),(16,1024),(1,2048),(8,2048),(1,4096),(4,4096),(5,4096),(1,8192),(2,8192),(1,16384),(1,32768)]:
    print('BUDGET %5dx%-2d %.2f GB -> %s' % (s, b, b*h*s*s*S/1e9, 'within: matmul+fused' if b*h*s*s*S <= B else 'past: tiled'))
"
git archive $BASE | (mkdir -p /tmp/base-tree && tar -x -C /tmp/base-tree)
echo "base files reading HALO_TILED_GLOBAL_ATTENTION: $(grep -rl 'TILED_GLOBAL_ATTENTION' /tmp/base-tree/halo | wc -l)"
for f in summ2.py dumpres.py verify_final2.py final_ref.json; do [ -f $J/$f ] || { log "missing job file $f"; exit 3; }; done
if [ "$DRYRUN" = 1 ]; then bash -n "$0" && log "DRYRUN ok"; exit 0; fi

nvidia-smi --query-gpu=index,name,compute_cap,memory.used,memory.total,clocks.max.sm --format=csv
nproc; free -g | head -2; df -h /tmp | tail -1
python -c "import torch, triton, transformers; print('torch', torch.__version__, 'triton', triton.__version__, 'transformers', transformers.__version__)"
log "weights: Volume -> local disk"
mkdir -p $HF_HOME
(cd /cache/hf && find . -type d -print0 | (cd $HF_HOME && xargs -0 mkdir -p))
(cd /cache/hf && find . -type f -print0 | xargs -0 -P 16 -I{} cp {} $HF_HOME/{})
mkdir -p $ROOT/data/$ROW
for sq in $SQS; do cp -a /cache/ref/data/$ROW/s$sq $ROOT/data/$ROW/; done
du -sh $HF_HOME $ROOT/data/$ROW/*
log "setup done"
SRC=/cache/final3/20261206-174406/results/$ROW; [ -d $SRC ] || SRC=
[ -n "$SRC" ] || { log "no FINAL-3 results on the Volume"; exit 3; }
mkdir -p $ROOT/results && cp -a $SRC $ROOT/results/
# The interpreter record guards against writes by a stopped run's launches in the same container; this is a fresh
# container from the pristine image, so the kit records a new one at its start.
rm -f $OUT/interpreter.json $OUT/result.json
log "restored $(find $OUT -name launch.json | wc -l) launch records and $(find $OUT -name recording.json | wc -l) recordings from $SRC"

save() {  # copy everything the run has so far to the Volume
  mkdir -p $V/results
  (cd $ROOT/results && find $ROW \( -name launch.log -o -name recording.json -o -name launch.json -o -name result.json \
    -o -name config.yaml -o -name interpreter.json \) -size -50M -print0 | xargs -0 -I{} cp --parents {} $V/results/) 2>/dev/null
  cp $W/* $V/ 2>/dev/null
  log "saved to $V ($(du -sh $V | cut -f1))"
}

run_kit() {  # run_kit <points> <tag> <limit seconds>
  log "kit run $2: points $1, limit $3 s"
  rm -f $OUT/result.json
  timeout -s INT -k 150 "$3" python scripts/benchmarks/reference/compare.py run $ROW --base $BASE --points "$1" \
    --repeats 3 --root $ROOT --out $OUT --timeout $LAUNCH_TIMEOUT 2>&1 | tee $W/kit-$2.log
  local rc=${PIPESTATUS[0]}
  log "kit run $2 rc=$rc"
  [ -f $OUT/result.json ] && cp $OUT/result.json $W/result-$2.json
  return $rc
}

summarize() {  # summarize <tag>
  echo "==================== LAUNCHES after $1"
  python -B $J/summ2.py $OUT 2>/dev/null | tee $W/launches-$1.txt
  if [ -f $W/result-$1.json ]; then
    echo "==================== RESULT $1"
    python -B $J/dumpres.py $W/result-$1.json | tee $W/dumpres-$1.txt
    python -B scripts/benchmarks/reference/compare.py report $OUT | tee $W/report-$1.txt
    echo "==================== ROUTES AND FUSED PATHS after $1"
    python -B $J/verify_final2.py $OUT $HF_HOME/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV/config.json $J/final_ref.json | tee $W/verify-$1.txt
  fi
}

classify() {  # classify <tag>: PASS | STEP2_ONLY (every failure is a step-2-only loss_band miss, accepted on this row) |
              # VERDICT_FAILED (any other failed check) | INFRA_FAILED (only run-integrity entries) | NO_RESULT
  python -B - "$W/result-$1.json" <<'PY'
import json, re, sys
try:
    r = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    print("NO_RESULT"); sys.exit()
v = r["verdict"]
if v["pass"]:
    print("PASS"); sys.exit()
infra = ("the checkout changed", "the base tree changed", "the row's data changed")
checks = [f for f in v["failed"] if not f.startswith(infra)]
if not checks:
    print("INFRA_FAILED"); sys.exit()
points = {p["point"]: p for p in r["points"]}
step2 = re.compile(r"^head repeat \d+: step 2: \S+ outside ")
def step2_only(entry):
    label, _, check = entry.rpartition(": ")
    if check != "loss_band" or label not in points:
        return False
    outside = points[label]["checks"]["loss_band"]["outside"]
    return bool(outside) and all(step2.match(o) for o in outside)
print("STEP2_ONLY" if all(step2_only(f) for f in checks) else "VERDICT_FAILED")
PY
}

stage() {  # stage <points> <tag>: one kit run; on no result (or integrity-only failure) the identical command once more,
           # which reads back every finished launch (the kit's own remedy, not a re-measure). Sets STATUS.
  run_kit "$1" $2 $(( GPU_END - $(el) )); summarize $2; save
  STATUS=$(classify $2)
  log "stage $2: $STATUS"
  if [ "$STATUS" = NO_RESULT ] || [ "$STATUS" = INFRA_FAILED ]; then
    echo "---- kit-$2 tail"; tail -40 $W/kit-$2.log | cut -c1-400
    if [ $(( GPU_END - $(el) )) -gt 600 ]; then
      run_kit "$1" $2-resume $(( GPU_END - $(el) )); summarize $2-resume; save
      STATUS=$(classify $2-resume)
      [ -f $W/result-$2-resume.json ] && cp $W/result-$2-resume.json $W/result-$2.json
      log "stage $2 after one resume: $STATUS"
    fi
  fi
  if [ -f $W/result-$2.json ]; then
    python -B -c "import json; v=json.load(open('$W/result-$2.json'))['verdict']; print('VERDICT $2', json.dumps(v))"
  fi
}

finish() {  # finish <status line> <exit code>
  echo "FINAL_STATUS $1"; save; log "DONE (Volume dir $V)"; exit $2
}

# Bytecode the setup checks wrote into the head tree would start head launches sooner than base ones.
find . -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
log "head tree: $(find . -name '*.pyc' | wc -l) .pyc files before the kit; git status: $(git status --short | wc -l) entries"

# ------------------------------------------------------------------ B: every point, A read back
stage all B
echo "launches read back in B: $(grep -c 'read back' $W/kit-B.log)"
complete=$(python -B -c "import json; print(int(json.load(open('$W/result-B.json'))['points_complete']))" 2>/dev/null || echo 0)
echo "==================== GATES"
grep -h -E "ROUTE_SUMMARY|EVIDENCE_SUMMARY" $W/verify-B.txt 2>/dev/null
echo "==================== FINAL"
cat $W/report-B.txt 2>/dev/null
case $STATUS in
  PASS) [ "$complete" = 1 ] && finish B_PASSED 0 || finish B_PASSED_INCOMPLETE 3 ;;
  STEP2_ONLY) [ "$complete" = 1 ] && finish B_STEP2_ONLY 0 || finish B_STEP2_ONLY_INCOMPLETE 3 ;;
  VERDICT_FAILED) finish B_VERDICT_FAILED 1 ;;
  *) finish B_NO_RESULT 2 ;;
esac

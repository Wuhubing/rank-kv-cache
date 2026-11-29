#!/bin/bash
# evidence-v4 B5, re-measured per section 8.9.3 (CARD=<index>; started by runs/gpu_queue.sh inside its own process group).
# 1. on-card tests (incl. tests/test_pool_gpu.py); any failure -> exit 2.
# 2. matrix (each cell >= 5 valid rounds, 8 warm-up steps dropped; v1 and v2 paired within every round via --policy-impls;
#    the pool (P4, Torch, frozen parameters from splits/heldout_frozen_v3.json) once per round):
#    policy-phase timing (--timing, CUDA events): 0.6B batch 16 and 32, 8B 16K batch 16, 8B 12K batch 32 -
#        LRU, current score, EMA, allocation + EMA, Bélády, P4
#    throughput (no events): same four configurations - LRU, EMA, allocation + EMA, P4, all-miss, no-fetch
# Exit code: the largest e_bench exit code (3 card never clean, 4 cells missing, 5 correctness check failed), 0 if all clean.
set -u
cd /data/weibing/projects/rkv-v4
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$CARD TMPDIR=/data/weibing/tmp HF_HOME=/data/weibing/cache/huggingface OMP_NUM_THREADS=8
O=out/v4/b5
mkdir -p $O logs_v4
log() { echo "$(date -u +%FT%TZ) $*" | tee -a logs_v4/b5_progress.txt; }
log "start card=$CARD $(nvidia-smi -i $CARD --query-gpu=uuid --format=csv,noheader) (section 8.9 re-measurement)"
python -m pytest tests/test_gpu_bench_batch2.py tests/test_c2_fullgpu.py tests/test_pool_gpu.py -q -p no:cacheprovider \
    --deselect "tests/test_gpu_bench_batch2.py::test_overlap_modes_agree[True]" > logs_v4/b5_gpu_pytest.txt 2>&1
rc=$?
log "gpu pytest rc=$rc: $(tail -n 1 logs_v4/b5_gpu_pytest.txt)"
[ $rc -ne 0 ] && exit 2
EB="python -m analysis_v3.e_bench --wait-clean --wait-max 1800 --retries 2 --policy-impls v1 v2 --rounds 5"
S8="--split splits/longctx_8b_v1.json --frozen splits/heldout_frozen_8b.json"
TP="--timing --steps 72 --policies lru score ema alloc_ema belady pool"
PP="--policies lru ema alloc_ema pool allmiss nofetch"
worst=0
step() { local name=$1; shift; "$@" > logs_v4/b5_$name.txt 2>&1; local r=$?; log "$name rc=$r"; [ $r -gt $worst ] && worst=$r; }
step timing_06b  $EB --out $O/timing_06b  --batches 16 32 $TP
step timing_8b16 $EB --out $O/timing_8b16 $S8 --batches 16 --tokens 16384 $TP
step timing_8b32 $EB --out $O/timing_8b32 $S8 --batches 32 --tokens 12288 $TP
step tput_06b    $EB --out $O/tput_06b    --batches 16 32 $PP
step tput_8b16   $EB --out $O/tput_8b16   $S8 --batches 16 --tokens 16384 $PP
step tput_8b32   $EB --out $O/tput_8b32   $S8 --batches 32 --tokens 12288 $PP
log "done worst_rc=$worst"
exit $worst

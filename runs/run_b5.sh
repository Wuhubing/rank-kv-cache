#!/bin/bash
# evidence-v4 B5 (+ addendum): policy-kernel timing (E6 method, CUDA events) with v1 and v2, and throughput v1 vs v2.
# usage: CARD=<index> bash runs/run_b5.sh      (run inside tmux wb-rkv-v4-b5 on wulab2)
set -u
cd /data/weibing/projects/rkv-v4
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$CARD TMPDIR=/data/weibing/tmp HF_HOME=/data/weibing/cache/huggingface OMP_NUM_THREADS=8
O=out/v4/b5
mkdir -p $O logs_v4
log() { echo "$(date -u +%FT%TZ) $*" | tee -a logs_v4/b5_progress.txt; }
log "start card=$CARD $(nvidia-smi -i $CARD --query-gpu=uuid --format=csv,noheader)"
python -m pytest tests/test_gpu_bench_batch2.py tests/test_c2_fullgpu.py -q -p no:cacheprovider \
    --deselect "tests/test_gpu_bench_batch2.py::test_overlap_modes_agree[True]" > logs_v4/b5_gpu_pytest.txt 2>&1
log "gpu pytest: $(tail -n 1 logs_v4/b5_gpu_pytest.txt)"
EB="python -m analysis_v3.e_bench --wait-clean --wait-total 21600"
S8="--split splits/longctx_8b_v1.json --frozen splits/heldout_frozen_8b.json"
TP="--policies lru score ema alloc_ema belady --timing --rounds 5 --steps 72"
# timing, two implementations, alternating which goes first
for impl in v1 v2; do $EB --out $O/timing_8b16_$impl $S8 --batches 16 --tokens 16384 $TP --policy-impl $impl > logs_v4/b5_timing_8b16_$impl.txt 2>&1; log "timing 8b16 $impl rc=$?"; done
for impl in v2 v1; do $EB --out $O/timing_8b32_$impl $S8 --batches 32 --tokens 12288 $TP --policy-impl $impl > logs_v4/b5_timing_8b32_$impl.txt 2>&1; log "timing 8b32 $impl rc=$?"; done
for impl in v1 v2; do $EB --out $O/timing_06b32_$impl --batches 32 $TP --policy-impl $impl > logs_v4/b5_timing_06b32_$impl.txt 2>&1; log "timing 06b32 $impl rc=$?"; done
# throughput (no events), 5 rounds, LRU / EMA / allocation + EMA and the transfer bounds
PP="--policies lru ema alloc_ema allmiss nofetch --rounds 5"
for impl in v2 v1; do $EB --out $O/tput_06b_$impl --batches 16 32 $PP --policy-impl $impl > logs_v4/b5_tput_06b_$impl.txt 2>&1; log "tput 06b $impl rc=$?"; done
for impl in v1 v2; do $EB --out $O/tput_8b16_$impl $S8 --batches 16 --tokens 16384 $PP --policy-impl $impl > logs_v4/b5_tput_8b16_$impl.txt 2>&1; log "tput 8b16 $impl rc=$?"; done
log "done"

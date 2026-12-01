#!/bin/bash
# evidence-v4 C3 (optional): 0.6B end-to-end throughput at 24K and 32K prompts (CARD=<index>; called by runs/gpu_queue.sh).
# longctx_v1 has only 8 prompts >= 24K tokens, so the 14 exploratory 64K-set prompts (splits/longctx64k_v1.json, 32-64K tokens)
# are cut to 24K / 32K (first and last halves, as e_bench does); batch 14 (all of them) instead of 16. Same settings as E2
# otherwise (B = 96, frozen v1 alpha / allocation, 264 steps, 8 warm-up, 5 rounds, random order, overlap off).
set -u
cd /data/weibing/projects/rkv-v4
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$CARD TMPDIR=/data/weibing/tmp HF_HOME=/data/weibing/cache/huggingface OMP_NUM_THREADS=8
mkdir -p out/v4/c3 logs_v4
for T in 24576 32768; do
  python -m analysis_v3.e_bench --wait-clean --wait-total 21600 --out out/v4/c3/c3_06b_$T --split splits/longctx64k_v1.json \
      --ndocs 14 --batches 14 --tokens $T --rounds 5 --policies lru ema alloc_ema allmiss nofetch > logs_v4/c3_$T.txt 2>&1
  echo "$(date -u +%FT%TZ) c3 tokens=$T rc=$?" >> logs_v4/phase2_progress.txt
done

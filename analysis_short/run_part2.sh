#!/usr/bin/env bash
# Part 2 driver on wulab2: re-collect the 60 short documents on ONE RTX 6000 Ada and analyse.
# Usage (inside tmux wb-rkv-short-collect):  GPU=<index> bash analysis_short/run_part2.sh <stage>
#   stage = pilot   : 2 documents (held-out #1 gov_report, #21 multifieldqa_en) + comparison with archived L4
#           full    : all 20 dev + 40 held-out documents
#           analyse : CPU analysis of the full collection (no GPU)
set -euo pipefail
R=/data/weibing/projects/rkv-short
PY=/data/weibing/projects/rank-kv-cache/.venv/bin/python
CODE=$R/code
OUT=$R/recollect
NB=$R/xy-ro/notebooks
A_DEV=$R/arch/KV_L4_Short_Dev_Quest_results
A_HELD=$R/arch/KV_L4_Short_Heldout_Quest_results
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd "$CODE"
stage=${1:?stage}

gpu_snapshot() {  # $1 = label
  echo "== $1 $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
}

if [[ $stage == pilot || $stage == full ]]; then
  : "${GPU:?set GPU to the chosen card index}"
  [[ $GPU == 2 ]] && { echo "card 2 is excluded"; exit 1; }
  export CUDA_VISIBLE_DEVICES=$GPU
  gpu_snapshot "before $stage" | tee -a $OUT/gpu_log.txt
  uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid"; then
    echo "card $GPU ($uuid) has other processes; not starting" | tee -a $OUT/gpu_log.txt; exit 3
  fi
fi

case $stage in
pilot)
  mkdir -p $OUT/pilot
  nice -n 10 $PY analysis_short/collect_short.py --split heldout --archive-dir $A_HELD --notebook-dir $NB \
      --docs 1,21 --out $OUT/pilot/heldout
  nice -n 10 $PY analysis_short/compare_collections.py $OUT/pilot/heldout $A_HELD --out $OUT/pilot/compare_vs_l4.csv
  ;;
full)
  nice -n 10 $PY analysis_short/collect_short.py --split development --archive-dir $A_DEV --notebook-dir $NB \
      --out $OUT/dev
  nice -n 10 $PY analysis_short/collect_short.py --split heldout --archive-dir $A_HELD --notebook-dir $NB \
      --out $OUT/heldout
  ;;
analyse)
  export CUDA_VISIBLE_DEVICES=
  W=4; awk -v l="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN{exit !(l>44)}' && W=1
  for s in dev heldout; do
    split=$([[ $s == dev ]] && echo development || echo heldout)
    A=$([[ $s == dev ]] && echo $A_DEV || echo $A_HELD)
    Z=$([[ $s == dev ]] && echo $R/inputs/short/h2-development-20261120T045605Z.zip || echo $R/inputs/short/heldout-20261120T043814Z.zip)
    nice -n 10 $PY analysis_short/check_archive.py $OUT/$s --split $split --trace-zip $Z \
        --budgets 128,256 --policies lru,score,score_ema,belady --workers $W --out $OUT/analysis/$s
    for B in 128 256; do
      nice -n 10 $PY analysis_short/paired.py $OUT/analysis/$s/by_document.csv --budget $B \
          --policies "current score,score EMA,Belady" --out $OUT/analysis/$s/paired_B$B.csv
    done
    nice -n 10 $PY analysis_short/compare_collections.py $OUT/$s $A --out $OUT/analysis/$s/compare_vs_l4.csv
  done
  ;;
*) echo "unknown stage $stage"; exit 1;;
esac

if [[ $stage == pilot || $stage == full ]]; then
  sleep 5
  gpu_snapshot "after $stage" | tee -a $OUT/gpu_log.txt
fi
echo "STAGE-DONE $stage $(date -u +%FT%TZ)"

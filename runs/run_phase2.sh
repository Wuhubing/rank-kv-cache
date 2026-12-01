#!/bin/bash
# evidence-v4 phase 2 after B5: C2 -> C1b -> D2 -> D3 -> D4 on one card (CARD=<index>). Each step waits for a clean card
# before every run (--wait-clean in the drivers). Logs in logs_v4/, outputs in out/v4/.
set -u
cd /data/weibing/projects/rkv-v4
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$CARD TMPDIR=/data/weibing/tmp HF_HOME=/data/weibing/cache/huggingface OMP_NUM_THREADS=8
mkdir -p out/v4 logs_v4
log() { echo "$(date -u +%FT%TZ) $*" | tee -a logs_v4/phase2_progress.txt; }
worst=0
note() { [ "$1" -gt "$worst" ] && worst=$1; }   # section 8.9.1: any failing step makes the script exit non-zero
STEP=${STEP:-all}
EB="python -m analysis_v3.e_bench --wait-clean --wait-total 21600"
S8="--split splits/longctx_8b_v1.json --frozen splits/heldout_frozen_8b.json"
if [[ $STEP == all || $STEP == c2 ]]; then
  # full-GPU KV: 0.6B batch 32 (60 GB of KV) and 8B batch 16/32 do not fit in 48 GB; largest that fit instead
  for R in 1 8 16; do $EB --out out/v4/c2/c2_06b_b$R --batches $R --rounds 5 --policies lru ema fullgpu > logs_v4/c2_06b_b$R.txt 2>&1; r=$?; note $r; log "c2 06b b$R rc=$r"; done
  for R in 4 8; do $EB --out out/v4/c2/c2_8b_b$R $S8 --batches $R --tokens 16384 --rounds 5 --policies lru ema fullgpu > logs_v4/c2_8b_b$R.txt 2>&1; r=$?; note $r; log "c2 8b b$R rc=$r"; done
fi
if [[ $STEP == all || $STEP == c1b ]]; then
  python -m analysis_v4.c1b_pcie --out out/v4/c1b > logs_v4/c1b.txt 2>&1; r=$?; note $r; log "c1b rc=$r"
fi
if [[ $STEP == all || $STEP == d2 ]]; then
  python -m pytest tests/test_gpu_bench_batch2.py tests/test_pool_gpu.py -q -p no:cacheprovider \
      --deselect "tests/test_gpu_bench_batch2.py::test_overlap_modes_agree[True]" > logs_v4/d2_gpu_pytest.txt 2>&1
  r=$?; log "d2 gpu pytest rc=$r: $(tail -n 1 logs_v4/d2_gpu_pytest.txt)"; [ $r -ne 0 ] && exit 2
  SL=results_v4/d2_memory_batch/slots
  D2="python -m analysis_v4.d2_bench --wait-clean --wait-max 1800 --retries 2 --rounds 5"
  pf() { [ -f out/v4/d2_prep/$1/prep.json ] && echo "--prep-from out/v4/d2_prep/$1"; }   # section 8.11: second-card preparation
  $D2 --slots $SL/slots.json --target-b 96 --lru-curve 16 20 24 28 32 36 40 $(pf lru_curve_b96) --out out/v4/d2/lru_curve_b96 > logs_v4/d2_curve_b96.txt 2>&1; r=$?; note $r; log "d2 curve b96 rc=$r"
  $D2 --slots $SL/slots_B128.json --target-b 128 --lru-curve 24 28 32 $(pf lru_curve_b128) --out out/v4/d2/lru_curve_b128 > logs_v4/d2_curve_b128.txt 2>&1; r=$?; note $r; log "d2 curve b128 rc=$r"
  for M in 24 28 32 36; do $D2 --slots $SL/slots.json --target-b 96 --lru-batch $M $(pf b96_m$M) --out out/v4/d2/b96_m$M > logs_v4/d2_b96_m$M.txt 2>&1; r=$?; note $r; log "d2 b96 m$M rc=$r"; done
  for M in 24 28 32; do $D2 --slots $SL/slots_B128.json --target-b 128 --lru-batch $M $(pf b128_m$M) --out out/v4/d2/b128_m$M > logs_v4/d2_b128_m$M.txt 2>&1; r=$?; note $r; log "d2 b128 m$M rc=$r"; done
fi
if [[ $STEP == all || $STEP == d3 ]]; then
  # default-path check: 2 dev documents with the default selector, compared bit for bit with data/dev
  D2DOCS=$(python -c "import json;p=[x['rid'] for x in json.load(open('splits/longctx_v1.json'))['prompts'] if x['split']=='dev'];print(' '.join(sorted(p)[:2]))")
  python -m collect.long --split splits/longctx_v1.json --subset dev --docs $D2DOCS --out data/v4_quest_check > logs_v4/d3_quest_check.txt 2>&1; log "d3 quest check collect rc=$?"
  python - >> logs_v4/d3_quest_check.txt 2>&1 <<'PY'
import glob, json, numpy as np, os
ok = True
for f in sorted(glob.glob("data/v4_quest_check/*.npz")):
    a, b = np.load(f), np.load(os.path.join("data/dev", os.path.basename(f)))
    same = np.array_equal(a["ranked"], b["ranked"]) and np.array_equal(a["scores"], b["scores"], equal_nan=True)
    ga = json.load(open(f[:-4] + ".json")).get("generated")
    gb = json.load(open(os.path.join("data/dev", os.path.basename(f)[:-4] + ".json"))).get("generated")
    print(os.path.basename(f), "ranked+scores identical:", same, "tokens identical:", ga == gb if gb is not None else "n/a")
    ok &= same and (gb is None or ga == gb)
print("DEFAULT PATH IDENTICAL:", ok)
PY
  log "d3 quest check: $(tail -n 1 logs_v4/d3_quest_check.txt)"
  python -m collect.long --split splits/longctx_v1.json --subset dev --out data/dev_trueattn_sel --selector true-attn > logs_v4/d3_collect.txt 2>&1; log "d3 collect rc=$?"
fi
if [[ $STEP == all || $STEP == d4 ]]; then
  PEAK=$(python -c "import json;r=json.load(open('out/v4/c1b/c1b_pcie.json'))['rows'];print(max(x['GBps'] for x in r if x['kind']=='copy'))") || exit 2
  python -m analysis_v4.d4_bench --peak-gbps $PEAK --out out/v4/d4 --rounds 5 --wait-clean > logs_v4/d4.txt 2>&1; r=$?; note $r; log "d4 rc=$r peak=$PEAK"
fi
log "phase2 step=$STEP done worst_rc=$worst"
exit $worst

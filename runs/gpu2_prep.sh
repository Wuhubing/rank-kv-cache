#!/bin/bash
# Section 8.11: untimed GPU work of rkv-v4 on a second card. Run on wulab2 from a separate checkout (so the main queue's code is
# never changed under a running item), inside tmux:
#   tmux new-session -d -s wb-rkv-gpu2-d2prep "bash runs/gpu2_prep.sh"
# Waits (10-minute checks) for the lock /data/weibing/projects/rank-kv-cache/GPU2_LOCK (mkdir, atomic; rkv-pr10's re-collection
# has priority and takes it first) and for a card that is not card 2, not the main queue's card, with no process at all.
# Work: D2 preparation runs (--prep-only) for every D2 invocation of runs/run_phase2.sh, saved to
# /data/weibing/projects/rkv-v4/out/v4/d2_prep/<name>/ for the timed runs (--prep-from). The lock is removed at the end and on
# signals. This session is not a wb-rkv-learn-* / wb-rkv-short-* session, so it is never paused.
set -u
cd "$(dirname "$0")/.."
SESSION=${SESSION:-wb-rkv-gpu2-d2prep}
LOCK=/data/weibing/projects/rank-kv-cache/GPU2_LOCK
MAIN=/data/weibing/projects/rkv-v4
OUT=$MAIN/out/v4/d2_prep
LOG=$MAIN/results_v4/gpu2.log
mkdir -p $OUT $MAIN/results_v4 $MAIN/logs_v4
log() { echo "$(date -u +%FT%TZ) [$SESSION] $*" | tee -a $LOG; }
HAVE=0
release() { [ $HAVE = 1 ] && grep -q "^$SESSION " $LOCK/owner 2>/dev/null && rm -rf $LOCK && log "lock released"; HAVE=0; }
trap 'release; exit 130' INT TERM HUP
trap release EXIT
main_card() {   # card of the main queue's running item (last "start" line without a later "end"), empty if none
  awk '/ start card=/{c=$0; sub(/.* start card=/,"",c); sub(/ .*/,"",c)} / end rc=/{c=""} END{print c}' $MAIN/results_v4/gpu_queue_status.log 2>/dev/null
}
pick_card() {
  local m map apps idx uuid
  m=$(main_card)
  map=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  while IFS=, read -r idx uuid; do
    uuid=$(echo $uuid | tr -d ' ')
    [ "$idx" = 2 ] || [ "$idx" = "$m" ] && continue
    echo "$apps" | grep -q "$uuid" || { echo $idx; return; }
  done <<< "$map"
}
while true; do
  if [ $HAVE = 0 ]; then
    c=$(pick_card)
    if [ -n "$c" ] && mkdir $LOCK 2>/dev/null; then
      HAVE=1; echo "$SESSION $c $(date -u +%FT%TZ)" > $LOCK/owner
      log "lock taken, card $c (main card: $(main_card))"; break
    fi
    log "waiting: lock $( [ -d $LOCK ] && cat $LOCK/owner 2>/dev/null || echo free ), clean card ${c:-none}"
    sleep 600 & wait $!
  fi
done
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$c TMPDIR=/data/weibing/tmp HF_HOME=/data/weibing/cache/huggingface OMP_NUM_THREADS=8
python -m pytest tests/test_gpu_bench_batch2.py tests/test_pool_gpu.py -q -p no:cacheprovider \
    --deselect "tests/test_gpu_bench_batch2.py::test_overlap_modes_agree[True]" > $MAIN/logs_v4/gpu2_pytest.txt 2>&1
r=$?; log "gpu pytest on card $c rc=$r: $(tail -n 1 $MAIN/logs_v4/gpu2_pytest.txt)"; [ $r -ne 0 ] && exit 2
SL=results_v4/d2_memory_batch/slots
D2="python -m analysis_v4.d2_bench --prep-only --retries 2"
worst=0
one() { local name=$1; shift
  if [ -f $OUT/$name/prep.json ] && python -c "import json,sys;sys.exit(json.load(open('$OUT/$name/meta.json')).get('exit_code',1))" 2>/dev/null; then
    log "$name already prepared"; return; fi
  $D2 "$@" --out $OUT/$name > $MAIN/logs_v4/gpu2_d2prep_$name.txt 2>&1; local r=$?; [ $r -gt $worst ] && worst=$r; log "d2 prep $name rc=$r"; }
one lru_curve_b96 --slots $SL/slots.json --target-b 96 --lru-curve 16 20 24 28 32 36 40
one lru_curve_b128 --slots $SL/slots_B128.json --target-b 128 --lru-curve 24 28 32
for M in 24 28 32 36; do one b96_m$M --slots $SL/slots.json --target-b 96 --lru-batch $M; done
for M in 24 28 32; do one b128_m$M --slots $SL/slots_B128.json --target-b 128 --lru-batch $M; done
log "d2 prep done worst_rc=$worst; output $(du -sh $OUT | cut -f1)"
exit $worst

#!/bin/bash
# Section 8.11: run one untimed command on a second card under the GPU2 lock (same rules as runs/gpu2_prep.sh).
#   tmux new-session -d -s wb-rkv-gpu2-<what> "SESSION=wb-rkv-gpu2-<what> bash runs/gpu2_run.sh <command...>"
# Waits for the lock and a card that is not card 2, not the main queue's card, with no process; sets CUDA_VISIBLE_DEVICES;
# runs the command from this checkout; logs to results_v4/gpu2.log of the main project; removes the lock at the end / on signals.
set -u
cd "$(dirname "$0")/.."
SESSION=${SESSION:-wb-rkv-gpu2-run}
LOCK=/data/weibing/projects/rank-kv-cache/GPU2_LOCK
MAIN=/data/weibing/projects/rkv-v4
LOG=$MAIN/results_v4/gpu2.log
log() { echo "$(date -u +%FT%TZ) [$SESSION] $*" | tee -a $LOG; }
HAVE=0
release() { [ $HAVE = 1 ] && grep -q "^$SESSION " $LOCK/owner 2>/dev/null && rm -rf $LOCK && log "lock released"; HAVE=0; }
trap 'release; exit 130' INT TERM HUP
trap release EXIT
main_card() { awk '/ start card=/{c=$0; sub(/.* start card=/,"",c); sub(/ .*/,"",c)} / end rc=/{c=""} END{print c}' $MAIN/results_v4/gpu_queue_status.log 2>/dev/null; }
pick_card() {
  local m map apps idx uuid
  m=$(main_card); map=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  while IFS=, read -r idx uuid; do
    uuid=$(echo $uuid | tr -d ' ')
    [ "$idx" = 2 ] || [ "$idx" = "$m" ] && continue
    echo "$apps" | grep -q "$uuid" || { echo $idx; return; }
  done <<< "$map"
}
while true; do
  c=$(pick_card)
  if [ -n "$c" ] && mkdir $LOCK 2>/dev/null; then
    HAVE=1; echo "$SESSION $c $(date -u +%FT%TZ)" > $LOCK/owner; log "lock taken, card $c (main card: $(main_card)): $*"; break
  fi
  log "waiting: lock $( [ -d $LOCK ] && cat $LOCK/owner 2>/dev/null || echo free ), clean card ${c:-none}"
  sleep 600 & wait $!
done
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$c TMPDIR=/data/weibing/tmp HF_HOME=/data/weibing/cache/huggingface OMP_NUM_THREADS=8
"$@"; r=$?
log "rc=$r: $*"
exit $r

#!/bin/bash
# evidence-v4 GPU queue (task book 8.2, 8.8, 8.9). Runs on wulab2 inside tmux session wb-rkv-v4-queue:
#   tmux new-session -d -s wb-rkv-v4-queue "bash runs/gpu_queue.sh"
# Every 10 minutes: look for a card (not card 2) with no compute process; one line per check in results_v4/gpu_queue.log.
# Order (8.1 #3 / 8.9.6): D3 -> B5 -> D4 -> D2 -> C2 -> C1b -> hand-over to rkv-pr10 (GPU_TURN) -> C3 -> G5. Items count as
# done (results_v4/gpu_queue.done) only if the item exits 0 AND analysis_v4.check_outputs confirms the required configurations
# with >= 5 valid rounds per cell.
# Section 8.8: no host-load condition. Section 8.10 (supersedes the pausing of 8.9.1): our own wb-rkv-learn-* / wb-rkv-short-*
# jobs are paused by the drivers (analysis_v4.run_guard.Pauser) only during each timing run and its warm-up run: sessions are
# re-scanned before every pause, state T verified, re-checked every 60 s, resumed when the run ends. Preparation runs, waiting
# for a clean card and the time between runs are not paused. The drivers keep the paused pids in $RKV_PAUSED_FILE; if the
# queue is signalled it first ends the timing child's process group, then resumes whatever that file still lists.
# One instance at a time (flock); each instance has its own paused-pid file.
# Stops at 2026-12-10T00:00Z; items not done by then are written up as "not done: no clean card before the deadline".
set -u
cd /data/weibing/projects/rkv-v4
LOG=results_v4/gpu_queue.log
STL=results_v4/gpu_queue_status.log
DONE=results_v4/gpu_queue.done
LOCK=results_v4/gpu_queue.lock
PAUSED=results_v4/gpu_queue.paused.$$
TURN=/data/weibing/projects/rank-kv-cache/GPU_TURN
DEADLINE=$(date -u -d 2026-12-10T00:00:00Z +%s)
HANDBACK_LIMIT=$(date -u -d 2026-12-09T00:00:00Z +%s)
ITEMS="D3 B5 D4 D2 C2 C1b HANDOFF C3 G5"
mkdir -p results_v4 logs_v4
touch $DONE
exec 9>$LOCK
if ! flock -n 9; then echo "$(date -u +%FT%TZ) another queue instance holds $LOCK; exiting" >> $LOG; exit 1; fi
: > $PAUSED
export RKV_PAUSED_FILE=$PWD/$PAUSED
source runs/gpu_queue_lib.sh
st() { echo "$(now) $*" >> $STL; }
trap 'on_exit; exit 130' INT TERM HUP
trap on_exit EXIT

load1() { cut -d' ' -f1 /proc/loadavg; }
top_others() { ps -eo user:32,pcpu --sort=-pcpu --no-headers | awk '$1 != "weibing"' | head -3 | awk '{printf "%s:%s%% ", $1, $2}'; }
card_procs() {   # "idx:count" for every card
  local map apps idx uuid
  map=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
  while IFS=, read -r idx uuid; do
    uuid=$(echo $uuid | tr -d ' ')
    echo "$idx:$(echo "$apps" | grep -c "$uuid")"
  done <<< "$map"
}
clean_card() {   # first card != 2 with no process
  local c
  for c in $(card_procs); do
    [ "${c%%:*}" = 2 ] && continue
    [ "${c##*:}" = 0 ] && { echo ${c%%:*}; return; }
  done
}
is_timing() { case $1 in D3) return 1;; *) return 0;; esac; }
next_item() { local i; for i in $ITEMS; do grep -qx "$i" $DONE || { echo $i; return; }; done; }
contended() { awk "BEGIN{print ($1 >= 4) ? \"true\" : \"false\"}"; }

run_item() {   # $1 item, $2 card; the work runs in its own process group via run_timed
  local it=$1 c=$2
  case $it in
    D3) run_timed env CARD=$c STEP=d3 bash runs/run_phase2.sh ;;
    B5) run_timed env CARD=$c bash runs/run_b5.sh ;;
    D4) [ -f out/v4/c1b/c1b_pcie.json ] || run_timed env CARD=$c STEP=c1b bash runs/run_phase2.sh || return $?
        run_timed env CARD=$c STEP=d4 bash runs/run_phase2.sh ;;
    D2) run_timed env CARD=$c STEP=d2 bash runs/run_phase2.sh ;;
    C2) run_timed env CARD=$c STEP=c2 bash runs/run_phase2.sh ;;
    C1b) [ -f out/v4/c1b/c1b_pcie.json ] || run_timed env CARD=$c STEP=c1b bash runs/run_phase2.sh ;;
    C3) run_timed env CARD=$c bash runs/run_c3.sh ;;
    G5) if [ -f runs/run_g5.sh ]; then run_timed env CARD=$c bash runs/run_g5.sh; else st "G5: no run script prepared (optional item); skipped"; return 0; fi ;;
  esac
}

log "queue start (pid $$); items: $ITEMS; done so far: $(tr '\n' ' ' < $DONE)"
log "rules: section 8.10 (2026-11-29) - own CPU jobs paused only during each timing run (+ its warm-up), sessions re-scanned before every pause, verified T every 60 s, resumed at the end of the run (on signals only after the timing child is gone); otherwise as 8.9: clean card before / during (<=5 s) / after, card 2 never, one card at a time, unclean attempts discarded, items done only if exit 0 and outputs complete; no host-load condition (8.8)"
while true; do
  [ $(date +%s) -ge $DEADLINE ] && { log "deadline reached; not done: $(for i in $ITEMS; do grep -qx $i $DONE || echo -n "$i "; done)"; st "DEADLINE"; break; }
  it=$(next_item)
  [ -z "$it" ] && { log "all items done"; st "ALL DONE"; break; }
  if [ "$it" = HANDOFF ]; then
    if ! grep -q "^rkv-pr10" $TURN 2>/dev/null && ! grep -q "^rkv-v4" $TURN 2>/dev/null; then
      c=$(clean_card); echo "rkv-pr10 ${c:-none} $(now)" > $TURN; st "HANDOFF to rkv-pr10 (card ${c:-none})"; log "GPU_TURN -> rkv-pr10"
    fi
    if grep -q "^rkv-v4" $TURN 2>/dev/null; then echo HANDOFF >> $DONE; st "GPU_TURN back: $(cat $TURN)"; continue; fi
    if [ $(date +%s) -ge $HANDBACK_LIMIT ]; then echo HANDOFF >> $DONE; st "rkv-pr10 did not hand back by 2026-12-09T00:00Z; continuing"; continue; fi
    log "waiting for GPU_TURN to return ($(cat $TURN))"; nap 600; continue
  fi
  cp=$(card_procs | tr '\n' ' '); L=$(load1); c=$(clean_card)
  if [ -z "$c" ]; then log "procs[$cp] load=$L next=$it decision=wait (no clean card)"; nap 600; continue; fi
  log "procs[$cp] load=$L next=$it card=$c decision=run"
  st "$it start card=$c uuid=$(nvidia-smi -i $c --query-gpu=uuid --format=csv,noheader) load=$L cpu_contended=$(contended $L) top_other_cpu=[$(top_others)]"
  run_item $it $c; rc=$?
  resume_own
  L=$(load1)
  ok=1
  if [ $rc -eq 0 ]; then
    .venv/bin/python -m analysis_v4.check_outputs $it >> $LOG 2>&1 || ok=0
  else ok=0; fi
  st "$it end rc=$rc outputs_complete=$ok load=$L cpu_contended=$(contended $L) top_other_cpu=[$(top_others)]"
  if [ $ok = 1 ]; then echo $it >> $DONE; else log "$it not complete (rc=$rc, outputs_complete=$ok); will retry at next check"; nap 600; fi
done

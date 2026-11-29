#!/bin/bash
# evidence-v4 GPU queue (task book section 8.2). Runs on wulab2 inside tmux session wb-rkv-v4-queue:
#   tmux new-session -d -s wb-rkv-v4-queue "bash runs/gpu_queue.sh"
# Every 10 minutes: look for a card (not card 2) with NO compute process; log one line to results_v4/gpu_queue.log.
# Order (8.1 #3): D3 -> B5 -> D4 -> D2 -> C2 -> C1b -> hand over to rkv-pr10 (GPU_TURN) -> C3 -> G5. Done items are recorded
# in results_v4/gpu_queue.done (one per line); the queue resumes from the first item not in it.
# Collection items (D3 collection) need a clean card only; timing items also need a host 1-minute load < 4. For timing items,
# processes of weibing's own CPU sessions wb-rkv-learn-* / wb-rkv-short-* may be SIGSTOPped for the run and are SIGCONTed
# afterwards (trap on exit); nothing of any other user is ever touched. If the load is still >= 4 after pausing, keep waiting.
# Item start / end lines go to results_v4/gpu_queue_status.log (mirrored into STATUS.md from the mini).
# Stops at 2026-12-10T00:00Z; items not done by then are written up as "not done: no clean card before the deadline".
set -u
cd /data/weibing/projects/rkv-v4
LOG=results_v4/gpu_queue.log
STL=results_v4/gpu_queue_status.log
DONE=results_v4/gpu_queue.done
PAUSED=results_v4/gpu_queue.paused
TURN=/data/weibing/projects/rank-kv-cache/GPU_TURN
DEADLINE=$(date -u -d 2026-12-10T00:00:00Z +%s)
HANDBACK_LIMIT=$(date -u -d 2026-12-09T00:00:00Z +%s)
ITEMS="D3 B5 D4 D2 C2 C1b HANDOFF C3 G5"
mkdir -p results_v4 logs_v4
touch $DONE
now() { date -u +%FT%TZ; }
log() { echo "$(now) $*" >> $LOG; }
st() { echo "$(now) $*" >> $STL; }

own_pids() {   # pids in weibing's own wb-rkv-learn-* / wb-rkv-short-* tmux sessions (and their descendants)
  local s p
  for s in $(tmux ls -F '#{session_name}' 2>/dev/null | grep -E '^wb-rkv-(learn|short)-'); do
    for p in $(tmux list-panes -s -t "$s" -F '#{pane_pid}' 2>/dev/null); do
      echo $p; pgrep -u weibing -P $p 2>/dev/null
      for c in $(pgrep -u weibing -P $p 2>/dev/null); do pgrep -u weibing -P $c 2>/dev/null; done
    done
  done | sort -u
}
resume_own() {
  if [ -s $PAUSED ]; then
    for p in $(cat $PAUSED); do
      if [ "$(ps -o user= -p $p 2>/dev/null | tr -d ' ')" = weibing ]; then kill -CONT $p 2>/dev/null; fi
    done
    log "SIGCONT own pids: $(tr '\n' ' ' < $PAUSED)"
    : > $PAUSED
  fi
}
pause_own() {
  local pids; pids=$(own_pids)
  [ -z "$pids" ] && return
  for p in $pids; do
    if [ "$(ps -o user= -p $p 2>/dev/null | tr -d ' ')" = weibing ]; then kill -STOP $p 2>/dev/null && echo $p >> $PAUSED; fi
  done
  log "SIGSTOP own pids: $(tr '\n' ' ' < $PAUSED)"
}
trap 'resume_own; log "queue exit"; exit' EXIT INT TERM HUP

load1() { cut -d' ' -f1 /proc/loadavg; }
card_procs() {   # "idx:count" for every card
  local map; map=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  local apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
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

run_item() {   # $1 item, $2 card
  local it=$1 c=$2 rc=0
  case $it in
    D3) CARD=$c STEP=d3 bash runs/run_phase2.sh; rc=$? ;;
    B5) CARD=$c bash runs/run_b5.sh; rc=$? ;;
    D4) [ -f out/v4/c1b/c1b_pcie.json ] || { CARD=$c STEP=c1b bash runs/run_phase2.sh; }
        CARD=$c STEP=d4 bash runs/run_phase2.sh; rc=$? ;;
    D2) CARD=$c STEP=d2 bash runs/run_phase2.sh; rc=$? ;;
    C2) CARD=$c STEP=c2 bash runs/run_phase2.sh; rc=$? ;;
    C1b) [ -f out/v4/c1b/c1b_pcie.json ] && rc=0 || { CARD=$c STEP=c1b bash runs/run_phase2.sh; rc=$?; } ;;
    C3) CARD=$c bash runs/run_c3.sh; rc=$? ;;
    G5) if [ -f runs/run_g5.sh ]; then CARD=$c bash runs/run_g5.sh; rc=$?; else st "G5: no run script prepared (optional item); skipped"; rc=0; fi ;;
  esac
  return $rc
}

log "queue start; items: $ITEMS; done so far: $(tr '\n' ' ' < $DONE)"
while true; do
  [ $(date +%s) -ge $DEADLINE ] && { log "deadline reached; not done: $(for i in $ITEMS; do grep -qx $i $DONE || echo -n "$i "; done)"; st "DEADLINE"; break; }
  it=$(next_item)
  [ -z "$it" ] && { log "all items done"; st "ALL DONE"; break; }
  if [ "$it" = HANDOFF ]; then
    if ! grep -q "^rkv-pr10" $TURN 2>/dev/null && ! grep -q "^rkv-v4 back" $TURN 2>/dev/null; then
      c=$(clean_card); echo "rkv-pr10 ${c:-none} $(now)" > $TURN; st "HANDOFF to rkv-pr10 (card ${c:-none})"; log "GPU_TURN -> rkv-pr10"
    fi
    if grep -q "^rkv-v4" $TURN 2>/dev/null; then echo HANDOFF >> $DONE; st "GPU_TURN back: $(cat $TURN)"; continue; fi
    if [ $(date +%s) -ge $HANDBACK_LIMIT ]; then echo HANDOFF >> $DONE; st "rkv-pr10 did not hand back by 2026-12-09T00:00Z; continuing"; continue; fi
    log "waiting for GPU_TURN to return ($(cat $TURN))"; sleep 600; continue
  fi
  cp=$(card_procs | tr '\n' ' '); L=$(load1); c=$(clean_card)
  if [ -z "$c" ]; then log "procs[$cp] load=$L next=$it decision=wait (no clean card)"; sleep 600; continue; fi
  if is_timing $it; then
    if awk "BEGIN{exit !($L >= 4)}"; then
      pause_own; sleep 90; L=$(load1)
      if awk "BEGIN{exit !($L >= 4)}"; then resume_own; log "procs[$cp] load=$L next=$it card=$c decision=wait (load >= 4 after pausing own jobs)"; sleep 600; continue; fi
    fi
  fi
  log "procs[$cp] load=$L next=$it card=$c decision=run"
  st "$it start card=$c uuid=$(nvidia-smi -i $c --query-gpu=uuid --format=csv,noheader) load=$L"
  run_item $it $c; rc=$?
  resume_own
  st "$it end rc=$rc"
  [ $rc -eq 0 ] && echo $it >> $DONE || { log "$it failed rc=$rc; will retry at next check"; sleep 600; }
done

#!/bin/bash
# Functions of runs/gpu_queue.sh (section 8.9.1), sourced by it and by tests/test_gpu_queue_trap.py.
# Expects: LOG (log file), PAUSED (this instance's paused-pid file). Optional: OWN_PIDS_OVERRIDE (tests: fixed pid list).
now() { date -u +%FT%TZ; }
log() { echo "$(now) $*" >> "$LOG"; }
CHILD=""            # pid (= process group, started with setsid) of the running timing child
EXITING=0

descendants() {     # all descendants of the given pids (any depth), weibing's processes only
  local table; table=$(ps -u ${OWN_USER:-weibing} -o pid=,ppid=)
  local frontier="$*" found="" p
  while [ -n "$frontier" ]; do
    local next=""
    for p in $frontier; do
      next="$next $(echo "$table" | awk -v pp=$p '$2 == pp {print $1}')"
    done
    next=$(echo $next)
    found="$found $next"
    frontier="$next"
  done
  echo $found
}
own_pids() {        # weibing's wb-rkv-learn-* / wb-rkv-short-* sessions: pane processes and all their descendants
  if [ -n "${OWN_PIDS_OVERRIDE:-}" ]; then echo $OWN_PIDS_OVERRIDE; return; fi
  local s panes=""
  for s in $(tmux ls -F '#{session_name}' 2>/dev/null | grep -E '^wb-rkv-(learn|short)-'); do
    panes="$panes $(tmux list-panes -s -t "$s" -F '#{pane_pid}' 2>/dev/null)"
  done
  [ -z "$(echo $panes)" ] && return
  echo $panes $(descendants $panes) | tr ' ' '\n' | sort -u | tr '\n' ' '
}
is_weibing() { [ "$(ps -o user= -p "$1" 2>/dev/null | tr -d ' ')" = "${OWN_USER:-weibing}" ]; }
pstate() { local s; s=$(cat /proc/$1/stat 2>/dev/null) || { echo gone; return; }; s=${s##*) }; echo ${s%% *}; }
alive() { local st; st=$(pstate "$1"); [ "$st" != gone ] && [ "$st" != Z ]; }   # a reaped or zombie child is not alive

pause_own() {       # SIGSTOP every own pid, verify state T, record in $PAUSED
  local p pids; pids=$(own_pids)
  for p in $pids; do
    if is_weibing $p; then kill -STOP $p 2>/dev/null && { grep -qx $p "$PAUSED" 2>/dev/null || echo $p >> "$PAUSED"; }; fi
  done
  sleep 1
  verify_paused "after pause"
}
verify_paused() {   # every listed pid must be stopped ('T'); re-stop and log any that is not; also catch new descendants
  local p st bad="" all
  for p in $(own_pids); do
    if is_weibing $p && ! grep -qx $p "$PAUSED" 2>/dev/null; then kill -STOP $p 2>/dev/null && echo $p >> "$PAUSED"; bad="$bad new:$p"; fi
  done
  all=""
  for p in $(cat "$PAUSED" 2>/dev/null); do
    st=$(pstate $p)
    all="$all $p:$st"
    if [ "$st" != T ] && [ "$st" != gone ] && is_weibing $p; then kill -STOP $p 2>/dev/null; bad="$bad $p:$st->STOP"; fi
  done
  log "own-paused check ($1):$all${bad:+ | re-stopped:$bad}"
}
resume_own() {      # only when no timing child is alive
  if [ -n "$CHILD" ] && alive "$CHILD"; then log "resume_own refused: timing child $CHILD alive"; return 1; fi
  if [ -s "$PAUSED" ]; then
    local p
    for p in $(cat "$PAUSED"); do is_weibing $p && kill -CONT $p 2>/dev/null; done
    log "SIGCONT own pids: $(tr '\n' ' ' < "$PAUSED")"
    : > "$PAUSED"
  fi
}
stop_child() {      # end the timing child's whole process group and wait until it is gone
  [ -z "$CHILD" ] && return
  if alive "$CHILD"; then
    log "stopping timing child group $CHILD"
    kill -TERM -- -"$CHILD" 2>/dev/null
    local i=0
    while alive "$CHILD" && [ $i -lt 120 ]; do sleep 1; i=$((i + 1)); done
    alive "$CHILD" && { kill -KILL -- -"$CHILD" 2>/dev/null; sleep 2; }
  fi
  wait "$CHILD" 2>/dev/null
  CHILD=""
}
on_exit() {
  [ $EXITING = 1 ] && return
  EXITING=1
  stop_child
  resume_own
  log "queue exit (pid $$)"
}
run_timed() {       # run "$@" in its own session; re-verify the pause every 60 s while it runs; return its exit code
  setsid "$@" &
  CHILD=$!
  while alive "$CHILD"; do
    sleep ${RECHECK_S:-60} & wait $!
    alive "$CHILD" && [ -s "$PAUSED" ] && verify_paused "during run"
  done
  wait "$CHILD"; local rc=$?
  CHILD=""
  return $rc
}
nap() { sleep "$1" & wait $!; }     # interruptible sleep: traps run immediately

#!/bin/bash
# run-4090: Qwen3-0.6B system measurements on a single RTX 4090 (teammate's machine). See RUN_4090.md.
#
#   bash runs/run_4090.sh [--dry-run] selfcheck|probe|plan|c1b|b5|d4|d2|c2|all|check
#
# Environment: ROOT (repo, default: this script's repo), CARD (GPU index, default 0), HF_HOME (optional HF cache),
#   PY (python, default $ROOT/.venv/bin/python if present, else python3), ROUNDS (default 5), FORCE=1 (run despite a failed
#   self-check; recorded), REPLAN=1 (recompute results_4090/plan.json), D2_TOKENS (override D2's context; default = shared),
#   MEM_TOTAL_GB / MEM_AVAIL_GB / GPU_MEM_GB / PIN_ROUNDING (overrides; see analysis_v4/run4090.py).
# Outputs: results_4090/<exp>/ (driver outputs + machine.json + NOTES.md), logs in logs_4090/.
# Only existing drivers are called (analysis_v3.e_bench, analysis_v4.{c1b_pcie,d4_bench,d2_bench}); no policy logic here.
# Exit code: worst driver exit code (2 GPU tests failed, 3 card never clean / self-check failed, 4 cells missing,
#   5 correctness check failed, 6 not enough requests, 7 missing input such as the D2 slots files).
set -u
DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
CMD=${1:-help}
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT" || exit 1
CARD=${CARD:-0}
if [ -z "${PY:-}" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
ROUNDS=${ROUNDS:-5}
export CARD CUDA_VISIBLE_DEVICES=$CARD CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
[ -n "${HF_HOME:-}" ] && export HF_HOME
R4=results_4090
LG=logs_4090
PLAN=$R4/plan.json
[ $DRY = 0 ] && mkdir -p $R4 $LG
H="$PY -m analysis_v4.run4090"
SPLIT="--split splits/longctx_v1.json --frozen splits/heldout_frozen_v1.json"
worst=0
note_rc() { [ "$1" -gt "$worst" ] && worst=$1; return 0; }
# --dry-run writes nothing under results_4090/ or logs_4090/ (the plan goes to a temporary file)
log() { if [ $DRY = 1 ]; then echo "$(date -u +%FT%TZ) $*"; else echo "$(date -u +%FT%TZ) $*" | tee -a $LG/progress.txt; fi; }
notes() { local d=$1; shift; if [ $DRY = 1 ]; then echo "  [NOTES $d/NOTES.md] $*"; else mkdir -p "$d"; echo "- $(date -u +%FT%TZ) $*" >> "$d/NOTES.md"; fi; }

# run NAME CMD...: print; in --dry-run only print. Log in logs_4090/NAME.txt.
run() {
  local name=$1; shift
  echo "+ $* > $LG/$name.txt"
  [ $DRY = 1 ] && return 0
  "$@" > "$LG/$name.txt" 2>&1
}

is_oom() { grep -qiE "out of memory|OutOfMemoryError|cudaErrorMemoryAllocation|CUDA error: out of memory|cudaHostAlloc|pinned memory|Cannot allocate memory|MemoryError|Killed" "$1" 2>/dev/null; }

load_plan() {   # shared context for all experiments (results_4090/plan.json, written once; REPLAN=1 recomputes)
  local reuse="--reuse"; [ "${REPLAN:-0}" = 1 ] && reuse=""
  if [ $DRY = 1 ]; then
    local tmp; tmp=$(mktemp "${TMPDIR:-/tmp}/run4090_plan.XXXXXX"); rm -f "$tmp"
    [ -f $PLAN ] && [ -n "$reuse" ] && cp $PLAN "$tmp"
    PLAN=$tmp
    if [ ! -r /proc/meminfo ] && [ -z "${MEM_TOTAL_GB:-}" ]; then
      export MEM_TOTAL_GB=24 MEM_AVAIL_GB=22 GPU_MEM_GB=${GPU_MEM_GB:-23.6}
      echo "(dry-run: no /proc/meminfo here; assuming MEM_TOTAL_GB=24 MEM_AVAIL_GB=22 GPU_MEM_GB=$GPU_MEM_GB)"
    fi
  fi
  local v; v=$($H plan --shell --plan-file $PLAN $reuse) || { echo "plan failed"; exit 7; }
  eval "$v"
  echo "plan: $($H plan --plan-file $PLAN --reuse)"
}

downgrade() {   # after an out-of-memory / pinned-allocation failure: shrink the budget by 20 %, new shared plan
  local exp=$1 log=$2 shrink
  shrink=$($PY -c "import json;print(round(json.load(open('$PLAN')).get('shrink',1.0)*0.8,3))")
  local old="tokens=$TOKENS batch=$BATCH"
  eval "$($H plan --shell --plan-file $PLAN --shrink $shrink)"
  notes $R4/$exp "OOM / allocation failure (log $log); downgraded $old -> tokens=$TOKENS batch=$BATCH (budget x$shrink). Later experiments use the new plan; earlier ones keep theirs (see their machine.json)."
  log "$exp: OOM -> downgrade to tokens=$TOKENS batch=$BATCH"
}

start_exp() {   # start_exp EXP: machine.json (start), self-check, NOTES.md
  local exp=$1 d=$R4/$1
  [ $DRY = 0 ] && mkdir -p "$d"
  log "start $exp card=$CARD"
  if [ $DRY = 1 ]; then echo "+ $H machine --out $d --phase start --exp $exp --plan-file $PLAN"; echo "+ $H selfcheck --need-bytes <plan>"; return 0; fi
  $H machine --out "$d" --phase start --exp "$exp" --plan-file $PLAN
  local need; need=$($PY -c "import json;p=json.load(open('$PLAN'));print(max(p['pinned_bytes'].values()))")
  $H selfcheck --need-bytes "$need" > "$d/selfcheck_start.txt"; local sc=$?
  cat "$d/selfcheck_start.txt"
  if [ $sc -ne 0 ]; then
    if [ "${FORCE:-0}" = 1 ]; then notes "$d" "self-check FAILED, run anyway (FORCE=1): $(grep FAIL "$d/selfcheck_start.txt" | tr '\n' ' ')"
    else log "$exp: self-check failed (see $d/selfcheck_start.txt); not started"; return 3; fi
  fi
  notes "$d" "start: $($H plan --plan-file $PLAN --reuse); card $CARD; commit $(git rev-parse --short HEAD)"
}

end_exp() {     # end_exp EXP RC CHECK-ARGS...
  local exp=$1 rc=$2; shift 2
  local d=$R4/$exp
  [ $DRY = 1 ] && { echo "+ $H machine --out $d --phase end; $H check $*"; return 0; }
  $H machine --out "$d" --phase end --exp "$exp" --plan-file $PLAN
  local c; c=$($H check "$@" 2>&1); local crc=$?
  echo "$c" > "$d/check.txt"
  notes "$d" "end: driver rc=$rc; completeness: $(tail -n 1 <<< "$c")"
  log "end $exp rc=$rc check=$crc"
  note_rc "$rc"; [ $crc -ne 0 ] && note_rc 4
  return 0
}

gpu_tests() {   # on-card tests incl. the pool fix (section 8.9.2); failure -> exit 2
  run gpu_pytest_$1 $PY -m pytest tests/test_gpu_bench_batch2.py tests/test_c2_fullgpu.py tests/test_pool_gpu.py -q -p no:cacheprovider \
      --deselect "tests/test_gpu_bench_batch2.py::test_overlap_modes_agree[True]"
  local r=$?
  [ $DRY = 1 ] && return 0
  log "gpu pytest ($1) rc=$r: $(tail -n 1 $LG/gpu_pytest_$1.txt)"
  [ $r -ne 0 ] && { notes $R4/$1 "on-card tests failed (logs_4090/gpu_pytest_$1.txt); experiment not run"; return 2; }
  return 0
}

# ebench_cell EXP NAME ARGS...: one e_bench process (one batch), with one automatic OOM downgrade (re-planned batch)
ebench_cell() {
  local exp=$1 name=$2; shift 2
  run ${exp}_$name $PY -m analysis_v3.e_bench --out $R4/$exp/$name "$@"
  local r=$?
  if [ $DRY = 0 ] && [ $r -ne 0 ] && is_oom $LG/${exp}_$name.txt; then
    mv $R4/$exp/$name $R4/$exp/${name}_oom_$(date -u +%Y%m%dT%H%M%SZ) 2>/dev/null
    return 99
  fi
  return $r
}

do_c1b() {
  start_exp c1b || { note_rc $?; return; }
  run c1b $PY -m analysis_v4.c1b_pcie --out $R4/c1b; local r=$?
  end_exp c1b $r c1b --dir $R4/c1b
}

do_b5() {
  start_exp b5 || { note_rc $?; return; }
  gpu_tests b5 || { note_rc 2; return; }
  local EB="--wait-clean --wait-max 1800 --retries 2 --policy-impls v1 v2 --rounds $ROUNDS $SPLIT --p4-model 06b"
  local R r tries
  for R in $B5_BATCHES; do
    for kind in timing tput; do
      tries=0
      while :; do
        if [ $kind = timing ]; then
          ebench_cell b5 timing_b$R $EB --tokens $TOKENS --batches $R --timing --steps 72 --policies lru score ema alloc_ema belady pool
        else
          ebench_cell b5 tput_b$R $EB --tokens $TOKENS --batches $R --policies lru ema alloc_ema pool allmiss nofetch
        fi
        r=$?
        if [ $r -eq 99 ] && [ $tries -lt 2 ]; then
          tries=$((tries + 1)); downgrade b5 $LG/b5_${kind}_b$R.txt; R=$BATCH; continue
        fi
        break
      done
      [ $r -eq 99 ] && r=8
      log "b5 ${kind}_b$R rc=$r"
      end_exp b5 $r b5 --dir $R4/b5/${kind}_b$R --batches $R --rounds $ROUNDS
    done
  done
}

peak_gbps() { $PY -c "import json;r=json.load(open('$R4/c1b/c1b_pcie.json'))['rows'];print(max(x['GBps'] for x in r if x['kind']=='copy'))"; }

do_d4() {
  start_exp d4 || { note_rc $?; return; }
  local P
  if [ $DRY = 1 ]; then P='<peak from results_4090/c1b/c1b_pcie.json>'
  else P=$(peak_gbps) || { log "d4: C1b result missing - run c1b first"; notes $R4/d4 "not run: results_4090/c1b/c1b_pcie.json missing"; note_rc 7; return; }; fi
  notes $R4/d4 "C1b peak (copy) = $P GB/s; batch $D4_BATCH, context $TOKENS"
  local tries=0 r
  while :; do
    run d4 $PY -m analysis_v4.d4_bench --peak-gbps "$P" --batch $D4_BATCH --tokens $TOKENS --rounds $ROUNDS --wait-clean --out $R4/d4
    r=$?
    if [ $DRY = 0 ] && [ $r -ne 0 ] && is_oom $LG/d4.txt && [ $tries -lt 2 ]; then
      mv $R4/d4 $R4/d4_oom_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $R4/d4; tries=$((tries + 1)); downgrade d4 $LG/d4.txt; D4_BATCH=$BATCH; continue
    fi
    break
  done
  end_exp d4 $r d4 --dir $R4/d4 --rounds $ROUNDS
}

do_d2() {
  local SL=$R4/d2_slots_06b
  if [ ! -f $SL/slots.json ] || [ ! -f $SL/slots_B128.json ]; then
    log "d2: $SL/slots.json and slots_B128.json missing (0.6B B_pi, computed on wulab2 CPU and committed to this branch; see RUN_4090.md)"
    [ $DRY = 0 ] && { note_rc 7; return; }
  fi
  start_exp d2 || { note_rc $?; return; }
  gpu_tests d2 || { note_rc 2; return; }
  local T=${D2_TOKENS:-$TOKENS}
  [ "$T" != "$TOKENS" ] && notes $R4/d2 "D2_TOKENS=$T differs from the shared context $TOKENS (user decision)"
  local D2="$PY -m analysis_v4.d2_bench --wait-clean --wait-max 1800 --retries 2 --rounds $ROUNDS $SPLIT --p4-model 06b --tokens $T"
  local TB v r M
  for TB in 96 128; do
    local F=$SL/slots.json; [ $TB = 128 ] && F=$SL/slots_B128.json
    if [ $DRY = 1 ] && [ ! -f $F ]; then D2_MS='<M-from-d2plan>'; D2_CURVE='<batches-from-d2plan>'
    else
      v=$($H d2plan --slots $F --target-b $TB --tokens $T --plan-file $PLAN --shell) || { note_rc 7; continue; }
      eval "$v"
      [ $DRY = 0 ] && $H d2plan --slots $F --target-b $TB --tokens $T --plan-file $PLAN > $R4/d2/plan_b$TB.json
      [ $DRY = 1 ] && echo "  d2plan B$TB: budgets [$D2_MS] curve [$D2_CURVE]"
    fi
    notes $R4/d2 "B$TB: budgets M (LRU sequences) = [${D2_MS}], LRU curve = [${D2_CURVE}] (plan_b$TB.json lists skipped budgets and why)"
    if [ -n "$D2_CURVE" ]; then
      run d2_curve_b$TB $D2 --slots $F --target-b $TB --lru-curve $D2_CURVE --out $R4/d2/lru_curve_b$TB; r=$?
      end_exp d2 $r d2 --dir $R4/d2/lru_curve_b$TB --rounds $ROUNDS
    fi
    if [ -z "$D2_MS" ]; then
      notes $R4/d2 "B$TB: no KV-slot budget where a policy fits more sequences than LRU within host memory at context $T; budgets skipped (curve only)"
      continue
    fi
    for M in $D2_MS; do
      run d2_b${TB}_m$M $D2 --slots $F --target-b $TB --lru-batch $M --out $R4/d2/b${TB}_m$M; r=$?
      [ $DRY = 0 ] && [ $r -ne 0 ] && is_oom $LG/d2_b${TB}_m$M.txt && notes $R4/d2 "b${TB}_m$M: OOM (logs_4090/d2_b${TB}_m$M.txt); budget left out"
      end_exp d2 $r d2 --dir $R4/d2/b${TB}_m$M --rounds $ROUNDS
    done
  done
}

do_c2() {
  start_exp c2 || { note_rc $?; return; }
  local R r
  [ -z "$C2_BATCHES" ] && { notes $R4/c2 "no C2 batch fits"; return; }
  for R in $C2_BATCHES; do
    ebench_cell c2 c2_b$R --wait-clean --wait-max 1800 --retries 2 --rounds $ROUNDS $SPLIT --tokens $TOKENS --batches $R --policies lru ema fullgpu
    r=$?
    [ $r -eq 99 ] && { notes $R4/c2 "c2_b$R: OOM (full KV on the GPU does not fit); this and larger batches skipped"; note_rc 8; break; }
    end_exp c2 $r c2 --dir $R4/c2/c2_b$R --batches $R --rounds $ROUNDS
  done
}

do_check() {
  local d
  for d in $R4/c1b; do [ -d $d ] && $H check c1b --dir $d; done
  for d in $R4/b5/*_b* $R4/c2/c2_b*; do
    [ -d "$d" ] || continue; case $d in *_oom_*) continue;; esac
    local k=b5; [[ $d == *c2/* ]] && k=c2
    $H check $k --dir $d --batches ${d##*_b} --rounds $ROUNDS
  done
  [ -d $R4/d4 ] && $H check d4 --dir $R4/d4 --rounds $ROUNDS
  for d in $R4/d2/*/; do [ -f $d/meta.json ] && $H check d2 --dir $d --rounds $ROUNDS; done
  return 0
}

case $CMD in
  selfcheck) $H selfcheck; exit $? ;;
  probe) [ $DRY = 1 ] && { echo "+ $H probe-pin --out $R4/pin_probe.json"; exit 0; }; $H probe-pin --out $R4/pin_probe.json; exit $? ;;
  plan) load_plan ;;
  c1b) load_plan; do_c1b ;;
  b5) load_plan; do_b5 ;;
  d4) load_plan; do_d4 ;;
  d2) load_plan; do_d2 ;;
  c2) load_plan; do_c2 ;;
  all) load_plan; do_c1b; do_b5; do_d4; do_d2; do_c2 ;;
  check) do_check ;;
  *) sed -n 2,14p "$0"; exit 0 ;;
esac
log "$CMD done worst_rc=$worst"
exit $worst

"""Sections 8.9.1 / 8.10: when the queue is signalled while a timing child runs (the child - the driver - pauses our own jobs
and lists them in $RKV_PAUSED_FILE), the queue resumes them only after the child's process group is gone; the trap runs once.
Linux only (/proc)."""
import getpass
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")


def state(pid):
    try:
        s = open(f"/proc/{pid}/stat").read()
        return s[s.rindex(")") + 2]
    except OSError:
        return "gone"


def test_trap_waits_for_the_timing_child_before_resuming(tmp_path):
    own = subprocess.Popen(["sleep", "300"])            # stands in for one of our own CPU jobs
    log, paused, childpid = tmp_path / "q.log", tmp_path / "paused", tmp_path / "child.pid"
    harness = f"""
set -u
LOG={log}; PAUSED={paused}; OWN_PIDS_OVERRIDE={own.pid}; OWN_USER={getpass.getuser()}; RECHECK_S=1
source {ROOT}/runs/gpu_queue_lib.sh
trap 'on_exit; exit' INT TERM HUP
trap on_exit EXIT
run_timed bash -c 'echo $$ > {childpid}; kill -STOP {own.pid}; echo {own.pid} > {paused}; trap "sleep 3; exit 0" TERM; while true; do sleep 0.2; done'
"""
    h = subprocess.Popen(["bash", "-c", harness])
    try:
        for _ in range(100):
            if childpid.exists() and childpid.read_text().strip():
                break
            time.sleep(0.1)
        child = int(childpid.read_text())
        time.sleep(1.5)
        assert state(own.pid) == "T"                     # paused while the child runs
        os.kill(h.pid, signal.SIGTERM)
        violations = 0
        t0 = time.time()
        while h.poll() is None and time.time() - t0 < 30:
            if state(child) not in ("gone", "Z") and state(own.pid) != "T":
                violations += 1
            time.sleep(0.05)
        assert h.poll() is not None
        assert violations == 0                           # never resumed while the child was alive
        assert state(child) in ("gone", "Z")
        assert state(own.pid) in ("S", "R")              # resumed afterwards
        text = log.read_text()
        assert text.count("queue exit") == 1
        assert f"SIGCONT own pids: {own.pid}" in text
    finally:
        own.kill()
        if h.poll() is None:
            h.kill()


def test_resume_refused_while_child_alive(tmp_path):
    own = subprocess.Popen(["sleep", "300"])
    log, paused = tmp_path / "q.log", tmp_path / "paused"
    harness = f"""
LOG={log}; PAUSED={paused}; OWN_PIDS_OVERRIDE={own.pid}; OWN_USER={getpass.getuser()}
source {ROOT}/runs/gpu_queue_lib.sh
pause_own
setsid sleep 5 & CHILD=$!
resume_own; echo "rc=$?"
kill -TERM -- -$CHILD; wait $CHILD; CHILD=""
resume_own; echo "rc2=$?"
"""
    try:
        out = subprocess.run(["bash", "-c", harness], capture_output=True, text=True, timeout=30).stdout
        assert "rc=1" in out and "rc2=0" in out
        assert "resume_own refused" in log.read_text()
        assert state(own.pid) in ("S", "R")
    finally:
        own.kill()

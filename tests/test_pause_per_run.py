"""Section 8.10: our own CPU jobs are stopped only while a timing run is in progress. Sessions are re-scanned before every
pause (a job that appears after the measurement started is stopped before the next timing run), nothing is stopped while
waiting for a clean card or during preparation runs, and everything is resumed when the run ends (also on exceptions).
Linux only (/proc)."""
import subprocess
import sys
import threading
import time

import pytest

from analysis_v4 import run_guard as rg

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")
STATE = lambda: {"other_pids": [], "cpu_contended": False}  # noqa: E731


def st(pid):
    return rg._state(pid)


def pauser(scan, tmp_path, recheck=0.2):
    return lambda: rg.Pauser(scan=scan, recheck=recheck, path=str(tmp_path / "paused"), log=lambda m: None)


def test_new_job_is_paused_before_the_next_timing_run(tmp_path):
    own = [subprocess.Popen(["sleep", "60"])]
    seen = []
    try:
        def run(expect):
            def work():
                time.sleep(0.4)
                seen.append({p.pid: st(p.pid) for p in own})
                return 1
            res, rec = rg.guarded(work, STATE, wait_max=1, poll=0.05, probe=lambda: [], pause=True,
                                  pauser_factory=pauser(lambda: [p.pid for p in own], tmp_path))
            assert rec["own_paused_all_stopped"] is True
            assert all(v == "T" for v in seen[-1].values()) and len(seen[-1]) == expect
        run(1)
        assert st(own[0].pid) in ("S", "R")                  # resumed after the run
        own.append(subprocess.Popen(["sleep", "60"]))        # a new own job appears after the measurement started
        assert st(own[1].pid) in ("S", "R")                  # not paused between runs
        run(2)                                               # re-scanned: both stopped during the next run
        assert all(st(p.pid) in ("S", "R") for p in own)
        assert (tmp_path / "paused").read_text() == ""      # nothing left listed after resuming
    finally:
        for p in own:
            p.kill()


def test_job_appearing_during_a_run_is_stopped_at_the_next_recheck(tmp_path):
    own = [subprocess.Popen(["sleep", "60"])]
    try:
        def work():
            own.append(subprocess.Popen(["sleep", "60"]))
            time.sleep(0.8)                                  # > recheck interval
            return st(own[1].pid)
        res, rec = rg.guarded(work, STATE, wait_max=1, poll=0.05, probe=lambda: [], pause=True,
                              pauser_factory=pauser(lambda: [p.pid for p in own], tmp_path, recheck=0.2))
        assert res == "T"
        assert all(st(p.pid) in ("S", "R") for p in own)
    finally:
        for p in own:
            p.kill()


def test_not_paused_while_waiting_for_a_clean_card_and_resumed_after(tmp_path):
    own = subprocess.Popen(["sleep", "60"])
    try:
        dirty = {"n": 4}
        during_wait = []

        def probe():
            if dirty["n"] > 0:
                dirty["n"] -= 1
                during_wait.append(st(own.pid))
                return [777]
            return []
        res, rec = rg.guarded(lambda: st(own.pid), STATE, wait_max=5, poll=0.05, wait_poll=0.05,
                              probe=probe, pause=True, pauser_factory=pauser(lambda: [own.pid], tmp_path))
        assert during_wait and all(s in ("S", "R") for s in during_wait)   # not stopped while waiting
        assert res == "T"                                                    # stopped during the timing run
        assert st(own.pid) in ("S", "R")                                     # resumed right after
    finally:
        own.kill()


def test_resumed_on_exception_and_prep_runs_not_paused(tmp_path):
    own = subprocess.Popen(["sleep", "60"])
    try:
        def boom():
            raise RuntimeError("x")
        with pytest.raises(RuntimeError):
            rg.guarded(boom, STATE, wait_max=1, poll=0.05, probe=lambda: [], pause=True,
                       pauser_factory=pauser(lambda: [own.pid], tmp_path))
        assert st(own.pid) in ("S", "R")
        res, rec = rg.guarded(lambda: st(own.pid), STATE, wait_max=1, poll=0.05, probe=lambda: [], pause=False)
        assert res in ("S", "R") and rec["own_paused_all_stopped"] == "not paused (not a timing run)"
        res, rec = rg.guarded(lambda: 1, STATE, wait_max=1, poll=0.05, probe=lambda: [], pause=True,
                              pauser_factory=pauser(lambda: [], tmp_path))
        assert rec["own_paused_all_stopped"] == "no own processes"
    finally:
        own.kill()


def test_pause_that_does_not_hold_makes_the_run_unclean(tmp_path):
    """A process that keeps running despite SIGSTOP (as a tmux pane root would) must invalidate the timing run."""
    own = subprocess.Popen(["sleep", "60"])
    try:
        class Leaky(rg.Pauser):
            def check(self, why):                # simulate a resumer: continue the process right after stopping it
                rec = super().check(why)
                rec["states"] = {p: "S" for p in rec["states"]}
                return rec
        res, rec = rg.guarded(lambda: 1, STATE, wait_max=1, poll=0.05, probe=lambda: [], pause=True,
                              pauser_factory=lambda: Leaky(scan=lambda: [own.pid], recheck=60, path=str(tmp_path / "p"),
                                                           log=lambda m: None, roots=lambda: []))
        assert rec["own_paused_all_stopped"] is False and rec["clean"] is False
    finally:
        own.kill()


def test_tmux_pane_root_excluded_child_paused(tmp_path):
    """Real tmux: the pane root is not in own_pids (tmux would continue its process group); its child is, and stays stopped."""
    import shutil
    import uuid
    if not shutil.which("tmux"):
        pytest.skip("tmux missing")
    name = f"wb-rkv-short-pytest-{uuid.uuid4().hex[:6]}"
    subprocess.run(["tmux", "new-session", "-d", "-s", name, 'bash -c "sleep 120; true"'], check=True)
    try:
        time.sleep(1)
        root = int(subprocess.run(["tmux", "list-panes", "-s", "-t", name, "-F", "#{pane_pid}"], capture_output=True,
                                  text=True).stdout.split()[0])
        child = int(subprocess.run(["pgrep", "-P", str(root)], capture_output=True, text=True).stdout.split()[0])
        pids = rg.own_pids()
        assert child in pids and root not in pids and root in rg.pane_roots()
        pz = rg.Pauser(scan=lambda: [child], recheck=60, path=str(tmp_path / "p"), log=lambda m: None,
                       roots=lambda: [root])
        with pz:
            time.sleep(1.0)
            assert st(child) == "T"
        assert pz.summary() is True and st(child) in ("S", "R")
    finally:
        subprocess.run(["tmux", "kill-session", "-t", name])

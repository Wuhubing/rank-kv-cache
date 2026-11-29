"""Section 8.9.1 / 8.9.5: validity of every GPU timing run (used by analysis_v3/e_bench.py, analysis_v4/d2_bench.py,
d4_bench.py, c1b_pcie.py).

- strict wait: before any run (preparation, warm-up, timed) the card must have no other process; waiting longer than the cap
  raises UncleanCard (the driver then exits with a non-zero code so the queue retries later) - a run never starts on a busy card;
- in-run monitor: a background thread polls the card's compute processes every `poll` (<= 5) seconds; any foreign pid seen
  makes the attempt unclean;
- per run: card state before / after (`e_bench.gpu_state`: load, top other-user CPU, cpu_contended), monitor result, this
  process's CPU time and context switches (resource.getrusage), and the state of our own paused processes (pids from the file
  named by $RKV_PAUSED_FILE, written by runs/gpu_queue.sh; state letters from /proc/<pid>/stat, 'T' = stopped).
"""
import os
import resource
import subprocess
import threading
import time


class UncleanCard(RuntimeError):
    pass


def card_pids():
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    out = subprocess.run(["nvidia-smi", "-i", dev, "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    me = os.getpid()
    return [int(x) for x in out.split() if x.strip().isdigit() and int(x) != me]


def wait_clean_strict(max_s, poll=30, probe=card_pids):
    """Seconds waited until the card has no foreign process; raises UncleanCard after max_s."""
    t0 = time.time()
    while True:
        if not probe():
            return round(time.time() - t0, 1)
        if time.time() - t0 >= max_s:
            raise UncleanCard(f"card not clean after {max_s} s")
        time.sleep(poll)


class Monitor:
    """Polls the card every `poll` seconds in a thread; .foreign = set of foreign pids seen, .polls = number of polls."""

    def __init__(self, poll=2.0, probe=card_pids):
        self.poll, self.probe = min(poll, 5.0), probe
        self.foreign, self.polls = set(), 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.foreign.update(self.probe())
                self.polls += 1
            except Exception:      # noqa: BLE001 - a failed poll must not kill the measurement; counted as no poll
                pass
            self._stop.wait(self.poll)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=10)
        return False


def paused_states(path=None):
    """{pid: state letter} of our own paused processes listed in $RKV_PAUSED_FILE (empty if none)."""
    path = path or os.environ.get("RKV_PAUSED_FILE")
    out = {}
    if not path or not os.path.exists(path):
        return out
    for tok in open(path).read().split():
        if tok.isdigit():
            try:
                stat = open(f"/proc/{tok}/stat").read()
                out[int(tok)] = stat[stat.rindex(")") + 2]
            except OSError:
                out[int(tok)] = "gone"
    return out


def rusage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(cpu_s=r.ru_utime + r.ru_stime, vcsw=r.ru_nvcsw, ivcsw=r.ru_nivcsw)


def guarded(fn, state, *, wait_max=1800, poll=2.0, probe=card_pids):
    """Run fn() under the validity rules. Returns (result, record); record['clean'] is False if a foreign process was on the
    card before, during or after the run. Raises UncleanCard if the card does not become clean within wait_max."""
    waited = wait_clean_strict(wait_max, probe=probe)
    before, p0, u0 = state(), paused_states(), rusage()
    with Monitor(poll, probe) as mon:
        res = fn()
    u1, p1, after = rusage(), paused_states(), state()
    rec = dict(waited_s=waited, before=before, after=after, monitor_foreign_pids=sorted(mon.foreign),
               monitor_polls=mon.polls, cpu_s=u1["cpu_s"] - u0["cpu_s"], vol_ctx_switches=u1["vcsw"] - u0["vcsw"],
               invol_ctx_switches=u1["ivcsw"] - u0["ivcsw"], own_paused_before=p0, own_paused_after=p1,
               own_paused_all_stopped=all(v == "T" for v in list(p0.values()) + list(p1.values())) if (p0 or p1) else None)
    rec["clean"] = not (before.get("other_pids") or after.get("other_pids") or mon.foreign)
    rec["cpu_contended"] = bool(before.get("cpu_contended") or after.get("cpu_contended"))
    return res, rec

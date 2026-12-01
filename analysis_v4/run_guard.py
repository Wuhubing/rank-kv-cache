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
import signal
import subprocess
import threading
import time

OWN_SESSION_PREFIXES = ("wb-rkv-learn-", "wb-rkv-short-")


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


def pane_roots():
    """Pane root pids of our own wb-rkv-learn-* / wb-rkv-short-* tmux sessions."""
    try:
        names = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True).stdout.split()
    except OSError:
        return []
    roots = []
    for n in names:
        if n.startswith(OWN_SESSION_PREFIXES):
            out = subprocess.run(["tmux", "list-panes", "-s", "-t", n, "-F", "#{pane_pid}"], capture_output=True, text=True).stdout
            roots += [int(x) for x in out.split() if x.isdigit()]
    return roots


def own_pids():
    """Section 8.10: all descendants (any depth) of our own wb-rkv-learn-* / wb-rkv-short-* tmux sessions' pane processes,
    scanned afresh. The pane root processes themselves are NOT included: the tmux server sends SIGCONT to the process group of
    a pane whose root process stops, which would undo the pause of the whole group (found 2026-11-30, see docs/v4/B5.md); the
    roots are waiting shells, and Pauser records their state separately."""
    roots = pane_roots()
    if not roots:
        return []
    uid, children = os.getuid(), {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.stat(f"/proc/{d}").st_uid != uid:
                    continue
                st = open(f"/proc/{d}/stat").read()
                ppid = int(st[st.rindex(")") + 2:].split()[1])
                children.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError):
                continue
    found, frontier = set(), list(roots)
    while frontier:
        nxt = [c for p in frontier for c in children.get(p, []) if c not in found and c not in roots]
        found.update(nxt)
        frontier = nxt
    return sorted(found)


def _state(pid):
    try:
        st = open(f"/proc/{pid}/stat").read()
        return st[st.rindex(")") + 2]
    except OSError:
        return "gone"


class Pauser:
    """Section 8.10: stop our own CPU jobs only while a timing run is in progress. Scans the sessions afresh at every pause,
    verifies state T, re-scans and re-stops every `recheck` seconds during the run, resumes at the end (also on exceptions and
    SIGTERM / SIGINT / SIGHUP). The paused pids are kept in $RKV_PAUSED_FILE so runs/gpu_queue.sh can resume them after a hard
    kill of the driver. Only our own uid's processes are touched. log(msg) receives a line per pause, check and resume."""

    def __init__(self, scan=own_pids, recheck=60.0, path=None, log=None, roots=pane_roots):
        self.scan, self.recheck, self.roots = scan, recheck, roots
        self.log = log or (lambda m: print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), m, flush=True))
        self.path = path or os.environ.get("RKV_PAUSED_FILE")
        self.paused, self.history = [], []
        self._stop = threading.Event()
        self._t = None

    def _write(self):
        if self.path:
            with open(self.path, "w") as f:
                f.write("".join(f"{p}\n" for p in self.paused))

    def _stop_new(self):
        new = []
        for p in self.scan():
            if p not in self.paused:
                try:
                    if os.stat(f"/proc/{p}").st_uid != os.getuid():
                        continue
                    os.kill(p, signal.SIGSTOP)
                    self.paused.append(p)
                    new.append(p)
                except OSError:
                    continue
        self._write()
        return new

    def check(self, why):
        new = self._stop_new()
        time.sleep(0.2)
        states = {p: _state(p) for p in self.paused}
        bad = [p for p, s in states.items() if s not in ("T", "gone")]
        for p in bad:
            try:
                os.kill(p, signal.SIGSTOP)
            except OSError:
                pass
        roots = {p: _state(p) for p in self.roots()}
        rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), why=why, states=states, new=new, restopped=bad,
                   pane_roots_not_stopped=roots)
        self.history.append(rec)
        self.log(f"own-paused check ({why}): {states} new={new} restopped={bad} pane-roots(not stopped)={roots}")
        return rec

    def _loop(self):
        while not self._stop.wait(self.recheck):
            self.check("during run")

    def __enter__(self):
        self._old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
        for s in self._old:
            signal.signal(s, self._on_signal)
        self.check("before run")
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _on_signal(self, signum, frame):
        raise SystemExit(128 + signum)

    def resume(self):
        for p in self.paused:
            try:
                os.kill(p, signal.SIGCONT)
            except OSError:
                pass
        if self.paused:
            self.log(f"SIGCONT own pids: {self.paused}")
        self.history.append(dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), why="resume",
                                 pids=list(self.paused)))
        self.paused = []
        self._write()

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join(timeout=5)
        self.resume()
        for s, h in self._old.items():
            signal.signal(s, h)
        return False

    def summary(self):
        """'no own processes' or True / False: were all paused pids in state T at every check of this run."""
        checks = [h for h in self.history if "states" in h]
        if not any(h["states"] for h in checks):
            return "no own processes"
        return all(all(s in ("T", "gone") for s in h["states"].values()) and not h["restopped"] for h in checks)


GPU2_LOCK = "/data/weibing/projects/rank-kv-cache/GPU2_LOCK"


def second_card_job(lock=None):
    """Section 8.11 #4: is a job of ours running on a second card? Reads the GPU2 lock owner line ("<session> <card> <time>")
    and lists our wb-rkv-gpu2-* tmux sessions. {"present": bool, "lock_owner": str|None, "gpu2_sessions": [...]}."""
    lock = lock or os.environ.get("RKV_GPU2_LOCK", GPU2_LOCK)
    owner = None
    if os.path.isdir(lock):
        try:
            owner = open(os.path.join(lock, "owner")).read().strip() or "(lock held, owner file empty)"
        except OSError:
            owner = "(lock held, no owner file)"
    try:
        names = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True).stdout.split()
    except OSError:
        names = []
    sess = [n for n in names if n.startswith("wb-rkv-gpu2-")]
    return dict(present=bool(owner or sess), lock_owner=owner, gpu2_sessions=sess)


def rusage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(cpu_s=r.ru_utime + r.ru_stime, vcsw=r.ru_nvcsw, ivcsw=r.ru_nivcsw)


def guarded(fn, state, *, wait_max=1800, poll=2.0, probe=card_pids, pause=False, pauser_factory=None, wait_poll=30):
    """Run fn() under the validity rules. Returns (result, record); record['clean'] is False if a foreign process was on the
    card before, during or after the run. Raises UncleanCard if the card does not become clean within wait_max.
    pause=True (timing and warm-up runs, section 8.10): our own CPU jobs are stopped after the card is verified clean and resumed
    when the run ends; preparation runs and the wait are not paused."""
    waited = wait_clean_strict(wait_max, poll=wait_poll, probe=probe)
    g2_before = second_card_job()
    pz = (pauser_factory or Pauser)() if pause else None
    if pz:
        pz.__enter__()
    try:
        before, u0 = state(), rusage()
        with Monitor(poll, probe) as mon:
            res = fn()
        u1, after = rusage(), state()
    finally:
        if pz:
            pz.__exit__(None, None, None)
    rec = dict(waited_s=waited, before=before, after=after, monitor_foreign_pids=sorted(mon.foreign),
               monitor_polls=mon.polls, cpu_s=u1["cpu_s"] - u0["cpu_s"], vol_ctx_switches=u1["vcsw"] - u0["vcsw"],
               invol_ctx_switches=u1["ivcsw"] - u0["ivcsw"], own_pause=pz.history if pz else "not paused (not a timing run)",
               own_paused_all_stopped=pz.summary() if pz else "not paused (not a timing run)",
               second_card_job_before=g2_before, second_card_job_after=second_card_job(),
               second_card_job_present=bool(g2_before["present"]))
    rec["second_card_job_present"] = bool(g2_before["present"] or rec["second_card_job_after"]["present"])
    rec["clean"] = not (before.get("other_pids") or after.get("other_pids") or mon.foreign)
    if rec["own_paused_all_stopped"] is False:          # section 8.10: a timing run whose pause did not hold is not valid
        rec["clean"] = False
        rec["unclean_reason"] = "own CPU jobs not stopped during the run"
    rec["cpu_contended"] = bool(before.get("cpu_contended") or after.get("cpu_contended"))
    return res, rec

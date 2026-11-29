"""Run a list of jobs with a bounded number of worker processes (resource rules of TASK.md section 5).

  python -m analysis_learn.queue JOBS.txt --workers 11 [--max-load 44]

JOBS.txt: one job per line, `<done-marker path> <command ...>`; a job whose marker exists is skipped (resumable).
At most one job starts per pass (--gap seconds apart, so the load average reflects it). A new job starts only when fewer than --workers jobs run, the 1-minute load average is <= --max-load, and the STOP
file of rank-kv-cache is absent; with the STOP file present no new job starts and the runner exits after the
running jobs end. Each command runs under `nice -n 10` with one BLAS/OpenMP/torch thread and CUDA hidden.
"""
import argparse
import os
import shlex
import subprocess
import time
from pathlib import Path

STOP = "/data/weibing/projects/rank-kv-cache/STOP"
PATTERN = ("analysis_learn.run", "analysis_learn.dataset")


def live_jobs():
    """Command lines of this user's running analysis_learn job processes (from any queue)."""
    out = []
    uid = os.getuid()
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit():
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode().strip()
        except OSError:
            continue
        if any(f"-m {p} " in cmd for p in PATTERN) and not cmd.startswith(("nice", "bash", "sh ")):
            out.append(cmd)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--max-load", type=float, default=44.0)
    ap.add_argument("--logdir", type=Path, default=Path("logs/jobs"))
    ap.add_argument("--gap", type=float, default=75.0, help="seconds between passes (at most one start per pass)")
    a = ap.parse_args()
    a.logdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    def read():
        out = []
        for line in a.jobs.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                marker, cmd = line.split(None, 1)
                out.append((marker, cmd))
        return out
    running = {}
    failed = []
    started = set()
    todo = read()
    while todo or running:
        for p in [p for p in running if p.poll() is not None]:
            marker, cmd, t0 = running.pop(p)
            ok = p.returncode == 0 and Path(marker).exists()
            print(time.strftime("%FT%TZ", time.gmtime()), "END" if ok else f"FAIL({p.returncode})",
                  round(time.time() - t0), cmd, flush=True)
            if not ok:
                failed.append(cmd)
        stop = os.path.exists(STOP)
        live = live_jobs()
        todo = [] if stop else [(m, c) for m, c in read() if c not in started and not Path(m).exists()
                                and not any(c.split(None, 1)[1] in x for x in live)]
        while todo and len(live) < a.workers and os.getloadavg()[0] <= a.max_load:
            marker, cmd = todo.pop(0)
            started.add(cmd)
            log = open(a.logdir / (marker.replace("/", "_").strip("_") + ".log"), "w")
            log.write(cmd + "\n")
            log.flush()
            p = subprocess.Popen(["nice", "-n", "10"] + shlex.split(cmd), stdout=log, stderr=subprocess.STDOUT, env=env)
            running[p] = (marker, cmd, time.time())
            live.append(cmd)
            print(time.strftime("%FT%TZ", time.gmtime()), "START", p.pid, cmd, "->", log.name, flush=True)
            break                       # one start per pass: the 1-minute load average must see it first
        time.sleep(a.gap)
    print(time.strftime("%FT%TZ", time.gmtime()), "ALL DONE", "failed:", len(failed), flush=True)
    for c in failed:
        print("FAILED", c, flush=True)


if __name__ == "__main__":
    main()

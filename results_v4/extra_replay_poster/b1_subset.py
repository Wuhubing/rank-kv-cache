"""Manager helper (2026-12-01): analysis_v3.run replay b1, restricted to a config subset. Same run_job, same policies."""
import csv, sys
from multiprocessing import Pool
from pathlib import Path
from analysis_v3 import run, experiments
traces, out, procs = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
budgets = [int(b) for b in sys.argv[4].split(",")]
e = experiments.get("b1")
keep = [c for c in e.configs if c in ("lru", "belady") or c.startswith("ema_z:") or c.startswith("pow_norm_kth:")]
paths = sorted(str(p) for p in traces.glob("*.npz"))
jobs = [(p, "b1", c, budgets) for p in paths for c in keep]
out.mkdir(parents=True, exist_ok=True)
print(f"{len(keep)} configs x {len(paths)} traces = {len(jobs)} jobs, budgets {budgets}: {keep}", flush=True)
with Pool(procs) as pool, open(out / "misses.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["doc", "layer", "config", "B", "accesses", "misses", "compulsory"])
    for n, rows in enumerate(pool.imap(run.run_job, jobs, chunksize=1), 1):
        w.writerows(rows)
        if n % 10 == 0:
            print(f"{n}/{len(jobs)} jobs", flush=True); f.flush()
print(f"done {len(jobs)} jobs", flush=True)

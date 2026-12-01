"""B1-B4 and C1: evidence on the policy's cost (correctness, compute, memory, tails) and the bandwidth bound, from existing measurements and model configs only.

  python -m analysis_v4.b_systems        # writes results_v4/b_systems/*.csv and docs/v4/{B1,B2,B3,B4,C1}.md

B1 correctness: every throughput run in results_v3/e/*/raw records whether its selected pages (ranks) and generated
   tokens equal those of the preparation run of the same batch (ranks_equal_prep / tokens_equal_prep); counted here
   per configuration, excluding the bound runs that fetch nothing or everything (nofetch / allmiss).
B2 extra compute: analytic per-step, per-layer counts from the model configs.
B3 extra memory: per-page policy state against the GPU KV slots, from the same configs and the bench's dtypes.
B4 tail latency: per-step times of clean runs (no other process on the card before or after), 8 warm-up steps dropped.
C1 effective bandwidth: page bytes / D2 per-page cost (results_v3/e/*/summary/d2_model.csv) against PCIe 4.0 x16.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis_v4.common import write_csv

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "results_v3/e"
# Qwen3 configs (config.json of Qwen/Qwen3-0.6B and Qwen/Qwen3-8B); KV stored in bf16
MODELS = {"Qwen3-0.6B": dict(L=28, Hq=16, Hkv=8, d=128, hidden=1024),
          "Qwen3-8B": dict(L=36, Hq=32, Hkv=8, d=128, hidden=4096)}
PS, K, B = 16, 64, 96
KV_BYTES = 2           # bf16
STATE_BYTES = 4        # float32 policy state (gpu_bench_batch2.BTier2: ema, ema2 float32)
EMA_OPS, PL_OPS = 3, 35  # ops per resident page per step: EMA 3 (C5 convention), power law 3360/96 = 35 (C5)
PCIE4_X16 = 16e9 * 16 * 128 / 130 / 8  # 31.5 GB/s per direction (16 GT/s, 128b/130b)
BOUNDS = ("nofetch", "allmiss")
# measured, non-simulated throughput configurations (timing_06b uses CUDA events; slow_06b adds a simulated delay)
TAIL_DIRS = ["batch_06b", "batch_8b", "batch_8b_rerun", "batch_8b_12k", "ps32_06b", "ps64_06b", "k128_06b"]


def runs_of(d):
    out = []
    for f in sorted((E / d / "raw").glob("batch*.json*")):
        b = json.load(gzip.open(f, "rt")) if f.name.endswith(".gz") else json.loads(f.read_text())
        for r in b["runs"]:
            r["_file"] = str(f.relative_to(ROOT))
            r["_R"] = b["R"]
            r["_sim_ok"] = b.get("lru_misses_equal_simulator")
            out.append(r)
    return out


def clean(r):
    return not (r["before"]["other_pids"] or r["after"]["other_pids"])


def b1():
    rows = []
    for d in sorted(p.name for p in E.iterdir() if (p / "raw").is_dir()):
        rs = runs_of(d)
        pol = [r for r in rs if r["policy"] not in BOUNDS]
        rk = [r.get("ranks_equal_prep") for r in pol]
        tk = [r.get("tokens_equal_prep") for r in pol]
        sim = sorted({str(r["_sim_ok"]) for r in rs})
        rows.append(dict(config=d, runs=len(pol), policies=" ".join(sorted({r["policy"] for r in pol})),
                         ranks_equal=sum(v is True for v in rk), ranks_unequal=sum(v is False for v in rk),
                         ranks_unchecked=sum(v is None for v in rk), tokens_equal=sum(v is True for v in tk),
                         tokens_unequal=sum(v is False for v in tk), tokens_unchecked=sum(v is None for v in tk),
                         bound_runs_excluded=len(rs) - len(pol), lru_misses_equal_simulator=" ".join(sim)))
    return rows


def b2():
    rows = []
    for name, c in MODELS.items():
        for ctx in (16384, 32768):
            P = ctx // PS
            quest = 2 * (P * c["Hq"] * c["d"] * 2)              # FLOPs: q*min, q*max per page, head, dim (MAC = 2 FLOPs)
            attn = 2 * ((K * PS + PS // 2) * c["Hq"] * c["d"] * 2)  # FLOPs: QK^T and PV over K pages + the partial current page (8 tokens on average, as in results_v2/gpu/flops.csv)
            ema, pl = EMA_OPS * B, PL_OPS * B
            for R in (1, 32):
                rows.append(dict(model=name, context=ctx, batch=R, pages=P,
                                 quest_flops_layer=quest * R, attn_flops_layer=attn * R,
                                 ema_ops_layer=ema * R, powerlaw_ops_layer=pl * R,
                                 quest_attn_flops_step=(quest + attn) * R * c["L"],
                                 ema_ops_step=ema * R * c["L"], powerlaw_ops_step=pl * R * c["L"],
                                 ema_pct=100 * ema / (quest + attn), powerlaw_pct=100 * pl / (quest + attn)))
    return rows


def b3():
    rows = []
    for name, c in MODELS.items():
        for ctx in (16384, 32768):
            P = ctx // PS
            kv_slots = c["L"] * B * PS * 2 * c["Hkv"] * c["d"] * KV_BYTES          # GPU KV slots per sequence
            quest_meta = c["L"] * P * 2 * c["Hkv"] * c["d"] * 4                  # per-page min/max (float32, bench)
            kv_full = c["L"] * ctx * 2 * c["Hkv"] * c["d"] * KV_BYTES            # whole context (host tier)
            ema = c["L"] * B * 1 * STATE_BYTES
            pl = c["L"] * B * 16 * STATE_BYTES
            for R in (1, 32):
                rows.append(dict(model=name, context=ctx, batch=R, gpu_kv_slots_bytes=kv_slots * R,
                                 quest_metadata_bytes=quest_meta * R, full_kv_host_bytes=kv_full * R,
                                 ema_state_bytes=ema * R, ema_state_double_buffered_bytes=2 * ema * R,
                                 powerlaw_state_bytes=pl * R,
                                 ema_pct_of_kv_slots=100 * ema / kv_slots, powerlaw_pct_of_kv_slots=100 * pl / kv_slots,
                                 ema_pct_of_gpu_kv_plus_meta=100 * ema / (kv_slots + quest_meta)))
    return rows


def b4():
    rows, slow = [], []
    for d in TAIL_DIRS:
        rs = runs_of(d)
        warm = 8
        by = defaultdict(list)
        for r in rs:
            if clean(r):
                by[r["_R"], r["policy"]].append(r)
        for (R, p), lst in sorted(by.items()):
            lat = np.concatenate([np.array(r["lat_ms"][warm:]) for r in lst])
            pg = np.concatenate([np.array(r["page_step"][warm:], bool) for r in lst])
            q = np.percentile(lat, [50, 90, 99, 99.9])
            thr99 = q[2]
            top = lat >= thr99
            top1 = np.argsort(lat)[-max(1, len(lat) // 1000):]
            rows.append(dict(config=d, batch=R, policy=p, clean_runs=len(lst),
                             dropped_unclean=sum(1 for r in rs if r["_R"] == R and r["policy"] == p and not clean(r)),
                             steps=len(lat), p50_ms=q[0], p90_ms=q[1], p99_ms=q[2], p999_ms=q[3], max_ms=lat.max(),
                             page_step_share_all=pg.mean(), page_step_share_ge_p99=pg[top].mean(),
                             page_step_share_top_0_1pct=pg[top1].mean(),
                             p50_page_step_ms=float(np.median(lat[pg])) if pg.any() else float("nan"),
                             p50_other_ms=float(np.median(lat[~pg]))))
    return rows


def c1():
    rows = []
    for f in sorted(E.glob("*/summary/d2_model.csv")):
        for r in csv.DictReader(open(f)):
            if r["simulated"] == "True":
                continue
            bpm = float(r["b_ms_per_miss"])
            cfg = r["config"]
            tokens = 32 if cfg.startswith("ps32") else 64 if cfg.startswith("ps64") else 16
            page_bytes = tokens * 2 * 8 * 128 * KV_BYTES   # tokens per page x (K,V) x Hkv x d x 2 B (both models Hkv=8, d=128)
            e3 = float(r["ms_per_missed_page"]) if r.get("ms_per_missed_page") else float("nan")
            rows.append(dict(config=cfg, batch=int(r["R"]), page_bytes=page_bytes, d2_us_per_page=1e3 * bpm,
                             d2_GBps=page_bytes / (bpm * 1e-3) / 1e9 if bpm > 0 else float("nan"),
                             e3_us_per_page=1e3 * e3, e3_GBps=page_bytes / (e3 * 1e-3) / 1e9 if e3 > 0 else float("nan"),
                             pcie4_x16_GBps=PCIE4_X16 / 1e9,
                             d2_share_of_pcie=(page_bytes / (bpm * 1e-3)) / PCIE4_X16 if bpm > 0 else float("nan"),
                             lru_transfer_share=float(r["transfer_share_lru"]), source=str(f.relative_to(ROOT))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results_v4/b_systems")
    a = ap.parse_args()
    res = dict(b1_correctness=b1(), b2_compute=b2(), b3_memory=b3(), b4_tails=b4(), c1_bandwidth=c1())
    for k, rows in res.items():
        write_csv(a.out / f"{k}.csv", rows)
        print(f"== {k}")
        for r in rows:
            print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})


if __name__ == "__main__":
    main()

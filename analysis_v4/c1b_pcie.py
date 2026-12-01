"""C1b: peak pinned-host -> GPU copy bandwidth on the selected card (a few minutes).

  CUDA_VISIBLE_DEVICES=<card> python -m analysis_v4.c1b_pcie --out results_v4/c1b_pcie

For block sizes 64 KiB ... 1 GiB: a pinned host tensor is copied to the GPU (Tensor.copy_, non_blocking, one block per
copy), repeated until >= 2 GiB moved (>= 20 copies), timed with CUDA events; 5 repetitions, median reported. Also the
zero-copy gather path of gpu_bench_batch2 for reference: K pages of 64 KiB gathered from pinned memory by the Triton kernel
(_gather_b), the same kernel the benchmark uses for missed pages, at 1 / 8 / 32 requests x 64 pages per call.
The card's state (other processes before and after, temperature, clocks) is recorded.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis_v3.e_bench import gpu_state


def copy_bw(nbytes, reps=5):
    h = torch.empty(nbytes, dtype=torch.uint8).pin_memory()
    d = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    n = max(20, (2 << 30) // nbytes)
    out = []
    for _ in range(reps + 1):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        for _ in range(n):
            d.copy_(h, non_blocking=True)
        e1.record()
        torch.cuda.synchronize()
        out.append(n * nbytes / (e0.elapsed_time(e1) * 1e-3) / 1e9)
    del h, d
    return float(np.median(out[1:])), out[1:]


def gather_bw(R, reps=5, K=64, kvh=8, dim=128, pmax=1100):
    import gpu_bench_batch2 as gb2
    from gpu_bench import _HostPtr
    PS = 16
    n_el = kvh * PS * dim
    kh = torch.randn((R * pmax, kvh, PS, dim), dtype=torch.bfloat16).pin_memory()
    vh = torch.randn_like(kh).pin_memory()
    B = 96
    sk = torch.zeros((R * B, kvh, PS, dim), dtype=torch.bfloat16, device="cuda")
    sv = torch.zeros_like(sk)
    g = torch.Generator().manual_seed(0)
    src = torch.stack([torch.randperm(pmax, generator=g)[:K] for _ in range(R)]).int().cuda()
    dst = torch.stack([torch.randperm(B, generator=g)[:K] for _ in range(R)]).int().cuda()
    n = 50
    out = []
    for _ in range(reps + 1):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        for _ in range(n):
            gb2._gather_b[(R * K, n_el // 1024)](_HostPtr(kh), _HostPtr(vh), sk, sv, src, dst, pmax, B, n_el, 1024, KK=K)
        e1.record()
        torch.cuda.synchronize()
        out.append(n * R * K * 2 * n_el * 2 / (e0.elapsed_time(e1) * 1e-3) / 1e9)
    return float(np.median(out[1:])), out[1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from analysis_v4 import run_guard as rg
    rows = []

    def measure():
        for kib in (64, 256, 1024, 4096, 16384, 65536, 262144, 1048576):
            med, all_ = copy_bw(kib * 1024)
            rows.append(dict(kind="copy", block_KiB=kib, GBps=med, reps=all_))
            print(f"copy {kib:>8} KiB  {med:6.2f} GB/s", flush=True)
        for R in (1, 8, 32):
            med, all_ = gather_bw(R)
            rows.append(dict(kind="gather_b", requests=R, pages_per_call=R * 64, page_KiB=64, GBps=med, reps=all_))
            print(f"gather R={R:>2} ({R * 64} pages of 64 KiB)  {med:6.2f} GB/s", flush=True)

    rec = None
    for attempt in range(3):           # section 8.9.1: clean card before, during (monitor) and after; else retry / fail
        rows.clear()
        try:
            _, rec = rg.guarded(measure, gpu_state, wait_max=1800, pause=True)
        except rg.UncleanCard as e:
            rec = dict(clean=False, error=str(e))
        if rec["clean"]:
            break
    before, after = rec.get("before"), rec.get("after")
    a.out.mkdir(parents=True, exist_ok=True)
    if not rec["clean"]:
        (a.out / "c1b_pcie_unclean.json").write_text(json.dumps(dict(record=rec), indent=1, default=str))
        raise SystemExit(3)
    (a.out / "c1b_pcie.json").write_text(json.dumps(dict(rows=rows, before=before, after=after, record=rec,
                                                         torch=torch.__version__,
                                                         device=torch.cuda.get_device_name(0)), indent=1, default=str))


if __name__ == "__main__":
    main()

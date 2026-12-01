"""D4 interference process: occupies host->GPU PCIe bandwidth on the same card at a target rate, or (control) runs on the
card without copying.

  CUDA_VISIBLE_DEVICES=<card> python -m analysis_v4.d4_interferer --gbps 6.5 --block-mib 64 --report FILE
  CUDA_VISIBLE_DEVICES=<card> python -m analysis_v4.d4_interferer --control --report FILE

Copy mode: a pinned host buffer of --block-mib is copied to the GPU repeatedly; after each copy (synchronised) the process
sleeps until the next slot of a fixed schedule (block / rate), so the average rate is --gbps while each copy runs at link
speed. Control mode: the same process, CUDA context and memory, but instead of copies a tiny GPU kernel (a 1-element add)
every 3 ms. Runs until SIGTERM / SIGINT; then writes the achieved bytes, seconds and GB/s to --report (JSON).
"""
import argparse
import json
import signal
import time

import torch

STOP = False


def _stop(*_):
    global STOP
    STOP = True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gbps", type=float, default=0.0)
    ap.add_argument("--block-mib", type=int, default=64)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    n = a.block_mib << 20
    h = torch.empty(n, dtype=torch.uint8).pin_memory()
    d = torch.empty(n, dtype=torch.uint8, device="cuda")
    x = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    period = 0.003 if a.control or a.gbps <= 0 else n / (a.gbps * 1e9)
    moved, copies = 0, 0
    t0 = time.perf_counter()
    nxt = t0
    while not STOP:
        if a.control or a.gbps <= 0:
            x += 1
            torch.cuda.synchronize()
        else:
            d.copy_(h, non_blocking=True)
            torch.cuda.synchronize()
            moved += n
            copies += 1
        nxt += period
        dt = nxt - time.perf_counter()
        if dt > 0:
            time.sleep(dt)
        else:
            nxt = time.perf_counter()     # fell behind: do not burst to catch up
    el = time.perf_counter() - t0
    json.dump(dict(mode="control" if a.control or a.gbps <= 0 else "copy", target_gbps=a.gbps, block_mib=a.block_mib,
                   bytes=moved, copies=copies, seconds=el, achieved_gbps=moved / el / 1e9 if el else 0.0),
              open(a.report, "w"))


if __name__ == "__main__":
    main()

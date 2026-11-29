# C1b: peak pinned-host to GPU bandwidth

**Status: queued.** The GPU items now wait in `runs/gpu_queue.sh` (tmux `wb-rkv-v4-queue` on wulab2, task section 8.2) until a clean card appears; common deadline 2026-12-10T00:00Z (the earlier 6-hour skip rule was withdrawn on 2026-11-29 and the 01:41–07:41Z wait no longer counts as a skip). Queue order: D3 → B5 → D4 → D2 → C2 → C1b → hand-over to rkv-pr10 → C3 → G5.

Prepared: `analysis_v4/c1b_pcie.py` (copy bandwidth for blocks of 64 KiB to 1 GiB, and the benchmark's own zero-copy gather kernel
at 1 / 8 / 32 requests × 64 pages). Until it runs, C1 compares against the theoretical PCIe 4.0 ×16 rate (31.5 GB/s): the fetch path
reaches 26–27 GB/s, 82–87 % of it.

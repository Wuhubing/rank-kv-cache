# C1b: peak pinned-host to GPU bandwidth

**Status: not done (GPU).** Not done: no card met the GPU rules (task section 4: a card other than card 2 with no other process, and a 1-minute host load below 4) between 2026-11-29 01:41Z and 07:41Z. Cards 0, 1 and 3 carried other users' processes at 100 % utilisation throughout and the host load stayed at 24–50 (polled every 30 minutes, `STATUS.md`). After 6 hours of waiting the item is skipped (not BLOCKED).

Prepared: `analysis_v4/c1b_pcie.py` (copy bandwidth for blocks of 64 KiB to 1 GiB, and the benchmark's own zero-copy gather kernel
at 1 / 8 / 32 requests × 64 pages). Until it runs, C1 compares against the theoretical PCIe 4.0 ×16 rate (31.5 GB/s): the fetch path
reaches 26–27 GB/s, 82–87 % of it.

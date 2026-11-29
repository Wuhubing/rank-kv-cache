# results_4090 — RTX 4090 measurements (Qwen3-0.6B)

Written by `runs/run_4090.sh` (see `RUN_4090.md`). Label every number from here **"RTX 4090 measurement"** with its context
length and batch; never mix it with the RTX 6000 Ada (wulab2) results in one table.

```
results_4090/
  machine_check.txt          teammate: output of `free -g` and `nvidia-smi` (pasted by hand)
  pin_probe.json             pinned-memory rounding probe (`run_4090.sh probe`)
  plan.json                  shared configuration: tokens, batch, B5 / D4 / C2 batches, pinned budget, rounding, downgrades
  d2_slots_06b/              0.6B B_pi for D2 (slots.json, slots_B128.json; computed on the lab CPU, committed by us)
  c1b/      c1b_pcie.json                                  peak pinned-host -> GPU bandwidth
  b5/       timing_b<R>/{meta.json,batch<R>.json}          policy-phase timing, v1/v2 paired
            tput_b<R>/{meta.json,batch<R>.json}            throughput (incl. all-miss, no-fetch, pool)
  d4/       meta.json runs.json interferer_r<k>_<level>.json
  d2/       lru_curve_b96/ lru_curve_b128/ b<B>_m<M>/{meta.json,runs.json}  plan_b<B>.json
  c2/       c2_b<R>/{meta.json,batch<R>.json}              KV fully on the GPU vs offloaded
  <exp>/machine.json         machine and card state at start / end of the experiment
  <exp>/NOTES.md             plan, self-check, OOM downgrades, completeness, anything unusual
  <exp>/check.txt            last completeness check
  <exp>/*_oom_<time>/        output of a cell that ran out of memory (kept)
```

Logs: `logs_4090/` (`progress.txt` and one file per driver call). Files > 50 MB are not committed: compress and send them
separately, and list them in the experiment's `NOTES.md`.

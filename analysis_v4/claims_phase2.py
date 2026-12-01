"""Phase-2 (GPU) rows of docs/v4/CLAIMS.md, generated from the summary CSVs and written between
<!-- gen:claims_phase2 --> and <!-- /gen:claims_phase2 -->.

  python -m analysis_v4.claims_phase2 [--claims docs/v4/CLAIMS.md] [--check]
"""
import argparse
import csv
import re
from pathlib import Path


def rd(p):
    p = Path(p)
    return list(csv.DictReader(open(p))) if p.exists() else []


def f(x, n=2):
    return f"{float(x):.{n}f}"


def pct(x, n=1):
    return f"{(float(x) - 1) * 100:+.{n}f}"


def rows():
    out = []
    pp = rd("results_v4/b5/policy_phase.csv")
    v21 = rd("results_v4/b5/v2_vs_v1.csv")
    co = rd("results_v4/b5/conditions.csv")
    if pp:
        lru = {(r["config"], r["R"], r["impl"]): r for r in pp if r["policy"] == "lru"}
        k = ("Qwen3-8B 12K", "32")
        v1, v2 = lru[k + ("v1",)], lru[k + ("v2",)]
        t8 = [r for r in v21 if r["config"] == k[0] and r["R"] == k[1]]
        out.append(f"| S9 | The v2 policy kernel (PR #12) shortens the policy phase; end to end it adds "
                   f"{(min(float(r['v2_over_v1_throughput']) for r in t8) - 1) * 100:.1f}–{(max(float(r['v2_over_v1_throughput']) for r in t8) - 1) * 100:.1f} % "
                   f"throughput at 8B batch 32 | system measurement (contended host; v1 / v2 paired per round) | LRU policy phase, 8B 12K batch "
                   f"32: v1 {f(v1['policy_phase_ms'], 3)} [{f(v1['lo'], 3)}, {f(v1['hi'], 3)}] vs v2 "
                   f"{f(v2['policy_phase_ms'], 3)} [{f(v2['lo'], 3)}, {f(v2['hi'], 3)}] ms / step; v2 / v1 throughput "
                   f"{min(float(r['v2_over_v1_throughput']) for r in t8):.3f}–{max(float(r['v2_over_v1_throughput']) for r in t8):.3f} "
                   f"(all resolved there; 0.6B and 8B batch 16 mostly not resolved). CPU contention may amplify v2's advantage "
                   f"(load {min(float(r['load_min']) for r in co if r['kind'] == 'timing'):.0f}–"
                   f"{max(float(r['load_max']) for r in co if r['kind'] == 'timing'):.0f} in the timing runs) | "
                   f"`docs/v4/B5_results.md`, `results_v4/b5/` | `python -m analysis_v4.b5_summarize` (wulab2), "
                   f"`python -m analysis_v4.b5_page` |")
        tp = rd("results_v4/b5/throughput.csv")
        pool = [r for r in tp if r["policy"] == "pool"]
        out.append(f"| S10 | The pool (P4) in its Torch implementation is much slower than LRU end to end | system measurement | "
                   f"throughput ÷ LRU {min(float(r['ratio_vs_lru']) for r in pool):.2f}–"
                   f"{max(float(r['ratio_vs_lru']) for r in pool):.2f} (B5, 4 configurations); its policy phase is tens of ms "
                   f"per step | same | same |")
    d2 = rd("results_v4/d2_memory_batch/results/budget.csv")
    if d2:
        fused = [r for r in d2 if r["policy"] in ("ema", "alloc_ema")]
        best = max(fused, key=lambda r: float(r["ratio_vs_lru"]))
        em = rd("results_v4/d2_memory_batch/results/equal_miss.csv")
        ck = rd("results_v4/d2_memory_batch/results/checks.csv")
        bad = [r for r in em if r["policy_not_above_lru_timed"] != "True" or r["policy_not_above_lru_all"] != "True"]
        curve = [r for r in rd("results_v4/d2_memory_batch/results/curve.csv") if r["B"] == "b96"]
        lo, hi = min(curve, key=lambda r: int(r["R"])), max(curve, key=lambda r: int(r["R"]))
        pr = rd("results_v4/d2_memory_batch/results/pred.csv")
        ex = [int(r["R_policy"]) - int(r["R_lru"]) for r in pr if r["policy"] != "pool"]
        out.append(f"| S11 | Under a fixed KV-slot budget the policies' smaller footprint buys {min(ex)}–{max(ex)} more "
                   f"sequences and at most {pct(best['ratio_vs_lru'])} % throughput (8B, 16K), as LRU's flat batch curve predicts | system measurement (fixed KV-slot "
                   f"budget, not total memory) | EMA / allocation + EMA at their largest in-budget batch: "
                   f"{min(float(r['ratio_vs_lru']) for r in fused):.3f}–{max(float(r['ratio_vs_lru']) for r in fused):.3f} × "
                   f"LRU over {len({(r['B'], r['M_lru_seqs']) for r in d2})} budgets (best {best['policy']}, "
                   f"{best['B'][1:]} slots, {pct(best['ratio_vs_lru'])} % [{pct(best['ratio_lo'])}, {pct(best['ratio_hi'])}]); "
                   f"LRU {f(lo['tokens_per_s'], 1)} → {f(hi['tokens_per_s'], 1)} tok/s from batch {lo['R']} to {hi['R']}; "
                   f"GPU = simulator {sum(r['gpu_equals_simulator'] == 'True' for r in ck)}/{len(ck)}; equal misses vs "
                   f"LRU at the same batch {len(em) - len(bad)}/{len(em)} (exceptions: EMA at 128 slots) | "
                   f"`docs/v4/D2_results.md`, `results_v4/d2_memory_batch/results/` | `python -m analysis_v4.d2_summarize` "
                   f"(wulab2), `python -m analysis_v4.phase2_pages d2` |")
    d4 = rd("results_v4/d4_contention/summary/d4_summary.csv")
    if d4:
        lru = [r for r in d4 if r["policy"] == "lru"]
        gaps = [(float(r["ratio_vs_lru"]) - float(r["predicted_ratio"])) * 100 for r in d4 if r["policy"] != "lru"]
        us = [float(r["d2_us_per_miss"]) for r in lru if r["level"] != "control"]
        out.append(f"| S12 | Real PCIe contention from a second process does not enlarge the gains: the transfer share stays "
                   f"at most {max(float(r['lru_transfer_share']) for r in lru) * 100:.0f} % | system measurement | interferer up to {max(float(r['interferer_gbps']) for r in d4):.1f} GB/s "
                   f"(75 % of peak): µs per missed page {min(us):.2f}–{max(us):.2f}, LRU transfer share "
                   f"{min(float(r['lru_transfer_share']) for r in lru) * 100:.1f}–"
                   f"{max(float(r['lru_transfer_share']) for r in lru) * 100:.1f} %; gains flat across levels; 1 / (1 − s·r) "
                   f"within {min(gaps):+.2f} to {max(gaps):+.2f} points | `docs/v4/d4_contention.md`, "
                   f"`results_v4/d4_contention/summary/` | `python -m analysis_v4.phase2_summarize d4` (wulab2) |")
    c2 = [r for r in rd("results_v4/c2_full_gpu/summary/c2_summary.csv") if r["policy"] == "fullgpu"]
    if c2:
        out.append(f"| S13 | Offloading costs {min(float(r['offload_cost_share']) for r in c2) * 100:.0f}–"
                   f"{max(float(r['offload_cost_share']) for r in c2) * 100:.0f} % of the step at the batches where the whole KV fits on the GPU; this bounds "
                   f"what any replacement policy can recover there | system measurement | (LRU − full-GPU) / LRU median step "
                   f"{min(float(r['offload_cost_share']) for r in c2) * 100:.1f}–{max(float(r['offload_cost_share']) for r in c2) * 100:.1f} % "
                   f"(0.6B batch 1–16, 8B batch 4–8; larger batches do not fit) | `docs/v4/C2.md`, "
                   f"`results_v4/c2_full_gpu/summary/` | `python -m analysis_v4.phase2_summarize c2` (wulab2) |")
    c1 = rd("results_v4/c1b_pcie/summary/c1b_summary.csv")
    if c1:
        cp = max((r for r in c1 if r["kind"] == "copy"), key=lambda r: float(r["GBps_median"]))
        ga = [r for r in c1 if r["kind"] != "copy"]
        out.append(f"| S14 | Measured peak host → GPU bandwidth is {f(cp['GBps_median'])} GB/s ({float(cp['share_of_pcie4_x16']) * 100:.1f} % "
                   f"of PCIe 4.0 ×16); the benchmark's gather kernel reaches "
                   f"{min(float(r['GBps_median']) for r in ga) / float(cp['GBps_median']) * 100:.0f}–"
                   f"{max(float(r['GBps_median']) for r in ga) / float(cp['GBps_median']) * 100:.0f} % of it | system measurement | "
                   f"copy peak at {cp['block_KiB']} KiB blocks; gather {f(min(float(r['GBps_median']) for r in ga))}–"
                   f"{f(max(float(r['GBps_median']) for r in ga))} GB/s | `docs/v4/C1b.md`, `results_v4/c1b_pcie/summary/` | "
                   f"`python -m analysis_v4.phase2_summarize c1b` (wulab2) |")
    c3 = rd("results_v4/c3_long_context/summary/c3_summary.csv")
    if c3:
        sh = {r["tokens"]: float(r["lru_transfer_share"]) for r in c3}
        ema = {r["tokens"]: r for r in c3 if r["policy"] == "ema"}
        ks = sorted(sh, key=int)
        out.append(f"| S15 | At 24K and 32K prompts (0.6B, batch 14) the transfer share does not grow and the EMA stays within "
                   f"noise of LRU | system measurement (optional item; 14 exploratory 64K-set prompts cut) | LRU transfer share "
                   f"{sh[ks[0]] * 100:.1f} % ({ks[0]}) / {sh[ks[-1]] * 100:.1f} % ({ks[-1]}); EMA ÷ LRU "
                   f"{float(ema[ks[0]]['ratio_vs_lru']):.3f} [{float(ema[ks[0]]['ratio_lo']):.3f}, {float(ema[ks[0]]['ratio_hi']):.3f}] / "
                   f"{float(ema[ks[-1]]['ratio_vs_lru']):.3f} [{float(ema[ks[-1]]['ratio_lo']):.3f}, {float(ema[ks[-1]]['ratio_hi']):.3f}] | "
                   f"`docs/v4/C3.md`, `results_v4/c3_long_context/summary/` | `python -m analysis_v4.phase2_summarize c3` (wulab2) |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--claims", default="docs/v4/CLAIMS.md")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = Path(a.claims).read_text()
    block = "<!-- gen:claims_phase2 -->\n" + "\n".join(rows()) + "\n<!-- /gen:claims_phase2 -->"
    new = re.sub(r"<!-- gen:claims_phase2 -->.*?<!-- /gen:claims_phase2 -->", lambda m: block, text, flags=re.S)
    if a.check:
        raise SystemExit(0 if new == text else 1)
    Path(a.claims).write_text(new)
    print(block)


if __name__ == "__main__":
    main()

"""Section 8.6: table of the online reallocator before / after the capacity fix, generated from the CSVs.

  python -m analysis_v4.c4_fix_report      # prints the markdown tables used in docs/v4/c4_online_fix.md
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def rd(path, key):
    return {(r["B"], r["policy"]): r for r in csv.DictReader(open(ROOT / path))}


def main():
    out = ["| Model | B | G vs uniform anchors, old [CI] | fixed [CI] | Δ | share of the offline allocation's gain, old [CI] | fixed [CI] | Δ |",
           "|---|---|---|---|---|---|---|---|"]
    ovl = []
    for model, d in (("0.6B", "dev"), ("8B", "8b")):
        so, sn = rd(f"results_v3/c4/{d}/summary.csv", 0), rd(f"results_v4/c4_online_fix/{d}/summary.csv", 0)
        ho, hn = rd(f"results_v3/c4/{d}/shares.csv", 0), rd(f"results_v4/c4_online_fix/{d}/shares.csv", 0)
        for B in ("80", "96", "128", "256"):
            k = (B, "online(lodo)")
            go, gn = float(so[k]["G_uniform_anchors"]), float(sn[k]["G_uniform_anchors"])
            sh_o, sh_n = ho[k]["share_of_offline_gain"], hn[k]["share_of_offline_gain"]
            g_old = f"{go:.3f} [{float(so[k]['lo']):.3f}, {float(so[k]['hi']):.3f}]"
            g_new = f"{gn:.3f} [{float(sn[k]['lo']):.3f}, {float(sn[k]['hi']):.3f}]"
            if sh_o == "nan":
                s_old = s_new = "– (allocation uniform at 256)"
                ds = "–"
            else:
                s_old = f"{float(sh_o):.2f} [{float(ho[k]['share_lo']):.2f}, {float(ho[k]['share_hi']):.2f}]"
                s_new = f"{float(sh_n):.2f} [{float(hn[k]['share_lo']):.2f}, {float(hn[k]['share_hi']):.2f}]"
                ds = f"{float(sh_n) - float(sh_o):+.3f}"
            out.append(f"| {model} | {B} | {g_old} | {g_new} | {gn - go:+.4f} | {s_old} | {s_new} | {ds} |")
        chk = list(csv.DictReader(open(ROOT / f"results_v4/c4_online_fix/{d}/online_checks.csv")))
        same = sum(c["misses_old"] == c["misses_in_committed_table"] for c in chk)
        over = [c for c in chk if int(c["max_overflow_old"]) > 0]
        mx = max(int(c["max_overflow_old"]) for c in chk)
        mf = max(int(c["max_overflow_fixed"]) for c in chk)
        dm = [int(c["misses_fixed"]) - int(c["misses_old"]) for c in chk]
        ovl.append(f"| {model} | {len(chk)} | {same} / {len(chk)} | {len(over)} | {mx} | {mf} | {min(dm):+d} … {max(dm):+d} |")
    print("\n".join(out))
    print()
    print("| Model | online runs (14 docs × 4 budgets × 18 settings) | old replica = committed rows | runs with physical residency > L·B (old) | max excess pages (old) | max excess (fixed) | misses fixed − old, per run |")
    print("|---|---|---|---|---|---|---|")
    print("\n".join(ovl))


if __name__ == "__main__":
    main()

"""Section 8.3 #10: throughput ratio vs LRU against LRU's transfer share, measured on real PCIe (batch_06b, batch 32, no
added delay) and in the simulated slow tier (slow_06b, batch 32), with the 1 / (1 - s r) prediction (an upper bound: the
policy's own cost is not in it).

  python -m analysis_v4.speedup_plot      # results_v4/speedup_curve/speedup_curve.{png,csv}
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for f in ("results_v3/e/batch_06b/summary/speedup_curve.csv", "results_v3/e/slow_06b/summary/speedup_curve.csv"):
        for r in csv.DictReader(open(ROOT / f)):
            if r["R"] == "32" and r["policy"] in ("ema", "alloc_ema", "belady"):
                rows.append(r)
    out = ROOT / "results_v4/speedup_curve"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "speedup_curve.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    for pol, col in (("ema", "C0"), ("alloc_ema", "C1"), ("belady", "C2")):
        pts = sorted([r for r in rows if r["policy"] == pol], key=lambda r: float(r["transfer_share_lru"]))
        x = [100 * float(r["transfer_share_lru"]) for r in pts]
        y = [float(r["ratio"]) for r in pts]
        ax.plot(x, [float(r["d2_predicted_ratio"]) for r in pts], "--", color=col, lw=1, label=f"{pol}: 1/(1-s r), upper bound")
        ax.errorbar(x, y, yerr=[[float(r["ratio"]) - float(r["lo"]) for r in pts], [float(r["hi"]) - float(r["ratio"]) for r in pts]],
                    fmt="o", color=col, ms=4, label=f"{pol}: measured")
        pc = [r for r in pts if r["simulated"] == "False"]
        if pc:
            ax.scatter([100 * float(pc[0]["transfer_share_lru"])], [float(pc[0]["ratio"])], s=90, facecolors="none",
                       edgecolors="k", zorder=5)
    ax.annotate("real PCIe 4 (no delay)", (11.4, 1.0), xytext=(16, 0.985), arrowprops=dict(arrowstyle="->", lw=0.6), fontsize=7)
    ax.axhline(1, color="0.6", lw=0.8)
    ax.set_xlabel("LRU transfer share of the decode step (%), 0.6B batch 32")
    ax.set_ylabel("throughput relative to LRU")
    ax.set_title("Measured (PCIe, circled) and simulated slow tier", fontsize=9)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "speedup_curve.png", dpi=150)
    print("written", out)


if __name__ == "__main__":
    main()

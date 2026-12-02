#!/usr/bin/env python3
"""Draw every poster_demo figure at its printed size (mm) from data/*.csv; write SVG (text kept as text)
into figs/. Every string is >= FS_MIN pt at 100 % print scale. Widths come from data/fig_widths.json,
which scripts/measure_layout.py --write fills from the laid-out HTML (so figures are drawn at 1:1)."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

H = Path(__file__).resolve().parent.parent
D, FIG = H / "data", H / "figs"
FIG.mkdir(exist_ok=True)

for p in ("/System/Library/Fonts/HelveticaNeue.ttc",):
    try:
        font_manager.fontManager.addfont(p)
    except Exception:
        pass
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "svg.fonttype": "none", "font.size": 26, "axes.linewidth": 1.6,
    "xtick.major.width": 1.6, "ytick.major.width": 1.6, "xtick.major.size": 7, "ytick.major.size": 7,
})
FS = 26        # everything at 26 pt (poster body text is 34 pt)
FS_T = 28      # panel titles
# design tokens (same values as the HTML :root block)
# "Impression, Sunrise" palette (same values as the HTML :root block). Roles: sun = STEER only; glow = alloc + STEER
# and secondary emphasis; mist greys = structure, LRU and other baselines; deep blue-grey = Bélády and text.
MIST1, MIST2, MIST3, GLOW, SUN = "#D5D9DB", "#A9B6BE", "#7E93A0", "#F2A65A", "#D9542C"
DEEP, GLOW_S, MIST_L = "#34444E", "#FBE7D6", "#EEF0F1"
ACC, ACC_D, ACC_L, ACC_S = MIST3, DEEP, MIST_L, MIST2
GOLD, GOLD_S = SUN, GLOW_S
TXT, TXT2, MUTED, BORDER = "#1F2A30", "#4A5A64", MIST2, MIST1
MM = 1 / 25.4
W = json.loads((D / "fig_widths.json").read_text()) if (D / "fig_widths.json").exists() else {}


def rd(name):
    return list(csv.DictReader(open(D / name)))


def size(name, w_default, h):
    return (W.get(name, w_default) * MM, h * MM)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=FS, colors=TXT)


OVERLAPS = {}


def _check_overlaps(fig, name):
    """Text-vs-text and text-vs-plotted-line bounding-box intersections (display coords), for review."""
    import numpy as np
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = []
    for t in texts:
        bb = t.get_window_extent(r)
        if bb.width > 0 and bb.height > 0:
            boxes.append((t.get_text().replace("\n", " ")[:40], bb.expanded(1.0, 1.0)))
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ov = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
            if ov[0] > 1 and ov[1] > 1:
                hits.append(["text/text", boxes[i][0], boxes[j][0]])
    for ln in fig.findobj(matplotlib.lines.Line2D):
        if not ln.get_visible() or ln.get_label() == "_strike":
            continue
        try:
            xy = ln.get_transform().transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float))
        except Exception:
            continue
        if len(xy) < 1:
            continue
        # densify the polyline so segments crossing a box are caught
        if ln.get_linestyle() in ("None", "none", "", " ") or len(xy) < 2:
            pts = xy                                   # markers only: test the marker centres
        else:
            pts = np.concatenate([np.linspace(xy[k], xy[k + 1], 20) for k in range(len(xy) - 1)])
        for lab_, bb in boxes:
            inside = (pts[:, 0] > bb.x0 + 2) & (pts[:, 0] < bb.x1 - 2) & (pts[:, 1] > bb.y0 + 2) & (pts[:, 1] < bb.y1 - 2)
            if inside.any() and lab_ not in ("",):
                hits.append(["text/line", lab_, ln.get_label() or "line"])
    OVERLAPS[name] = hits


def save(fig, name):
    _check_overlaps(fig, name)
    fig.savefig(FIG / name, format="svg", transparent=True)
    fig.savefig(H / "build" / name.replace(".svg", "_preview.png"), dpi=72, facecolor="white")  # review only
    plt.close(fig)


# -------------------------------------------------------------------------------------------
# 1. Motivation: REPEAT misses per 1,000 page accesses at 96 slots/layer (dev docs). Repeat = all misses minus
#    first loads (policy-independent), so the LRU->Bélády bar ratio equals the quoted repeat-miss reduction.
# -------------------------------------------------------------------------------------------
def fig_motivation():
    rs = [r for r in rd("main_hit.csv") if r["B"] == "96"]
    _bel = [float(r["repeat_drop_pct"]) for r in rs if r["label"].startswith("Bélády")]
    GAP_ABOUT = 5 * round(sum(_bel) / len(_bel) / 5)
    assert all(abs(b - GAP_ABOUT) <= 2.5 for b in _bel), _bel   # "about 40%" must hold for both models
    cv = {r["model"]: r for r in rd("curves.csv") if r["B"] == "96" and r["policy"] == "LRU"}
    order = ["FIFO", "LFU", "LRU-2", "SIEVE", "ARC", "LRU", "Bélády (offline optimum)"]
    short = {"Bélády (offline optimum)": "Bélády"}
    fig, axes = plt.subplots(1, 2, figsize=size("motivation.svg", 250, 348), sharey=True)
    for ax, model in zip(axes, ("Qwen3-0.6B", "Qwen3-8B")):
        first = int(cv[model]["compulsory"]) / int(cv[model]["accesses"])
        v = {r["label"]: 1000 * (float(r["miss_rate_pct"]) / 100 - first) for r in rs if r["model"] == model}
        rd_bel = [float(r["repeat_drop_pct"]) for r in rs if r["model"] == model and r["label"].startswith("Bélády")][0]
        lru, bel = v["LRU"], v["Bélády (offline optimum)"]
        assert abs(100 * (1 - bel / lru) - rd_bel) < 0.06, (model, 100 * (1 - bel / lru), rd_bel)
        cv96 = {r["policy"]: r for r in rd("curves.csv") if r["model"] == model and r["B"] == "96"}
        rep = {p_: int(cv96[p_]["misses"]) - int(cv96[p_]["compulsory"]) for p_ in ("LRU", "Bélády")}
        gap = round(100 * (1 - rep["Bélády"] / rep["LRU"]), 1)            # 1 - Bélády / LRU repeat misses, 96 slots/layer
        assert gap == {"Qwen3-0.6B": 41.5, "Qwen3-8B": 40.2}[model], (model, gap)
        y = list(range(len(order)))[::-1]
        cols = [SUN if o.startswith("STEER") else (ACC if o == "LRU" else (ACC_D if o.startswith("Bélády") else MIST2)) for o in order]
        ax.barh(y, [v[o] for o in order], color=cols, height=0.68)
        for yi, o in zip(y, order):
            if o.startswith("Bélády") or o.startswith("STEER"):   # label inside the bar, clear of the LRU guide line
                ax.text(v[o] - 1.5, yi, f"{v[o]:.0f}", va="center", ha="right", fontsize=FS, color="white", fontweight="bold")
            else:
                ax.text(v[o] + 1.2, yi, f"{v[o]:.0f}", va="center", fontsize=FS, color=TXT)
        ax.plot([lru, lru], [-0.45, len(order) - 0.45], color=ACC, lw=1.6, ls=(0, (4, 3)), zorder=0, label="_lruguide")
        ax.set_xlim(0, 92)
        ax.set_xticks([0, 40, 80])
        ax.set_yticks(y)
        ax.set_yticklabels([short.get(o, o) for o in order], fontsize=FS)
        ax.set_title(model.replace("Qwen3-", "Qwen3 "), fontsize=FS_T, color=TXT, pad=10)
        clean(ax)
        ax.tick_params(axis="y", length=0)
        ax.annotate("", xy=(bel, -0.62), xytext=(lru, -0.62),
                    arrowprops=dict(arrowstyle="<->", color=GLOW, lw=2.6, shrinkA=0, shrinkB=0))
        ax.text((bel + lru) / 2, -0.85, f"{gap:.1f}%", va="top", ha="center", fontsize=FS, color=TXT2, fontweight="bold")
    fig.supxlabel("repeat misses / 1k accesses", fontsize=FS, x=0.6, y=0.02)
    axes[0].set_ylim(-1.55, len(order) - 0.45)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.93, bottom=0.1, wspace=0.2)
    save(fig, "motivation.svg")


# -------------------------------------------------------------------------------------------
# 2. Architecture / data-flow diagram (no data): CPU KV <-PCIe-> GPU page cache; Quest scores and selects top-64;
#    STEER reuses the same scores to refresh every cached page's EMA and picks the victim; optional global pool.
# -------------------------------------------------------------------------------------------
def fig_system():
    """One decode step as a flowchart (snake: 1-2-3 left to right, 4-5-6 right to left, 6 loops to 1), and the
    eviction-policy slot below it: LRU greyed and struck through, STEER plugged in, fed by Quest's scores."""
    w, h = size("system.svg", 340, 152)
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    W_, H_ = w / MM, h / MM
    ax.set_xlim(0, W_)
    ax.set_ylim(0, H_)
    ax.axis("off")
    LH = 11.6  # line height (mm) at 26 pt

    def box(x, y, bw, bh, lines, fc=MIST_L, ec=MIST3, lw=2.2, ls="-", col=None, bold_first=True, strike=False):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=3", fc=fc, ec=ec, lw=lw, ls=ls,
                                    zorder=2))
        n = len(lines)
        ts = []
        for k, ln in enumerate(lines):
            t = ax.text(x + bw / 2, y + bh / 2 + (n - 1) * LH / 2 - k * LH, ln, ha="center", va="center", fontsize=FS,
                        color=col or (ACC_D if k == 0 and bold_first else TXT),
                        fontweight="bold" if (k == 0 and bold_first) else "normal", zorder=3)
            ts.append(t)
        if strike:
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            inv = ax.transData.inverted()
            for t in ts:
                bb = t.get_window_extent(r)
                (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
                ax.plot([x0 - 1, x1 + 1], [(y0 + y1) / 2] * 2, color=TXT2, lw=2.6, zorder=4, label="_strike")

    def arrow(p0, p1, c=DEEP, lw=2.6, style="-|>", conn="arc3"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=26, lw=lw, color=c, zorder=5,
                                     connectionstyle=conn))

    def lab(x, y, t, ha="center", va="center", c=TXT2, bold=False):
        ax.text(x, y, t, ha=ha, va=va, fontsize=FS, color=c, fontweight="bold" if bold else "normal", zorder=6)

    # ---- flow: two rows of three steps -------------------------------------------------------------
    lm = 16                                  # left margin keeps room for the Quest -> STEER arrow
    bw, gx, bh = (W_ - lm - 2 - 2 * 22) / 3, 22, 27
    xs = [lm + i * (bw + gx) for i in range(3)]
    y1 = H_ - 2 - bh                         # top row
    y2 = y1 - 17 - bh                        # second row
    box(xs[0], y1, bw, bh, ["1  Quest scores", "every page"])
    box(xs[1], y1, bw, bh, ["2  Select", "top-64 pages"])
    box(xs[2], y1, bw, bh, ["3  In GPU cache?", "hit: use it"])
    box(xs[2], y2, bw, bh, ["4  Reserve slots:", "evict if needed"], ec=DEEP, lw=2.6)
    box(xs[1], y2, bw, bh, ["5  Fetch missing", "pages (PCIe)"])
    box(xs[0], y2, bw, bh, ["6  Sparse attention", "on the 64 pages"])
    arrow((xs[0] + bw + 1, y1 + bh / 2), (xs[1] - 1, y1 + bh / 2))
    arrow((xs[1] + bw + 1, y1 + bh / 2), (xs[2] - 1, y1 + bh / 2))
    arrow((xs[2] + bw / 2, y1 - 1), (xs[2] + bw / 2, y2 + bh + 1))
    lab(xs[2] + bw / 2 + 3, y1 - 8.5, "miss", ha="left")
    arrow((xs[2] - 1, y2 + bh / 2), (xs[1] + bw + 1, y2 + bh / 2))
    arrow((xs[1] - 1, y2 + bh / 2), (xs[0] + bw + 1, y2 + bh / 2))
    arrow((xs[0] + bw * 0.72, y2 + bh + 1), (xs[0] + bw * 0.72, y1 - 1))
    lab(xs[0] + bw * 0.72 + 3, y1 - 8.5, "next step", ha="left")

    # ---- the eviction-policy slot ------------------------------------------------------------------
    my = 2
    mh = y2 - 15 - my
    mx = lm
    ax.add_patch(FancyBboxPatch((mx, my), W_ - mx - 2, mh, boxstyle="round,pad=0,rounding_size=4", fc="white",
                                ec=MIST3, lw=2.4, ls=(0, (6, 3)), zorder=1))
    arrow((xs[2] + bw / 2, y2 - 1), (xs[2] + bw / 2, my + mh + 1))
    lab(xs[2] + bw / 2 + 3, y2 - 7.5, "calls", ha="left", c=ACC_D, bold=True)
    sw = (W_ - mx - 2) * 0.55
    sh = mh - 8 - 13                      # leave a label row at the top of the slot
    lab(mx + 5, my + mh - 7, "reuses Quest scores", ha="left", c=SUN, bold=True)
    box(mx + 4, my + 4, sw, sh,
        ["STEER: refresh all cached pages;", "evict the lowest EMA", "among unselected pages"],
        fc=GOLD_S, ec=SUN, lw=3.2)
    lx = mx + 4 + sw + 46
    lwid = W_ - 2 - 4 - lx
    yc = my + 4 + sh / 2
    box(lx, yc - 13, lwid, 26, ["LRU: evict least", "recently selected"], fc=MIST_L, ec=MIST2,
        col=TXT2, bold_first=False, strike=True)
    arrow((lx - 2, yc), (mx + 4 + sw + 2, yc), c=SUN, lw=3.0)
    lab((lx + mx + 4 + sw) / 2, yc + 8, "replaces", c=SUN, bold=True)
    # Quest scores -> STEER, routed down the left margin
    qx = lm / 2
    ax.plot([xs[0] - 1, qx, qx], [y1 + bh / 2, y1 + bh / 2, yc], color=SUN, lw=3.0, zorder=5)
    arrow((qx, yc), (mx + 3, yc), c=SUN, lw=3.0)
    save(fig, "system.svg")


# -------------------------------------------------------------------------------------------
# 3. Main result (block A): miss rate vs slots per layer (log-log) + a "gap closed (%)" strip per model.
#    Only LRU, STEER, Bélády and one grey legend entry for LFU / ARC / SIEVE / InfLLM port.
# -------------------------------------------------------------------------------------------
STY = {  # policy: (colour, lw, marker, z, label)
    "LFU": (MUTED, 2.0, "v", 2, "LFU"),
    "ARC": (MUTED, 2.0, "s", 2, "ARC"),
    "SIEVE": (MUTED, 2.0, "D", 2, "SIEVE"),
    "InfLLM (port)": (MUTED, 2.0, "^", 2, "InfLLM (port)"),
    "LRU": (ACC, 3.6, "o", 3, "LRU"),
    "STEER": (SUN, 5.0, "o", 5, "STEER"),
    "Bélády": (DEEP, 3.0, "*", 4, "Bélády (offline optimum)"),
}


def _curve(ax, rs, model, pols, ms=14):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    for p in pols:
        pts = sorted((int(r["B"]), float(r["miss_rate_pct"])) for r in rs if r["model"] == model and r["policy"] == p)
        c, lw, mk, z, lab = STY[p]
        ax.plot([x for x, _ in pts], [y for _, y in pts], color=c, lw=lw, ls=(0, (5, 3)) if p == "Bélády" else "-",
                marker=mk, ms=ms * (1.5 if mk == "*" else 1), mfc="white" if p == "LRU" else c, mec=c, mew=2.4,
                zorder=z, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(color=BORDER, lw=1.2)
    ax.set_axisbelow(True)
    clean(ax)


def fig_main():
    from matplotlib.lines import Line2D
    rs = rd("curves.csv")
    gp = rd("gap_closed.csv")
    XT = [64, 80, 96, 128, 192, 256, 384, 512]
    fig, axes = plt.subplots(2, 2, figsize=size("main.svg", 520, 142), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.64, 0.36], hspace=0.09, wspace=0.07))
    for j, model in enumerate(("Qwen3-0.6B", "Qwen3-8B")):
        ax, st = axes[0, j], axes[1, j]
        _curve(ax, rs, model, ["LFU", "ARC", "SIEVE", "InfLLM (port)", "LRU", "STEER", "Bélády"])
        ax.set_ylim(0.45, 20)
        ax.text(0.97, 0.95, model.replace("Qwen3-", "Qwen3 "), ha="right", va="top", transform=ax.transAxes,
                fontsize=FS_T, fontweight="bold", color=TXT)
        # gap-closed strip (B64 omitted: all policies tie, the gap is zero)
        st.axhline(0, color=ACC, lw=2.4)
        st.axhline(100, color=DEEP, lw=2.4, ls=(0, (5, 3)))
        for p in ("ARC", "SIEVE", "InfLLM (port)"):
            pts = sorted((int(g["B"]), float(g["gap_closed_pct"])) for g in gp if g["model"] == model and g["policy"] == p)
            st.plot([x for x, _ in pts], [y for _, y in pts], color=MUTED, lw=1.8, zorder=2)
        pts = sorted((int(g["B"]), float(g["gap_closed_pct"])) for g in gp if g["model"] == model and g["policy"] == "STEER")
        st.plot([x for x, _ in pts], [y for _, y in pts], color=SUN, lw=4.4, marker="o", ms=12, zorder=5)
        for x, y in pts:
            st.text(x, y + 9, f"{y:.0f}", ha="center", va="bottom", fontsize=FS, color=TXT)
        st.set_ylim(-18, 112)
        st.set_yticks([0, 50, 100])
        st.grid(axis="x", color=BORDER, lw=1.2)
        st.set_axisbelow(True)
        clean(st)
        st.set_xticks(XT)
        st.set_xticklabels([str(x) for x in XT])
        st.set_xlim(60, 560)
        st.set_xlabel("GPU slots per layer (log scale)", fontsize=FS)
        if j:
            ax.tick_params(labelleft=False)
            st.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("miss rate\n(%, log)", fontsize=FS)
    axes[0, 0].yaxis.set_label_coords(-0.095, 0.62)
    axes[1, 0].yaxis.set_label_coords(-0.095, 0.4)
    axes[1, 0].set_ylabel("gap\nclosed (%)", fontsize=FS)
    h, l = axes[0, 0].get_legend_handles_labels()
    keep = ["STEER", "LRU", "Bélády (offline optimum)"]
    grey = Line2D([], [], color=MUTED, lw=2.0, marker="s", ms=11)
    fig.legend([h[l.index(k)] for k in keep] + [grey], keep + ["LFU, ARC, SIEVE, InfLLM (re-impl.)"], loc="upper center",
               bbox_to_anchor=(0.52, 1.0), ncol=4, columnspacing=0.9, handletextpad=0.4, fontsize=FS, frameon=False,
               handlelength=2.0, borderpad=0.2)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.86, bottom=0.2)
    save(fig, "main.svg")


# -------------------------------------------------------------------------------------------
# 4. Block B: registered test set 3 (both models), variant ladder, repeat misses removed vs LRU at 96 slots/layer.
#    Bélády is a reference line, not a bar.
# -------------------------------------------------------------------------------------------
def fig_heldout():
    rs = rd("heldout.csv")
    rows = [("ema", "STEER", SUN, None), ("p2", "+ normalised power law", SUN, None),
            ("p4", "+ global pool across layers", GLOW_S, "//"), ("alloc_ema", "+ static per-layer allocation", GLOW, None)]
    sets = [("v3 · 0.6B", "Qwen3 0.6B", 1.0), ("v3 · 8B", "Qwen3 8B", 0.55)]
    fig, ax = plt.subplots(figsize=size("heldout.svg", 520, 98))
    hb = 0.36
    y0 = list(range(len(rows)))[::-1]
    for (c, lab, col, hatch), yi in zip(rows, y0):
        pair = []
        for k, (sname, mlab, alpha) in enumerate(sets):
            r = [x for x in rs if x["set"] == sname and x["config"] == c][0]
            v, lo, hi = float(r["repeat_drop_pct"]), float(r["lo_pct"]), float(r["hi_pct"])
            yy = yi + (0.2 if k == 0 else -0.2)
            ax.barh(yy, v, hb, color=col, alpha=alpha if hatch is None else 1, edgecolor=GLOW if hatch else "none",
                    hatch=hatch if k == 0 else ("//" if hatch else None), lw=1.4)
            ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], color=TXT, lw=1.6, capsize=0)
            pair.append((v, hi))
        best = c == "alloc_ema"
        ax.text(max(h_ for _, h_ in pair) + 0.5, yi, f"{pair[0][0]:.1f} / {pair[1][0]:.1f}", va="center", ha="left",
                fontsize=FS, color=SUN if best else TXT, fontweight="bold" if best else "normal")
    bel = [float([x for x in rs if x["set"] == s and x["config"] == "belady"][0]["repeat_drop_pct"]) for s, _, _ in sets]
    for k, b in enumerate(bel):  # one short reference segment per model, at its own value
        for yi in y0:
            yy = yi + (0.2 if k == 0 else -0.2)
            ax.plot([b, b], [yy - 0.19, yy + 0.19], color=DEEP, lw=3.2)
    ax.text(min(bel) - 0.6, y0[0] + 0.55, f"Bélády: {bel[0]:.1f}% (0.6B),\n{bel[1]:.1f}% (8B)", ha="right", va="top",
            fontsize=FS, color=DEEP)
    ax.set_yticks(y0)
    ax.set_yticklabels([lab for _, lab, _, _ in rows], fontsize=FS)
    ax.set_xlim(0, 44)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("repeat misses removed vs LRU (%) · 96 slots/layer · 95% intervals · 0.6B / 8B", fontsize=FS)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    clean(ax)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.29, right=0.985, top=0.98, bottom=0.3)
    save(fig, "heldout.svg")


# -------------------------------------------------------------------------------------------
# 5. Block C small chart: throughput vs LRU against the fetch share of an LRU step, one configuration
#    (Qwen3 0.6B, batch 32). Filled = plain PCIe run; open = simulated slow link. No model curve drawn.
# -------------------------------------------------------------------------------------------
def fig_slowlink():
    sl, pc = rd("slowlink.csv"), rd("pcie_point.csv")
    fig, ax = plt.subplots(figsize=size("slowlink.svg", 200, 130))
    ax.axvspan(15, 72, color=MIST1, alpha=0.7, lw=0, zorder=0)
    ax.text(44, -2.6, "Simulated slow link (open)", ha="center", va="bottom", fontsize=FS, color=TXT2, fontweight="bold")
    for pol, col, mk, lab in (("ema", SUN, "o", "STEER"), ("alloc_ema", GLOW, "P", "alloc. + STEER")):
        s = sorted((float(r["share_pct"]), float(r["gain_pct"])) for r in sl if r["policy"] == pol)
        p = [(float(r["share_pct"]), float(r["gain_pct"])) for r in pc if r["policy"] == pol][0]
        ax.plot([x for x, _ in s], [y for _, y in s], ls="none", marker=mk, ms=15, mfc="white", mec=col, mew=3, zorder=4)
        ax.plot([p[0]], [p[1]], ls="none", marker=mk, ms=15, mfc=col, mec=col, mew=3, zorder=4, label=lab)
    ax.axhline(0, color=ACC, lw=1.8)
    ax.text(0.5, 17.8, "No injected\ndelay (filled)", ha="left", va="top", fontsize=FS, color=TXT2)
    ax.annotate("", xy=(11.4, 1.0), xytext=(8, 12.8), arrowprops=dict(arrowstyle="-", color=TXT2, lw=1.4))
    ax.set_xlim(0, 75)
    ax.set_ylim(-3, 18)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_yticks([0, 5, 10])
    ax.set_xlabel("fetch share of LRU step (%)", fontsize=FS)
    ax.set_ylabel("Throughput gain\nvs LRU (%)", fontsize=FS)
    clean(ax)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=FS, frameon=False, handletextpad=0.2,
              borderaxespad=0.2)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.97, bottom=0.21)
    save(fig, "slowlink.svg")


# -------------------------------------------------------------------------------------------
# 6. QR code for the public repository (offline, segno)
# -------------------------------------------------------------------------------------------
def qr():
    import segno
    q = segno.make("https://github.com/Wuhubing/rank-kv-cache", error="m")
    q.save(str(FIG / "qr_github.svg"), scale=10, border=2, dark=TXT, light="white")
    q.save(str(H / "build" / "qr_github.png"), scale=12, border=4)


# -------------------------------------------------------------------------------------------
# 7. Method mini-figures (schematic, no data): EMA bars per cached page; fixed vs shared slot pool
# -------------------------------------------------------------------------------------------
def fig_ema():
    """Schematic (not measured data): two pages, one eviction moment, LRU vs STEER decision. No numbers."""
    import numpy as np
    w, h = size("ema.svg", 330, 90)
    fig, ax = plt.subplots(figsize=(w, h))
    x = np.linspace(0, 10, 400)
    zA = 0.55 * np.exp(-((x - 0.6) / 1.1) ** 2) - 0.75 * (1 / (1 + np.exp(-(x - 3.0) * 1.1)))   # selected, then falls away
    zB = -0.12 - 0.05 * np.sin(x * 1.3) + 0.24 / (1 + np.exp(-(x - 8.0) * 2.2))                 # hugs cutoff, crosses at ~8
    t_ev = 5.0
    xc = x[np.argmax(zB > 0)]                                                                     # where B crosses the cutoff
    ax.axhline(0, color=DEEP, lw=2.2, ls=(0, (6, 4)))
    ax.text(9.9, -0.04, "selection cutoff (z = 0)", ha="right", va="top", fontsize=FS, color=DEEP)
    ax.plot(x, zA, color=MIST3, lw=4.4)
    ax.plot(x, zB, color=SUN, lw=4.4)
    ax.text(1.75, 0.36, "Page A", ha="left", va="center", fontsize=FS, color=MIST3, fontweight="bold")
    ax.text(3.1, -0.27, "Page B", ha="left", va="top", fontsize=FS, color=SUN, fontweight="bold")
    ax.axvline(t_ev, color=TXT2, lw=1.8, ls=(0, (2, 3)))
    ax.text(t_ev - 0.15, 0.64, "cache full: evict one", ha="right", va="top", fontsize=FS, color=TXT2)
    ax.plot([xc], [0], marker="o", ms=13, mfc="white", mec=SUN, mew=3, zorder=5)
    ax.text(9.9, 0.66, "B returns:\nLRU × miss · STEER ✓ hit", ha="right", va="top", fontsize=FS, color=TXT)
    ax.text(0.15, -0.95, "Schematic (not measured data)", ha="left", va="bottom", fontsize=FS, color=TXT2, style="italic")
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.0, 0.7)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("decode step →", fontsize=FS)
    ax.set_ylabel("normalized score z", fontsize=FS)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.98, bottom=0.12)
    save(fig, "ema.svg")


def fig_pool():
    from matplotlib.patches import Rectangle
    w, h = size("pool.svg", 330, 74)
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    W_, H_ = w / MM, h / MM
    ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.axis("off")
    cell, gap = 4.8, 7
    cw = (W_ * 0.38 - 3 * gap) / 4
    base = 16

    def stack(x, n, col, ec):
        for k in range(n):
            ax.add_patch(Rectangle((x, base + k * (cell + 1.1)), cw, cell, fc=col, ec=ec, lw=1.6))

    fixed, shared = [4, 4, 4, 4], [2, 3, 6, 5]        # same total; illustrative
    lx, rx = 4, W_ * 0.58
    pw = 4 * cw + 3 * gap
    for i, n in enumerate(fixed):
        stack(lx + i * (cw + gap), n, MIST_L, MIST3)
    for i, n in enumerate(shared):
        stack(rx + i * (cw + gap), n, GOLD_S if n > 4 else MIST_L, GLOW if n > 4 else MIST3)
    ytitle = H_ - 0.5
    ax.text(lx + pw / 2, ytitle, "fixed per-layer budgets", ha="center", va="top", fontsize=FS, color=TXT, fontweight="bold")
    ax.text(rx + pw / 2, ytitle, "one shared pool", ha="center", va="top", fontsize=FS, color=TXT, fontweight="bold")
    ax.add_patch(FancyArrowPatch((lx + pw + 5, base + 16), (rx - 5, base + 16), arrowstyle="-|>", mutation_scale=28,
                                 lw=2.6, color=DEEP))
    ax.text(lx + pw / 2, base - 2.5, "4 layers", ha="center", va="top", fontsize=FS, color=TXT2)
    ax.text(rx + pw / 2, base - 2.5, "orange: layers missing more", ha="center", va="top", fontsize=FS, color=TXT2)
    save(fig, "pool.svg")

if __name__ == "__main__":
    (H / "build").mkdir(exist_ok=True)
    fig_motivation()
    fig_system()
    fig_main()
    fig_heldout()
    fig_slowlink()
    fig_pool()
    qr()
    (H / "build" / "label_overlaps.json").write_text(json.dumps(OVERLAPS, indent=1, ensure_ascii=False))
    print("figures written to", FIG)
    for k, v in OVERLAPS.items():
        print(k, len(v), "overlaps")

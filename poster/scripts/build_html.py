#!/usr/bin/env python3
"""Assemble poster_demo.html = _head.html + _body.html, filling every {{key}} from data/numbers.json.
No number in the poster text is typed by hand; the build fails if a placeholder is left unfilled."""
import json
import re
from pathlib import Path

H = Path(__file__).resolve().parent.parent
n = json.loads((H / "data/numbers.json").read_text())


def f1(x):
    return f"{x:.1f}"


def pct0(x):
    return f"{100 * x:.0f}"


mem = n["C2.7_fewer_slots_pct"]
e = [mem["B96 | STEER"], mem["B128 | STEER"]]
a = [mem["B96 | Static alloc. + STEER"], mem["B128 | Static alloc. + STEER"]]
G = list(n["heldout_ema_G"].values())
held = n["heldout_B96_repeat_drop_pct"]
al = [v for k, v in held.items() if k.endswith("| alloc_ema")]
rd = n["C1.9_C1.10_B96_repeat_drop_pct"]
import csv  # noqa: E402
_g = [float(r["gap_closed_pct"]) for r in csv.DictReader(open(H / "data/gap_closed.csv"))
      if r["policy"] == "STEER" and 80 <= int(r["B"]) <= 384]
GAP = (f"{round(min(_g))}", f"{round(max(_g))}")
GAP512 = [round(float(r["gap_closed_pct"])) for r in csv.DictReader(open(H / "data/gap_closed.csv"))
          if r["policy"] == "STEER" and r["model"] == "Qwen3-8B" and r["B"] == "512"][0]
assert GAP == ("23", "28"), GAP
_ema = [v for k, v in held.items() if k.endswith("| ema")]
assert len(_ema) == 4 and all(abs(v - round(sum(_ema) / 4)) < 1 for v in _ema), _ema   # "~11%" on all four set-model pairs
_cv = {(r["model"], r["policy"]): r for r in csv.DictReader(open(H / "data/curves.csv")) if r["B"] == "96"}
GAPB = {m: round(100 * (1 - (int(_cv[m, "Bélády"]["misses"]) - int(_cv[m, "Bélády"]["compulsory"]))
                        / (int(_cv[m, "LRU"]["misses"]) - int(_cv[m, "LRU"]["compulsory"]))), 1)
        for m in ("Qwen3-0.6B", "Qwen3-8B")}
assert GAPB == {"Qwen3-0.6B": 41.5, "Qwen3-8B": 40.2}, GAPB
V = {
    "n_classical": {7: "seven"}[n["C1.9_n_classical_all_worse"]],
    "bel_rd_06b": f1(rd["Bélády (offline optimum) | Qwen3-0.6B"]),
    "bel_rd_8b": f1(rd["Bélády (offline optimum) | Qwen3-8B"]),
    "allmiss": "–".join(f"{x:.2f}" for x in n["NEW_C3.10file_allmiss_ratio"]),
    "c21": str(n["C2.1"]["tokens_equal"]),
    "gpu_sim": f'{n["C2.9"]["gpu_equals_sim"]}/{n["C2.9"]["checks_total"]}',
    "eq_ok": f'{n["C2.9"]["equal_miss_ok"]}/{n["C2.9"]["equal_miss_total"]}',
    "g_lo": f"{int(100 * min(G))}", "g_hi": f"{int(100 * max(G))}",
    "al_lo": f1(min(al)), "al_hi": f1(max(al)),
    "keep06": str(n["C1.3_share_kept_pct"]["Qwen3-0.6B"]), "keep8": str(n["C1.3_share_kept_pct"]["Qwen3-8B"]),
    "mem_lo": f"{int(min(e + a))}", "mem_hi": f"{round(max(e + a))}",
    "mem_e_lo": f1(min(e)), "mem_e_hi": f1(max(e)),
    "mem_a_lo": f"{min(a):.2f}", "mem_a_hi": f1(max(a)),
    "pcie_lo": f1(n["C3.2_ema_clean_bge16_pct"][0]).replace("-", "−"), "pcie_hi": f1(n["C3.2_ema_clean_bge16_pct"][1]),
    "sh_lo": f1(n["C3.1_share_pct"][0]), "sh_hi": f1(n["C3.1_share_pct"][1]),
    "sl_s_lo": f"{round(n['C3.4']['share_pct'][0])}", "sl_s_hi": f"{round(n['C3.4']['share_pct'][1])}",
    "sl_e_lo": f1(n["C3.4"]["ema_gain_pct"][0]), "sl_e_hi": f1(n["C3.4"]["ema_gain_pct"][1]),
    "sl_a_lo": f1(n["C3.4"]["alloc_gain_pct"][0]), "sl_a_hi": f1(n["C3.4"]["alloc_gain_pct"][1]),
    "oth_e": f'{held["v1 · 0.6B | ema"]:.1f} / {held["8B | ema"]:.1f}',
    "oth_a": f'{held["v1 · 0.6B | alloc_ema"]:.1f} / {held["8B | alloc_ema"]:.1f}',
    "gap_about": str(5 * round((rd["Bélády (offline optimum) | Qwen3-0.6B"] + rd["Bélády (offline optimum) | Qwen3-8B"]) / 2 / 5)),
    "pool06": f1(held["v3 · 0.6B | p4"]), "pool8": f1(held["v3 · 8B | p4"]),
    "al306": f1(held["v3 · 0.6B | alloc_ema"]), "al38": f1(held["v3 · 8B | alloc_ema"]),
    "share06": str(n["C4.2_pool_share_of_offline_gain_pct_B96"]["Qwen3-0.6B"]),
    "share8": str(n["C4.2_pool_share_of_offline_gain_pct_B96"]["Qwen3-8B"]),
    "tk_ema": str(round(sum(_ema) / len(_ema))),
    "tk_alloc": str(int(max(v for k, v in held.items() if k.endswith("| alloc_ema")))),
    "gapb06": f1(GAPB["Qwen3-0.6B"]), "gapb8": f1(GAPB["Qwen3-8B"]),
    "gap_lo": GAP[0], "gap_hi": GAP[1], "gap512": str(GAP512),
    "pool_lo": f"{n['C4.5_pool_b5_ratio'][0]:.2f}", "pool_hi": f"{n['C4.5_pool_b5_ratio'][1]:.2f}",
}
body = (H / "scripts/_body.html").read_text()
for k, v in V.items():
    body = body.replace("{{" + k + "}}", v)
left = re.findall(r"\{\{[^}]+\}\}", body)
assert not left, left
(H / "poster_demo.html").write_text((H / "scripts/_head.html").read_text() + body)
(H / "data/filled_values.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
print(json.dumps(V, ensure_ascii=False))

#!/usr/bin/env python3
"""Lay out poster_demo.html in print emulation (1 unit = 1 mm) and self-check it; export PDF + PNG.

Reports: figure widths (mm) and their draw scale (laid-out width / drawn width), column bottoms vs body bottom,
overflowing cards, smallest computed HTML font size (pt), column widths, word count.
--write : store laid-out figure widths into data/fig_widths.json (make_figures.py then draws at 1:1).
--export: write poster_demo.pdf (140 x 90 cm, 1 page) and poster_demo.png; also a screen-mode screenshot.
Results go to build/selfcheck.json.
"""
import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

H = Path(__file__).resolve().parent.parent
PX_MM = 96 / 25.4
W_PX, H_PX = round(1400 * PX_MM), round(900 * PX_MM)

JS = r"""() => {
  const r = e => e.getBoundingClientRect();
  const imgs = [...document.querySelectorAll('.figure img')].map(i => ({src: i.getAttribute('src'), w: r(i).width, h: r(i).height,
      nw: i.naturalWidth, nh: i.naturalHeight}));
  const body = r(document.querySelector('.body-grid'));
  const cols = [...document.querySelectorAll('.column')].map(c => {
    const last = c.lastElementChild; const cards = [...c.querySelectorAll('.card')];
    return {left: r(c).left, width: r(c).width, bottom: r(last).bottom,
            content_bottom: Math.max(...cards.map(k => { const ch = [...k.children]; return Math.max(...ch.map(x => r(x).bottom)); }))}; });
  const over = [...document.querySelectorAll('.card, .column, .poster')].filter(c => c.scrollHeight > c.clientHeight + 1
      || c.scrollWidth > c.clientWidth + 1).map(c => (c.className + ': ' + c.innerText.slice(0, 50)));
  let minfs = 1e9, minel = '';
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) { const t = walker.currentNode; if (!t.textContent.trim()) continue;
    const fs = parseFloat(getComputedStyle(t.parentElement).fontSize); if (fs < minfs) { minfs = fs; minel = t.textContent.trim().slice(0, 40); } }
  const poster = r(document.querySelector('.poster'));
  return {imgs, cols, over, body: {top: body.top, bottom: body.bottom}, minfs, minel,
          poster: {w: poster.width, h: poster.height}, text: document.querySelector('.poster').innerText};
}"""

with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={"width": W_PX, "height": H_PX})
    pg.emulate_media(media="print")
    pg.goto((H / "poster_demo.html").as_uri())
    pg.wait_for_timeout(800)
    res = pg.evaluate(JS)
    if "--export" in sys.argv:
        pg.pdf(path=str(H / "poster_demo.pdf"), width="140cm", height="90cm", print_background=True,
               margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        import pymupdf  # crop the MediaBox to exactly 140 x 90 cm (Chromium rounds the page size up slightly)
        d = pymupdf.open(H / "poster_demo.pdf")
        d[0].set_mediabox(pymupdf.Rect(0, 0, 140 / 2.54 * 72, 90 / 2.54 * 72))
        assert len(d) == 1, f"{len(d)} pages"
        d.save(H / "build/tmp.pdf", garbage=3, deflate=True)
        d.close()
        (H / "build/tmp.pdf").replace(H / "poster_demo.pdf")
        d = pymupdf.open(H / "poster_demo.pdf")
        z = 2880 / d[0].rect.height
        d[0].get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False).save(H / "poster_demo.png")
        out_pdf = {"pages": len(d), "cm": [round(d[0].rect.width / 72 * 2.54, 3), round(d[0].rect.height / 72 * 2.54, 3)]}
        d.close()
        sp = b.new_page(viewport={"width": 1600, "height": 1100}, device_scale_factor=2)
        sp.goto((H / "poster_demo.html").as_uri())
        sp.wait_for_timeout(800)
        sp.screenshot(path=str(H / "build/screen_1600.png"), full_page=True)
    b.close()

out = {"figures": {}, "columns": [], "overflow": res["over"]}
if "--export" in sys.argv:
    out["pdf"] = out_pdf
widths = {}
fw = json.loads((H / "data/fig_widths.json").read_text()) if (H / "data/fig_widths.json").exists() else {}
for i in res["imgs"]:
    name = i["src"].split("/")[-1]
    w_mm = i["w"] / PX_MM
    widths[name] = round(w_mm, 1)
    drawn = fw.get(name)
    out["figures"][name] = {"w_mm": round(w_mm, 1), "h_mm": round(i["h"] / PX_MM, 1),
                            "drawn_w_mm": drawn, "scale": round(w_mm / drawn, 4) if drawn else None}
for k, c in enumerate(res["cols"]):
    out["columns"].append({"col": k + 1, "width_mm": round(c["width"] / PX_MM, 1),
                           "slack_mm": round((res["body"]["bottom"] - c["bottom"]) / PX_MM, 1),
                           "last_content_slack_mm": round((res["body"]["bottom"] - c["content_bottom"]) / PX_MM, 1)})
out["min_html_font_pt"] = round(res["minfs"] / PX_MM / 25.4 * 72, 2)
out["min_html_font_text"] = res["minel"]
out["poster_mm"] = [round(res["poster"]["w"] / PX_MM, 2), round(res["poster"]["h"] / PX_MM, 2)]
words = re.findall(r"[A-Za-z0-9][A-Za-z0-9.'’\-–/%×+]*", res["text"])
out["html_words"] = len(words)
print(json.dumps(out, indent=1, ensure_ascii=False))
(H / "build").mkdir(exist_ok=True)
(H / "build/selfcheck.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
if "--write" in sys.argv:
    fw.update(widths)
    (H / "data/fig_widths.json").write_text(json.dumps(fw, indent=1))
    print("wrote data/fig_widths.json")

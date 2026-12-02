#!/usr/bin/env python3
"""Clip/overflow audit of poster_demo.html at several screen viewports and at print size.
For every element with text: scrollWidth>clientWidth / scrollHeight>clientHeight (overflow), bbox outside its
nearest .card / box ancestor, clipped by an overflow:hidden ancestor, and inline glyph boxes (sub/sup/i) outside
their line box. SVG text bboxes are checked against each figure's viewBox. Writes build/clip_audit.json.
Usage: clip_audit.py [--min-font PX] [--tag NAME]   (--min-font emulates a browser minimum font size)"""
import json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
H = Path(__file__).resolve().parent.parent
PX_MM = 96 / 25.4
VIEWS = [("1280x800", 1280, 800, False), ("1440x900", 1440, 900, False), ("1920x1080", 1920, 1080, False),
         ("2560x1440", 2560, 1440, False), ("print", round(1400 * PX_MM), round(900 * PX_MM), True)]
JS = r"""() => {
  const out = [];
  const label = e => (e.className && typeof e.className === 'string' ? '.' + e.className.split(' ').join('.') : e.tagName.toLowerCase())
                     + ' "' + (e.innerText || e.textContent || '').trim().replace(/\s+/g,' ').slice(0, 50) + '"';
  const boxOf = e => e.closest('.cell, .badge, .vp, .eqbox, .verified, .card, .col-head, .header, .footer');
  const all = [...document.querySelectorAll('.poster *')].filter(e => {
    if (!(e.textContent || '').trim()) return false;
    const cs = getComputedStyle(e); return cs.display !== 'none' && cs.visibility !== 'hidden'; });
  for (const e of all) {
    const r = e.getBoundingClientRect(); if (r.width === 0 || r.height === 0) continue;
    const cs = getComputedStyle(e);
    if (cs.display !== 'inline' && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 1) && e.clientWidth > 0)
      out.push({kind: 'overflow', el: label(e), sw: e.scrollWidth, cw: e.clientWidth, sh: e.scrollHeight, ch: e.clientHeight});
    const b = boxOf(e.parentElement || e);
    if (b && b !== e) {
      const q = b.getBoundingClientRect(), cb = getComputedStyle(b);
      const pl = parseFloat(cb.borderLeftWidth), pt = parseFloat(cb.borderTopWidth);
      const tol = 0.5;
      if (r.left < q.left + pl - tol || r.right > q.right - pl + tol || r.top < q.top + pt - tol || r.bottom > q.bottom - pt + tol)
        out.push({kind: 'outside_box', el: label(e), box: label(b), dx_l: +(q.left - r.left).toFixed(1), dx_r: +(r.right - q.right).toFixed(1),
                  dy_t: +(q.top - r.top).toFixed(1), dy_b: +(r.bottom - q.bottom).toFixed(1)});
    }
    for (let a = e.parentElement; a && a !== document.body; a = a.parentElement) {
      const ca = getComputedStyle(a);
      if (ca.overflow !== 'visible' && !a.classList.contains('poster')) {
        const q = a.getBoundingClientRect();
        if (r.left < q.left - 0.5 || r.right > q.right + 0.5 || r.top < q.top - 0.5 || r.bottom > q.bottom + 0.5)
          out.push({kind: 'clipped', el: label(e), by: label(a)});
        break; }
    }
  }
  // glyph boxes of sub/sup/italic math pieces vs. their block's line box
  for (const e of document.querySelectorAll('.poster sub, .poster sup, .poster i, .frac > span, .alpha')) {
    const blk = e.closest('p, li, div'); if (!blk) continue;
    const r = e.getBoundingClientRect(), q = blk.getBoundingClientRect();
    if (r.top < q.top - 0.5 || r.bottom > q.bottom + 0.5 || r.left < q.left - 0.5 || r.right > q.right + 0.5)
      out.push({kind: 'glyph_outside_line', el: label(e), block: label(blk), dy_t: +(q.top - r.top).toFixed(1), dy_b: +(r.bottom - q.bottom).toFixed(1)});
  }
  // font sizes actually used
  let minfs = 1e9; for (const e of all) { const f = parseFloat(getComputedStyle(e).fontSize); if (f < minfs) minfs = f; }
  return {hits: out, min_font_px: minfs};
}"""
SVG_JS = r"""(items) => {
  const res = {};
  for (const [s, txt] of items) {
    const host = document.createElement('div'); host.style.position = 'absolute'; host.style.left = '0'; host.style.top = '0';
    host.innerHTML = txt; document.body.appendChild(host);
    const svg = host.querySelector('svg'); const vb = svg.viewBox.baseVal;
    const W = vb && vb.width ? vb.width : svg.width.baseVal.value, Hh = vb && vb.height ? vb.height : svg.height.baseVal.value;
    const bad = [];
    for (const t of svg.querySelectorAll('text')) {
      let bb; try { bb = t.getBBox(); } catch (e) { continue; }
      const m = t.getCTM(), sm = svg.getCTM();
      // map bbox corners to svg user space
      const pts = [[bb.x, bb.y], [bb.x + bb.width, bb.y + bb.height]].map(([x, y]) => {
        const p = svg.createSVGPoint(); p.x = x; p.y = y; return p.matrixTransform(sm.inverse().multiply(m)); });
      const x0 = Math.min(pts[0].x, pts[1].x), x1 = Math.max(pts[0].x, pts[1].x), y0 = Math.min(pts[0].y, pts[1].y), y1 = Math.max(pts[0].y, pts[1].y);
      if (x0 < -0.5 || y0 < -0.5 || x1 > W + 0.5 || y1 > Hh + 0.5) bad.push({text: t.textContent.slice(0, 40), x0, y0, x1, y1, W, H: Hh});
    }
    res[s] = bad; host.remove();
  }
  return res;
}"""
def main():
    minfont = None
    if "--min-font" in sys.argv:
        minfont = int(sys.argv[sys.argv.index("--min-font") + 1])
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "after"
    report = {"min_font_emulated_px": minfont, "views": {}}
    with sync_playwright() as pw:
        args = []
        b = pw.chromium.launch(args=args)
        for name, w, h, prt in VIEWS:
            ctx = b.new_context(viewport={"width": w, "height": h})
            pg = ctx.new_page()
            if prt:
                pg.emulate_media(media="print")
            pg.goto((H / "poster_demo.html").as_uri())
            pg.wait_for_timeout(600)
            r = pg.evaluate(JS)
            if name == "print":
                srcs = pg.evaluate("() => [...document.querySelectorAll('.figure img')].map(i => i.getAttribute('src'))")
                items = [[x, (H / x).read_text()] for x in srcs]
                r["svg_text_outside_viewbox"] = {k: v for k, v in pg.evaluate(SVG_JS, items).items() if v}
            report["views"][name] = r
            pg.screenshot(path=str(H / f"build/clip_audit/{tag}_{name}.png"), full_page=True)
            ctx.close()
        b.close()
    (H / f"build/clip_audit_{tag}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for k, v in report["views"].items():
        kinds = {}
        for h_ in v["hits"]:
            kinds[h_["kind"]] = kinds.get(h_["kind"], 0) + 1
        print(k, "min font px", round(v["min_font_px"], 2), kinds, "svg:", len(v.get("svg_text_outside_viewbox", {})))
if __name__ == "__main__":
    main()

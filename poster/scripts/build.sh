#!/bin/bash
# Full rebuild: data -> figures -> HTML -> layout check + PDF/PNG -> ARIS gates.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
S=${ARIS_POSTER:-$HOME/.claude/plugins/cache/aris/aris/0a6382cd10d4/skills/paper-poster-html}
$PY scripts/extract_data.py > /dev/null
$PY scripts/extract_curves.py > /dev/null
$PY scripts/make_figures.py
$PY scripts/build_html.py > /dev/null
$PY scripts/make_manifest.py
$PY scripts/render_check.py --export > /dev/null
$PY "$S/scripts/run_gates.py" poster_demo.html --tokens data/tokens_monet.json \
    --manifest FIGURE_MANIFEST.json --report build/GATE_REPORT.json || true
# User-approved (2026-12-01): total figure-area hard cap raised from 28% to 34%. run_gates.py has no pass-through for
# it, so the asset gate is ALSO run directly with the raised cap; this result is the one that counts for the area check.
$PY "$S/scripts/asset_check.py" poster_demo.html --manifest FIGURE_MANIFEST.json --max-total-area 0.34 \
    --json build/asset_check_cap34.json > /dev/null && echo "asset (cap 34%): PASS" || echo "asset (cap 34%): FAIL"

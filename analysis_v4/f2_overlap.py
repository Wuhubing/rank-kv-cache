"""F2: pairwise duplicate check across every document set (all splits/, PR #9's longctx_v2, PR #10's 60 documents).

  HF_HUB_OFFLINE=1 python -m analysis_v4.f2_overlap --out results_v4/f2_overlap [--pr9 FILE]

Documents: every prompt of splits/longctx_v1.json (v1: 14 dev + 21 held-out), longctx_8b_v1.json (8B: 14 + 21),
longctx64k_v1.json, ruler16k_v1.json, scbench_v1.json, longbench_v1.json (rank study: 20 dev + 40 held-out; PR #10's
60 documents are this file, identical on the PR branch), longctx_v3.json / longctx_v3_8b.json (third held-out) and
PR #9's splits/longctx_v2.json (read from the PR ref, read-only; pass --pr9 with a copy from `git show`).
Context text is read with collect.long.load_rows (pinned dataset revisions, the same rows the traces were made from).

Two documents are a duplicate when their context sha256 is equal, or when their 8-gram word shingles overlap by more than
5 % of the smaller document (containment |A ∩ B| / min(|A|, |B|); words = lowercase alphanumeric tokens). The main
question: does any test document (held-out of v1, 8B, v3, rank-study held-out) appear among the documents used to choose
parameters (dev of v1, 8B, rank study; the exploratory dev sets 64K / RULER / SCBench)?
"""
import argparse
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from analysis_v4.common import write_csv

ROOT = Path(__file__).resolve().parent.parent
SPLITS = [  # (set name, file, role of dev docs, role of held-out docs)
    ("v1", "splits/longctx_v1.json"),
    ("8b", "splits/longctx_8b_v1.json"),
    ("64k", "splits/longctx64k_v1.json"),
    ("ruler", "splits/ruler16k_v1.json"),
    ("scbench", "splits/scbench_v1.json"),
    ("longbench_v1", "splits/longbench_v1.json"),
    ("v3", "splits/longctx_v3.json"),
    ("v3_8b", "splits/longctx_v3_8b.json"),
]
N, THRESH = 8, 0.05
WORD = re.compile(r"[a-z0-9]+")


def role(setname, split):
    """'test' = a preregistered held-out evaluation set; 'tuning' = dev documents from which frozen parameters were chosen
    (v1, 8B, rank study); 'exploratory' = dev-only settings never used to choose a frozen parameter (64K, RULER, SCBench);
    'external' = PR #9's set."""
    if setname in ("v3", "v3_8b"):
        return "test"
    if setname == "pr9_longctx_v2":
        return "external"
    if setname in ("64k", "ruler", "scbench"):
        return "exploratory"
    return "test" if split == "heldout" else "tuning"


def docs_of(setname, spec):
    from collect import long as cl
    if setname == "longbench_v1":
        data = f"{spec['dataset']}@{spec['data_revision']}"
        wanted = [dict(task=p["task"], row=p["row_index"], rid=p["request_id"], split=p["split"]) for p in spec["prompts"]]
        source = "longbench"
    else:
        data, source = spec["data"], spec.get("source", "longbench")
        wanted = spec["prompts"]
    rows = cl.load_rows(data, wanted, source=source)
    out = []
    for p in wanted:
        key = (cl.row_file(p), int(p["row"]))
        text = rows[key]["context"]
        out.append(dict(set=setname, rid=p["rid"], split=p.get("split", "heldout" if setname.startswith("v3") else "dev"),
                        role=role(setname, p.get("split", "heldout")),
                        sha=hashlib.sha256(text.encode()).hexdigest(), text=text))
    return out


def shingles(text):
    w = WORD.findall(text.lower())
    return {hash(" ".join(w[i:i + N])) for i in range(len(w) - N + 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results_v4/f2_overlap")
    ap.add_argument("--pr9", type=Path, help="copy of PR #9's splits/longctx_v2.json (default: git show pr/9:...)")
    a = ap.parse_args()
    specs = [(n, json.loads((ROOT / f).read_text())) for n, f in SPLITS]
    if a.pr9:
        pr9 = json.loads(a.pr9.read_text())
    else:
        pr9 = json.loads(subprocess.run(["git", "show", "pr/9:splits/longctx_v2.json"], cwd=ROOT, check=True,
                                        capture_output=True, text=True).stdout)
    specs.append(("pr9_longctx_v2", pr9))
    docs = []
    for n, s in specs:
        d = docs_of(n, s)
        print(f"{n}: {len(d)} documents", flush=True)
        docs += d
    # inverted index of shingles -> documents
    sh = [shingles(d["text"]) for d in docs]
    index = defaultdict(list)
    for i, s in enumerate(sh):
        for h in s:
            index[h].append(i)
    inter = defaultdict(int)
    for lst in index.values():
        if 1 < len(lst) < 200:
            for i, j in combinations(lst, 2):
                inter[i, j] += 1
    pairs = []
    for i, j in combinations(range(len(docs)), 2):
        same_sha = docs[i]["sha"] == docs[j]["sha"]
        c = inter.get((i, j), 0) / max(1, min(len(sh[i]), len(sh[j])))
        if same_sha or c > 0:
            pairs.append(dict(a_set=docs[i]["set"], a_rid=docs[i]["rid"], a_role=docs[i]["role"],
                              b_set=docs[j]["set"], b_rid=docs[j]["rid"], b_role=docs[j]["role"],
                              same_context_sha256=same_sha, shingle_containment=c,
                              duplicate=same_sha or c > THRESH))
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "documents.csv", [dict(set=d["set"], rid=d["rid"], split=d["split"], role=d["role"],
                                             context_sha256=d["sha"], words=len(WORD.findall(d["text"].lower())),
                                             shingles=len(s)) for d, s in zip(docs, sh)])
    dup = [p for p in pairs if p["duplicate"]]
    write_csv(a.out / "duplicate_pairs.csv", dup or [dict(none=True)])
    write_csv(a.out / "all_overlapping_pairs.csv", sorted(pairs, key=lambda p: -p["shingle_containment"]) or [dict(none=True)])
    # summary per (set, role) x (set, role)
    summ = defaultdict(lambda: [0, 0.0])
    for p in dup:
        k = tuple(sorted([(p["a_set"], p["a_role"]), (p["b_set"], p["b_role"])]))
        summ[k][0] += 1
    rows = [dict(group_a=f"{k[0][0]}:{k[0][1]}", group_b=f"{k[1][0]}:{k[1][1]}", duplicate_pairs=v[0]) for k, v in sorted(summ.items())]
    write_csv(a.out / "duplicate_groups.csv", rows or [dict(none=True)])
    test_in_tuning = [p for p in dup if {p["a_role"], p["b_role"]} in ({"test", "tuning"}, {"test", "exploratory"})]
    print(f"documents {len(docs)}; pairs with any shared 8-gram {len(pairs)}; duplicates {len(dup)}; "
          f"test-vs-tuning duplicates {len(test_in_tuning)}")
    for r in rows:
        print(r)
    for p in test_in_tuning:
        print("TEST-IN-TUNING", p)
    print("max containment between different sets (non-duplicate):",
          max((p["shingle_containment"] for p in pairs if not p["duplicate"]), default=0))


if __name__ == "__main__":
    main()

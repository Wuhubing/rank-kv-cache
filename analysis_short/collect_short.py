"""Re-collect the PR #10 short-document Quest traces on a local GPU (wulab2).

Port of the two Colab notebooks notebooks/KV_L4_Short_Dev_Quest.ipynb and
notebooks/KV_L4_Short_Heldout_Quest.ipynb (branch xiaoyang/solo-project,
6118eee).  The selector backend (QuestPages), the capture loop, the prompt
construction and the stopping rule are copied unchanged from the notebook's
capture.py cell; only the Colab plumbing is replaced:

  * packages come from a fixed venv instead of a pip --target install;
  * the frozen manifest is read from the archived result package
    (original_manifest.json) and cross-checked against the manifest bytes
    embedded in the notebook (sha256 must match status.json);
  * results go to --out with a manifest.json (GPU UUID, versions, revisions,
    prompt token sha256, output file sha256).

Output layout is identical to the notebook's result/ directory:
scores/NN.npz with rid, ranked (T,28,64) int16, scores (T,28,P) float32 with
NaN padding, generated (T+1,) int64, prompt_tokens; plus l4_trace_checks.csv
(named capture_checks.csv here).

Requires CUDA_VISIBLE_DEVICES to be set explicitly (wulab2 rule).
"""
from __future__ import annotations

import os

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import argparse
import ast
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
DATA_ID = "zai-org/LongBench"
DATA_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
PAGE_SIZE, TOP_K, MAX_NEW = 16, 64, 128
MODEL_PACKAGES = {"transformers": "4.53.3", "huggingface-hub": "0.36.2",
                  "tokenizers": "0.21.4", "safetensors": "0.8.0"}
SPLITS = {"development": ("KV_L4_Short_Dev_Quest", "frozen_dev_manifest.json"),
          "heldout": ("KV_L4_Short_Heldout_Quest", "frozen_heldout_manifest.json")}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def notebook_manifest(nb_path: Path) -> bytes:
    cells = json.loads(nb_path.read_text())["cells"]
    src = "".join(cells[1]["source"])
    m = re.search(r"manifest_bytes = (b'.*?')\n", src, re.S)
    if not m:
        raise ValueError("manifest bytes not found in notebook")
    return ast.literal_eval(m.group(1))


def load_manifest(split, archive_dir: Path, notebook_dir: Path):
    nb_name, _ = SPLITS[split]
    nb_bytes = notebook_manifest(notebook_dir / f"{nb_name}.ipynb")
    status = json.loads((archive_dir / "status.json").read_text())
    if sha256_bytes(nb_bytes) != status["manifest_sha256"]:
        raise ValueError("notebook manifest does not match archived status.json")
    archived = json.loads((archive_dir / "original_manifest.json").read_text())
    if json.loads(nb_bytes) != archived:
        raise ValueError("notebook manifest content differs from archived original_manifest.json")
    return archived, sha256_bytes(nb_bytes)


# ---------------------------------------------------------------------------
# Selector and capture loop: copied from the notebook capture.py cell.
# ---------------------------------------------------------------------------
def build_backend():
    import torch
    from torch.nn import functional as F

    class QuestPages:
        """A reference decode backend for one unpadded request. All KV remains on the device."""

        def __init__(self, page_size, top_k):
            self.page_size = page_size
            self.top_k = top_k
            self.bounds = {}
            self.pending = {}
            self.page_scores = {}

        def __call__(self, module, query, key, value, attention_mask, scaling, **kwargs):
            if query.shape[0] != 1 or query.shape[2] != 1:
                raise ValueError("QuestPages expects one request and one decode query")
            layer = module.layer_idx
            kv_heads, length, dim = key.shape[1:]
            # The page containing the query is pinned, including its last token.
            history_pages = (length - 1) // self.page_size
            past = self.bounds.get(layer)
            cached = 0 if past is None else past[0].shape[1]
            if history_pages > cached:
                block = key[0, :, cached*self.page_size:history_pages*self.page_size]
                block = block.reshape(kv_heads, history_pages - cached, self.page_size, dim)
                low, high = block.amin(dim=2).float(), block.amax(dim=2).float()
                if past is not None:
                    low = torch.cat((past[0], low), dim=1)
                    high = torch.cat((past[1], high), dim=1)
                self.bounds[layer] = low, high
            groups = query.shape[1] // kv_heads
            if history_pages:
                low, high = self.bounds[layer]
                q = query[0, :, 0].reshape(kv_heads, groups, dim).float()
                upper = (torch.einsum("hgd,hpd->hgp", q.clamp_min(0), high)
                         + torch.einsum("hgd,hpd->hgp", q.clamp_max(0), low))
                scores = upper.mean(dim=(0, 1))
                # Page IDs start in ascending order, so stable ties prefer smaller IDs.
                ranked = scores.argsort(descending=True, stable=True)[:self.top_k]
            else:
                ranked = torch.empty(0, dtype=torch.long, device=key.device)
            self.pending[layer] = ranked
            self.page_scores[layer] = scores if history_pages else key.new_empty(0, dtype=torch.float32)
            offsets = torch.arange(self.page_size, device=key.device)
            selected = (ranked.sort().values[:, None] * self.page_size + offsets).flatten()
            current = torch.arange(history_pages*self.page_size, length, device=key.device)
            positions = torch.cat((selected, current))
            sparse_k = key.index_select(2, positions).repeat_interleave(groups, dim=1)
            sparse_v = value.index_select(2, positions).repeat_interleave(groups, dim=1)
            output = F.scaled_dot_product_attention(query, sparse_k, sparse_v,
                                                    dropout_p=0.0, is_causal=False, scale=scaling)
            return output.transpose(1, 2).contiguous(), None

    return QuestPages


def capture(model, prompt_ids, request_id, *, page_size, top_k, max_new_tokens, eos_ids):
    import torch
    from transformers import AttentionInterface
    QuestPages = build_backend()
    with torch.inference_mode():
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
            raise ValueError("supply one unpadded prompt")
        if max_new_tokens < 2 or page_size < 1 or top_k < 1:
            raise ValueError("invalid token or page budget")
        cfg = model.config
        backend = QuestPages(page_size, top_k)
        original = cfg._attn_implementation
        AttentionInterface.register("rank_kv_quest", backend)
        rows, generated, score_steps = [], [], []
        try:
            cfg._attn_implementation = "sdpa"
            cache = None
            # Chunk queries to bound the temporary attention matrix on 16-GB GPUs.
            for chunk in prompt_ids.split(512, dim=1):
                output = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = output.past_key_values
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(token.item())
            cfg._attn_implementation = "rank_kv_quest"
            for step in range(max_new_tokens - 1):
                if generated[-1] in eos_ids:
                    break
                backend.pending.clear()
                output = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = output.past_key_values
                if set(backend.pending) != set(range(cfg.num_hidden_layers)):
                    raise RuntimeError("incomplete layer trace")
                rankings = torch.stack([backend.pending[i] for i in range(cfg.num_hidden_layers)]).tolist()
                score_steps.append(torch.stack([backend.page_scores[i] for i in range(cfg.num_hidden_layers)]).cpu().numpy())
                expected = min(top_k, (prompt_ids.shape[1] + step) // page_size)
                for layer, ids in enumerate(rankings):
                    if len(ids) != expected:
                        raise RuntimeError("incorrect number of completed pages")
                    rows.append(dict(request_id=request_id, layer_id=layer, decode_step=step,
                                     ranked_page_ids=ids))
                token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
                generated.append(token.item())
        finally:
            cfg._attn_implementation = original
            backend.page_scores.clear()
            backend.bounds.clear()
            backend.pending.clear()
    return rows, generated, score_steps


# validation.py helpers (same checks as the notebook)
def as_array(rows, rid):
    import numpy as np
    if not rows or len(rows) % 28:
        raise ValueError(f"Invalid trace length: {rid}")
    a = np.full((len(rows)//28, 28, 64), -1, dtype=np.int32)
    for row in rows:
        t, l = row["decode_step"], row["layer_id"]
        p = row["ranked_page_ids"]
        if (row["request_id"] != rid or not 0 <= t < len(a) or not 0 <= l < 28 or len(p) != 64 or
                min(p) < 0 or len(set(p)) != 64 or a[t, l, 0] != -1):
            raise ValueError(f"Invalid trace row: {rid}/{t}/{l}")
        a[t, l] = p
    if (a < 0).any():
        raise ValueError("Incomplete trace")
    return a


def check_scores(current, scores, tokens):
    import numpy as np
    assert len(scores) == len(current) and len(scores) > 0
    for t, values in enumerate(scores):
        assert values.dtype == np.float32 and values.shape == (28, (tokens+t)//16) and np.isfinite(values).all()
        order = np.argsort(-values, axis=1, kind="stable")[:, :64]
        if not np.array_equal(order, current[t]):
            raise ValueError(f"FP32 scores and observed top-64 disagree at step {t}")


def gpu_info():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return out.splitlines()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(SPLITS), required=True)
    ap.add_argument("--archive-dir", type=Path, required=True,
                    help="archived L4 result package (for original_manifest.json/status.json)")
    ap.add_argument("--notebook-dir", type=Path, required=True)
    ap.add_argument("--docs", default="", help="comma list of 1-based manifest indices (default all)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if "CUDA_VISIBLE_DEVICES" not in os.environ or not os.environ["CUDA_VISIBLE_DEVICES"].strip():
        raise SystemExit("set CUDA_VISIBLE_DEVICES explicitly")

    import numpy as np
    import torch
    import huggingface_hub
    import tokenizers
    import safetensors
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    versions = {"transformers": transformers.__version__, "huggingface-hub": huggingface_hub.__version__,
                "tokenizers": tokenizers.__version__, "safetensors": safetensors.__version__}
    if versions != MODEL_PACKAGES:
        raise SystemExit(f"package versions differ from the notebook pins: {versions}")

    manifest, manifest_sha = load_manifest(args.split, args.archive_dir, args.notebook_dir)
    key = args.split
    docs = manifest[key]
    if args.split == "development":
        assert len(docs) == len({x["request_id"] for x in docs}) == 20
        assert [d["request_id"] for d in docs] == manifest["reserved_development_ids"]
        wanted_ids = set(manifest["reserved_development_ids"])
    else:
        assert len(docs) == len({x["request_id"] for x in docs}) == 40
        wanted_ids = {d["request_id"] for d in docs}
        assert not wanted_ids.intersection(manifest["reserved_development_ids"])
        assert not {rid.split("/")[1] for rid in wanted_ids}.intersection(manifest["prior_development_ids"])
        assert len({d["source_sha256"] for d in docs}) == 40
    assert (MODEL_REV, DATA_REV, PAGE_SIZE, TOP_K, MAX_NEW) == (
        manifest["model_revision"], manifest["dataset_revision"], manifest["page_size"],
        manifest["top_k"], manifest["max_new_tokens"])
    indices = [int(x) for x in args.docs.split(",")] if args.docs else list(range(1, len(docs) + 1))

    out = args.out
    store = out / "scores"
    store.mkdir(parents=True, exist_ok=True)
    (out / "original_manifest.json").write_text(json.dumps(manifest, indent=2))

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    device = torch.device("cuda")
    assert torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, token=False)
    archive = hf_hub_download(DATA_ID, "data.zip", repo_type="dataset", revision=DATA_REV, token=False)
    prefix = tokenizer.encode("Government report excerpt:\n\n", add_special_tokens=False)
    suffix = tokenizer.encode("\n\nWrite a one-paragraph summary of this report.\nSummary:", add_special_tokens=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REV, torch_dtype=dtype, attn_implementation="sdpa", token=False).to(device).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    assert model.config.num_hidden_layers == 28

    env = dict(gpu=torch.cuda.get_device_name(), gpu_visible=os.environ["CUDA_VISIBLE_DEVICES"],
               nvidia_smi=gpu_info(), torch=torch.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), model_packages=versions,
               python=platform.python_version(), numpy=np.__version__, score_dtype="float32",
               tf32_matmul=torch.backends.cuda.matmul.allow_tf32, compute_dtype=str(dtype),
               model_revision=MODEL_REV, dataset_revision=DATA_REV, dataset_zip_sha256=sha256_file(Path(archive)),
               B=128, K=64, alpha=0.5, seed=manifest["seed"], manifest_sha256=manifest_sha,
               eos_ids=sorted(eos_ids), host=platform.node())
    (out / "environment.json").write_text(json.dumps(env, indent=2))

    with ZipFile(archive) as dataset:
        lookup = {}
        for task in ("gov_report", "multifieldqa_en"):
            filename = next(n for n in dataset.namelist() if Path(n).name == task + ".jsonl")
            for line in dataset.read(filename).splitlines():
                d = json.loads(line)
                if task + "/" + d["_id"] in wanted_ids:
                    lookup[task + "/" + d["_id"]] = d
    audits, files = [], {}
    for i in indices:
        doc = docs[i - 1]
        rid = doc["request_id"]
        d = lookup[rid]
        gov = rid.startswith("gov_report/")
        assert sha256_bytes(d["context"].encode()) == doc["source_sha256"]
        head = prefix if gov else tokenizer.encode("Document:\n", add_special_tokens=False)
        tail = suffix if gov else tokenizer.encode("\nQuestion: " + d["input"] + "\nAnswer:", add_special_tokens=False)
        tokens = head + tokenizer.encode(d["context"], add_special_tokens=False) + tail
        assert len(tokens) == doc["prompt_tokens"]
        t0 = time.time()
        records, generated, steps = capture(model, torch.tensor([tokens], device=device), rid,
                                            page_size=16, top_k=64, max_new_tokens=128, eos_ids=eos_ids)
        torch.cuda.synchronize()
        dt = time.time() - t0
        current = as_array(records, rid)
        check_scores(current, steps, len(tokens))
        assert len(generated) == len(steps) + 1
        values = np.full((len(steps), 28, steps[-1].shape[1]), np.nan, dtype=np.float32)
        for t, v in enumerate(steps):
            values[t, :, :v.shape[1]] = v
        path = store / f"{i:02d}.npz"
        np.savez_compressed(path, rid=rid, ranked=current.astype(np.int16), scores=values,
                            generated=np.array(generated), prompt_tokens=len(tokens))
        files[f"scores/{i:02d}.npz"] = sha256_file(path)
        audits.append(dict(index=i, doc=rid, steps=len(steps), layers=28, ranked_rows_checked=len(steps)*28,
                           passed=True, prompt_tokens=len(tokens),
                           prompt_sha256=sha256_bytes(json.dumps(tokens).encode()),
                           generated_sha256=sha256_bytes(json.dumps(generated).encode()),
                           seconds=round(dt, 2)))
        with open(out / "capture_checks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(audits[0].keys()))
            w.writeheader()
            w.writerows(audits)
        print(f"{i}/{len(docs)} {rid}: {len(steps)*28} ordered top-64 rows verified, {dt:.1f}s", flush=True)
        del values, steps
    run = dict(split=args.split, documents=indices, complete=len(indices) == len(docs),
               finished_utc=datetime.now(timezone.utc).isoformat(), environment=env,
               files_sha256=files, notebook=SPLITS[args.split][0] + ".ipynb",
               source_branch="wxy20050403/rank-kv-cache xiaoyang/solo-project 6118eee",
               peak_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    (out / "manifest.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    sys.exit(main())

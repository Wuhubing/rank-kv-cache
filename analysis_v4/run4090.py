"""run-4090 helper for runs/run_4090.sh: memory plan, machine.json, pre-run self-check, pinned-memory probe, D2 budgets,
completeness checks. Standard library only at import time (CPU-testable: tests/test_run4090.py).

  python -m analysis_v4.run4090 plan [--shell] [--plan-file results_4090/plan.json] [--shrink 1.0]
  python -m analysis_v4.run4090 machine --out results_4090/<exp> --phase start|end [--exp NAME]
  python -m analysis_v4.run4090 selfcheck [--need-bytes N] [--strict]
  python -m analysis_v4.run4090 probe-pin [--out results_4090/pin_probe.json]          # needs torch + a GPU, ~10 s
  python -m analysis_v4.run4090 d2plan --slots FILE --target-b 96|128 --tokens T --cap R [--shell]
  python -m analysis_v4.run4090 check b5|c2|d4|d2|c1b --dir results_4090/<exp> [--batches ...] [--rounds 5]

Host memory model (from the code, gpu_bench_batch2.run / BTier2): the host tier of every layer is two pinned tensors (K and V)
of R * pmax * kvh * PS * dim * 2 bytes, pmax = (tokens + steps + 2) // PS + 1. PyTorch 2.6's CachingHostAllocator rounds every
pinned allocation up to a power of two (ATen/core/CachingHostAllocator.h: roundSize = PowerOf2Ceil(size)) and keeps freed blocks
cached per size, so one driver process holds 2 * L blocks of every distinct rounded size it used (its runs use steps = 264 or
72 and warm-ups 24). Rounding mode "pow2" (default; torch 2.6) or "none" (if probe-pin shows no rounding: largest exact size).
Budget for pinned memory = (MemTotal - 6 GiB for OS + Python + model) * 0.7 (30 % margin), and at most MemAvailable - 2 GiB.
Overrides (testing, WSL): MEM_TOTAL_GB, MEM_AVAIL_GB, GPU_MEM_GB, PIN_ROUNDING=pow2|none.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

GiB = 1 << 30
QWEN3_06B = dict(L=28, kvh=8, dim=128)        # Qwen/Qwen3-0.6B config: 28 layers, 8 KV heads, head_dim 128
PS = 16
DTYPE = 2                                      # bf16
STEPS = (264, 72, 24)                          # throughput / timing / warm-up step counts used by the drivers
RESERVE = 6 * GiB
MARGIN = 0.30
TOKEN_LADDER = list(range(16384, 4095, -512))
BATCH_PREF = (16, 12, 8)                       # batch >= 8 first; then the longest context that fits (coordinator rule)
FALLBACK_BATCH = (7, 6, 5, 4)


def pow2ceil(n):
    return 1 << (int(n) - 1).bit_length() if n > 1 else 1


def pmax(tokens, steps):
    return (tokens + steps + 2) // PS + 1


def tensor_bytes(R, tokens, steps, m=QWEN3_06B):
    """bytes of one pinned host tensor (K or V) of one layer"""
    return R * pmax(tokens, steps) * m["kvh"] * PS * m["dim"] * DTYPE


def naive_kv_bytes(R, tokens, m=QWEN3_06B):
    """layers x 2 x KV heads x head_dim x 2 B x tokens, per batch (the simple formula, no paging / rounding / caching)"""
    return R * m["L"] * 2 * m["kvh"] * m["dim"] * DTYPE * tokens


def pinned_bytes(Rs, tokens, steps=STEPS, rounding="pow2", m=QWEN3_06B):
    """pinned host bytes held by one driver process that runs batches Rs (iterable) with these step counts"""
    Rs = [Rs] if isinstance(Rs, int) else list(Rs)
    sizes = {tensor_bytes(R, tokens, s, m) for R in Rs for s in steps}
    if rounding == "pow2":
        return 2 * m["L"] * sum({pow2ceil(x) for x in sizes})
    return 2 * m["L"] * max(sizes)


def vram_bytes(R, tokens, B=128, full=False, m=QWEN3_06B):
    """rough GPU-memory estimate: weights 1.5 GiB, prefill peak of one request (its full KV + 1.5 GiB activations), KV slots
    (or the whole KV for C2's fullgpu), page min/max summaries (float32), 1 GiB slack"""
    pm = pmax(tokens, 264)
    page = m["kvh"] * PS * m["dim"] * DTYPE * 2
    slots = R * m["L"] * (pm if full else B) * page
    lohi = R * m["L"] * m["kvh"] * pm * m["dim"] * 4 * 2
    prefill = naive_kv_bytes(1, tokens, m) + 1.5 * GiB
    return int(1.5 * GiB + prefill + slots + lohi + 1 * GiB)


# ------------------------------------------------------------------------------------------------------------ machine

def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def meminfo():
    """(MemTotal, MemAvailable) in bytes; env MEM_TOTAL_GB / MEM_AVAIL_GB override; None if unknown."""
    tot = os.environ.get("MEM_TOTAL_GB")
    av = os.environ.get("MEM_AVAIL_GB")
    if tot:
        t = float(tot) * GiB
        return int(t), int(float(av) * GiB if av else t)
    try:
        d = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0]) * 1024
        return d["MemTotal"], d.get("MemAvailable", d.get("MemFree"))
    except OSError:
        return None


def card():
    return os.environ.get("CARD", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))


GPU_FIELDS = ["name", "uuid", "driver_version", "memory.total", "memory.used", "pcie.link.gen.current", "pcie.link.gen.max",
              "pcie.link.width.current", "pcie.link.width.max", "display_active", "temperature.gpu", "power.limit"]


def gpu_info(idx=None):
    idx = card() if idx is None else idx
    q = _run(["nvidia-smi", "-i", str(idx), "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"])
    if not q:
        return None
    vals = [x.strip() for x in q.splitlines()[0].split(",")]
    g = dict(zip(GPU_FIELDS, vals))
    head = _run(["nvidia-smi"]) or ""
    g["cuda_driver_version"] = head.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in head else None
    apps = _run(["nvidia-smi", "-i", str(idx), "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    g["compute_apps"] = [l.strip() for l in (apps or "").splitlines() if l.strip()]
    return g


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def is_wsl():
    try:
        return "microsoft" in open("/proc/version").read().lower()
    except OSError:
        return False


def pkg_versions():
    from importlib import metadata
    out = {}
    for p in ("torch", "triton", "transformers", "numpy", "huggingface-hub", "tokenizers", "safetensors"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def git_head(root="."):
    return _run(["git", "-C", str(root), "rev-parse", "HEAD"])


def machine_record(exp=None, plan=None):
    mi = meminfo()
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    return dict(exp=exp, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), host_os=platform.platform(),
                wsl=is_wsl(), python=sys.version.split()[0], cpu_model=cpu_model(), cpu_count=os.cpu_count(),
                mem_total_bytes=mi[0] if mi else None, mem_available_bytes=mi[1] if mi else None, loadavg=load,
                card=card(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu=gpu_info(),
                packages=pkg_versions(), git_commit=git_head(), plan=plan,
                disk_free_bytes=shutil.disk_usage(".").free)


def write_machine(out, phase, exp=None, plan=None):
    """results_4090/<exp>/machine.json: {"start": {...}, "end": {...}} (start kept when end is written)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "machine.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    if phase == "start" and "start" in d:          # a re-run: keep the earlier record
        d.setdefault("earlier_starts", []).append(d.pop("start"))
        d.pop("end", None)
    d[phase] = machine_record(exp, plan)
    f.write_text(json.dumps(d, indent=1))
    return d


# --------------------------------------------------------------------------------------------------------------- plan

def pin_budget(mem_total, mem_avail, shrink=1.0):
    b = (mem_total - RESERVE) * (1 - MARGIN)
    if mem_avail is not None:
        b = min(b, mem_avail - 2 * GiB)
    return int(max(0, b) * shrink)


def choose(budget, gpu_mem=None, rounding="pow2"):
    """Shared configuration for B5 / D4 / D2 / C2: the first (tokens, batch) that fits, scanning batch >= 8 at the longest
    context (16K down to 4K in 512 steps; at each context batch 16, 12, 8), then fallbacks with batch 7..4.
    Adds batch 32 for B5 / D4 when 16K x 32 also fits (large machines, as on wulab2)."""
    def fits(R, T):
        ok = pinned_bytes(R, T, rounding=rounding) <= budget
        return ok and (gpu_mem is None or vram_bytes(R, T) <= gpu_mem * 0.92)
    for prefs, fallback in ((BATCH_PREF, False), (FALLBACK_BATCH, True)):
        for T in TOKEN_LADDER:
            for R in prefs:
                if fits(R, T):
                    b5 = [R] + ([32] if T == 16384 and R == 16 and fits(32, T) else [])
                    return dict(tokens=T, batch=R, b5_batches=b5, d4_batch=max(b5), fallback=fallback,
                                rounding=rounding, pin_budget_bytes=budget,
                                pinned_bytes={str(r): pinned_bytes(r, T, rounding=rounding) for r in b5},
                                naive_kv_bytes={str(r): naive_kv_bytes(r, T) for r in b5},
                                max_batch_at_tokens=max_batch(T, budget, rounding, gpu_mem))
    return None


def max_batch(T, budget, rounding="pow2", gpu_mem=None, upto=64):
    best = 0
    for R in range(1, upto + 1):
        if pinned_bytes(R, T, rounding=rounding) <= budget and (gpu_mem is None or vram_bytes(R, T) <= gpu_mem * 0.92):
            best = R
    return best


def c2_batches(T, budget, rounding="pow2", gpu_mem=None, cands=(1, 4, 8)):
    """C2 (KV fully on the GPU): candidates whose full KV fits on the card and whose offload runs fit in host memory"""
    out = []
    for R in cands:
        if pinned_bytes(R, T, rounding=rounding) > budget:
            continue
        if gpu_mem is not None and vram_bytes(R, T, full=True) > gpu_mem * 0.92:
            continue
        out.append(R)
    return out


def rounding_mode(root="."):
    env = os.environ.get("PIN_ROUNDING")
    if env:
        return env
    f = Path(root) / "results_4090" / "pin_probe.json"
    if f.exists():
        return json.loads(f.read_text()).get("rounding", "pow2")
    return "pow2"


def gpu_total_bytes():
    if os.environ.get("GPU_MEM_GB"):
        return int(float(os.environ["GPU_MEM_GB"]) * GiB)
    g = gpu_info()
    try:
        return int(float(g["memory.total"]) * (1 << 20)) if g else None
    except (KeyError, ValueError):
        return None


def make_plan(shrink=1.0, root="."):
    mi = meminfo()
    if mi is None:
        raise SystemExit("cannot read host memory (/proc/meminfo); set MEM_TOTAL_GB (and MEM_AVAIL_GB)")
    rounding = rounding_mode(root)
    gm = gpu_total_bytes()
    budget = pin_budget(mi[0], mi[1], shrink)
    p = choose(budget, gm, rounding)
    if p is None:
        raise SystemExit(f"nothing fits: pinned budget {budget / GiB:.1f} GiB (MemTotal {mi[0] / GiB:.1f} GiB)")
    p.update(mem_total_bytes=mi[0], mem_available_bytes=mi[1], gpu_mem_bytes=gm, shrink=shrink,
             c2_batches=c2_batches(p["tokens"], budget, rounding, gm), time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    return p


def shell_vars(p):
    return "\n".join([f"TOKENS={p['tokens']}", f"BATCH={p['batch']}", f"B5_BATCHES='{' '.join(map(str, p['b5_batches']))}'",
                      f"D4_BATCH={p['d4_batch']}", f"C2_BATCHES='{' '.join(map(str, p['c2_batches']))}'",
                      f"PLAN_FALLBACK={int(p['fallback'])}", f"PIN_BUDGET_GIB={p['pin_budget_bytes'] / GiB:.1f}",
                      f"MAX_BATCH_AT_TOKENS={p['max_batch_at_tokens']}", f"PIN_MODE={p['rounding']}"])


def describe(p):
    return (f"context {p['tokens']} tokens, B5 batches {p['b5_batches']}, D4 batch {p['d4_batch']}, C2 batches "
            f"{p['c2_batches']}, max batch at this context {p['max_batch_at_tokens']}; pinned budget "
            f"{p['pin_budget_bytes'] / GiB:.1f} GiB (rounding {p['rounding']}); pinned for batch {p['batch']}: "
            f"{p['pinned_bytes'][str(p['batch'])] / GiB:.1f} GiB (simple formula {p['naive_kv_bytes'][str(p['batch'])] / GiB:.1f} GiB)"
            + ("; FALLBACK: batch < 8" if p["fallback"] else ""))


# ------------------------------------------------------------------------------------------------------------- D2 plan

def d2_plan(slots, target_b, tokens, budget, rounding="pow2", lo=2, hi=40):
    """KV-slot budgets M (in LRU sequences) for D2 at this context: every M whose configurations (d2_bench.build_configs:
    main points, smaller candidates, LRU diagnostics) all fit in host memory in one process; kept only if some non-LRU
    policy gets a larger batch than LRU (otherwise the budget shows nothing). Returns dict(ms, curve, skipped)."""
    page = 64 * 1024
    L = slots["layers"]
    pol = {"lru": L * target_b, "ema": slots["B_pi"]["ema"]["slots_per_seq"],
           "alloc_ema": slots["B_pi"]["alloc+ema"]["slots_per_seq"]}
    if slots["B_pi"].get("pool"):
        pol["pool"] = slots["B_pi"]["pool"]["slots_per_seq"]
    ms, skipped = [], []
    for M in range(lo, hi + 1):
        budget_bytes = M * L * target_b * page
        maxb = {k: budget_bytes // (v * page) for k, v in pol.items()}
        Rs = set(maxb.values()) | {M}
        for k in pol:
            if k != "lru" and maxb[k] - 1 >= M:
                Rs.add(maxb[k] - 1)
        need = pinned_bytes(Rs, tokens, steps=(264, 24), rounding=rounding)
        gain = any(maxb[k] > maxb["lru"] for k in pol if k != "lru")
        if need > budget:
            skipped.append(dict(M=M, reason="host memory", need_gib=round(need / GiB, 1)))
        elif not gain:
            skipped.append(dict(M=M, reason="no policy fits more sequences than LRU"))
        else:
            ms.append(dict(M=M, batches=maxb, need_gib=round(need / GiB, 1)))
    cap = max([R for R in range(1, hi + 1) if pinned_bytes(R, tokens, steps=(264, 24), rounding=rounding) <= budget] or [0])
    curve = sorted({max(1, round(cap * f)) for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)}) if cap else []
    # the curve runs all its batches in one process: drop the smallest points until the cached sizes fit
    while curve and pinned_bytes(curve, tokens, steps=(264, 24), rounding=rounding) > budget:
        curve = curve[1:]
    return dict(ms=ms, curve=curve, cap=cap, skipped=skipped, policies_slots=pol)


# -------------------------------------------------------------------------------------------------------------- checks

def check_dir(kind, d, batches=(), rounds=5):
    """problems (empty = complete) for an experiment directory written by the existing drivers"""
    d = Path(d)
    if kind in ("b5", "c2"):
        from analysis_v4.check_outputs import check_ebench
        return check_ebench(d, list(batches), rounds)
    if kind == "c1b":
        return [] if (d / "c1b_pcie.json").exists() else [f"{d}/c1b_pcie.json missing"]
    if kind == "d4":
        f = d / "runs.json"
        if not f.exists():
            return [f"{f} missing"]
        r = json.loads(f.read_text())
        probs = [f"{len(r['missing'])} missing cells"] if r.get("missing") else []
        if r.get("lru_misses_equal_simulator") is False:
            probs.append("prep LRU != simulator")
        cnt = Counter((x["level"], x["policy"]) for x in r["runs"] if x.get("clean", True) and x.get("interferer_alive", True))
        for lev in ("control", "25", "50", "75"):
            for p in ("lru", "ema", "alloc_ema", "belady"):
                if cnt[lev, p] < rounds:
                    probs.append(f"{lev}/{p}: {cnt[lev, p]} valid runs (< {rounds})")
        return probs
    if kind == "d2":
        f, mf = d / "runs.json", d / "meta.json"
        if not f.exists() or not mf.exists():
            return [f"{d}: runs.json / meta.json missing"]
        r, meta = json.loads(f.read_text()), json.loads(mf.read_text())
        probs = [f"{len(r['missing'])} missing cells"] if r.get("missing") else []
        probs += [f"{k}: GPU != simulator" for k, c in r.get("checks", {}).items() if not c["gpu_equals_simulator"]]
        cnt = Counter(x["config"] for x in r["runs"] if x.get("clean", True))
        probs += [f"{c}: {cnt[c]} valid runs (< {rounds})" for c in meta["configs"] if cnt[c] < rounds]
        return probs
    return [f"unknown kind {kind}"]


# ---------------------------------------------------------------------------------------------------------- self-check

def selfcheck(need_bytes=None, strict=False, min_disk_gb=20):
    """(ok, lines). Hard failures: no nvidia-smi / card, other compute processes on the card, too little host memory for
    the plan, too little disk. Warnings: display attached to the card, high load, WSL."""
    fails, warns, info = [], [], []
    g = gpu_info()
    if g is None:
        fails.append(f"nvidia-smi not usable or card {card()} not found")
    else:
        info.append(f"GPU {g['name']} ({g['uuid']}), driver {g['driver_version']}, CUDA (driver) {g['cuda_driver_version']}, "
                    f"PCIe gen {g['pcie.link.gen.current']}/{g['pcie.link.gen.max']} x{g['pcie.link.width.current']}/"
                    f"{g['pcie.link.width.max']} (current/max; gen drops at idle), memory used {g['memory.used']} MiB")
        if g["compute_apps"]:
            fails.append(f"other compute processes on card {card()}: {g['compute_apps']}")
        if g.get("display_active", "").lower() == "enabled":
            warns.append("a display is attached to this card: close desktop GPU apps (browser, video, games) while running")
        try:
            if float(g["memory.used"]) > 1024:
                warns.append(f"{g['memory.used']} MiB already used on the card (desktop?)")
        except ValueError:
            pass
    mi = meminfo()
    if mi is None:
        fails.append("cannot read host memory; set MEM_TOTAL_GB / MEM_AVAIL_GB")
    else:
        info.append(f"host memory total {mi[0] / GiB:.1f} GiB, available {mi[1] / GiB:.1f} GiB")
        if need_bytes and mi[1] - 2 * GiB < need_bytes:
            fails.append(f"available host memory {mi[1] / GiB:.1f} GiB < plan's pinned {need_bytes / GiB:.1f} GiB + 2 GiB: "
                         "close other programs (browser, IDE, docker) and retry")
    try:
        load = os.getloadavg()[0]
        info.append(f"load average (1 min) {load:.2f} on {os.cpu_count()} CPUs")
        if load > max(2.0, 0.25 * (os.cpu_count() or 4)):
            warns.append(f"load {load:.1f}: stop other heavy jobs (compiles, other training, video) while measuring")
    except OSError:
        pass
    free = shutil.disk_usage(".").free
    info.append(f"disk free here {free / GiB:.0f} GiB")
    if free < min_disk_gb * GiB:
        fails.append(f"less than {min_disk_gb} GiB free disk")
    if sys.version_info < (3, 10):
        fails.append(f"python {sys.version.split()[0]} < 3.10")
    if is_wsl():
        warns.append("WSL2: nvidia-smi may not list compute processes (the clean-card check then cannot see other users), "
                     "and the WSL VM gets only part of the host RAM (set memory= in %UserProfile%\\.wslconfig)")
    if strict and warns:
        fails += [f"(strict) {w}" for w in warns]
    lines = [f"info: {x}" for x in info] + [f"WARN: {x}" for x in warns] + [f"FAIL: {x}" for x in fails]
    return not fails, lines


# --------------------------------------------------------------------------------------------------------------- probe

def probe_pin(nbytes=int(1.05 * GiB)):
    """Allocate one pinned tensor slightly above 1 GiB and measure the drop of MemAvailable: ~2 GiB = power-of-two rounding."""
    import torch
    mi0 = meminfo()
    t = torch.empty(nbytes, dtype=torch.uint8).pin_memory()
    t[::4096] = 1
    time.sleep(1.0)
    mi1 = meminfo()
    stats = None
    if hasattr(torch.cuda, "host_memory_stats"):
        try:
            stats = {k: v for k, v in torch.cuda.host_memory_stats().items() if "bytes" in k}
        except Exception:      # noqa: BLE001
            stats = None
    drop = mi0[1] - mi1[1]
    del t
    rounding = "pow2" if drop > 1.5 * GiB else "none"
    if stats:
        reserved = max([v for k, v in stats.items() if "reserved" in k and "current" in k] or [0])
        if reserved:
            rounding = "pow2" if reserved >= 2 * GiB else "none"
    return dict(requested_bytes=nbytes, mem_available_drop_bytes=drop, host_memory_stats=stats, rounding=rounding,
                torch=torch.__version__, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


# ---------------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--shell", action="store_true")
    p.add_argument("--plan-file", type=Path)
    p.add_argument("--shrink", type=float, default=1.0, help="multiply the pinned budget (automatic downgrade after OOM)")
    p.add_argument("--reuse", action="store_true", help="reuse --plan-file if it exists (shared context for all experiments)")
    m = sub.add_parser("machine")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--phase", choices=["start", "end"], required=True)
    m.add_argument("--exp")
    m.add_argument("--plan-file", type=Path)
    s = sub.add_parser("selfcheck")
    s.add_argument("--need-bytes", type=int)
    s.add_argument("--strict", action="store_true")
    pp = sub.add_parser("probe-pin")
    pp.add_argument("--out", type=Path)
    d = sub.add_parser("d2plan")
    d.add_argument("--slots", type=Path, required=True)
    d.add_argument("--target-b", type=int, required=True)
    d.add_argument("--tokens", type=int, required=True)
    d.add_argument("--plan-file", type=Path, required=True)
    d.add_argument("--max-budgets", type=int, default=4)
    d.add_argument("--shell", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("kind", choices=["b5", "c2", "d4", "d2", "c1b"])
    c.add_argument("--dir", type=Path, required=True)
    c.add_argument("--batches", type=int, nargs="*", default=[])
    c.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args(argv)

    if a.cmd == "plan":
        if a.reuse and a.plan_file and a.plan_file.exists():
            pl = json.loads(a.plan_file.read_text())
        else:
            pl = make_plan(a.shrink)
            if a.plan_file:
                a.plan_file.parent.mkdir(parents=True, exist_ok=True)
                a.plan_file.write_text(json.dumps(pl, indent=1))
        print(shell_vars(pl) if a.shell else describe(pl))
        return 0
    if a.cmd == "machine":
        pl = json.loads(a.plan_file.read_text()) if a.plan_file and a.plan_file.exists() else None
        write_machine(a.out, a.phase, a.exp, pl)
        return 0
    if a.cmd == "selfcheck":
        ok, lines = selfcheck(a.need_bytes, a.strict)
        print("\n".join(lines))
        print("selfcheck:", "OK" if ok else "FAILED")
        return 0 if ok else 3
    if a.cmd == "probe-pin":
        r = probe_pin()
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return 0
    if a.cmd == "d2plan":
        pl = json.loads(a.plan_file.read_text())
        r = d2_plan(json.loads(a.slots.read_text()), a.target_b, a.tokens, pl["pin_budget_bytes"], pl["rounding"])
        ms = [x["M"] for x in r["ms"]][-a.max_budgets:]
        if a.shell:
            print(f"D2_MS='{' '.join(map(str, ms))}'\nD2_CURVE='{' '.join(map(str, r['curve']))}'")
        else:
            print(json.dumps(dict(r, chosen_ms=ms), indent=1))
        return 0
    if a.cmd == "check":
        probs = check_dir(a.kind, a.dir, a.batches, a.rounds)
        for x in probs:
            print(f"check {a.kind} {a.dir}: {x}")
        print(f"check {a.kind} {a.dir}: {'complete' if not probs else 'INCOMPLETE'}")
        return 0 if not probs else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())

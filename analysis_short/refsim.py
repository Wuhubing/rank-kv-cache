"""Independent CPU reference cache simulator for the short-document check (PR #10).

Written from the specification in FULL_REPRODUCTION.md section 3 only.  It does
not import Xiaoyang's sim/replay/kvpolicy code, nor any policy code from this
repository, so agreement with his ``by_layer.csv`` is an independent check.

One stream = one (document, layer).  Each stream starts from an empty cache.

Per decode step t with selection ``sel`` (K page ids, rank order):
  1. hits = sel ∩ resident, misses = sel \\ resident.  The selected pages are
     protected: victims are drawn only from resident pages that are not
     selected this step.
  2. EMA policies first update every *old* resident page with this step's
     input (selected or not), at the archived score precision (float32).
  3. If |resident| + |misses| > B, evict the excess, smallest key first.
  4. Missed pages are inserted; EMA of a new/reloaded page is initialised to
     this step's input.  Evicted pages lose their EMA.
  5. Every selected page records last=t and was_miss (miss at this step).

Eviction key (smallest evicted first) = (primary, last, was_miss?0:1, -page):
  lru        primary = 0                (pure recency)
  score      primary = current-step page score
  rank_ema   primary = EMA of (K-rank+1)/K, unselected input 0
  score_ema  primary = EMA of (s - s_K)/(s_1 - s_K + 1e-6)
  belady     primary = -(next step the page is selected), never again = -inf
The recency tail is the LRU order prescribed in the spec: least recently
selected first; at equal last step the page that was a miss then goes first;
then the larger page id goes first.
"""
from __future__ import annotations

import numpy as np

POLICIES = ("lru", "rank_ema", "score", "score_ema", "belady")
EPS = 1e-6


def score_inputs(scores_t: np.ndarray, ranked_t: np.ndarray) -> np.ndarray:
    """Normalised score input for every page at one step (float32)."""
    s = scores_t.astype(np.float32, copy=False)
    s1 = s[ranked_t[0]]
    sk = s[ranked_t[-1]]
    den = np.float32(s1 - sk) + np.float32(EPS)
    return ((s - sk) / den).astype(np.float32)


def rank_inputs(npages: int, ranked_t: np.ndarray) -> np.ndarray:
    k = len(ranked_t)
    x = np.zeros(npages, dtype=np.float32)
    x[ranked_t] = (np.float32(k) - np.arange(k, dtype=np.float32)) / np.float32(k)
    return x


def next_use_table(ranked: np.ndarray, npages: int) -> np.ndarray:
    """nu[t, p] = first step > t at which p is selected (T if never)."""
    T = len(ranked)
    nu = np.empty((T, npages), dtype=np.int64)
    cur = np.full(npages, T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        nu[t] = cur
        cur = cur.copy()
        cur[ranked[t]] = t
    return nu


def simulate(ranked, scores, budget: int, policy: str, alpha: float = 0.5,
             trace: bool = False):
    """Replay one stream.

    ranked : (T, K) int, rank order (rank 1 first).
    scores : (T, P) float32 page scores (NaN past the valid range) or None.
    Returns dict(accesses, misses, compulsory[, steps]).
    """
    if policy not in POLICIES:
        raise ValueError(policy)
    ranked = np.asarray(ranked, dtype=np.int64)
    T, K = ranked.shape
    if budget < K:
        raise ValueError("budget must hold one full selection")
    npages = int(ranked.max()) + 1
    if scores is not None:
        npages = max(npages, scores.shape[1])
    a = np.float32(alpha)
    b = np.float32(1.0) - a
    resident = np.zeros(npages, dtype=bool)
    last = np.full(npages, -1, dtype=np.int64)
    was_miss = np.zeros(npages, dtype=bool)
    ema = np.zeros(npages, dtype=np.float32)
    seen = np.zeros(npages, dtype=bool)
    nu = next_use_table(ranked, npages) if policy == "belady" else None
    ids = np.arange(npages)
    misses = 0
    steps = []
    for t in range(T):
        sel = ranked[t]
        if len(np.unique(sel)) != K:
            raise ValueError(f"duplicate page in selection at step {t}")
        selmask = np.zeros(npages, dtype=bool)
        selmask[sel] = True
        miss = sel[~resident[sel]]
        x = None
        if policy == "rank_ema":
            x = rank_inputs(npages, sel)
        elif policy == "score_ema":
            x = score_inputs(scores[t], sel)
        if x is not None:
            old = resident
            ema[old] = a * x[old] + b * ema[old]
        excess = int(resident.sum()) + len(miss) - budget
        victims = np.empty(0, dtype=np.int64)
        if excess > 0:
            cand = ids[resident & ~selmask]
            if policy == "lru":
                primary = np.zeros(len(cand))
            elif policy == "score":
                primary = scores[t][cand].astype(np.float64)
                if np.isnan(primary).any():
                    raise ValueError("resident page without a score")
            elif policy in ("rank_ema", "score_ema"):
                primary = ema[cand].astype(np.float64)
            else:
                primary = -nu[t][cand].astype(np.float64)
            # lexsort: last key is primary
            order = np.lexsort((-cand, np.where(was_miss[cand], 0, 1), last[cand], primary))
            victims = cand[order[:excess]]
            resident[victims] = False
            ema[victims] = 0
        resident[miss] = True
        if x is not None:
            ema[miss] = x[miss]
        was_miss[sel] = False
        was_miss[miss] = True
        last[sel] = t
        misses += len(miss)
        seen[sel] = True
        if trace:
            steps.append(dict(step=t, misses=[int(p) for p in miss],
                              victims=[int(p) for p in victims]))
        if resident.sum() > budget:
            raise AssertionError("budget overflow")
    out = dict(accesses=T * K, misses=misses, compulsory=int(seen.sum()))
    if trace:
        out["steps"] = steps
    return out


def topk_from_scores(scores_t: np.ndarray, valid: int, k: int) -> np.ndarray:
    """Ordered top-k over the valid page range; ties prefer the smaller id."""
    s = scores_t[:valid].astype(np.float32)
    if not np.isfinite(s).all():
        raise ValueError("non-finite score in valid range")
    order = np.lexsort((np.arange(valid), -s))
    return order[:k]

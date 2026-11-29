"""Feature groups and the learned-eviction policy for the learned-ceiling analysis (L1).

A `Doc` holds one trace (kvpolicy.load) plus arrays derived from it that do not depend on the replacement policy:
  Zc[T, L, P]   z = (s - s_K) / (s_1 - s_K + 1e-6) of every page (kvpolicy._z), NaN (page not yet complete) -> ZLO,
                clipped to [ZLO, ZHI]
  SEL[T, L, P]  1 if the page is in the step's top-K
  ZM8, SF8      mean of Zc / SEL over the last 8 steps (t-7..t, fewer at the start)
  top/kth/med   raw selector score of rank 1, rank K, and the median over completed pages, per (t, l)
  nel           number of completed pages per (t, l)
  phase[T]      1 once the model has emitted </think> (token 151668) among the tokens known at step t (generated[:t+1])
  NEXT[T, L, P] next step > t at which the page is selected in that layer (NONE = never) -- labels only

`LearnPolicy` is a kvpolicy.Policy and is replayed by kvpolicy.simulate unchanged. At every eviction it builds one
feature row per candidate (resident, not selected at this step), asks scorer(X, policy, candidates) and evicts the n smallest keys
(keep, last selection, was-hit, -page) -- the same tie-break as every score policy in kvpolicy. `keep` comes from a
scorer (lower = evict first); without one it is the score EMA (alpha 0.5, = kvpolicy ScoreEMA), which is the
round-0 behaviour policy.

Features (COLS lists every column; GROUPS maps a group to its column indices). Only information available at the
eviction of step t in layer l is used: scores and selections of steps <= t in layer l, of step t in layers < l and of
step t-1 in layers > l, plus the policy's own state.
  g0 base     z, ema (alpha 0.5, reset on admission), pw (normalised power-law kernel of z, gamma 1, reset on
              admission), age = log1p(steps since last selected), resid = log1p(steps since admission),
              cnt = log1p(selections while resident), lru = LRU order among the candidates (0 = LRU victim, 1 = MRU)
  g1 history  z and selection of the page at steps t-63..t (H = 64; H = 16 is the last 16 of each)
  g2 layers   z, selection and availability of the page at (t, l-1), (t, l-2), (t-1, l+1), (t-1, l+2)
  g3 neighb.  for pages p-4..p-1, p+1..p+4: selection at t, z at t, mean z and selection rate over t-7..t, in range
  g4 global   log1p(t), l/(L-1), raw top-1, raw K-th, raw median, log(#completed pages), miss rate of this layer over
              the previous 16 steps, fraction of the current selection that misses, answer phase
  g5 query    not built: the traces store no query vectors and no new traces are collected
"""
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

import kvpolicy as kp
from kvpolicy_v2 import powerlaw_mixture

THINK_END = 151668
ZLO, ZHI = -8.0, 2.0
H = 64
NBR = (-4, -3, -2, -1, 1, 2, 3, 4)
XL = ((0, -1), (0, -2), (-1, 1), (-1, 2))
NONE = 32767          # NEXT sentinel: never selected again
FAR = 512             # labels: a page never selected again gets distance T - t + FAR (as analysis_v3.learn)
CAP = 1024            # labels: log1p(min(d, CAP))
F16_MAX = 6.0e4

_R, _W, _ = powerlaw_mixture(1.0)
RATES = np.array([float(r) for r, w in zip(_R, _W) if w > 0])
WTS = [float(w) for w in _W if w > 0]

G0 = ["z", "ema", "pw", "age", "resid", "cnt", "lru"]
G1 = [f"zh{i}" for i in range(H)] + [f"sh{i}" for i in range(H)]       # index H-1 = step t
G2 = [f"{k}_{dt}{dl:+d}" for dt, dl in XL for k in ("xz", "xs", "xv")]
G3 = [f"{k}_{o:+d}" for o in NBR for k in ("ns", "nz", "nzm", "nsf", "nv")]
G4 = ["logt", "layer", "top", "kth", "med", "lognel", "missrate", "curmiss", "phase"]
COLS = G0 + G1 + G2 + G3 + G4
_off = np.cumsum([0, len(G0), len(G1), len(G2), len(G3), len(G4)])
GROUPS = {f"g{i}": list(range(_off[i], _off[i + 1])) for i in range(5)}
G1Z = list(range(_off[1], _off[1] + H))
G1S = list(range(_off[1] + H, _off[2]))
NFEAT = len(COLS)


def columns(groups, h=H):
    """Column indices for a set of groups; h < H keeps only the last h steps of g1."""
    out = []
    for g in sorted(groups):
        if g == "g1" and h < H:
            out += G1Z[H - h:] + G1S[H - h:]
        else:
            out += GROUPS[g]
    return out


def _roll_mean(a, w):
    c = np.cumsum(a, axis=0, dtype=np.float64)
    out = c.copy()
    out[w:] -= c[:-w]
    n = np.minimum(np.arange(1, a.shape[0] + 1), w).reshape((-1,) + (1,) * (a.ndim - 1))
    return (out / n).astype(np.float32)


def phase_from_meta(path, T):
    meta = Path(str(path)[:-4] + ".json")
    if not meta.exists():
        return np.zeros(T, np.float32)
    g = json.loads(meta.read_text()).get("generated") or []
    ph = np.zeros(T, np.float32)
    if THINK_END in g:
        i = g.index(THINK_END)        # generated[:t+1] contains it from t = i on
        ph[i:] = 1.0
    return ph


class Doc:
    def __init__(self, path):
        R, S, rid = kp.load(path)
        self.path, self.rid, self.R, self.S = str(path), rid, R, S
        T, L, P = S.shape
        self.T, self.L, self.P = T, L, P
        R64 = R.astype(np.int64)
        cnt = (R64 >= 0).sum(2)
        tt, ll = np.meshgrid(np.arange(T), np.arange(L), indexing="ij")
        top = S[tt, ll, R64[:, :, 0]]
        kth = S[tt, ll, np.take_along_axis(R64, (cnt - 1)[..., None], 2)[..., 0]]
        with np.errstate(invalid="ignore"):
            Z = (S - kth[..., None]) / (top - kth + 1e-6)[..., None]
        self.Zc = np.clip(np.nan_to_num(Z, nan=ZLO), ZLO, ZHI).astype(np.float32)
        del Z
        sel = np.zeros((T, L, P + 1), np.uint8)
        sel[tt[..., None], ll[..., None], np.where(R64 >= 0, R64, P)] = 1
        self.SEL = np.ascontiguousarray(sel[..., :P])
        del sel
        self.ZM8 = _roll_mean(self.Zc, 8)
        self.SF8 = _roll_mean(self.SEL.astype(np.float32), 8)
        self.top, self.kth = top.astype(np.float64), kth.astype(np.float64)
        self.med = np.nanmedian(S, axis=2).astype(np.float64)
        self.nel = np.isfinite(S).sum(2)
        self.phase = phase_from_meta(path, T)
        nxt = np.full((L, P), NONE, np.int16)
        self.NEXT = np.empty((T, L, P), np.int16)
        for t in range(T - 1, -1, -1):
            self.NEXT[t] = nxt
            m = R64[t] >= 0
            nxt[np.nonzero(m)[0], R64[t][m]] = t

    def distance(self, t, l, pages):
        """Steps until the next selection after t (never: T - t + FAR)."""
        n = self.NEXT[t, l, pages].astype(np.int64)
        return np.where(n == NONE, self.T - t + FAR, n - t)


def labels(doc, t, l, cands, n):
    """(logd, in16, belady) for the candidates of one eviction: log1p(min(distance, CAP)), selected within 16 steps,
    and whether the offline optimum (kvpolicy Belady: farthest next use first, ties by smaller page id) evicts it
    from this state."""
    d = doc.distance(t, l, cands)
    nxt = doc.NEXT[t, l, cands].astype(np.float64)
    nxt[nxt == NONE] = np.inf
    order = np.lexsort((cands, -nxt))
    bel = np.zeros(len(cands), np.uint8)
    bel[order[:n]] = 1
    return np.log1p(np.minimum(d, CAP)).astype(np.float32), (d <= 16).astype(np.uint8), bel


def to_f16(X):
    """Storage / inference precision of the feature matrix (training and replay see the same values)."""
    return np.clip(X, -F16_MAX, F16_MAX).astype(np.float16)


class LearnPolicy(kp.Policy):
    needs_scores = True

    def __init__(self, K, doc=None, layer=0, scorer=None, collect=None, sample=1.0, seed=0, **kw):
        super().__init__(K, **kw)
        self.doc, self.l, self.scorer, self.collect, self.sample = doc, layer, scorer, collect, sample
        self.rng = np.random.default_rng([seed, layer])
        P = doc.P
        self.res = np.zeros(P, bool)
        self.ema = np.zeros(P)
        self.acc = np.zeros((P, len(RATES)))
        self.nrm = np.zeros((P, len(RATES)))
        self.adm = np.zeros(P, np.int64)
        self.cnt = np.zeros(P)
        self.lastv = np.zeros(P, np.int64)
        self.hitv = np.zeros(P, bool)
        self.mh = deque(maxlen=16)
        self.nevict = 0

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        s = np.asarray(srow, dtype=np.float64)
        kth, top = s[ranked[-1]], s[ranked[0]]
        self.zrow = (s - kth) / (top - kth + 1e-6)
        r = np.flatnonzero(self.res)
        x = self.zrow[r]
        self.ema[r] = 0.5 * self.ema[r] + (1 - 0.5) * x
        self.acc[r] = RATES * self.acc[r] + x[:, None]
        self.nrm[r] = RATES * self.nrm[r] + 1.0
        self.rk = np.fromiter(ranked, np.int64, len(ranked))

    def pw(self, c):
        a = np.zeros(len(c))
        b = np.zeros(len(c))
        for j, w in enumerate(WTS):          # same summation order as kvpolicy_v2.PowerLawDecay.value
            a = a + w * self.acc[c, j]
            b = b + w * self.nrm[c, j]
        return a / b

    def features(self, c, lru):
        d, t, l = self.doc, self.t, self.l
        n = len(c)
        X = np.empty((n, NFEAT), np.float64)
        X[:, 0] = self.zrow[c]
        X[:, 1] = self.ema[c]
        X[:, 2] = self.pw(c)
        X[:, 3] = np.log1p(t - self.lastv[c])
        X[:, 4] = np.log1p(t - self.adm[c])
        X[:, 5] = np.log1p(self.cnt[c])
        X[:, 6] = lru
        o = _off[1]
        ts = np.arange(t - H + 1, t + 1)
        ok = ts >= 0
        tc = np.maximum(ts, 0)
        zh = d.Zc[tc[:, None], l, c[None, :]].T
        sh = d.SEL[tc[:, None], l, c[None, :]].T.astype(np.float64)
        zh[:, ~ok] = ZLO
        sh[:, ~ok] = 0.0
        X[:, o:o + H] = zh
        X[:, o + H:o + 2 * H] = sh
        o = _off[2]
        for dt, dl in XL:
            tt, ll = t + dt, l + dl
            if tt >= 0 and 0 <= ll < d.L:
                X[:, o], X[:, o + 1], X[:, o + 2] = d.Zc[tt, ll, c], d.SEL[tt, ll, c], 1.0
            else:
                X[:, o], X[:, o + 1], X[:, o + 2] = 0.0, 0.0, 0.0
            o += 3
        for off in NBR:
            q = c + off
            v = (q >= 0) & (q < d.P)
            qc = np.clip(q, 0, d.P - 1)
            X[:, o] = np.where(v, d.SEL[t, l, qc], 0)
            X[:, o + 1] = np.where(v, d.Zc[t, l, qc], ZLO)
            X[:, o + 2] = np.where(v, d.ZM8[t, l, qc], ZLO)
            X[:, o + 3] = np.where(v, d.SF8[t, l, qc], 0)
            X[:, o + 4] = v
            o += 5
        mr = sum(self.mh) / (len(self.mh) * self.K) if self.mh else 0.0
        cur = float((~self.res[self.rk]).mean())
        X[:, o:o + 9] = [math.log1p(t), l / max(d.L - 1, 1), d.top[t, l], d.kth[t, l], d.med[t, l],
                         math.log(max(d.nel[t, l], 1)), mr, cur, d.phase[t]]
        return X

    def evict(self, cands, n):
        c = np.fromiter(cands, np.int64, len(cands))
        last, hit = self.lastv[c], self.hitv[c]
        lo = np.lexsort((-c, hit, last))
        lru = np.empty(len(c))
        lru[lo] = np.arange(len(c)) / max(len(c) - 1, 1)
        take = self.collect is not None and (self.sample >= 1.0 or self.rng.random() < self.sample)
        if self.scorer is None and not take:
            keep = self.ema[c]
        else:
            X = to_f16(self.features(c, lru))
            keep = self.ema[c] if self.scorer is None else np.asarray(self.scorer(X, self, c), np.float64)
            if take:
                self.collect.append((self.l, self.t, c, X, n, keep))
        order = np.lexsort((-c, hit, last, keep))
        self.nevict += 1
        return c[order[:n]].tolist()

    def dropped(self, p):
        super().dropped(p)
        self.res[p] = False
        self.cnt[p] = 0.0

    def admit(self, hits, misses):
        super().admit(hits, misses)
        rk, t = self.rk, self.t
        self.lastv[rk] = t
        self.hitv[rk] = self.res[rk]
        self.cnt[rk] += 1.0
        m = np.fromiter(misses, np.int64, len(misses))
        x = self.zrow[m]
        self.ema[m] = x
        self.acc[m] = x[:, None]
        self.nrm[m] = 1.0
        self.adm[m] = t
        self.cnt[m] = 1.0
        self.res[m] = True
        self.mh.append(len(misses))


def replay(doc, B, scorer=None, layers=None, collect=None, sample=1.0, seed=0):
    """Replay `layers` of one document with kvpolicy.simulate; returns {layer: counts}. With `collect` (a list),
    sampled eviction moments are appended as (layer, t, candidates, X float16, n, keep).
    LearnPolicy is entered in kvpolicy.POLICIES only for the duration of the call, so the policy table that other
    code and tests iterate over is unchanged."""
    out = {}
    kp.POLICIES["learnpol"] = LearnPolicy
    try:
        for l in (range(doc.L) if layers is None else layers):
            out[l] = kp.simulate(doc.R[:, l], doc.S[:, l], B, "learnpol", doc=doc, layer=l, scorer=scorer,
                                 collect=collect, sample=sample, seed=seed)
    finally:
        kp.POLICIES.pop("learnpol", None)
    return out


def pack(doc, moments):
    """Stack collected moments into training arrays with labels."""
    X, y, c16, bel, mid, page, keep = [], [], [], [], [], [], []
    meta = []
    for i, (l, t, c, Xs, n, k) in enumerate(moments):
        keep.append(k.astype(np.float32))
        a, b, e = labels(doc, t, l, c, n)
        X.append(Xs)
        y.append(a)
        c16.append(b)
        bel.append(e)
        mid.append(np.full(len(c), i, np.int32))
        page.append(c.astype(np.int32))
        meta.append((l, t, n, len(c)))
    if not moments:
        z = np.zeros(0)
        return dict(X=np.zeros((0, NFEAT), np.float16), logd=z.astype(np.float32), in16=z.astype(np.uint8),
                    bel=z.astype(np.uint8), mid=z.astype(np.int32), page=z.astype(np.int32),
                    mom=np.zeros((0, 4), np.int32), keep=z.astype(np.float32))
    return dict(X=np.vstack(X), logd=np.concatenate(y), in16=np.concatenate(c16), bel=np.concatenate(bel),
                mid=np.concatenate(mid), page=np.concatenate(page), mom=np.array(meta, np.int32),
                keep=np.concatenate(keep))

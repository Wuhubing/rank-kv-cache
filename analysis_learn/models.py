"""L2 models with no cost limit. Every model gives each candidate a `keep` score; the policy evicts the lowest.

  M1  gbdt   HistGradientBoostingRegressor on every feature column            target: log next-use distance (keep = -pred)
  M2  mlp    MLP on every feature column                                      target: reg (as M1) or cls (selected within
                                                                                       16 steps, keep = logit)
  M3  gru    GRU over the g1 sequence (z, selected) + MLP on the other groups  target: reg or cls
  M4  set    Transformer encoder over the candidate set (one token per          target: rank -- listwise softmax over the
             candidate, features as M2, no positional encoding)                         candidates of a moment; the
                                                                                       offline optimum's victims should get
                                                                                       the lowest keep (PARROT-style);
                                                                                       ranktie -- the same with every
                                                                                       equally optimal victim as target
Neural inputs: per-column clipping to the 0.1/99.9 % quantiles of the training rows, then standardisation. The grids
(GRIDS) are small and fixed; analysis_learn.run picks one point per fold on an inner validation split of the training
documents by `agreement` (share of the offline optimum's victims the model also evicts).
"""
import io
import math
import pickle
import time

import numpy as np

from analysis_learn import features as F

GRIDS = {
    "gbdt": [dict(max_leaf_nodes=31), dict(max_leaf_nodes=127)],
    "mlp": [dict(hidden=256, depth=2), dict(hidden=512, depth=3)],
    "gru": [dict(hidden=32), dict(hidden=64)],
    "set": [dict(d=64), dict(d=128)],
}
CAP_ROWS = {"gbdt": 1_500_000, "mlp": 1_500_000, "gru": 400_000}
CAP_MOMENTS = 30_000
EPOCHS = {"mlp": 3, "gru": 2, "set": 8}
ALL = ("g0", "g1", "g2", "g3", "g4")


def agreement(keep, d):
    """Share of the offline optimum's victims that the n lowest-keep candidates of each moment include."""
    mid = d["mid"]
    order = np.lexsort((keep, mid))
    m = mid[order]
    start = np.searchsorted(m, np.arange(len(d["mom"])), "left")
    rank = np.arange(len(m)) - start[m]
    chosen = rank < d["mom"][m, 2]
    return float((chosen & (d["bel"][order] == 1)).sum() / max(d["mom"][:, 2].sum(), 1))


def rank_targets(d, idx, tie=False):
    """Targets of the listwise loss for rows idx (whole moments). tie=False: the offline optimum's victims (ties among
    equally distant candidates broken by page id, as kvpolicy Belady). tie=True: every candidate whose capped label
    log1p(min(d, 1024)) is >= that of the n-th victim -- all evictions that are equally optimal at this moment."""
    if not tie:
        return d["bel"][idx].astype(np.float32)
    mid, lg = d["mid"][idx], d["logd"][idx]
    order = np.lexsort((-lg, mid))
    m = mid[order]
    first = np.r_[True, m[1:] != m[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(m)), 0))
    rank = np.arange(len(m)) - start
    n = d["mom"][m, 2]
    thr = {}
    sel = rank == n - 1
    thr = dict(zip(m[sel], lg[order][sel]))
    t = np.array([thr.get(x, -np.inf) for x in mid], np.float32)
    return (lg >= t).astype(np.float32)


def sample_rows(d, cap, rng):
    n = len(d["logd"])
    return np.sort(rng.choice(n, cap, replace=False)) if n > cap else np.arange(n)


def sample_moments(d, cap, rng):
    nm = len(d["mom"])
    keep = np.sort(rng.choice(nm, cap, replace=False)) if nm > cap else np.arange(nm)
    mask = np.zeros(nm, bool)
    mask[keep] = True
    return np.flatnonzero(mask[d["mid"]])


class Prep:
    def __init__(self, X, cols):
        self.cols = np.asarray(cols)
        A = X[:, self.cols].astype(np.float32)
        self.lo = np.quantile(A, 0.001, axis=0)
        self.hi = np.quantile(A, 0.999, axis=0)
        A = np.clip(A, self.lo, self.hi)
        self.mu = A.mean(0)
        self.sd = A.std(0) + 1e-6

    def __call__(self, X):
        A = np.clip(X[:, self.cols].astype(np.float32), self.lo, self.hi)
        return (A - self.mu) / self.sd


class Model:
    """kind in gbdt|mlp|gru|set; target in reg|cls|rank; groups: feature groups used; h: g1 history length."""

    def __init__(self, kind, target="reg", hp=None, groups=ALL, h=F.H, seed=0, threads=1, cols=None):
        self.kind, self.target, self.hp, self.groups, self.h, self.seed = kind, target, dict(hp or {}), tuple(groups), h, seed
        self.threads = threads
        self.cols = F.columns(self.groups, h) if cols is None else list(cols)
        self.log = []

    # ------------------------------------------------------------------ training
    def fit(self, d, cap_scale=1.0):
        rng = np.random.default_rng(self.seed)
        t0 = time.time()
        if self.kind == "gbdt":
            from sklearn.ensemble import HistGradientBoostingRegressor
            idx = sample_rows(d, int(CAP_ROWS["gbdt"] * cap_scale), rng)
            self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, min_samples_leaf=100,
                                                   early_stopping=False, random_state=self.seed, **self.hp)
            self.m.fit(d["X"][idx][:, self.cols].astype(np.float32), d["logd"][idx])
            self.log.append(dict(rows=int(len(idx)), seconds=round(time.time() - t0, 1)))
            return self
        import torch
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        if self.kind == "set":
            idx = sample_moments(d, int(CAP_MOMENTS * cap_scale), rng)
        else:
            idx = sample_rows(d, int(CAP_ROWS[self.kind] * cap_scale), rng)
        X = d["X"][idx]
        self.prep = Prep(X, self.cols)
        A = torch.from_numpy(self.prep(X))
        self.net = self._build(A.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        E = EPOCHS[self.kind]
        if self.kind == "set":
            self._fit_set(A, d, idx, opt, E, rng)
        else:
            y = torch.from_numpy((d["logd"] if self.target == "reg" else d["in16"])[idx].astype(np.float32))
            if self.target == "reg":
                ym, ys = float(y.mean()), float(y.std() + 1e-6)
                self.ynorm = (ym, ys)
                y = (y - ym) / ys
            lossf = torch.nn.MSELoss() if self.target == "reg" else torch.nn.BCEWithLogitsLoss()
            bs = 2048 if self.kind == "mlp" else 1024
            n = len(y)
            steps = E * math.ceil(n / bs)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
            for ep in range(E):
                perm = torch.from_numpy(rng.permutation(n))
                tot = 0.0
                for i in range(0, n, bs):
                    b = perm[i:i + bs]
                    loss = lossf(self.net(A[b]).squeeze(-1), y[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
                    tot += float(loss) * len(b)
                self.log.append(dict(epoch=ep, loss=tot / n, seconds=round(time.time() - t0, 1)))
        self.log.append(dict(rows=int(len(idx)), seconds=round(time.time() - t0, 1)))
        self.net.eval()
        return self

    def _fit_set(self, A, d, idx, opt, E, rng):
        import torch
        mid = d["mid"][idx]
        bel = torch.from_numpy(rank_targets(d, idx, tie=self.target == "ranktie"))
        bounds = np.flatnonzero(np.diff(mid)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(mid)]])
        nm, bs = len(starts), 64
        steps = E * math.ceil(nm / bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
        t0 = time.time()
        for ep in range(E):
            perm = rng.permutation(nm)
            tot = 0.0
            for i in range(0, nm, bs):
                g = perm[i:i + bs]
                x, mask, bl = self._pad(A, bel, starts[g], ends[g])
                keep = self.net(x, mask)
                logp = torch.log_softmax((-keep).masked_fill(mask, -1e9), dim=1)
                loss = -((logp * bl).sum(1) / bl.sum(1).clamp(min=1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss) * len(g)
            self.log.append(dict(epoch=ep, loss=tot / nm, seconds=round(time.time() - t0, 1)))

    @staticmethod
    def _pad(A, bel, s, e):
        import torch
        m = int((e - s).max())
        x = torch.zeros(len(s), m, A.shape[1])
        bl = torch.zeros(len(s), m)
        mask = torch.ones(len(s), m, dtype=torch.bool)
        for j, (a, b) in enumerate(zip(s, e)):
            x[j, :b - a] = A[a:b]
            bl[j, :b - a] = bel[a:b]
            mask[j, :b - a] = False
        return x, mask, bl

    def _build(self, nin):
        import torch
        from torch import nn
        hp = self.hp
        if self.kind == "mlp":
            layers, w = [], nin
            for _ in range(hp["depth"]):
                layers += [nn.Linear(w, hp["hidden"]), nn.ReLU()]
                w = hp["hidden"]
            return nn.Sequential(*layers, nn.Linear(w, 1))
        if self.kind == "gru":
            seq = "g1" in self.groups and self.cols == F.columns(self.groups, self.h)
            net = GRUNet(nin, self.h if seq else 0, hp["hidden"])
            if seq:
                a = len(F.columns([g for g in self.groups if g < "g1"], self.h))
                net.g1 = (a, a + 2 * self.h)
            return net
        return SetNet(nin, hp["d"])

    # ------------------------------------------------------------------ inference
    def keep(self, X):
        """keep score for candidate rows (float16 feature matrix); lower = evict first."""
        if self.kind == "gbdt":
            return -self.m.predict(X[:, self.cols].astype(np.float32))
        import torch
        with torch.no_grad():
            A = torch.from_numpy(self.prep(X))
            if self.kind == "set":
                return self.net(A[None], None)[0].numpy().astype(np.float64)
            out = self.net(A).squeeze(-1).numpy().astype(np.float64)
        return -out if self.target == "reg" else out

    def keep_batched(self, d, bs=200_000):
        if self.kind != "set":
            return np.concatenate([self.keep(d["X"][i:i + bs]) for i in range(0, len(d["logd"]), bs)]) \
                if len(d["logd"]) else np.zeros(0)
        out = np.empty(len(d["logd"]))
        mid = d["mid"]
        bounds = np.flatnonzero(np.diff(mid)) + 1
        for a, b in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(mid)]])):
            out[a:b] = self.keep(d["X"][a:b])
        return out

    def scorer(self):
        import torch
        torch.set_num_threads(1)
        return lambda X, pol, c: self.keep(X)

    def dumps(self):
        if self.kind != "gbdt":
            import torch
            buf = io.BytesIO()
            torch.save(self.net.state_dict(), buf)
            state = dict(self.__dict__, net=None, _sd=buf.getvalue())
        else:
            state = dict(self.__dict__)
        return pickle.dumps(state)

    @classmethod
    def loads(cls, b):
        state = pickle.loads(b)
        m = cls.__new__(cls)
        m.__dict__.update(state)
        if m.kind != "gbdt":
            import torch
            m.net = m._build(len(m.prep.cols))
            m.net.load_state_dict(torch.load(io.BytesIO(state["_sd"])))
            m.net.eval()
            del m.__dict__["_sd"]
        return m

    def n_params(self):
        if self.kind == "gbdt":
            return int(sum(p.get_n_leaf_nodes() * 2 - 1 for it in self.m._predictors for p in it))
        return int(sum(p.numel() for p in self.net.parameters()))


def _gru_cls():
    import torch
    from torch import nn

    class _GRU(nn.Module):
        """GRU over the last h steps of (z, selected) of the page, combined with an MLP over the other columns.
        Input columns follow features.columns(groups, h): the g1 block is h z values then h selection flags."""

        def __init__(self, nin, h, hidden):
            super().__init__()
            self.h = h
            nstat = nin - 2 * h
            self.gru = nn.GRU(2, hidden, batch_first=True) if h else None
            self.stat = nn.Sequential(nn.Linear(nstat, 256), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(256 + (hidden if h else 0), 128), nn.ReLU(), nn.Linear(128, 1))
            self.g1 = None

        def forward(self, x):
            if not self.h:
                return self.head(self.stat(x))
            a, b = self.g1
            seq = torch.stack([x[:, a:a + self.h], x[:, a + self.h:b]], -1)
            stat = torch.cat([x[:, :a], x[:, b:]], 1)
            _, hN = self.gru(seq)
            return self.head(torch.cat([self.stat(stat), hN[-1]], 1))
    return _GRU


def _set_cls():
    from torch import nn

    class _Set(nn.Module):
        def __init__(self, nin, d):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(nin, d), nn.ReLU(), nn.Linear(d, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.out = nn.Linear(d, 1)

        def forward(self, x, mask):
            return self.out(self.enc(self.inp(x), src_key_padding_mask=mask)).squeeze(-1)
    return _Set


def GRUNet(nin, h, hidden):
    net = _gru_cls()(nin, h, hidden)
    return net


def SetNet(nin, d):
    return _set_cls()(nin, d)

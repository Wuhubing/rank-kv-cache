"""analysis_learn (learned-ceiling): causal features, labels against the offline optimum, replay equivalence, models."""
import numpy as np
import pytest

import kvpolicy as kp
from analysis_learn import dataset as D
from analysis_learn import features as F
from analysis_learn import models as M
from analysis_learn import run as RUN
from test_kvpolicy_v2 import synthetic

T, K, B = 80, 8, 12


def make_trace(path, seed=0, L=3, edit=None):
    layers = [synthetic(seed=seed * 10 + l, T=T, P0=40, K=K) for l in range(L)]
    R = np.stack([x[0] for x in layers], 1)
    S = np.stack([x[1] for x in layers], 1)
    if edit is not None:
        edit(R, S)
    np.savez(path, ranked=R.astype(np.int16), scores=S.astype(np.float16), rid=np.array(f"syn/{seed}"))
    return str(path)


@pytest.fixture
def trace(tmp_path):
    return make_trace(tmp_path / "a.npz")


def kp_misses(path, name, **kw):
    R, S, _ = kp.load(path)
    return [kp.simulate(R[:, l], S[:, l], B, name, **kw)["misses"] for l in range(R.shape[1])]


def test_columns_and_groups():
    assert F.NFEAT == len(F.COLS) == sum(len(v) for v in F.GROUPS.values())
    assert len(F.columns(["g1"], 16)) == 32 and len(F.columns(["g1"])) == 2 * F.H
    assert F.columns(["g0", "g4"]) == F.GROUPS["g0"] + F.GROUPS["g4"]


def test_behaviour_policy_is_score_ema(trace):
    doc = F.Doc(trace)
    got = [c["misses"] for c in F.replay(doc, B).values()]
    assert got == kp_misses(trace, "ema", alpha=0.5)
    mom = []
    got2 = [c["misses"] for c in F.replay(doc, B, collect=mom, sample=1.0).values()]
    assert got2 == got and len(mom) > 0          # collecting features does not change the decisions


def test_power_law_and_lru_state_match_kvpolicy(trace):
    doc = F.Doc(trace)
    pw = [c["misses"] for c in F.replay(doc, B, scorer=lambda X, pol, c: pol.pw(c)).values()]
    assert pw == kp_misses(trace, "powerlaw", gamma=1.0, normalize=True)
    lru = [c["misses"] for c in F.replay(doc, B, scorer=lambda X, pol, c: np.zeros(len(c))).values()]
    assert lru == kp_misses(trace, "lru")


def test_features_are_causal(tmp_path):
    t0 = 50

    def edit(R, S):                       # change the future: every layer after t0, and layers > 0 at t0
        rng = np.random.default_rng(7)
        for t in range(t0 + 1, T):
            for l in range(R.shape[1]):
                n = int(np.isfinite(S[t, l]).sum())
                S[t, l, :n] = rng.normal(0, 1, n)
                R[t, l] = np.argsort(-S[t, l, :n], kind="stable")[:K]
        for l in range(1, R.shape[1]):
            n = int(np.isfinite(S[t0, l]).sum())
            S[t0, l, :n] = rng.normal(0, 1, n)
            R[t0, l] = np.argsort(-S[t0, l, :n], kind="stable")[:K]
    a = make_trace(tmp_path / "a.npz")
    b = make_trace(tmp_path / "b.npz", edit=edit)
    ma, mb = [], []
    F.replay(F.Doc(a), B, collect=ma, sample=1.0)
    F.replay(F.Doc(b), B, collect=mb, sample=1.0)
    key = lambda m: {(l, t): (c, X) for l, t, c, X, n, k in m if (l == 0 and t <= t0) or (l >= 1 and t < t0)}
    ka, kb = key(ma), key(mb)
    assert ka.keys() == kb.keys() and len(ka) > 20
    for k in ka:
        assert np.array_equal(ka[k][0], kb[k][0])
        assert np.array_equal(ka[k][1], kb[k][1]), k
    # and the future did change: some later moment differs
    later = [(l, t) for l, t, *_ in ma if t > t0]
    assert later and any(not np.array_equal(dict(((l, t), X) for l, t, c, X, n, k in ma)[x],
                                            dict(((l, t), X) for l, t, c, X, n, k in mb).get(x, np.zeros(0)))
                         for x in later)


def oracle(X, pol, c):
    nxt = pol.doc.NEXT[pol.t, pol.l, c].astype(np.float64)
    nxt[nxt == F.NONE] = 1e6
    return -nxt + 1e-7 * c                 # farthest next use first, ties by smaller page id (kvpolicy Belady)


def test_labels_agree_with_offline_optimum(trace):
    doc = F.Doc(trace)
    mom = []
    got = [c["misses"] for c in F.replay(doc, B, scorer=oracle, collect=mom, sample=1.0).values()]
    assert got == kp_misses(trace, "belady")
    d = F.pack(doc, mom)
    lt = d["mom"][d["mid"], :2]
    nxt = doc.NEXT[lt[:, 1], lt[:, 0], d["page"]].astype(np.float64)
    nxt[nxt == F.NONE] = 1e6
    assert M.agreement(-nxt * 1e4 + d["page"], d) == 1.0     # stored float32 keep drops the page tie-break
    # distance labels against a brute-force scan of the trace
    R = doc.R.astype(int)
    for j in np.random.default_rng(0).choice(len(d["logd"]), 200, replace=False):
        l, t = d["mom"][d["mid"][j], :2]
        p = d["page"][j]
        fut = [s for s in range(t + 1, doc.T) if p in R[s, l]]
        dist = fut[0] - t if fut else doc.T - t + F.FAR
        assert d["logd"][j] == np.float32(np.log1p(min(dist, F.CAP)))
        assert d["in16"][j] == (dist <= 16)


def test_lru_behaviour_agreement_below_one(trace):
    doc = F.Doc(trace)
    mom = []
    F.replay(doc, B, collect=mom, sample=1.0)
    d = F.pack(doc, mom)
    assert 0.0 < M.agreement(d["keep"], d) < 1.0


def test_dataset_roundtrip_and_concat(trace, tmp_path):
    d, _ = D.collect_doc(trace, B, sample=0.5, seed=1)
    D.save(tmp_path / "x.npz", d)
    e = D.load(tmp_path / "x.npz")
    assert all(np.array_equal(d[k], e[k]) for k in d)
    c = D.concat([d, e])
    assert len(c["mom"]) == 2 * len(d["mom"]) and c["mid"].max() == len(c["mom"]) - 1
    assert d["X"].dtype == np.float16 and np.isfinite(d["X"].astype(np.float32)).all()


def test_split_holds_out_two_documents():
    for k in range(RUN.NFOLD):
        held, val, train = RUN.split(14, k)
        assert len(held) == 2 and len(train) == 12 and not set(held) & set(train) and set(val) <= set(train)
    assert sorted(sum((RUN.split(14, k)[0] for k in range(RUN.NFOLD)), [])) == list(range(14))


@pytest.mark.parametrize("kind,target", [("gbdt", "reg"), ("mlp", "reg"), ("mlp", "cls"), ("gru", "reg"),
                                         ("gru", "cls"), ("set", "rank"), ("set", "ranktie")])
def test_models_fit_replay_and_roundtrip(trace, kind, target, monkeypatch):
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    monkeypatch.setitem(M.EPOCHS, "mlp", 1)
    monkeypatch.setitem(M.EPOCHS, "gru", 1)
    monkeypatch.setitem(M.EPOCHS, "set", 1)
    d, doc = D.collect_doc(trace, B, sample=1.0)
    hp = dict(M.GRIDS[kind][0])
    if kind == "gbdt":
        hp["max_leaf_nodes"] = 7
    m = M.Model(kind, target, hp, seed=0).fit(d)
    k = m.keep_batched(d)
    assert k.shape == d["logd"].shape and np.isfinite(k).all()
    assert 0.0 <= M.agreement(k, d) <= 1.0
    got = sum(c["misses"] for c in F.replay(doc, B, scorer=m.scorer()).values())
    assert got >= sum(kp_misses(trace, "belady"))
    m2 = M.Model.loads(m.dumps())
    assert np.allclose(m2.keep_batched(d), k)


def test_group_subsets_change_inputs(trace):
    pytest.importorskip("torch")
    d, _ = D.collect_doc(trace, B, sample=1.0)
    m = M.Model("gru", "reg", dict(hidden=8), groups=("g0", "g2"), seed=0)
    M.EPOCHS["gru"], old = 1, M.EPOCHS["gru"]
    try:
        m.fit(d)
    finally:
        M.EPOCHS["gru"] = old
    assert len(m.prep.cols) == len(F.GROUPS["g0"]) + len(F.GROUPS["g2"])
    m16 = M.Model("mlp", "reg", dict(hidden=8, depth=1), groups=("g0", "g1"), h=16, seed=0)
    assert len(m16.cols) == 7 + 32


def test_tie_aware_rank_targets(trace):
    d, _ = D.collect_doc(trace, B, sample=1.0)
    idx = np.arange(len(d["logd"]))
    strict = M.rank_targets(d, idx)
    tie = M.rank_targets(d, idx, tie=True)
    assert (tie >= strict).all() and tie.sum() > strict.sum()      # superset of the Belady victims
    for i in range(len(d["mom"])):                                   # every target is at least as far as each non-target
        r = d["mid"] == i
        if tie[r].min() == 0:
            assert d["logd"][r][tie[r] == 1].min() > d["logd"][r][tie[r] == 0].max()


def test_explicit_columns_cheap_models(trace):
    pytest.importorskip("torch")
    from analysis_learn import cheap
    d, doc = D.collect_doc(trace, B, sample=1.0)
    cols = [F.COLS.index(c) for c in ("age", "z", "zh62", "ns_+1")]
    for hp, n in ((dict(hidden=1, depth=0), 5), (dict(hidden=32, depth=1), 32 * 4 + 65)):
        m = M.Model("mlp", "cls", hp, seed=0, cols=cols).fit(d)
        assert m.n_params() == n and len(m.prep.cols) == 4
        assert sum(c["misses"] for c in F.replay(doc, B, scorer=m.scorer()).values()) >= sum(kp_misses(trace, "belady"))
        assert np.allclose(M.Model.loads(m.dumps()).keep_batched(d), m.keep_batched(d))
    assert cheap.col_cost("pw") == 35 and cheap.col_cost("top") == 0


def test_policy_table_unchanged(trace):
    before = dict(kp.POLICIES)
    F.replay(F.Doc(trace), B, layers=[0])
    assert kp.POLICIES == before and "learnpol" not in kp.POLICIES

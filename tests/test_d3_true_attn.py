"""evidence-v4 D3: the true-attention selector picks the top-K pages by dense attention mass, records the Quest scores of
all pages, and the default Quest path is unchanged (same ranks and scores as before the change)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from collect import long as cl  # noqa: E402
from test_collect_long import notebook_module, run_backend  # noqa: E402


def drive(be, steps, ps=4, start=29, seed=3, L=2, quest=False):
    pmax = (start + steps) // ps + 1
    if quest:
        be.QUEST = torch.full((steps, L, pmax), float("nan"))
    return run_backend(be, steps, ps=ps, start=start, seed=seed, L=L)


def test_true_attn_selects_top_k_by_dense_attention():
    K, ps, start, steps = 3, 4, 29, 12
    be = cl.QuestPages(ps, K, selector="true-attn", record_attn_all=True)
    be.ATTN_ALL = None
    drive(be, steps, ps=ps, start=start, quest=True)
    ref = cl.QuestPages(ps, K, record_attn_all=True)      # Quest selection, dense attention read-out
    drive(ref, steps, ps=ps, start=start)
    for t in range(steps):
        for l in range(2):
            hp = (start + t) // ps
            mass = be.SCORE[t, l, :hp].float()
            top = set(mass.argsort(descending=True, stable=True)[:K].tolist())
            assert set(be.RANK[t, l].long().tolist()) == top
            # recorded Quest scores = the Quest selector's scores on the same inputs
            assert torch.allclose(be.QUEST[t, l, :hp], ref.SCORE[t, l, :hp].float(), atol=2e-3, rtol=2e-3)


def test_default_path_unchanged():
    nb = notebook_module()
    a, b = nb.QuestPages(4, 3), cl.QuestPages(4, 3)
    drive(a, 15, seed=9)
    drive(b, 15, seed=9)
    assert torch.equal(a.RANK, b.RANK)
    assert torch.equal(a.SCORE.isnan(), b.SCORE.isnan())
    assert torch.equal(torch.nan_to_num(a.SCORE), torch.nan_to_num(b.SCORE))


def test_unknown_selector_still_rejected():
    with pytest.raises(ValueError):
        cl.QuestPages(4, 3, selector="nope")

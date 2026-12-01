"""evidence-v4 G2: the prefetch buffer never changes the cache's decisions (a prefetch hit is admitted like a miss), so
blocking misses + prefetch hits equal the EMA's misses with B - P slots; prefetch accounting is consistent."""
import numpy as np
import pytest

import kvpolicy as kp
from analysis_v4 import g2_prefetch as g2
from test_kvpolicy_v2 import TRACES


@pytest.mark.parametrize("variant", ["score", "ema"])
@pytest.mark.parametrize("B,P,m", [(14, 4, 2), (16, 8, 4), (20, 4, 4)])
def test_cache_part_is_the_ema_with_b_minus_p(variant, B, P, m):
    for R, S in TRACES:
        c = g2.prefetch_layer(R, S.astype(np.float64), B, P, m, 0.5, variant)
        ref = kp.simulate(R, S, B - P, "ema", alpha=0.5)["misses"]
        assert c["blocking"] + c["prefetch_hits"] == ref
        assert c["prefetched"] == c["prefetch_hits"] + c["wasted"] + c["left_in_buffer"]
        assert c["left_in_buffer"] <= P

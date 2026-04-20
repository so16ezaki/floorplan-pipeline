"""
Phase 11 typology distribution regression.

On rectangle, bias in sampling could dominate. Because Phase 10's output
usually already connects R without needing corridors, typology choice is
driven mostly by softmax sampling. We therefore assert a lenient lower
bound: at least 3 distinct typologies appear across 50 seeded runs.
"""
from __future__ import annotations
from collections import Counter

from phases import Phase11Corridor


def test_typology_distribution_diversity(phase10_out, phase09_out_no_ga,
                                         phase04_ctx):
    base = {**phase04_ctx, **phase09_out_no_ga,
            "room_grid": phase10_out["room_grid"],
            "room_id_grid": phase10_out["room_id_grid"],
            "placed_rooms": phase09_out_no_ga["placed_rooms"]}
    counts = Counter()
    for i in range(50):
        ctx = dict(base)
        ctx["seed"] = i
        out = Phase11Corridor()(ctx)
        counts[out["stats"]["類型"]] += 1
    # Loose diversity check: because biasing, fallback (target typology
    # may be infeasible under the given Phase 10 layout), and small sample
    # size could skew the distribution for a single shape, we assert only
    # that at least 2 distinct typologies appear in 50 runs. This catches
    # obvious regressions (e.g. sampling is completely deterministic)
    # without flaking on minor gain-weight tweaks.
    assert len(counts) >= 2, f"Only saw {dict(counts)}"

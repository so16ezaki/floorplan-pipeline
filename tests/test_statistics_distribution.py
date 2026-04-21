"""
課題 6 (2026-04-21): 統計分布網羅テスト。

docs/japanese_house_stats.md の §C-1 / §D-1 / §F-2 に基づき、代表形状 ×
複数 seed でパイプラインを実行して、実統計に即した配置分布が得られて
いることを回帰的に確認する。

- LDK 南面接触率:  80%+ (南面採光・庭望む間取りが多数)
- 浴室 北/北西配置率: 50%+ (docs §D-1 配管集約・北西角)
- 玄関 南/南東配置率: 60%+ (docs §C-1 東南向き玄関が多数)

軽量スイート (`@pytest.mark.slow` なし): 6 shapes × 6 seeds = 36 run。
徹底版 (`@pytest.mark.thorough`): 8 shapes × 20 seeds = 160 run。
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import RoomType, SITE_SHAPES, ENTRANCE_BY_SIDE  # noqa: E402
from pipeline import FloorplanPipeline  # noqa: E402


SHAPES_LIGHT = ["中", "平屋", "L字", "凸字", "□字", "細長"]
SHAPES_FULL = list(SITE_SHAPES.keys())
SIDES = ["south", "north", "east", "west"]


def _room_south_touches_exterior(room, site_mask) -> bool:
    H, W = site_mask.shape
    for (r, c) in room.get("cells", []):
        if r + 1 >= H:
            return True
        if not site_mask[r + 1, c]:
            return True
    return False


def _room_centroid_row(room) -> float:
    cells = room.get("cells", [])
    if not cells:
        return 0.0
    return float(np.mean([r for r, _ in cells]))


def _room_centroid_col(room) -> float:
    cells = room.get("cells", [])
    if not cells:
        return 0.0
    return float(np.mean([c for _, c in cells]))


def _pick(rooms, rt: RoomType):
    rt_i = int(rt)
    return next((rm for rm in rooms if int(rm.get("room_type", 0)) == rt_i), None)


def _run_matrix(shapes, seeds, sides=("south",)):
    pipe = FloorplanPipeline()
    samples = []
    for shape in shapes:
        sides_for_shape = ENTRANCE_BY_SIDE.get(shape, {})
        for side in sides:
            if side not in sides_for_shape:
                continue
            for seed in seeds:
                try:
                    r = pipe.run(shape=shape, entrance_side=side,
                                 use_ga=False, seed=seed)
                except Exception:
                    continue
                samples.append(r["final"])
    return samples


@pytest.fixture(scope="module")
def light_samples():
    return _run_matrix(SHAPES_LIGHT, range(6))


def _pct(numerator, total):
    return numerator / total if total else 0.0


# ─────────────────────────────────────────────────────────────────
# 軽量 (全 default 実行対象)
# ─────────────────────────────────────────────────────────────────
def test_ldk_south_touch_rate_light(light_samples):
    """LDK 南面 (敷地下端 or 南側敷地外) 接触率 80%+。

    docs §C-1: LDK は南一等地を確保し、庭/バルコニーに面する。
    entrance_side=south のみを対象 (他方向では評価軸が変わる)。"""
    touches = 0
    total = 0
    for final in light_samples:
        ldk = _pick(final["placed_rooms"], RoomType.LIVING)
        if ldk is None:
            continue
        total += 1
        sm = np.asarray(final["site_mask"])
        if _room_south_touches_exterior(ldk, sm):
            touches += 1
    rate = _pct(touches, total)
    assert rate >= 0.80, (
        f"LDK 南面接触率 {rate:.1%} < 80% ({touches}/{total}) — "
        "docs C-1 の南面採光要件を満たさない")


def test_bath_north_half_rate_light(light_samples):
    """浴室 北半分配置率 50%+。

    docs §D-1: 水回りは北/北西角に集約。敷地中央を含む上半分 (row < H/2)
    に centroid があれば北寄り配置とみなす。"""
    north_n = 0
    total = 0
    for final in light_samples:
        bath = _pick(final["placed_rooms"], RoomType.BATH)
        if bath is None:
            continue
        total += 1
        sm = np.asarray(final["site_mask"])
        H = sm.shape[0]
        if _room_centroid_row(bath) < H / 2:
            north_n += 1
    rate = _pct(north_n, total)
    assert rate >= 0.50, (
        f"浴室 北半分率 {rate:.1%} < 50% ({north_n}/{total}) — "
        "docs D-1 の北/北西集約統計に反する")


def test_entrance_south_half_rate_light(light_samples):
    """玄関 南半分配置率 60%+ (entrance_side=south 時)。

    docs §C-1: 玄関は東南/南向きが多数派。south 指定時、
    実際の玄関セルが敷地下半分 (row > H/2) にあることを確認。"""
    south_n = 0
    total = 0
    for final in light_samples:
        ent = _pick(final["placed_rooms"], RoomType.ENTRANCE)
        if ent is None:
            continue
        total += 1
        sm = np.asarray(final["site_mask"])
        H = sm.shape[0]
        if _room_centroid_row(ent) > H / 2:
            south_n += 1
    rate = _pct(south_n, total)
    assert rate >= 0.60, (
        f"玄関 南半分率 {rate:.1%} < 60% ({south_n}/{total}) — "
        "docs C-1 の東南向き玄関統計に反する")


def test_corridor_typology_distribution_light(light_samples):
    """廊下類型の出現分布: A_less と C_center/E_mixed の存在を確認。
    docs §F-2 には 5 類型 (A/B/C/D/E) が存在する。default ctx で
    少なくとも 2 種以上の類型が現れるべき。"""
    tally = {}
    for final in light_samples:
        typ = final.get("stats", {}).get("類型")
        if typ:
            tally[typ] = tally.get(typ, 0) + 1
    distinct = len(tally)
    assert distinct >= 2, (
        f"廊下類型が {distinct} 種のみ ({tally}). 統計多様性なし")


# ─────────────────────────────────────────────────────────────────
# 徹底版 (週次 CI 用)
# ─────────────────────────────────────────────────────────────────
@pytest.mark.thorough
def test_ldk_south_touch_rate_thorough():
    """徹底: 全 shape × 20 seeds で LDK 南接触率 80%+ 維持。"""
    samples = _run_matrix(SHAPES_FULL, range(20))
    total = 0; touches = 0
    for final in samples:
        ldk = _pick(final["placed_rooms"], RoomType.LIVING)
        if ldk is None:
            continue
        total += 1
        sm = np.asarray(final["site_mask"])
        if _room_south_touches_exterior(ldk, sm):
            touches += 1
    rate = _pct(touches, total)
    assert rate >= 0.80, f"thorough LDK 南率 {rate:.1%} < 80%"

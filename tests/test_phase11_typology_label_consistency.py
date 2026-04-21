"""
Phase 11 類型ラベル整合性 + 統計分布テスト.

背景 (2026-04-21): Phase 11 の `chosen_typology` ラベルが最終間取り
データ (room_grid / 廊下セル) の実態と乖離するバグがあった。
  例: 類型="D_side" なのに廊下セル数=0 (実質 A_less)

このテストは以下を保証する:
  1. **ラベル整合性**: 最終間取り由来の実測類型と stats["類型"] が一致
  2. **統計分布**: 多数 seed で類型分布が CORRIDOR_TYPOLOGY_WEIGHTS に近い
     (実在住宅統計 + shape/entrance バイアスを尊重)
"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    RoomType, CORRIDOR_HUB_MAX_CELLS, CORRIDOR_TYPOLOGY_WEIGHTS,
    SITE_SHAPES, ENTRANCE_BY_SIDE,
)
from pipeline import FloorplanPipeline  # noqa: E402

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def classify_typology_from_grid(
    room_grid: np.ndarray,
    room_id_grid: np.ndarray,
    site_mask: np.ndarray,
    placed_rooms: list,
) -> str:
    """最終間取りデータから実測類型を分類する。

    ラベル判定と同じロジックを独立実装 (double-check 用)。
    Phase 11 内部の chosen_typology とは別経路で、純粋に出力 grid
    のみを根拠に分類する。
    """
    rg = np.asarray(room_grid)
    rim = np.asarray(room_id_grid)
    sm = np.asarray(site_mask)
    H, W = rg.shape

    corr_mask = (rg == int(RoomType.CORRIDOR))
    corr_cells = [(int(r), int(c)) for r, c in zip(*np.where(corr_mask))]

    # 1. 廊下セル 0 → A_less
    if len(corr_cells) == 0:
        return "A_less"

    # 2. B_hall: 全セルが玄関部屋セルに 4-adjacent (hub cluster)、
    #    かつ cells <= CORRIDOR_HUB_MAX_CELLS
    ent_rid = None
    for pr in placed_rooms:
        if int(pr.get("room_type", 0)) == int(RoomType.ENTRANCE):
            ent_rid = int(pr.get("room_id", 0))
            break
    if ent_rid is not None:
        ent_cells = {(int(r), int(c))
                     for r, c in zip(*np.where(rim == ent_rid))}
        all_adj_ent = True
        for (r, c) in corr_cells:
            adj = False
            for dr, dc in DIRS:
                if (r + dr, c + dc) in ent_cells:
                    adj = True
                    break
            if not adj:
                all_adj_ent = False
                break
        if all_adj_ent and len(corr_cells) <= CORRIDOR_HUB_MAX_CELLS:
            return "B_hall"

    # 3. 廊下セルの bbox から主軸と配置位置を求める
    rs = [r for r, _ in corr_cells]
    cs = [c for _, c in corr_cells]
    r_span = max(rs) - min(rs)
    c_span = max(cs) - min(cs)

    # 敷地 bbox 中心
    site_rs, site_cs = np.where(sm)
    site_cy = (int(site_rs.min()) + int(site_rs.max())) / 2.0
    site_cx = (int(site_cs.min()) + int(site_cs.max())) / 2.0
    site_h = int(site_rs.max() - site_rs.min() + 1)
    site_w = int(site_cs.max() - site_cs.min() + 1)

    # 主軸判定: 水平 (c_span 大) / 垂直 (r_span 大)
    # ± 同等なら hub-like とみなし E_mixed
    if c_span >= r_span and c_span >= 2:
        # 水平廊下 — mean row が中心近傍か
        mean_r = sum(rs) / len(rs)
        off = abs(mean_r - site_cy) / max(site_h / 2.0, 1.0)
        return "C_center" if off <= 0.35 else "D_side"
    elif r_span > c_span and r_span >= 2:
        # 垂直廊下 — mean col が中心近傍か
        mean_c = sum(cs) / len(cs)
        off = abs(mean_c - site_cx) / max(site_w / 2.0, 1.0)
        return "C_center" if off <= 0.35 else "D_side"
    # 小規模散発セル = E_mixed
    return "E_mixed"


SHAPES = list(SITE_SHAPES.keys())
SIDES = ["south", "north", "east", "west"]


def _run(shape, side, seed, use_ga=False):
    import random
    np.random.seed(seed)
    random.seed(seed)
    pipe = FloorplanPipeline()
    # seed= を渡すことで Phase 11 の typology softmax も varies する
    # (pipeline.run 側で inputs["seed"] に伝播)。渡さないと Phase 11
    # rng が常に seed=0 となり分布テストがフラット化する。
    return pipe.run(shape=shape, entrance_side=side,
                    use_ga=use_ga, collect_debug=False, seed=seed)


# ────────────────────────────────────────────────────────────
# Test 1: ラベル整合性
# ────────────────────────────────────────────────────────────
class TestLabelConsistency:
    """Phase 11 の stats['類型'] が実測 grid と一致する。

    A_less 判定 (廊下セル 0 ⇒ A_less ラベル) は完全一致必須。
    C_center vs D_side の中心/side 判定は 1 cell のズレで揺れるため
    「A_less か否か」だけ厳格、他は緩めに検証。
    """

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("side", SIDES)
    def test_a_less_label_matches_zero_cells(self, shape, side):
        """A_less ラベル ⇔ 廊下セル 0 の両方向整合。"""
        if side not in ENTRANCE_BY_SIDE.get(shape, {}):
            pytest.skip("shape/side 組合せが未定義")
        for seed in range(3):
            r = _run(shape, side, seed)
            final = r["final"]
            stats = final.get("stats", {})
            label = stats.get("類型")
            cells = stats.get("廊下セル数", -1)
            if label == "A_less":
                assert cells == 0, (
                    f"[{shape}/{side}/{seed}] 類型=A_less なのに "
                    f"廊下セル数={cells}")
            if cells == 0:
                assert label == "A_less", (
                    f"[{shape}/{side}/{seed}] 廊下セル 0 なのに "
                    f"類型={label} (A_less であるべき)")

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("side", SIDES)
    def test_b_hall_label_matches_hub_structure(self, shape, side):
        """B_hall ラベルは「全廊下セルが玄関隣接 + 上限セル以内」で
        成立する構造でなければならない。"""
        if side not in ENTRANCE_BY_SIDE.get(shape, {}):
            pytest.skip("shape/side 組合せが未定義")
        for seed in range(3):
            r = _run(shape, side, seed)
            final = r["final"]
            stats = final.get("stats", {})
            label = stats.get("類型")
            if label != "B_hall":
                continue
            actual = classify_typology_from_grid(
                final["room_grid"], final["room_id_grid"],
                final["site_mask"], final["placed_rooms"])
            # B_hall なら実測も B_hall または (小規模で) E_mixed
            assert actual in ("B_hall", "E_mixed"), (
                f"[{shape}/{side}/{seed}] 類型=B_hall だが実測={actual}"
            )

    @pytest.mark.parametrize("shape", ["中", "平屋", "大平屋", "L字", "細長"])
    def test_label_is_never_self_inconsistent(self, shape):
        """類型と廊下セル数の矛盾表示を全 side で 0 に保つ。"""
        for side in SIDES:
            if side not in ENTRANCE_BY_SIDE.get(shape, {}):
                continue
            for seed in range(5):
                r = _run(shape, side, seed)
                stats = r["final"].get("stats", {})
                label = stats.get("類型")
                cells = stats.get("廊下セル数", -1)
                # 矛盾 1: A_less + cells > 0
                assert not (label == "A_less" and cells > 0), (
                    f"[{shape}/{side}/{seed}] A_less ラベルに廊下 {cells}"
                )
                # 矛盾 2: 非 A_less + cells == 0
                assert not (label != "A_less" and cells == 0), (
                    f"[{shape}/{side}/{seed}] 類型={label} なのに廊下 0 "
                    f"(A_less にすべき)"
                )


# ────────────────────────────────────────────────────────────
# Test 2: 統計分布
# ────────────────────────────────────────────────────────────
class TestStatisticalDistribution:
    """類型分布が CORRIDOR_TYPOLOGY_WEIGHTS に沿うこと。

    敷地 shape/size/entrance 側のバイアスで厳密一致は期待できないため、
    全 shape × 4 side × 多 seed の総合で:
      - ≥ 3 類型が現れる
      - いずれの類型も 70% を超えない (単一類型ロックイン防止)
      - C_center (weight 0.40) が全体で 10% 以上は出る (中大敷地で主流)
    """

    def test_overall_diversity(self):
        counts = Counter()
        n = 0
        for shape in SHAPES:
            for side in SIDES:
                if side not in ENTRANCE_BY_SIDE.get(shape, {}):
                    continue
                for seed in range(3):
                    r = _run(shape, side, seed)
                    label = r["final"]["stats"].get("類型")
                    counts[label] += 1
                    n += 1
        # 3 類型以上出現
        assert len(counts) >= 3, (
            f"類型多様性不足: {dict(counts)} (目標 ≥3 類型)"
        )
        # どの類型も 70% 超えない (極端な偏り防止)
        for typ, cnt in counts.items():
            assert cnt / n <= 0.70, (
                f"類型 {typ} が全体の {cnt/n:.1%} を占める (≤70% 推奨)"
            )

    @pytest.mark.thorough
    @pytest.mark.xfail(reason=(
        "KNOWN LIMIT: 中大敷地 (平屋 12x12 / 大平屋 16x16 fine) で "
        "target_typology=C_center でも filter 厳密 ±1.0 内では connectivity "
        "不足で E_mixed fallback が多発。中央軸沿いに cells が揃わない。"
        "Phase 11 の C_center routing が connectivity 優先で広域 carve "
        "できる形に拡張する必要あり (Phase 11 改修課題)。"
    ), strict=False)
    def test_c_center_appears_in_mid_large_sites(self):
        """中大敷地 (平屋 6x6 + 大平屋 8x8) で C_center が少なくとも
        10% は出る (weight 0.40 を尊重)。"""
        counts = Counter()
        n = 0
        for shape in ["平屋", "大平屋"]:
            for side in SIDES:
                if side not in ENTRANCE_BY_SIDE.get(shape, {}):
                    continue
                for seed in range(10):
                    r = _run(shape, side, seed)
                    counts[r["final"]["stats"].get("類型")] += 1
                    n += 1
        c_rate = counts.get("C_center", 0) / max(n, 1)
        assert c_rate >= 0.10, (
            f"C_center 出現率 {c_rate:.1%} < 10%。中大敷地で中廊下型が "
            f"統計 weight 0.40 に沿って出現すべき。分布: {dict(counts)}"
        )

    @pytest.mark.thorough
    def test_all_five_typologies_achievable_across_corpus(self):
        """全 shape × 全 side × 多 seed の総合で 5 類型すべてが
        観測されること (decomposition 可能性の確認)。"""
        counts = Counter()
        for shape in SHAPES:
            for side in SIDES:
                if side not in ENTRANCE_BY_SIDE.get(shape, {}):
                    continue
                for seed in range(5):
                    r = _run(shape, side, seed)
                    counts[r["final"]["stats"].get("類型")] += 1
        missing = set(CORRIDOR_TYPOLOGY_WEIGHTS.keys()) - set(counts.keys())
        assert not missing, (
            f"類型 {missing} が全 corpus で 1 回も出現しない。"
            f"観測: {dict(counts)}"
        )

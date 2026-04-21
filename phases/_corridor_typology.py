"""
Phase 11 typology masks — A_less / B_hall / C_center / D_side / E_mixed.

Each function takes the full candidate list (core or core+extension) and
returns a filtered sub-list matching the typology rule.
"""
from __future__ import annotations
from typing import List, Tuple, Set, Dict, Any
import numpy as np

from ._corridor_utils import DIRS, in_bounds


def site_info(site_mask: np.ndarray, entrance: Tuple[int, int]) -> Dict[str, Any]:
    """Precompute axis / side info used by typology filters."""
    H, W = site_mask.shape
    rs, cs = np.where(site_mask)
    if len(rs) == 0:
        return dict(area=0, axis="h", cy=H // 2, cx=W // 2,
                    r_min=0, r_max=H - 1, c_min=0, c_max=W - 1,
                    ent_side="south")
    r_min, r_max = int(rs.min()), int(rs.max())
    c_min, c_max = int(cs.min()), int(cs.max())
    h = r_max - r_min + 1
    w = c_max - c_min + 1
    # major axis = along the LONGER dimension of the site
    axis = "h" if w >= h else "v"   # "h": corridor runs horizontally (row-axis)
    cy = (r_min + r_max) / 2.0
    cx = (c_min + c_max) / 2.0

    er, ec = entrance
    # Which side of site is the entrance on?
    dists = {
        "north": er - r_min,
        "south": r_max - er,
        "west":  ec - c_min,
        "east":  c_max - ec,
    }
    ent_side = min(dists, key=lambda k: dists[k])
    return dict(area=int(site_mask.sum()), axis=axis, cy=cy, cx=cx,
                r_min=r_min, r_max=r_max, c_min=c_min, c_max=c_max,
                ent_side=ent_side, h=h, w=w)


def filter_A_less(candidates: List[Tuple[int, int]], **_) -> List[Tuple[int, int]]:
    return []


def filter_B_hall(candidates: List[Tuple[int, int]],
                  entrance_rid: int,
                  room_id_grid: np.ndarray,
                  cells_by_rid: Dict[int, set],
                  corridor_mask: np.ndarray,
                  **_) -> List[Tuple[int, int]]:
    """
    Allow only cells 4-adjacent to entrance-room cells OR to existing
    corridor cells (hub cluster extension). We additionally prefer hub
    cells (|N|>=3) but keep 2-neighbor cells so the hub can actually form.
    """
    H, W = room_id_grid.shape
    ent_cells = cells_by_rid.get(entrance_rid, set())
    out = []
    for (r, c) in candidates:
        # 4-adjacent to entrance-room cell
        near_ent = False
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if (nr, nc) in ent_cells:
                near_ent = True
                break
            if in_bounds(nr, nc, H, W) and corridor_mask[nr, nc]:
                near_ent = True
                break
        if near_ent:
            out.append((r, c))
    return out


def filter_C_center(candidates: List[Tuple[int, int]],
                    info: Dict[str, Any], **_) -> List[Tuple[int, int]]:
    """Cells within ±1 of site central axis."""
    if info["axis"] == "h":
        # horizontal corridor along the row-center
        center = info["cy"]
        return [(r, c) for (r, c) in candidates if abs(r - center) <= 1.0]
    else:
        center = info["cx"]
        return [(r, c) for (r, c) in candidates if abs(c - center) <= 1.0]


def filter_D_side(candidates: List[Tuple[int, int]],
                  info: Dict[str, Any],
                  entrance: Tuple[int, int], **_) -> List[Tuple[int, int]]:
    """
    Single interior line one cell inward from one side.
    Pick side opposite to entrance, clipped to the site bbox.
    """
    ent_side = info["ent_side"]
    opposite = {"south": "north", "north": "south",
                "east": "west", "west": "east"}[ent_side]
    if opposite == "north":
        target_r = info["r_min"] + 1
        return [(r, c) for (r, c) in candidates if r == target_r]
    if opposite == "south":
        target_r = info["r_max"] - 1
        return [(r, c) for (r, c) in candidates if r == target_r]
    if opposite == "west":
        target_c = info["c_min"] + 1
        return [(r, c) for (r, c) in candidates if c == target_c]
    if opposite == "east":
        target_c = info["c_max"] - 1
        return [(r, c) for (r, c) in candidates if c == target_c]
    return candidates


def filter_E_mixed(candidates: List[Tuple[int, int]], **_) -> List[Tuple[int, int]]:
    return list(candidates)


FILTERS = {
    "A_less":   filter_A_less,
    "B_hall":   filter_B_hall,
    "C_center": filter_C_center,
    "D_side":   filter_D_side,
    "E_mixed":  filter_E_mixed,
}


def apply_typology_filter(typology: str,
                          candidates: List[Tuple[int, int]],
                          **ctx) -> List[Tuple[int, int]]:
    fn = FILTERS[typology]
    return fn(candidates=candidates, **ctx)


def bias_typology_weights(base_weights: Dict[str, float],
                          info: Dict[str, Any],
                          n_rooms: int,
                          user_preference: Dict[str, float] | None = None,
                          preference_clamp: float = 2.0) -> Dict[str, float]:
    """類型選択のメカニズム駆動補正 + 施工主好み。

    各類型の選択メカニズム (docs §F-2 歴史的系譜 + 物理条件) を基に base_weights を
    乗数補正し、最後に施工主好み (user_preference) を logit 空間で加算する。

    メカニズム (増やす要因):
      A_less : 小面積 (≤25 細セル ≒ 30㎡) / 少部屋 (≤4) / 全室隣接可能
      B_hall : 中小面積 (25-60 cells ≒ 30-75㎡) / 南玄関 / ホール候補十分
      C_center: 中大面積 (>=50) / 多部屋 (≥6) / AR≈1 (正方形) / 南北軸
      D_side : 細長 AR≥1.6 / 東西軸 / 片側採光
      E_mixed: 大面積 (≥100) / 非矩形 / fallback の最後の砦

    user_preference: {typology: bonus}  ±preference_clamp で clamp、
    logit 空間で加算 (= 乗算的 exp(bonus) 相当)。None/空 = 効果なし。
    """
    import math
    w = dict(base_weights)

    area = info["area"]
    h = info.get("h", 1)
    wdim = info.get("w", 1)
    ar = max(h, wdim) / max(1, min(h, wdim))
    ent_side = info.get("ent_side", "south")
    axis_v = info["axis"] == "v"   # 縦長: row 方向が長い

    # 閾値は Phase 11 が受け取る細グリッド (SCALE^2 倍) セル数基準。
    # 粗 16 = 細 64 = ~53㎡, 粗 36 = 細 144 = 119㎡ 等。
    # area <= 80 : 50㎡級以下 (小敷地 / 小さな 1LDK 住宅)
    # area <= 200: 50-125㎡ 中規模住宅
    # area >= 200: 大邸宅
    SMALL_AREA = 80
    MID_AREA = 200
    LARGE_AREA = 400

    # ── A_less: 小敷地 + 少部屋 で大幅 boost
    # docs §F-2: 極小ワンルーム相当で廊下不要
    if area <= SMALL_AREA * 0.6:  # ≒ 30㎡ 極小
        w["A_less"] *= 2.0
    if n_rooms <= 4:
        w["A_less"] *= 1.4

    # ── B_hall: 小中敷地 + 南玄関 = 玄関ホール型が統計主流
    # docs §F-2: 50㎡級は 1LDK + 玄関ホール のコンパクト住宅主流
    if area <= SMALL_AREA:  # ≒ 50㎡ 以下 (rectangle 4x4 等)
        w["B_hall"] *= 2.0
    elif area <= MID_AREA:
        w["B_hall"] *= 1.8
    if ent_side == "south":
        w["B_hall"] *= 1.2

    # ── C_center: 中大敷地 + 多部屋 + 正方形 + 南北軸
    # docs §F-2: 中廊下型は「多室・南北軸・2階建て」と関連、小敷地では稀
    if area <= SMALL_AREA:  # 小敷地で中廊下型は非主流
        w["C_center"] *= 0.4
    if area >= MID_AREA and n_rooms >= 5:
        w["C_center"] *= 1.4
    if 0.8 <= 1.0/max(ar, 1e-9) <= 1.0 and ar <= 1.3:
        w["C_center"] *= 1.2
    if axis_v:
        w["C_center"] *= 1.1

    # ── D_side: 細長 AR / 東西軸
    if ar >= 1.6:
        w["D_side"] *= 1.6
        w["C_center"] *= 1.1
    if not axis_v and ar >= 1.3:
        w["D_side"] *= 1.2

    # ── E_mixed: 大面積の非矩形フォールバック
    if area >= LARGE_AREA:
        w["E_mixed"] *= 1.3

    # ── 多部屋 は C_center を追加加点 (既存踏襲)
    if n_rooms >= 6:
        w["C_center"] *= 1.2

    # ── 施工主好み: ±preference_clamp で clamp し logit 加算 ──
    if user_preference:
        for typ, bonus in user_preference.items():
            if typ not in w:
                continue
            clamped = max(-preference_clamp, min(preference_clamp, float(bonus)))
            # logit 空間で加算 = 重みに exp(bonus) 乗算
            w[typ] *= math.exp(clamped)
    return w

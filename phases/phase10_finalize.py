"""
Phase 10: 最終フロアプラン

room_id_grid → 部屋リスト生成 → 実座標変換。
セルサイズ 0.91m で実座標変換し、各部屋の重心 (cy, cx) を計算する。
"""
from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
from .base import BasePhase
from config import RoomType, ROOM_COLOR, ROOM_NAME, CELL_SIZE_M


class Phase10Finalize(BasePhase):
    phase_num = 10
    name = "最終フロアプラン"

    def execute(self, inputs: dict) -> dict:
        room_grid:    np.ndarray = inputs["room_grid"]
        room_id_grid: np.ndarray = inputs.get("room_id_grid", np.zeros_like(room_grid, dtype=np.int16))
        placed_rooms: list       = inputs.get("placed_rooms", [])
        zone_grid:    np.ndarray = inputs["zone_grid"]
        site_mask:    np.ndarray = inputs["site_mask"]
        entrance:     tuple      = inputs["entrance"]
        fine_h:       int        = inputs["fine_h"]
        fine_w:       int        = inputs["fine_w"]
        cell_size_m:  float      = inputs.get("cell_size_m", CELL_SIZE_M)
        final_scores: dict       = inputs.get("after_scores", inputs.get("scores", {}))

        H, W = fine_h, fine_w

        # ── 部屋リスト生成 ────────────────────────────────────────
        room_list: List[Dict[str, Any]] = []

        # placed_rooms からサマリー生成
        placed_by_id = {r["room_id"]: r for r in placed_rooms}

        # room_grid から全部屋タイプのセル集計
        type_cells: Dict[int, List] = {}
        for r in range(H):
            for c in range(W):
                v = int(room_grid[r, c])
                if v == 0:
                    continue
                if v not in type_cells:
                    type_cells[v] = []
                type_cells[v].append((r, c))

        for rid, (rtype, cells) in enumerate(type_cells.items(), start=1):
            cy = sum(r for r, c in cells) / len(cells)
            cx = sum(c for r, c in cells) / len(cells)
            area_m2 = round(len(cells) * (cell_size_m ** 2), 1)
            room_list.append(dict(
                id       = rid,
                type     = rtype,
                name     = ROOM_NAME.get(rtype, str(rtype)),
                area_m2  = area_m2,
                cells    = len(cells),
                cy       = round(cy, 1),
                cx       = round(cx, 1),
                color    = ROOM_COLOR.get(rtype, "#888"),
            ))

        total_area = round(sum(r["area_m2"] for r in room_list), 1)
        final_total = final_scores.get("total", 0.0)

        stats = {
            "総部屋数":     len(room_list),
            "総建築面積":   f"{total_area}㎡",
            "グリッド解像度": f"{fine_h}×{fine_w}",
        }

        return dict(
            room_grid    = room_grid,
            room_id_grid = room_id_grid,
            zone_grid    = zone_grid,
            site_mask    = site_mask,
            room_list    = room_list,
            entrance     = entrance,
            fine_h       = fine_h,
            fine_w       = fine_w,
            cell_size_m  = cell_size_m,
            final_scores = final_scores,
            final_total  = round(final_total, 4),
            stats        = stats,
        )

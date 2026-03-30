"""
Phase 9: 局所修復

GA で残った小さな違反を局所修正する。
  - 孤立ゾーンセル → TRANSITION 再割当
  - 孤立部屋セル → 廊下延伸
"""
from __future__ import annotations
from collections import deque
from typing import List, Dict, Any
import numpy as np
from .base import BasePhase
from config import Zone, RoomType, ISOLATION_THRESHOLD, CELL_SIZE_M
from .phase07_evaluate import Phase07Evaluate
from config import COVERAGE_LIMIT, RESIDENTIAL_TYPES


class Phase09Repair(BasePhase):
    phase_num = 9
    name = "局所修復"

    def execute(self, inputs: dict) -> dict:
        room_grid:     np.ndarray = inputs["best_room_grid"] if "best_room_grid" in inputs else inputs["room_grid"]
        room_id_grid:  np.ndarray = inputs.get("best_room_id_grid", inputs.get("room_id_grid"))
        placed_rooms:  list       = inputs.get("best_placed_rooms", inputs.get("placed_rooms", []))
        zone_grid:     np.ndarray = inputs["zone_grid"]
        site_mask:     np.ndarray = inputs["site_mask"]
        window_mask:   np.ndarray = inputs["window_mask"]
        entrance:      tuple      = inputs["entrance"]
        fine_h:        int        = inputs["fine_h"]
        fine_w:        int        = inputs["fine_w"]
        cell_size_m:   float      = inputs.get("cell_size_m", CELL_SIZE_M)
        before_scores: dict       = inputs.get("best_scores", inputs.get("before_scores", {}))
        threshold:     int        = inputs.get("isolation_threshold", ISOLATION_THRESHOLD)

        room_grid = room_grid.copy()
        if room_id_grid is not None:
            room_id_grid = room_id_grid.copy()

        repairs: List[Dict[str, Any]] = []
        H, W = fine_h, fine_w

        # ── 孤立ゾーンセル修復 ───────────────────────────────────
        for r in range(H):
            for c in range(W):
                if not site_mask[r, c]:
                    continue
                if room_grid[r, c] == 0:
                    continue
                # 同じ room_type の連結コンポーネントが threshold 以下なら修復
                comp = self._flood_component(room_grid, r, c, room_grid[r, c], H, W)
                if len(comp) <= threshold:
                    old_val = int(room_grid[r, c])
                    for cr, cc in comp:
                        room_grid[cr, cc] = int(RoomType.CORRIDOR)
                        repairs.append(dict(cell=(cr, cc), old_val=old_val,
                                            new_val=int(RoomType.CORRIDOR), reason="孤立セル"))

        # ── 再評価 ───────────────────────────────────────────────
        evaluator = Phase07Evaluate()
        p7_out = evaluator.execute(dict(
            room_grid=room_grid, site_mask=site_mask,
            window_mask=window_mask,
            south_map=np.zeros((H, W)),
            fine_h=fine_h, fine_w=fine_w,
            coverage_limit=COVERAGE_LIMIT,
            residential_types=[int(t) for t in RESIDENTIAL_TYPES],
        ))
        after_scores = p7_out["scores"]

        stats = {
            "修復箇所数": len(repairs),
            "修復前スコア": before_scores.get("total", 0),
            "修復後スコア": after_scores.get("total", 0),
        }

        return dict(
            room_grid    = room_grid,
            room_id_grid = room_id_grid,
            placed_rooms = placed_rooms,
            repairs      = repairs,
            before_scores = before_scores,
            after_scores  = after_scores,
            zone_grid    = zone_grid,
            site_mask    = site_mask,
            window_mask  = window_mask,
            entrance     = entrance,
            fine_h       = fine_h,
            fine_w       = fine_w,
            cell_size_m  = cell_size_m,
            stats        = stats,
        )

    @staticmethod
    def _flood_component(grid, r, c, val, H, W):
        comp = []
        visited = set()
        q = deque([(r, c)])
        visited.add((r, c))
        while q:
            cr, cc = q.popleft()
            comp.append((cr, cc))
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = cr+dr, cc+dc
                if (nr, nc) in visited:
                    continue
                if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == val:
                    visited.add((nr, nc))
                    q.append((nr, nc))
        return comp

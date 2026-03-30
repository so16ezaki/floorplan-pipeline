"""
Phase 5: 部屋配置（細グリッド 24×24）

面積の大きい部屋から順に BFS グロウアルゴリズムで配置する。
- ゾーン内の未割当セルのみを候補とする
- アスペクト比 1:4 以内を保証
- シード選定は方位スコアを考慮

BFS グロウアルゴリズム:
  1. シードセル選定 (ゾーン + 方位スコア上位)
  2. シードから BFS で隣接セルへ拡張
  3. アスペクト比制約を満たす限り拡大
  4. 目標セル数に達したら停止
"""
from __future__ import annotations
from collections import deque
from typing import List, Tuple, Dict, Any
import numpy as np
from .base import BasePhase
from config import (
    Zone, RoomType, ROOM_COLOR, ROOM_NAME,
    DEFAULT_ROOM_PROGRAM, ASPECT_RATIO_LIMIT, CELL_SIZE_M,
)


class Phase05RoomPlacement(BasePhase):
    phase_num = 5
    name = "部屋配置"

    def execute(self, inputs: dict) -> dict:
        zone_grid:   np.ndarray = inputs["zone_grid"]
        site_mask:   np.ndarray = inputs["site_mask"]
        window_mask: np.ndarray = inputs["window_mask"]
        entrance:    tuple      = inputs["entrance"]
        fine_h:      int        = inputs["fine_h"]
        fine_w:      int        = inputs["fine_w"]
        cell_size_m: float      = inputs.get("cell_size_m", CELL_SIZE_M)
        room_program             = inputs.get("room_program", DEFAULT_ROOM_PROGRAM)
        aspect_limit: float     = inputs.get("aspect_ratio_limit", ASPECT_RATIO_LIMIT)

        # upscaled スコアマップ (任意)
        south_map = inputs.get("south_map", np.zeros((fine_h, fine_w)))
        dist_map  = inputs.get("dist_map",  np.zeros((fine_h, fine_w)))

        H, W = fine_h, fine_w
        room_grid    = np.zeros((H, W), dtype=np.int8)
        room_id_grid = np.zeros((H, W), dtype=np.int16)
        placed_rooms: List[Dict[str, Any]] = []

        # 面積降順でソート
        sorted_prog = sorted(room_program, key=lambda x: x[2], reverse=True)

        for room_idx, prog in enumerate(sorted_prog):
            rtype, min_cells, max_cells, zone = prog[:4]
            room_id = room_idx + 1

            # ── シード選定 ───────────────────────────────────────
            seed = self._pick_seed(
                zone_grid, room_grid, site_mask, window_mask,
                south_map, dist_map, zone, H, W
            )
            if seed is None:
                continue  # 配置不可

            # ── BFS グロウ ───────────────────────────────────────
            cells = self._bfs_grow(
                seed, zone_grid, room_grid, site_mask,
                zone, min_cells, max_cells, aspect_limit, H, W
            )
            if len(cells) < min_cells:
                continue  # 最小セル数未達

            # ── 書き込み ─────────────────────────────────────────
            for r, c in cells:
                room_grid[r, c]    = int(rtype)
                room_id_grid[r, c] = room_id

            area_m2 = round(len(cells) * (cell_size_m ** 2), 1)
            placed_rooms.append(dict(
                room_id    = room_id,
                room_type  = int(rtype),
                room_name  = ROOM_NAME.get(rtype, str(rtype)),
                room_color = ROOM_COLOR.get(rtype, "#888"),
                cells      = cells,
                area_m2    = area_m2,
                seed       = seed,
                zone       = int(zone),
            ))

        stats = {
            "配置部屋数": len(placed_rooms),
            "アルゴリズム": "BFSグロウ",
            "配置順": "面積降順",
        }

        return dict(
            room_grid    = room_grid,
            room_id_grid = room_id_grid,
            placed_rooms = placed_rooms,
            zone_grid    = zone_grid,
            site_mask    = site_mask,
            window_mask  = window_mask,
            entrance     = entrance,
            fine_h       = fine_h,
            fine_w       = fine_w,
            cell_size_m  = cell_size_m,
            stats        = stats,
        )

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _pick_seed(
        zone_grid, room_grid, site_mask, window_mask,
        south_map, dist_map, target_zone, H, W,
    ):
        """方位スコア上位の未割当かつゾーン一致セルをシードとして選ぶ。"""
        best_score = -1e9
        best = None
        for r in range(H):
            for c in range(W):
                if zone_grid[r, c] != target_zone:
                    continue
                if room_grid[r, c] != 0:
                    continue
                if not site_mask[r, c]:
                    continue
                score = south_map[r, c] * 0.5 + dist_map[r, c] * 0.5
                if score > best_score:
                    best_score = score
                    best = (r, c)
        return best

    @staticmethod
    def _bfs_grow(
        seed, zone_grid, room_grid, site_mask,
        target_zone, min_cells, max_cells, aspect_limit, H, W,
    ) -> List[Tuple[int, int]]:
        """
        シードから BFS でセルを拡張していく。
        アスペクト比制約を超えたら停止。
        """
        cells = [seed]
        visited = {seed}
        q = deque([seed])

        while q and len(cells) < max_cells:
            r, c = q.popleft()
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if (nr, nc) in visited:
                    continue
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if not site_mask[nr, nc]:
                    continue
                if zone_grid[nr, nc] != target_zone:
                    continue
                if room_grid[nr, nc] != 0:
                    continue

                # アスペクト比チェック
                test = cells + [(nr, nc)]
                rows = [x[0] for x in test]
                cols = [x[1] for x in test]
                h = max(rows) - min(rows) + 1
                w = max(cols) - min(cols) + 1
                ratio = max(h, w) / max(min(h, w), 1)
                if ratio > aspect_limit:
                    continue

                visited.add((nr, nc))
                cells.append((nr, nc))
                q.append((nr, nc))

                if len(cells) >= max_cells:
                    break

        return cells

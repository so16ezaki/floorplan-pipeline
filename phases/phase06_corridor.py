"""
Phase 6: 廊下自動生成

TRANSITION ゾーン上の BFS 最短経路で廊下を生成する。
各部屋重心からスター型接続 (最初の部屋をハブに全接続)。
"""
from __future__ import annotations
from collections import deque
from typing import List, Tuple, Dict, Any
import numpy as np
from .base import BasePhase
from config import Zone, RoomType, ROOM_COLOR, CELL_SIZE_M


class Phase06Corridor(BasePhase):
    phase_num = 6
    name = "廊下自動生成"

    def execute(self, inputs: dict) -> dict:
        room_grid:    np.ndarray = inputs["room_grid"].copy()
        room_id_grid: np.ndarray = inputs["room_id_grid"].copy()
        placed_rooms: list       = inputs["placed_rooms"]
        zone_grid:    np.ndarray = inputs["zone_grid"]
        site_mask:    np.ndarray = inputs["site_mask"]
        entrance:     tuple      = inputs["entrance"]
        fine_h:       int        = inputs["fine_h"]
        fine_w:       int        = inputs["fine_w"]
        cell_size_m:  float      = inputs.get("cell_size_m", CELL_SIZE_M)

        H, W = fine_h, fine_w
        transition_mask = (zone_grid == Zone.TRANSITION) & site_mask

        corridor_cells: List[Tuple[int, int]] = []

        if len(placed_rooms) < 2:
            # 部屋が 1 つ以下なら廊下不要
            pass
        else:
            # 各部屋の重心を計算
            centroids = []
            for room in placed_rooms:
                cells = room["cells"]
                if not cells:
                    continue
                cr = sum(r for r, c in cells) / len(cells)
                cc = sum(c for r, c in cells) / len(cells)
                centroids.append((cr, cc))

            # スター型: hub = 最初の部屋重心
            hub_r, hub_c = centroids[0]
            hub_node = (round(hub_r), round(hub_c))

            for idx in range(1, len(centroids)):
                tr, tc = centroids[idx]
                target = (round(tr), round(tc))
                path = self._bfs_path(
                    hub_node, target, transition_mask, room_grid, H, W
                )
                for cell in path:
                    if room_grid[cell[0], cell[1]] == 0:
                        corridor_cells.append(cell)
                        room_grid[cell[0], cell[1]] = int(RoomType.CORRIDOR)

        area_m2 = round(len(corridor_cells) * (cell_size_m ** 2), 1)
        stats = {
            "廊下セル数": len(corridor_cells),
            "廊下面積": f"{area_m2}㎡",
            "接続アルゴリズム": "BFSスター型",
        }

        return dict(
            room_grid      = room_grid,
            room_id_grid   = room_id_grid,
            placed_rooms   = placed_rooms,
            corridor_cells = corridor_cells,
            zone_grid      = zone_grid,
            site_mask      = site_mask,
            entrance       = entrance,
            fine_h         = fine_h,
            fine_w         = fine_w,
            cell_size_m    = cell_size_m,
            stats          = stats,
        )

    @staticmethod
    def _bfs_path(
        start: Tuple[int,int], goal: Tuple[int,int],
        transition_mask: np.ndarray,
        room_grid: np.ndarray,
        H: int, W: int
    ) -> List[Tuple[int,int]]:
        """TRANSITION ゾーン上で BFS 最短経路を探す。"""
        if start == goal:
            return []

        prev = {start: None}
        q = deque([start])

        while q:
            cur = q.popleft()
            if cur == goal:
                # reconstruct
                path = []
                node = goal
                while node != start:
                    path.append(node)
                    node = prev[node]
                return path[::-1]

            r, c = cur
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if (nr, nc) in prev:
                    continue
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                # 通行可能: TRANSITION または未割当セル
                if not transition_mask[nr, nc] and room_grid[nr, nc] != 0:
                    continue
                prev[(nr, nc)] = cur
                q.append((nr, nc))

        return []  # 経路なし

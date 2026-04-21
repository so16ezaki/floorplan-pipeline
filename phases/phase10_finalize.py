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
from collections import deque


class Phase10Finalize(BasePhase):
    phase_num = 10
    name = "最終フロアプラン"

    def execute(self, inputs: dict) -> dict:
        room_grid:    np.ndarray = inputs["room_grid"].copy()
        room_id_grid: np.ndarray = inputs.get("room_id_grid",
                                              np.zeros_like(room_grid, dtype=np.int16)).copy()
        placed_rooms: list       = list(inputs.get("placed_rooms", []))
        zone_grid:    np.ndarray = inputs["zone_grid"]
        site_mask:    np.ndarray = inputs["site_mask"]
        entrance:     tuple      = inputs["entrance"]
        fine_h:       int        = inputs["fine_h"]
        fine_w:       int        = inputs["fine_w"]
        cell_size_m:  float      = inputs.get("cell_size_m", CELL_SIZE_M)
        final_scores: dict       = inputs.get("after_scores", inputs.get("scores", {}))

        H, W = fine_h, fine_w
        storage_id_counter = max((r.get("room_id", 0)
                                  for r in placed_rooms), default=0) + 1001

        # ── 後処理: 未割当セルを STORAGE に変換 (通常は発生しない) ─
        unassigned_mask = (room_grid == 0) & site_mask
        if unassigned_mask.any():
            seen = np.zeros_like(unassigned_mask)
            for r in range(H):
                for c in range(W):
                    if not unassigned_mask[r, c] or seen[r, c]:
                        continue
                    comp = []
                    q = deque([(r, c)])
                    seen[r, c] = True
                    while q:
                        cr, cc = q.popleft()
                        comp.append((cr, cc))
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = cr + dr, cc + dc
                            if (0 <= nr < H and 0 <= nc < W
                                    and unassigned_mask[nr, nc]
                                    and not seen[nr, nc]):
                                seen[nr, nc] = True
                                q.append((nr, nc))
                    sid = storage_id_counter
                    storage_id_counter += 1
                    for cr, cc in comp:
                        room_grid[cr, cc] = int(RoomType.STORAGE)
                        room_id_grid[cr, cc] = sid
                    placed_rooms.append(dict(
                        room_id    = sid,
                        room_type  = int(RoomType.STORAGE),
                        room_name  = ROOM_NAME[RoomType.STORAGE],
                        room_color = ROOM_COLOR[RoomType.STORAGE],
                        cells      = comp,
                        area_m2    = round(len(comp) * (cell_size_m ** 2), 1),
                        seed       = comp[0],
                        zone       = int(zone_grid[comp[0][0], comp[0][1]]),
                    ))

        # ── 部屋リスト生成 (room_id_grid ベース) ─────────────────
        # 各 room_id = 個別の部屋インスタンス。同じ room_type が複数あっても
        # (例: 寝室 A/B/C) 独立エントリとして列挙する。
        room_list: List[Dict[str, Any]] = []
        cells_by_rid: Dict[int, List] = {}
        for r in range(H):
            for c in range(W):
                rid = int(room_id_grid[r, c])
                if rid <= 0:
                    continue
                cells_by_rid.setdefault(rid, []).append((r, c))

        # placed_rooms の順序を保ったまま列挙、未登録 rid (STORAGE 等) は末尾
        placed_ids = [r.get("room_id") for r in placed_rooms]
        placed_by_id = {r["room_id"]: r for r in placed_rooms}
        # 同一部屋タイプに連番 (寝室 1/2/3) を付ける
        type_counters: Dict[int, int] = {}
        ordered_ids = [rid for rid in placed_ids if rid in cells_by_rid]
        ordered_ids += [rid for rid in cells_by_rid if rid not in placed_by_id]

        for rid in ordered_ids:
            cells = cells_by_rid.get(rid, [])
            if not cells:
                continue
            rtype = int(room_grid[cells[0][0], cells[0][1]])
            cy = sum(r for r, _ in cells) / len(cells)
            cx = sum(c for _, c in cells) / len(cells)
            area_m2 = round(len(cells) * (cell_size_m ** 2), 1)
            base_name = ROOM_NAME.get(rtype, str(rtype))
            # 複数ある部屋タイプには連番を付与
            idx = type_counters.get(rtype, 0) + 1
            type_counters[rtype] = idx
            total_of_type = sum(1 for cs in cells_by_rid.values()
                                if cs and int(room_grid[cs[0][0], cs[0][1]]) == rtype)
            display_name = f"{base_name} {idx}" if total_of_type > 1 else base_name
            room_list.append(dict(
                id       = rid,
                type     = rtype,
                name     = display_name,
                area_m2  = area_m2,
                cells    = len(cells),
                cy       = round(cy, 1),
                cx       = round(cx, 1),
                color    = ROOM_COLOR.get(rtype, "#888"),
            ))

        # ── STORAGE 追加後に再評価 (final_scores を更新) ─────────
        if unassigned_mask.any():
            from .phase07_evaluate import Phase07Evaluate
            from config import COVERAGE_LIMIT, RESIDENTIAL_TYPES
            p7_out = Phase07Evaluate().execute(dict(
                room_grid=room_grid, room_id_grid=room_id_grid,
                placed_rooms=placed_rooms, zone_grid=zone_grid,
                wet_mask=inputs.get("wet_mask"),
                site_mask=site_mask,
                window_mask=inputs.get("window_mask",
                                       np.zeros((H, W), dtype=bool)),
                south_map=inputs.get("south_map", np.zeros((H, W))),
                dir_maps=inputs.get("dir_maps"),
                fine_h=fine_h, fine_w=fine_w,
                coverage_limit=COVERAGE_LIMIT,
                residential_types=[int(t) for t in RESIDENTIAL_TYPES],
            ))
            final_scores = p7_out["scores"]

        total_area = round(sum(r["area_m2"] for r in room_list), 1)
        final_total = final_scores.get("total", 0.0)

        stats = {
            "総部屋数":     len(room_list),
            "総建築面積":   f"{total_area}㎡",
            "グリッド解像度": f"{fine_h}×{fine_w}",
        }

        return dict(
            grid_type    = "final_plan",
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

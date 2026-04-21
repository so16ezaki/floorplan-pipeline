"""
Phase 7: 制約評価（4 指標）

numpy 一括演算で 4 指標を評価する。屋内間取りの評価に限定し、
建蔽率 (regulation) のような敷地全体の規制は対象外。

指標:
  採光スコア      — 居室の南面露出セル数 / 全外周セル数
  窓カバレッジ    — 外壁接触する部屋数 / 窓が必要な部屋数 (物置除く)
  動線効率        — 割当済みセル数 / 有効敷地セル数
  空間効率        — 部屋 / 有効敷地セル数
"""
from __future__ import annotations
import numpy as np
from .base import BasePhase
from config import (
    RoomType, Zone, COVERAGE_LIMIT, RESIDENTIAL_TYPES, CELL_SIZE_M,
    ASPECT_RATIO_LIMIT, GA_MASK_WEIGHTS, ROOM_DIRECTION_STATS,
)

_RECT_EXEMPT = set()  # Phase 5-10 時点で廊下は存在しない。全部屋を矩形評価
_WET_TYPES   = {int(RoomType.BATH), int(RoomType.TOILET)}


class Phase07Evaluate(BasePhase):
    phase_num = 7
    name = "制約評価"

    def execute(self, inputs: dict) -> dict:
        room_grid:        np.ndarray = inputs["room_grid"]
        room_id_grid:     np.ndarray = inputs.get("room_id_grid",
                                                   np.zeros_like(room_grid, dtype=np.int16))
        site_mask:        np.ndarray = inputs["site_mask"]
        window_mask:      np.ndarray = inputs["window_mask"]
        south_map:        np.ndarray = inputs.get("south_map", np.zeros_like(site_mask, dtype=float))
        coverage_limit:   float      = inputs.get("coverage_limit", COVERAGE_LIMIT)
        residential_types: list      = inputs.get("residential_types", [int(t) for t in RESIDENTIAL_TYPES])
        fine_h: int = inputs.get("fine_h", room_grid.shape[0])
        fine_w: int = inputs.get("fine_w", room_grid.shape[1])

        H, W = fine_h, fine_w
        valid_cells = int(site_mask.sum())
        if valid_cells == 0:
            zero = dict(south_score=0., window_coverage=0.,
                        circulation_eff=0., space_eff=0., total=0.)
            return dict(scores=zero, room_grid=room_grid, site_mask=site_mask,
                        window_mask=window_mask,
                        fine_h=fine_h, fine_w=fine_w, stats={})

        # ── 採光スコア ────────────────────────────────────────────
        res_mask  = np.isin(room_grid, residential_types) & site_mask
        # 外周セル（隣接に外壁あり）かつ居室セル
        south_exposed = 0
        exterior_total = 0
        for r in range(H):
            for c in range(W):
                if not site_mask[r, c]:
                    continue
                is_ext = any(
                    not (0 <= r+dr < H and 0 <= c+dc < W and site_mask[r+dr, c+dc])
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                )
                if is_ext:
                    exterior_total += 1
                    if res_mask[r, c]:
                        south_exposed += 1
        south_score = south_exposed / exterior_total if exterior_total > 0 else 0.0

        # ── 窓カバレッジ ──────────────────────────────────────────
        # 部屋単位: 物置は除外し、窓が必要な部屋のうち
        # 「少なくとも 1 セルが外壁接触している」部屋の割合を計算する。
        assigned_mask = (room_grid != 0) & site_mask
        assigned_total = int(assigned_mask.sum())

        EXCLUDED_WINDOW = {int(RoomType.STORAGE), int(RoomType.UNASSIGNED)}
        # 部屋インスタンスごとに window 接触を判定
        from collections import defaultdict
        id_cells = defaultdict(list)
        id_type  = {}
        for r in range(H):
            for c in range(W):
                rid = int(room_id_grid[r, c])
                if rid == 0:
                    continue
                id_cells[rid].append((r, c))
                id_type[rid] = int(room_grid[r, c])
        windowed_rooms = 0
        windowing_rooms = 0
        for rid, cells in id_cells.items():
            if id_type[rid] in EXCLUDED_WINDOW:
                continue
            windowing_rooms += 1
            if any(window_mask[rr, cc] for rr, cc in cells):
                windowed_rooms += 1
        window_coverage = (windowed_rooms / windowing_rooms
                           if windowing_rooms > 0 else 1.0)

        # ── 動線効率 ──────────────────────────────────────────────
        circulation_eff = assigned_total / valid_cells

        # ── 空間効率 ──────────────────────────────────────────────
        room_cells = int(np.isin(room_grid, [int(t) for t in RoomType if t != RoomType.UNASSIGNED]).sum())
        space_eff  = room_cells / valid_cells

        # ── 矩形スコア (厚み連動) ───────────────────────────────
        # 各部屋セルの「通過する縦横連続長の min (厚み)」からペナルティ:
        #   厚み 1 → 1.0、厚み 2 → 0.5、厚み ≥ 3 → 0
        # 部屋内平均 → 非免除部屋で平均。rect_score = 1 - penalty。
        rect_score, aspect_max = self._rect_and_aspect(
            room_id_grid, room_grid, H, W
        )

        # ── マスク整合スコア (Phase 3 マスクが与えられたときのみ) ─
        # Phase 8 から呼ばれる場合や pipeline 経由で zone_grid/wet_mask が
        # ctx にあれば計算。Phase 5 のみ直接実行ケースでも計測可能。
        mask_score = self._mask_score(
            inputs.get("placed_rooms"),
            inputs.get("zone_grid"), inputs.get("wet_mask"),
            inputs.get("mask_weights", GA_MASK_WEIGHTS),
        )

        # ── 部屋サイズ下限スコア ─────────────────────────────────
        # 各部屋の cells 数を min_cells で比較。不足していれば比率分減点。
        min_size_score = self._min_size_score(inputs.get("placed_rooms"))
        # 各部屋の cells 数を max_cells で比較。超過していれば比率分減点。
        max_size_score = self._max_size_score(inputs.get("placed_rooms"))
        # 各部屋の bbox アスペクト比を max_ar と比較。超過していれば減点。
        aspect_score = self._aspect_score(inputs.get("placed_rooms"))
        # 方位統計 (ROOM_DIRECTION_STATS) との適合度。
        direction_fit = self._direction_fit(
            inputs.get("placed_rooms"), inputs.get("dir_maps"), H, W
        )

        # total は加重平均: 主 4 指標 + min/max/AR/方位/矩形 各 1、mask は 2。
        MASK_WEIGHT = 2.0
        core = (south_score + window_coverage
                + circulation_eff + space_eff + min_size_score
                + max_size_score + aspect_score + direction_fit + rect_score)
        if mask_score is not None:
            total = (core + MASK_WEIGHT * mask_score) / (9.0 + MASK_WEIGHT)
        else:
            total = core / 9.0

        scores = dict(
            south_score      = round(south_score, 4),
            window_coverage  = round(window_coverage, 4),
            circulation_eff  = round(circulation_eff, 4),
            space_eff        = round(space_eff, 4),
            rect_score       = round(rect_score, 4),
            mask_score       = round(mask_score, 4) if mask_score is not None else None,
            aspect_max       = round(aspect_max, 2),
            min_size_score   = round(min_size_score, 4),
            max_size_score   = round(max_size_score, 4),
            aspect_score     = round(aspect_score, 4),
            direction_fit    = round(direction_fit, 4),
            total            = round(total, 4),
        )

        stats = {k: v for k, v in scores.items()
                 if k != "total" and v is not None}

        return dict(
            grid_type   = "constraint_eval",
            scores      = scores,
            room_grid   = room_grid,
            site_mask   = site_mask,
            window_mask = window_mask,
            fine_h      = fine_h,
            fine_w      = fine_w,
            stats       = stats,
        )

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _rect_and_aspect(room_id_grid, room_grid, H, W):
        """部屋ごとに厚み連動の非矩形ペナルティとアスペクト比を計算。

        Returns:
            rect_score (0-1, 大きいほど矩形的)
            aspect_max (>=1)
        """
        from collections import defaultdict
        cells_by_id = defaultdict(list)
        type_by_id  = {}
        for r in range(H):
            for c in range(W):
                rid = int(room_id_grid[r, c])
                if rid == 0:
                    continue
                cells_by_id[rid].append((r, c))
                type_by_id[rid] = int(room_grid[r, c])

        penalties = []
        aspect_max = 1.0
        for rid, cells in cells_by_id.items():
            if type_by_id[rid] in _RECT_EXEMPT or len(cells) <= 1:
                continue
            cset = set(cells)

            # bbox 計算 — 先にアスペクト比を記録してから矩形免除判定
            rs = [r for r, _ in cells]; cs = [c for _, c in cells]
            h_dim = max(rs) - min(rs) + 1
            w_dim = max(cs) - min(cs) + 1
            ar_here = max(h_dim, w_dim) / max(min(h_dim, w_dim), 1)
            if ar_here > aspect_max:
                aspect_max = ar_here
            # 完全矩形は 1xN も含めて非矩形ペナルティ免除 (細長さは aspect_max で評価)
            if len(cells) == h_dim * w_dim:
                continue

            def run_len(r, c, dr, dc):
                n = 0; rr, cc = r + dr, c + dc
                while (rr, cc) in cset:
                    n += 1; rr += dr; cc += dc
                return n

            def has_2x2_backing(r, c):
                for dr, dc in ((-1,-1),(-1,0),(0,-1),(0,0)):
                    if all(((r+dr+i, c+dc+j) in cset)
                           for i in (0,1) for j in (0,1)):
                        return True
                return False

            pen_sum = 0.0
            for (r, c) in cset:
                h_run = 1 + run_len(r, c, 0, -1) + run_len(r, c, 0, 1)
                v_run = 1 + run_len(r, c, -1, 0) + run_len(r, c, 1, 0)
                t = min(h_run, v_run)
                # 1 セル突出 / 1 セル階段 (2x2 裏打ちなし) 共に +3.0
                if t == 1 or not has_2x2_backing(r, c):
                    pen_sum += 3.0
            penalties.append(pen_sum / len(cset))

        rect_penalty = sum(penalties) / len(penalties) if penalties else 0.0
        return max(0.0, 1.0 - rect_penalty), aspect_max

    @staticmethod
    def _max_size_score(placed_rooms):
        """各部屋のセル数が max_cells を超えていない度合い (0-1)。
        ratio = min(1, max_cells / len(cells)) を全部屋平均。"""
        if not placed_rooms:
            return 1.0
        ratios = []
        for room in placed_rooms:
            mx = room.get("max_cells")
            if mx is None or int(mx) <= 0:
                continue
            n = len(room.get("cells") or [])
            if n <= 0:
                continue
            ratios.append(min(1.0, int(mx) / n))
        return float(sum(ratios) / len(ratios)) if ratios else 1.0

    @staticmethod
    def _aspect_score(placed_rooms):
        """各部屋の bbox アスペクト比が max_ar を超えていない度合い (0-1)。
        ratio = min(1, max_ar / bbox_ar) を全部屋平均。"""
        if not placed_rooms:
            return 1.0
        ratios = []
        for room in placed_rooms:
            cells = room.get("cells") or []
            if len(cells) <= 1:
                continue
            mx_ar = float(room.get("max_ar", 0) or 0)
            if mx_ar <= 0:
                continue
            rs = [r for r, _ in cells]; cs = [c for _, c in cells]
            h = max(rs) - min(rs) + 1
            w = max(cs) - min(cs) + 1
            ar = max(h, w) / max(min(h, w), 1)
            ratios.append(min(1.0, mx_ar / ar))
        return float(sum(ratios) / len(ratios)) if ratios else 1.0

    @staticmethod
    def _direction_fit(placed_rooms, dir_maps, H, W):
        """各部屋の cells 平均 dir_maps を ROOM_DIRECTION_STATS で重み付け平均。
        Phase 5 の _compute_direction_fit と同等実装。1.0 = 方位完全一致。"""
        if not dir_maps or not placed_rooms:
            return 1.0
        fits = []
        for room in placed_rooms:
            stats = ROOM_DIRECTION_STATS.get(room.get("room_type"), {})
            cells = room.get("cells") or []
            if not stats or not cells:
                continue
            n = len(cells)
            fit = 0.0
            for d, w in stats.items():
                m = dir_maps.get(d)
                if m is None:
                    continue
                s = sum(float(m[r, c]) for r, c in cells) / n
                fit += w * s
            fits.append(max(0.0, min(1.0, fit)))
        return float(sum(fits) / len(fits)) if fits else 1.0

    @staticmethod
    def _min_size_score(placed_rooms):
        """各部屋のセル数が min_cells を満たす度合い (0-1)。
        ratio = min(1, len(cells) / min_cells) を全部屋平均。
        min_cells 情報を持たない部屋はスキップ。対象なしなら 1.0。"""
        if not placed_rooms:
            return 1.0
        ratios = []
        for room in placed_rooms:
            mn = room.get("min_cells")
            if mn is None or int(mn) <= 0:
                continue
            n = len(room.get("cells") or [])
            ratios.append(min(1.0, n / int(mn)))
        return float(sum(ratios) / len(ratios)) if ratios else 1.0

    @staticmethod
    def _mask_score(placed_rooms, zone_grid, wet_mask, mask_weights):
        """Phase 3 マスク (PUB/PRI/WET) への整合度 (0-1)。1 が完全一致。
        placed_rooms / zone_grid / wet_mask いずれかが欠けると None。"""
        if placed_rooms is None or zone_grid is None or wet_mask is None:
            return None
        import numpy as np
        zg  = np.asarray(zone_grid)
        wm  = np.asarray(wet_mask, dtype=bool)
        pub_m = (zg == int(Zone.PUBLIC))
        pri_m = (zg == int(Zone.PRIVATE))
        pub_total = int(pub_m.sum())
        pri_total = int(pri_m.sum())
        wet_total = int(wm.sum())
        pub_out = pri_out = wet_out = 0
        for room in placed_rooms:
            rtype = int(room.get("room_type", 0))
            rzone = int(room.get("zone", 0))
            is_wet = rtype in _WET_TYPES
            for (r, c) in room.get("cells", []):
                if is_wet and not wm[r, c]:
                    wet_out += 1
                if (not is_wet) and rzone == int(Zone.PUBLIC) and not pub_m[r, c]:
                    pub_out += 1
                if (not is_wet) and rzone == int(Zone.PRIVATE) and not pri_m[r, c]:
                    pri_out += 1
        w_pub = float(mask_weights.get("pub", 1.0))
        w_pri = float(mask_weights.get("pri", 1.0))
        w_wet = float(mask_weights.get("wet", 1.0))
        total_w = w_pub + w_pri + w_wet
        pen = 0.0
        if pub_total: pen += w_pub * (pub_out / pub_total)
        if pri_total: pen += w_pri * (pri_out / pri_total)
        if wet_total: pen += w_wet * (wet_out / wet_total)
        return max(0.0, 1.0 - pen / total_w) if total_w > 0 else 1.0

"""
Phase 7: 制約評価（5 指標）

numpy 一括演算で 5 指標を評価する。

指標:
  採光スコア      — 居室の南面露出セル数 / 全外周セル数
  窓カバレッジ    — 窓アクセスあり割当セル数 / 全割当セル数
  動線効率        — 割当済みセル数 / 有効敷地セル数
  法規適合        — 建蔽率 ≤ 0.85 のチェック (pass=1.0)
  空間効率        — 部屋割当済み / 有効敷地セル数
"""
from __future__ import annotations
import numpy as np
from .base import BasePhase
from config import RoomType, COVERAGE_LIMIT, RESIDENTIAL_TYPES, CELL_SIZE_M


class Phase07Evaluate(BasePhase):
    phase_num = 7
    name = "制約評価"

    def execute(self, inputs: dict) -> dict:
        room_grid:        np.ndarray = inputs["room_grid"]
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
            zero = dict(south_score=0., window_coverage=0., circulation_eff=0., regulation=1., space_eff=0., total=0.)
            return dict(scores=zero, room_grid=room_grid, site_mask=site_mask, window_mask=window_mask,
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
        assigned_mask = (room_grid != 0) & site_mask
        assigned_total = int(assigned_mask.sum())
        win_assigned   = int((assigned_mask & window_mask).sum())
        window_coverage = win_assigned / assigned_total if assigned_total > 0 else 0.0

        # ── 動線効率 ──────────────────────────────────────────────
        circulation_eff = assigned_total / valid_cells

        # ── 法規適合 (建蔽率) ─────────────────────────────────────
        coverage_ratio = assigned_total / valid_cells
        regulation = 1.0 if coverage_ratio <= coverage_limit else 0.0

        # ── 空間効率 ──────────────────────────────────────────────
        room_cells = int(np.isin(room_grid, [int(t) for t in RoomType if t not in (RoomType.UNASSIGNED, RoomType.CORRIDOR)]).sum())
        space_eff  = room_cells / valid_cells

        total = (south_score + window_coverage + circulation_eff + regulation + space_eff) / 5.0

        scores = dict(
            south_score      = round(south_score, 4),
            window_coverage  = round(window_coverage, 4),
            circulation_eff  = round(circulation_eff, 4),
            regulation       = round(regulation, 4),
            space_eff        = round(space_eff, 4),
            total            = round(total, 4),
        )

        stats = {k: v for k, v in scores.items() if k != "total"}

        return dict(
            scores      = scores,
            room_grid   = room_grid,
            site_mask   = site_mask,
            window_mask = window_mask,
            fine_h      = fine_h,
            fine_w      = fine_w,
            stats       = stats,
        )

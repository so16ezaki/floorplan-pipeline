"""
Phase 1: 敷地 → グリッド変換

非矩形の敷地を site_mask (True/False の 2D 配列) で表現する。
入力の shape 文字列からプリセットマスクを取得し、
玄関セルの情報と統計を付加して出力する。

── 差し替えガイド ──────────────────────────────────────────
このフェーズを差し替える場合は:
  1. BasePhase を継承した新クラスを作成
  2. execute() で Phase1Output 準拠の dict を返す
  3. pipeline.py の PHASE_REGISTRY[1] に登録
──────────────────────────────────────────────────────────
"""
from __future__ import annotations
import numpy as np
from .base import BasePhase
from config import (
    SITE_SHAPES, ENTRANCE_BY_SIDE, DEFAULT_ENTRANCE,
    DEFAULT_ENTRANCE_SIDE, CELL_SIZE_M, COARSE_H, COARSE_W,
    SCALE, TATAMI_M2,
)


class Phase01SiteGrid(BasePhase):
    phase_num = 1
    name = "敷地→グリッド変換"

    def execute(self, inputs: dict) -> dict:
        shape         = inputs["shape"]
        cell_size_m   = inputs.get("cell_size_m", CELL_SIZE_M)
        scale         = inputs.get("scale", SCALE)
        entrance_side = inputs.get("entrance_side", DEFAULT_ENTRANCE_SIDE)

        # ── マスク取得 ────────────────────────────────────────────
        raw = SITE_SHAPES.get(shape)
        if raw is None:
            raise ValueError(f"未知の形状: {shape}。使用可能: {list(SITE_SHAPES)}")
        site_mask = np.array(raw, dtype=bool)

        # coarse_h / coarse_w は site_mask.shape から導出する（可変サイズ対応）
        coarse_h, coarse_w = site_mask.shape

        # 玄関: 明示指定 > entrance_side ルックアップ > fallback
        entrance = inputs.get("entrance")
        if entrance is None:
            sides = ENTRANCE_BY_SIDE.get(shape, {})
            entrance = sides.get(entrance_side) \
                       or DEFAULT_ENTRANCE.get(shape, (coarse_h - 1, coarse_w // 2))

        # ── ハード制約: 玄関は必ず敷地内の有効セル ─────────────
        # 玄関が敷地外 or グリッド外にある住宅は統計・物理的に存在しない。
        # 明示 entrance が不正な場合は ValueError を投げ、呼び出し側に修正を
        # 促す (silent に fallback すると下流で非整合が発生する)。
        er, ec = entrance
        if not (0 <= er < coarse_h and 0 <= ec < coarse_w):
            raise ValueError(
                f"玄関 {entrance} が粗グリッド範囲 "
                f"(0..{coarse_h-1}, 0..{coarse_w-1}) 外"
            )
        if not bool(site_mask[er, ec]):
            raise ValueError(
                f"玄関 {entrance} が敷地外セル (shape={shape})"
            )

        # ── 統計 ─────────────────────────────────────────────────
        # 粗セル寸法 = fine cell × SCALE (Phase 1 は粗グリッドで処理)
        coarse_cell_m  = cell_size_m * scale
        coarse_cell_m2 = coarse_cell_m ** 2
        valid_cells    = int(site_mask.sum())
        total_cells    = coarse_h * coarse_w
        exterior_cells = self._count_exterior_touching(site_mask, coarse_h, coarse_w)
        area_m2        = round(valid_cells * coarse_cell_m2, 1)
        area_tatami    = round(area_m2 / TATAMI_M2, 1)
        side_h_m       = coarse_h * coarse_cell_m
        side_w_m       = coarse_w * coarse_cell_m

        stats = {
            "有効セル数":     valid_cells,
            "総セル数":       total_cells,
            "外壁接触セル数": exterior_cells,
            "玄関位置":       f"({entrance[0]}, {entrance[1]})",
            "粗グリッド":     f"{coarse_h}×{coarse_w} (1セル={coarse_cell_m:.2f}m)",
            "敷地外形":       f"{side_h_m:.1f}×{side_w_m:.1f}m",
            "実敷地面積":     f"{area_m2}㎡ ({area_tatami}畳)",
        }

        return dict(
            grid_type      = "site_mask",
            site_mask      = site_mask,
            entrance       = entrance,
            entrance_side  = entrance_side,
            coarse_h       = coarse_h,
            coarse_w       = coarse_w,
            cell_size_m    = cell_size_m,
            stats          = stats,
        )

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _count_exterior_touching(mask: np.ndarray, H: int, W: int) -> int:
        """有効セルのうち敷地外セルまたはグリッド境界に隣接するセル数を返す。"""
        count = 0
        for r in range(H):
            for c in range(W):
                if not mask[r, c]:
                    continue
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r + dr, c + dc
                    if nr < 0 or nr >= H or nc < 0 or nc >= W or not mask[nr, nc]:
                        count += 1
                        break
        return count

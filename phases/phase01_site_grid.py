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
from config import SITE_SHAPES, DEFAULT_ENTRANCE, CELL_SIZE_M, COARSE_H, COARSE_W


class Phase01SiteGrid(BasePhase):
    phase_num = 1
    name = "敷地→グリッド変換"

    def execute(self, inputs: dict) -> dict:
        shape       = inputs["shape"]
        coarse_h    = inputs.get("coarse_h", COARSE_H)
        coarse_w    = inputs.get("coarse_w", COARSE_W)
        cell_size_m = inputs.get("cell_size_m", CELL_SIZE_M)
        entrance    = inputs.get("entrance") or DEFAULT_ENTRANCE.get(shape, (coarse_h - 1, coarse_w // 2))

        # ── マスク取得 ────────────────────────────────────────────
        raw = SITE_SHAPES.get(shape)
        if raw is None:
            raise ValueError(f"未知の形状: {shape}。使用可能: {list(SITE_SHAPES)}")

        site_mask = np.array(raw, dtype=bool)

        # ── 統計 ─────────────────────────────────────────────────
        valid_cells    = int(site_mask.sum())
        total_cells    = coarse_h * coarse_w
        exterior_cells = self._count_exterior_touching(site_mask, coarse_h, coarse_w)
        area_m2        = round(valid_cells * (cell_size_m ** 2), 1)

        stats = {
            "有効セル数":     valid_cells,
            "総セル数":       total_cells,
            "外壁接触セル数": exterior_cells,
            "玄関位置":       f"({entrance[0]}, {entrance[1]})",
            "実敷地面積":     f"{area_m2}㎡",
        }

        return dict(
            site_mask    = site_mask,
            entrance     = entrance,
            coarse_h     = coarse_h,
            coarse_w     = coarse_w,
            cell_size_m  = cell_size_m,
            stats        = stats,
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

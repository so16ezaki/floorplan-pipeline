"""
Phase 4: アップスケール (粗グリッド → 細グリッド)

np.kron() を使いクロネッカー積で 6×6 → 24×24 に等倍展開する。
玄関セルは外壁面になるよう補正する。
"""
from __future__ import annotations
import numpy as np
from .base import BasePhase
from config import SCALE


class Phase04Upscale(BasePhase):
    phase_num = 4
    name = "アップスケール"

    def execute(self, inputs: dict) -> dict:
        zone_grid:   np.ndarray = inputs["zone_grid"]
        site_mask:   np.ndarray = inputs["site_mask"]
        window_mask: np.ndarray = inputs["window_mask"]
        entrance:    tuple      = inputs["entrance"]
        scale:       int        = inputs.get("scale", SCALE)
        coarse_h:    int        = inputs["coarse_h"]
        coarse_w:    int        = inputs["coarse_w"]

        tile = np.ones((scale, scale), dtype=np.int8)
        tile_b = tile.astype(bool)

        fine_zone    = np.kron(zone_grid, tile).astype(np.int8)
        fine_mask    = np.kron(site_mask.astype(np.int8), tile).astype(bool)
        fine_window  = np.kron(window_mask.astype(np.int8), tile).astype(bool)

        fine_h = coarse_h * scale
        fine_w = coarse_w * scale

        # ── 玄関の細グリッド座標補正 ────────────────────────────
        # 粗グリッドの玄関 (er, ec) → 細グリッド上のブロック最南端セル
        er, ec = entrance
        fine_entrance = self._find_wall_entrance(
            er, ec, fine_zone, fine_mask, scale, fine_h, fine_w
        )

        stats = {
            "粗グリッド": f"{coarse_h}×{coarse_w} ({coarse_h*coarse_w}セル)",
            "細グリッド": f"{fine_h}×{fine_w} ({fine_h*fine_w}セル)",
            "スケール倍率": f"×{scale}",
        }

        return dict(
            zone_grid    = fine_zone,
            site_mask    = fine_mask,
            window_mask  = fine_window,
            entrance     = fine_entrance,
            fine_h       = fine_h,
            fine_w       = fine_w,
            scale        = scale,
            stats        = stats,
        )

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _find_wall_entrance(
        coarse_r: int, coarse_c: int,
        fine_zone: np.ndarray,
        fine_mask: np.ndarray,
        scale: int, H: int, W: int,
    ) -> tuple:
        """
        粗グリッドの玄関ブロック内で、外壁面 (敷地境界) に接する
        最も南側 (row 大) のセルを玄関とする。
        """
        br = coarse_r * scale
        bc = coarse_c * scale
        best = (br, bc)  # fallback

        for r in range(br + scale - 1, br - 1, -1):   # 南 → 北
            for c in range(bc, bc + scale):
                if not (0 <= r < H and 0 <= c < W):
                    continue
                if not fine_mask[r, c]:
                    continue
                # 外壁接触チェック
                is_wall = False
                for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nr, nc = r + dr, c + dc
                    if nr < 0 or nr >= H or nc < 0 or nc >= W or not fine_mask[nr, nc]:
                        is_wall = True
                        break
                if is_wall:
                    best = (r, c)
                    return best
        return best

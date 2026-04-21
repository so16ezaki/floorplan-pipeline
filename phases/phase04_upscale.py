"""
Phase 4: アップスケール (粗グリッド → 細グリッド)

Kron 積で COARSE_H × COARSE_W → COARSE × SCALE に等倍展開する。
Phase 2/3 が生成した全ての事前計算マップ・バイアスマップ・SiteContext
関連情報をまとめてアップスケール & 引き継ぐ（下流の Phase 5/8 で
細グリッド版が参照できるように）。

上流の 2x2 幅制約は Kron 拡張後に **2×SCALE の幅** (SCALE=2 なら 4)
となる。Phase 5 で細セル単位に書き換える際の下限厚として
`min_zone_thickness_fine` メタ情報を出力する。
"""
from __future__ import annotations
import numpy as np
from .base import BasePhase
from config import SCALE


class Phase04Upscale(BasePhase):
    phase_num = 4
    name = "アップスケール"

    def execute(self, inputs: dict) -> dict:
        zone_grid:    np.ndarray = inputs["zone_grid"]
        site_mask:    np.ndarray = inputs["site_mask"]
        window_mask:  np.ndarray = inputs["window_mask"]
        wet_mask:     np.ndarray = inputs.get("wet_mask",
                                              np.zeros_like(site_mask, dtype=bool))
        entrance:     tuple      = inputs["entrance"]
        entrance_side: str       = inputs.get("entrance_side", "south")
        scale:        int        = inputs.get("scale", SCALE)
        coarse_h:     int        = inputs["coarse_h"]
        coarse_w:     int        = inputs["coarse_w"]

        # 上流で計算済みの事前計算マップ・バイアスマップ
        south_map: np.ndarray | None = inputs.get("south_map")
        dist_map:  np.ndarray | None = inputs.get("dist_map")
        ext_map:   np.ndarray | None = inputs.get("ext_map")
        pub_bias:  np.ndarray | None = inputs.get("pub_bias")
        pri_bias:  np.ndarray | None = inputs.get("pri_bias")
        wet_bias:  np.ndarray | None = inputs.get("wet_bias")
        dir_maps:  dict | None       = inputs.get("dir_maps")

        # SiteContext 関連メタ情報
        site_context    = inputs.get("site_context")
        effective_stats = inputs.get("effective_stats")

        fine_h = coarse_h * scale
        fine_w = coarse_w * scale
        tile   = np.ones((scale, scale), dtype=np.int8)

        # ── グリッド / マスク系 Kron 展開 ──────────────────────────
        fine_zone = np.kron(zone_grid, tile).astype(np.int8)
        fine_mask = np.kron(site_mask.astype(np.int8), tile).astype(bool)
        fine_wet  = np.kron(wet_mask.astype(np.int8), tile).astype(bool)
        # window_mask は敷地外壁接触セル = site_mask から直接算出 (ベクトル化)
        fine_window = self._compute_fine_window_mask(fine_mask)

        # ── 事前計算マップのアップスケール ────────────────────────
        tile_f = np.ones((scale, scale), dtype=np.float32)
        def upf(m):
            return np.kron(m.astype(np.float32), tile_f) if m is not None else None
        fine_south = upf(south_map)
        fine_dist  = upf(dist_map)
        fine_ext   = upf(ext_map)
        fine_pub_bias = upf(pub_bias)
        fine_pri_bias = upf(pri_bias)
        fine_wet_bias = upf(wet_bias)
        fine_dir_maps = (
            {k: upf(v) for k, v in dir_maps.items()} if dir_maps else None
        )

        # ── 玄関細グリッド座標補正 ────────────────────────────────
        er, ec = entrance
        fine_entrance = self._find_wall_entrance(
            er, ec, fine_zone, fine_mask, scale, fine_h, fine_w,
            entrance_side
        )

        # ── 統計 ─────────────────────────────────────────────────
        from config import CELL_SIZE_M, TATAMI_M2, Zone
        cell_m2 = CELL_SIZE_M ** 2
        fine_area_m2 = int(fine_mask.sum()) * cell_m2

        # 粗 vs 細 ゾーンセル対比
        coarse_pub = int((zone_grid == int(Zone.PUBLIC)).sum())
        coarse_pri = int((zone_grid == int(Zone.PRIVATE)).sum())
        fine_pub   = int((fine_zone == int(Zone.PUBLIC)).sum())
        fine_pri   = int((fine_zone == int(Zone.PRIVATE)).sum())
        # 厚み保証: 粗グリッドで 2 セル → 細グリッドで 2*scale セル
        min_fine_thickness = 2 * scale

        ctx_note = ("適用中" if (site_context is not None
                                and not getattr(site_context, "is_empty", True))
                    else "デフォルト")

        stats = {
            "粗グリッド":      f"{coarse_h}×{coarse_w} ({coarse_h*coarse_w}セル)",
            "細グリッド":      f"{fine_h}×{fine_w} ({fine_h*fine_w}セル)",
            "スケール倍率":    f"×{scale} (セル数 {scale**2}倍)",
            "PUB 粗→細":      f"{coarse_pub} → {fine_pub} (×{scale**2})",
            "PRI 粗→細":      f"{coarse_pri} → {fine_pri} (×{scale**2})",
            "玄関 粗→細":     f"{(er, ec)} → {fine_entrance}",
            "最小ゾーン厚":    f"{min_fine_thickness} 細セル (={CELL_SIZE_M*min_fine_thickness:.2f}m)",
            "SiteContext":    ctx_note,
            "1セル寸法":       f"{CELL_SIZE_M:.2f}m ({cell_m2:.2f}㎡ = {cell_m2/TATAMI_M2:.2f}畳)",
            "敷地寸法":        f"{fine_h*CELL_SIZE_M:.1f}×{fine_w*CELL_SIZE_M:.1f}m "
                              f"({fine_area_m2:.0f}㎡ = {fine_area_m2/TATAMI_M2:.0f}畳)",
        }

        out = dict(
            grid_type      = "zone_grid_fine",
            display_name   = "アップスケール",
            zone_grid      = fine_zone,
            site_mask      = fine_mask,
            window_mask    = fine_window,
            wet_mask       = fine_wet,
            entrance       = fine_entrance,
            entrance_side  = entrance_side,
            fine_h         = fine_h,
            fine_w         = fine_w,
            scale          = scale,
            min_zone_thickness_fine = min_fine_thickness,
            # 事前計算マップ (細グリッド版)
            south_map      = fine_south,
            dist_map       = fine_dist,
            ext_map        = fine_ext,
            pub_bias       = fine_pub_bias,
            pri_bias       = fine_pri_bias,
            wet_bias       = fine_wet_bias,
            dir_maps       = fine_dir_maps,
            # SiteContext 引き継ぎ (下流 GA で参照可能に)
            site_context       = site_context,
            effective_stats    = effective_stats,
            stats          = stats,
        )
        return {k: v for k, v in out.items() if v is not None}

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _compute_fine_window_mask(fine_mask: np.ndarray) -> np.ndarray:
        """外壁接触セル = 敷地外 or グリッド境界に 4-隣接で接する敷地内セル。
        numpy ベクトル化版 (Python ループを排除)。"""
        H, W = fine_mask.shape
        # 各方向のシフトで「敷地外 or 境界」判定を同時計算
        # shifted[dir] は「この方向の隣が敷地外 or 境界」のブール
        n_out = np.ones((H, W), dtype=bool);  n_out[1:,  :] = ~fine_mask[:-1, :]
        s_out = np.ones((H, W), dtype=bool);  s_out[:-1, :] = ~fine_mask[1:,  :]
        w_out = np.ones((H, W), dtype=bool);  w_out[:,  1:] = ~fine_mask[:,  :-1]
        e_out = np.ones((H, W), dtype=bool);  e_out[:, :-1] = ~fine_mask[:,  1:]
        any_wall = n_out | s_out | w_out | e_out
        return fine_mask & any_wall

    @staticmethod
    def _find_wall_entrance(
        coarse_r: int, coarse_c: int,
        fine_zone: np.ndarray,
        fine_mask: np.ndarray,
        scale: int, H: int, W: int,
        entrance_side: str = "south",
    ) -> tuple:
        """粗グリッドの玄関ブロック内で、外壁面に接するセルを返す。
        entrance_side に応じて優先方向が変わる:
          south -> 最南(row 大)、north -> 最北、east -> 最東、west -> 最西
        """
        br = coarse_r * scale
        bc = coarse_c * scale
        best = (br, bc)

        if entrance_side == "south":
            r_iter = range(br + scale - 1, br - 1, -1)
            c_iter = range(bc, bc + scale)
        elif entrance_side == "north":
            r_iter = range(br, br + scale)
            c_iter = range(bc, bc + scale)
        elif entrance_side == "east":
            r_iter = range(br, br + scale)
            c_iter = range(bc + scale - 1, bc - 1, -1)
        elif entrance_side == "west":
            r_iter = range(br, br + scale)
            c_iter = range(bc, bc + scale)
        else:
            r_iter = range(br + scale - 1, br - 1, -1)
            c_iter = range(bc, bc + scale)

        col_first = entrance_side in ("east", "west")
        cells = ([(r, c) for c in c_iter for r in r_iter]
                 if col_first
                 else [(r, c) for r in r_iter for c in c_iter])

        for r, c in cells:
            if not (0 <= r < H and 0 <= c < W):
                continue
            if not fine_mask[r, c]:
                continue
            is_wall = any(
                not (0 <= r + dr < H and 0 <= c + dc < W and fine_mask[r + dr, c + dc])
                for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]
            )
            if is_wall:
                return (r, c)
        return best

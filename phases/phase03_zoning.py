"""
Phase 3: ゾーニング（粗グリッド・窓アクセス必須）

各有効セルに PUBLIC / PRIVATE / TRANSITION のいずれかを割り当てる。
窓アクセスなしセルへの PUBLIC / PRIVATE 割当は禁止（TRANSITION のみ許可）。

スコア式:
  score = w_south * south + w_dist * dist + w_win * win + w_adj * adj
  w = {south: 0.25, dist: 0.25, window: 0.35, adj: 0.15}
"""
from __future__ import annotations
import numpy as np
from collections import deque
from .base import BasePhase
from config import (
    Zone, ZONE_AREA_RATIO, ZONE_PREFERRED_DIRS,
    ZONE_WINDOW_WEIGHT, ZONE_SCORE_WEIGHTS, COARSE_H, COARSE_W,
)


class Phase03Zoning(BasePhase):
    phase_num = 3
    name = "ゾーニング"

    def execute(self, inputs: dict) -> dict:
        site_mask:   np.ndarray = inputs["site_mask"]
        south_map:   np.ndarray = inputs["south_map"]
        dist_map:    np.ndarray = inputs["dist_map"]
        ext_map:     np.ndarray = inputs["ext_map"]
        window_mask: np.ndarray = inputs["window_mask"]
        entrance:    tuple      = inputs["entrance"]
        coarse_h:    int        = inputs.get("coarse_h", COARSE_H)
        coarse_w:    int        = inputs.get("coarse_w", COARSE_W)

        H, W = coarse_h, coarse_w
        zone_grid = np.full((H, W), Zone.UNSET, dtype=np.int8)

        # 敷地外を EXTERIOR に設定
        zone_grid[~site_mask] = Zone.EXTERIOR

        valid_coords = [(r, c) for r in range(H) for c in range(W) if site_mask[r, c]]
        total_valid  = len(valid_coords)

        # ── 目標セル数を面積比率から算出 ────────────────────────
        targets = {}
        for z, (lo, hi) in ZONE_AREA_RATIO.items():
            mid = (lo + hi) / 2
            targets[z] = round(total_valid * mid)

        # 残りを TRANSITION にする
        assigned = 0
        for z in [Zone.PUBLIC, Zone.PRIVATE]:
            assigned += targets[z]
        targets[Zone.TRANSITION] = total_valid - assigned

        # ── スコア計算 ───────────────────────────────────────────
        w = ZONE_SCORE_WEIGHTS
        scores = {z: np.zeros((H, W), dtype=float) for z in [Zone.PUBLIC, Zone.PRIVATE, Zone.TRANSITION]}

        for z in [Zone.PUBLIC, Zone.PRIVATE, Zone.TRANSITION]:
            ww  = ZONE_WINDOW_WEIGHT[z]
            pref = ZONE_PREFERRED_DIRS[z]
            for r, c in valid_coords:
                s = south_map[r, c]
                # 方位スコア: 好みの方角に応じて調整
                if "west" in pref:
                    dir_s = s * 0.7 + (1.0 - c / (W - 1)) * 0.3
                elif "east" in pref:
                    dir_s = s * 0.7 + (c / (W - 1)) * 0.3
                else:
                    dir_s = s
                scores[z][r, c] = (
                    w["south"]  * dir_s
                    + w["dist"]   * dist_map[r, c]
                    + w["window"] * ext_map[r, c] * ww
                )

        # ── 隣接スコアは後から加算（反復） ──────────────────────
        # ── 優先度付き割当 ───────────────────────────────────────
        # 1) PRIVATE → 2) PUBLIC → 3) TRANSITION の順で割り当てる
        for z, tgt in [(Zone.PRIVATE, targets[Zone.PRIVATE]),
                       (Zone.PUBLIC,  targets[Zone.PUBLIC]),
                       (Zone.TRANSITION, targets[Zone.TRANSITION])]:
            remaining = [(r, c) for r, c in valid_coords if zone_grid[r, c] == Zone.UNSET]
            if z != Zone.TRANSITION:
                # 窓なしセルは TRANSITION 以外に割当禁止
                eligible = [(r, c) for r, c in remaining if window_mask[r, c]]
            else:
                eligible = remaining

            if not eligible:
                continue

            scored = sorted(eligible, key=lambda rc: scores[z][rc[0], rc[1]], reverse=True)
            for r, c in scored[:tgt]:
                zone_grid[r, c] = z

        # 残りは TRANSITION に
        for r, c in valid_coords:
            if zone_grid[r, c] == Zone.UNSET:
                zone_grid[r, c] = Zone.TRANSITION

        # ── 統計 ─────────────────────────────────────────────────
        from config import ZONE_NAME
        count = {z: int((zone_grid == z).sum()) for z in [Zone.PUBLIC, Zone.PRIVATE, Zone.TRANSITION]}

        win_by_zone = {}
        for z in [Zone.PUBLIC, Zone.PRIVATE, Zone.TRANSITION]:
            total_z  = count[z]
            win_z = int(((zone_grid == z) & window_mask).sum())
            pct   = f"{win_z/total_z*100:.0f}%" if total_z > 0 else "0%"
            zn = ZONE_NAME[z]
            win_by_zone[zn] = f"{win_z}/{total_z} ({pct})"

        win_total = int(window_mask[site_mask].sum())
        stats = {
            "パブリック（LDK＋水回り80%）":  count[Zone.PUBLIC],
            "プライベート（寝室＋水回り20%）": count[Zone.PRIVATE],
            "動線":                         count[Zone.TRANSITION],
            "窓アクセスセル数":              win_total,
            "窓アクセス率":                  f"{win_total/total_valid*100:.0f}% ({win_total}/{total_valid})",
        }

        return dict(
            zone_grid   = zone_grid,
            window_mask = window_mask,
            site_mask   = site_mask,
            entrance    = entrance,
            coarse_h    = coarse_h,
            coarse_w    = coarse_w,
            stats       = stats,
        )

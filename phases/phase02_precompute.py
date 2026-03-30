"""
Phase 2: 事前計算マップ

GA 全世代で使い回す 4 種のスコアマップを一度だけ計算する。
計算量: O(N) — 以降は O(1) 参照。

マップ一覧:
  south_map   : 南方位スコア (上行 = 1.0, 下行 = 0.0)
  dist_map    : 玄関からの BFS 距離スコア (近 = 1.0, 遠 = 0.0)
  ext_map     : 外壁接触スコア (外壁接触数を正規化)
  window_mask : 窓アクセス可能セル = ext_map > 0
"""
from __future__ import annotations
from collections import deque
import numpy as np
from .base import BasePhase


class Phase02Precompute(BasePhase):
    phase_num = 2
    name = "事前計算マップ"

    def execute(self, inputs: dict) -> dict:
        site_mask:    np.ndarray = inputs["site_mask"]
        entrance:     tuple      = inputs["entrance"]
        coarse_h:     int        = inputs["coarse_h"]
        coarse_w:     int        = inputs["coarse_w"]
        cell_size_m:  float      = inputs.get("cell_size_m", 0.91)

        H, W = coarse_h, coarse_w

        south_map  = self._south_score(H, W, site_mask)
        dist_map   = self._bfs_dist(H, W, site_mask, entrance)
        ext_map    = self._exterior_score(H, W, site_mask)
        window_mask = (ext_map > 0)

        win_count  = int(window_mask.sum())
        valid      = int(site_mask.sum())
        win_rate   = f"{win_count/valid*100:.1f}%" if valid > 0 else "0%"

        stats = {
            "窓アクセスセル数": win_count,
            "窓アクセス率":     win_rate,
            "計算量":           "O(N) — 一度だけ",
            "以降の参照":       "O(1)",
        }

        return dict(
            south_map   = south_map.astype(np.float32),
            dist_map    = dist_map.astype(np.float32),
            ext_map     = ext_map.astype(np.float32),
            window_mask = window_mask,
            site_mask   = site_mask,
            entrance    = entrance,
            coarse_h    = coarse_h,
            coarse_w    = coarse_w,
            cell_size_m = cell_size_m,
            stats       = stats,
        )

    # ── 南方位スコア ─────────────────────────────────────────────
    @staticmethod
    def _south_score(H: int, W: int, mask: np.ndarray) -> np.ndarray:
        """
        上 (row=0) が南、下 (row=H-1) が北とする線形スコア。
        有効セルのみ計算し、敷地外は 0。
        """
        m = np.zeros((H, W), dtype=float)
        for r in range(H):
            v = 1.0 - (r / (H - 1)) if H > 1 else 1.0
            for c in range(W):
                if mask[r, c]:
                    m[r, c] = v
        return m

    # ── BFS 距離スコア ───────────────────────────────────────────
    @staticmethod
    def _bfs_dist(H: int, W: int, mask: np.ndarray, entrance: tuple) -> np.ndarray:
        """
        玄関セルを起点に有効セル上を BFS し、
        最大距離で正規化したスコア (近 = 1.0) を返す。
        """
        dist = np.full((H, W), -1, dtype=float)
        er, ec = entrance
        if not (0 <= er < H and 0 <= ec < W and mask[er, ec]):
            # 玄関が有効セル外の場合は全セル最大距離扱い
            for r in range(H):
                for c in range(W):
                    if mask[r, c]:
                        dist[r, c] = H + W
            max_d = float(H + W)
        else:
            dist[er, ec] = 0
            q = deque([(er, ec)])
            while q:
                r, c = q.popleft()
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and dist[nr, nc] < 0:
                        dist[nr, nc] = dist[r, c] + 1
                        q.append((nr, nc))
            max_d = dist[mask].max() if mask.any() else 1.0

        score = np.zeros((H, W), dtype=float)
        for r in range(H):
            for c in range(W):
                if mask[r, c] and dist[r, c] >= 0:
                    score[r, c] = 1.0 - dist[r, c] / (max_d + 1e-9)
        return score

    # ── 外壁接触スコア ──────────────────────────────────────────
    @staticmethod
    def _exterior_score(H: int, W: int, mask: np.ndarray) -> np.ndarray:
        """
        各有効セルが接する外壁（グリッド境界 or 敷地外セル）の辺数を
        最大値で正規化したスコアを返す。
        """
        cnt = np.zeros((H, W), dtype=float)
        for r in range(H):
            for c in range(W):
                if not mask[r, c]:
                    continue
                n = 0
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if nr < 0 or nr >= H or nc < 0 or nc >= W or not mask[nr, nc]:
                        n += 1
                cnt[r, c] = n
        mx = cnt.max()
        return cnt / mx if mx > 0 else cnt

"""
Phase 2: 事前計算マップ

GA 全世代で使い回す 4 種のスコアマップを一度だけ計算する。
計算量: O(N) — 以降は O(1) 参照。

マップ一覧:
  south_map   : 南方位スコア (row=0(北) = 0.0, row=H-1(南) = 1.0)
  dist_map    : 玄関からの BFS 距離スコア (近 = 1.0, 遠 = 0.0)
  ext_map     : 外壁接触スコア (外壁接触セル = 1.0, 内部セル = 0.0 のバイナリ)
  window_mask : 窓アクセス可能セル (= ext_map > 0)
  dir_maps    : 8 方位スコア dict (north/south/east/west + 4 斜め)
                基本方位: row/col 線形。斜め方位: 基本 2 方位の平均
  pub_bias    : PUBLIC 方位バイアス = Σ effective_stats[d] · dir_maps[d]
  pri_bias    : PRIVATE 方位バイアス
  wet_bias    : 水回り方位バイアス
  effective_stats : SiteContext 適用後の方位統計 (public/private/wet)

SiteContext が inputs["site_context"] で渡されれば、デフォルト統計を
上書きした effective_stats を使ってバイアスマップを生成する。
未指定時は統計デフォルト (日本住宅最多パターン) で動作する。
"""
from __future__ import annotations
from collections import deque
import numpy as np
from .base import BasePhase
from site_context import SiteContext, compute_effective_stats


class Phase02Precompute(BasePhase):
    phase_num = 2
    name = "事前計算マップ"

    def execute(self, inputs: dict) -> dict:
        site_mask:    np.ndarray = inputs["site_mask"]
        entrance:     tuple      = inputs["entrance"]
        coarse_h:     int        = inputs["coarse_h"]
        coarse_w:     int        = inputs["coarse_w"]
        cell_size_m:  float      = inputs.get("cell_size_m", 0.91)
        site_context: SiteContext = inputs.get("site_context") or SiteContext()

        H, W = coarse_h, coarse_w

        dist_map    = self._bfs_dist(H, W, site_mask, entrance)
        window_mask = self._wall_touch_mask(H, W, site_mask)
        ext_map     = window_mask.astype(float)
        dir_maps    = self._direction_maps(H, W, site_mask)
        south_map   = dir_maps["south"]

        win_count  = int(window_mask.sum())
        valid      = int(site_mask.sum())
        win_rate   = f"{win_count/valid*100:.1f}%" if valid > 0 else "0%"

        stats = {
            "窓アクセスセル数": win_count,
            "窓アクセス率":     win_rate,
            "SiteContext":      "デフォルト" if site_context.is_empty else "適用中",
            "計算量":           "O(N) — 一度だけ",
            "以降の参照":       "O(1)",
        }

        # ── SiteContext 適用済み effective_stats を計算 ──────────
        # 外部要件が無ければ config の統計デフォルト（日本住宅最多）そのまま
        effective_stats = compute_effective_stats(site_context)

        def _compose(st):
            out = np.zeros((H, W), dtype=float)
            for d, w in st.items():
                out += dir_maps[d] * w
            return out
        pub_bias = _compose(effective_stats["public"])
        pri_bias = _compose(effective_stats["private"])
        wet_bias = _compose(effective_stats["wet"])
        ctx_note = "外部要件なし (統計デフォルト)" if site_context.is_empty else "SiteContext 適用中"

        heatmaps = [
            dict(key="dist",  name="玄関距離",    data=dist_map,     desc="玄関から近いほど高スコア (1.0=玄関直近)"),
            dict(key="ext",   name="外壁接触",    data=ext_map,      desc="外壁接触セル = 1.0, 内部セル = 0.0 のバイナリ (採光優先配置に使用)"),
            dict(key="win",   name="窓アクセス",  data=window_mask,  desc="外壁接触セル = True (窓なしセルは居室配置禁止)"),
            # 日本住宅統計ベース方位バイアス (Phase 3 で使用)
            dict(key="pub_bias", name="PUBLIC 方位バイアス", data=pub_bias, desc=f"LDK 配置バイアス ({ctx_note})"),
            dict(key="pri_bias", name="PRIVATE 方位バイアス", data=pri_bias, desc=f"寝室配置バイアス ({ctx_note})"),
            dict(key="wet_bias", name="水回り 方位バイアス",  data=wet_bias, desc=f"水回り配置バイアス ({ctx_note})"),
            # 8 方位の素マップ（デバッグ用）
            dict(key="d_south",     name="南",   data=dir_maps["south"],     desc="基本方位: 南"),
            dict(key="d_north",     name="北",   data=dir_maps["north"],     desc="基本方位: 北"),
            dict(key="d_east",      name="東",   data=dir_maps["east"],      desc="基本方位: 東"),
            dict(key="d_west",      name="西",   data=dir_maps["west"],      desc="基本方位: 西"),
            dict(key="d_southeast", name="南東", data=dir_maps["southeast"], desc="斜め方位: 南東 (南+東)/2"),
            dict(key="d_southwest", name="南西", data=dir_maps["southwest"], desc="斜め方位: 南西 (南+西)/2"),
            dict(key="d_northeast", name="北東", data=dir_maps["northeast"], desc="斜め方位: 北東 (北+東)/2 — 鬼門"),
            dict(key="d_northwest", name="北西", data=dir_maps["northwest"], desc="斜め方位: 北西 (北+西)/2"),
        ]

        return dict(
            grid_type   = "multi_heatmap",
            heatmaps    = heatmaps,
            south_map   = south_map.astype(np.float32),
            dist_map    = dist_map.astype(np.float32),
            ext_map     = ext_map.astype(np.float32),
            window_mask = window_mask,
            dir_maps    = {k: v.astype(np.float32) for k, v in dir_maps.items()},
            pub_bias    = pub_bias.astype(np.float32),
            pri_bias    = pri_bias.astype(np.float32),
            wet_bias    = wet_bias.astype(np.float32),
            effective_stats  = effective_stats,
            site_context_dict = site_context.to_dict(),
            site_mask   = site_mask,
            entrance    = entrance,
            coarse_h    = coarse_h,
            coarse_w    = coarse_w,
            cell_size_m = cell_size_m,
            stats       = stats,
        )

    # ── 8 方位スコアマップ ───────────────────────────────────────
    @staticmethod
    def _direction_maps(H: int, W: int, mask: np.ndarray) -> dict:
        """
        8 方位の配置適性スコア (0.0〜1.0)。有効セルのみ計算、敷地外は 0。
        座標系: row=0 北、row=H-1 南、col=0 西、col=W-1 東
        斜め方位は隣接する 2 基本方位の平均。
        """
        rows = np.arange(H, dtype=float).reshape(-1, 1)
        cols = np.arange(W, dtype=float).reshape(1, -1)
        south = np.broadcast_to(rows / max(H - 1, 1), (H, W)).copy()
        east  = np.broadcast_to(cols / max(W - 1, 1), (H, W)).copy()
        north = 1.0 - south
        west  = 1.0 - east

        maps = {
            "north": north, "south": south, "east": east, "west": west,
            "northeast": (north + east) / 2.0,
            "northwest": (north + west) / 2.0,
            "southeast": (south + east) / 2.0,
            "southwest": (south + west) / 2.0,
        }
        m_float = mask.astype(float)
        return {k: v * m_float for k, v in maps.items()}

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

    # ── 外壁接触マスク (boolean) ────────────────────────────────
    @staticmethod
    def _wall_touch_mask(H: int, W: int, mask: np.ndarray) -> np.ndarray:
        """グリッド境界 or 敷地外セルに 4-連結で接する有効セルを True とする。"""
        out = np.zeros((H, W), dtype=bool)
        for r in range(H):
            for c in range(W):
                if not mask[r, c]:
                    continue
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if (nr < 0 or nr >= H or nc < 0 or nc >= W
                            or not mask[nr, nc]):
                        out[r, c] = True
                        break
        return out


"""
Phase 3: ゾーニング（粗グリッド）

各有効セルに PUBLIC / PRIVATE のいずれかを割り当てる（敷地内 100% を 2 ゾーンで分割）。
廊下用の TRANSITION ゾーンは持たない（廊下は Phase 11 で部屋輪郭から生成）。

水回り (KITCHEN / BATH / TOILET) は専用ゾーンを持たず、
PUBLIC / PRIVATE 上に「水回りオーバーレイ」(wet_mask) として共存する。
WET_PUBLIC_RATIO に従い水回りセルを PUBLIC 20% / PRIVATE 80% に配分する。

PUBLIC ゾーン配置は 4-連結 region-grow 方式（玄関セル起点）。
水回りと同じ拡張パターンで、L 字・凸字など非矩形 PUBLIC にも対応する。
玄関が主方位と逆側でも、凝集度 (compactness) と方位バイアスのバランスで
自然な形状に成長する。

成長セル選択スコア:
  score = w_bias    * pub_bias
        + w_dist    * dist
        + w_window  * ext * ww
        + w_compact * (既存隣接数 / 4)   # 凝集ボーナス (塊形成)
        - w_perim   * (露出境界数 / 4)   # 蛇行・細長抑制

方位統計バイアス (pub_bias/pri_bias/wet_bias) は Phase 2 で
SiteContext (外部要件) を適用した effective_stats から生成済み。
"""
from __future__ import annotations
from collections import deque, Counter
import numpy as np
from .base import BasePhase
from config import (
    Zone, ZONE_AREA_RATIO,
    ZONE_WINDOW_WEIGHT, ZONE_SCORE_WEIGHTS, ZONE_NAME,
    WET_AREA_RATIO, WET_PUBLIC_RATIO, WET_SCORE_WEIGHTS,
    COARSE_H, COARSE_W, compute_pub_target_cells, compute_wet_target_cells,
    compute_pri_floor_cells,
    PUB_GROW_WEIGHTS, PUB_PEAK_PULL_THRESHOLD_RATIO,
)


class Phase03Zoning(BasePhase):
    phase_num = 3
    name = "ゾーニング"

    def execute(self, inputs: dict) -> dict:
        site_mask:   np.ndarray = inputs["site_mask"]
        dist_map:    np.ndarray = inputs["dist_map"]
        ext_map:     np.ndarray = inputs["ext_map"]
        window_mask: np.ndarray = inputs["window_mask"]
        pub_bias:    np.ndarray = inputs["pub_bias"]
        wet_bias:    np.ndarray = inputs["wet_bias"]
        entrance:    tuple      = inputs["entrance"]
        coarse_h:    int        = inputs.get("coarse_h", COARSE_H)
        coarse_w:    int        = inputs.get("coarse_w", COARSE_W)
        site_context             = inputs.get("site_context")
        # 部屋プログラム (min/max 面積) を任意上書き可能にする。
        # None の場合は config.DEFAULT_ROOM_PROGRAM_AREA を使用 (compute_* 側デフォルト)。
        program_area             = inputs.get("program_area")

        H, W = coarse_h, coarse_w
        zone_grid = np.full((H, W), Zone.UNSET, dtype=np.int8)
        zone_grid[~site_mask] = Zone.EXTERIOR

        valid_coords = [(r, c) for r in range(H) for c in range(W) if site_mask[r, c]]
        total_valid  = len(valid_coords)

        # ── 動的ゾーン広さ設定 ───────────────────────────────────
        from config import CELL_SIZE_M, SCALE
        coarse_cell_m = CELL_SIZE_M * SCALE
        pub_target = compute_pub_target_cells(total_valid, coarse_cell_m, program_area)
        # ── PRI 下限保証 ─────────────────────────────────────────
        # 主寝室 1 件 + 水回り が入らない PRI は住戸として不成立。
        # 極小敷地では PUB (LDK) を妥協してでも PRI を確保する。
        pri_floor = compute_pri_floor_cells(coarse_cell_m, program_area)
        if total_valid - pub_target < pri_floor:
            pub_target = max(1, total_valid - pri_floor)
        # 偶数補正: 総セル数が偶数なら pub/pri 両方偶数に揃える (2×2 backing 用)
        # ただし PRI floor は絶対死守。補正で PUB を +1 して PRI が floor を割る
        # 場合は PUB を -1 に補正。
        if total_valid % 2 == 0 and pub_target % 2 == 1:
            if total_valid - (pub_target - 1) >= pri_floor and pub_target > 1:
                pub_target -= 1
            elif pub_target < total_valid - pri_floor:
                pub_target += 1
            # どちらも不可なら奇数のまま (floor 優先)
        pri_target = total_valid - pub_target

        # ── 水回り先決 (docs D-1 + コアプラン論) ─────────────────
        # 統計と実務 (積水/パナホーム等のコアプラン) では水回りを先に
        # 確定し、それから居室ゾーンがコアを取り囲むように展開する。
        # PUB/PRI ゾーンはこの時点でまだ未確定 → site_mask ベースで決める。
        # 玄関セルは土間の直上 = 必ず PUB 側なので候補から除外してから生成
        # (事後除去だと wet_target 未達・1セル縮退の原因になる。L字 × 北玄関
        # で実際に発生していた）。
        wet_mask = self._build_wet_mask(
            site_mask, ext_map, wet_bias, total_valid, H, W,
            entrance=entrance, program_area=program_area,
        )
        wet_mask = self._thicken_wet_mask(wet_mask, site_mask, H, W)
        er, ec = entrance
        # 念のため事後にも玄関セルを排除 (thicken で追加された場合用)
        if 0 <= er < H and 0 <= ec < W and wet_mask[er, ec]:
            wet_mask[er, ec] = False
        # ── ハード制約: wet は最小 2 セル ──────────────────────
        # 1 セル水回り (≒ 3㎡) は BATH + TOILET を物理的に収容不能 =
        # 統計的にもプラン的にも「絶対にない」→ 強制的に 2 セル以上確保。
        wet_mask = self._ensure_wet_floor(
            wet_mask, site_mask, entrance, wet_bias, ext_map, H, W,
            min_cells=2,
        )

        # ── PUBLIC を region-grow で配置 ─────────────────────────
        # 玄関 + wet ブロックの玄関側端 (= キッチン相当) を 2 シードで展開。
        # これで wet ブロックの一部が自然に PUB に入り WET_PUBLIC_RATIO を
        # 自動的に満たす (キッチン = LDK 側 = PUB)。
        ww = ZONE_WINDOW_WEIGHT[Zone.PUBLIC]
        if pub_target > 0:
            pub_cells = self._grow_public_region(
                H, W, site_mask, entrance, pub_bias, dist_map, ext_map,
                ww, pub_target, wet_mask=wet_mask,
            )
            for r, c in pub_cells:
                zone_grid[r, c] = int(Zone.PUBLIC)

        # 残りはすべて PRIVATE
        for r, c in valid_coords:
            if zone_grid[r, c] == Zone.UNSET:
                zone_grid[r, c] = int(Zone.PRIVATE)

        # ── 飛び地除去 (PRIVATE が分断されている場合に統合) ──────
        zone_grid = self._enforce_connectivity(zone_grid, site_mask, H, W,
                                                wet_mask=wet_mask)

        # ── 1-セル幅フィンガー除去 (両ゾーン共通) ────────────────
        # wet_mask を渡し、wet セル (PRI 属性) は thin 除去対象から外す。
        # wet ブロックは小さいため 2×2 backing を持たないのが自然で、
        # PUB にフリップしてしまうと水回りが崩れる。
        zone_grid = self._thicken_zones(zone_grid, site_mask, entrance,
                                        H, W, pub_target,
                                        wet_mask=wet_mask)
        # thicken 後に再度連結性確認 (稀に PRI 分断が起こる)
        zone_grid = self._enforce_connectivity(zone_grid, site_mask, H, W,
                                                wet_mask=wet_mask)

        # ── キッチンを PUB に組み込む (wet の玄関側 1 セル) ──────
        # thicken 後に実施: wet ∩ PUB は 2×2 backing を持たない可能性が
        # あるため thin 除去で消されないよう最後に上書きする。
        # コアプラン論: キッチンは水回りブロックの一部だが LDK (PUB) 側に
        # 所属する → wet で PUB 本体に最も近いセルを bridge 付き PUB 化。
        self._attach_kitchen_to_pub(zone_grid, site_mask, wet_mask,
                                     entrance, H, W)

        # ── 玄関 PUBLIC ハードガード ──────────────────────────────
        # 矩形探索失敗 or enforce_connectivity の再割当てで玄関が PRIVATE に
        # 倒れても、玄関セルは「問答無用で PUBLIC」。
        # 玄関を PUBLIC 化すると主 PUB ブロックから分離した飛び地になる
        # 場合があるので、最短経路でブリッジセル (PRIVATE → PUBLIC) を作り
        # 連結性を保つ。
        er, ec = entrance
        if (0 <= er < H and 0 <= ec < W and site_mask[er, ec]
                and zone_grid[er, ec] != int(Zone.PUBLIC)):
            zone_grid[er, ec] = int(Zone.PUBLIC)

        # 玄関 PUB が主 PUB と分離していればブリッジ (BFS 最短経路) で連結
        # wet_mask を渡して bridge 経路が wet セルを PUB 化しないように。
        self._bridge_entrance_to_pub(zone_grid, site_mask, entrance, H, W,
                                      wet_mask=wet_mask)
        # 再度連結性確認 (PRI 側が崩れていないか)
        zone_grid = self._enforce_connectivity(zone_grid, site_mask, H, W,
                                                wet_mask=wet_mask)
        # 玄関 PUB が再度倒されていないか念のため保証
        if (0 <= er < H and 0 <= ec < W and site_mask[er, ec]
                and zone_grid[er, ec] != int(Zone.PUBLIC)):
            zone_grid[er, ec] = int(Zone.PUBLIC)

        # wet_mask は既に「水回り先決」フェーズで確定済み (上部参照)。
        # ここでは何もしない。
        # NOTE: pri_floor は aspirational target (pub_target クランプのみ)。
        # 主寝室 min を確保できない PRI は ワンルーム間取り = **ソフト NG**
        # (少数派だが実在)。ハード enforce は NG-3 (水回り privacy) との
        # 衝突を招くため行わない。

        # ── 統計 ─────────────────────────────────────────────────
        count = {z: int((zone_grid == z).sum())
                 for z in [Zone.PUBLIC, Zone.PRIVATE]}
        wet_total  = int(wet_mask.sum())
        wet_in_pub = int((wet_mask & (zone_grid == int(Zone.PUBLIC))).sum())
        wet_in_pri = int((wet_mask & (zone_grid == int(Zone.PRIVATE))).sum())

        # 統計的裏付けの検証指標 (docs D-1 に基づく)
        # - 角接触率  : 外壁 2 辺以上に接触する wet セルの割合 (= コア配置)
        # - 北西寄り  : 水回りブロック重心が敷地中心より北西側にあるか
        wet_corner_n = 0
        for r in range(H):
            for c in range(W):
                if not wet_mask[r, c]:
                    continue
                n = 0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if (not (0 <= nr < H and 0 <= nc < W)
                            or not site_mask[nr, nc]):
                        n += 1
                if n >= 2:
                    wet_corner_n += 1
        if wet_total > 0:
            rs = [r for r in range(H) for c in range(W) if wet_mask[r, c]]
            cs = [c for r in range(H) for c in range(W) if wet_mask[r, c]]
            site_rs = [r for r in range(H) for c in range(W) if site_mask[r, c]]
            site_cs = [c for r in range(H) for c in range(W) if site_mask[r, c]]
            wet_cy = sum(rs) / len(rs)
            wet_cx = sum(cs) / len(cs)
            site_cy = sum(site_rs) / len(site_rs)
            site_cx = sum(site_cs) / len(site_cs)
            # 北西 = r 小さい (北) かつ c 小さい (西) 方向
            nw_bias = (site_cy - wet_cy) + (site_cx - wet_cx)
        else:
            nw_bias = 0.0

        win_total = int(window_mask[site_mask].sum())

        # 厚み検証: 全セル 2x2 backing 持つかをカウント
        def count_thin():
            c = 0
            for r in range(H):
                for cc in range(W):
                    v = int(zone_grid[r, cc])
                    if v not in (int(Zone.PUBLIC), int(Zone.PRIVATE)):
                        continue
                    zmask = (zone_grid == v)
                    if not self._has_2x2_backing(r, cc, zmask, H, W):
                        c += 1
            return c
        thin_remaining = count_thin()

        # 方位到達: PUB が pub_bias 最大側エッジに接触しているか
        # 8 方位評価 (45° 回転時の斜めバイアスにも対応)
        pub_mask = (zone_grid == int(Zone.PUBLIC))

        def _mean_masked(arr, region_mask):
            vals = arr[region_mask & site_mask]
            return float(vals.mean()) if vals.size else 0.0

        # 各方位の「代表領域」(コーナーは 1 セル、辺は 1 行/列)
        r_idx, c_idx = np.indices((H, W))
        regions = {
            "北":   r_idx == 0,
            "南":   r_idx == H - 1,
            "西":   c_idx == 0,
            "東":   c_idx == W - 1,
            "北東": (r_idx == 0)       & (c_idx == W - 1),
            "北西": (r_idx == 0)       & (c_idx == 0),
            "南東": (r_idx == H - 1)   & (c_idx == W - 1),
            "南西": (r_idx == H - 1)   & (c_idx == 0),
        }
        edge_scores  = {k: _mean_masked(pub_bias, m) for k, m in regions.items()}
        bias_edge    = max(edge_scores, key=edge_scores.get)
        edge_reached = bool((pub_mask & regions[bias_edge] & site_mask).any())

        ctx_note = ("適用中" if (site_context is not None
                                and not getattr(site_context, "is_empty", True))
                    else "デフォルト")
        # 粗グリッド 1 cell の実寸（敷地は COARSE×CELL_SIZE×SCALE と解釈）
        from config import CELL_SIZE_M, SCALE, TATAMI_M2
        coarse_cell_m  = CELL_SIZE_M * SCALE
        coarse_cell_m2 = coarse_cell_m ** 2
        site_side_h_m  = H * coarse_cell_m
        site_side_w_m  = W * coarse_cell_m
        site_area_m2   = total_valid * coarse_cell_m2
        stats = {
            "パブリック":     f"{count[Zone.PUBLIC]} (目標 {pub_target})",
            "プライベート":   f"{count[Zone.PRIVATE]} (目標 {pri_target} / 下限 {pri_floor})",
            "薄肉セル":       f"{thin_remaining} (幅2制約)"
                              + (" ✓" if thin_remaining == 0 else " ⚠"),
            "LDK 方位到達":    f"{bias_edge}{'角' if len(bias_edge) == 2 else '壁'}"
                              + (" ✓接触" if edge_reached else " ✗未到達"),
            "SiteContext":    ctx_note,
            "水回りセル数":   wet_total,
            "水回り PUB/PRI": f"{wet_in_pub}/{wet_in_pri}",
            "水回り角接触率":  (f"{wet_corner_n}/{wet_total} "
                               f"({wet_corner_n/wet_total*100:.0f}%)"
                               if wet_total else "0/0"),
            "水回り北西寄り":  f"{nw_bias:+.2f} "
                               + ("✓北西寄り" if nw_bias > 0.3
                                  else "北寄り" if nw_bias > 0
                                  else "南東寄り ⚠"),
            "窓アクセスセル数": win_total,
            "窓アクセス率":     f"{win_total/total_valid*100:.0f}% ({win_total}/{total_valid})"
                                if total_valid else "0%",
            "1セル寸法":       f"{coarse_cell_m:.2f}m ({coarse_cell_m2:.2f}㎡ = {coarse_cell_m2/TATAMI_M2:.2f}畳)",
            "敷地寸法":         f"{site_side_h_m:.1f}×{site_side_w_m:.1f}m "
                                 f"({site_area_m2:.0f}㎡ = {site_area_m2/TATAMI_M2:.0f}畳)",
        }

        return dict(
            grid_type   = "zone_grid",
            zone_grid   = zone_grid,
            wet_mask    = wet_mask,
            window_mask = window_mask,
            site_mask   = site_mask,
            entrance    = entrance,
            coarse_h    = coarse_h,
            coarse_w    = coarse_w,
            stats       = stats,
        )

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _grow_public_region(H, W, site_mask, entrance, pub_bias, dist_map,
                            ext_map, ww, pub_target, wet_mask=None):
        """
        玄関セル起点で 4-連結 region-grow して PUBLIC ゾーンを生成。
        「2×2 ブロック完成ボーナス」と「peak pull」で厚み+方位両立。
        peak pull: pub_bias 最大セルまでの距離が短くなる候補を優先し、
        玄関と反対側に強バイアスがある場合でも PUB がそこまで到達する。

        wet_mask が渡された場合: wet ブロックに隣接する非 wet セルのうち
        玄関に最も近い 1 セルを「キッチン相当の第 2 シード」として初期
        chosen に追加する。これにより PUB が wet ブロックの玄関側端と
        自然に結合し、WET_PUBLIC_RATIO (キッチン = LDK 側) が自動充足。
        Returns: set of (r, c)
        """
        er, ec = entrance
        if not (0 <= er < H and 0 <= ec < W and site_mask[er, ec]):
            return set()

        # pub_bias 最大セル (site_mask 内)
        masked = np.where(site_mask, pub_bias, -np.inf)
        peak_idx = np.unravel_index(np.argmax(masked), masked.shape)
        pr, pc = int(peak_idx[0]), int(peak_idx[1])
        peak_dist_entrance = abs(pr - er) + abs(pc - ec)
        # 玄関とピークが grid 対角の一定割合以上離れていれば pull 発動
        pull_threshold = (H + W) * PUB_PEAK_PULL_THRESHOLD_RATIO
        use_pull = peak_dist_entrance >= pull_threshold

        # 重み (config で一元管理)
        wc = PUB_GROW_WEIGHTS
        W_BIAS, W_DIST, W_WIN = wc["bias"], wc["dist"], wc["window"]
        W_COMPACT, W_PERIM    = wc["compact"], wc["perim"]
        W_2X2                 = wc["block_2x2"]
        W_PEAK_PULL           = wc["peak_pull"] if use_pull else 0.0
        # peak 「到達」判定も grid スケール比例
        peak_reach_dist       = max(1, int((H + W) * 0.08))

        def nbrs(r, c):
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]:
                    yield nr, nc

        has_wet = wet_mask is not None and bool(wet_mask.any())

        # wet セルは "通り抜け可だが最終 PUB にはしない" 方式に変更。
        # 理由: 玄関が wet に完全に囲まれる敷地 (凸字 × 玄関北 等) では
        # frontier が即枯渇して PUB が 1 セルで終わる問題が発生。
        # wet を通り抜けできれば PUB が敷地全体に展開できる。
        # pub_target カウントは非 wet セル数で判定、返り値も wet 除外。
        chosen: set = {(er, ec)}
        frontier: set = set(nbrs(er, ec))

        def nonwet_count(s):
            if not has_wet:
                return len(s)
            return sum(1 for (r, c) in s if not wet_mask[r, c])

        def _count_2x2_completions(cell, chosen_set):
            """cell を加えた時に完成する 2×2 ブロック数 (0〜4)"""
            r, c = cell
            cnt = 0
            for dr, dc in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
                ok = True
                for i in (0, 1):
                    for j in (0, 1):
                        br, bc = r + dr + i, c + dc + j
                        if not (0 <= br < H and 0 <= bc < W and site_mask[br, bc]):
                            ok = False; break
                        if (br, bc) != cell and (br, bc) not in chosen_set:
                            ok = False; break
                    if not ok:
                        break
                if ok:
                    cnt += 1
            return cnt

        def score(cell):
            r, c = cell
            nbr_chosen = sum(1 for nb in nbrs(r, c) if nb in chosen)
            base = (
                W_BIAS    * float(pub_bias[r, c])
              + W_DIST    * float(dist_map[r, c])
              + W_WIN     * float(ext_map[r, c] * ww)
              + W_COMPACT * (nbr_chosen / 4.0)
              - W_PERIM   * ((4 - nbr_chosen) / 4.0)
              + W_2X2     * _count_2x2_completions(cell, chosen)
            )
            # peak pull: 現 chosen 最小ピーク距離を縮める候補を加点
            if W_PEAK_PULL > 0 and not peak_reached[0]:
                cur_min = min(abs(cr - pr) + abs(cc - pc) for cr, cc in chosen)
                new_d = abs(r - pr) + abs(c - pc)
                if new_d < cur_min:
                    base += W_PEAK_PULL * (cur_min - new_d) / (H + W)
            return base

        # peak_reached はミュータブルなフラグ (cell 追加で更新)
        peak_reached = [False]

        while nonwet_count(chosen) < pub_target and frontier:
            nxt = max(frontier, key=score)
            frontier.discard(nxt)
            chosen.add(nxt)
            if (abs(nxt[0] - pr) + abs(nxt[1] - pc)) <= peak_reach_dist:
                peak_reached[0] = True
            for nb in nbrs(*nxt):
                if nb not in chosen:
                    frontier.add(nb)
        # wet セルを PUB から除外して返す (wet は PRI overlay のまま)
        if has_wet:
            return {c for c in chosen if not wet_mask[c[0], c[1]]}
        return chosen

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _thicken_wet_mask(wet_mask: np.ndarray, site_mask: np.ndarray,
                          H: int, W: int) -> np.ndarray:
        """
        水回りオーバーレイの薄肉除去。セル総数を保つため、wet 内の
        thin セル (2x2 backing なし) を 1 つ削って、wet 外で 2x2 backing
        が確立する「追加候補セル」を 1 つ足す swap を繰り返す。
        swap 候補が無ければ単純削除 (セル総数 < 目標 になる)。
        """
        wm = wet_mask.copy()
        nbr_dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))

        def thin_in_wet():
            out = []
            for r in range(H):
                for c in range(W):
                    if not wm[r, c]:
                        continue
                    if not Phase03Zoning._has_2x2_backing(r, c, wm, H, W):
                        out.append((r, c))
            return out

        def candidate_additions():
            """wet に追加すると 2x2 backing が成立する wet 外セル"""
            out = []
            for r in range(H):
                for c in range(W):
                    if wm[r, c] or not site_mask[r, c]:
                        continue
                    wm[r, c] = True
                    if Phase03Zoning._has_2x2_backing(r, c, wm, H, W):
                        # 既存 wet セルとの連結性: 追加セルが wet に隣接
                        connected = any(
                            0 <= r + dr < H and 0 <= c + dc < W
                            and wm[r + dr, c + dc]
                            for dr, dc in nbr_dirs
                        )
                        if connected:
                            out.append((r, c))
                    wm[r, c] = False
            return out

        def total_thin_count():
            return len(thin_in_wet())

        # 水回り総セル数が 4 未満なら 2x2 backing 物理的に不可能
        # → thicken 処理自体をスキップして元の形状を維持
        if int(wm.sum()) < 4:
            return wm

        for _ in range(12):
            thins = thin_in_wet()
            if not thins:
                break
            cand = candidate_additions()
            base = len(thins)
            best_pair = None
            best_thin = base
            # 全 (thin, cand) ペアを試行し thin 最小の swap を採用
            for t in thins:
                for a in cand:
                    if t == a:
                        continue
                    wm[t[0], t[1]] = False
                    wm[a[0], a[1]] = True
                    cnt = total_thin_count()
                    if cnt < best_thin:
                        best_thin = cnt; best_pair = (t, a)
                    wm[t[0], t[1]] = True
                    wm[a[0], a[1]] = False
                    if best_thin == 0:
                        break
                if best_thin == 0:
                    break
            if best_pair is not None:
                (tr, tc), (ar, ac) = best_pair
                wm[tr, tc] = False
                wm[ar, ac] = True
            else:
                # 改善 swap 無し & 全セル thin → 削除すると水回り消滅するので停止
                if len(thins) >= int(wm.sum()):
                    break
                # 改善 swap 無し & 一部が thin → 単純削除で整形継続
                r, c = thins[0]
                wm[r, c] = False
        return wm

    @staticmethod
    def _has_2x2_backing(r, c, mask, H, W):
        """(r,c) を含む 2×2 ブロックで 4 セル全てが mask=True になるものが存在するか。"""
        for dr, dc in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
            ok = True
            for i in (0, 1):
                for j in (0, 1):
                    br, bc = r + dr + i, c + dc + j
                    if not (0 <= br < H and 0 <= bc < W and mask[br, bc]):
                        ok = False; break
                if not ok:
                    break
            if ok:
                return True
        return False

    @staticmethod
    def _thicken_zones(zone_grid, site_mask, entrance, H, W, pub_target,
                       wet_mask=None):
        """
        幅 1 セルのフィンガー・通路を両ゾーン共通で除去する後処理。

        判定: セルが自ゾーン内で「2×2 backing」を持たない = 1-wide
        （どの 2×2 ブロックも自ゾーンで完全に埋まらない）

        フリップ: 1-wide セルを反対ゾーンに変換。target 逸脱を抑えるため
        PUB / PRI の thin 数に応じて flip 方向を制御。玄関は保護。
        最大 8 反復、各反復で 1 セルずつフリップして発振回避。
        """
        er, ec = entrance
        zg = zone_grid.copy()

        def thin_cells_of(val):
            mask = (zg == val)
            out = []
            for r in range(H):
                for c in range(W):
                    if not mask[r, c]:
                        continue
                    if (r, c) == (er, ec) and val == int(Zone.PUBLIC):
                        continue
                    # wet セルは thin 除去から保護 (水回りコアを保持)
                    if wet_mask is not None and wet_mask[r, c]:
                        continue
                    if not Phase03Zoning._has_2x2_backing(r, c, mask, H, W):
                        out.append((r, c))
            return out

        # ── Pass 1: 単セル flip で target 逸脱方向に解消 ────────
        for _ in range(12):
            pub_thin = thin_cells_of(int(Zone.PUBLIC))
            pri_thin = thin_cells_of(int(Zone.PRIVATE))
            if not pub_thin and not pri_thin:
                break
            pub_count = int((zg == int(Zone.PUBLIC)).sum())
            changed = False
            if pub_count > pub_target and pub_thin:
                r, c = pub_thin[0]
                zg[r, c] = int(Zone.PRIVATE); changed = True
            elif pub_count < pub_target and pri_thin:
                r, c = pri_thin[0]
                zg[r, c] = int(Zone.PUBLIC); changed = True
            if not changed:
                break

        # ── Pass 2: thin strip 一括 flip (target 保存) ──────────
        # thin cells を連結成分（strip）にまとめて処理。
        # strip 全体を反対ゾーンに昇格し、他ゾーンから同数のセルを降格。
        def count_thin():
            return (len(thin_cells_of(int(Zone.PUBLIC)))
                  + len(thin_cells_of(int(Zone.PRIVATE))))

        def strips_of(val):
            cells = set(thin_cells_of(val))
            seen = set()
            result = []
            for cell in list(cells):
                if cell in seen:
                    continue
                comp = []
                q = deque([cell])
                seen.add(cell)
                while q:
                    r, c = q.popleft()
                    comp.append((r, c))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nb = (r + dr, c + dc)
                        if nb in cells and nb not in seen:
                            seen.add(nb); q.append(nb)
                result.append(comp)
            return result

        from itertools import combinations

        for _ in range(6):
            if count_thin() == 0:
                break
            improved = False
            for val, other in ((int(Zone.PRIVATE), int(Zone.PUBLIC)),
                               (int(Zone.PUBLIC), int(Zone.PRIVATE))):
                for strip in sorted(strips_of(val), key=len):
                    n = len(strip)
                    # donor 候補: other ゾーンの内部セル (玄関除く、2×2 backed)
                    # wet セルは水回り保護のため donor から除外 (PUB flip 防止)
                    donors = []
                    other_mask = (zg == other)
                    for r in range(H):
                        for c in range(W):
                            if not other_mask[r, c]:
                                continue
                            if (r, c) == (er, ec) and other == int(Zone.PUBLIC):
                                continue
                            if wet_mask is not None and wet_mask[r, c]:
                                continue
                            if Phase03Zoning._has_2x2_backing(r, c, other_mask, H, W):
                                donors.append((r, c))
                    if len(donors) < n:
                        continue
                    # strip 昇格は確定、donor は n 個の組合せを全探索
                    before = count_thin()
                    for r, c in strip:
                        zg[r, c] = other

                    best_combo = None
                    best_after = before
                    # 組合せ爆発抑制: donor が多すぎる時は先頭 12 個に限定
                    donors_for_combo = donors if len(donors) <= 12 else donors[:12]
                    for combo in combinations(donors_for_combo, n):
                        for r, c in combo:
                            zg[r, c] = val
                        after = count_thin()
                        if after < best_after:
                            best_after = after; best_combo = combo
                        for r, c in combo:
                            zg[r, c] = other
                        if best_after == 0:
                            break

                    if best_combo is not None:
                        for r, c in best_combo:
                            zg[r, c] = val
                        improved = True
                        break
                    # revert strip 昇格
                    for r, c in strip:
                        zg[r, c] = val
                if improved:
                    break
            if not improved:
                break
        return zg

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _build_wet_mask(site_mask, ext_map, wet_dir_score,
                        total_valid, H, W, entrance=None, program_area=None):
        """
        水回りセルを 1 つの連結ブロックとして **ゾーン未確定段階で** 生成する。

        日本戸建統計 (docs/japanese_house_stats.md D-1) の 5 要因を反映:
          1. 集約 (コアプラン)     : 1 連結ブロック
          2. 南面譲渡              : WET_DIRECTION_STATS の方位バイアス
          3. 2 面外壁 (換気採光)   : corner 乗数 (角セルで score ×1.8)
          4. 鬼門回避              : 北東低値も direction stats に内包
          5. 隣室干渉削減          : corner + aspect ペナルティで角寄せ

        「水回り先決」方式 → PUB/PRI 比率制約は Phase 3 の PUB grow 段階で
        「wet ブロックの玄関側端を PUB seed に加える」ことで事後的に達成。
        """
        from config import CELL_SIZE_M as _CS, SCALE as _SC
        wet_total = compute_wet_target_cells(total_valid, _CS * _SC, program_area)

        # 玄関セルは土間直上=PUB 側確定なので wet 候補から除外
        entrance_cell = None
        if entrance is not None:
            er0, ec0 = entrance
            if 0 <= er0 < H and 0 <= ec0 < W and site_mask[er0, ec0]:
                entrance_cell = (int(er0), int(ec0))
        all_cells = {(r, c) for r in range(H) for c in range(W)
                     if site_mask[r, c] and (r, c) != entrance_cell}
        if not all_cells:
            return np.zeros((H, W), dtype=bool)

        # 外壁接触辺数 (0〜4): 敷地外に接する辺の数。2 以上 = 角セル
        def edge_count(r, c):
            n = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W) or not site_mask[nr, nc]:
                    n += 1
            return n

        W_DIR     = WET_SCORE_WEIGHTS["direction"]
        W_EXT     = WET_SCORE_WEIGHTS["exterior"]
        W_CM2     = WET_SCORE_WEIGHTS["corner_mult_2"]
        W_CM1     = WET_SCORE_WEIGHTS["corner_mult_1"]
        W_AR_PEN  = WET_SCORE_WEIGHTS["aspect_pen"]

        # 乗算型 site_score:
        #   base = direction * W_DIR + ext * W_EXT
        #   site_score = base × corner_mult
        # これで方位が南寄りなら「南の角」が top、北寄りなら「北の角」が top に。
        # SiteContext による方位分布変化が角選択にそのまま反映される。
        def site_score(r, c):
            dir_v = float(wet_dir_score[r, c])
            ext_v = float(ext_map[r, c])
            ec = edge_count(r, c)
            base = W_DIR * dir_v + W_EXT * ext_v
            if ec >= 2:
                mult = W_CM2
            elif ec == 1:
                mult = W_CM1
            else:
                mult = 1.0
            return base * mult

        # ── シード選択 ──────────────────────────────────────────
        # docs D-1 の核: 水回りブロックは「敷地角 + 方位バイアス top」から始める。
        # 優先順: (a) 敷地角セル (2 辺接触) > (b) 外壁接触セル > (c) 任意
        # 方位 stats が SiteContext で動けば、top 角もそれに追随する (乗算型)。
        corner_pool = [rc for rc in all_cells if edge_count(*rc) >= 2]
        edge_pool   = [rc for rc in all_cells if edge_count(*rc) >= 1]
        seed_pool = corner_pool or edge_pool or list(all_cells)
        seed = max(seed_pool, key=lambda rc: site_score(*rc))

        chosen = {seed}
        frontier = set()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nb = (seed[0] + dr, seed[1] + dc)
            if nb in all_cells:
                frontier.add(nb)

        def aspect_of(cells_set):
            """bbox のアスペクト比 (>=1.0)。"""
            if not cells_set:
                return 1.0
            rs = [r for r, _ in cells_set]
            cs = [c for _, c in cells_set]
            h = max(rs) - min(rs) + 1
            w = max(cs) - min(cs) + 1
            return max(h, w) / max(min(h, w), 1)

        def score(rc, chosen_set):
            base = site_score(*rc)
            ar_after = aspect_of(chosen_set | {rc})
            ar_pen = max(0.0, ar_after - 1.5) * W_AR_PEN
            return base - ar_pen

        while len(chosen) < wet_total and frontier:
            nxt = max(frontier, key=lambda rc: score(rc, chosen))
            frontier.discard(nxt)
            chosen.add(nxt)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nb = (nxt[0] + dr, nxt[1] + dc)
                if nb in all_cells and nb not in chosen:
                    frontier.add(nb)

        wet_mask = np.zeros((H, W), dtype=bool)
        for r, c in chosen:
            wet_mask[r, c] = True
        return wet_mask

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _ensure_wet_floor(wet_mask, site_mask, entrance, wet_dir_score,
                          ext_map, H, W, min_cells=2):
        """ハード制約: 水回りセル数 ≥ min_cells を強制する。
        1セル水回り (≒3㎡) は BATH+TOILET 不成立 = 統計的に存在しない。
        現 wet に 4-連結で隣接し、かつ玄関以外の敷地内セルを score 順に追加する。"""
        if int(wet_mask.sum()) >= min_cells:
            return wet_mask
        er, ec = entrance if entrance is not None else (-1, -1)
        wm = wet_mask.copy()

        def score(r, c):
            # wet 優先スコアと同じ (方位 stats + 外壁ボーナス)
            return float(wet_dir_score[r, c]) * 2.0 + float(ext_map[r, c]) * 0.5

        # wet が空の場合は seed を 1 つ作る (敷地コーナー優先)
        while int(wm.sum()) < min_cells:
            if not wm.any():
                cand = [(r, c) for r in range(H) for c in range(W)
                        if site_mask[r, c] and (r, c) != (er, ec)]
            else:
                cand_set = set()
                for r in range(H):
                    for c in range(W):
                        if not wm[r, c]:
                            continue
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = r + dr, c + dc
                            if (0 <= nr < H and 0 <= nc < W
                                    and site_mask[nr, nc] and not wm[nr, nc]
                                    and (nr, nc) != (er, ec)):
                                cand_set.add((nr, nc))
                cand = list(cand_set)
            if not cand:
                break  # 物理的に不可能 (極小敷地 2セルで玄関除外後 1 以下)
            r, c = max(cand, key=lambda rc: score(*rc))
            wm[r, c] = True
        return wm

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _attach_kitchen_to_pub(zone_grid: np.ndarray, site_mask: np.ndarray,
                                wet_mask: np.ndarray, entrance,
                                H: int, W: int) -> None:
        """
        水回りブロックの「玄関側 1 セル」をキッチンとして PUB に併合する。

        手順:
          1. PUB 本体から BFS で最も早く到達する wet セルを見つける
          2. BFS 経路上の PRI セルを PUB 化 (bridge)
          3. ターゲット wet セルも PUB 化
        既存の _bridge_entrance_to_pub と同型のアルゴリズム。
        """
        if not bool(wet_mask.any()):
            return
        PUB = int(Zone.PUBLIC)
        pub_mask = (zone_grid == PUB)
        if not pub_mask.any():
            return

        # PUB 本体から BFS。wet セルに最初に到達した地点をキッチンにする。
        from collections import deque
        parent = {}
        visited = np.zeros((H, W), dtype=bool)
        q = deque()
        for (r, c) in zip(*np.where(pub_mask)):
            q.append((int(r), int(c)))
            visited[r, c] = True
        target = None
        while q and target is None:
            cr, cc = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if not site_mask[nr, nc] or visited[nr, nc]:
                    continue
                visited[nr, nc] = True
                parent[(nr, nc)] = (cr, cc)
                if wet_mask[nr, nc]:
                    target = (nr, nc)
                    break
                q.append((nr, nc))
        if target is None:
            return
        # 経路を復元: target → ... → PUB 本体。
        # 中間 PRI セルは最大 1 個まで PUB 化 (キッチン〜LDK 間の狭間通路)。
        # それ以上離れている wet は attach skip (統計: wet が LDK から
        # 大きく離れたプランは少数派 = 再現しない)。
        path = []
        node = target
        while node is not None and not pub_mask[node[0], node[1]]:
            path.append(node)
            node = parent.get(node)
        intermediates = [n for n in path if not wet_mask[n[0], n[1]]]
        wet_in_path = sum(1 for n in path if wet_mask[n[0], n[1]])
        # 許容: wet 1 個 (target) + 中間 PRI 最大 1 個まで
        if len(intermediates) > 1 or wet_in_path > 1:
            return
        for n in path:
            zone_grid[n[0], n[1]] = PUB

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _bridge_entrance_to_pub(zone_grid: np.ndarray, site_mask: np.ndarray,
                                entrance, H: int, W: int,
                                wet_mask: np.ndarray | None = None) -> None:
        """玄関セルが主 PUBLIC ブロックと分離している場合、BFS 最短経路で
        中間 PRIVATE セルを PUBLIC 化してブリッジする (in-place)。
        wet_mask 指定時: 経路上の wet セルは PUB 化しない (PRI overlay として残す)。
        """
        from collections import deque
        er, ec = entrance
        if not (0 <= er < H and 0 <= ec < W and site_mask[er, ec]):
            return
        PUB = int(Zone.PUBLIC)
        # 玄関セルから 4-連結で到達できる PUB セル成分
        seen = np.zeros((H, W), dtype=bool)
        q = deque([(er, ec)]); seen[er, ec] = True
        while q:
            cr, cc = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if (0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]
                        and not seen[nr, nc] and zone_grid[nr, nc] == PUB):
                    seen[nr, nc] = True
                    q.append((nr, nc))
        entrance_pub_size = int(seen.sum())
        total_pub = int((zone_grid == PUB).sum())
        if entrance_pub_size == total_pub:
            return  # 既に全 PUB が玄関から到達可 (分離なし)
        # 主 PUB ブロック (玄関側以外) を特定し、そこへの BFS 最短経路を確保
        other_pub = (zone_grid == PUB) & ~seen
        if not other_pub.any():
            return
        # 玄関側 PUB から敷地内全セル (PRI 許容) を BFS、other_pub に到達した経路を辿って PUB 化
        parent = {}
        visited = np.zeros((H, W), dtype=bool)
        q = deque()
        for (r, c) in zip(*np.where(seen)):
            q.append((int(r), int(c)))
            visited[r, c] = True
        reached = None
        while q and reached is None:
            cr, cc = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if (0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]
                        and not visited[nr, nc]):
                    visited[nr, nc] = True
                    parent[(nr, nc)] = (cr, cc)
                    if other_pub[nr, nc]:
                        reached = (nr, nc)
                        break
                    q.append((nr, nc))
        if reached is None:
            return
        # reached から玄関側 PUB に戻る経路を復元 (PRI → PUB に変換予定)
        # wet セルは PUB 化せず overlay として残す。
        path_nodes = []
        node = parent.get(reached)
        while node is not None and not seen[node[0], node[1]]:
            path_nodes.append(node)
            node = parent.get(node)
        # 中間 PRI セル (wet 除く) の上限: grid の短辺 × 0.5 (最低 2)
        # 長距離ブリッジで PRI が過剰に削られるのを防ぐ。玄関を PUB にする
        # ハード制約は維持するが、bridge が現実的でない場合は諦めて玄関単独
        # PUBLIC のまま (飛び地) にする。Phase 9 (修復) が後で救済する余地。
        mid_pri = [n for n in path_nodes
                   if (wet_mask is None or not wet_mask[n[0], n[1]])]
        max_bridge = max(2, int(min(H, W) * 0.5))
        if len(mid_pri) > max_bridge:
            return
        for n in path_nodes:
            if wet_mask is None or not wet_mask[n[0], n[1]]:
                zone_grid[n[0], n[1]] = PUB

    @staticmethod
    def _enforce_connectivity(zone_grid: np.ndarray, site_mask: np.ndarray,
                              H: int, W: int,
                              wet_mask: np.ndarray | None = None) -> np.ndarray:
        """各ゾーン (PUBLIC / PRIVATE) を 4-連結の最大成分のみ残し、
        飛び地は最も多く隣接する他ゾーンに再割当する。
        wet_mask 指定時: wet セルは飛び地判定・reassign 対象から除外 (水回り保護)。
        """
        target_zones = [int(Zone.PUBLIC), int(Zone.PRIVATE)]
        zg = zone_grid.copy()
        for _ in range(5):
            changed = False
            for z in target_zones:
                comps = Phase03Zoning._connected_components(zg, z, H, W)
                if len(comps) <= 1:
                    continue
                # wet セルだけで構成された成分も「保護対象」として再割当しない
                comps.sort(key=len, reverse=True)
                for comp in comps[1:]:
                    if wet_mask is not None and all(
                            wet_mask[r, c] for (r, c) in comp):
                        continue
                    Phase03Zoning._reassign_island(zg, comp, z, target_zones,
                                                   site_mask, H, W,
                                                   wet_mask=wet_mask)
                    changed = True
            if not changed:
                break
        return zg

    @staticmethod
    def _connected_components(zg: np.ndarray, val: int, H: int, W: int):
        seen = np.zeros((H, W), dtype=bool)
        comps = []
        for r in range(H):
            for c in range(W):
                if zg[r, c] != val or seen[r, c]:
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
                                and zg[nr, nc] == val and not seen[nr, nc]):
                            seen[nr, nc] = True
                            q.append((nr, nc))
                comps.append(comp)
        return comps

    @staticmethod
    def _reassign_island(zg, island, own_val, target_zones, site_mask, H, W,
                         wet_mask=None):
        """飛び地を隣接最頻ゾーンに再割当。wet セルは個別保護 (zone 変更しない)。"""
        neighbor_counts = Counter()
        for r, c in island:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if not site_mask[nr, nc]:
                    continue
                v = int(zg[nr, nc])
                if v == own_val or v not in target_zones:
                    continue
                neighbor_counts[v] += 1
        if neighbor_counts:
            new_val = neighbor_counts.most_common(1)[0][0]
        else:
            # PUBLIC ↔ PRIVATE の片方しか無い場合は反対側へ
            new_val = int(Zone.PRIVATE) if own_val == int(Zone.PUBLIC) \
                      else int(Zone.PUBLIC)
        for r, c in island:
            # wet セルは保護 (水回りの PRI overlay 属性を維持)
            if wet_mask is not None and wet_mask[r, c]:
                continue
            zg[r, c] = new_val

"""
Phase 5: 部屋配置（細グリッド）

部屋タイプ別の方位統計バイアス (ROOM_DIRECTION_STATS) を seed 選定に
使い、「主寝室は東/南東、浴室トイレは北/北西、LDK は南」など
日本住宅統計に即した配置を実現する。

配置順: 玄関 → 水回り → パブリック (LDK) → プライベート (寝室)
各部屋面積は DEFAULT_ROOM_PROGRAM に従い、大きいものから優先。

アルゴリズム:
  Step 1: 各部屋の seed 1 セルを方位統計 × 外壁接触で選定
  Step 2: multi-source BFS (Voronoi 風拡張) で同時成長
          制約: 同ゾーン / max_cells / aspect_ratio ≤ aspect_limit
  Step 3: 残余セルを隣接同ゾーン部屋に最小違反コストで吸収
"""
from __future__ import annotations
from collections import deque
from typing import List, Tuple, Dict, Any
import numpy as np
from .base import BasePhase
from config import (
    Zone, RoomType, ROOM_COLOR, ROOM_NAME, ZONE_NAME,
    DEFAULT_ROOM_PROGRAM, ASPECT_RATIO_LIMIT, CELL_SIZE_M, TATAMI_M2,
    ROOM_DIRECTION_STATS,
)

WET_ROOM_TYPES = {int(RoomType.BATH), int(RoomType.TOILET)}


class Phase05RoomPlacement(BasePhase):
    phase_num = 5
    name = "部屋配置"

    def execute(self, inputs: dict) -> dict:
        zone_grid:   np.ndarray = inputs["zone_grid"]
        site_mask:   np.ndarray = inputs["site_mask"]
        window_mask: np.ndarray = inputs["window_mask"]
        wet_mask:    np.ndarray = inputs.get("wet_mask",
                                              np.zeros_like(site_mask, dtype=bool))
        entrance:    tuple      = inputs["entrance"]
        fine_h:      int        = inputs["fine_h"]
        fine_w:      int        = inputs["fine_w"]
        cell_size_m: float      = inputs.get("cell_size_m", CELL_SIZE_M)
        room_program             = inputs.get("room_program", DEFAULT_ROOM_PROGRAM)
        aspect_limit: float     = inputs.get("aspect_ratio_limit", ASPECT_RATIO_LIMIT)
        # soft_zone=True のとき、zone_grid / wet_mask はハード制約ではなく
        # seed スコアの弱バイアスとして扱う。BFS・吸収もゾーンを無視する。
        # Phase 8 (GA) が Phase 3 マスクをソフトペナルティとして使う経路向け。
        soft_zone:   bool       = inputs.get("soft_zone", False)

        # 事前計算マップ (Phase 4 でアップスケール済み)
        south_map = inputs.get("south_map", np.zeros((fine_h, fine_w)))
        dist_map  = inputs.get("dist_map",  np.zeros((fine_h, fine_w)))
        dir_maps  = inputs.get("dir_maps", None)

        H, W = fine_h, fine_w
        room_grid    = np.zeros((H, W), dtype=np.int8)
        room_id_grid = np.zeros((H, W), dtype=np.int16)
        placed_rooms: List[Dict[str, Any]] = []

        # ── 配置順: 玄関 → 水回り → パブリック → プライベート ─────
        # 根拠:
        #  ① 玄関: ドア座標は Phase 4 で確定済、他部屋の制約条件
        #  ② 水回り: 北/北西統計が強く、seed 位置の自由度が低いので先取り
        #  ③ LDK: 最大部屋、南一等地を確保
        #  ④ 寝室: 残余で方位微調整
        def priority(prog):
            rtype, _, max_cells, zone = prog[:4]
            if int(rtype) == int(RoomType.ENTRANCE):
                cat = 0
            elif int(rtype) in WET_ROOM_TYPES:
                cat = 1
            elif int(zone) == int(Zone.PUBLIC):
                cat = 2
            else:
                cat = 3
            return (cat, -max_cells)
        sorted_prog = sorted(room_program, key=priority)

        # ── 容量チェック: ゾーン min 合計 > ゾーンセル数 なら超過ゾーンの
        # 部屋を 1 件除外。drop 優先度 (削りやすい順):
        #   1. EXTRA 寝室 (子供部屋 = BEDROOM の小さい min) を先に drop
        #   2. 主寝室 (BEDROOM 最大 min) は最後の手段
        #   3. BATH/TOILET は core 必須 = drop 禁止 (循環脱出のため最後)
        #   4. LDK (LIVING) も核なので drop 禁止
        # 課題 1: Phase 3 PRI 不足時に主寝室を Phase 5 で drop していた
        # (L字 north 等) → 主寝室を保護し子供部屋から削るよう修正。
        from config import RoomType as _RT
        # 絶対保護 (drop 禁止): BATH/TOILET/LIVING/ENTRANCE は核必須。
        # BEDROOM は「主寝室 1 件」を保護、それ以外 (子供部屋等) は drop 可。
        # 課題 1 (2026-04-21): Phase 3 PRI 不足で全 BEDROOM が drop されていた
        # 回帰を防ぎつつ、過剰寝室による NG-1 (寝室通路化) も避ける。
        _NEVER_DROP = {int(_RT.BATH), int(_RT.TOILET),
                       int(_RT.LIVING), int(_RT.ENTRANCE)}

        pub_cells = int(((zone_grid == int(Zone.PUBLIC)) & site_mask).sum())
        pri_cells = int(((zone_grid == int(Zone.PRIVATE)) & site_mask).sum())
        dropped_rooms: List = []
        for _safety_iter in range(20):  # 無限ループ防止
            pub_min = sum(int(p[1]) for p in sorted_prog if int(p[3]) == int(Zone.PUBLIC))
            pri_min = sum(int(p[1]) for p in sorted_prog if int(p[3]) == int(Zone.PRIVATE))
            pub_over = pub_min > pub_cells
            pri_over = pri_min > pri_cells
            if not (pub_over or pri_over):
                break
            target_zone = int(Zone.PRIVATE) if pri_over else int(Zone.PUBLIC)
            # BEDROOM の中で最大 min = 主寝室 (1 件保護)
            bedroom_mins = [int(p[1]) for p in sorted_prog
                            if int(p[0]) == int(_RT.BEDROOM)
                            and int(p[3]) == target_zone]
            primary_bd_min = max(bedroom_mins) if bedroom_mins else 0
            primary_protected = False  # 主寝室 1 件保護フラグ

            def _can_drop(prog):
                rtype = int(prog[0])
                if rtype in _NEVER_DROP:
                    return False
                if rtype == int(_RT.BEDROOM):
                    nonlocal primary_protected
                    if int(prog[1]) >= primary_bd_min and not primary_protected:
                        return False  # 主寝室 1 件保護
                return True

            # drop 順: 子供部屋 (BEDROOM 小 min) を先、その後 主寝室は保護
            candidates = [(i, p) for i, p in enumerate(sorted_prog)
                          if int(p[3]) == target_zone and _can_drop(p)]
            if not candidates:
                # 保護対象のみ残存 = drop 不可。配置で min 違反を許容。
                break
            # 同 zone 内: BEDROOM の小 min 優先 (子供部屋から)
            def _drop_priority(prog):
                rtype = int(prog[0])
                mn = int(prog[1])
                if rtype == int(_RT.BEDROOM):
                    return (-mn, 1)  # 小さい子供部屋から
                return (0, 0)
            candidates.sort(key=lambda ip: _drop_priority(ip[1]), reverse=True)
            removed_idx = candidates[0][0]
            dropped_rooms.append(sorted_prog.pop(removed_idx))

        # ── Step 1: seed 配置 (方位統計 + 外壁接触) ────────────────
        # placed_seeds: [(r, c, min_cells)] — 必要距離計算のため min_cells を保持
        placed_seeds: List[Tuple[int, int, int]] = []
        for room_idx, prog in enumerate(sorted_prog):
            rtype, min_cells, max_cells, zone = prog[:4]
            min_cells = int(min_cells); max_cells = int(max_cells)
            room_max_ar = float(prog[5]) if len(prog) >= 6 else aspect_limit
            room_id = room_idx + 1
            is_wet = int(rtype) in WET_ROOM_TYPES

            if int(rtype) == int(RoomType.ENTRANCE):
                er, ec = entrance
                entrance_zone_ok = soft_zone or zone_grid[er, ec] == zone
                if (0 <= er < H and 0 <= ec < W and site_mask[er, ec]
                        and entrance_zone_ok
                        and room_grid[er, ec] == 0):
                    seed = (er, ec)
                else:
                    seed = self._pick_seed(
                        zone_grid, room_grid, site_mask, window_mask,
                        south_map, dist_map, dir_maps, wet_mask, is_wet,
                        placed_seeds, zone, int(rtype), H, W,
                        soft_zone=soft_zone, own_min_cells=min_cells,
                    )
            else:
                seed = self._pick_seed(
                    zone_grid, room_grid, site_mask, window_mask,
                    south_map, dist_map, dir_maps, wet_mask, is_wet,
                    placed_seeds, zone, int(rtype), H, W,
                    soft_zone=soft_zone, own_min_cells=min_cells,
                )
            if seed is None:
                continue
            placed_seeds.append((seed[0], seed[1], min_cells))
            r, c = seed
            room_grid[r, c]    = int(rtype)
            room_id_grid[r, c] = room_id
            placed_rooms.append(dict(
                room_id    = room_id,
                room_type  = int(rtype),
                room_name  = ROOM_NAME.get(rtype, str(rtype)),
                room_color = ROOM_COLOR.get(rtype, "#888"),
                cells      = [seed],
                area_m2    = round(cell_size_m ** 2, 1),
                seed       = seed,
                zone       = int(zone),
                min_cells  = min_cells,
                max_cells  = max_cells,
                max_ar     = room_max_ar,
            ))

        # ── Step 2: multi-source BFS (Voronoi 風拡張) ──────────────
        # 全部屋が同時展開で近接セルを奪い合う。wet_mask の尊重は
        # seed 配置時点でのみ行い、拡張段階では公平競争とする。
        self._voronoi_expand(
            placed_rooms, room_grid, room_id_grid,
            zone_grid, site_mask, H, W, aspect_limit=aspect_limit,
            soft_zone=soft_zone, program=room_program,
        )
        # ── Step 3: 残余セル吸収 ──────────────────────────────────
        self._absorb_remaining(
            placed_rooms, room_grid, room_id_grid,
            zone_grid, site_mask, H, W, aspect_limit=aspect_limit,
            soft_zone=soft_zone, program=room_program,
        )

        # ── 統計 ─────────────────────────────────────────────────
        cell_m2 = cell_size_m ** 2
        n_assigned = int((room_grid != 0).sum())
        n_site     = int(site_mask.sum())
        fill_rate  = (n_assigned / n_site * 100) if n_site else 0.0

        placed_ids = {r["room_id"] for r in placed_rooms}
        unplaced = [p for idx, p in enumerate(sorted_prog)
                    if (idx + 1) not in placed_ids]

        n_real_rooms = sum(1 for r in placed_rooms
                           if r["room_type"] != int(RoomType.STORAGE))
        avg_area_m2 = (
            sum(r["area_m2"] for r in placed_rooms) / len(placed_rooms)
            if placed_rooms else 0.0
        )

        # 方位適合度: 各部屋の cells の平均 dir_maps 値を、
        # その部屋の ROOM_DIRECTION_STATS 分布で重み付け平均したもの
        dir_fit = self._compute_direction_fit(placed_rooms, dir_maps, H, W)

        # 薄肉部屋数: 部屋セルのうち 2x2 backing を持たないセル > 0 の部屋
        thin_rooms = self._count_thin_rooms(placed_rooms, room_id_grid, H, W)

        stats = {
            "配置部屋数":   f"{n_real_rooms} / {len(sorted_prog)}"
                           + (f"  (容量超過で {len(dropped_rooms)} 件除外)" if dropped_rooms else ""),
            "未配置":       f"{len(unplaced)}" + (" ⚠" if unplaced else " ✓"),
            "充填率":       f"{fill_rate:.1f}% ({n_assigned}/{n_site}セル)",
            "平均部屋面積": f"{avg_area_m2:.1f}㎡ ({avg_area_m2/TATAMI_M2:.1f}畳)",
            "方位適合度":   f"{dir_fit*100:.1f}%" if dir_fit >= 0 else "N/A",
            "薄肉部屋":     f"{thin_rooms}" + (" ✓" if thin_rooms == 0 else " ⚠"),
            "アルゴリズム": "seed(方位統計) + Voronoi BFS + 吸収",
            "配置順":       "玄関→水回り→PUB→PRI",
        }

        # NG-22 check: TOILET は外壁接触が必要 (docs §F-4.5)
        # Phase 5 配置由来。違反検知時は警告のみ（再配置は侵襲的なので避ける）。
        from config import TOILET_REQUIRES_EXTERIOR_CONTACT
        if TOILET_REQUIRES_EXTERIOR_CONTACT:
            ng22_count = 0
            for room in placed_rooms:
                if int(room.get("room_type", 0)) != int(RoomType.TOILET):
                    continue
                cells = room.get("cells", [])
                if not cells:
                    continue
                touches = False
                for (r, c) in cells:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r + dr, c + dc
                        if not (0 <= nr < fine_h and 0 <= nc < fine_w):
                            touches = True; break
                        if not site_mask[nr, nc]:
                            touches = True; break
                    if touches:
                        break
                if not touches:
                    ng22_count += 1
            if ng22_count > 0:
                import logging as _lg
                _lg.getLogger(__name__).warning(
                    "Phase 5 NG-22: TOILET room(s) lack exterior wall contact: %d",
                    ng22_count,
                )
            stats["NG22違反"] = ng22_count

        placement_steps = [
            dict(
                cells      = r["cells"],
                room_color = r["room_color"],
                room_name  = r["room_name"],
                zone_name  = ZONE_NAME.get(r["zone"], str(r["zone"])),
                area_m2    = r["area_m2"],
                area_tatami = round(r["area_m2"] / TATAMI_M2, 1),
                seed       = list(r["seed"]),
            )
            for r in placed_rooms
        ]

        display_program = []
        for idx, prog in enumerate(sorted_prog):
            rid = idx + 1
            min_tatami = prog[1] * cell_m2 / TATAMI_M2
            max_tatami = prog[2] * cell_m2 / TATAMI_M2
            display_program.append(dict(
                type        = ROOM_NAME.get(prog[0], str(prog[0])),
                room_color  = ROOM_COLOR.get(prog[0], "#888"),
                area_range  = f"{prog[1]}–{prog[2]}cell ({min_tatami:.1f}–{max_tatami:.1f}畳)",
                min_cells   = int(prog[1]),
                max_cells   = int(prog[2]),
                placed      = rid in placed_ids,
                room_id     = rid,
            ))

        return dict(
            grid_type        = "room_placement_steps",
            display_name     = "部屋配置",
            room_grid        = room_grid,
            room_id_grid     = room_id_grid,
            placed_rooms     = placed_rooms,
            placement_steps  = placement_steps,
            display_program  = display_program,
            zone_grid        = zone_grid,
            site_mask        = site_mask,
            window_mask      = window_mask,
            entrance         = entrance,
            coarse_h         = fine_h,
            coarse_w         = fine_w,
            fine_h           = fine_h,
            fine_w           = fine_w,
            cell_size_m      = cell_size_m,
            stats            = stats,
        )

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _pick_seed(
        zone_grid, room_grid, site_mask, window_mask,
        south_map, dist_map, dir_maps, wet_mask, is_wet,
        placed_seeds, target_zone, room_type, H, W,
        soft_zone=False, own_min_cells=1,
    ):
        """部屋 seed を選ぶ。

        - 水回り部屋 (is_wet=True): seed は **wet_mask 内に必須**
          （Phase 3 が確定した水回りエリアを尊重。zone_grid ゾーンは無視）
          外壁接触は可能なら優先、不可ならフォールバック。
        - 通常部屋: target_zone 内の外壁接触セルから選定。wet_mask は
          弱ペナルティ（可能なら避ける）
        """
        import math
        max_dist = math.hypot(H, W)
        stats = ROOM_DIRECTION_STATS.get(room_type, {}) or {}

        # 方位バイアスマップ合成
        dir_score = None
        if dir_maps:
            dir_score = np.zeros((H, W), dtype=float)
            for d, w in stats.items():
                m = dir_maps.get(d)
                if m is not None:
                    dir_score += w * np.asarray(m, dtype=float)

        # 水回り seed を「PUBLIC ゾーンへの site-BFS 距離」で評価するためのマップ。
        # 凹字など PRIVATE が深い袋小路になる敷地で、トイレが寝室に閉じ込められ
        # NG-1/NG-3 を起こすのを防ぐため、PUBLIC 近接セルを優先する。
        pub_dist = None
        pub_dist_wet_min = 0
        if is_wet and not soft_zone:
            pub_dist = np.full((H, W), 10**6, dtype=np.int32)
            q0 = deque()
            for rr in range(H):
                for cc in range(W):
                    if site_mask[rr, cc] and int(zone_grid[rr, cc]) == int(Zone.PUBLIC):
                        pub_dist[rr, cc] = 0
                        q0.append((rr, cc))
            while q0:
                cr, cc = q0.popleft()
                for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]:
                        if pub_dist[nr, nc] > pub_dist[cr, cc] + 1:
                            pub_dist[nr, nc] = pub_dist[cr, cc] + 1
                            q0.append((nr, nc))
            # wet_mask 内の最小 pub_dist をベースラインとし、それを大きく
            # 超える候補のみ減点する (全体が遠いときは通常の方位優先に戻す)。
            wet_dists = [int(pub_dist[r, c])
                         for r in range(H) for c in range(W)
                         if wet_mask[r, c] and site_mask[r, c]]
            pub_dist_wet_min = min(wet_dists) if wet_dists else 0

        # LIVING 等の非水回り PUB 大部屋は、ENTRANCE (既に配置済) 等で
        # PUB ゾーンが分断された場合、小さい側に seed を置くと Voronoi で
        # 拡張できず余剰セルが PRI 側に吸収される (凹字/south 症状)。
        # 対策: 同一 target_zone の「room_grid==0 かつ同ゾーン」連結成分を
        # 求め、各セルに所属成分サイズを付与。LIVING 等の大部屋 (min>=16)
        # は大きい成分を強く優先する。
        comp_size_map = None
        if (not is_wet and not soft_zone and own_min_cells >= 16
                and target_zone == int(Zone.PUBLIC)):
            # 先行配置 seed (ENTRANCE 等) の予想占有領域を BFS で予約。
            # 目的: LIVING seed 時点で room_grid にはまだ seed 1 cell しか無く、
            # 実際には ENTRANCE が 6 セル拡張してゾーンを分断する。
            # 各 placed_seed について min_cells 分の BFS-ball を「占有予定」
            # として同ゾーン内で予約 (最小保証で分断の早期検出)。
            reserved = (room_grid != 0).copy()
            for ps in placed_seeds:
                sr, sc, pm = ps[0], ps[1], ps[2] if len(ps) >= 3 else 1
                if not site_mask[sr, sc]:
                    continue
                # 同ゾーン BFS で pm セルを予約
                qr = deque([(sr, sc)])
                res = {(sr, sc)}
                seed_zone = int(zone_grid[sr, sc])
                while qr and len(res) < pm:
                    cr, cc2 = qr.popleft()
                    for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                        nr, nc = cr+dr, cc2+dc
                        if (0 <= nr < H and 0 <= nc < W
                                and site_mask[nr, nc]
                                and (nr, nc) not in res
                                and int(zone_grid[nr, nc]) == seed_zone
                                and len(res) < pm):
                            res.add((nr, nc))
                            qr.append((nr, nc))
                for (cr, cc2) in res:
                    reserved[cr, cc2] = True

            comp_size_map = np.zeros((H, W), dtype=np.int32)
            seen = np.zeros((H, W), dtype=bool)
            for rr in range(H):
                for cc in range(W):
                    if seen[rr, cc]:
                        continue
                    if (not site_mask[rr, cc]
                            or reserved[rr, cc]
                            or int(zone_grid[rr, cc]) != int(target_zone)):
                        seen[rr, cc] = True
                        continue
                    comp = []
                    qq = deque([(rr, cc)])
                    seen[rr, cc] = True
                    while qq:
                        cr, cc2 = qq.popleft()
                        comp.append((cr, cc2))
                        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                            nr, nc = cr+dr, cc2+dc
                            if (0 <= nr < H and 0 <= nc < W
                                    and not seen[nr, nc]
                                    and site_mask[nr, nc]
                                    and not reserved[nr, nc]
                                    and int(zone_grid[nr, nc]) == int(target_zone)):
                                seen[nr, nc] = True
                                qq.append((nr, nc))
                    for (cr, cc2) in comp:
                        comp_size_map[cr, cc2] = len(comp)

        # 必要距離 = √min_cells (部屋を正方形と仮定した一辺の半分の 2 倍相当)
        # 2 seed 間の必要距離は両者の √min の和。不足分をペナルティ化。
        own_r = math.sqrt(max(1, own_min_cells))
        def score_of(r, c):
            s = 0.0
            if dir_score is not None:
                s += float(dir_score[r, c]) * 3.0
            s += south_map[r, c] * 0.2 + dist_map[r, c] * 0.2
            if placed_seeds:
                shortfall = 0.0
                for ps in placed_seeds:
                    pr, pc = ps[0], ps[1]
                    pm = ps[2] if len(ps) >= 3 else 1
                    need = own_r + math.sqrt(max(1, pm))
                    d = math.hypot(r - pr, c - pc)
                    if d < need:
                        shortfall += (need - d)
                s -= shortfall * 2.0  # 必要距離不足に比例して減点
            if not is_wet and wet_mask[r, c]:
                s -= 0.3  # 通常部屋は wet エリアを避ける
            if comp_size_map is not None:
                # 大きな連結成分に属するセルを強く優先 (凹字対応)。
                # 成分サイズが min_cells の半分未満ならその seed では min 到達
                # 不可能 → 大きな負値で排除。
                csz = int(comp_size_map[r, c])
                if csz < own_min_cells // 2:
                    s -= 100.0
                s += csz * 1.0
            if is_wet and pub_dist is not None and pub_dist_wet_min <= 2:
                # 凹字 east のように wet_mask 内に PUBLIC 隣接セル (pub_dist ≤ 2)
                # が存在する敷地でのみ、遠い袋小路を強く避ける。
                # 全体が遠い L字/□字 などでは baseline (方位優先) の配置を壊さない。
                excess = int(pub_dist[r, c]) - pub_dist_wet_min
                if excess >= 4:
                    s -= (excess - 3) * 5.0
            if soft_zone:
                # ゾーン一致を弱加点 (ハード制約の代わり)
                if int(zone_grid[r, c]) == int(target_zone):
                    s += 1.0
                if is_wet and wet_mask[r, c]:
                    s += 1.0
            return s

        def iter_cells(*, require_wet: bool, require_zone: bool, must_wall: bool):
            best = None; best_score = -1e18
            for r in range(H):
                for c in range(W):
                    if room_grid[r, c] != 0 or not site_mask[r, c]:
                        continue
                    if require_wet and not wet_mask[r, c]:
                        continue
                    if require_zone and zone_grid[r, c] != target_zone:
                        continue
                    if must_wall and not window_mask[r, c]:
                        continue
                    sc = score_of(r, c)
                    if sc > best_score:
                        best_score = sc; best = (r, c)
            return best

        # soft_zone モードでは zone / wet をハード制約にしない。
        # score_of 内で zone 一致 +1.0, wet 一致 +1.0 を加点するため、
        # 敷地内全セルから最良スコアを選ぶ。
        if soft_zone:
            s = iter_cells(require_wet=False, require_zone=False, must_wall=True)
            if s: return s
            return iter_cells(require_wet=False, require_zone=False, must_wall=False)

        # 水回り部屋は wet_mask を優先し、ゾーン制約は緩和する (PUB/PRI 両方可)。
        # Phase 3 の wet_mask は PUB/PRI 跨ぎブロックで、BATH/TOILET は
        # マスク内であればどちらのゾーンでも配置できる。
        if is_wet:
            s = iter_cells(require_wet=True,  require_zone=False, must_wall=True)
            if s: return s
            s = iter_cells(require_wet=True,  require_zone=False, must_wall=False)
            if s: return s
            # wet_mask 外フォールバックは PRI に戻す (room_program の zone 指定尊重)
            s = iter_cells(require_wet=False, require_zone=True, must_wall=True)
            if s: return s
            return iter_cells(require_wet=False, require_zone=True, must_wall=False)
        else:
            s = iter_cells(require_wet=False, require_zone=True, must_wall=True)
            if s: return s
            return iter_cells(require_wet=False, require_zone=True, must_wall=False)

    @staticmethod
    def _voronoi_expand(placed_rooms, room_grid, room_id_grid,
                        zone_grid, site_mask, H, W,
                        aspect_limit=ASPECT_RATIO_LIMIT,
                        soft_zone=False, program=None):
        """multi-source BFS による Voronoi 風拡張。
        各セルは最も近い seed の部屋に所属。max / aspect_ratio / 同ゾーン制約。
        aspect_limit は部屋別 max_ar があればそちらを優先 (program 引数)。"""
        # prog: (rtype, zone) -> (min, max, min_ar, max_ar)
        src = program if program is not None else DEFAULT_ROOM_PROGRAM
        prog = {(int(p[0]), int(p[3])): (p[1], p[2],
                                          float(p[4]) if len(p) >= 5 else 1.0,
                                          float(p[5]) if len(p) >= 6 else aspect_limit)
                for p in src}

        cell_sets = {}
        maxs = {}
        max_ar_by_rid = {}
        room_by_id = {}
        for room in placed_rooms:
            rid = room["room_id"]
            cell_sets[rid] = set(tuple(c) for c in room["cells"])
            entry = prog.get((room["room_type"], room["zone"]))
            if entry is not None:
                _, mx, _, mx_ar = entry
            else:
                mx = len(room["cells"])
                mx_ar = aspect_limit
            maxs[rid] = mx
            max_ar_by_rid[rid] = mx_ar
            room_by_id[rid] = room

        def aspect_ok(rid, nxt):
            test = cell_sets[rid] | {nxt}
            rs = [r for r, c in test]; cs = [c for r, c in test]
            h = max(rs) - min(rs) + 1
            w = max(cs) - min(cs) + 1
            limit = max_ar_by_rid.get(rid, aspect_limit)
            return max(h, w) / max(min(h, w), 1) <= limit

        assigned = np.zeros((H, W), dtype=np.int16)
        for room in placed_rooms:
            sr, sc = room["seed"]
            assigned[sr, sc] = room["room_id"]

        q = deque()
        for room in placed_rooms:
            q.append((room["seed"], room["room_id"]))

        while q:
            (cr, cc), rid = q.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if assigned[nr, nc] != 0 or not site_mask[nr, nc]:
                    continue
                room = room_by_id[rid]
                # 水回り部屋は zone 制約を緩和 (wet_mask 内の PUB/PRI 両方可)
                is_wet_r = int(room["room_type"]) in WET_ROOM_TYPES
                if (not soft_zone and not is_wet_r
                        and int(zone_grid[nr, nc]) != int(room["zone"])):
                    continue
                if len(cell_sets[rid]) >= maxs[rid]:
                    continue
                if not aspect_ok(rid, (nr, nc)):
                    continue
                assigned[nr, nc] = rid
                cell_sets[rid].add((nr, nc))
                room_grid[nr, nc]    = int(room["room_type"])
                room_id_grid[nr, nc] = rid
                q.append(((nr, nc), rid))

        for room in placed_rooms:
            rid = room["room_id"]
            room["cells"] = list(cell_sets[rid])
            room["area_m2"] = round(len(cell_sets[rid]) * (CELL_SIZE_M ** 2), 1)

    @staticmethod
    def _absorb_remaining(placed_rooms, room_grid, room_id_grid,
                          zone_grid, site_mask, H, W,
                          aspect_limit=ASPECT_RATIO_LIMIT,
                          soft_zone=False, program=None):
        """残余セルを隣接同ゾーン部屋の「最小違反」に吸収する。
        違反 = max_penalty + ar_penalty·2 + fairness (小部屋優先)。
        aspect_limit は部屋別 max_ar を優先参照 (program 引数)。"""
        src = program if program is not None else DEFAULT_ROOM_PROGRAM
        prog = {(int(p[0]), int(p[3])): (p[1], p[2],
                                          float(p[5]) if len(p) >= 6 else aspect_limit)
                for p in src}
        room_by_id = {r["room_id"]: r for r in placed_rooms}
        min_by_id = {}
        max_by_id = {}
        max_ar_by_id = {}
        for rid, r in room_by_id.items():
            entry = prog.get((r["room_type"], r["zone"]))
            if entry is not None:
                mn, mx, mx_ar = entry
            else:
                mn, mx, mx_ar = 1, len(r["cells"]), aspect_limit
            min_by_id[rid] = mn
            max_by_id[rid] = mx
            max_ar_by_id[rid] = mx_ar

        def violation(rid, nxt):
            room = room_by_id[rid]
            cells = list(room["cells"]) + [nxt]
            new_n = len(cells)
            mx = max_by_id[rid]
            mn = min_by_id[rid]
            # min 未達部屋は強く優先 (負の違反値)
            under_min_bonus = -100.0 if new_n <= mn else 0.0
            # max 超過は soft (10/cell)。1st pass はハード除外で効かないが
            # 2nd pass (キャップ解除フォールバック) で over-max 部屋を回避誘導。
            max_pen = max(0, new_n - mx) * 10.0
            rs = [r for r, c in cells]; cs = [c for r, c in cells]
            h = max(rs) - min(rs) + 1
            w = max(cs) - min(cs) + 1
            ar = max(h, w) / max(min(h, w), 1)
            ar_pen = max(0, ar - max_ar_by_id[rid])
            # 課題 3 (2026-04-21 拡張): いびつな部屋形状を抑制。
            # rect = cells/bbox_area < 0.6 で penalty 急増。
            # BEDROOM は docs C-1 に「矩形 13-16㎡」と記載され、L字/凹型
            # 主寝室は統計上稀。base weight を 8→12 に強化 (BEDROOM のみ)。
            rect = new_n / (h * w)
            rtype = int(room["room_type"])
            base_w = 12.0 if rtype == int(RoomType.BEDROOM) else 8.0
            rect_pen = max(0.0, 0.6 - rect) * base_w
            fairness = len(room["cells"]) * 0.05
            return (under_min_bonus + max_pen
                    + ar_pen * 2.0 + rect_pen + fairness)

        # 玄関/水回り/寝室はハード max (実寸保護)。
        # 寝室は 1 つだけが異常に肥大するのを防ぐため 1st pass で max キャップ。
        # 余りセルは 2nd pass (pocket) → final pass で吸収する。
        hard_max_rids = {rid for rid, r in room_by_id.items()
                         if int(r["room_type"]) == int(RoomType.ENTRANCE)
                         or int(r["room_type"]) in WET_ROOM_TYPES
                         or int(r["room_type"]) == int(RoomType.BEDROOM)}

        for _ in range(H * W):
            unassigned = [(r, c) for r in range(H) for c in range(W)
                          if room_grid[r, c] == 0 and site_mask[r, c]]
            if not unassigned:
                break
            progress = False
            for r, c in unassigned:
                cell_zone = int(zone_grid[r, c])
                candidates = set()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    if room_grid[nr, nc] == 0:
                        continue
                    rid = int(room_id_grid[nr, nc])
                    if rid == 0 or rid not in room_by_id:
                        continue
                    # 水回り部屋は zone 制約を緩和 (wet_mask 越えて吸収可)
                    is_wet_r = int(room_by_id[rid]["room_type"]) in WET_ROOM_TYPES
                    if (not soft_zone and not is_wet_r
                            and int(room_by_id[rid]["zone"]) != cell_zone):
                        continue
                    if (rid in hard_max_rids
                            and len(room_by_id[rid]["cells"]) >= max_by_id[rid]):
                        continue
                    candidates.add(rid)
                if not candidates:
                    continue
                best_rid = min(candidates, key=lambda x: violation(x, (r, c)))
                room = room_by_id[best_rid]
                room["cells"].append((r, c))
                room_grid[r, c]    = int(room["room_type"])
                room_id_grid[r, c] = best_rid
                progress = True
            if not progress:
                break

        # 2nd pass: 玄関キャップは維持 (課題 2: 玄関 max 違反防止)。
        # 水回り (BATH/TOILET) も max 実寸を超えると現実離れするため hard cap。
        # 玄関も DEFAULT_ROOM_PROGRAM_AREA で max=5㎡ (≒6 fine cells) を
        # ハード制約として維持。pocket は LDK や PRI 等他部屋へ吸収。
        for _ in range(H * W):
            unassigned = [(r, c) for r in range(H) for c in range(W)
                          if room_grid[r, c] == 0 and site_mask[r, c]]
            if not unassigned:
                break
            progress = False
            for r, c in unassigned:
                candidates = set()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    if room_grid[nr, nc] == 0:
                        continue
                    rid = int(room_id_grid[nr, nc])
                    if rid == 0 or rid not in room_by_id:
                        continue
                    rtype = int(room_by_id[rid]["room_type"])
                    # 玄関 / 水回りは max 維持
                    if (rtype == int(RoomType.ENTRANCE)
                            or rtype in WET_ROOM_TYPES) \
                            and len(room_by_id[rid]["cells"]) >= max_by_id[rid]:
                        continue
                    candidates.add(rid)
                if not candidates:
                    continue
                best_rid = min(candidates, key=lambda x: violation(x, (r, c)))
                room = room_by_id[best_rid]
                room["cells"].append((r, c))
                room_grid[r, c]    = int(room["room_type"])
                room_id_grid[r, c] = best_rid
                progress = True
            if not progress:
                break

        # ── Final pass: 残存 pocket を任意の隣接部屋に吸収 (max 制約無視) ─
        # 水回りに囲まれた 1 セル pocket などを放置しないための最終フォールバック。
        for _ in range(H * W):
            unassigned = [(r, c) for r in range(H) for c in range(W)
                          if room_grid[r, c] == 0 and site_mask[r, c]]
            if not unassigned:
                break
            progress = False
            for r, c in unassigned:
                best_rid = 0
                for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                    nr, nc = r+dr, c+dc
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    rid = int(room_id_grid[nr, nc])
                    if rid > 0:
                        best_rid = rid
                        break
                if best_rid == 0:
                    continue
                room = room_by_id[best_rid]
                room["cells"].append((r, c))
                room_grid[r, c]    = int(room["room_type"])
                room_id_grid[r, c] = best_rid
                progress = True
            if not progress:
                break

        for room in placed_rooms:
            room["area_m2"] = round(len(room["cells"]) * (CELL_SIZE_M ** 2), 1)

    # ── 評価系 helper (stats 用) ────────────────────────────────
    @staticmethod
    def _compute_direction_fit(placed_rooms, dir_maps, H, W) -> float:
        """全部屋の方位適合度スコアの平均 (0.0-1.0)。

        各部屋について、その部屋の ROOM_DIRECTION_STATS[type] と
        cells の平均 dir_maps 値との重み付き内積を計算し、
        最大可能値で正規化。dir_maps 未提供なら -1 を返す。"""
        if not dir_maps or not placed_rooms:
            return -1.0
        fits = []
        for room in placed_rooms:
            stats = ROOM_DIRECTION_STATS.get(room["room_type"], {})
            if not stats or not room["cells"]:
                continue
            cells = room["cells"]
            n = len(cells)
            fit = 0.0
            for d, w in stats.items():
                m = dir_maps.get(d)
                if m is None:
                    continue
                s = sum(float(m[r, c]) for r, c in cells) / n
                fit += w * s
            fits.append(fit)
        return float(np.mean(fits)) if fits else -1.0

    @staticmethod
    def _count_thin_rooms(placed_rooms, room_id_grid, H, W) -> int:
        """部屋セルのうち 2x2 同部屋 backing を持たないセルを 1 つ以上
        含む部屋の数 (幅 1 セル薄肉部屋)。玄関・トイレは 1 セル幅を
        許容するので除外。"""
        exempt = {int(RoomType.ENTRANCE), int(RoomType.TOILET)}
        thin_count = 0
        for room in placed_rooms:
            if room["room_type"] in exempt:
                continue
            rid = room["room_id"]
            mask = (room_id_grid == rid)
            has_thin = False
            for r, c in room["cells"]:
                backed = False
                for dr, dc in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
                    ok = True
                    for i in (0, 1):
                        for j in (0, 1):
                            br, bc = r + dr + i, c + dc + j
                            if not (0 <= br < H and 0 <= bc < W
                                    and mask[br, bc]):
                                ok = False; break
                        if not ok: break
                    if ok: backed = True; break
                if not backed:
                    has_thin = True; break
            if has_thin:
                thin_count += 1
        return thin_count

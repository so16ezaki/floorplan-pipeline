"""
Phase 8: GA 最適化（遺伝的アルゴリズム）

多目的最適化。突然変異 (ゾーン境界シフト / 2x2 ブロック統一 / PUB 平行移動) で
zone_grid を変異させ、Phase 5 (soft_zone) + Phase 7 を内部呼び出しして適応度を
評価、エリート選択 + 突然変異で世代を進める。

廊下 (Phase 11) は Phase 10 の後で生成するため、このフェーズでは扱わない。

設定:
  generations : 世代数 (デフォルト 25)
  pop_size    : 集団サイズ (デフォルト 6)
  elite_ratio : エリート選択割合 (デフォルト 0.5 = 上位 50%)
"""
from __future__ import annotations
import copy
import random
from typing import List, Dict, Any, Tuple
import numpy as np
from .base import BasePhase
from .phase05_room_place import Phase05RoomPlacement
from .phase07_evaluate    import Phase07Evaluate
from config import (
    Zone, RoomType, CELL_SIZE_M, DEFAULT_ROOM_PROGRAM,
    GA_GENERATIONS, GA_POP_SIZE, GA_ELITE_RATIO, GA_MASK_WEIGHTS,
    GA_RECT_PENALTY_WEIGHT,
    RESIDENTIAL_TYPES, COVERAGE_LIMIT,
)

WET_ROOM_TYPES = {int(RoomType.BATH), int(RoomType.TOILET)}
# 非矩形ペナルティ免除: Phase 5-10 時点で廊下は存在しないので全部屋評価
RECT_PENALTY_EXEMPT: set = set()


def _wet_rooms_uncovered(placed_rooms, wet_mask) -> list:
    """水回り部屋のうち wet_mask に 1 セルも重なっていない部屋のリストを返す。
    空リスト = 全 wet 部屋が wet_mask 内に少なくとも 1 セル保持 (feasible)。

    ハード制約: 水回り部屋 (BATH / TOILET) は wet_mask 外に完全移動しない。
    配管集約・家相・換気動線の観点から、wet 部屋が水回りコアから外れた
    プランは実住宅として成立しないため、GA/修復の探索空間からハード除外。
    """
    if wet_mask is None:
        return []
    import numpy as _np
    wm = _np.asarray(wet_mask, dtype=bool)
    uncovered = []
    for room in placed_rooms:
        if int(room.get("room_type", 0)) not in WET_ROOM_TYPES:
            continue
        cells = room.get("cells") or []
        if not cells:
            continue
        has_wet = any(wm[int(r), int(c)] for (r, c) in cells)
        if not has_wet:
            uncovered.append(room.get("room_name") or room.get("room_id"))
    return uncovered


def _has_multi_step_1cell_stair(placed_rooms) -> bool:
    """2+ 段の 1 セル階段パターンを部屋内に含むかを判定するハード制約。

    定義: 部屋内で「2x2 ウィンドウに 3 セル含まれ (L 字凹コーナー)、
    かつそのうち 1 セル以上の厚み (min(h_run,v_run)) が 1」であるウィンドウ
    が 2 個以上あるとき、1 セル幅の階段が 2 段以上連なっているとみなす。
    """
    for room in placed_rooms:
        rtype = int(room.get("room_type", 0))
        if rtype in RECT_PENALTY_EXEMPT:
            continue
        cells = room.get("cells") or []
        if len(cells) < 4:
            continue
        cset = set((int(r), int(c)) for r, c in cells)

        def thickness(r, c):
            h = 1; k = c - 1
            while (r, k) in cset: h += 1; k -= 1
            k = c + 1
            while (r, k) in cset: h += 1; k += 1
            v = 1; k = r - 1
            while (k, c) in cset: v += 1; k -= 1
            k = r + 1
            while (k, c) in cset: v += 1; k += 1
            return min(h, v)

        stair = 0
        rs = [r for r, _ in cells]; cs = [c for _, c in cells]
        for r in range(min(rs), max(rs)):
            for c in range(min(cs), max(cs)):
                quad = [(r, c), (r, c+1), (r+1, c), (r+1, c+1)]
                inside = [p for p in quad if p in cset]
                if len(inside) != 3:
                    continue
                if any(thickness(pr, pc) == 1 for (pr, pc) in inside):
                    stair += 1
                    if stair >= 2:
                        return True
    return False


class Phase08GA(BasePhase):
    phase_num = 8
    name = "GA最適化"

    def execute(self, inputs: dict) -> dict:
        zone_grid:   np.ndarray = inputs["zone_grid"]
        site_mask:   np.ndarray = inputs["site_mask"]
        window_mask: np.ndarray = inputs["window_mask"]
        south_map:   np.ndarray = inputs.get("south_map", np.zeros((inputs["fine_h"], inputs["fine_w"])))
        dist_map:    np.ndarray = inputs.get("dist_map",  np.zeros((inputs["fine_h"], inputs["fine_w"])))
        dir_maps                = inputs.get("dir_maps", None)
        entrance:    tuple      = inputs["entrance"]
        fine_h:      int        = inputs["fine_h"]
        fine_w:      int        = inputs["fine_w"]
        cell_size_m: float      = inputs.get("cell_size_m", CELL_SIZE_M)
        room_program             = inputs.get("room_program", DEFAULT_ROOM_PROGRAM)
        generations:  int       = inputs.get("generations", GA_GENERATIONS)
        pop_size:     int       = inputs.get("pop_size", GA_POP_SIZE)
        elite_ratio:  float     = inputs.get("elite_ratio", GA_ELITE_RATIO)
        wet_mask_in:  np.ndarray = inputs.get(
            "wet_mask", np.zeros((fine_h, fine_w), dtype=bool)
        )
        mask_weights: dict      = inputs.get("mask_weights", GA_MASK_WEIGHTS)
        w_rect:       float     = inputs.get("rect_penalty_weight",
                                              GA_RECT_PENALTY_WEIGHT)
        # 課題 4 (2026-04-21): Phase 8 GA は global random を使用しており、
        # 並列テスト実行時に他テストが random 状態を消費すると GA の挙動が
        # 非決定化してフレークが発生する。instance RNG に移行し seed を
        # 明示パイプラインから受け取ることで再現性を確保。
        rng = random.Random(int(inputs.get("seed", 0)) * 7919 + 131)

        # ── Phase 3 マスクを重みマップ (ソフト制約) として固定参照 ─
        # GA は zone_grid を変異させるが、適応度評価で参照するマスクは
        # 初期入力 (Phase 3/4 の出力) から derive して固定する。
        pub_mask_ref = (zone_grid == int(Zone.PUBLIC))
        pri_mask_ref = (zone_grid == int(Zone.PRIVATE))
        wet_mask_ref = np.asarray(wet_mask_in, dtype=bool)
        w_pub = float(mask_weights.get("pub", 1.0))
        w_pri = float(mask_weights.get("pri", 1.0))
        w_wet = float(mask_weights.get("wet", 1.0))

        def mask_penalty(placed_rooms):
            """各部屋のセルが対応マスク外にある割合を種別ごとに重み付き加算。"""
            pub_total = int(pub_mask_ref.sum())
            pri_total = int(pri_mask_ref.sum())
            wet_total = int(wet_mask_ref.sum())
            pub_out = pri_out = wet_out = 0
            for room in placed_rooms:
                rtype = int(room["room_type"])
                rzone = int(room["zone"])
                is_wet_r = rtype in WET_ROOM_TYPES
                for (r, c) in room["cells"]:
                    if is_wet_r and not wet_mask_ref[r, c]:
                        wet_out += 1
                    if (not is_wet_r) and rzone == int(Zone.PUBLIC) \
                            and not pub_mask_ref[r, c]:
                        pub_out += 1
                    if (not is_wet_r) and rzone == int(Zone.PRIVATE) \
                            and not pri_mask_ref[r, c]:
                        pri_out += 1
            pen = 0.0
            if pub_total: pen += w_pub * (pub_out / pub_total)
            if pri_total: pen += w_pri * (pri_out / pri_total)
            if wet_total: pen += w_wet * (wet_out / wet_total)
            return pen

        def rect_penalty(placed_rooms):
            """凹凸部分の**幅**に比例したペナルティ。

            各部屋セルについて「そのセルを通る同部屋の縦・横連続長」の
            min を厚み (thickness) とする。
              thickness = 1 (1 セル突出) → +1.0
              thickness = 2 (2 セル厚みの凸) → +0.5
              thickness ≥ 3 → 0
            部屋内でセル平均、全非免除部屋で平均、w_rect を乗じる。
            """
            # 部屋 ID ごとの cell set を先に作る (O(1) 判定)
            scored = []
            for room in placed_rooms:
                if int(room["room_type"]) in RECT_PENALTY_EXEMPT:
                    continue
                cells = room.get("cells") or []
                if len(cells) <= 1:
                    continue
                cset = set((int(r), int(c)) for r, c in cells)

                # 完全矩形 (cells == bbox 面積) はサイズ問わず免除
                rs = [r for r, _ in cells]; cs = [c for _, c in cells]
                bbox = (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1)
                if len(cells) == bbox:
                    continue

                def run_len(r, c, dr, dc):
                    n = 0; rr, cc = r + dr, c + dc
                    while (rr, cc) in cset:
                        n += 1; rr += dr; cc += dc
                    return n

                def has_2x2_backing(r, c):
                    for dr, dc in ((-1,-1),(-1,0),(0,-1),(0,0)):
                        if all(((r+dr+i, c+dc+j) in cset)
                               for i in (0,1) for j in (0,1)):
                            return True
                    return False

                total_pen = 0.0
                for (r, c) in cset:
                    h_run = 1 + run_len(r, c, 0, -1) + run_len(r, c, 0, 1)
                    v_run = 1 + run_len(r, c, -1, 0) + run_len(r, c, 1, 0)
                    thickness = min(h_run, v_run)
                    # 違反セル = 1 セル突出 or 2x2 裏打ちなし
                    if thickness == 1 or not has_2x2_backing(r, c):
                        total_pen += 1.0
                # 部屋内違反セル比率 ∈ [0, 1]
                scored.append(total_pen / len(cset))
            if not scored:
                return 0.0
            # 全非免除部屋の違反比率平均 × w_rect → [0, w_rect]
            return w_rect * (sum(scored) / len(scored))

        placer    = Phase05RoomPlacement()
        evaluator = Phase07Evaluate()

        def build_individual(zg: np.ndarray, soft_zone=True) -> Dict[str, Any]:
            p5_out = placer.execute(dict(
                zone_grid=zg, site_mask=site_mask, window_mask=window_mask,
                wet_mask=wet_mask_ref,
                south_map=south_map, dist_map=dist_map, dir_maps=dir_maps,
                entrance=entrance, fine_h=fine_h, fine_w=fine_w,
                room_program=room_program, cell_size_m=cell_size_m,
                aspect_ratio_limit=4.0,
                soft_zone=soft_zone,
            ))
            # Phase 6 は廃止。廊下は Phase 11 で部屋輪郭から生成する。
            p7_out = evaluator.execute(dict(
                room_grid=p5_out["room_grid"],
                room_id_grid=p5_out["room_id_grid"],
                placed_rooms=p5_out["placed_rooms"],
                zone_grid=zone_grid, wet_mask=wet_mask_ref,
                mask_weights=mask_weights,
                site_mask=site_mask,
                window_mask=window_mask, south_map=south_map,
                dir_maps=dir_maps,
                fine_h=fine_h, fine_w=fine_w,
                coverage_limit=COVERAGE_LIMIT,
                residential_types=[int(t) for t in RESIDENTIAL_TYPES],
            ))
            placed = p5_out["placed_rooms"]
            mpen = mask_penalty(placed)
            rpen = rect_penalty(placed)
            # 水回り部屋の wet_mask カバレッジをハード制約として評価
            wet_uncov = _wet_rooms_uncovered(placed, wet_mask_ref)
            infeasible = (
                _has_multi_step_1cell_stair(placed)
                or len(wet_uncov) > 0
            )
            base_fit = p7_out["scores"]["total"] - mpen - rpen
            return dict(
                zone_grid    = zg,
                room_grid    = p5_out["room_grid"],
                room_id_grid = p5_out["room_id_grid"],
                placed_rooms = placed,
                scores       = p7_out["scores"],
                mask_penalty = round(mpen, 4),
                rect_penalty = round(rpen, 4),
                infeasible   = bool(infeasible),
                fitness      = (-1e9 if infeasible else base_fit),
            )

        def mutate(ind: Dict[str, Any]) -> Dict[str, Any]:
            """ゾーングリッドのランダム変異。3 種のオペレータをランダムに適用。"""
            zg = ind["zone_grid"].copy()
            H, W = fine_h, fine_w
            op = rng.randint(0, 2)

            if op == 0:
                # ゾーン境界シフト: 境界セルを隣接ゾーンに変更 (複数回)
                for _ in range(5):
                    r = rng.randint(0, H-1)
                    c = rng.randint(0, W-1)
                    if not site_mask[r, c]:
                        continue
                    nbrs = []
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = r+dr, c+dc
                        if 0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]:
                            nbrs.append(int(zg[nr, nc]))
                    if nbrs:
                        zg[r, c] = rng.choice(nbrs)
            elif op == 1:
                # 2x2 ブロック統一: seed 位置を大きくずらす効果。
                # ランダム位置の 2x2 ブロックを単一ゾーンに揃える。
                r = rng.randint(0, H-2); c = rng.randint(0, W-2)
                target_zone = rng.choice([int(Zone.PUBLIC), int(Zone.PRIVATE)])
                for i in (0, 1):
                    for j in (0, 1):
                        if site_mask[r+i, c+j]:
                            zg[r+i, c+j] = target_zone
            else:
                # ゾーン平行移動: PUB 領域を 1 セル分ランダム方向にシフト。
                # LDK 全体の配置を大胆に動かし、seed 位置を実質移動させる。
                dr, dc = rng.choice([(-1,0),(1,0),(0,-1),(0,1)])
                pub_mask = (zg == int(Zone.PUBLIC)) & site_mask
                new_pub = np.zeros_like(pub_mask)
                for r in range(H):
                    for c in range(W):
                        if not pub_mask[r, c]: continue
                        nr, nc = r+dr, c+dc
                        if 0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]:
                            new_pub[nr, nc] = True
                zg[site_mask & (zg != int(Zone.EXTERIOR))] = int(Zone.PRIVATE)
                zg[new_pub] = int(Zone.PUBLIC)

            return build_individual(zg)

        def mutate_feasible(parent, max_retries=8):
            """infeasible (2 段以上 1 セル階段) を持たない子を作る。
            max_retries 回失敗したら親を維持 (探索に infeasible を入れない)。"""
            for _ in range(max_retries):
                child = mutate(parent)
                if not child.get("infeasible", False):
                    return child
            return copy.deepcopy(parent)

        def seed_feasible(max_retries=8):
            zg0 = zone_grid.copy()
            last = None
            for _ in range(max_retries):
                ind = build_individual(zg0)
                last = ind
                if not ind.get("infeasible", False):
                    return ind
            return last

        # ── 初期集団 ─────────────────────────────────────────────
        # hard-zone baseline を必ず 1 個入れることで GA が pre-GA の Phase 7
        # スコアを下回らないよう保証する。
        # パイプラインの Phase 5/7 出力が inputs にあればそれを直接使用 →
        # Phase 5 再走による乱数差 (seed tiebreaker) を回避し、baseline の
        # scores.total が Phase 7 total と完全一致することを保証する。
        population = []
        baseline = None
        pipe_placed = inputs.get("placed_rooms")
        pipe_scores = inputs.get("scores")
        pipe_rg = inputs.get("room_grid")
        pipe_rid = inputs.get("room_id_grid")
        if (pipe_placed and pipe_scores and pipe_rg is not None
                and pipe_rid is not None):
            mpen = mask_penalty(pipe_placed)
            rpen = rect_penalty(pipe_placed)
            wet_uncov = _wet_rooms_uncovered(pipe_placed, wet_mask_ref)
            infeasible = (
                _has_multi_step_1cell_stair(pipe_placed)
                or len(wet_uncov) > 0
            )
            base_fit = pipe_scores["total"] - mpen - rpen
            baseline = dict(
                zone_grid    = zone_grid.copy(),
                room_grid    = pipe_rg,
                room_id_grid = pipe_rid,
                placed_rooms = pipe_placed,
                scores       = pipe_scores,
                mask_penalty = round(mpen, 4),
                rect_penalty = round(rpen, 4),
                infeasible   = bool(infeasible),
                fitness      = (-1e9 if infeasible else base_fit),
            )
            population.append(baseline)
        else:
            try:
                baseline = build_individual(zone_grid.copy(), soft_zone=False)
                population.append(baseline)
            except Exception:
                baseline = None
        while len(population) < pop_size:
            population.append(seed_feasible())
        population.sort(key=lambda x: x["fitness"], reverse=True)

        ga_history = []
        for gen in range(generations + 1):
            fitnesses = [ind["fitness"] for ind in population]
            ga_history.append(dict(
                gen  = gen,
                best = round(max(fitnesses), 4),
                avg  = round(sum(fitnesses)/len(fitnesses), 4),
            ))

            if gen == generations:
                break

            # エリート選択
            n_elite = max(1, int(pop_size * elite_ratio))
            elite = population[:n_elite]

            # 突然変異で新個体生成
            new_pop = list(elite)
            while len(new_pop) < pop_size:
                parent = rng.choice(elite)
                child  = mutate_feasible(parent)
                new_pop.append(child)

            population = sorted(new_pop, key=lambda x: x["fitness"], reverse=True)

        # 最終選択: scores["total"] が最大の個体を採用 (infeasible 含む)。
        # baseline が世代交代で elite 圏外に脱落しても最終候補に必ず含める
        # ことで pre-GA Phase 7 スコアを下回らないことを保証する。
        candidates = list(population)
        if baseline is not None:
            candidates.append(baseline)
        best = max(candidates, key=lambda x: x["scores"]["total"])
        stats = {
            "世代数":       generations,
            "集団サイズ":   pop_size,
            "最終適応度":   round(best["fitness"], 4),
            "マスクペナルティ": round(best.get("mask_penalty", 0.0), 4),
            "マスク重み":    f"PUB {w_pub:.1f} / PRI {w_pri:.1f} / WET {w_wet:.1f}",
            "非矩形ペナルティ": round(best.get("rect_penalty", 0.0), 4),
            "矩形重み":      f"{w_rect:.1f}",
            "階段ハード除外": "有効 (2段以上の1セル階段を探索から除外)",
            "最良実現可能":   "Yes" if not best.get("infeasible", False) else "No (探索失敗)",
        }

        return dict(
            grid_type         = "ga_chart",
            best_room_grid    = best["room_grid"],
            best_room_id_grid = best["room_id_grid"],
            best_placed_rooms = best["placed_rooms"],
            best_scores       = best["scores"],
            ga_history        = ga_history,
            final_best        = round(best["fitness"], 4),
            zone_grid         = best["zone_grid"],
            site_mask         = site_mask,
            window_mask       = window_mask,
            entrance          = entrance,
            fine_h            = fine_h,
            fine_w            = fine_w,
            cell_size_m       = cell_size_m,
            stats             = stats,
        )

"""
Phase 8: GA 最適化（遺伝的アルゴリズム）

多目的最適化。突然変異（ゾーン境界シフト・部屋入替・廊下再生成）で探索する。

設定:
  generations : 世代数 (デフォルト 25)
  pop_size    : 集団サイズ (デフォルト 6)
  elite_ratio : エリート選択割合 (デフォルト 0.5 = 上位 50%)

突然変異操作:
  1. ゾーン境界シフト  — TRANSITION/PUBLIC/PRIVATE の境界を 1 セルずらす
  2. 部屋入替          — 2 部屋のゾーン割当を交換
  3. 廊下再生成        — Phase 6 を再実行
"""
from __future__ import annotations
import copy
import random
from typing import List, Dict, Any, Tuple
import numpy as np
from .base import BasePhase
from .phase05_room_place import Phase05RoomPlacement
from .phase06_corridor    import Phase06Corridor
from .phase07_evaluate    import Phase07Evaluate
from config import (
    Zone, CELL_SIZE_M, DEFAULT_ROOM_PROGRAM,
    GA_GENERATIONS, GA_POP_SIZE, GA_ELITE_RATIO,
    RESIDENTIAL_TYPES, COVERAGE_LIMIT,
)


class Phase08GA(BasePhase):
    phase_num = 8
    name = "GA最適化"

    def execute(self, inputs: dict) -> dict:
        zone_grid:   np.ndarray = inputs["zone_grid"]
        site_mask:   np.ndarray = inputs["site_mask"]
        window_mask: np.ndarray = inputs["window_mask"]
        south_map:   np.ndarray = inputs.get("south_map", np.zeros((inputs["fine_h"], inputs["fine_w"])))
        dist_map:    np.ndarray = inputs.get("dist_map",  np.zeros((inputs["fine_h"], inputs["fine_w"])))
        entrance:    tuple      = inputs["entrance"]
        fine_h:      int        = inputs["fine_h"]
        fine_w:      int        = inputs["fine_w"]
        cell_size_m: float      = inputs.get("cell_size_m", CELL_SIZE_M)
        room_program             = inputs.get("room_program", DEFAULT_ROOM_PROGRAM)
        generations:  int       = inputs.get("generations", GA_GENERATIONS)
        pop_size:     int       = inputs.get("pop_size", GA_POP_SIZE)
        elite_ratio:  float     = inputs.get("elite_ratio", GA_ELITE_RATIO)

        placer    = Phase05RoomPlacement()
        corridorer = Phase06Corridor()
        evaluator = Phase07Evaluate()

        def build_individual(zg: np.ndarray) -> Dict[str, Any]:
            p5_out = placer.execute(dict(
                zone_grid=zg, site_mask=site_mask, window_mask=window_mask,
                south_map=south_map, dist_map=dist_map,
                entrance=entrance, fine_h=fine_h, fine_w=fine_w,
                room_program=room_program, cell_size_m=cell_size_m,
                aspect_ratio_limit=4.0,
            ))
            p6_out = corridorer.execute({**p5_out})
            p7_out = evaluator.execute(dict(
                room_grid=p6_out["room_grid"], site_mask=site_mask,
                window_mask=window_mask, south_map=south_map,
                fine_h=fine_h, fine_w=fine_w,
                coverage_limit=COVERAGE_LIMIT,
                residential_types=[int(t) for t in RESIDENTIAL_TYPES],
            ))
            return dict(
                zone_grid    = zg,
                room_grid    = p6_out["room_grid"],
                room_id_grid = p6_out["room_id_grid"],
                placed_rooms = p6_out["placed_rooms"],
                corridor_cells = p6_out["corridor_cells"],
                scores       = p7_out["scores"],
                fitness      = p7_out["scores"]["total"],
            )

        def mutate(ind: Dict[str, Any]) -> Dict[str, Any]:
            """ゾーングリッドのランダム変異。"""
            zg = ind["zone_grid"].copy()
            H, W = fine_h, fine_w
            op = random.randint(0, 1)

            if op == 0:
                # ゾーン境界シフト: ランダムセルのゾーンを隣接ゾーンに変更
                for _ in range(3):
                    r = random.randint(0, H-1)
                    c = random.randint(0, W-1)
                    if not site_mask[r, c]:
                        continue
                    nbrs = []
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = r+dr, c+dc
                        if 0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]:
                            nbrs.append(int(zg[nr, nc]))
                    if nbrs:
                        zg[r, c] = random.choice(nbrs)
            else:
                # 部屋入替: 2 セルのゾーンを入れ替え
                valid = [(r, c) for r in range(H) for c in range(W) if site_mask[r, c]]
                if len(valid) >= 2:
                    (r1,c1),(r2,c2) = random.sample(valid, 2)
                    zg[r1,c1], zg[r2,c2] = zg[r2,c2], zg[r1,c1]

            return build_individual(zg)

        # ── 初期集団 ─────────────────────────────────────────────
        population = [build_individual(zone_grid.copy()) for _ in range(pop_size)]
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
                parent = random.choice(elite)
                child  = mutate(parent)
                new_pop.append(child)

            population = sorted(new_pop, key=lambda x: x["fitness"], reverse=True)

        best = population[0]
        stats = {
            "世代数":     generations,
            "集団サイズ": pop_size,
            "最終適応度": round(best["fitness"], 4),
        }

        return dict(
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

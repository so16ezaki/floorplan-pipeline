"""
Phase 11: 廊下動線生成 (corridor routing) — typology-aware rewrite.

Required set R = {玄関, LDK, 寝室, 浴室, トイレ, …}。
目的: 最小セル数で R を 4-連結させる。

類型 (docs/japanese_house_stats.md §F-2):
  A_less   — 廊下レス
  B_hall   — 玄関ホール型
  C_center — 中廊下型
  D_side   — 片廊下型
  E_mixed  — 混合
"""
from __future__ import annotations
import math
import random
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Any

import numpy as np

from .base import BasePhase
from config import (
    RoomType, DEFAULT_ROOM_PROGRAM, CELL_SIZE_M,
    CORRIDOR_TYPOLOGY_WEIGHTS, CORRIDOR_SOFTMAX_T,
    CORRIDOR_MAX_RATIO, CORRIDOR_HUB_MAX_CELLS,
    CORRIDOR_FALLBACK_CHAIN, CORRIDOR_BUDGET_BY_TYPOLOGY,
    CORRIDOR_REPAIR_BUDGET_RATIO,
)
from ._corridor_utils import (
    DIRS, compute_gain, core_candidates, extension_candidates,
    required_connected, required_components, required_for_connection,
    has_circulation_loop, neighbor_rooms,
)
from ._corridor_typology import (
    site_info, apply_typology_filter, bias_typology_weights,
)
from ._corridor_ng import (
    check_hard_violations, any_hard_violation,
    attempt_hard_repair, compute_soft_penalties,
)
from .phase07_evaluate import Phase07Evaluate


class Phase11Corridor(BasePhase):
    phase_num = 11
    name = "廊下動線"

    def execute(self, inputs: dict) -> dict:
        room_grid: np.ndarray = inputs["room_grid"].copy()
        room_id_grid: np.ndarray = inputs["room_id_grid"].copy()
        site_mask: np.ndarray = inputs["site_mask"]
        entrance: tuple = tuple(inputs["entrance"])
        fine_h: int = inputs["fine_h"]
        fine_w: int = inputs["fine_w"]
        cell_size_m: float = inputs.get("cell_size_m", CELL_SIZE_M)
        # deep-copy each room dict so we don't mutate fixtures / upstream state
        placed_rooms: list = [dict(r) for r in inputs.get("placed_rooms", [])]
        zone_grid = inputs.get("zone_grid")

        H, W = fine_h, fine_w

        # ── min_cells table (per room_id) ───────────────────────
        prog_min = {(int(p[0]), int(p[3])): p[1] for p in DEFAULT_ROOM_PROGRAM}
        min_by_rid: Dict[int, int] = {}
        for r in placed_rooms:
            rid = int(r.get("room_id", 0))
            if rid <= 0:
                continue
            key = (int(r.get("room_type", 0)), int(r.get("zone", 0)))
            min_by_rid[rid] = int(r.get("min_cells", prog_min.get(key, 1)))

        # ── current cell sets per room_id ───────────────────────
        cells_by_rid: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)
        for r in range(H):
            for c in range(W):
                rid = int(room_id_grid[r, c])
                if rid > 0:
                    cells_by_rid[rid].add((r, c))

        entrance_rid = int(room_id_grid[entrance[0], entrance[1]])

        # Required rooms
        required_rids: Set[int] = set()
        for room in placed_rooms:
            rid = int(room.get("room_id", 0))
            rt = int(room.get("room_type", 0))
            if rid > 0 and required_for_connection(rt):
                required_rids.add(rid)

        corridor_mask = np.zeros((H, W), dtype=bool)
        carved_cells: List[Tuple[int, int]] = []

        # ── pick typology ───────────────────────────────────────
        info = site_info(site_mask, entrance)
        # SiteContext から施工主好みと温度を取得 (ハード制約は常に優先)
        site_context = inputs.get("site_context")
        user_pref = getattr(site_context, "typology_preference", None) or {}
        user_temp = getattr(site_context, "typology_temperature", None)
        weights = bias_typology_weights(
            CORRIDOR_TYPOLOGY_WEIGHTS, info,
            n_rooms=len(placed_rooms),
            user_preference=user_pref,
        )
        effective_temp = CORRIDOR_SOFTMAX_T if user_temp is None else float(user_temp)
        seed = int(inputs.get("seed", 0))
        rng = random.Random(seed)
        forced = inputs.get("force_typology")

        if forced is not None:
            target_typology = forced
        else:
            target_typology = _softmax_pick(weights, effective_temp, rng)

        site_area = int(site_mask.sum())

        chosen_typology = target_typology
        connections_out: List[Dict[str, Any]] = []
        skipped_out: List[str] = []

        fallback_chain = CORRIDOR_FALLBACK_CHAIN.get(target_typology, ["E_mixed"])
        if forced is not None:
            # When forced, still allow fallback but mark if we had to.
            fallback_chain = CORRIDOR_FALLBACK_CHAIN.get(target_typology,
                                                        [target_typology, "E_mixed"])

        # Carry partial progress forward: each fallback step starts from the
        # previous typology's (best-so-far) corridor state rather than resetting.
        # This way C_center's partial corridor seeds E_mixed's extension.
        base_corridor = np.zeros((H, W), dtype=bool)
        base_room_grid = inputs["room_grid"].copy()
        base_room_id_grid = inputs["room_id_grid"].copy()
        base_cells = {rid: set(cs) for rid, cs in cells_by_rid.items()}
        base_carved: List[Tuple[int, int]] = []

        # best_effort: (n_connected, ng_safe(0 or 1), -cells, typ, snapshot)
        # NG-safe を優先ランキング項に入れ、接続同点なら NG 違反なしを上に。
        best_effort = None
        committed = False
        for typ in fallback_chain:
            # Per-typology budget (fraction of site area).
            ratio = CORRIDOR_BUDGET_BY_TYPOLOGY.get(typ, CORRIDOR_MAX_RATIO)
            typ_budget = int(math.floor(site_area * ratio))

            trial_corridor = base_corridor.copy()
            trial_room_grid = base_room_grid.copy()
            trial_room_id_grid = base_room_id_grid.copy()
            trial_cells = {rid: set(cs) for rid, cs in base_cells.items()}
            trial_carved: List[Tuple[int, int]] = list(base_carved)
            # B_hall 類型: 玄関ホール carve (docs §F-2 江戸期農家広間型)
            # primary target が B_hall (softmax で選ばれた or force) の場合のみ
            # 玄関ホール化を実行。fallback 経由で B_hall が来た場合は carve しない
            # (大敷地で他類型が infeasible だったケース = ホール不要な規模)。
            if typ == "B_hall" and target_typology == "B_hall":
                self._carve_entrance_hall(
                    trial_corridor, trial_room_grid, trial_room_id_grid,
                    trial_cells, trial_carved,
                    entrance=entrance, entrance_rid=entrance_rid,
                    min_by_rid=min_by_rid,
                )

            # 各 trial は独立 rng を用い、fallback の試行数に関わらず
            # 下流 (last-ditch repair / 最終選択後の routing) の rng 状態が
            # 安定するようにする。seed + typ-hash で決定的。
            trial_rng = random.Random(seed * 1000 + hash(typ) % 1000)
            ok = _route_with_typology(
                typ, trial_corridor, trial_room_grid, trial_room_id_grid,
                trial_cells, trial_carved,
                site_mask=site_mask, zone_grid=zone_grid,
                entrance=entrance, entrance_rid=entrance_rid,
                required_rids=required_rids, min_by_rid=min_by_rid,
                info=info, budget=typ_budget, rng=trial_rng,
            )
            snap = (trial_corridor, trial_room_grid, trial_room_id_grid,
                    trial_cells, trial_carved)
            n_conn = _count_connected(required_rids, entrance_rid, trial_cells,
                                      trial_corridor, trial_room_grid)
            # この typology での trial 状態に対する HARD NG 仮チェック。
            # 施工主好みで infeasible な typology が選ばれた場合に
            # NG-1/NG-3 を検出し、次候補へ fallback する。
            trial_ng = check_hard_violations(
                trial_room_grid, trial_room_id_grid, trial_corridor,
                site_mask, placed_rooms, entrance,
            )
            ng_count = len(trial_ng["NG-1"]) + len(trial_ng["NG-3"])
            ng_safe = 1 if ng_count == 0 else 0
            key = (n_conn, ng_safe, -len(trial_carved))
            if best_effort is None or key > best_effort[:3]:
                best_effort = (n_conn, ng_safe, -len(trial_carved), typ, snap)
            # 接続成立かつ NG 不発でのみ即 commit。どちらか欠ければ次の
            # fallback 類型へ進み、best_effort に最良を蓄積。
            if ok and ng_safe:
                corridor_mask, room_grid, room_id_grid, cells_by_rid, carved_cells = snap
                chosen_typology = typ
                committed = True
                break
            # A_less must not contribute partial state (it forbids carving).
            if typ != "A_less":
                # Preserve this typology's partial corridor as seed for next.
                base_corridor = trial_corridor.copy()
                base_room_grid = trial_room_grid.copy()
                base_room_id_grid = trial_room_id_grid.copy()
                base_cells = {rid: set(cs) for rid, cs in trial_cells.items()}
                base_carved = list(trial_carved)

        # ── ハード安全フォールバック ───────────────────────────
        # 選択済みチェーンでどれも ng_safe=1 に到達できない場合、
        # 残りの全類型を「最後の安全網」として試行し、NG-free な解を探す。
        # (施工主好みが infeasible な類型を強制しているケース対応)
        if not committed:
            tried_typologies = set(fallback_chain)
            remaining = [t for t in ["C_center", "E_mixed", "D_side",
                                      "B_hall", "A_less"]
                         if t not in tried_typologies]
            for typ in remaining:
                ratio = CORRIDOR_BUDGET_BY_TYPOLOGY.get(typ, CORRIDOR_MAX_RATIO)
                typ_budget = int(math.floor(site_area * ratio))
                safety_corridor = np.zeros((H, W), dtype=bool)
                safety_room_grid = inputs["room_grid"].copy()
                safety_room_id_grid = inputs["room_id_grid"].copy()
                safety_cells = {rid: set(cs)
                                for rid, cs in cells_by_rid.items()}
                safety_carved: List[Tuple[int, int]] = []
                # safety fallback 段階では B_hall 玄関ホール carve はスキップ。
                # この段階に来る = 他類型の routing が全て失敗 = ホール余地なし。
                # cells_by_rid は外側で定義された元の状態を参照するため
                # inputs["room_grid"] などから再構築する必要があるが、
                # best_effort パスで最終確定するので、このブロックは
                # 試行状態を汚染しない形で実行する。
                safety_rng = random.Random(seed * 1000 + hash(typ) % 1000)
                ok = _route_with_typology(
                    typ, safety_corridor, safety_room_grid,
                    safety_room_id_grid, safety_cells, safety_carved,
                    site_mask=site_mask, zone_grid=zone_grid,
                    entrance=entrance, entrance_rid=entrance_rid,
                    required_rids=required_rids, min_by_rid=min_by_rid,
                    info=info, budget=typ_budget, rng=safety_rng,
                )
                snap = (safety_corridor, safety_room_grid,
                        safety_room_id_grid, safety_cells, safety_carved)
                n_conn = _count_connected(required_rids, entrance_rid,
                                          safety_cells, safety_corridor,
                                          safety_room_grid)
                safety_ng = check_hard_violations(
                    safety_room_grid, safety_room_id_grid, safety_corridor,
                    site_mask, placed_rooms, entrance,
                )
                ng_count = len(safety_ng["NG-1"]) + len(safety_ng["NG-3"])
                ng_safe = 1 if ng_count == 0 else 0
                key = (n_conn, ng_safe, -len(safety_carved))
                if best_effort is None or key > best_effort[:3]:
                    best_effort = (n_conn, ng_safe, -len(safety_carved),
                                   typ, snap)
                if ok and ng_safe:
                    corridor_mask, room_grid, room_id_grid, cells_by_rid, \
                        carved_cells = snap
                    chosen_typology = typ
                    committed = True
                    break

        if not committed and best_effort is not None:
            _, _, _, btyp, snap = best_effort
            corridor_mask, room_grid, room_id_grid, cells_by_rid, carved_cells = snap
            chosen_typology = btyp

        # ── Last-ditch repair ───────────────────────────────────
        # If any required room is still unreachable, run an unconstrained
        # BFS carving path for each such room (|N|=1 cells allowed).
        if not required_connected(required_rids, cells_by_rid, corridor_mask,
                                   room_id_grid, entrance_rid, room_grid):
            repair_budget = int(math.floor(site_area * CORRIDOR_REPAIR_BUDGET_RATIO))
            _last_ditch_repair(
                corridor_mask, room_grid, room_id_grid, cells_by_rid,
                carved_cells,
                site_mask=site_mask, entrance=entrance,
                entrance_rid=entrance_rid,
                required_rids=required_rids, min_by_rid=min_by_rid,
                placed_rooms=placed_rooms, repair_budget=repair_budget,
            )

        # ── Merge unreachable BEDROOM into adjacent reachable BEDROOM ──
        # 大平屋 課題 2 (2026-04-21): 10 件以上の寝室が追加されると
        # 一部が corridor で接続できず skipped に残る。隣接する到達可能な
        # 同種 (BEDROOM) 部屋に cells を吸収してから skipped 判定する。
        # 統計的に「寝室数 > 4」は稀 (docs F-2: 4LDK 前後) なので、
        # 余剰寝室は実質的に 2 部屋分まとめた「大部屋」とみなすのが自然。
        _merge_unreachable_bedrooms(
            room_grid, room_id_grid, cells_by_rid, carved_cells,
            corridor_mask=corridor_mask, entrance_rid=entrance_rid,
            entrance=entrance, placed_rooms=placed_rooms,
            required_rids=required_rids,
        )

        # ── Prune dead-end corridor leaves ──────────────────────
        # A corridor cell with corr_deg <= 1, not adjacent to entrance-room
        # and not adjacent to a target (PRIVATE/wet) room is a dead end.
        # Restore it to the most-frequent neighbor room (if carving it back
        # preserves min_cells).
        target_types = {int(RoomType.BEDROOM), int(RoomType.BATH),
                        int(RoomType.TOILET)}
        for _ in range(20):
            removed = False
            for (r, c) in list(zip(*np.where(corridor_mask))):
                r, c = int(r), int(c)
                corr_deg = sum(1 for dr, dc in DIRS
                               if 0 <= r+dr < H and 0 <= c+dc < W
                               and corridor_mask[r+dr, c+dc])
                adj_ent = any(
                    (0 <= r+dr < H and 0 <= c+dc < W
                     and (int(room_id_grid[r+dr, c+dc]) == entrance_rid
                          or (r+dr, c+dc) == entrance))
                    for dr, dc in DIRS)
                adj_target = any(
                    (0 <= r+dr < H and 0 <= c+dc < W
                     and int(room_grid[r+dr, c+dc]) in target_types)
                    for dr, dc in DIRS)
                if corr_deg <= 1 and not adj_ent and not adj_target:
                    # restore to best neighbor room
                    tally: Dict[int, int] = {}
                    for dr, dc in DIRS:
                        nr, nc = r+dr, c+dc
                        if not (0 <= nr < H and 0 <= nc < W):
                            continue
                        nrid = int(room_id_grid[nr, nc])
                        if nrid > 0:
                            tally[nrid] = tally.get(nrid, 0) + 1
                    if not tally:
                        continue
                    best_rid = max(tally.items(), key=lambda kv: kv[1])[0]
                    best_room = next(
                        (rm for rm in placed_rooms
                         if int(rm.get("room_id", 0)) == best_rid), None)
                    if best_room is None:
                        continue
                    corridor_mask[r, c] = False
                    room_grid[r, c] = int(best_room.get("room_type", 0))
                    room_id_grid[r, c] = best_rid
                    cells_by_rid.setdefault(best_rid, set()).add((r, c))
                    if (r, c) in carved_cells:
                        carved_cells.remove((r, c))
                    removed = True
            if not removed:
                break

        # ── build connections list (one per required room sans entrance) ─
        # A required room is "connected" iff it is 4-adjacent to corridor
        # or to a PUB-type cell (entrance/LDK/DK/K). PRIVATE↔PRIVATE
        # adjacency does NOT count (would be corridor-through-bedroom).
        pub_types_set = {
            int(RoomType.ENTRANCE), int(RoomType.LIVING),
            int(RoomType.DINING),   int(RoomType.KITCHEN),
        }
        for room in placed_rooms:
            rid = int(room.get("room_id", 0))
            if rid not in required_rids or rid == entrance_rid:
                continue
            adj = False
            for (r, c) in cells_by_rid.get(rid, set()):
                for dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    if corridor_mask[nr, nc]:
                        adj = True
                        break
                    if int(room_grid[nr, nc]) in pub_types_set:
                        adj = True
                        break
                if adj:
                    break
            name = room.get("room_name", str(rid))
            if adj:
                connections_out.append(dict(
                    target_room=name,
                    path_length=0,
                    cost=0.0,
                ))
            else:
                skipped_out.append(name)

        # ── rebuild placed_rooms cells ──────────────────────────
        new_cells: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for r in range(H):
            for c in range(W):
                rid = int(room_id_grid[r, c])
                if rid > 0:
                    new_cells[rid].append((r, c))
        for room in placed_rooms:
            rid = int(room.get("room_id", 0))
            room["cells"] = new_cells.get(rid, [])
            room["area_m2"] = round(len(room["cells"]) * (cell_size_m ** 2), 1)

        # ── room_list update ────────────────────────────────────
        room_list = inputs.get("room_list")
        if room_list is not None:
            cbrid = {int(rm.get("room_id", 0)): rm.get("cells", [])
                     for rm in placed_rooms}
            updated = []
            for entry in room_list:
                rid = int(entry.get("id", 0))
                if rid in cbrid:
                    n = len(cbrid[rid])
                    entry = {**entry, "cells": n,
                             "area_m2": round(n * (cell_size_m ** 2), 1)}
                updated.append(entry)
            room_list_out = updated
        else:
            room_list_out = []

        # ── HARD NG 制約チェック ───────────────────────────────
        hard_viol = check_hard_violations(
            room_grid, room_id_grid, corridor_mask, site_mask,
            placed_rooms, entrance,
        )
        # 最大 4 回 repair を試行。min_cells strict のため、複雑ケースは
        # NG 残存として stats に報告される (Phase 3/5 側で要改善)。
        for _attempt in range(4):
            if not any_hard_violation(hard_viol):
                break
            fixable = (len(hard_viol["NG-1"]) + len(hard_viol["NG-3"])) > 0
            if not fixable:
                break
            changed = attempt_hard_repair(
                room_grid, room_id_grid, corridor_mask, site_mask,
                placed_rooms, entrance,
            )
            if not changed:
                break
            carved_cells = [(int(r), int(c))
                            for r, c in zip(*np.where(corridor_mask))]
            hard_viol = check_hard_violations(
                room_grid, room_id_grid, corridor_mask, site_mask,
                placed_rooms, entrance,
            )
        # rebuild placed_rooms cells after potential HARD repair
        _rebuilt: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for r in range(H):
            for c in range(W):
                rid = int(room_id_grid[r, c])
                if rid > 0:
                    _rebuilt[rid].append((r, c))
        for room in placed_rooms:
            rid = int(room.get("room_id", 0))
            room["cells"] = _rebuilt.get(rid, [])
            room["area_m2"] = round(len(room["cells"]) * (cell_size_m ** 2), 1)

        # ── SOFT NG ペナルティ計算 ───────────────────────────────
        soft_n, soft_pen, _soft_details = compute_soft_penalties(
            room_grid, room_id_grid, corridor_mask, placed_rooms,
        )

        # ── Phase 7 再評価 (廊下反映後の最終スコア) ─────────────
        prev_final_scores = inputs.get("final_scores") or {}
        prev_final_total = inputs.get("final_total")
        final_scores = prev_final_scores
        final_total = prev_final_total
        score_delta = None
        try:
            p7_inputs = {
                "room_grid":      room_grid,
                "room_id_grid":   room_id_grid,
                "site_mask":      site_mask,
                "window_mask":    inputs.get("window_mask", site_mask),
                "south_map":      inputs.get("south_map"),
                "coverage_limit": inputs.get("coverage_limit"),
                "residential_types": inputs.get("residential_types"),
                "fine_h":         fine_h,
                "fine_w":         fine_w,
                "placed_rooms":   placed_rooms,
                "zone_grid":      zone_grid,
            }
            # None を渡すと Phase 7 内で fallback される
            p7_inputs = {k: v for k, v in p7_inputs.items() if v is not None}
            p7_out = Phase07Evaluate()(p7_inputs)
            new_scores = p7_out.get("scores", {})
            if new_scores:
                final_scores = new_scores
                final_total = float(new_scores.get("total", prev_final_total or 0.0))
                if prev_final_total is not None:
                    score_delta = round(final_total - float(prev_final_total), 4)
        except Exception as e:
            # Phase 7 再評価失敗時はパススルー (入力が欠けてる場合等)
            pass

        # ── 類型シグネチャ carve (統計分布の最終間取り反映) ────────
        # target_typology が B_hall/C_center/D_side で carve 0 セルに
        # 収束した場合、その類型に対応する最小 1 セルを symbolic に
        # corridor 化し、最終間取りデータに類型特徴を反映させる。
        # 統計分布 (CORRIDOR_TYPOLOGY_WEIGHTS) を実測可能にするため。
        # 制約: NG-1/NG-3 を誘発しない + 寄贈部屋の min_cells を割らない。
        # chosen が fallback で別類型に化けていても、target が統計選択された
        # 類型なので signature が成立すれば target に戻してラベル一致させる。
        if (target_typology in ("B_hall", "C_center", "D_side")
                and len(carved_cells) == 0):
            placed = self._carve_typology_signature(
                target_typology, corridor_mask, room_grid, room_id_grid,
                cells_by_rid, carved_cells,
                placed_rooms=placed_rooms, site_mask=site_mask,
                entrance=entrance, entrance_rid=entrance_rid,
                min_by_rid=min_by_rid, info=info, H=H, W=W,
            )
            if placed:
                chosen_typology = target_typology

        # ── 類型ラベル: 最終 grid から独立再分類 ───────────────────
        # Phase 11 内部の target/chosen ではなく、**最終廊下構造** を
        # 基準に類型ラベルを決定する。これにより:
        #   - UI 上の類型ラベルと実間取りが必ず一致
        #   - fallback で E_mixed 経路を取っても実構造が C_center 等に
        #     適合すれば統計的に C_center と報告される
        # target_typology が統計選択されて carve 成功していればそれを
        # 優先 (fallback が効いていてもラベル維持)。
        chosen_typology = self._classify_final_typology(
            corridor_mask, room_grid, room_id_grid, site_mask,
            placed_rooms, entrance, entrance_rid, info,
            target_typology=target_typology,
        )

        # ── stats ───────────────────────────────────────────────
        loop = has_circulation_loop(corridor_mask, room_id_grid, entrance_rid)
        hard_counts = {k: len(v) for k, v in hard_viol.items() if len(v) > 0}
        stats = {
            "類型":         chosen_typology,
            "回遊":         bool(loop),
            "廊下セル数":   len(carved_cells),
            "接続成功":     f"{len(connections_out)} / "
                           f"{len([r for r in placed_rooms if int(r.get('room_id',0)) in required_rids and int(r.get('room_id',0))!=entrance_rid])}",
            "接続失敗":     ", ".join(skipped_out) if skipped_out else "なし",
            "ハード違反":   hard_counts,
            "ソフト違反":   int(soft_n),
            "ソフト減点":   float(soft_pen),
        }
        if score_delta is not None:
            stats["Phase7差分"] = score_delta

        return dict(
            grid_type="corridor_route",
            room_grid=room_grid,
            room_id_grid=room_id_grid,
            placed_rooms=placed_rooms,
            room_list=room_list_out,
            final_scores=final_scores,
            final_total=final_total,
            corridor_cells=carved_cells,
            connections=connections_out,
            skipped=skipped_out,
            zone_grid=zone_grid,
            site_mask=site_mask,
            entrance=entrance,
            fine_h=fine_h,
            fine_w=fine_w,
            cell_size_m=cell_size_m,
            stats=stats,
        )


    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _classify_final_typology(corridor_mask, room_grid, room_id_grid,
                                  site_mask, placed_rooms, entrance,
                                  entrance_rid, info, target_typology):
        """最終 grid の廊下構造から類型ラベルを決定する。

        判定順:
          1. 廊下セル 0 → A_less
          2. 全廊下セルが玄関隣接 + cells ≤ HUB_MAX → B_hall
          3. 主軸 (bbox 長手) が敷地中央軸 ±35% 以内 → C_center
          4. 主軸が side (r_min+1 / r_max-1 / c_min+1 / c_max-1) に沿う → D_side
          5. それ以外 → E_mixed

        target_typology が上記判定のどれかに matches するなら target を
        返す (tie-breaker として統計選択を尊重)。
        """
        H, W = room_grid.shape
        corr_cells = [(int(r), int(c))
                      for r, c in zip(*np.where(corridor_mask))]
        n = len(corr_cells)
        if n == 0:
            return "A_less"

        # 2. B_hall 判定
        ent_cells = set()
        if entrance_rid:
            ent_cells = {(int(r), int(c))
                         for r, c in zip(*np.where(
                             room_id_grid == entrance_rid))}
        all_adj_ent = True
        for (r, c) in corr_cells:
            if not any((r + dr, c + dc) in ent_cells for dr, dc in DIRS):
                all_adj_ent = False
                break
        if all_adj_ent and n <= CORRIDOR_HUB_MAX_CELLS:
            if target_typology in ("B_hall", "E_mixed"):
                return target_typology if target_typology == "B_hall" \
                       else "B_hall"
            return "B_hall"

        # 3/4. C_center vs D_side: 主軸と中央からの偏差で判定
        rs = [r for r, _ in corr_cells]
        cs = [c for _, c in corr_cells]
        r_span = max(rs) - min(rs)
        c_span = max(cs) - min(cs)
        site_cy = info.get("cy", H / 2.0)
        site_cx = info.get("cx", W / 2.0)
        r_min = info.get("r_min", 0)
        r_max = info.get("r_max", H - 1)
        c_min = info.get("c_min", 0)
        c_max = info.get("c_max", W - 1)
        site_h = max(1, r_max - r_min + 1)
        site_w = max(1, c_max - c_min + 1)

        # C_center / D_side 判定:
        #   - C_center: 全セルの主軸座標が敷地中心 ±max(1, site_dim*0.12)
        #     以内 (細グリッドで 8×8 → ±1.0, 16×16 → ±2.0 許容)
        #   - D_side : 全セルの主軸座標が側寄り 1-2 cell 以内
        # filter 関数は厳密 ±1.0 だが、ラベル分類は最終構造の「概ね中央」
        # を captures するため少し緩める。
        if c_span >= r_span and c_span >= 1:
            # 水平主軸
            tol_center = max(1.0, site_h * 0.12)
            tol_side = max(1.0, site_h * 0.12)
            max_r_off = max(abs(r - site_cy) for r in rs)
            if max_r_off <= tol_center:
                return "C_center"
            # side-axis: 全セルが r_min+1 or r_max-1 の近傍行 (±tol_side)
            side_near_top = max(abs(r - (r_min + 1)) for r in rs) <= tol_side
            side_near_bot = max(abs(r - (r_max - 1)) for r in rs) <= tol_side
            if side_near_top or side_near_bot:
                return "D_side"
        elif r_span > c_span and r_span >= 1:
            tol_center = max(1.0, site_w * 0.12)
            tol_side = max(1.0, site_w * 0.12)
            max_c_off = max(abs(c - site_cx) for c in cs)
            if max_c_off <= tol_center:
                return "C_center"
            side_near_left = max(abs(c - (c_min + 1)) for c in cs) <= tol_side
            side_near_right = max(abs(c - (c_max - 1)) for c in cs) <= tol_side
            if side_near_left or side_near_right:
                return "D_side"
        # fallback
        return "E_mixed"

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _carve_typology_signature(typology, corridor_mask, room_grid,
                                   room_id_grid, cells_by_rid, carved,
                                   placed_rooms, site_mask, entrance,
                                   entrance_rid, min_by_rid, info, H, W):
        """chosen_typology に対応する最小 1 セルを corridor 化する。

        target_typology が統計的に carve を伴うべき (B_hall/C_center/D_side)
        なのに routing が 0 セルで完結した場合に、類型特徴を最終間取り
        に symbolic に反映させる。

        戦略:
          - 候補セル = 敷地内 PUB-zone (LDK/DINING/KITCHEN) 部屋セル
          - typology フィルタで候補絞込:
              B_hall   : entrance 4-隣接のみ
              C_center : 敷地中心軸 ±1 (h axis: row=cy, v axis: col=cx)
              D_side   : 玄関対面側の内側 1 セル
          - donor 部屋の len(cells) > min_cells を満たすセルのみ選定
          - 選定後 NG-1/NG-3/NG-22 を誘発しないことを検証、失敗時はスキップ

        Returns:
          True  — 1 セル carve 成功
          False — 候補なし / NG 違反で carve 断念 (A_less に降格される)
        """
        from ._corridor_typology import apply_typology_filter
        # Donor 候補: PUB 部屋優先 (LDK/DINING/KITCHEN)。
        # C_center/D_side の central/side-axis が PUB を含まないケース
        # (大敷地で LDK が南半、軸は PRI 側) 向けに BEDROOM も候補化。
        # STORAGE も余剰空間として donor 可。ENTRANCE/BATH/TOILET は保護。
        PUB_DONOR = {int(RoomType.LIVING), int(RoomType.DINING),
                     int(RoomType.KITCHEN)}
        PRI_DONOR_OK = {int(RoomType.BEDROOM), int(RoomType.STORAGE)}
        pub_candidates = []
        pri_candidates = []
        for r in range(H):
            for c in range(W):
                if not site_mask[r, c]:
                    continue
                if corridor_mask[r, c]:
                    continue
                rtype = int(room_grid[r, c])
                rid = int(room_id_grid[r, c])
                # donor 部屋の min_cells を死守
                if len(cells_by_rid.get(rid, set())) <= min_by_rid.get(rid, 1):
                    continue
                if rtype in PUB_DONOR:
                    pub_candidates.append((r, c))
                elif rtype in PRI_DONOR_OK:
                    pri_candidates.append((r, c))
        candidates = pub_candidates + pri_candidates
        if not candidates:
            return False

        # typology フィルタ適用
        filtered = apply_typology_filter(
            typology, candidates,
            entrance=entrance, entrance_rid=entrance_rid,
            room_id_grid=room_id_grid, cells_by_rid=cells_by_rid,
            corridor_mask=corridor_mask, info=info,
        )
        if not filtered:
            # フィルタで 0 件 — typology mask に該当する PUB セルなし
            return False

        # 境界制約: 候補は donor 部屋の「ふち」(= 他部屋 / 玄関 / 既存廊下
        # に 4-隣接) でなければならない。これが無いと LDK などの中央に
        # ポツンと孤立廊下セルが carve されてしまう (例: C_center が
        # 中央軸でフィルタするが軸上のセルが LDK 内部深部の場合)。
        er, ec = entrance

        def _at_room_boundary(r: int, c: int) -> bool:
            own_rid = int(room_id_grid[r, c])
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if (nr, nc) == (er, ec):
                    return True
                if corridor_mask[nr, nc]:
                    return True
                if int(room_id_grid[nr, nc]) != own_rid:
                    return True
            return False

        filtered = [cell for cell in filtered if _at_room_boundary(*cell)]
        if not filtered:
            # 境界候補なし — stray 廊下を避けるため signature carve を断念
            return False

        # スコア: 玄関に近い + 部屋中心に近すぎない (端寄せ)

        def score(cell):
            r, c = cell
            dist_ent = abs(r - er) + abs(c - ec)
            return -dist_ent

        filtered.sort(key=score, reverse=True)

        # 各候補を順に試行 — NG を誘発しないものを採用
        for (r, c) in filtered:
            orig_type = int(room_grid[r, c])
            orig_rid = int(room_id_grid[r, c])
            # 暫定 carve
            corridor_mask[r, c] = True
            room_grid[r, c] = int(RoomType.CORRIDOR)
            room_id_grid[r, c] = 0
            if (r, c) in cells_by_rid.get(orig_rid, set()):
                cells_by_rid[orig_rid].discard((r, c))
            # NG チェック
            ng = check_hard_violations(
                room_grid, room_id_grid, corridor_mask, site_mask,
                placed_rooms, entrance,
            )
            if not any_hard_violation(ng):
                carved.append((r, c))
                # placed_rooms の cells も更新
                for room in placed_rooms:
                    if int(room.get("room_id", 0)) == orig_rid:
                        room["cells"] = [cc for cc in room.get("cells", [])
                                         if tuple(cc) != (r, c)]
                        break
                return True
            # revert
            corridor_mask[r, c] = False
            room_grid[r, c] = orig_type
            room_id_grid[r, c] = orig_rid
            cells_by_rid.setdefault(orig_rid, set()).add((r, c))
        return False

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _carve_entrance_hall(corridor_mask, room_grid, room_id_grid,
                              cells_by_rid, carved,
                              entrance, entrance_rid, min_by_rid):
        """B_hall 類型用: 玄関に隣接する「ホール」セルを CORRIDOR 化する。

        docs §F-2 B ホール型: 玄関ホール 1-3 畳のハブ。50㎡ 級小敷地でも
        広間型住宅として成立するパターン。

        Strategy:
        1. 玄関部屋が min_cells を超えるセルを持つなら、ドアから遠い
           非ドア セルを廊下化 (土間+ホール 内部分割)
        2. 足りなければ、玄関セルに 4-隣接する PUB-zone 部屋 (LDK/DINING/
           KITCHEN) のセルを借りる。donor 部屋の cells - 1 >= min_cells を
           保証する範囲で最大 HUB_MAX_CELLS まで。
        """
        door_r, door_c = entrance
        ent_cells = set(cells_by_rid.get(entrance_rid, set()))
        if not ent_cells:
            return
        ent_min = int(min_by_rid.get(entrance_rid, 1))
        H, W = room_grid.shape
        carved_count = 0
        hub_max = CORRIDOR_HUB_MAX_CELLS

        # ── Step 1: 玄関 overflow セル (min を超えている分) を廊下化
        if len(ent_cells) > ent_min:
            non_door = [(r, c) for (r, c) in ent_cells
                        if (r, c) != (door_r, door_c)]
            non_door.sort(key=lambda rc:
                          abs(rc[0] - door_r) + abs(rc[1] - door_c),
                          reverse=True)
            can_carve = min(len(ent_cells) - ent_min, hub_max - carved_count)
            for (r, c) in non_door[:can_carve]:
                _carve((r, c), corridor_mask, room_grid, room_id_grid,
                       cells_by_rid, carved)
                carved_count += 1

        # ── Step 2: 足りなければ隣接 PUB (LDK/DINING/KITCHEN) から借用
        pub_donor_types = {int(RoomType.LIVING), int(RoomType.DINING),
                            int(RoomType.KITCHEN)}
        if carved_count < 1:  # 最低 1 セルはホール化したい
            # ent_cells (既に一部 carve された場合は残り) を再取得
            current_ent = list(cells_by_rid.get(entrance_rid, set()))
            donor_candidates: List[Tuple[int, int, int]] = []  # (dist, r, c)
            seen_cells = set()
            for (er, ec) in current_ent:
                for dr, dc in DIRS:
                    nr, nc = er + dr, ec + dc
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    if (nr, nc) in seen_cells:
                        continue
                    if corridor_mask[nr, nc]:
                        continue
                    donor_rid = int(room_id_grid[nr, nc])
                    if donor_rid <= 0 or donor_rid == entrance_rid:
                        continue
                    donor_type = int(room_grid[nr, nc])
                    if donor_type not in pub_donor_types:
                        continue
                    # donor 部屋が 1 セル失っても min を保てるか
                    donor_cells_now = len(cells_by_rid.get(donor_rid, set()))
                    donor_min = int(min_by_rid.get(donor_rid, 1))
                    if donor_cells_now - 1 < donor_min:
                        continue
                    seen_cells.add((nr, nc))
                    # ドアから距離 (遠いほど良い = ホールらしい)
                    dist = abs(nr - door_r) + abs(nc - door_c)
                    donor_candidates.append((dist, nr, nc))
            donor_candidates.sort(reverse=True)
            for _, r, c in donor_candidates:
                if carved_count >= hub_max or carved_count >= 2:
                    break
                # 再確認 (前のループで donor 部屋が更に削られた場合)
                donor_rid = int(room_id_grid[r, c])
                if donor_rid <= 0 or donor_rid == entrance_rid:
                    continue
                donor_cells_now = len(cells_by_rid.get(donor_rid, set()))
                donor_min = int(min_by_rid.get(donor_rid, 1))
                if donor_cells_now - 1 < donor_min:
                    continue
                _carve((r, c), corridor_mask, room_grid, room_id_grid,
                       cells_by_rid, carved)
                carved_count += 1


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
def _count_connected(required_rids, entrance_rid, cells_by_rid,
                     corridor_mask, room_grid) -> int:
    """Count required rids (excluding entrance) that are 4-adjacent to
    corridor OR to a PUB-type room cell."""
    pub_types = {int(RoomType.ENTRANCE), int(RoomType.LIVING),
                 int(RoomType.DINING), int(RoomType.KITCHEN)}
    H, W = corridor_mask.shape
    n = 0
    for rid in required_rids:
        if rid == entrance_rid:
            n += 1
            continue
        adj = False
        for (r, c) in cells_by_rid.get(rid, set()):
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if corridor_mask[nr, nc] or int(room_grid[nr, nc]) in pub_types:
                    adj = True
                    break
            if adj:
                break
        if adj:
            n += 1
    return n


def _softmax_pick(weights: Dict[str, float], T: float, rng: random.Random) -> str:
    keys = list(weights.keys())
    vals = [weights[k] for k in keys]
    if T <= 0:
        return keys[int(np.argmax(vals))]
    # softmax(log(w)/T)
    logits = [math.log(max(v, 1e-9)) / max(T, 1e-6) for v in vals]
    m = max(logits)
    exps = [math.exp(l - m) for l in logits]
    s = sum(exps)
    probs = [e / s for e in exps]
    x = rng.random()
    acc = 0.0
    for k, p in zip(keys, probs):
        acc += p
        if x <= acc:
            return k
    return keys[-1]


def _carve(cell: Tuple[int, int], corridor_mask, room_grid, room_id_grid,
           cells_by_rid: Dict[int, Set[Tuple[int, int]]], carved: List):
    r, c = cell
    rid = int(room_id_grid[r, c])
    if rid > 0 and cell in cells_by_rid.get(rid, set()):
        cells_by_rid[rid].discard(cell)
    corridor_mask[r, c] = True
    room_grid[r, c] = int(RoomType.CORRIDOR)
    room_id_grid[r, c] = 0
    carved.append(cell)


def _route_with_typology(
    typology: str,
    corridor_mask: np.ndarray,
    room_grid: np.ndarray,
    room_id_grid: np.ndarray,
    cells_by_rid: Dict[int, Set[Tuple[int, int]]],
    carved: List[Tuple[int, int]],
    *,
    site_mask: np.ndarray,
    zone_grid,
    entrance: Tuple[int, int],
    entrance_rid: int,
    required_rids: Set[int],
    min_by_rid: Dict[int, int],
    info: Dict[str, Any],
    budget: int,
    rng: random.Random,
) -> bool:
    """
    Returns True if R ends up connected within budget.
    A_less is special: only allowed if already connected.
    """
    # Early exit: already connected?
    if required_connected(required_rids, cells_by_rid, corridor_mask,
                           room_id_grid, entrance_rid, room_grid):
        if typology == "A_less":
            return True
        # For other typologies we still return True (no corridor needed).
        return True

    if typology == "A_less":
        # A_less forbids carving. Since R is not connected, fail.
        return False

    # Hub constraint for B_hall
    hub_limit = min(CORRIDOR_HUB_MAX_CELLS, budget) if typology == "B_hall" else budget

    for _step in range(budget + 1):
        if len(carved) >= hub_limit:
            break
        if required_connected(required_rids, cells_by_rid, corridor_mask,
                               room_id_grid, entrance_rid, room_grid):
            return True
        # Build candidate set under typology constraint
        cands = core_candidates(site_mask, room_id_grid, corridor_mask,
                                cells_by_rid, min_by_rid,
                                entrance_rid, entrance, room_grid)
        filtered = apply_typology_filter(
            typology, cands,
            entrance_rid=entrance_rid, room_id_grid=room_id_grid,
            cells_by_rid=cells_by_rid, corridor_mask=corridor_mask,
            info=info, entrance=entrance,
        )
        if not filtered:
            # allow extension (|N|=1). For E_mixed (last-resort mode)
            # accept extension cells even without typology filtering —
            # they let us reach rooms that have no multi-room junction.
            ext = extension_candidates(site_mask, room_id_grid, corridor_mask,
                                       cells_by_rid, min_by_rid,
                                       entrance_rid, entrance, room_grid)
            if typology == "E_mixed":
                filtered = list(ext)
            else:
                filtered = apply_typology_filter(
                    typology, ext,
                    entrance_rid=entrance_rid, room_id_grid=room_id_grid,
                    cells_by_rid=cells_by_rid, corridor_mask=corridor_mask,
                    info=info, entrance=entrance,
                )
        if not filtered:
            # stuck
            return False
        # Score all
        scored = []
        for cell in filtered:
            g = compute_gain(cell[0], cell[1], cells_by_rid, min_by_rid,
                             room_id_grid, corridor_mask, site_mask,
                             zone_grid, entrance_rid, required_rids, room_grid)
            scored.append((g, cell))
        # prefer gain-maximizing but allow softmax sampling
        scored.sort(reverse=True, key=lambda x: x[0])
        # If best gain is strongly negative and R still disconnected, try anyway
        best_gain, best_cell = scored[0]

        if CORRIDOR_SOFTMAX_T > 0 and len(scored) > 1:
            # sample among top-K
            K = min(5, len(scored))
            top = scored[:K]
            weights = {i: math.exp(g / max(CORRIDOR_SOFTMAX_T, 1e-6))
                       for i, (g, _) in enumerate(top)}
            sw = sum(weights.values())
            x = rng.random() * sw
            acc = 0.0
            pick_i = 0
            for i, w in weights.items():
                acc += w
                if x <= acc:
                    pick_i = i
                    break
            best_cell = top[pick_i][1]

        _carve(best_cell, corridor_mask, room_grid, room_id_grid,
               cells_by_rid, carved)

    return required_connected(required_rids, cells_by_rid, corridor_mask,
                               room_id_grid, entrance_rid, room_grid)


# ─────────────────────────────────────────────────────────────────
# Last-ditch repair: per unreachable required room, BFS a carveable
# path to the hub (corridor ∪ PUB rooms) ignoring typology constraints.
# Aggressive: |N|=1 cells allowed, shape penalty ignored.
# ─────────────────────────────────────────────────────────────────
def _hub_cell(r, c, corridor_mask, room_grid, entrance_rid, room_id_grid) -> bool:
    pub_types = {int(RoomType.ENTRANCE), int(RoomType.LIVING),
                 int(RoomType.DINING), int(RoomType.KITCHEN)}
    if corridor_mask[r, c]:
        return True
    if int(room_grid[r, c]) in pub_types:
        return True
    if int(room_id_grid[r, c]) == entrance_rid:
        return True
    return False


def _room_is_connected(rid: int,
                       cells_by_rid,
                       corridor_mask, room_grid, room_id_grid,
                       entrance_rid: int) -> bool:
    H, W = corridor_mask.shape
    pub_types = {int(RoomType.ENTRANCE), int(RoomType.LIVING),
                 int(RoomType.DINING), int(RoomType.KITCHEN)}
    for (r, c) in cells_by_rid.get(rid, set()):
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if corridor_mask[nr, nc]:
                return True
            if int(room_grid[nr, nc]) in pub_types:
                return True
            if int(room_id_grid[nr, nc]) == entrance_rid:
                return True
    return False


def _relaxed_can_carve(r, c, rid, cells_by_rid, min_by_rid,
                       min_floor: int = 1) -> bool:
    """can_carve but tolerates going below min_cells down to min_floor.
    Still requires the remaining cells stay 4-connected."""
    from ._corridor_utils import is_4connected, bbox_ar
    cells = cells_by_rid.get(rid)
    if not cells or (r, c) not in cells:
        return False
    remaining = cells - {(r, c)}
    if len(remaining) < min_floor:
        return False
    if not is_4connected(remaining):
        return False
    if bbox_ar(remaining) > 8.0:
        return False
    return True


def _merge_unreachable_bedrooms(room_grid, room_id_grid, cells_by_rid,
                                 carved_cells, *, corridor_mask,
                                 entrance_rid, entrance, placed_rooms,
                                 required_rids):
    """到達不能な BEDROOM を隣接する到達可能 BEDROOM に吸収する。

    Phase 11 の corridor routing + last-ditch repair でも接続できなかった
    寝室は、本来 Phase 5 で increase された「余剰」寝室である可能性が
    高い。隣接する到達可能寝室に cells を再割り当てすることで「1 部屋
    分大きい寝室」として扱い、skipped を減らす。

    対象が見つからない場合 (孤立している場合) は何もしない。
    """
    pub_types = {int(RoomType.ENTRANCE), int(RoomType.LIVING),
                 int(RoomType.DINING), int(RoomType.KITCHEN)}
    H, W = room_grid.shape

    def _is_reachable(rid: int) -> bool:
        for (r, c) in cells_by_rid.get(rid, set()):
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if corridor_mask[nr, nc]:
                    return True
                if int(room_grid[nr, nc]) in pub_types:
                    return True
                if int(room_id_grid[nr, nc]) == entrance_rid:
                    return True
        return False

    room_by_id = {int(rm.get("room_id", 0)): rm for rm in placed_rooms
                   if int(rm.get("room_id", 0)) > 0}
    bedroom_type = int(RoomType.BEDROOM)

    # 反復: 1 回マージすると隣接関係が変わり、連鎖的に到達可能になる
    # 可能性があるため、変化が止まるまで回す (最大 8 回)。
    for _it in range(8):
        changed = False
        for rid in list(required_rids):
            if rid == entrance_rid:
                continue
            room = room_by_id.get(rid)
            if room is None:
                continue
            if int(room.get("room_type", 0)) != bedroom_type:
                continue
            if _is_reachable(rid):
                continue
            # 隣接する到達可能な BEDROOM rid を探す
            donor_rid = None
            best_adj = -1
            for orid in required_rids:
                if orid == rid or orid == entrance_rid:
                    continue
                other = room_by_id.get(orid)
                if other is None:
                    continue
                if int(other.get("room_type", 0)) != bedroom_type:
                    continue
                if not _is_reachable(orid):
                    continue
                # 4-adjacency count
                n_adj = 0
                for (r, c) in cells_by_rid.get(rid, set()):
                    for dr, dc in DIRS:
                        nr, nc = r + dr, c + dc
                        if not (0 <= nr < H and 0 <= nc < W):
                            continue
                        if int(room_id_grid[nr, nc]) == orid:
                            n_adj += 1
                if n_adj > best_adj:
                    best_adj = n_adj
                    donor_rid = orid
            if donor_rid is None or best_adj <= 0:
                continue
            # マージ: rid の全セルを donor_rid に書き換える
            for (r, c) in list(cells_by_rid.get(rid, set())):
                room_id_grid[r, c] = donor_rid
                # room_grid[r,c] は既に BEDROOM なので変更不要
                cells_by_rid.setdefault(donor_rid, set()).add((r, c))
            cells_by_rid[rid] = set()
            # マージ済み rid は required から除外 (connections 判定・skipped
            # 判定から外す)。placed_rooms 側は rebuild で cells=[] になる。
            required_rids.discard(rid)
            changed = True
        if not changed:
            break


def _last_ditch_repair(corridor_mask, room_grid, room_id_grid,
                       cells_by_rid, carved,
                       *, site_mask, entrance, entrance_rid,
                       required_rids, min_by_rid, placed_rooms,
                       repair_budget: int):
    """For each still-disconnected required room, run a BFS from one of
    its cells to any hub cell, through carveable neighbors, then carve
    the intermediate non-room cells as corridor.

    Cells are 'carveable' if they are interior, not entrance, and carving
    preserves the source room's min_cells + connectivity (checked via
    can_carve). The path itself becomes corridor, except the start cell
    (stays part of the required room) — we only need its 4-neighbor to
    become corridor for the room to be counted connected.
    """
    H, W = corridor_mask.shape
    # process rooms with smaller cell counts first (harder to sacrifice cells)
    targets = [rid for rid in required_rids if rid != entrance_rid]
    targets.sort(key=lambda r: len(cells_by_rid.get(r, set())))

    # Two passes: first strict (respect min_cells), then relaxed (let tiny
    # rooms shrink below min down to a floor) — unreachable rooms are worse
    # than a slightly-undersized room.
    for pass_idx in range(2):
        strict = (pass_idx == 0)
        for rid in targets:
            if _room_is_connected(rid, cells_by_rid, corridor_mask, room_grid,
                                  room_id_grid, entrance_rid):
                continue
            if len(carved) >= repair_budget:
                return
            _repair_one_room(
                rid, corridor_mask, room_grid, room_id_grid,
                cells_by_rid, carved,
                site_mask=site_mask, entrance=entrance,
                entrance_rid=entrance_rid,
                min_by_rid=min_by_rid, repair_budget=repair_budget,
                strict=strict,
            )


def _repair_one_room(rid, corridor_mask, room_grid, room_id_grid,
                     cells_by_rid, carved,
                     *, site_mask, entrance, entrance_rid,
                     min_by_rid, repair_budget: int, strict: bool):
    H, W = corridor_mask.shape
    from ._corridor_utils import can_carve

    def _carve_ok(r, c, n_rid):
        if strict:
            return can_carve(r, c, n_rid, cells_by_rid, min_by_rid,
                             max_ar=8.0)
        return _relaxed_can_carve(r, c, n_rid, cells_by_rid, min_by_rid,
                                  min_floor=1)

    # BFS over the grid; source = cells adjacent to rid; target = hub cell
    src_cells = set()
    for (r, c) in cells_by_rid.get(rid, set()):
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and site_mask[nr, nc]:
                src_cells.add((nr, nc))
    if not src_cells:
        return

    from collections import deque
    parent: Dict[Tuple[int, int], Tuple[int, int] | None] = {}
    q = deque()
    for cell in src_cells:
        r, c = cell
        if _hub_cell(r, c, corridor_mask, room_grid, entrance_rid,
                     room_id_grid):
            parent[cell] = None
            q.append(cell)
            continue
        nrid = int(room_id_grid[r, c])
        if nrid == rid:
            continue
        if nrid > 0 and _carve_ok(r, c, nrid):
            parent[cell] = None
            q.append(cell)
        elif nrid == 0:
            parent[cell] = None
            q.append(cell)

    found = None
    while q:
        cur = q.popleft()
        r, c = cur
        if _hub_cell(r, c, corridor_mask, room_grid, entrance_rid,
                     room_id_grid):
            found = cur
            break
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if not site_mask[nr, nc]:
                continue
            n = (nr, nc)
            if n in parent:
                continue
            n_rid = int(room_id_grid[nr, nc])
            if n_rid == rid:
                continue
            if _hub_cell(nr, nc, corridor_mask, room_grid, entrance_rid,
                         room_id_grid):
                parent[n] = cur
                q.append(n)
                continue
            if n_rid > 0:
                if _carve_ok(nr, nc, n_rid):
                    parent[n] = cur
                    q.append(n)
                continue
            if n_rid == 0:
                parent[n] = cur
                q.append(n)

    if found is None:
        return

    # Reconstruct path. path[0] = found (hub-side), path[-1] = src (rid-adj).
    path = []
    cur = found
    while cur is not None:
        path.append(cur)
        cur = parent[cur]

    # Simulate the entire path carve in a scratch copy of cells_by_rid:
    # for every non-hub path cell, tentatively remove it from its rid's set
    # and verify (min_cells floor, 4-connectivity) holds. If any step fails,
    # abort the whole repair for this room — no side effects.
    from ._corridor_utils import is_4connected
    scratch: Dict[int, Set[Tuple[int, int]]] = {}
    floor_map = min_by_rid if strict else {rid: 1 for rid in min_by_rid}
    to_carve: List[Tuple[int, int]] = []
    for (r, c) in path:
        if _hub_cell(r, c, corridor_mask, room_grid, entrance_rid,
                     room_id_grid):
            continue
        n_rid = int(room_id_grid[r, c])
        if n_rid > 0:
            if n_rid not in scratch:
                scratch[n_rid] = set(cells_by_rid.get(n_rid, set()))
            cells = scratch[n_rid]
            if (r, c) not in cells:
                return
            remaining = cells - {(r, c)}
            if len(remaining) < floor_map.get(n_rid, 1):
                return
            if not is_4connected(remaining):
                return
            scratch[n_rid] = remaining
        to_carve.append((r, c))
    if len(carved) + len(to_carve) > repair_budget:
        return
    for (r, c) in to_carve:
        _carve((r, c), corridor_mask, room_grid, room_id_grid,
               cells_by_rid, carved)

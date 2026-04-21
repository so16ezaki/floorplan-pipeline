"""
Phase 9: 局所修復

GA で残った小さな違反を局所修正する。
  1. 孤立部屋セル (≤ threshold 連結) → 近傍の部屋へ吸収
  2. LDK 矩形化    (bbox 内の未割当 or 他部屋セルを LDK に吸収)
  3. 薄肉セル吸収   (1 セル突出 / 1 セル階段 = 2x2 裏打ちなし)
                    → 隣接同ゾーン部屋へ再割当 (最も bad セル数が減る flip)
"""
from __future__ import annotations
from collections import deque
from typing import List, Dict, Any
import numpy as np
from .base import BasePhase
from config import Zone, RoomType, ISOLATION_THRESHOLD, CELL_SIZE_M
_WET_TYPES_PH9 = {int(RoomType.BATH), int(RoomType.TOILET)}
from .phase07_evaluate import Phase07Evaluate
from config import COVERAGE_LIMIT, RESIDENTIAL_TYPES


class Phase09Repair(BasePhase):
    phase_num = 9
    name = "局所修復"

    def execute(self, inputs: dict) -> dict:
        room_grid:     np.ndarray = inputs["best_room_grid"] if "best_room_grid" in inputs else inputs["room_grid"]
        room_id_grid:  np.ndarray = inputs.get("best_room_id_grid", inputs.get("room_id_grid"))
        placed_rooms:  list       = [dict(r) for r in inputs.get("best_placed_rooms", inputs.get("placed_rooms", []))]
        zone_grid:     np.ndarray = inputs["zone_grid"]
        site_mask:     np.ndarray = inputs["site_mask"]
        window_mask:   np.ndarray = inputs["window_mask"]
        entrance:      tuple      = inputs["entrance"]
        fine_h:        int        = inputs["fine_h"]
        fine_w:        int        = inputs["fine_w"]
        cell_size_m:   float      = inputs.get("cell_size_m", CELL_SIZE_M)
        before_scores: dict       = inputs.get("best_scores", inputs.get("before_scores", {}))
        threshold:     int        = inputs.get("isolation_threshold", ISOLATION_THRESHOLD)
        wet_mask                    = inputs.get("wet_mask")
        wet_mask_arr = (np.asarray(wet_mask, dtype=bool)
                        if wet_mask is not None else None)

        def _wet_coverage_ok():
            """全 wet 部屋 (BATH/TOILET) が wet_mask に ≥1 セル保持しているか。
            ハード制約: 水回り部屋は wet_mask 外へ完全移動してはならない。"""
            if wet_mask_arr is None:
                return True
            for room in placed_rooms:
                if int(room.get("room_type", 0)) not in _WET_TYPES_PH9:
                    continue
                cells = room.get("cells") or []
                if not cells:
                    continue
                if not any(wet_mask_arr[int(r), int(c)] for (r, c) in cells):
                    return False
            return True

        room_grid = room_grid.copy()
        if room_id_grid is not None:
            room_id_grid = room_id_grid.copy()

        repairs: List[Dict[str, Any]] = []
        H, W = fine_h, fine_w

        # ── 玄関ドアセルの不変性 ────────────────────────────────
        # entrance (er, ec) は「玄関ドアの座標」。以降の全修復パスで
        # このセルを他部屋/廊下/空きに書き換えることを禁止する。
        # 玄関部屋の seed でもあるため、このセルが ENTRANCE でなくなる
        # と「玄関ドアと玄関部屋が離れる」という不整合が生じる。
        er, ec = entrance
        entrance_rid = int(room_id_grid[er, ec]) if room_id_grid is not None else 0

        def is_locked(r, c):
            return (r, c) == (er, ec)

        # ── 飛び地防止: 部屋が 4-連結のまま保たれるかチェック ────
        def room_connected(rid: int) -> bool:
            """room_id_grid 上で rid のセルが 4-連結な 1 成分かを判定。
            セル 0 個ならば True (空部屋は connectivity 問題にしない)。"""
            if room_id_grid is None or rid <= 0:
                return True
            rs, cs = np.where(room_id_grid == rid)
            if len(rs) <= 1:
                return True
            start = (int(rs[0]), int(cs[0]))
            seen = {start}
            q = deque([start])
            while q:
                cr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if (nr, nc) in seen:
                        continue
                    if (0 <= nr < H and 0 <= nc < W
                            and int(room_id_grid[nr, nc]) == rid):
                        seen.add((nr, nc))
                        q.append((nr, nc))
            return len(seen) == len(rs)

        # ── スコア退行ガード用ヘルパ ─────────────────────────────
        # 各修復パスを実行後、総合スコアが低下したらスナップショットに
        # 戻す。Phase 8 best が最良解である保証を Phase 9 でも維持する。
        evaluator = Phase07Evaluate()

        def snapshot():
            return dict(
                rg  = room_grid.copy(),
                rid = room_id_grid.copy() if room_id_grid is not None else None,
                cells_per_room = [list(r.get("cells", [])) for r in placed_rooms],
                repairs_len = len(repairs),
            )

        def restore(snap):
            np.copyto(room_grid, snap["rg"])
            if room_id_grid is not None and snap["rid"] is not None:
                np.copyto(room_id_grid, snap["rid"])
            for room, cs in zip(placed_rooms, snap["cells_per_room"]):
                room["cells"] = cs
            del repairs[snap["repairs_len"]:]

        def eval_scores():
            p7 = evaluator.execute(dict(
                room_grid=room_grid, room_id_grid=room_id_grid,
                placed_rooms=placed_rooms, zone_grid=zone_grid,
                wet_mask=inputs.get("wet_mask"), site_mask=site_mask,
                window_mask=window_mask,
                south_map=inputs.get("south_map", np.zeros((H, W))),
                dir_maps=inputs.get("dir_maps"),
                fine_h=fine_h, fine_w=fine_w,
                coverage_limit=COVERAGE_LIMIT,
                residential_types=[int(t) for t in RESIDENTIAL_TYPES],
            ))
            return p7["scores"]

        reverted_passes = []
        if before_scores:
            prev_scores = dict(before_scores)
        else:
            prev_scores = eval_scores()

        def composite(sc):
            """複合指標: total を主軸に rect_score を加点、aspect 超過を減点。
            重み付け:
              total:  1.0 (主指標)
              rect:   0.5 (矩形度改善を大きく評価して階段除去を促進)
              aspect: 0.15 × max(0, aspect_max - 2.0) を減点
            """
            return (float(sc.get("total", 0.0))
                  + 0.5 * float(sc.get("rect_score", 1.0))
                  - 0.15 * max(0.0, float(sc.get("aspect_max", 1.0)) - 2.0))

        def guard(pass_name):
            """パス後に composite が下がる / wet カバレッジが失われれば restore。"""
            class G:
                def __enter__(self_inner):
                    self_inner.snap = snapshot()
                    return self_inner
                def __exit__(self_inner, *a):
                    nonlocal prev_scores
                    new_scores = eval_scores()
                    prev_q = composite(prev_scores)
                    new_q  = composite(new_scores)
                    # ハード制約: wet 部屋が wet_mask から完全離脱 → 必ず revert
                    if not _wet_coverage_ok():
                        restore(self_inner.snap)
                        reverted_passes.append(
                            f"{pass_name} (wet 部屋が wet_mask 外へ離脱)"
                        )
                    elif new_q < prev_q - 1e-6:
                        restore(self_inner.snap)
                        reverted_passes.append(
                            f"{pass_name} (Δcomp={new_q - prev_q:+.3f})"
                        )
                    else:
                        prev_scores = new_scores
                    return False
            return G()

        # ── 孤立セル修復: 同種 room_type の threshold 以下コンポーネントを
        #    近傍の別部屋へ吸収する (廊下化はせず、別室に併合)。
        #    ただしコンポーネントサイズが DEFAULT_ROOM_PROGRAM の min 以上
        #    なら正規の部屋なので吸収しない (トイレ 2 セル等の消失防止)。
        from config import DEFAULT_ROOM_PROGRAM as _DRP_ISO
        _iso_min = {(int(p[0]), int(p[3])): p[1] for p in _DRP_ISO}
        with guard("孤立セル"):
            visited_comp = set()
            for r in range(H):
                for c in range(W):
                    if not site_mask[r, c] or room_grid[r, c] == 0:
                        continue
                    if (r, c) in visited_comp:
                        continue
                    comp = self._flood_component(room_grid, r, c, room_grid[r, c], H, W)
                    for cc_ in comp:
                        visited_comp.add(cc_)
                    if len(comp) > threshold:
                        continue
                    if any(is_locked(cr, cc) for cr, cc in comp):
                        continue
                    # 部屋消失防止: comp が所属する room_id の全セルを含むなら
                    # 吸収しない (該当部屋が丸ごと消える = 部屋リストから消失)。
                    if room_id_grid is not None:
                        rids_in_comp = {int(room_id_grid[cr, cc]) for cr, cc in comp}
                        wipes_room = False
                        for _rid in rids_in_comp:
                            if _rid <= 0:
                                continue
                            total_cells = int((room_id_grid == _rid).sum())
                            cells_in_comp = sum(1 for cr, cc in comp
                                                if int(room_id_grid[cr, cc]) == _rid)
                            if cells_in_comp >= total_cells:
                                wipes_room = True
                                break
                        if wipes_room:
                            continue
                    # 近傍の別 room_id を探して吸収
                    neighbor_rids: Dict[int, int] = {}
                    for (cr, cc) in comp:
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = cr + dr, cc + dc
                            if not (0 <= nr < H and 0 <= nc < W):
                                continue
                            if (nr, nc) in {(x, y) for x, y in comp}:
                                continue
                            nrid = (int(room_id_grid[nr, nc])
                                    if room_id_grid is not None else 0)
                            if nrid > 0:
                                neighbor_rids[nrid] = neighbor_rids.get(nrid, 0) + 1
                    if not neighbor_rids:
                        continue
                    # 水回りは hard-max — 吸収で超過するなら候補から除外
                    from config import RoomType as _RT
                    _WET = {int(_RT.BATH), int(_RT.TOILET)}
                    def _target_room(rid):
                        for _rm in placed_rooms:
                            if int(_rm.get("room_id", 0)) == rid:
                                return _rm
                        return None
                    # 水回り max を超える吸収はスキップ
                    filtered = {}
                    for rid_c, cnt in neighbor_rids.items():
                        rm_c = _target_room(rid_c)
                        if rm_c is None:
                            continue
                        if (int(rm_c.get("room_type", 0)) in _WET
                                and rm_c.get("max_cells") is not None
                                and len(rm_c.get("cells") or []) + len(comp) > int(rm_c["max_cells"])):
                            continue
                        filtered[rid_c] = cnt
                    if not filtered:
                        continue
                    target_rid = max(filtered.items(), key=lambda kv: kv[1])[0]
                    target_room = _target_room(target_rid)
                    target_type = int(target_room["room_type"]) if target_room else None
                    if target_type is None:
                        continue
                    old_val = int(room_grid[comp[0][0], comp[0][1]])
                    for cr, cc in comp:
                        room_grid[cr, cc] = target_type
                        if room_id_grid is not None:
                            room_id_grid[cr, cc] = target_rid
                        repairs.append(dict(cell=(cr, cc), old_val=old_val,
                                            new_val=target_type, reason="孤立セル→近傍部屋"))

        # ── LDK 矩形化 (bbox 拡張) ──────────────────────────────
        # LIVING の bbox 内で他部屋セルが小規模に食い込んでいる場合、
        # その小部分を LDK に吸収して bbox を矩形に近づける。Phase 5 で
        # 未割当セルは既に無いため、UNASSIGNED の吸収は行わない。
        # bbox 外の LDK セルは隣接部屋へ併合 (CORRIDOR 化しない)。
        if room_id_grid is not None:
          with guard("LDK矩形化"):
            for room in placed_rooms:
                if int(room.get("room_type", 0)) != int(RoomType.LIVING):
                    continue
                rid = room.get("room_id")
                mask = (room_id_grid == rid)
                if not mask.any():
                    continue
                rs, cs = np.where(mask)
                r1, r2 = int(rs.min()), int(rs.max())
                c1, c2 = int(cs.min()), int(cs.max())
                # bbox 外 LDK セルは近傍部屋へ併合 (分断しない場合のみ)
                outside = []
                for r in range(H):
                    for c in range(W):
                        if (int(room_id_grid[r, c]) == rid
                                and not (r1 <= r <= r2 and c1 <= c <= c2)):
                            if is_locked(r, c):
                                continue
                            outside.append((r, c))
                if outside:
                    saved_rg  = room_grid.copy()
                    saved_rid = room_id_grid.copy()
                    saved_rep_len = len(repairs)
                    for (r, c) in outside:
                        # 近傍の別部屋 (自室以外) を探す
                        neighbor_rid = 0
                        neighbor_type = 0
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = r + dr, c + dc
                            if not (0 <= nr < H and 0 <= nc < W):
                                continue
                            nr_rid = int(room_id_grid[nr, nc])
                            if nr_rid > 0 and nr_rid != rid:
                                neighbor_rid = nr_rid
                                neighbor_type = int(room_grid[nr, nc])
                                break
                        if neighbor_rid == 0:
                            continue  # 併合先が無ければ残す
                        repairs.append(dict(
                            cell=(r, c), old_val=int(RoomType.LIVING),
                            new_val=neighbor_type,
                            reason="LDK矩形化(外部→近傍併合)",
                        ))
                        room_grid[r, c] = neighbor_type
                        room_id_grid[r, c] = neighbor_rid
                    if not room_connected(rid):
                        np.copyto(room_grid, saved_rg)
                        np.copyto(room_id_grid, saved_rid)
                        del repairs[saved_rep_len:]
            # placed_rooms の cells を room_id_grid から再構築
            from collections import defaultdict
            cells_by_rid_ld = defaultdict(list)
            for rr in range(H):
                for cc in range(W):
                    rid2 = int(room_id_grid[rr, cc])
                    if rid2 > 0:
                        cells_by_rid_ld[rid2].append((rr, cc))
            for room2 in placed_rooms:
                rid2 = room2.get("room_id")
                room2["cells"] = cells_by_rid_ld.get(rid2, [])

        # ── 薄肉セル吸収 (1 セル突出 / 1 セル階段) ──────────────
        # 各セルの厚み (min 連続長) と 2x2 裏打ちを計算し、違反セルを
        # 隣接同ゾーン部屋に吸収 (flip)。グローバルに違反数が減る flip
        # のみ採用し、減少がなくなるまで反復。
        # Phase 5-10 時点で廊下は存在しないため、0 (未割当) のみ免除。
        EXEMPT_TYPES = {0}

        def bad_cells_for_room(cset):
            def run_len(r, c, dr, dc):
                n = 0; rr, cc = r+dr, c+dc
                while (rr, cc) in cset:
                    n += 1; rr += dr; cc += dc
                return n
            def has_2x2(r, c):
                for dr, dc in ((-1,-1),(-1,0),(0,-1),(0,0)):
                    if all(((r+dr+i, c+dc+j) in cset)
                           for i in (0,1) for j in (0,1)):
                        return True
                return False
            # 完全矩形なら違反ゼロ
            if cset:
                rs = [r for r,_ in cset]; cs = [c for _,c in cset]
                bbox = (max(rs)-min(rs)+1) * (max(cs)-min(cs)+1)
                if len(cset) == bbox:
                    return set()
            bad = set()
            for (r, c) in cset:
                h_run = 1 + run_len(r,c,0,-1) + run_len(r,c,0,1)
                v_run = 1 + run_len(r,c,-1,0) + run_len(r,c,1,0)
                if min(h_run, v_run) == 1 or not has_2x2(r, c):
                    bad.add((r, c))
            return bad

        def count_all_bad():
            by_rid = {}
            for r in range(H):
                for c in range(W):
                    rid = int(room_id_grid[r, c]) if room_id_grid is not None else 0
                    if rid == 0: continue
                    rt = int(room_grid[r, c])
                    if rt in EXEMPT_TYPES: continue
                    by_rid.setdefault(rid, set()).add((r, c))
            total = 0
            for rid, cset in by_rid.items():
                total += len(bad_cells_for_room(cset))
            return total, by_rid

        # 玄関は max 上限を強制 (config の実勢値 2-3畳 を守る)
        from config import DEFAULT_ROOM_PROGRAM
        _ent_max = next((p[2] for p in DEFAULT_ROOM_PROGRAM
                         if int(p[0]) == int(RoomType.ENTRANCE)), None)

        def is_entrance_full(nrid):
            if _ent_max is None or nrid <= 0:
                return False
            for room in placed_rooms:
                if (room.get("room_id") == nrid
                        and int(room.get("room_type", 0)) == int(RoomType.ENTRANCE)):
                    cnt = int((room_id_grid == nrid).sum())
                    return cnt >= _ent_max
            return False

        # 元部屋の min_cells ガード (トイレ等の小部屋が消失するのを防ぐ)
        _prog_min = {(int(p[0]), int(p[3])): p[1] for p in DEFAULT_ROOM_PROGRAM}
        _min_by_rid: Dict[int, int] = {}
        for _r in placed_rooms:
            _rid = int(_r.get("room_id", 0))
            if _rid > 0:
                _min_by_rid[_rid] = int(_prog_min.get(
                    (int(_r.get("room_type", 0)), int(_r.get("zone", 0))), 1))

        def would_fall_below_min(old_rid):
            """old_rid から 1 セル除いた後のサイズが min_cells を割るか。"""
            if old_rid <= 0 or room_id_grid is None:
                return False
            cur = int((room_id_grid == old_rid).sum())
            min_c = _min_by_rid.get(old_rid, 1)
            return (cur - 1) < min_c

        if room_id_grid is not None:
          with guard("薄肉吸収"):
            for _ in range(30):
                base_bad, by_rid = count_all_bad()
                if base_bad == 0:
                    break
                # 全違反セルを列挙 (玄関ドアセルは flip 禁止)。
                # min 割れを起こすセルも flip 不可 (部屋消失を防ぐ)。
                bad_cells_all = []
                for rid, cset in by_rid.items():
                    for cell in bad_cells_for_room(cset):
                        if is_locked(*cell):
                            continue
                        if would_fall_below_min(rid):
                            continue
                        bad_cells_all.append((cell, rid))
                # 各違反セルについて flip 候補を試し、違反減少最大の flip を 1 つ採用
                best_delta = 0; best_flip = None
                for (r, c), rid in bad_cells_all:
                    cur_zone = int(zone_grid[r, c])
                    # 候補: 4 近傍の部屋 (同ゾーン優先)
                    cands = {}  # new_rid -> new_type
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = r+dr, c+dc
                        if not (0 <= nr < H and 0 <= nc < W):
                            continue
                        nrid = int(room_id_grid[nr, nc])
                        if nrid == 0 or nrid == rid:
                            continue
                        ntype = int(room_grid[nr, nc])
                        if ntype in EXEMPT_TYPES:
                            continue
                        # 玄関が max 到達済なら候補から除外 (肥大防止)
                        if is_entrance_full(nrid):
                            continue
                        # 水回りも max 到達済なら候補から除外
                        if ntype in _WET_TYPES_PH9:
                            nroom = next((_r for _r in placed_rooms
                                          if int(_r.get("room_id", 0)) == nrid), None)
                            if (nroom is not None
                                and nroom.get("max_cells") is not None
                                and len(nroom.get("cells") or []) >= int(nroom["max_cells"])):
                                continue
                        # ゾーン不一致は低優先
                        cands[nrid] = ntype
                    # 候補が無ければこのセルは flip せず次へ
                    if not cands:
                        continue

                    for nrid, ntype in cands.items():
                        old_type = int(room_grid[r, c])
                        old_rid  = int(room_id_grid[r, c])
                        room_grid[r, c] = ntype
                        room_id_grid[r, c] = nrid
                        # 飛び地防止: 元部屋 (old_rid) の connectivity が
                        # 崩れる flip は不採用
                        ok_connectivity = room_connected(old_rid)
                        if ok_connectivity:
                            new_total, _ = count_all_bad()
                            delta = new_total - base_bad
                            if delta < best_delta:
                                best_delta = delta
                                best_flip = ((r, c), old_type, old_rid, ntype, nrid)
                        # revert
                        room_grid[r, c] = old_type
                        room_id_grid[r, c] = old_rid
                if best_flip is None:
                    break
                (r, c), old_type, old_rid, ntype, nrid = best_flip
                room_grid[r, c] = ntype
                room_id_grid[r, c] = nrid
                repairs.append(dict(
                    cell=(r, c), old_val=old_type,
                    new_val=ntype, reason="薄肉吸収",
                ))
            # placed_rooms の cells を更新 (room_id_grid の実態に合わせる)
            from collections import defaultdict
            cells_by_rid = defaultdict(list)
            for r in range(H):
                for c in range(W):
                    rid = int(room_id_grid[r, c])
                    if rid > 0:
                        cells_by_rid[rid].append((r, c))
            for room in placed_rooms:
                rid = room.get("room_id")
                if rid in cells_by_rid:
                    room["cells"] = cells_by_rid[rid]
                else:
                    room["cells"] = []

        # ── サイズ不足救済 (min_cells 割れ部屋にドナーから cell 移譲) ─
        # min_cells 未満の部屋に対し、隣接する「slack (size - min) > 0」の
        # ドナー部屋からセルを 1 つずつ奪う。両部屋の 4-連結を保つ flip
        # のみ採用。上限イテレーションで無限ループを防止。
        # 専用ガード: min_size_score が改善し、total が悪化しなければ採用
        class _SizeGuard:
            def __enter__(self_inner):
                self_inner.snap = snapshot()
                self_inner.before = dict(prev_scores)
                return self_inner
            def __exit__(self_inner, *a):
                nonlocal prev_scores
                new_scores = eval_scores()
                before_mss = float(self_inner.before.get("min_size_score", 1.0))
                after_mss  = float(new_scores.get("min_size_score", 1.0))
                before_tot = float(self_inner.before.get("total", 0.0))
                after_tot  = float(new_scores.get("total", 0.0))
                before_comp = composite(self_inner.before)
                after_comp  = composite(new_scores)
                # 採用条件: min_size_score 改善 かつ total 大幅悪化せず (-0.02 以内)
                # かつ composite 大幅悪化せず (-0.02 以内)。
                # composite 見ない従来版は rect/AR 悪化を見逃していた。
                ok_mss  = after_mss >= before_mss - 1e-6
                ok_tot  = after_tot >= before_tot - 0.02
                ok_comp = after_comp >= before_comp - 0.02
                ok_wet  = _wet_coverage_ok()  # ハード制約
                if ok_mss and ok_tot and ok_comp and ok_wet:
                    prev_scores = new_scores
                else:
                    restore(self_inner.snap)
                    reason = (f"サイズ不足救済 (Δmss={after_mss-before_mss:+.3f}, "
                              f"Δtot={after_tot-before_tot:+.3f}, "
                              f"Δcomp={after_comp-before_comp:+.3f}")
                    if not ok_wet:
                        reason += ", wet カバレッジ喪失"
                    reason += ")"
                    reverted_passes.append(reason)
                return False

        if room_id_grid is not None and placed_rooms:
          with _SizeGuard():
            def size_of(rid):
                return int((room_id_grid == rid).sum())

            for _ in range(200):
                # 不足部屋 (needy) を抽出、不足が大きい順に処理
                needy = []
                for room in placed_rooms:
                    rid = int(room.get("room_id", 0))
                    if rid <= 0:
                        continue
                    mn = _min_by_rid.get(rid, 1)
                    cur = size_of(rid)
                    if cur < mn:
                        needy.append((mn - cur, rid))
                if not needy:
                    break
                needy.sort(reverse=True)

                progressed = False
                for _deficit, rid in needy:
                    # rid セルの 4-近傍から donor セル候補を集める
                    rs, cs = np.where(room_id_grid == rid)
                    # シード 0 セルの部屋は拡張起点が無いのでスキップ
                    if len(rs) == 0:
                        continue
                    best = None  # (donor_slack_after, donor_rid, (r,c))
                    for (rr, cc) in zip(rs.tolist(), cs.tolist()):
                        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                            nr, nc = rr+dr, cc+dc
                            if not (0 <= nr < H and 0 <= nc < W):
                                continue
                            if not site_mask[nr, nc]:
                                continue
                            if is_locked(nr, nc):
                                continue
                            drid = int(room_id_grid[nr, nc])
                            if drid <= 0 or drid == rid:
                                continue
                            dmin = _min_by_rid.get(drid, 1)
                            dcur = size_of(drid)
                            if dcur - 1 < dmin:
                                continue  # ドナーが min 割れする
                            # donor が最も余裕ある方を優先 (slack 大)
                            slack_after = (dcur - 1) - dmin
                            if best is None or slack_after > best[0]:
                                best = (slack_after, drid, (nr, nc))
                    if best is None:
                        continue
                    _, drid, (tr, tc) = best
                    # 奪取試行 (連結性保証付き)
                    old_type = int(room_grid[tr, tc])
                    old_rid  = drid
                    rtype = int(next((r.get("room_type") for r in placed_rooms
                                       if int(r.get("room_id", 0)) == rid), 0))
                    room_grid[tr, tc] = rtype
                    room_id_grid[tr, tc] = rid
                    if not (room_connected(old_rid) and room_connected(rid)):
                        room_grid[tr, tc] = old_type
                        room_id_grid[tr, tc] = old_rid
                        continue
                    repairs.append(dict(
                        cell=(tr, tc), old_val=old_type,
                        new_val=rtype, reason="サイズ不足救済",
                    ))
                    progressed = True
                    break  # needy を再評価
                if not progressed:
                    break
            # placed_rooms の cells を room_id_grid から再構築
            from collections import defaultdict
            cells_by_rid_ms = defaultdict(list)
            for rr in range(H):
                for cc in range(W):
                    rid2 = int(room_id_grid[rr, cc])
                    if rid2 > 0:
                        cells_by_rid_ms[rid2].append((rr, cc))
            for room2 in placed_rooms:
                rid2 = room2.get("room_id")
                room2["cells"] = cells_by_rid_ms.get(rid2, [])

        # ── 再評価 (guard で更新済の prev_scores と同値) ─────────
        after_scores = eval_scores()

        stats = {
            "修復箇所数":   len(repairs),
            "修復前スコア":  before_scores.get("total", 0),
            "修復後スコア":  after_scores.get("total", 0),
            "revert 済":    reverted_passes if reverted_passes else "なし",
        }

        return dict(
            grid_type    = "repair",
            room_grid    = room_grid,
            room_id_grid = room_id_grid,
            placed_rooms = placed_rooms,
            repairs      = repairs,
            before_scores = before_scores,
            after_scores  = after_scores,
            zone_grid    = zone_grid,
            site_mask    = site_mask,
            window_mask  = window_mask,
            entrance     = entrance,
            fine_h       = fine_h,
            fine_w       = fine_w,
            cell_size_m  = cell_size_m,
            stats        = stats,
        )

    @staticmethod
    def _max_rect(mask, H, W):
        """mask=True セル内の最大軸平行矩形をヒストグラム法で算出。
        Returns (area, r1, c1, r2, c2) または None。"""
        heights = [0] * W
        best = None
        for r in range(H):
            for c in range(W):
                heights[c] = heights[c] + 1 if mask[r, c] else 0
            stack = []
            for c in range(W + 1):
                h = heights[c] if c < W else 0
                while stack and heights[stack[-1]] > h:
                    top = stack.pop()
                    left = stack[-1] + 1 if stack else 0
                    area = heights[top] * (c - left)
                    if best is None or area > best[0]:
                        best = (area, r - heights[top] + 1, left, r, c - 1)
                stack.append(c)
        return best

    @staticmethod
    def _flood_component(grid, r, c, val, H, W):
        comp = []
        visited = set()
        q = deque([(r, c)])
        visited.add((r, c))
        while q:
            cr, cc = q.popleft()
            comp.append((cr, cc))
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = cr+dr, cc+dc
                if (nr, nc) in visited:
                    continue
                if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == val:
                    visited.add((nr, nc))
                    q.append((nr, nc))
        return comp

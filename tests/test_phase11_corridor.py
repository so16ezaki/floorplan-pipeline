"""
Phase 11 (typology-aware corridor routing) unit + forced-typology tests.
"""
from __future__ import annotations
import math
from collections import deque
from typing import Dict, Set, Tuple

import numpy as np
import pytest

from config import (
    RoomType, DEFAULT_ROOM_PROGRAM,
    CORRIDOR_MAX_RATIO, CORRIDOR_HUB_MAX_CELLS,
    CORRIDOR_BUDGET_BY_TYPOLOGY, CORRIDOR_REPAIR_BUDGET_RATIO,
)
from phases import Phase11Corridor
from phases._corridor_typology import site_info


VALID_TYPOLOGIES = {"A_less", "B_hall", "C_center", "D_side", "E_mixed"}
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
def _is_4connected(cells):
    if not cells:
        return True
    s = {tuple(c) for c in cells}
    start = next(iter(s))
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if n in s and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen) == len(s)


def _required_rids(placed_rooms):
    req = {int(RoomType.ENTRANCE), int(RoomType.LIVING), int(RoomType.DINING),
           int(RoomType.KITCHEN), int(RoomType.BEDROOM),
           int(RoomType.BATH), int(RoomType.TOILET)}
    return {int(r["room_id"]) for r in placed_rooms
            if int(r.get("room_id", 0)) > 0
            and int(r.get("room_type", 0)) in req}


def _required_connected(out) -> bool:
    room_grid = out["room_grid"]
    room_id_grid = out["room_id_grid"]
    corridor_mask = (room_grid == int(RoomType.CORRIDOR))
    entrance = tuple(out["entrance"])
    entrance_rid = int(room_id_grid[entrance[0], entrance[1]])
    placed = out["placed_rooms"]
    req = _required_rids(placed)
    if not req:
        return True
    # build graph: required rids + hub (corridor + entrance-room)
    cells_by_rid: Dict[int, Set[Tuple[int, int]]] = {}
    H, W = room_id_grid.shape
    for r in range(H):
        for c in range(W):
            rid = int(room_id_grid[r, c])
            if rid > 0:
                cells_by_rid.setdefault(rid, set()).add((r, c))
    HUB = -1
    adj = {rid: set() for rid in req}
    adj[HUB] = set()
    if entrance_rid in req:
        adj[entrance_rid].add(HUB)
        adj[HUB].add(entrance_rid)
    for rid in req:
        for (r, c) in cells_by_rid.get(rid, set()):
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if corridor_mask[nr, nc]:
                    adj[rid].add(HUB); adj[HUB].add(rid)
                    continue
                nr_rid = int(room_id_grid[nr, nc])
                if nr_rid == entrance_rid:
                    if rid != entrance_rid:
                        adj[rid].add(HUB); adj[HUB].add(rid)
                elif nr_rid in req and nr_rid != rid:
                    adj[rid].add(nr_rid); adj[nr_rid].add(rid)
    # BFS from any required node
    start = next(iter(req))
    seen = {start}
    q = deque([start])
    while q:
        x = q.popleft()
        for y in adj[x]:
            if y not in seen:
                seen.add(y); q.append(y)
    return req.issubset(seen)


def _run_p11(phase10_ctx, phase09_out_no_ga, phase04_ctx, **overrides):
    ctx = {**phase04_ctx, **phase09_out_no_ga,
           "room_grid": phase10_ctx["room_grid"],
           "room_id_grid": phase10_ctx["room_id_grid"],
           "placed_rooms": phase09_out_no_ga["placed_rooms"]}
    ctx.update(overrides)
    return Phase11Corridor()(ctx)


# ─────────────────────────────────────────────────────────────────
# Baseline invariants (phase11_out fixture)
# ─────────────────────────────────────────────────────────────────
class TestBaselineInvariants:
    def test_required_keys(self, phase11_out):
        for k in ("grid_type", "room_grid", "room_id_grid", "placed_rooms",
                  "corridor_cells", "connections", "skipped", "zone_grid",
                  "site_mask", "entrance", "fine_h", "fine_w",
                  "cell_size_m", "stats"):
            assert k in phase11_out

    def test_typology_is_valid(self, phase11_out):
        assert phase11_out["stats"]["類型"] in VALID_TYPOLOGIES

    def test_required_rooms_connected(self, phase11_out):
        assert _required_connected(phase11_out)

    def test_min_cells_invariant(self, phase11_out):
        prog_min = {(int(p[0]), int(p[3])): p[1] for p in DEFAULT_ROOM_PROGRAM}
        for room in phase11_out["placed_rooms"]:
            rid = int(room.get("room_id", 0))
            if rid <= 0 or int(room.get("room_type", 0)) == int(RoomType.STORAGE):
                continue
            key = (int(room.get("room_type", 0)), int(room.get("zone", 0)))
            mn = int(room.get("min_cells", prog_min.get(key, 1)))
            assert len(room["cells"]) >= mn, f"room {room.get('room_name')} below min"

    def test_rooms_still_connected(self, phase11_out):
        for room in phase11_out["placed_rooms"]:
            if not room.get("cells"):
                continue
            assert _is_4connected(room["cells"]), \
                f"room {room.get('room_name')} disconnected after phase11"

    def test_budget(self, phase11_out):
        area = int(phase11_out["site_mask"].sum())
        # Per-typology budget + optional last-ditch repair. Repair budget is
        # the overall cap; any valid run must stay within it.
        max_ratio = max(CORRIDOR_REPAIR_BUDGET_RATIO,
                        max(CORRIDOR_BUDGET_BY_TYPOLOGY.values()))
        assert len(phase11_out["corridor_cells"]) <= math.floor(area * max_ratio)

    def test_loop_flag_is_bool(self, phase11_out):
        assert isinstance(phase11_out["stats"]["回遊"], bool)


# ─────────────────────────────────────────────────────────────────
# Forced typology tests
# ─────────────────────────────────────────────────────────────────
class TestForcedTypologies:
    @pytest.mark.parametrize("typology", ["A_less", "B_hall", "C_center",
                                          "D_side", "E_mixed"])
    def test_force_typology_runs(self, typology, phase10_out, phase09_out_no_ga,
                                 phase04_ctx):
        out = _run_p11(phase10_out, phase09_out_no_ga, phase04_ctx,
                       force_typology=typology)
        reported = out["stats"]["類型"]
        assert reported in VALID_TYPOLOGIES
        # required rooms must be connected regardless
        assert _required_connected(out)

    def test_A_less_zero_or_fallback(self, phase10_out, phase09_out_no_ga,
                                     phase04_ctx):
        out = _run_p11(phase10_out, phase09_out_no_ga, phase04_ctx,
                       force_typology="A_less")
        reported = out["stats"]["類型"]
        if reported == "A_less":
            assert len(out["corridor_cells"]) == 0
        else:
            # fallback must not claim A_less
            assert reported != "A_less"

    def test_B_hall_constraints(self, phase10_out, phase09_out_no_ga,
                                phase04_ctx):
        out = _run_p11(phase10_out, phase09_out_no_ga, phase04_ctx,
                       force_typology="B_hall")
        if out["stats"]["類型"] != "B_hall":
            pytest.skip("fell back to another typology")
        cells = out["corridor_cells"]
        assert len(cells) <= CORRIDOR_HUB_MAX_CELLS
        if not cells:
            return
        # every corridor cell 4-adjacent to entrance-room or to another corridor cell
        room_id_grid = out["room_id_grid"]
        entrance = tuple(out["entrance"])
        entrance_rid = int(room_id_grid[entrance[0], entrance[1]])
        corridor_set = {tuple(c) for c in cells}
        H, W = room_id_grid.shape
        for (r, c) in cells:
            adjacent_ok = False
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if (nr, nc) in corridor_set:
                    adjacent_ok = True; break
                if int(room_id_grid[nr, nc]) == entrance_rid:
                    adjacent_ok = True; break
            assert adjacent_ok, f"B_hall corridor cell {(r,c)} detached from entrance/hub"

    def test_C_center_axis_constraint(self, phase10_out, phase09_out_no_ga,
                                      phase04_ctx):
        out = _run_p11(phase10_out, phase09_out_no_ga, phase04_ctx,
                       force_typology="C_center")
        if out["stats"]["類型"] != "C_center":
            pytest.skip("fell back")
        info = site_info(out["site_mask"], tuple(out["entrance"]))
        for (r, c) in out["corridor_cells"]:
            if info["axis"] == "h":
                assert abs(r - info["cy"]) <= 1.0
            else:
                assert abs(c - info["cx"]) <= 1.0

    def test_D_side_single_line(self, phase10_out, phase09_out_no_ga,
                                phase04_ctx):
        out = _run_p11(phase10_out, phase09_out_no_ga, phase04_ctx,
                       force_typology="D_side")
        if out["stats"]["類型"] != "D_side":
            pytest.skip("fell back")
        cells = out["corridor_cells"]
        if not cells:
            return
        # all on a single line (same row or same col)
        rs = {r for r, _ in cells}
        cs = {c for _, c in cells}
        assert len(rs) == 1 or len(cs) == 1

    def test_E_mixed_connects(self, phase10_out, phase09_out_no_ga,
                              phase04_ctx):
        out = _run_p11(phase10_out, phase09_out_no_ga, phase04_ctx,
                       force_typology="E_mixed")
        assert _required_connected(out)


# ─────────────────────────────────────────────────────────────────
# 自然発生パターン (force_typology なし、敷地面積ベース)
# docs §F-2: 類型採用は敷地面積・AR で決定。大敷地では廊下必要、
# 小敷地では部屋隣接で接続し廊下不要。
# ─────────────────────────────────────────────────────────────────
class TestNaturalCorridorGeneration:
    """force_typology を使わず default 実行で廊下が自然発生するかを検証。"""

    @staticmethod
    def _run_full(shape, side):
        from pipeline import FloorplanPipeline
        import numpy as np
        import random
        np.random.seed(0); random.seed(0)
        pipe = FloorplanPipeline()
        return pipe.run(shape=shape, entrance_side=side,
                        use_ga=False, collect_debug=False)

    @pytest.mark.parametrize("shape,min_cells", [
        ("平屋", 5),       # 119㎡ 6×6 粗: 多室で廊下 5+ セル期待
        ("大平屋", 20),    # 212㎡ 8×8 粗: 廊下 20+ セル期待
    ])
    def test_large_site_generates_corridor(self, shape, min_cells):
        """推奨: 大敷地 (100㎡+) では自然に廊下が生成される (多室化で隣接接続不可)。"""
        r = self._run_full(shape, "south")
        corridor = r["final"]["corridor_cells"]
        assert len(corridor) >= min_cells, \
            f"{shape}: corridor {len(corridor)} セル (期待 >={min_cells})"

    @pytest.mark.parametrize("shape", ["中", "小"])
    def test_small_site_may_omit_corridor(self, shape):
        """一般: 小敷地 (50㎡ 級, 1LDK 相当) は部屋隣接で接続され廊下不要も可。
        docs §F-2 統計: 50㎡級は廊下最小。corridor=0 でも仕様通り。"""
        r = self._run_full(shape, "south")
        final = r["final"]
        # 廊下が 0 でも必須部屋接続は成立していること
        out_for_check = {
            "room_grid": final["room_grid"],
            "room_id_grid": final["room_id_grid"],
            "entrance": final["entrance"],
            "placed_rooms": final["placed_rooms"],
        }
        assert _required_connected(out_for_check), \
            f"{shape}: 廊下 {len(final['corridor_cells'])} セルで必須部屋未接続"

    def test_hard_corridor_cells_are_valid_type(self):
        """ハード: corridor_cells 座標の room_grid 値は CORRIDOR のみ。"""
        from config import RoomType
        r = self._run_full("平屋", "south")
        final = r["final"]
        rg = final["room_grid"]
        for (rr, cc) in final["corridor_cells"]:
            assert int(rg[rr][cc]) == int(RoomType.CORRIDOR), \
                f"corridor_cell ({rr},{cc}) が CORRIDOR 型でない (値={rg[rr][cc]})"

    def test_hard_corridor_cells_inside_site(self):
        """ハード: 廊下セルは全て敷地内に収まる。"""
        r = self._run_full("平屋", "south")
        final = r["final"]
        site = final["site_mask"]
        for (rr, cc) in final["corridor_cells"]:
            assert site[rr][cc], f"廊下セル ({rr},{cc}) が敷地外"

    def test_soft_center_typology_reports_has_corridor_when_large(self):
        """ソフト: 大敷地で C_center を自然に選ぶとき、廊下 > 0 セルが実体として
        存在すべき (C_center 報告 + cells=0 は表示と実体の不整合)。"""
        r = self._run_full("平屋", "south")
        final = r["final"]
        typology = final["stats"]["類型"]
        if typology == "C_center":
            assert len(final["corridor_cells"]) > 0, \
                "C_center 報告だが廊下 0 セル (表示/実体の乖離)"

    # ── 矩形 × 南玄関 × B_hall の玄関ホール carve 検証 ──────
    @pytest.mark.parametrize("seed", [1, 3, 5, 7, 11])
    def test_small_中_b_hall_produces_entrance_hall(self, seed):
        """B_hall 類型が選ばれた場合、矩形 53㎡ でも玄関ホール (corridor>=1)
        が生成される。docs §F-2 B ホール型は 50㎡級 1LDK 住宅で統計主流。
        実装: 隣接 PUB 部屋 (LDK) から 1-2 セルを借用して玄関隣のホール化。"""
        import numpy as np, random
        np.random.seed(seed); random.seed(seed)
        from pipeline import FloorplanPipeline
        r = FloorplanPipeline().run(shape="中", entrance_side="south",
                                    use_ga=False, collect_debug=False, seed=seed)
        final = r["final"]
        typ = final["stats"]["類型"]
        n_cor = len(final["corridor_cells"])
        if typ == "B_hall":
            assert n_cor >= 1, f"seed={seed}: B_hall 報告だが廊下 0 セル"
        # 玄関ホール専用テストなので他類型は skip OK (他は default で corridor=0 許容)

    def test_small_中_default_distribution_has_b_hall_majority(self):
        """矩形 53㎡ × south + default SiteContext を 40 seeds サンプリングし、
        B_hall (玄関ホール型) が最多類型として出ること。docs §F-2 で小敷地
        1LDK 住宅の主流は B_hall。"""
        from collections import Counter
        counts = Counter()
        for s in range(40):
            r = self._run_full_seeded("中", "south", s)
            counts[r["final"]["stats"]["類型"]] += 1
        b_ratio = counts.get("B_hall", 0) / 40
        assert b_ratio >= 0.30, \
            f"B_hall 比率 {b_ratio:.0%} < 30% (小敷地で玄関ホール型が主流未満)"

    @staticmethod
    def _run_full_seeded(shape, side, seed):
        from pipeline import FloorplanPipeline
        import numpy as np, random
        np.random.seed(seed); random.seed(seed)
        pipe = FloorplanPipeline()
        return pipe.run(shape=shape, entrance_side=side,
                        use_ga=False, collect_debug=False, seed=seed)

    @pytest.mark.parametrize("shape,side", [
        ("中", "south"), ("中", "east"), ("中", "north"), ("中", "west"),
        ("平屋", "south"), ("小", "south"),
    ])
    def test_no_stray_corridor_inside_single_room(self, shape, side):
        """ハード: 廊下セルは部屋内部に孤立して存在してはならない。

        Phase 11 の _carve_typology_signature が C_center/D_side の
        位置フィルタだけで候補を選ぶと、LDK などの donor 部屋の中央に
        ポツンと孤立廊下セルが carve されることがあった (bug)。
        境界制約で防止する。
        """
        for seed in range(40):
            r = self._run_full_seeded(shape, side, seed)
            final = r["final"]
            rg = final["room_grid"]
            rid = final["room_id_grid"]
            H, W = rg.shape
            corr_type = int(RoomType.CORRIDOR)
            ent = tuple(final["entrance"])
            for (rr, cc) in final["corridor_cells"]:
                # 4-隣接に corridor / 玄関セル / 異 rid が一つもなければ
                # stray (donor 部屋の中央に孤立廊下)
                rids = set()
                has_corr_n = False
                adj_entrance = False
                for dr, dc in DIRS:
                    nr, nc = rr + dr, cc + dc
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    if int(rg[nr, nc]) == corr_type:
                        has_corr_n = True
                    if (nr, nc) == ent:
                        adj_entrance = True
                    rids.add(int(rid[nr, nc]))
                # rids を「廊下以外のセル」に絞る: 廊下セルは rid=0
                non_corr_rids = {x for x in rids if x != 0}
                stray = (not has_corr_n
                         and not adj_entrance
                         and len(non_corr_rids) <= 1)
                assert not stray, (
                    f"shape={shape} side={side} seed={seed}: "
                    f"stray corridor at ({rr},{cc}) — "
                    f"all 4-neighbors share same room (rids={rids})"
                )

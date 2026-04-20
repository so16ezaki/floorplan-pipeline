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

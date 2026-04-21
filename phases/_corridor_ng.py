"""
Phase 11 NG パターン検出 (docs/japanese_house_stats.md §F-4).

HARD 制約 (実在しないパターン):
  NG-1:  寝室を通路化 — 必要室への唯一動線が BEDROOM 経由
  NG-3:  水回りが PRIVATE 経由のみ — BATH/TOILET に PUBLIC 経路が無い
  NG-22: 外壁非接触の中央トイレ — TOILET が site 境界に接していない

SOFT 制約 (推奨されないが存在する):
  SOFT-2:   寝室↔水回り直結 (廊下バッファなし)
  SOFT-4:   LDK↔トイレ 直結
  SOFT-6:   3 セル超の直線廊下
  SOFT-7:   寝室↔トイレ Manhattan > 11 セル (~10m)
  SOFT-8:   KITCHEN↔BATH Manhattan > 7 セル (~6.4m)
  SOFT-13/14/15: 寝室 4-隣接 {トイレ/浴室/キッチン}
"""
from __future__ import annotations
from collections import deque
from typing import Dict, List, Set, Tuple, Any

import numpy as np

from config import RoomType, NG_SOFT_WEIGHTS


DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

_PUB_HUB_TYPES = {
    int(RoomType.ENTRANCE), int(RoomType.LIVING),
    int(RoomType.DINING),   int(RoomType.KITCHEN),
}
_PRIVATE_TYPES = {int(RoomType.BEDROOM)}  # STUDY is treated as bedroom if added
_WET_TYPES = {int(RoomType.BATH), int(RoomType.TOILET)}


# ─────────────────────────────────────────────────────────────────
# HARD 制約
# ─────────────────────────────────────────────────────────────────
def _in(r, c, H, W):
    return 0 <= r < H and 0 <= c < W


def _hub_cells(room_grid: np.ndarray, corridor_mask: np.ndarray,
               entrance: Tuple[int, int]) -> Set[Tuple[int, int]]:
    """Hub = corridor ∪ ENTRANCE-type cells."""
    H, W = room_grid.shape
    hub: Set[Tuple[int, int]] = set()
    for r in range(H):
        for c in range(W):
            if corridor_mask[r, c] or int(room_grid[r, c]) == int(RoomType.ENTRANCE):
                hub.add((r, c))
    hub.add(tuple(entrance))
    return hub


def _bfs_reachable(sources: Set[Tuple[int, int]],
                   allowed_mask: np.ndarray) -> Set[Tuple[int, int]]:
    """4-連結 BFS。allowed_mask[r,c]=True のセルのみ通過可。sources も
    allowed_mask に含まれていることを想定 (呼び出し側で保証)。"""
    H, W = allowed_mask.shape
    seen: Set[Tuple[int, int]] = set()
    q = deque()
    for s in sources:
        if allowed_mask[s[0], s[1]]:
            seen.add(s)
            q.append(s)
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not _in(nr, nc, H, W):
                continue
            if (nr, nc) in seen:
                continue
            if allowed_mask[nr, nc]:
                seen.add((nr, nc))
                q.append((nr, nc))
    return seen


def _check_ng1(room_grid, room_id_grid, corridor_mask, placed_rooms,
               entrance) -> List[int]:
    """NG-1: 必要室 t について、BEDROOM を避けて hub に到達可能か。
    不可能 (BEDROOM 経由必須) なら違反。"""
    H, W = room_grid.shape
    hub = _hub_cells(room_grid, corridor_mask, entrance)
    # For each required target (non-bedroom non-entrance), build allowed mask:
    # corridor ∪ ENTRANCE ∪ (all non-BEDROOM rooms) ∪ target room cells
    violations: List[int] = []
    for room in placed_rooms:
        rid = int(room.get("room_id", 0))
        rt = int(room.get("room_type", 0))
        if rid <= 0:
            continue
        if rt not in (int(RoomType.BATH), int(RoomType.TOILET),
                      int(RoomType.LIVING), int(RoomType.DINING),
                      int(RoomType.KITCHEN)):
            continue
        # allowed = everything except BEDROOM cells (but allow target itself)
        allowed = np.zeros((H, W), dtype=bool)
        for r in range(H):
            for c in range(W):
                if int(room_id_grid[r, c]) == rid:
                    allowed[r, c] = True
                    continue
                if corridor_mask[r, c]:
                    allowed[r, c] = True
                    continue
                cell_rt = int(room_grid[r, c])
                if cell_rt == int(RoomType.BEDROOM):
                    allowed[r, c] = False
                elif cell_rt in _PUB_HUB_TYPES:
                    allowed[r, c] = True
                elif cell_rt == int(RoomType.CORRIDOR):
                    allowed[r, c] = True
                elif cell_rt in _WET_TYPES:
                    # Bath/Toilet cells are not private; allow traversal
                    allowed[r, c] = True
                elif cell_rt == 0:
                    # unassigned - not traversable
                    allowed[r, c] = False
                else:
                    # STORAGE etc. — not traversable
                    allowed[r, c] = False
        # source: cells of target room
        srcs = {(r, c) for r in range(H) for c in range(W)
                if int(room_id_grid[r, c]) == rid}
        if not srcs:
            continue
        reached = _bfs_reachable(srcs, allowed)
        if not (reached & hub):
            violations.append(rid)
    return violations


def _check_ng3(room_grid, room_id_grid, corridor_mask, placed_rooms,
               entrance) -> List[int]:
    """NG-3: BATH/TOILET が PRIVATE (BEDROOM) 経由のみで到達可能。
    allowed = CORRIDOR + ENTRANCE + LDK/DINING/KITCHEN + 対象 wet room のみ。
    この制限グラフ上で hub から対象に到達できなければ違反。"""
    H, W = room_grid.shape
    violations: List[int] = []
    for room in placed_rooms:
        rid = int(room.get("room_id", 0))
        rt = int(room.get("room_type", 0))
        if rid <= 0 or rt not in _WET_TYPES:
            continue
        allowed = np.zeros((H, W), dtype=bool)
        for r in range(H):
            for c in range(W):
                if corridor_mask[r, c]:
                    allowed[r, c] = True
                    continue
                cell_rt = int(room_grid[r, c])
                if cell_rt in _PUB_HUB_TYPES:
                    allowed[r, c] = True
                elif cell_rt == int(RoomType.CORRIDOR):
                    allowed[r, c] = True
                elif cell_rt in _WET_TYPES:
                    # 他の水回り (BATH⇄TOILET 連続配置) も経由可能
                    allowed[r, c] = True
        # hub sources
        hub = _hub_cells(room_grid, corridor_mask, entrance)
        hub = {s for s in hub if allowed[s[0], s[1]]}
        if not hub:
            violations.append(rid)
            continue
        reached = _bfs_reachable(hub, allowed)
        room_cells = {(r, c) for r in range(H) for c in range(W)
                      if int(room_id_grid[r, c]) == rid}
        if not (reached & room_cells):
            violations.append(rid)
    return violations


def _check_ng22(room_grid, room_id_grid, site_mask, placed_rooms) -> List[int]:
    """NG-22: TOILET の少なくとも 1 セルが site_mask 外 (外壁) に 4-隣接。"""
    H, W = site_mask.shape
    violations: List[int] = []
    for room in placed_rooms:
        rid = int(room.get("room_id", 0))
        rt = int(room.get("room_type", 0))
        if rid <= 0 or rt != int(RoomType.TOILET):
            continue
        touches_exterior = False
        for r in range(H):
            for c in range(W):
                if int(room_id_grid[r, c]) != rid:
                    continue
                for dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    if not _in(nr, nc, H, W):
                        touches_exterior = True
                        break
                    if not site_mask[nr, nc]:
                        touches_exterior = True
                        break
                if touches_exterior:
                    break
            if touches_exterior:
                break
        if not touches_exterior:
            violations.append(rid)
    return violations


def check_hard_violations(room_grid: np.ndarray, room_id_grid: np.ndarray,
                          corridor_mask: np.ndarray, site_mask: np.ndarray,
                          placed_rooms: List[dict],
                          entrance: Tuple[int, int]) -> Dict[str, List[int]]:
    """HARD NG 違反リスト。値は違反 room_id のリスト。"""
    return {
        "NG-1":  _check_ng1(room_grid, room_id_grid, corridor_mask,
                            placed_rooms, entrance),
        "NG-3":  _check_ng3(room_grid, room_id_grid, corridor_mask,
                            placed_rooms, entrance),
        "NG-22": _check_ng22(room_grid, room_id_grid, site_mask, placed_rooms),
    }


def any_hard_violation(hv: Dict[str, List[int]]) -> bool:
    return any(len(v) > 0 for v in hv.values())


# ─────────────────────────────────────────────────────────────────
# SOFT ペナルティ
# ─────────────────────────────────────────────────────────────────
def _rooms_by_type(placed_rooms, rt_set: Set[int]) -> List[dict]:
    return [r for r in placed_rooms
            if int(r.get("room_type", 0)) in rt_set
            and int(r.get("room_id", 0)) > 0]


def _room_cells_map(room_id_grid: np.ndarray) -> Dict[int, List[Tuple[int, int]]]:
    H, W = room_id_grid.shape
    out: Dict[int, List[Tuple[int, int]]] = {}
    for r in range(H):
        for c in range(W):
            rid = int(room_id_grid[r, c])
            if rid > 0:
                out.setdefault(rid, []).append((r, c))
    return out


def _adjacent_with_corridor_buffer(rid_a: int, rid_b: int,
                                   room_id_grid: np.ndarray,
                                   corridor_mask: np.ndarray) -> int:
    """a と b の直接 4-隣接ペア数 (廊下を挟まない箇所)。"""
    H, W = room_id_grid.shape
    count = 0
    for r in range(H):
        for c in range(W):
            if int(room_id_grid[r, c]) != rid_a:
                continue
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not _in(nr, nc, H, W):
                    continue
                if int(room_id_grid[nr, nc]) == rid_b:
                    count += 1
    return count


def _manhattan_min(cells_a: List[Tuple[int, int]],
                   cells_b: List[Tuple[int, int]]) -> int:
    best = 10**9
    for (ra, ca) in cells_a:
        for (rb, cb) in cells_b:
            d = abs(ra - rb) + abs(ca - cb)
            if d < best:
                best = d
    return best if best < 10**9 else 0


def _max_straight_run(corridor_mask: np.ndarray) -> int:
    """corridor_mask 上の最長直線 (水平 or 垂直) 連続セル数。"""
    H, W = corridor_mask.shape
    best = 0
    # rows
    for r in range(H):
        run = 0
        for c in range(W):
            if corridor_mask[r, c]:
                run += 1
                if run > best:
                    best = run
            else:
                run = 0
    # cols
    for c in range(W):
        run = 0
        for r in range(H):
            if corridor_mask[r, c]:
                run += 1
                if run > best:
                    best = run
            else:
                run = 0
    return best


def compute_soft_penalties(room_grid: np.ndarray, room_id_grid: np.ndarray,
                           corridor_mask: np.ndarray,
                           placed_rooms: List[dict]
                           ) -> Tuple[int, float, List[str]]:
    """SOFT NG 違反数・合計減点・詳細ログを返す。"""
    W = NG_SOFT_WEIGHTS
    details: List[str] = []
    total_penalty = 0.0
    n_viol = 0

    cells_map = _room_cells_map(room_id_grid)
    bedrooms = _rooms_by_type(placed_rooms, {int(RoomType.BEDROOM)})
    toilets  = _rooms_by_type(placed_rooms, {int(RoomType.TOILET)})
    baths    = _rooms_by_type(placed_rooms, {int(RoomType.BATH)})
    kitchens = _rooms_by_type(placed_rooms, {int(RoomType.KITCHEN),
                                             int(RoomType.LIVING),
                                             int(RoomType.DINING)})
    livings  = _rooms_by_type(placed_rooms, {int(RoomType.LIVING)})

    # SOFT-2: 寝室↔水回り 直接 4-隣接 (廊下を挟まない)
    for br in bedrooms:
        brid = int(br["room_id"])
        for wr in toilets + baths:
            wrid = int(wr["room_id"])
            n_adj = _adjacent_with_corridor_buffer(brid, wrid,
                                                   room_id_grid, corridor_mask)
            if n_adj > 0:
                pen = W["adjacent_bedroom_wet"] * 1.0 * n_adj
                total_penalty += pen
                n_viol += 1
                details.append(f"SOFT-2 寝室{brid}↔水回り{wrid} adj={n_adj}")

    # SOFT-4: LDK(LIVING) 直結トイレ
    for lv in livings:
        lrid = int(lv["room_id"])
        for tl in toilets:
            trid = int(tl["room_id"])
            n_adj = _adjacent_with_corridor_buffer(lrid, trid,
                                                   room_id_grid, corridor_mask)
            if n_adj > 0:
                pen = W["ldk_toilet_direct"] * 1.5
                total_penalty += pen
                n_viol += 1
                details.append(f"SOFT-4 LDK{lrid}↔トイレ{trid}")

    # SOFT-6: 3 セル超直線廊下
    run = _max_straight_run(corridor_mask)
    if run > 3:
        pen = W["long_corridor"] * (run - 3) * 0.5
        total_penalty += pen
        n_viol += 1
        details.append(f"SOFT-6 長廊下 run={run}")

    # SOFT-7: 寝室↔トイレ Manhattan > 11
    for br in bedrooms:
        brid = int(br["room_id"])
        b_cells = cells_map.get(brid, [])
        if not b_cells or not toilets:
            continue
        dmin = min(_manhattan_min(b_cells, cells_map.get(int(tl["room_id"]), []))
                   for tl in toilets if cells_map.get(int(tl["room_id"])))
        if dmin > 11:
            pen = W["bedroom_toilet_dist"] * (dmin - 11) * 0.2
            total_penalty += pen
            n_viol += 1
            details.append(f"SOFT-7 寝室{brid}→トイレ dist={dmin}")

    # SOFT-8: KITCHEN↔BATH Manhattan > 7
    kitchen_only = _rooms_by_type(placed_rooms, {int(RoomType.KITCHEN),
                                                  int(RoomType.LIVING)})
    for kr in kitchen_only:
        krid = int(kr["room_id"])
        k_cells = cells_map.get(krid, [])
        if not k_cells:
            continue
        for br_room in baths:
            brid = int(br_room["room_id"])
            b_cells = cells_map.get(brid, [])
            if not b_cells:
                continue
            d = _manhattan_min(k_cells, b_cells)
            if d > 7:
                pen = W["kitchen_bath_dist"] * (d - 7) * 0.3
                total_penalty += pen
                n_viol += 1
                details.append(f"SOFT-8 KIT{krid}↔BATH{brid} dist={d}")

    # SOFT-13/14/15: 寝室 4-隣接 {トイレ/浴室/キッチン}
    for br in bedrooms:
        brid = int(br["room_id"])
        for other in toilets + baths + kitchens:
            orid = int(other["room_id"])
            if orid == brid:
                continue
            n_adj = _adjacent_with_corridor_buffer(brid, orid,
                                                   room_id_grid, corridor_mask)
            if n_adj > 0:
                pen = W["bedroom_wet_kitchen_adj"] * 0.8 * n_adj
                total_penalty += pen
                n_viol += 1
                details.append(f"SOFT-13/14/15 寝室{brid}↔{orid} adj={n_adj}")

    return n_viol, float(total_penalty), details


# ─────────────────────────────────────────────────────────────────
# HARD repair (best-effort)
# ─────────────────────────────────────────────────────────────────
def attempt_hard_repair(room_grid: np.ndarray, room_id_grid: np.ndarray,
                        corridor_mask: np.ndarray, site_mask: np.ndarray,
                        placed_rooms: List[dict],
                        entrance: Tuple[int, int]) -> bool:
    """NG-1 / NG-3 救済: 違反対象室から hub (corridor ∪ ENTRANCE ∪ PUB room) まで
    BEDROOM を回避する BFS 経路を引き、経路上の非寝室居室セルを
    廊下化する。1 セルでも carve できれば True を返す。

    NG-22 は Phase 5 配置由来なので Phase 11 では repair しない。
    """
    H, W = room_grid.shape
    hv = check_hard_violations(room_grid, room_id_grid, corridor_mask,
                               site_mask, placed_rooms, entrance)
    repaired = False
    target_rids = set(hv["NG-1"]) | set(hv["NG-3"])
    if not target_rids:
        return False
    # min_cells table
    from config import DEFAULT_ROOM_PROGRAM
    prog_min = {(int(p[0]), int(p[3])): p[1] for p in DEFAULT_ROOM_PROGRAM}
    cells_by_rid: Dict[int, Set[Tuple[int, int]]] = {}
    for r in range(H):
        for c in range(W):
            rid = int(room_id_grid[r, c])
            if rid > 0:
                cells_by_rid.setdefault(rid, set()).add((r, c))

    min_by_rid: Dict[int, int] = {}
    for room in placed_rooms:
        rid = int(room.get("room_id", 0))
        if rid <= 0:
            continue
        key = (int(room.get("room_type", 0)), int(room.get("zone", 0)))
        min_by_rid[rid] = int(room.get("min_cells", prog_min.get(key, 1)))

    from ._corridor_utils import is_4connected, bbox_ar

    def _can_carve(r, c) -> bool:
        rid = int(room_id_grid[r, c])
        if rid <= 0:
            return False
        # never carve wet rooms or entrance (but bedroom IS carveable —
        # turning one bedroom cell into a corridor is the correct repair
        # for NG-1 "bedroom-used-as-traversal").
        rt = int(room_grid[r, c])
        if rt in _WET_TYPES:
            return False
        if rt == int(RoomType.ENTRANCE):
            return False
        if (r, c) == tuple(entrance):
            return False
        if not site_mask[r, c]:
            return False
        cells = cells_by_rid.get(rid, set())
        if (r, c) not in cells:
            return False
        remaining = cells - {(r, c)}
        # HARD repair: min_cells を軽く relax (floor = max(min - 2, 1))。
        # NG-1/NG-3 (実在しない間取り) を残すより、数セル縮む方が
        # 現実的。大きな相対縮小は避けるため -2 で打ち止め。
        floor = max(min_by_rid.get(rid, 1) - 2, 1)
        if len(remaining) < floor:
            return False
        if not is_4connected(remaining):
            return False
        if bbox_ar(remaining) > 8.0:
            return False
        return True

    def _is_hub(r, c) -> bool:
        if corridor_mask[r, c]:
            return True
        if int(room_grid[r, c]) in _PUB_HUB_TYPES:
            return True
        if (r, c) == tuple(entrance):
            return True
        return False

    from ._corridor_utils import is_4connected

    def _find_and_carve(rid: int, blocked: Set[Tuple[int, int]]) -> bool:
        """BFS で rid から hub への経路を探索し、シミュレーションが通れば carve。
        blocked は BFS で避けるセル集合 (前回試行で simulation に失敗した cell)。"""
        room_cells = cells_by_rid.get(rid, set())
        if not room_cells:
            return False
        src_cells: Set[Tuple[int, int]] = set()
        for (r, c) in room_cells:
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not _in(nr, nc, H, W):
                    continue
                if not site_mask[nr, nc]:
                    continue
                if (nr, nc) in blocked:
                    continue
                src_cells.add((nr, nc))

        parent: Dict[Tuple[int, int], Tuple[int, int] | None] = {}
        q: deque = deque()
        for s in src_cells:
            r, c = s
            if _is_hub(r, c) or _can_carve(r, c):
                parent[s] = None
                q.append(s)

        found = None
        while q:
            cur = q.popleft()
            r, c = cur
            if _is_hub(r, c):
                found = cur
                break
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not _in(nr, nc, H, W):
                    continue
                if not site_mask[nr, nc]:
                    continue
                n = (nr, nc)
                if n in parent or n in blocked:
                    continue
                n_rid = int(room_id_grid[nr, nc])
                if n_rid == rid:
                    continue
                if _is_hub(nr, nc):
                    parent[n] = cur
                    q.append(n)
                    continue
                if _can_carve(nr, nc):
                    parent[n] = cur
                    q.append(n)

        if found is None:
            return False

        # Reconstruct path and simulate
        path = []
        cur = found
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        scratch: Dict[int, Set[Tuple[int, int]]] = {}
        to_carve: List[Tuple[int, int]] = []
        fail_cell: Tuple[int, int] | None = None
        for (r, c) in path:
            if _is_hub(r, c):
                continue
            n_rid = int(room_id_grid[r, c])
            if n_rid > 0:
                if n_rid not in scratch:
                    scratch[n_rid] = set(cells_by_rid.get(n_rid, set()))
                cells = scratch[n_rid]
                if (r, c) not in cells:
                    fail_cell = (r, c); break
                remaining = cells - {(r, c)}
                floor = max(min_by_rid.get(n_rid, 1) - 2, 1)
                if len(remaining) < floor:
                    fail_cell = (r, c); break
                if not is_4connected(remaining):
                    fail_cell = (r, c); break
                scratch[n_rid] = remaining
            to_carve.append((r, c))
        if fail_cell is not None:
            blocked.add(fail_cell)
            return False
        if not to_carve:
            return False
        for (r, c) in to_carve:
            n_rid = int(room_id_grid[r, c])
            if n_rid > 0:
                cells_by_rid[n_rid].discard((r, c))
            corridor_mask[r, c] = True
            room_grid[r, c] = int(RoomType.CORRIDOR)
            room_id_grid[r, c] = 0
        return True

    for rid in target_rids:
        blocked: Set[Tuple[int, int]] = set()
        # Try up to 6 alternative paths (blocking simulation-failing cells).
        for _try in range(6):
            if _find_and_carve(rid, blocked):
                repaired = True
                break
    return repaired

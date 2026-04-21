"""
Phase 11 utilities — candidate extraction, gain, Steiner-like routing.

Cells on a 2D grid; all functions take numpy arrays where useful but
operate with plain-python set/dict structures for mutation speed.
"""
from __future__ import annotations
from collections import deque
from typing import Dict, Set, Tuple, Iterable, List
import numpy as np

from config import RoomType, CORRIDOR_GAIN_WEIGHTS

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


# Corridor + these room types form the "hub" (reachable from entrance).
_PUBLIC_HUB_TYPES = {
    int(RoomType.ENTRANCE), int(RoomType.LIVING),
    int(RoomType.DINING),   int(RoomType.KITCHEN),
}

# Which room types must be included in the required connection set R.
# Corridor / storage / unassigned are not required.
_REQUIRED_TYPES = {
    int(RoomType.ENTRANCE),
    int(RoomType.LIVING),
    int(RoomType.DINING),
    int(RoomType.KITCHEN),
    int(RoomType.BEDROOM),
    int(RoomType.BATH),
    int(RoomType.TOILET),
}


def required_for_connection(rtype: int) -> bool:
    return int(rtype) in _REQUIRED_TYPES


def in_bounds(r: int, c: int, H: int, W: int) -> bool:
    return 0 <= r < H and 0 <= c < W


def is_interior_cell(r: int, c: int, site_mask: np.ndarray) -> bool:
    """True iff all 4 neighbors of (r,c) are inside the site."""
    H, W = site_mask.shape
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if not in_bounds(nr, nc, H, W) or not site_mask[nr, nc]:
            return False
    return True


def neighbor_rooms(r: int, c: int, room_id_grid: np.ndarray,
                   corridor_mask: np.ndarray, entrance_rid: int,
                   room_grid: np.ndarray | None = None) -> Set[int]:
    """
    Distinct room-ids among 4-neighbors. Treats corridor + PUBLIC-type
    rooms (entrance/LDK/DK/K) as a shared 'hub' id (=entrance_rid).
    """
    H, W = room_id_grid.shape
    out: Set[int] = set()
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if not in_bounds(nr, nc, H, W):
            continue
        if corridor_mask[nr, nc]:
            out.add(entrance_rid)
            continue
        if room_grid is not None:
            nt = int(room_grid[nr, nc])
            if nt in _PUBLIC_HUB_TYPES:
                out.add(entrance_rid)
                continue
        rid = int(room_id_grid[nr, nc])
        if rid > 0:
            out.add(rid)
    return out


def is_4connected(cells: Set[Tuple[int, int]]) -> bool:
    if len(cells) <= 1:
        return True
    start = next(iter(cells))
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if n in cells and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen) == len(cells)


def bbox_ar(cells: Iterable[Tuple[int, int]]) -> float:
    cells = list(cells)
    if not cells:
        return 1.0
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    h = max(rs) - min(rs) + 1
    w = max(cs) - min(cs) + 1
    return max(h, w) / max(min(h, w), 1)


def can_carve(r: int, c: int, rid: int,
              cells_by_rid: Dict[int, Set[Tuple[int, int]]],
              min_by_rid: Dict[int, int],
              max_ar: float = 4.0) -> bool:
    """
    Returns True if carving (r,c) out of rid keeps:
    - min_cells invariant
    - remaining cells still 4-connected
    - bbox aspect ratio <= max_ar
    """
    cells = cells_by_rid.get(rid)
    if not cells or (r, c) not in cells:
        return False
    remaining = cells - {(r, c)}
    if len(remaining) < min_by_rid.get(rid, 1):
        return False
    if not is_4connected(remaining):
        return False
    if bbox_ar(remaining) > max_ar:
        return False
    return True


# ─────────────────────────────────────────────────────────────────
# Required-set connectivity on current (room_id_grid + corridor_mask).
# Two required rooms are connected if 4-adjacent, or via corridor/entrance.
# ─────────────────────────────────────────────────────────────────
def required_components(required_rids: Set[int],
                        cells_by_rid: Dict[int, Set[Tuple[int, int]]],
                        corridor_mask: np.ndarray,
                        room_id_grid: np.ndarray,
                        entrance_rid: int,
                        room_grid: np.ndarray | None = None) -> List[Set[int]]:
    """
    Nodes: required rids + a HUB pseudo-node representing corridor ∪
    PUBLIC-type rooms (entrance/LDK/DK/K). Edges: A adjacent to HUB iff
    A has a cell 4-adjacent to a corridor cell or to a PUB-type cell.
    PRIVATE rooms are NOT allowed to bridge each other via direct
    adjacency (would be "corridor through bedroom"). This matches the
    Japanese-house design rule and the test_pipeline contract.
    """
    H, W = room_id_grid.shape
    HUB = -1
    neighbors: Dict[int, Set[int]] = {HUB: set()}
    for rid in required_rids:
        neighbors[rid] = set()

    for rid in required_rids:
        for (r, c) in cells_by_rid.get(rid, set()):
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not in_bounds(nr, nc, H, W):
                    continue
                if corridor_mask[nr, nc]:
                    neighbors[rid].add(HUB)
                    neighbors[HUB].add(rid)
                    continue
                if room_grid is not None:
                    nt = int(room_grid[nr, nc])
                    if nt in _PUBLIC_HUB_TYPES:
                        neighbors[rid].add(HUB)
                        neighbors[HUB].add(rid)
                        continue
                n_rid = int(room_id_grid[nr, nc])
                if n_rid == entrance_rid:
                    neighbors[rid].add(HUB)
                    neighbors[HUB].add(rid)

    if entrance_rid in required_rids:
        neighbors[entrance_rid].add(HUB)
        neighbors[HUB].add(entrance_rid)

    # BFS components
    seen: Set[int] = set()
    comps: List[Set[int]] = []
    for node in list(neighbors.keys()):
        if node in seen:
            continue
        comp: Set[int] = set()
        q = deque([node])
        seen.add(node)
        while q:
            x = q.popleft()
            comp.add(x)
            for y in neighbors[x]:
                if y not in seen:
                    seen.add(y)
                    q.append(y)
        req_only = {x for x in comp if x != HUB and x in required_rids}
        if req_only:
            comps.append(req_only)
    return comps


def required_connected(required_rids: Set[int],
                       cells_by_rid: Dict[int, Set[Tuple[int, int]]],
                       corridor_mask: np.ndarray,
                       room_id_grid: np.ndarray,
                       entrance_rid: int,
                       room_grid: np.ndarray | None = None) -> bool:
    comps = required_components(required_rids, cells_by_rid, corridor_mask,
                                room_id_grid, entrance_rid, room_grid)
    # all required rids must be in one component AND each must be linked to HUB
    if not comps:
        return True
    # Every required rid must appear in exactly one component that is
    # HUB-attached (via the neighbors dict above — implicit: all comps
    # returned are HUB-connected because we only return comps w/ req rids
    # and we always add HUB edges when PUB-adjacent).
    # For a room with NO adjacency to HUB/corridor/PUB, it forms its own
    # component in required_components.
    if len(comps) > 1:
        return False
    return comps[0] == required_rids


# ─────────────────────────────────────────────────────────────────
# Gain function
# ─────────────────────────────────────────────────────────────────
def compute_gain(r: int, c: int,
                 cells_by_rid: Dict[int, Set[Tuple[int, int]]],
                 min_by_rid: Dict[int, int],
                 room_id_grid: np.ndarray,
                 corridor_mask: np.ndarray,
                 site_mask: np.ndarray,
                 zone_grid: np.ndarray,
                 entrance_rid: int,
                 required_rids: Set[int],
                 room_grid: np.ndarray | None = None) -> float:
    """
    gain(c) = W.conn * delta_connected_required
            + W.hub  * max(0, |N(c)|-2)**2
            + W.zone * delta_zone_consistency
            - W.shape * delta_shape_penalty
            - 1
    """
    W = CORRIDOR_GAIN_WEIGHTS
    # neighbor distinct rooms (required-relevant)
    nb = neighbor_rooms(r, c, room_id_grid, corridor_mask, entrance_rid, room_grid)
    nb_req = {rid for rid in nb if rid in required_rids or rid == entrance_rid}

    # delta connected rooms: pretend carving adds a corridor that connects
    # all nb_req into one. Measured as (|nb_req| - 1) when nb_req>=2, else 0.
    delta_conn = max(0, len(nb_req) - 1)

    # hub
    hub = max(0, len(nb) - 2) ** 2

    # zone consistency: reward if neighbors share zone (public/private/wet)
    if zone_grid is not None and len(nb) >= 2:
        zones = set()
        H, Wd = room_id_grid.shape
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < Wd and site_mask[nr, nc]:
                zones.add(int(zone_grid[nr, nc]))
        zone_cons = 1.0 if len(zones) == 1 else 0.0
    else:
        zone_cons = 0.0

    # shape penalty: bbox-AR delta on the original room
    rid = int(room_id_grid[r, c])
    shape_pen = 0.0
    if rid > 0 and rid in cells_by_rid:
        cells = cells_by_rid[rid]
        if (r, c) in cells and len(cells) > 1:
            before = bbox_ar(cells)
            after = bbox_ar(cells - {(r, c)})
            shape_pen = max(0.0, after - before)

    return (W["conn"] * delta_conn
            + W["hub"] * hub
            + W["zone"] * zone_cons
            - W["shape"] * shape_pen
            - 1.0)


# ─────────────────────────────────────────────────────────────────
# Candidate extraction
# ─────────────────────────────────────────────────────────────────
def core_candidates(site_mask: np.ndarray,
                    room_id_grid: np.ndarray,
                    corridor_mask: np.ndarray,
                    cells_by_rid: Dict[int, Set[Tuple[int, int]]],
                    min_by_rid: Dict[int, int],
                    entrance_rid: int,
                    entrance_cell: Tuple[int, int],
                    room_grid: np.ndarray | None = None) -> List[Tuple[int, int]]:
    """Cells that neighbor >=2 distinct rooms AND are interior AND can be
    carved AND have at least one neighbor in the current hub
    (corridor ∪ PUB-type rooms). The hub constraint makes the growing
    corridor set stay connected to entrance."""
    H, W = site_mask.shape
    out = []
    for r in range(H):
        for c in range(W):
            if not site_mask[r, c]:
                continue
            if corridor_mask[r, c]:
                continue
            if not is_interior_cell(r, c, site_mask):
                continue
            if (r, c) == tuple(entrance_cell):
                continue
            rid = int(room_id_grid[r, c])
            if rid <= 0:
                continue
            if rid == entrance_rid:
                continue
            # hub adjacency (grows corridor from entrance outward)
            if not _is_hub_adjacent(r, c, corridor_mask, room_grid,
                                     room_id_grid, entrance_rid):
                continue
            nb = neighbor_rooms(r, c, room_id_grid, corridor_mask, entrance_rid, room_grid)
            if len(nb) < 2:
                continue
            if not can_carve(r, c, rid, cells_by_rid, min_by_rid):
                continue
            out.append((r, c))
    return out


def _is_hub_adjacent(r: int, c: int, corridor_mask: np.ndarray,
                     room_grid, room_id_grid: np.ndarray,
                     entrance_rid: int) -> bool:
    H, W = corridor_mask.shape
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if not in_bounds(nr, nc, H, W):
            continue
        if corridor_mask[nr, nc]:
            return True
        if int(room_id_grid[nr, nc]) == entrance_rid:
            return True
        if room_grid is not None and int(room_grid[nr, nc]) in _PUBLIC_HUB_TYPES:
            return True
    return False


def extension_candidates(site_mask: np.ndarray,
                         room_id_grid: np.ndarray,
                         corridor_mask: np.ndarray,
                         cells_by_rid: Dict[int, Set[Tuple[int, int]]],
                         min_by_rid: Dict[int, int],
                         entrance_rid: int,
                         entrance_cell: Tuple[int, int],
                         room_grid: np.ndarray | None = None) -> List[Tuple[int, int]]:
    """Interior cells neighboring exactly one room (for extension)."""
    H, W = site_mask.shape
    out = []
    for r in range(H):
        for c in range(W):
            if not site_mask[r, c]:
                continue
            if corridor_mask[r, c]:
                continue
            if not is_interior_cell(r, c, site_mask):
                continue
            if (r, c) == tuple(entrance_cell):
                continue
            rid = int(room_id_grid[r, c])
            if rid <= 0 or rid == entrance_rid:
                continue
            nb = neighbor_rooms(r, c, room_id_grid, corridor_mask, entrance_rid, room_grid)
            if len(nb) != 1:
                continue
            if not _is_hub_adjacent(r, c, corridor_mask, room_grid,
                                     room_id_grid, entrance_rid):
                continue
            if not can_carve(r, c, rid, cells_by_rid, min_by_rid):
                continue
            out.append((r, c))
    return out


# ─────────────────────────────────────────────────────────────────
# Loop detection (回遊)
# ─────────────────────────────────────────────────────────────────
def has_circulation_loop(corridor_mask: np.ndarray,
                         room_id_grid: np.ndarray,
                         entrance_rid: int) -> bool:
    """Simple cycle detection in the corridor-ish graph."""
    # Nodes: corridor cells + entrance-room cells collapsed into one.
    # Use DFS over (corridor ∪ entrance-room) treating ENT cells as one super-node.
    H, W = corridor_mask.shape
    # If there are no corridors, no loop.
    if not corridor_mask.any():
        return False
    cells = []
    for r in range(H):
        for c in range(W):
            if corridor_mask[r, c] or int(room_id_grid[r, c]) == entrance_rid:
                cells.append((r, c))
    cells_set = set(cells)
    # Edges between 4-adjacent cells. Find cycles via BFS with parent tracking.
    seen = set()
    for start in cells:
        if start in seen:
            continue
        parent: Dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}
        q = deque([start])
        seen.add(start)
        while q:
            cur = q.popleft()
            r, c = cur
            for dr, dc in DIRS:
                n = (r + dr, c + dc)
                if n not in cells_set:
                    continue
                if n not in seen:
                    seen.add(n)
                    parent[n] = cur
                    q.append(n)
                elif parent.get(cur) != n:
                    # Found a back-edge → cycle
                    return True
    return False

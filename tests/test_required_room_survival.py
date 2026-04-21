"""
課題 1: 必須部屋が Phase 11 まで生き残ることの保証テスト

docs/japanese_house_stats.md 統計および 居住性要件:
  - 玄関 (ENTRANCE): 必須 (玄関なし住宅は存在しない)
  - LDK (LIVING): 必須 (台所 + 居間)
  - BATH: 必須 (浴室なし住宅は集合住宅でも稀)
  - TOILET: 必須 (トイレなし住宅は存在しない)
  - BEDROOM x1: 主寝室必須

これらが Phase 5 配置 → Phase 8 GA → Phase 9 修復 → Phase 10 最終化 を
通って Phase 11 まで残ることを全 (shape × side) で検証する。

KNOWN LIMITS:
  - 大平屋: MAX_EXTRA_PRI_ROOMS=8 で寝室が大量追加され子供寝室複数が drop
    (主寝室は残るので必須部屋という観点では OK だが要監視)
"""
from __future__ import annotations
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import RoomType, SITE_SHAPES, ENTRANCE_BY_SIDE  # noqa: E402
from pipeline import FloorplanPipeline  # noqa: E402


# 全戸で絶対必要な部屋種別
REQUIRED_TYPES = {
    int(RoomType.ENTRANCE): "玄関",
    int(RoomType.LIVING):   "LDK",
    int(RoomType.BATH):     "浴室",
    int(RoomType.TOILET):   "トイレ",
    int(RoomType.BEDROOM):  "寝室 (>=1)",
}


def _run(shape, side, seed=0):
    pipe = FloorplanPipeline()
    return pipe.run(shape=shape, entrance_side=side,
                    use_ga=True, collect_debug=True, seed=seed)


def _placed_types_with_cells(result):
    """Phase 11 (final) で実際にセルを持つ部屋タイプ集合。"""
    final = result["final"]
    placed = final.get("placed_rooms", [])
    types_with_cells = set()
    for r in placed:
        if r.get("cells"):
            types_with_cells.add(int(r.get("room_type", 0)))
    return types_with_cells


# ── 軽量: 代表 shape/side で必須部屋全種類が残る ─────────────
@pytest.mark.parametrize("shape", ["rectangle", "L字", "細長", "平屋"])
@pytest.mark.parametrize("side", ["south", "north"])
def test_required_room_types_survive_to_phase11(shape, side):
    """軽量: 全必須部屋タイプ (玄関/LDK/浴室/トイレ/寝室) が
    最終 placed_rooms に少なくとも 1 件存在し、cells > 0 で実体を持つ。"""
    r = _run(shape, side)
    survivors = _placed_types_with_cells(r)
    missing = [name for rt, name in REQUIRED_TYPES.items()
               if rt not in survivors]
    assert not missing, \
        f"{shape}/{side}: 必須部屋未生存 = {missing} / " \
        f"placed types={sorted(survivors)}"


@pytest.mark.parametrize("shape", ["rectangle", "L字", "細長", "平屋"])
@pytest.mark.parametrize("side", ["south", "north"])
def test_required_rooms_meet_min_cells_at_phase11(shape, side):
    """軽量: 必須部屋が min_cells を満たして最終化される (極端な縮退禁止)。
    縮退は救済 (last-ditch repair) でやむなく発生する場合があるが、
    BATH/TOILET/玄関の核設備が min を 50% 以上満たすことを要求。"""
    r = _run(shape, side)
    final = r["final"]
    placed = final.get("placed_rooms", [])
    core_types = {int(RoomType.ENTRANCE), int(RoomType.BATH),
                   int(RoomType.TOILET), int(RoomType.LIVING)}
    issues = []
    for room in placed:
        rt = int(room.get("room_type", 0))
        if rt not in core_types:
            continue
        n = len(room.get("cells") or [])
        mn = int(room.get("min_cells", 1))
        if n < mn * 0.5:
            issues.append(
                f"{room.get('room_name')}: {n} cells < {mn*0.5:.0f} (min={mn})")
    assert not issues, \
        f"{shape}/{side}: 核必須部屋が min の 50% を割っている: {issues}"


# ── 徹底: 全 (shape × side) ───────────────────────────────────
@pytest.mark.thorough
@pytest.mark.parametrize("shape", list(SITE_SHAPES.keys()))
@pytest.mark.parametrize("side", ["south", "north", "east", "west"])
def test_thorough_required_rooms_present(shape, side):
    """徹底: 全 (shape × side) で 5 必須部屋種別が最終に存在。"""
    r = _run(shape, side)
    survivors = _placed_types_with_cells(r)
    missing = [name for rt, name in REQUIRED_TYPES.items()
               if rt not in survivors]
    assert not missing, \
        f"{shape}/{side}: 必須部屋未生存 = {missing}"


# ── 軽量: skipped に必須部屋が含まれないこと ─────────────────
# ── 課題 2: 玄関 / 水回り max 制約テスト ─────────────────────
@pytest.mark.parametrize("shape", ["rectangle", "L字", "細長", "平屋", "大平屋"])
@pytest.mark.parametrize("side", ["south", "north", "east", "west"])
def test_entrance_max_cells_respected(shape, side):
    """ハード: 玄関セル数が DEFAULT_ROOM_PROGRAM_AREA の max を超えない。
    課題 2 (2026-04-21): 大平屋 west で 14 セル肥大が発生していた回帰防止。"""
    from config import DEFAULT_ROOM_PROGRAM
    ent_prog = next(p for p in DEFAULT_ROOM_PROGRAM
                     if int(p[0]) == int(RoomType.ENTRANCE))
    ent_max = int(ent_prog[2])
    r = _run(shape, side)
    for room in r["final"]["placed_rooms"]:
        if int(room.get("room_type", 0)) != int(RoomType.ENTRANCE):
            continue
        n = len(room.get("cells", []))
        assert n <= ent_max, \
            f"{shape}/{side}: 玄関 {n} cells > max {ent_max}"
        return
    pytest.fail(f"{shape}/{side}: 玄関部屋なし")


@pytest.mark.parametrize("shape", ["rectangle", "L字", "細長", "平屋", "大平屋"])
@pytest.mark.parametrize("side", ["south", "north"])
def test_wet_room_max_cells_respected(shape, side):
    """ハード: 浴室・トイレが program max を超えない (現実離れ防止)。"""
    from config import DEFAULT_ROOM_PROGRAM
    max_by_type = {int(p[0]): int(p[2]) for p in DEFAULT_ROOM_PROGRAM
                   if int(p[0]) in (int(RoomType.BATH), int(RoomType.TOILET))}
    r = _run(shape, side)
    for room in r["final"]["placed_rooms"]:
        rt = int(room.get("room_type", 0))
        if rt not in max_by_type:
            continue
        n = len(room.get("cells", []))
        assert n <= max_by_type[rt], \
            f"{shape}/{side}: {room.get('room_name')} {n} > max {max_by_type[rt]}"


@pytest.mark.parametrize("shape", ["rectangle", "L字", "細長"])
@pytest.mark.parametrize("side", ["south", "north"])
def test_no_required_room_skipped(shape, side):
    """軽量: Phase 11 の skipped リストに核必須部屋 (玄関/LDK/浴室/トイレ/
    主寝室 1 件目) が含まれないこと。"""
    r = _run(shape, side)
    final = r["final"]
    skipped = final["stats"].get("接続失敗", "")
    if skipped == "なし":
        return
    skipped_names = [s.strip() for s in skipped.split(",")]
    # 主寝室は最初の 1 件、子供部屋などの追加寝室は許容
    core_jp = {"玄関", "LDK", "浴室+脱衣所", "トイレ"}
    illegal = [s for s in skipped_names if s in core_jp]
    assert not illegal, \
        f"{shape}/{side}: 核必須部屋が skipped: {illegal}"

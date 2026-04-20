"""
共通フィクスチャ。

phase01〜phase10 を順に実行し、各フェーズの出力を session スコープで
再利用できるようにする。フェーズ単体の契約テストは対応する
`phaseNN_out` フィクスチャを参照すれば良い。
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    COARSE_H, COARSE_W, SCALE, CELL_SIZE_M,
    DEFAULT_ROOM_PROGRAM, DEFAULT_ENTRANCE,
    COVERAGE_LIMIT, RESIDENTIAL_TYPES, ISOLATION_THRESHOLD,
    GA_GENERATIONS, GA_POP_SIZE, GA_ELITE_RATIO,
)
from phases import (  # noqa: E402
    Phase01SiteGrid, Phase02Precompute, Phase03Zoning, Phase04Upscale,
    Phase05RoomPlacement, Phase07Evaluate,
    Phase08GA, Phase09Repair, Phase10Finalize, Phase11Corridor,
)

# SHAPE は COARSE_H/W (=6) と整合する「平屋」(6×6) を使用。
# 基準 rectangle は 4×4 に再定義されたが、テストは 6×6 fixture を想定しているため。
SHAPE = "平屋"


def _upscale(m: np.ndarray, scale: int) -> np.ndarray:
    return np.kron(m, np.ones((scale, scale), dtype=m.dtype))


@pytest.fixture(scope="session")
def phase01_out():
    # テスト実行順によって他のテストが np.random / random のグローバル
    # 状態を消費していると phase01 以降の出力が seed=0 想定から
    # ズレるため、fixture 初期化時にリセットする。
    import random as _rnd
    _rnd.seed(0)
    np.random.seed(0)
    inp = dict(
        shape=SHAPE, coarse_h=COARSE_H, coarse_w=COARSE_W,
        cell_size_m=CELL_SIZE_M, entrance=DEFAULT_ENTRANCE[SHAPE],
    )
    return Phase01SiteGrid()(inp)


@pytest.fixture(scope="session")
def phase02_out(phase01_out):
    return Phase02Precompute()(dict(phase01_out))


@pytest.fixture(scope="session")
def phase03_out(phase02_out):
    return Phase03Zoning()(dict(phase02_out))


@pytest.fixture(scope="session")
def phase04_ctx(phase02_out, phase03_out):
    """Phase4 出力 + pipeline.py で行う south/dist のアップスケールを反映した ctx。"""
    ctx = {**phase02_out, **phase03_out}
    p4 = Phase04Upscale()({**ctx, "scale": SCALE})
    p4["south_map"] = _upscale(ctx["south_map"], SCALE).astype(np.float32)
    p4["dist_map"] = _upscale(ctx["dist_map"], SCALE).astype(np.float32)
    p4["room_program"] = DEFAULT_ROOM_PROGRAM
    p4["cell_size_m"] = CELL_SIZE_M
    return p4


@pytest.fixture(scope="session")
def phase05_out(phase04_ctx):
    return Phase05RoomPlacement()(dict(phase04_ctx))


@pytest.fixture(scope="session")
def phase07_out(phase04_ctx, phase05_out):
    ctx = {**phase04_ctx, **phase05_out,
           "coverage_limit": COVERAGE_LIMIT,
           "residential_types": [int(t) for t in RESIDENTIAL_TYPES]}
    return Phase07Evaluate()(ctx)


@pytest.fixture(scope="session")
def phase09_out_no_ga(phase04_ctx, phase05_out, phase07_out):
    """GA を経由せず Phase9 を実行した結果（高速）。"""
    ctx = {**phase04_ctx, **phase05_out, **phase07_out}
    ctx["best_room_grid"] = ctx["room_grid"]
    ctx["best_room_id_grid"] = ctx["room_id_grid"]
    ctx["best_placed_rooms"] = ctx["placed_rooms"]
    ctx["best_scores"] = ctx["scores"]
    ctx["isolation_threshold"] = ISOLATION_THRESHOLD
    return Phase09Repair()(ctx)


@pytest.fixture(scope="session")
def phase10_out(phase04_ctx, phase05_out, phase09_out_no_ga):
    ctx = {**phase04_ctx, **phase05_out, **phase09_out_no_ga}
    ctx["room_grid"] = phase09_out_no_ga["room_grid"]
    return Phase10Finalize()(ctx)


@pytest.fixture(scope="session")
def phase11_out(phase04_ctx, phase10_out, phase09_out_no_ga):
    ctx = {**phase04_ctx, **phase09_out_no_ga,
           "room_grid": phase10_out["room_grid"],
           "room_id_grid": phase10_out["room_id_grid"],
           "placed_rooms": phase09_out_no_ga["placed_rooms"]}
    return Phase11Corridor()(ctx)

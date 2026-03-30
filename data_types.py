"""
data_types.py — 各フェーズの入出力データ型定義

TypedDict を用いてインターフェイスを型で明文化し、
フェーズ差し替え時の互換性チェックを容易にする。
"""
from __future__ import annotations
from typing import TypedDict, List, Tuple, Optional, Dict, Any
import numpy as np


# ─────────────────────────────────────────────────────────────
# 共通型エイリアス
# ─────────────────────────────────────────────────────────────
Grid2D    = np.ndarray   # shape (H, W), dtype compatible
BoolGrid  = np.ndarray   # shape (H, W), dtype bool
FloatGrid = np.ndarray   # shape (H, W), dtype float32
IntGrid   = np.ndarray   # shape (H, W), dtype int8 / int16
Coord     = Tuple[int, int]   # (row, col)


# ─────────────────────────────────────────────────────────────
# Phase 1: 敷地 → グリッド変換
# ─────────────────────────────────────────────────────────────
class Phase1Input(TypedDict):
    shape:       str          # 敷地形状パターン名
    coarse_h:    int          # 粗グリッド高さ
    coarse_w:    int          # 粗グリッド幅
    cell_size_m: float        # 1セルの実寸 [m]
    entrance:    Coord        # 玄関セル座標 (row, col)

class Phase1Output(TypedDict):
    site_mask:   BoolGrid     # (H, W) bool — 有効セルTrue
    entrance:    Coord
    coarse_h:    int
    coarse_w:    int
    cell_size_m: float
    stats:       Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 2: 事前計算マップ
# ─────────────────────────────────────────────────────────────
class Phase2Input(TypedDict):
    site_mask:    BoolGrid
    entrance:     Coord
    cell_size_m:  float
    coarse_h:     int
    coarse_w:     int

class Phase2Output(TypedDict):
    south_map:    FloatGrid   # 南方位スコア [0-1]
    dist_map:     FloatGrid   # 玄関BFS距離スコア [0-1] (近=高)
    ext_map:      FloatGrid   # 外壁接触スコア [0-1]
    window_mask:  BoolGrid    # 窓アクセス可能セル
    site_mask:    BoolGrid    # passthrough
    entrance:     Coord
    coarse_h:     int
    coarse_w:     int
    stats:        Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 3: ゾーニング
# ─────────────────────────────────────────────────────────────
class Phase3Input(TypedDict):
    site_mask:    BoolGrid
    south_map:    FloatGrid
    dist_map:     FloatGrid
    ext_map:      FloatGrid
    window_mask:  BoolGrid
    entrance:     Coord
    coarse_h:     int
    coarse_w:     int

class Phase3Output(TypedDict):
    zone_grid:    IntGrid     # (H, W) int8 — ゾーンID
    window_mask:  BoolGrid
    site_mask:    BoolGrid
    entrance:     Coord
    coarse_h:     int
    coarse_w:     int
    stats:        Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 4: アップスケール
# ─────────────────────────────────────────────────────────────
class Phase4Input(TypedDict):
    zone_grid:    IntGrid     # (coarse_h, coarse_w)
    site_mask:    BoolGrid    # (coarse_h, coarse_w)
    window_mask:  BoolGrid    # (coarse_h, coarse_w)
    entrance:     Coord       # 粗グリッド上の玄関
    scale:        int
    coarse_h:     int
    coarse_w:     int

class Phase4Output(TypedDict):
    zone_grid:    IntGrid     # (coarse_h*scale, coarse_w*scale)
    site_mask:    BoolGrid    # upscaled
    window_mask:  BoolGrid    # upscaled
    entrance:     Coord       # 細グリッド上の玄関 (補正済み)
    fine_h:       int
    fine_w:       int
    scale:        int
    stats:        Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 5: 部屋配置
# ─────────────────────────────────────────────────────────────
class RoomInfo(TypedDict):
    room_id:   int
    room_type: int
    room_name: str
    room_color: str
    cells:     List[Coord]
    area_m2:   float
    seed:      Coord
    zone:      int

class Phase5Input(TypedDict):
    zone_grid:     IntGrid
    site_mask:     BoolGrid
    window_mask:   BoolGrid
    south_map:     FloatGrid   # upscaled south score
    dist_map:      FloatGrid   # upscaled dist score
    entrance:      Coord
    fine_h:        int
    fine_w:        int
    room_program:  List[Tuple]   # [(RoomType, min_cells, max_cells, Zone), ...]
    cell_size_m:   float
    aspect_ratio_limit: float

class Phase5Output(TypedDict):
    room_grid:       IntGrid    # (H, W) int8 — room_type ID
    room_id_grid:    IntGrid    # (H, W) int16 — unique room instance ID
    placed_rooms:    List[RoomInfo]
    zone_grid:       IntGrid    # passthrough
    site_mask:       BoolGrid
    window_mask:     BoolGrid
    entrance:        Coord
    fine_h:          int
    fine_w:          int
    cell_size_m:     float
    stats:           Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 6: 廊下生成
# ─────────────────────────────────────────────────────────────
class Phase6Input(TypedDict):
    room_grid:     IntGrid
    room_id_grid:  IntGrid
    placed_rooms:  List[RoomInfo]
    zone_grid:     IntGrid
    site_mask:     BoolGrid
    entrance:      Coord
    fine_h:        int
    fine_w:        int
    cell_size_m:   float

class Phase6Output(TypedDict):
    room_grid:       IntGrid    # corridors added
    room_id_grid:    IntGrid
    placed_rooms:    List[RoomInfo]
    corridor_cells:  List[Coord]
    zone_grid:       IntGrid
    site_mask:       BoolGrid
    entrance:        Coord
    fine_h:          int
    fine_w:          int
    cell_size_m:     float
    stats:           Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 7: 制約評価
# ─────────────────────────────────────────────────────────────
class ScoreSet(TypedDict):
    south_score:      float   # 採光スコア
    window_coverage:  float   # 窓カバレッジ
    circulation_eff:  float   # 動線効率
    regulation:       float   # 法規適合
    space_eff:        float   # 空間効率
    total:            float

class Phase7Input(TypedDict):
    room_grid:     IntGrid
    site_mask:     BoolGrid
    window_mask:   BoolGrid
    south_map:     FloatGrid
    coverage_limit: float
    residential_types: List[int]
    fine_h:        int
    fine_w:        int

class Phase7Output(TypedDict):
    scores:       ScoreSet
    room_grid:    IntGrid    # passthrough
    site_mask:    BoolGrid
    window_mask:  BoolGrid
    fine_h:       int
    fine_w:       int
    stats:        Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 8: GA 最適化
# ─────────────────────────────────────────────────────────────
class GAHistory(TypedDict):
    gen:  int
    best: float
    avg:  float

class Phase8Input(TypedDict):
    zone_grid:     IntGrid
    site_mask:     BoolGrid
    window_mask:   BoolGrid
    south_map:     FloatGrid
    dist_map:      FloatGrid
    entrance:      Coord
    fine_h:        int
    fine_w:        int
    room_program:  List[Tuple]
    cell_size_m:   float
    generations:   int
    pop_size:      int
    elite_ratio:   float

class Phase8Output(TypedDict):
    best_room_grid:    IntGrid
    best_room_id_grid: IntGrid
    best_placed_rooms: List[RoomInfo]
    best_scores:       ScoreSet
    ga_history:        List[GAHistory]
    final_best:        float
    zone_grid:         IntGrid
    site_mask:         BoolGrid
    window_mask:       BoolGrid
    entrance:          Coord
    fine_h:            int
    fine_w:            int
    cell_size_m:       float
    stats:             Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 9: 局所修復
# ─────────────────────────────────────────────────────────────
class RepairRecord(TypedDict):
    cell:    Coord
    old_val: int
    new_val: int
    reason:  str

class Phase9Input(TypedDict):
    room_grid:     IntGrid
    room_id_grid:  IntGrid
    placed_rooms:  List[RoomInfo]
    zone_grid:     IntGrid
    site_mask:     BoolGrid
    window_mask:   BoolGrid
    entrance:      Coord
    fine_h:        int
    fine_w:        int
    cell_size_m:   float
    before_scores: ScoreSet
    isolation_threshold: int

class Phase9Output(TypedDict):
    room_grid:     IntGrid
    room_id_grid:  IntGrid
    placed_rooms:  List[RoomInfo]
    repairs:       List[RepairRecord]
    before_scores: ScoreSet
    after_scores:  ScoreSet
    zone_grid:     IntGrid
    site_mask:     BoolGrid
    entrance:      Coord
    fine_h:        int
    fine_w:        int
    cell_size_m:   float
    stats:         Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# Phase 10: 最終フロアプラン
# ─────────────────────────────────────────────────────────────
class FinalRoom(TypedDict):
    id:       int
    type:     int
    name:     str
    area_m2:  float
    cells:    int
    cy:       float   # 重心 row
    cx:       float   # 重心 col
    color:    str

class Phase10Input(TypedDict):
    room_grid:    IntGrid
    room_id_grid: IntGrid
    placed_rooms: List[RoomInfo]
    zone_grid:    IntGrid
    site_mask:    BoolGrid
    entrance:     Coord
    fine_h:       int
    fine_w:       int
    cell_size_m:  float
    final_scores: ScoreSet

class Phase10Output(TypedDict):
    room_grid:    IntGrid
    room_id_grid: IntGrid
    zone_grid:    IntGrid
    site_mask:    BoolGrid
    room_list:    List[FinalRoom]
    entrance:     Coord
    fine_h:       int
    fine_w:       int
    cell_size_m:  float
    final_scores: ScoreSet
    final_total:  float
    stats:        Dict[str, Any]


# ─────────────────────────────────────────────────────────────
# パイプライン全体の結果
# ─────────────────────────────────────────────────────────────
class PipelineResult(TypedDict):
    shape:        str
    phase_outputs: List[Dict[str, Any]]   # 各フェーズの出力 (JSON serializable)
    final_output:  Phase10Output

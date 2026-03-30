"""
config.py — 全フェーズで共有する定数・デフォルト設定
"""
from enum import IntEnum

# ── グリッド設定 ────────────────────────────────────────────
COARSE_H = 6          # 粗グリッド 行数
COARSE_W = 6          # 粗グリッド 列数
SCALE    = 4          # アップスケール倍率
CELL_SIZE_M = 0.91    # 1セルの実寸 [m]

# ── ゾーン ID ────────────────────────────────────────────────
class Zone(IntEnum):
    UNSET      = 0
    PUBLIC     = 1   # パブリック (LDK + 水回り 80%)
    PRIVATE    = 2   # プライベート (寝室 + 水回り 20%)
    TRANSITION = 4   # 動線 (廊下)
    EXTERIOR   = 9   # 敷地外

ZONE_NAME = {
    Zone.UNSET:      "未割当",
    Zone.PUBLIC:     "パブリック",
    Zone.PRIVATE:    "プライベート",
    Zone.TRANSITION: "動線",
    Zone.EXTERIOR:   "敷地外",
}

ZONE_COLOR = {
    Zone.UNSET:      "#21262d",
    Zone.PUBLIC:     "#4fc3f7",
    Zone.PRIVATE:    "#81c784",
    Zone.TRANSITION: "#ce93d8",
    Zone.EXTERIOR:   "#222222",
}

# 各ゾーンの面積比率 (min, max)
ZONE_AREA_RATIO = {
    Zone.PUBLIC:     (0.28, 0.52),
    Zone.PRIVATE:    (0.35, 0.62),
    Zone.TRANSITION: (0.05, 0.18),
}

# 採光方位スコア優先方向
ZONE_PREFERRED_DIRS = {
    Zone.PUBLIC:     ["south", "west"],
    Zone.PRIVATE:    ["south", "east"],
    Zone.TRANSITION: ["all"],
}

# 窓スコア重み
ZONE_WINDOW_WEIGHT = {
    Zone.PUBLIC:     1.5,
    Zone.PRIVATE:    1.3,
    Zone.TRANSITION: 0.5,
}

# ゾーン割当スコア重み: 方位・玄関・窓・隣接
ZONE_SCORE_WEIGHTS = dict(south=0.25, dist=0.25, window=0.35, adj=0.15)

# ── 部屋タイプ ────────────────────────────────────────────────
class RoomType(IntEnum):
    UNASSIGNED = 0
    ENTRANCE   = 1   # 玄関
    LIVING     = 2   # LDK
    DINING     = 3   # ダイニング
    KITCHEN    = 4   # キッチン
    BEDROOM    = 5   # 寝室
    STUDY      = 6   # 書斎
    BATH       = 7   # 浴室
    TOILET     = 8   # トイレ
    CORRIDOR   = 9   # 廊下

ROOM_NAME = {
    RoomType.UNASSIGNED: "",
    RoomType.ENTRANCE:   "玄関",
    RoomType.LIVING:     "LDK",
    RoomType.DINING:     "ダイニング",
    RoomType.KITCHEN:    "キッチン",
    RoomType.BEDROOM:    "寝室",
    RoomType.STUDY:      "書斎",
    RoomType.BATH:       "浴室",
    RoomType.TOILET:     "トイレ",
    RoomType.CORRIDOR:   "廊下",
}

ROOM_COLOR = {
    RoomType.UNASSIGNED: "transparent",
    RoomType.ENTRANCE:   "#FFD700",
    RoomType.LIVING:     "#4CAF50",
    RoomType.DINING:     "#81C784",
    RoomType.KITCHEN:    "#FF7043",
    RoomType.BEDROOM:    "#42A5F5",
    RoomType.STUDY:      "#90CAF9",
    RoomType.BATH:       "#AB47BC",
    RoomType.TOILET:     "#CE93D8",
    RoomType.CORRIDOR:   "#A1887F",
}

# ── 部屋プログラム: (RoomType, min_cells, max_cells, zone) ────
DEFAULT_ROOM_PROGRAM = [
    (RoomType.LIVING,   12, 20, Zone.PUBLIC),    # LDK
    (RoomType.BEDROOM,  10, 16, Zone.PRIVATE),   # 寝室1
    (RoomType.BEDROOM,   8, 14, Zone.PRIVATE),   # 寝室2
    (RoomType.KITCHEN,   6, 10, Zone.PUBLIC),    # キッチン
    (RoomType.STUDY,     5,  9, Zone.PRIVATE),   # 書斎
    (RoomType.BATH,      4,  8, Zone.PRIVATE),   # 浴室
    (RoomType.ENTRANCE,  3,  6, Zone.PUBLIC),    # 玄関
    (RoomType.TOILET,    2,  4, Zone.PRIVATE),   # トイレ
]

# アスペクト比上限 (1:4)
ASPECT_RATIO_LIMIT = 4.0

# ── GA 設定 ──────────────────────────────────────────────────
GA_GENERATIONS = 25
GA_POP_SIZE    = 6
GA_ELITE_RATIO = 0.5

# ── 制約評価 ─────────────────────────────────────────────────
COVERAGE_LIMIT = 0.85   # 建蔽率上限
RESIDENTIAL_TYPES = [RoomType.LIVING, RoomType.BEDROOM, RoomType.STUDY]

# ── 修復設定 ─────────────────────────────────────────────────
ISOLATION_THRESHOLD = 2  # 孤立セル数がこれ以下なら修復

# ── 敷地形状プリセット ────────────────────────────────────────
SITE_SHAPES = {
    "rectangle": [
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
    ],
    "L字": [
        [1,1,1,0,0,0],
        [1,1,1,0,0,0],
        [1,1,1,0,0,0],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
    ],
    "凸字": [
        [0,0,1,1,0,0],
        [0,1,1,1,0,0],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
    ],
    "凹字": [
        [1,0,0,0,1,1],
        [1,0,0,0,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
    ],
    "□字": [
        [1,1,1,1,1,1],
        [1,0,0,0,1,1],
        [1,0,0,0,1,1],
        [1,0,0,0,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
    ],
}

# デフォルト玄関座標 (row, col) ─ 各形状の粗グリッド上
DEFAULT_ENTRANCE = {
    "rectangle": (5, 3),
    "L字":       (5, 1),
    "凸字":      (5, 3),
    "凹字":      (5, 3),
    "□字":      (5, 3),
}

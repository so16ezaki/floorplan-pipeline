"""
config.py — 全フェーズで共有する定数・デフォルト設定
"""
from enum import IntEnum

# ── グリッド設定 ────────────────────────────────────────────
# Fine grid = COARSE × SCALE。CELL_SIZE_M はその 1 cell の実寸。
#
# 日本の建築グリッド (910mm モジュール = 3尺):
#   1 cell (0.91m square) = 0.83㎡ = 半畳 (中京間)
#   2 cells (並び)          = 1畳 (0.91 × 1.82m = 1.66㎡)
#   4 cells (2×2)           = 2畳
#
# 日本一戸建て 総 2 階 1F 床面積 = 50-60㎡ (docs/japanese_house_stats.md §A-1)
# 基準プリセット: 4×4 粗 × 2 = 8×8 fine × 0.91m = 7.28×7.28m ≒ 53㎡
# (= 総 2 階 1 フロア標準)。
# 平屋プリセット (6×6 粗 = 12×12 fine = 119㎡) と大平屋 (8×8 粗 = 212㎡)
# は単層向けの別プリセット。
# COARSE_H/W は形状無指定時の fallback で、実際の寸法は site_mask.shape から引く。
#
# 解像度を上げたい場合は SCALE と CELL_SIZE_M を同期調整:
#   標準:      SCALE=2, CELL_SIZE_M=0.91   → 1cell=半畳
#   高解像度:  SCALE=4, CELL_SIZE_M=0.455  → 1cell=1/4畳
# 部屋プログラムは面積(㎡)ベースで定義しているので自動で追従する。
COARSE_H = 6          # 粗グリッド fallback 行数 (平屋相当)
COARSE_W = 6          # 粗グリッド fallback 列数 (平屋相当)
SCALE    = 2          # アップスケール倍率
CELL_SIZE_M = 0.91    # 1セルの実寸 [m]  （半畳モジュール）
TATAMI_M2   = 1.62    # 中京間 1畳 = 1.62㎡（換算用）

# ── ゾーン ID ────────────────────────────────────────────────
class Zone(IntEnum):
    UNSET    = 0
    PUBLIC   = 1   # パブリック (LDK + 水回り 80%)
    PRIVATE  = 2   # プライベート (寝室 + 水回り 20%)
    EXTERIOR = 9   # 敷地外
    # 旧 TRANSITION (動線) は廃止: 廊下は PUBLIC/PRIVATE 内の未割当セルから生成

ZONE_NAME = {
    Zone.UNSET:    "未割当",
    Zone.PUBLIC:   "パブリック",
    Zone.PRIVATE:  "プライベート",
    Zone.EXTERIOR: "敷地外",
}

ZONE_COLOR = {
    Zone.UNSET:    "#21262d",
    Zone.PUBLIC:   "#4fc3f7",
    Zone.PRIVATE:  "#81c784",
    Zone.EXTERIOR: "#222222",
}
WET_COLOR = "#ffb74d"   # 水回りオーバーレイ表示色

# 各ゾーンの面積比率 (min, max) — PUBLIC + PRIVATE = 1.0
# ※ 部屋 program の max 合計から動的に算出 (compute_zone_ratio() 参照)
# この値は固定上下限としてのみ機能（最終値は program から計算）
ZONE_AREA_RATIO = {
    Zone.PUBLIC:  (0.25, 0.60),
    Zone.PRIVATE: (0.40, 0.75),
}
# ゾーン形状のアスペクト比上限（バウンディングボックス長辺/短辺）
# 1.0 に近いほど正方形。Phase 3 は矩形候補から AR≤上限のものを選ぶ。
ZONE_ASPECT_RATIO_LIMIT = 2.0

# 水回りセル（オーバーレイ）の面積比率 — PUBLIC/PRIVATE 内に重ねる
WET_AREA_RATIO  = (0.10, 0.22)
# 水回りセルの PUBLIC / PRIVATE への配分比 (キッチン配管連続性のため
# PUB 側にも帯を伸ばす)
WET_PUBLIC_RATIO = 0.20

# ── 方位統計バイアス (日本住宅統計ベース) ────────────────────
# 8 方位の配置確率分布 (合計 1.0)。Phase 3 でゾーン/水回りを
# 「統計に従って」配置するためのバイアス係数として使う。
# 出典: floorplan_pipeline/docs/japanese_house_stats.md §D
DIRS_8 = ("north", "northeast", "east", "southeast",
         "south", "southwest", "west", "northwest")

# PUBLIC = LDK 系:「南 60-70%」中心、東南/南西で両翼
ZONE_DIRECTION_STATS = {
    Zone.PUBLIC: {
        "south":     0.55,
        "southeast": 0.15,
        "southwest": 0.10,
        "east":      0.08,
        "west":      0.07,
        "north":     0.02,
        "northwest": 0.02,
        "northeast": 0.01,
    },
    # PRIVATE = 寝室系: 主寝室は東/南東志向、子供部屋は北側も多い
    Zone.PRIVATE: {
        "southeast": 0.22,
        "east":      0.20,
        "south":     0.18,
        "north":     0.12,
        "northeast": 0.08,
        "northwest": 0.08,
        "west":      0.06,
        "southwest": 0.06,
    },
}
# 水回り (キッチン/浴室/トイレ): 北/北西優勢、鬼門 (北東) は低確率で埋込み
WET_DIRECTION_STATS = {
    "north":     0.30,
    "northwest": 0.25,
    "west":      0.15,
    "east":      0.10,
    "south":     0.08,
    "northeast": 0.05,
    "southeast": 0.04,
    "southwest": 0.03,
}

# 水回りブロック配置スコア重み (_build_wet_mask で使用)
# 統計根拠: docs/japanese_house_stats.md D-1「水回りが角に集まる理由」
# - 集約 (コアプラン) + 南面譲渡 + 2 面外壁 (換気採光) + 鬼門回避 の合成
# - 結果として戸建多数派は「北西角」または「北面外壁沿い」に水回りブロック
WET_SCORE_WEIGHTS = dict(
    # 乗算型 site_score: base = (direction + exterior_bonus) × corner_mult
    # こうすると「弱方位の角」は弱く、「強方位の角」はより強く評価される。
    # SiteContext で方位分布が動けば角の選ばれ方も追随する。
    direction   = 1.00,   # 方位バイアス (基礎項)
    exterior    = 0.20,   # 外壁 1 辺接触ボーナス (方位に加算)
    corner_mult_2 = 1.80, # 角 (2 辺接触) セルの site_score 乗数
    corner_mult_1 = 1.30, # 外壁 1 辺接触セルの乗数
    aspect_pen  = 2.0,    # bbox aspect > 1.5 ペナルティ (正方形ブロック優先)
    balance_pos = 1.5,    # PUB/PRI 目標不足セルへの誘導ボーナス
    balance_neg = 2.0,    # PUB/PRI 目標超過セルへのペナルティ
)

# 窓スコア重み
ZONE_WINDOW_WEIGHT = {
    Zone.PUBLIC:  1.5,
    Zone.PRIVATE: 1.3,
}

# ゾーン割当スコア重み: 方位(統計バイアス)・玄関距離・窓
ZONE_SCORE_WEIGHTS = dict(direction=0.40, dist=0.25, window=0.35)

# Phase 3 PUBLIC region-grow 用の重みと制御パラメータ
PUB_GROW_WEIGHTS = dict(
    bias       = 0.20,   # 方位バイアス (Phase 2 の pub_bias 由来)
    dist       = 0.08,   # 玄関からの距離スコア
    window     = 0.10,   # 外壁接触 (採光)
    compact    = 0.25,   # 凝集度 (既存 chosen との隣接数)
    perim      = 0.10,   # 境界露出 (細長抑制)
    block_2x2  = 1.00,   # 2x2 ブロック完成ボーナス (厚み強制)
    peak_pull  = 1.50,   # bias 最大セルへの吸引力 (遠い場合のみ発動)
)
# peak pull を有効化する「玄関〜ピーク距離」下限 (grid 寸法比)
# e.g. PUB_PEAK_PULL_THRESHOLD_RATIO = 0.35 → 6x6 なら 4.2 → 3 セル以上で発動
PUB_PEAK_PULL_THRESHOLD_RATIO = 0.35

# ── 部屋タイプ ────────────────────────────────────────────────
class RoomType(IntEnum):
    UNASSIGNED = 0
    ENTRANCE   = 1   # 玄関
    LIVING     = 2   # LDK
    DINING     = 3   # ダイニング
    KITCHEN    = 4   # キッチン
    BEDROOM    = 5   # 寝室
    BATH       = 7   # 浴室
    TOILET     = 8   # トイレ
    CORRIDOR   = 9   # 廊下
    STORAGE    = 10  # 物置（部屋充填で max を超えた余剰）

ROOM_NAME = {
    RoomType.UNASSIGNED: "",
    RoomType.ENTRANCE:   "玄関",
    RoomType.LIVING:     "LDK",
    RoomType.DINING:     "ダイニング",
    RoomType.KITCHEN:    "キッチン",
    RoomType.BEDROOM:    "寝室",
    RoomType.BATH:       "浴室+脱衣所",
    RoomType.TOILET:     "トイレ",
    RoomType.CORRIDOR:   "廊下",
    RoomType.STORAGE:    "物置",
}

# ── 部屋タイプ別の方位統計バイアス (Phase 5 seed 選定用) ─────
# 出典: floorplan_pipeline/docs/japanese_house_stats.md §D
# 各分布 Σ=1.0、dir_maps との内積で部屋適性スコアを計算。
# LDK 南偏重 / 主寝室 東〜南東 / 水回り 北〜北西 / 玄関 東南など。
ROOM_DIRECTION_STATS = {
    RoomType.LIVING: {
        "south":     0.50, "southeast": 0.20, "southwest": 0.10,
        "east":      0.08, "west":      0.06,
        "north":     0.02, "northeast": 0.02, "northwest": 0.02,
    },
    RoomType.BEDROOM: {   # 主寝室・子供部屋共通 (東/南東朝日 + 北許容)
        "southeast": 0.25, "east":      0.20, "south":     0.18,
        "north":     0.12, "northeast": 0.08, "northwest": 0.08,
        "west":      0.05, "southwest": 0.04,
    },
    RoomType.BATH: {      # 浴室 (北/北西)
        "north":     0.35, "northwest": 0.25, "west":      0.15,
        "east":      0.08, "south":     0.06, "northeast": 0.05,
        "southeast": 0.03, "southwest": 0.03,
    },
    RoomType.TOILET: {    # トイレ (北/北西、鬼門回避)
        "north":     0.30, "northwest": 0.25, "west":      0.15,
        "east":      0.10, "south":     0.08, "northeast": 0.05,
        "southeast": 0.04, "southwest": 0.03,
    },
    RoomType.KITCHEN: {   # 独立 K を将来使う場合の参考値
        "north":     0.30, "northeast": 0.13, "northwest": 0.12,
        "east":      0.15, "west":      0.10, "south":     0.10,
        "southeast": 0.05, "southwest": 0.05,
    },
    RoomType.ENTRANCE: {  # 玄関 (東南 > 南 > 東)
        "southeast": 0.35, "south":     0.30, "east":      0.20,
        "southwest": 0.05, "north":     0.03, "west":      0.03,
        "northeast": 0.02, "northwest": 0.02,
    },
}

ROOM_COLOR = {
    RoomType.UNASSIGNED: "transparent",
    RoomType.ENTRANCE:   "#FFD700",
    RoomType.LIVING:     "#4CAF50",
    RoomType.DINING:     "#81C784",
    RoomType.KITCHEN:    "#FF7043",
    RoomType.BEDROOM:    "#42A5F5",
    RoomType.BATH:       "#AB47BC",
    RoomType.TOILET:     "#CE93D8",
    RoomType.CORRIDOR:   "#A1887F",
    RoomType.STORAGE:    "#78909C",
}

# ── 部屋プログラム: 面積(㎡)ベースで定義 ────────────────────
# 畳換算 (中京間 1.62㎡/畳) を併記。cell は半畳モジュール (0.91m 角) 想定。
# 出典: 建築基準法、フラット35 技術基準、中京間畳基準、国交省住生活基本計画
# max は建売平均を加味した上限値（LDK 20畳、主寝室 10畳等、標準的な上限）
# AR = アスペクト比 (bbox 長辺/短辺)、1.0 = 正方形。日本間の統計慣例から設定。
# (RoomType, min_area_m2, max_area_m2, zone, min_ar, max_ar)
DEFAULT_ROOM_PROGRAM_AREA = [
    (RoomType.LIVING,   26.0, 33.0, Zone.PUBLIC,  1.0, 3.0),   # LDK 東西型許容
    (RoomType.BEDROOM,  13.0, 16.5, Zone.PRIVATE, 1.0, 2.0),   # 主寝室 正方形寄り
    (RoomType.BEDROOM,   7.4,  9.9, Zone.PRIVATE, 1.0, 2.0),   # 子供部屋 正方形寄り
    (RoomType.BATH,      4.9,  7.4, Zone.PRIVATE, 1.0, 2.5),   # 浴室+脱衣所 1坪+脱衣
    (RoomType.ENTRANCE,  3.3,  5.0, Zone.PUBLIC,  1.0, 3.0),   # 玄関+ホール 廊下型許容
    (RoomType.TOILET,    1.6, 1.65, Zone.PRIVATE, 1.0, 2.5),   # トイレ 0.5坪 (1x2)
]


def _area_to_cells(program_area, cell_size_m):
    """面積(㎡)ベースの部屋プログラムを cells 単位に変換する。
    解像度（cell_size_m）変更時に自動で追従する。
    出力形式: (rtype, min_cells, max_cells, zone, min_ar, max_ar)"""
    cell_area = cell_size_m ** 2
    out = []
    for entry in program_area:
        if len(entry) >= 6:
            rtype, mn_m2, mx_m2, zone, mn_ar, mx_ar = entry[:6]
        else:
            # 後方互換 (AR 省略時は従来デフォルト ASPECT_RATIO_LIMIT)
            rtype, mn_m2, mx_m2, zone = entry[:4]
            mn_ar, mx_ar = 1.0, ASPECT_RATIO_LIMIT
        mn = max(1, round(mn_m2 / cell_area))
        mx = max(mn, round(mx_m2 / cell_area))
        out.append((rtype, mn, mx, zone, float(mn_ar), float(mx_ar)))
    return out


DEFAULT_ROOM_PROGRAM = _area_to_cells(DEFAULT_ROOM_PROGRAM_AREA, CELL_SIZE_M)


def compute_pub_target_cells(valid_cells, cell_size_m=None, program_area=None):
    """
    動的ゾーン広さ設定: 部屋プログラムの PUB max 合計から
    PUB ゾーンの目標セル数を計算する。

    - PUB max = LDK + 玄関 の max 合計 (㎡)
    - それを cell_size_m^2 で割ってセル数に変換
    - ZONE_AREA_RATIO[PUBLIC] 範囲にクランプ

    valid_cells と cell_size_m は同一スケール（粗グリッドなら粗、
    細グリッドなら細）を渡すこと。
    """
    prog = program_area or DEFAULT_ROOM_PROGRAM_AREA
    if cell_size_m is None:
        cell_size_m = CELL_SIZE_M
    pub_max_m2 = sum(p[2] for p in prog if int(p[3]) == int(Zone.PUBLIC))
    cell_area = cell_size_m ** 2

    lo_ratio, hi_ratio = ZONE_AREA_RATIO[Zone.PUBLIC]
    raw_cells = round(pub_max_m2 / cell_area)
    lo_cells  = round(valid_cells * lo_ratio)
    hi_cells  = round(valid_cells * hi_ratio)
    return max(lo_cells, min(hi_cells, raw_cells))

def compute_pri_floor_cells(cell_size_m=None, program_area=None):
    """
    PRIVATE ゾーンの絶対最小必要セル数を算出。
    = 水回り (BATH + TOILET) min + 主寝室 1 件 min

    根拠 (統計):
      住戸として成立する最小単位 = 1LDK + バスルーム。寝室が一つも入らない
      プランは居住空間として不成立なので、Phase 3 はこの floor 値を下回らない
      よう PUB 目標を圧縮する。子供部屋は極小敷地では諦めてよい (実統計でも
      50㎡ 級は 1LDK 相当)。

    戻り値の単位は "セル数" (cell_size_m^2 ベース)。
    """
    prog = program_area or DEFAULT_ROOM_PROGRAM_AREA
    if cell_size_m is None:
        cell_size_m = CELL_SIZE_M
    cell_area = cell_size_m ** 2
    wet_types = {int(RoomType.BATH), int(RoomType.TOILET)}
    wet_min_m2 = sum(p[1] for p in prog if int(p[0]) in wet_types)
    # PRI 所属の寝室群のうち最大 min (= 主寝室) を 1 件分確保
    bedroom_mins = [p[1] for p in prog
                    if int(p[3]) == int(Zone.PRIVATE)
                    and int(p[0]) == int(RoomType.BEDROOM)]
    primary_bedroom_min_m2 = max(bedroom_mins) if bedroom_mins else 0.0
    floor_m2 = wet_min_m2 + primary_bedroom_min_m2
    # ceil + 1 セル余裕: thicken/enforce で PRI が 1 セル縮小しても持ちこたえる
    import math
    return max(1, math.ceil(floor_m2 / cell_area) + 1)


def compute_wet_target_cells(valid_cells, cell_size_m=None, program_area=None):
    """
    水回り (BATH + TOILET) の目標セル数を部屋プログラムの min 合計から算出。

    - wet min = BATH + TOILET の min_area 合計 (㎡)
    - cell_size_m^2 で割ってセル数化
    - WET_AREA_RATIO 範囲でクランプ (下限/上限保証)
    """
    prog = program_area or DEFAULT_ROOM_PROGRAM_AREA
    if cell_size_m is None:
        cell_size_m = CELL_SIZE_M
    wet_types = {int(RoomType.BATH), int(RoomType.TOILET)}
    # min を使って「水回り部屋が最小サイズで収まる必要領域」を目標とする。
    # コアーズグリッドでは raw が 1-2 セルに収まるケースが多いため、
    # WET_AREA_RATIO の中央値を下限として周辺動線を確保する。
    wet_min_m2 = sum(p[1] for p in prog if int(p[0]) in wet_types)
    cell_area = cell_size_m ** 2
    raw_cells = max(2, round(wet_min_m2 / cell_area))
    lo_ratio, hi_ratio = WET_AREA_RATIO
    mid_ratio = (lo_ratio + hi_ratio) / 2
    lo_cells = max(2, round(valid_cells * mid_ratio))
    hi_cells = max(lo_cells, round(valid_cells * hi_ratio))
    return max(lo_cells, min(hi_cells, raw_cells))


# 自動増設の上限
# PUB: LDK (D/K 含む) + 玄関 の 2 種のみで独立部屋増設なし
# PRI: 寝室は最大 3 部屋（base 2 + extra 1）まで。現実的な 3LDK 相当。
MAX_EXTRA_PUB_ROOMS = 0
MAX_EXTRA_PRI_ROOMS = 8  # 大敷地で PRI ゾーンが大きい時に寝室を必要数増設
# 自動増設で max 合計が site の何倍まで達するかの係数（安全マージン）
PROGRAM_OVERFLOW_RATIO = 1.0

# アスペクト比上限 (1:4)
ASPECT_RATIO_LIMIT = 4.0

# ── GA 設定 ──────────────────────────────────────────────────
GA_GENERATIONS = 25
GA_POP_SIZE    = 6
GA_ELITE_RATIO = 0.5

# Phase 3 の 3 種マスク (PUBLIC / PRIVATE / 水回り) を Phase 8 の
# 適応度でソフト制約として扱うときの種別ごと重み。
# fitness = Phase7 total − Σ w_k × (マスク外に配置されたセル率)
GA_MASK_WEIGHTS = {"pub": 1.0, "pri": 1.0, "wet": 1.0}

# 非矩形ペナルティ: 各部屋の rectangularity = cells / bbox_area を
# 基準に、矩形から乖離するほどペナルティ。fitness に減算。
# 廊下・玄関・トイレ (1 坪以下の小部屋) は除外。
GA_RECT_PENALTY_WEIGHT = 2.5

# ── 制約評価 ─────────────────────────────────────────────────
COVERAGE_LIMIT = 0.85   # 建蔽率上限
RESIDENTIAL_TYPES = [RoomType.LIVING, RoomType.BEDROOM]

# ── 修復設定 ─────────────────────────────────────────────────
ISOLATION_THRESHOLD = 2  # 孤立セル数がこれ以下なら修復

# ── 敷地形状プリセット ────────────────────────────────────────
# 1 粗セル = CELL_SIZE_M × SCALE = 0.91 × 2 = 1.82m
# 面積 = 粗セル数 × 1.82² ≒ 3.31㎡/セル
#
# 基準面積は「総 2 階 1F 床面積 = 50-60㎡」(日本住宅統計 §A-1)。
# 4×4 粗 = 8×8 fine × 0.91² ≒ 53㎡ を標準とする。
# 平屋 (単層) と大平屋は別プリセットで明示。
SITE_SHAPES = {
    # 標準 4×4 = 7.28×7.28m ≒ 53㎡ (総 2 階 1F 標準)
    "rectangle": [
        [1,1,1,1],
        [1,1,1,1],
        [1,1,1,1],
        [1,1,1,1],
    ],
    # L字 4×4 (右上欠き) ≒ 40㎡
    "L字": [
        [1,1,0,0],
        [1,1,0,0],
        [1,1,1,1],
        [1,1,1,1],
    ],
    # 凸字 5×4 (上中央凸) ≒ 66㎡
    "凸字": [
        [0,1,1,0],
        [0,1,1,0],
        [1,1,1,1],
        [1,1,1,1],
        [1,1,1,1],
    ],
    # 凹字 4×4 (上中央凹) ≒ 40㎡
    "凹字": [
        [1,0,0,1],
        [1,0,0,1],
        [1,1,1,1],
        [1,1,1,1],
    ],
    # □字 5×5 (中庭型) ≒ 53㎡
    "□字": [
        [1,1,1,1,1],
        [1,0,0,0,1],
        [1,0,0,0,1],
        [1,0,0,0,1],
        [1,1,1,1,1],
    ],
    # 極小敷地 3×3 ≒ 5.46×5.46m ≒ 30㎡ (狭小住宅)
    "小": [
        [1,1,1],
        [1,1,1],
        [1,1,1],
    ],
    # 細長 (間口狭・奥行広) 3×5 ≒ 5.46×9.10m ≒ 50㎡ (旗竿地・町家)
    "細長": [
        [1,1,1,1,1],
        [1,1,1,1,1],
        [1,1,1,1,1],
    ],
    # 平屋 6×6 = 10.92×10.92m ≒ 119㎡ (単層標準、旧 rectangle 相当)
    "平屋": [
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1,1,1,1],
    ],
    # 大平屋 8×8 ≒ 14.56×14.56m ≒ 212㎡ (大型単層、旧 大 相当)
    "大平屋": [
        [1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1],
    ],
}

# 玄関方位 → 各形状における (row, col) — 粗グリッド 外壁中央セル
# Phase 1 で entrance_side パラメータから引いて使う
ENTRANCE_BY_SIDE = {
    "rectangle": {"south": (3, 2), "north": (0, 2), "east": (2, 3), "west": (2, 0)},
    "L字":       {"south": (3, 1), "north": (0, 1), "east": (3, 3), "west": (2, 0)},
    "凸字":      {"south": (4, 2), "north": (0, 2), "east": (3, 3), "west": (3, 0)},
    "凹字":      {"south": (3, 2), "north": (2, 2), "east": (2, 3), "west": (2, 0)},
    "□字":      {"south": (4, 2), "north": (0, 2), "east": (2, 4), "west": (2, 0)},
    "小":        {"south": (2, 1), "north": (0, 1), "east": (1, 2), "west": (1, 0)},
    "細長":      {"south": (2, 2), "north": (0, 2), "east": (1, 4), "west": (1, 0)},
    "平屋":      {"south": (5, 3), "north": (0, 3), "east": (3, 5), "west": (3, 0)},
    "大平屋":    {"south": (7, 4), "north": (0, 4), "east": (4, 7), "west": (4, 0)},
}
# 後方互換: 単純な (row, col) ルックアップ（南固定）
DEFAULT_ENTRANCE = {sh: sides["south"] for sh, sides in ENTRANCE_BY_SIDE.items()}
DEFAULT_ENTRANCE_SIDE = "south"

# ── Phase 11 廊下動線: 類型と制約 ──────────────────────────
# 出典: docs/japanese_house_stats.md §F-2。推定採用率(公式統計なし)。
#
# 類型:
#   A_less   — 廊下レス型 (廊下セル 0、全室直接連鎖)
#   B_hall   — ホール型 (玄関ハブ 1–3 セル、線状連続なし)
#   C_center — 中廊下型 (中央軸沿い)
#   D_side   — 片廊下型 (片側ライン)
#   E_mixed  — 混合型 (制約なし)
CORRIDOR_TYPOLOGY_WEIGHTS = {
    "A_less":   0.15,
    "B_hall":   0.20,
    "C_center": 0.40,
    "D_side":   0.15,
    "E_mixed":  0.10,
}
# softmax 温度。0 で決定論的 gain 最大、大きいほど多様性。
# 1.0 = ベース重み (docs §F-2 統計推定) がそのまま確率に反映される設定。
# 0.5 未満だと最大重みが支配的になり単一類型に偏るため、デフォルトの
# ランダム実行で統計的に自然な分布を出すため 1.0 を採用。
CORRIDOR_SOFTMAX_T = 1.0
# 廊下総セル数の上限 (有効敷地セル数比)。docs/japanese_house_stats.md F-1。
CORRIDOR_MAX_RATIO = 0.10
# ホール型ハブセル数上限 (1–3 畳 = 2–6 セル)。B_hall 用。
CORRIDOR_HUB_MAX_CELLS = 6
# gain 関数の重み
CORRIDOR_GAIN_WEIGHTS = {
    "conn":  5.0,   # 新規接続室数
    "hub":   2.0,   # |N(c)|-2 の二次加点
    "zone":  1.5,   # PUB/PRI/WET 境界整合
    "shape": 1.0,   # 形状劣化 (矩形度+AR)
}
# 類型フォールバックチェーン: 制約下で接続不可時の切替順
CORRIDOR_FALLBACK_CHAIN = {
    "A_less":   ["A_less", "B_hall", "E_mixed"],
    "B_hall":   ["B_hall", "E_mixed"],
    "C_center": ["C_center", "E_mixed"],
    "D_side":   ["D_side", "E_mixed"],
    "E_mixed":  ["E_mixed"],
}
# 類型ごとの廊下セル数上限 (有効敷地セル数比)。
# A_less は厳格 0、B_hall はホールセル上限で別途律速、E_mixed は
# 「制約なし・最終手段」モードなので高めに割り当てる。
CORRIDOR_BUDGET_BY_TYPOLOGY = {
    "A_less":   0.00,
    "B_hall":   0.10,   # ただし CORRIDOR_HUB_MAX_CELLS で更に頭打ち
    "C_center": 0.10,
    "D_side":   0.10,
    "E_mixed":  0.20,   # 制約緩和: 最後の砦
}
# 最終救済 BFS 用の絶対上限 (site 比)。typology を一切無視して
# 未接続室を繋ぐフェーズで使う。
CORRIDOR_REPAIR_BUDGET_RATIO = 0.25

# ── NG パターン制約 (docs/japanese_house_stats.md §F-4) ─────
# HARD: 実在しないパターン → 生成器が reject / repair
# SOFT: 存在はするが推奨されない → gain/score にペナルティ
#
# NG-22: トイレは外壁に 1 辺以上接触している必要がある
TOILET_REQUIRES_EXTERIOR_CONTACT = True
# SOFT ペナルティ重み (Phase 11 evaluation で減点)
NG_SOFT_WEIGHTS = {
    "adjacent_bedroom_wet":    1.0,   # SOFT-2: 寝室→水回り直結 (廊下バッファなし)
    "ldk_toilet_direct":       1.5,   # SOFT-4: リビング直結トイレ
    "long_corridor":           0.5,   # SOFT-6: 真っ直ぐ長廊下 (per cell over 3)
    "bedroom_toilet_dist":     0.2,   # SOFT-7: 寝室↔トイレ Manhattan > 11 cells
    "kitchen_bath_dist":       0.3,   # SOFT-8: 水回り↔LDK 分離 (Manhattan > 7 cells)
    "bedroom_wet_kitchen_adj": 0.8,   # SOFT-13/14/15: 寝室 4-隣接 {トイレ/浴室/キッチン}
}

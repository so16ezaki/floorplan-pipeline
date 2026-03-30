# フェーズインターフェイス仕様書

フロアプランパイプラインの各フェーズが遵守すべき入出力インターフェイスを定義する。  
フェーズを差し替える場合はこのドキュメントに従ってください。

---

## 概要

```
敷地形状
   │
   ▼
[Phase 1] 敷地→グリッド変換
   │  site_mask, entrance, coarse_h/w, cell_size_m
   ▼
[Phase 2] 事前計算マップ
   │  south_map, dist_map, ext_map, window_mask
   ▼
[Phase 3] ゾーニング（粗グリッド）
   │  zone_grid (6×6)
   ▼
[Phase 4] アップスケール
   │  zone_grid (24×24), site_mask, window_mask, entrance (補正済み)
   │  + south_map / dist_map もアップスケール (pipeline.py で処理)
   ▼
[Phase 5] 部屋配置
   │  room_grid, room_id_grid, placed_rooms
   ▼
[Phase 6] 廊下生成
   │  room_grid (廊下追加), corridor_cells
   ▼
[Phase 7] 制約評価
   │  scores: {south_score, window_coverage, circulation_eff, regulation, space_eff, total}
   ▼
[Phase 8] GA 最適化
   │  best_room_grid, best_scores, ga_history
   ▼
[Phase 9] 局所修復
   │  room_grid (修復済み), repairs, after_scores
   ▼
[Phase 10] 最終フロアプラン
      room_list, final_scores, final_total
```

---

## Phase 1 — 敷地→グリッド変換

### 入力 `Phase1Input`

| キー | 型 | 説明 |
|------|-----|------|
| `shape` | `str` | 敷地形状パターン名。`"rectangle"` \| `"L字"` \| `"凸字"` \| `"凹字"` \| `"□字"` |
| `coarse_h` | `int` | 粗グリッド行数（デフォルト 6） |
| `coarse_w` | `int` | 粗グリッド列数（デフォルト 6） |
| `cell_size_m` | `float` | 1セルの実寸 [m]（デフォルト 0.91） |
| `entrance` | `(int, int)` | 玄関セル座標 `(row, col)` |

### 出力 `Phase1Output`

| キー | 型 | 説明 |
|------|-----|------|
| `site_mask` | `ndarray(H,W) bool` | 有効セルTrue、敷地外False |
| `entrance` | `(int, int)` | passthrough |
| `coarse_h` | `int` | passthrough |
| `coarse_w` | `int` | passthrough |
| `cell_size_m` | `float` | passthrough |
| `stats` | `dict` | 有効セル数、実敷地面積など |

### 差し替えガイド

```python
class MyPhase01(BasePhase):
    phase_num = 1
    name = "カスタム敷地変換"

    def execute(self, inputs: dict) -> dict:
        # GeoJSON / DXF などから site_mask を生成する独自実装
        site_mask = load_from_geojson(inputs["geojson_path"])
        return dict(
            site_mask=site_mask,
            entrance=inputs["entrance"],
            coarse_h=site_mask.shape[0],
            coarse_w=site_mask.shape[1],
            cell_size_m=inputs["cell_size_m"],
            stats={...},
        )
```

---

## Phase 2 — 事前計算マップ

### 入力 `Phase2Input`

| キー | 型 | 説明 |
|------|-----|------|
| `site_mask` | `ndarray bool` | Phase1 出力 |
| `entrance` | `(int, int)` | 玄関座標 |
| `cell_size_m` | `float` | |
| `coarse_h`, `coarse_w` | `int` | |

### 出力 `Phase2Output`

| キー | 型 | 説明 |
|------|-----|------|
| `south_map` | `ndarray(H,W) float32` | 南方位スコア [0-1] 上=強 |
| `dist_map` | `ndarray(H,W) float32` | 玄関BFS距離スコア [0-1] 近=高 |
| `ext_map` | `ndarray(H,W) float32` | 外壁接触スコア [0-1] |
| `window_mask` | `ndarray(H,W) bool` | 窓アクセス可能セル |
| `site_mask` | `ndarray bool` | passthrough |
| `entrance`, `coarse_h`, `coarse_w` | | passthrough |

### 差し替えガイド

複数フロアや方位を変更する場合:

```python
class Phase02WithOrientation(BasePhase):
    phase_num = 2
    def execute(self, inputs):
        # north=0° として南スコアを計算する場合
        orientation_deg = inputs.get("orientation_deg", 0)
        south_map = compute_directional_score(
            inputs["site_mask"], direction="south",
            orientation_offset=orientation_deg
        )
        ...
```

---

## Phase 3 — ゾーニング

### 入力 `Phase3Input`

| キー | 型 | 説明 |
|------|-----|------|
| `site_mask` | `ndarray bool` | |
| `south_map` | `ndarray float32` | |
| `dist_map` | `ndarray float32` | |
| `ext_map` | `ndarray float32` | |
| `window_mask` | `ndarray bool` | |
| `entrance` | `(int,int)` | |
| `coarse_h`, `coarse_w` | `int` | |

### 出力 `Phase3Output`

| キー | 型 | 説明 |
|------|-----|------|
| `zone_grid` | `ndarray(H,W) int8` | ゾーンID (1=PUBLIC, 2=PRIVATE, 4=TRANSITION, 9=EXTERIOR) |
| `window_mask` | `ndarray bool` | passthrough |
| `site_mask` | `ndarray bool` | passthrough |
| `entrance` | `(int,int)` | passthrough |
| `coarse_h`, `coarse_w` | `int` | passthrough |

### ゾーンID定義

```python
class Zone(IntEnum):
    UNSET      = 0
    PUBLIC     = 1   # パブリック (LDK + 水回り 80%)
    PRIVATE    = 2   # プライベート (寝室 + 水回り 20%)
    TRANSITION = 4   # 動線 (廊下)
    EXTERIOR   = 9   # 敷地外
```

---

## Phase 4 — アップスケール

### 入力 `Phase4Input`

| キー | 型 | 説明 |
|------|-----|------|
| `zone_grid` | `ndarray(coarse_h, coarse_w) int8` | Phase3 出力 |
| `site_mask` | `ndarray(coarse_h, coarse_w) bool` | |
| `window_mask` | `ndarray(coarse_h, coarse_w) bool` | |
| `entrance` | `(int,int)` | 粗グリッド上の玄関 |
| `scale` | `int` | 拡大倍率（デフォルト 4） |
| `coarse_h`, `coarse_w` | `int` | |

### 出力 `Phase4Output`

| キー | 型 | 説明 |
|------|-----|------|
| `zone_grid` | `ndarray(H*scale, W*scale) int8` | アップスケール済み |
| `site_mask` | `ndarray bool` | アップスケール済み |
| `window_mask` | `ndarray bool` | アップスケール済み |
| `entrance` | `(int,int)` | 細グリッド上・外壁補正済み |
| `fine_h`, `fine_w` | `int` | アップスケール後サイズ |
| `scale` | `int` | passthrough |

> **Note:** `south_map` / `dist_map` のアップスケールは `pipeline.py` で行います。  
> Phase4 は zone_grid のみを担当します。

---

## Phase 5 — 部屋配置

### 入力 `Phase5Input`

| キー | 型 | 説明 |
|------|-----|------|
| `zone_grid` | `ndarray(H,W) int8` | |
| `site_mask` | `ndarray bool` | |
| `window_mask` | `ndarray bool` | |
| `south_map` | `ndarray float32` | アップスケール済み |
| `dist_map` | `ndarray float32` | アップスケール済み |
| `entrance` | `(int,int)` | |
| `fine_h`, `fine_w` | `int` | |
| `room_program` | `list[tuple]` | `[(RoomType, min_cells, max_cells, Zone), ...]` 面積降順で並べる |
| `cell_size_m` | `float` | |
| `aspect_ratio_limit` | `float` | 縦横比上限（デフォルト 4.0） |

### 出力 `Phase5Output`

| キー | 型 | 説明 |
|------|-----|------|
| `room_grid` | `ndarray(H,W) int8` | RoomType IDグリッド |
| `room_id_grid` | `ndarray(H,W) int16` | 部屋インスタンスIDグリッド |
| `placed_rooms` | `list[RoomInfo]` | 配置済み部屋リスト |
| `zone_grid`, `site_mask`, `window_mask` | | passthrough |
| `entrance`, `fine_h`, `fine_w`, `cell_size_m` | | passthrough |

### RoomInfo 型

```python
{
  "room_id":    int,         # ユニークID (1始まり)
  "room_type":  int,         # RoomType enum値
  "room_name":  str,
  "room_color": str,         # "#RRGGBB"
  "cells":      list[tuple], # [(row, col), ...]
  "area_m2":    float,
  "seed":       tuple,       # シードセル座標
  "zone":       int,         # Zone enum値
}
```

---

## Phase 6 — 廊下生成

### 入力 `Phase6Input`

| キー | 型 | 説明 |
|------|-----|------|
| `room_grid` | `ndarray int8` | Phase5 出力 |
| `room_id_grid` | `ndarray int16` | |
| `placed_rooms` | `list[RoomInfo]` | |
| `zone_grid` | `ndarray int8` | TRANSITIONゾーン参照用 |
| `site_mask` | `ndarray bool` | |
| `entrance` | `(int,int)` | |
| `fine_h`, `fine_w` | `int` | |
| `cell_size_m` | `float` | |

### 出力 `Phase6Output`

| キー | 型 | 説明 |
|------|-----|------|
| `room_grid` | `ndarray int8` | 廊下セルが追加されたグリッド |
| `room_id_grid` | `ndarray int16` | |
| `placed_rooms` | `list` | passthrough |
| `corridor_cells` | `list[(int,int)]` | 追加された廊下セル座標リスト |
| その他 | | passthrough |

---

## Phase 7 — 制約評価

### 入力 `Phase7Input`

| キー | 型 | 説明 |
|------|-----|------|
| `room_grid` | `ndarray int8` | |
| `site_mask` | `ndarray bool` | |
| `window_mask` | `ndarray bool` | |
| `south_map` | `ndarray float32` | |
| `coverage_limit` | `float` | 建蔽率上限（デフォルト 0.85） |
| `residential_types` | `list[int]` | 採光評価対象の RoomType リスト |
| `fine_h`, `fine_w` | `int` | |

### 出力 `Phase7Output`

| キー | 型 | 説明 |
|------|-----|------|
| `scores` | `ScoreSet` | 5指標 + total |
| `room_grid`, `site_mask`, `window_mask` | | passthrough |

### ScoreSet

```python
{
  "south_score":     float,  # 採光スコア      [0-1]
  "window_coverage": float,  # 窓カバレッジ    [0-1]
  "circulation_eff": float,  # 動線効率        [0-1]
  "regulation":      float,  # 法規適合 (1.0/0.0)
  "space_eff":       float,  # 空間効率        [0-1]
  "total":           float,  # 5指標の平均
}
```

---

## Phase 8 — GA 最適化

### 入力 `Phase8Input`

Phase4〜7 の主要出力に加えて:

| キー | 型 | 説明 |
|------|-----|------|
| `generations` | `int` | 最大世代数（デフォルト 25） |
| `pop_size` | `int` | 集団サイズ（デフォルト 6） |
| `elite_ratio` | `float` | エリート割合（デフォルト 0.5） |

### 出力 `Phase8Output`

| キー | 型 | 説明 |
|------|-----|------|
| `best_room_grid` | `ndarray int8` | 最良個体のグリッド |
| `best_room_id_grid` | `ndarray int16` | |
| `best_placed_rooms` | `list[RoomInfo]` | |
| `best_scores` | `ScoreSet` | |
| `ga_history` | `list[GAHistory]` | `{gen, best, avg}` のリスト |
| `final_best` | `float` | 最終世代の最良スコア |

---

## Phase 9 — 局所修復

### 入力 `Phase9Input`

Phase8 の出力をそのまま受け取る（キー名は `best_*` プレフィックス付き）。

| キー | 型 | 説明 |
|------|-----|------|
| `best_room_grid` | `ndarray int8` | |
| `best_scores` | `ScoreSet` | 修復前スコア |
| `isolation_threshold` | `int` | 孤立セル数しきい値（デフォルト 2） |

### 出力 `Phase9Output`

| キー | 型 | 説明 |
|------|-----|------|
| `room_grid` | `ndarray int8` | 修復済みグリッド |
| `repairs` | `list[RepairRecord]` | `{cell, old_val, new_val, reason}` |
| `before_scores` | `ScoreSet` | |
| `after_scores` | `ScoreSet` | |

---

## Phase 10 — 最終フロアプラン

### 入力

Phase9 の出力 + `final_scores` (= `after_scores`)。

### 出力 `Phase10Output`

| キー | 型 | 説明 |
|------|-----|------|
| `room_grid` | `ndarray int8` | |
| `room_list` | `list[FinalRoom]` | 部屋ごとの面積・重心情報 |
| `final_scores` | `ScoreSet` | |
| `final_total` | `float` | |

### FinalRoom

```python
{
  "id":      int,
  "type":    int,
  "name":    str,
  "area_m2": float,
  "cells":   int,   # セル数
  "cy":      float, # 重心 row
  "cx":      float, # 重心 col
  "color":   str,
}
```

---

## フェーズ差し替え手順

```python
# 1. BasePhase を継承したクラスを作成
from phases.base import BasePhase

class MyZoning(BasePhase):
    phase_num = 3
    name = "カスタムゾーニング"

    def execute(self, inputs: dict) -> dict:
        # inputs は Phase3Input 準拠
        # 戻り値は Phase3Output 準拠
        ...
        return dict(zone_grid=..., window_mask=..., ...)

# 2. パイプラインに登録
from pipeline import FloorplanPipeline

pipe = FloorplanPipeline()
pipe.register(3, MyZoning())

# 3. 実行
result = pipe.run(shape="rectangle")
```

## デバッガとの連携

パイプラインを実行するとき `collect_debug=True` （デフォルト）にすると、  
各フェーズの出力が `debug_log` に収集されます。  
これをデバッガサーバーに渡すことで、JSX と同じ見た目でビジュアル確認できます。

```bash
# デバッガ起動
python main.py --debug

# ブラウザで確認
open http://localhost:5000
```

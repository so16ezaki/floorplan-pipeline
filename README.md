# Floorplan Pipeline

間取り生成アルゴリズムの Python 実装。JSX デバッガと同じ見た目のビジュアルデバッガ付き。

## 構成

```
floorplan_pipeline/
├── config.py              # 全定数（ゾーン/部屋タイプ/GA 設定/形状プリセット）
├── data_types.py          # 各フェーズの I/O TypedDict 型定義
├── pipeline.py            # パイプラインオーケストレータ
├── main.py                # エントリポイント
├── requirements.txt
│
├── phases/                # フェーズ実装（差し替え単位）
│   ├── base.py            # 抽象基底クラス BasePhase
│   ├── phase01_site_grid.py   # Phase 1: 敷地→グリッド変換
│   ├── phase02_precompute.py  # Phase 2: 事前計算マップ
│   ├── phase03_zoning.py      # Phase 3: ゾーニング
│   ├── phase04_upscale.py     # Phase 4: アップスケール
│   ├── phase05_room_place.py  # Phase 5: 部屋配置（BFSグロウ）
│   ├── phase06_corridor.py    # Phase 6: 廊下生成
│   ├── phase07_evaluate.py    # Phase 7: 制約評価（5 指標）
│   ├── phase08_ga.py          # Phase 8: GA 最適化
│   ├── phase09_repair.py      # Phase 9: 局所修復
│   └── phase10_finalize.py    # Phase 10: 最終フロアプラン
│
├── debug/                 # ビジュアルデバッガ
│   ├── server.py          # Flask サーバー
│   └── templates/
│       └── index.html     # デバッガ UI（JSX と同じ見た目）
│
└── docs/
    └── INTERFACE.md       # フェーズインターフェイス仕様書
```

## アルゴリズムパイプライン

| Phase | 処理 | 入力 → 出力 |
|-------|------|------------|
| 1 | 敷地→グリッド変換 | shape → site_mask |
| 2 | 事前計算マップ | site_mask → south/dist/ext/window マップ |
| 3 | ゾーニング | スコアマップ → zone_grid (6×6) |
| 4 | アップスケール | zone_grid(6×6) → zone_grid(24×24) |
| 5 | 部屋配置 | zone_grid → room_grid（BFSグロウ） |
| 6 | 廊下生成 | room_grid → +corridor_cells |
| 7 | 制約評価 | room_grid → scores（5指標） |
| 8 | GA 最適化 | 初期個体 → best_room_grid（25世代） |
| 9 | 局所修復 | best → repairs → after_scores |
| 10 | 最終出力 | room_grid → room_list + final_scores |

## セットアップ

```bash
pip install -r requirements.txt
```

## 実行

```bash
# 単体実行（矩形形状、GA あり）
python main.py

# 形状を指定
python main.py --shape L字

# GA なし（高速）
python main.py --shape 凸字 --no-ga

# 全形状を実行して JSON 出力
python main.py --all --output result.json

# ビジュアルデバッガ起動
python main.py --debug
# → ブラウザで http://localhost:5000 を開く
```

## フェーズの差し替え

```python
from phases.base import BasePhase
from pipeline import FloorplanPipeline

class MyPhase03(BasePhase):
    phase_num = 3
    name = "カスタムゾーニング"

    def execute(self, inputs: dict) -> dict:
        # Phase3Input 準拠の inputs を受け取り
        # Phase3Output 準拠の dict を返す
        ...
        return dict(zone_grid=..., window_mask=..., ...)

pipe = FloorplanPipeline()
pipe.register(3, MyPhase03())
result = pipe.run(shape="rectangle")
```

詳細は `docs/INTERFACE.md` を参照。

## デバッガ機能

- 全 10 フェーズの中間出力をブラウザで確認
- 5 形状（矩形・L字・凸字・凹字・□字）を切り替え
- フェーズ切り替えナビゲーション
- ヒートマップ・ゾーングリッド・部屋配置アニメーション
- GA 収束グラフ
- スコアバー表示
- ブラウザから `▶ 再実行` ボタンで新しい結果を生成

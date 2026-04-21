"""
tools/build_static.py — 静的デバッガサイト生成スクリプト

全形状に対してパイプラインを実行し、結果を埋め込んだ単一 HTML を
`docs/index.html` へ出力する。Flask サーバー不要でブラウザで開ける。

Usage:
    python tools/build_static.py
    python tools/build_static.py --no-ga        # GA 無効で高速生成
    python tools/build_static.py --out path.html
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline import FloorplanPipeline  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

SHAPES = ["中", "L字", "凸字", "凹字", "□字", "小", "細長", "平屋", "大平屋"]
TEMPLATE_PATH = os.path.join(ROOT, "debug", "templates", "index.html")
DEFAULT_OUT   = os.path.join(ROOT, "docs", "index.html")


def serialize(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize(i) for i in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return {k: serialize(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def run_all(use_ga: bool, entrance_side: str) -> dict:
    pipe = FloorplanPipeline()
    all_data: dict[str, list] = {}
    for sh in SHAPES:
        try:
            logger.info("▶  %s 形状 — 実行中", sh)
            result = pipe.run(shape=sh, entrance_side=entrance_side,
                              use_ga=use_ga, collect_debug=True)
            all_data[sh] = [serialize(d) for d in result["debug_log"]]
            logger.info("   ✓ 完了 (phases=%d)", len(all_data[sh]))
        except Exception as e:
            logger.error("   ✗ エラー: %s", e)
            all_data[sh] = []
    return all_data


def build_html(all_data: dict, template: str) -> str:
    """テンプレート内の fetch("/api/data") を埋め込みJSONに差し替え、
    /api/run を使う再実行ボタンは静的版で無効化する。"""
    payload = json.dumps({"shapes": all_data}, ensure_ascii=False)

    # fetch("/api/data") を埋め込み JSON で置換
    needle_fetch = 'const r = await fetch("/api/data");\n    const j = await r.json();'
    replacement_fetch = (
        f'const j = window.__EMBEDDED_DATA__;\n'
        f'    const r = {{ ok: true }};'
    )
    if needle_fetch not in template:
        raise RuntimeError("テンプレート内の /api/data fetch 呼び出しが見つかりません")
    html = template.replace(needle_fetch, replacement_fetch)

    # /api/run を呼ぶ再実行系は静的版では使えないのでアラートに差し替え
    needle_run = 'const r = await fetch("/api/run", {'
    if needle_run in html:
        html = html.replace(
            needle_run,
            'alert("静的版では再実行は無効です。ローカルで python main.py --debug を実行してください。"); '
            'btn.disabled=false; if (rbtn) rbtn.disabled=false; ld.style.display="none"; return;\n'
            '    const r = await fetch("/api/run", {'
        )

    # 埋め込みデータを <head> 直後に注入
    injection = (
        f'<script id="embedded-data">\n'
        f'window.__EMBEDDED_DATA__ = {payload};\n'
        f'</script>\n'
    )
    html = html.replace("</head>", injection + "</head>", 1)
    return html


def main():
    ap = argparse.ArgumentParser(description="Floorplan static debugger builder")
    ap.add_argument("--no-ga", action="store_true", help="GA を無効化（高速）")
    ap.add_argument("--entrance-side", default="south",
                    choices=["north", "south", "east", "west"])
    ap.add_argument("--out", default=DEFAULT_OUT, help="出力 HTML パス")
    args = ap.parse_args()

    use_ga = not args.no_ga
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        template = f.read()

    all_data = run_all(use_ga=use_ga, entrance_side=args.entrance_side)
    html = build_html(all_data, template)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    size_kb = os.path.getsize(args.out) / 1024
    logger.info("✓ 出力: %s (%.1f KB)", args.out, size_kb)


if __name__ == "__main__":
    main()

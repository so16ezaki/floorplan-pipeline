"""
main.py — パイプライン実行エントリポイント

Usage:
  python main.py                          # 中 形状でフル実行
  python main.py --shape L字             # L字形状
  python main.py --shape 凸字 --no-ga    # GA なし
  python main.py --debug                  # ビジュアルデバッガ起動
  python main.py --all                    # 全形状を実行して JSON 出力
"""
import argparse
import json
import sys
import os
import logging
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def serialize(obj):
    """NumPy → Python ネイティブ型変換（JSON 出力用）"""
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
    return obj


def run_single(shape: str, use_ga: bool = True, collect_debug: bool = True,
               entrance_side: str = "south", site_context=None):
    from pipeline import FloorplanPipeline
    pipe = FloorplanPipeline()
    logger.info("▶  %s 形状 (玄関=%s) — パイプライン開始", shape, entrance_side)
    result = pipe.run(shape=shape, entrance_side=entrance_side,
                      use_ga=use_ga, collect_debug=collect_debug,
                      site_context=site_context)
    final = result["final"]
    logger.info("✓  最終スコア: %.4f", final.get("final_total", 0))
    logger.info("   部屋数: %d  建築面積: %s",
                final["stats"].get("総部屋数", 0),
                final["stats"].get("総建築面積", "?"))
    return result


def main():
    parser = argparse.ArgumentParser(description="Floorplan Pipeline")
    parser.add_argument("--shape", default="中",
                        choices=["中","L字","凸字","凹字","□字",
                                 "小","細長","大"],
                        help="敷地形状")
    parser.add_argument("--all",   action="store_true", help="全形状を実行")
    parser.add_argument("--no-ga", action="store_true", help="GA を無効化（高速）")
    parser.add_argument("--debug", action="store_true", help="ビジュアルデバッガ起動")
    parser.add_argument("--output", default=None, help="結果 JSON を保存するパス")
    parser.add_argument("--port",   default=5000, type=int, help="デバッガポート番号")
    parser.add_argument("--entrance-side", default="south",
                        choices=["north","south","east","west"],
                        help="玄関方位（デフォルト: south）")
    parser.add_argument("--site-context", default=None,
                        help="SiteContext JSON ファイルパス (省略時は統計デフォルト)")
    args = parser.parse_args()

    use_ga = not args.no_ga

    if args.debug:
        # ── デバッガモード ────────────────────────────────────────
        logger.info("🔍  ビジュアルデバッガを起動します: http://localhost:%d", args.port)
        shapes = ["中","L字","凸字","凹字","□字","小","細長","平屋","大平屋"]
        all_data = {}
        for sh in shapes:
            try:
                result = run_single(sh, use_ga=use_ga,
                                    entrance_side=args.entrance_side,
                                    site_context=args.site_context)
                all_data[sh] = result["debug_log"]
            except Exception as e:
                logger.error("形状 %s でエラー: %s", sh, e)
                all_data[sh] = []

        from debug.server import create_app
        app = create_app(all_data)
        app.run(debug=False, port=args.port)

    elif args.all:
        # ── 全形状実行 ────────────────────────────────────────────
        shapes = ["中","L字","凸字","凹字","□字","小","細長","平屋","大平屋"]
        all_results = {}
        for sh in shapes:
            try:
                result = run_single(sh, use_ga=use_ga,
                                    entrance_side=args.entrance_side,
                                    site_context=args.site_context)
                all_results[sh] = serialize(result["final"])
            except Exception as e:
                logger.error("形状 %s でエラー: %s", sh, e)
                all_results[sh] = {"error": str(e)}

        out = json.dumps(all_results, ensure_ascii=False, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(out)
            logger.info("結果を %s に保存しました", args.output)
        else:
            print(out)

    else:
        # ── 単体実行 ─────────────────────────────────────────────
        result = run_single(args.shape, use_ga=use_ga,
                            entrance_side=args.entrance_side,
                            site_context=args.site_context)
        out = json.dumps(serialize(result["final"]), ensure_ascii=False, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(out)
            logger.info("結果を %s に保存しました", args.output)
        else:
            print(out)


if __name__ == "__main__":
    main()

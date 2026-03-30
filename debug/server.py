"""
debug/server.py — Flask デバッグサーバー

パイプラインの全フェーズ中間出力を JSON API として提供し、
ブラウザからビジュアルデバッガで参照できるようにする。

エンドポイント:
  GET /            → デバッガ HTML
  GET /api/data    → 全形状・全フェーズの JSON データ
  GET /api/shapes  → 利用可能な形状一覧
  POST /api/run    → 新しい形状/パラメータでパイプラインを再実行
"""
from __future__ import annotations
import json
import os
from typing import Dict, Any, List

try:
    from flask import Flask, jsonify, request, render_template, send_from_directory
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False


def create_app(all_data: Dict[str, List[Dict[str, Any]]]) -> Any:
    """
    Flask アプリケーションを生成して返す。

    Parameters
    ----------
    all_data : dict
        { shape_name: [phase1_output, phase2_output, ...] }
    """
    if not FLASK_AVAILABLE:
        raise ImportError("Flask が未インストールです。`pip install flask` を実行してください。")

    template_dir = os.path.join(os.path.dirname(__file__), "templates")
    static_dir   = os.path.join(os.path.dirname(__file__), "static")
    app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

    # ── HTML ─────────────────────────────────────────────────────
    @app.route("/")
    def index():
        return render_template("index.html")

    # ── API: 全データ ─────────────────────────────────────────────
    @app.route("/api/data")
    def api_data():
        return jsonify({"shapes": all_data})

    # ── API: 形状一覧 ─────────────────────────────────────────────
    @app.route("/api/shapes")
    def api_shapes():
        return jsonify({"shapes": list(all_data.keys())})

    # ── API: パイプライン再実行 ───────────────────────────────────
    @app.route("/api/run", methods=["POST"])
    def api_run():
        body  = request.get_json(force=True) or {}
        shape = body.get("shape", "rectangle")
        use_ga = body.get("use_ga", True)

        try:
            import sys, os
            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            from pipeline import FloorplanPipeline
            import numpy as np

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
                return obj

            pipe   = FloorplanPipeline()
            result = pipe.run(shape=shape, use_ga=use_ga, collect_debug=True)
            phases_out = [serialize(d) for d in result["debug_log"]]
            all_data[shape] = phases_out
            return jsonify({"ok": True, "shape": shape, "phases": phases_out})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 500

    return app

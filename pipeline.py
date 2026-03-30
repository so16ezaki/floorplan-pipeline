"""
pipeline.py — パイプラインオーケストレータ

PHASE_REGISTRY にフェーズインスタンスを登録し、
順番に実行してデバッグ用の中間出力を収集する。

── フェーズの差し替え方 ──────────────────────────────────────
  from phases.base import BasePhase

  class MyCustomPhase03(BasePhase):
      phase_num = 3
      name = "カスタムゾーニング"
      def execute(self, inputs): ...

  pipeline = FloorplanPipeline()
  pipeline.register(3, MyCustomPhase03())
  result = pipeline.run("rectangle")
──────────────────────────────────────────────────────────────
"""
from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np
import logging

from config import (
    COARSE_H, COARSE_W, SCALE, CELL_SIZE_M,
    DEFAULT_ROOM_PROGRAM, GA_GENERATIONS, GA_POP_SIZE, GA_ELITE_RATIO,
    COVERAGE_LIMIT, RESIDENTIAL_TYPES, ISOLATION_THRESHOLD,
    DEFAULT_ENTRANCE,
)
from phases import (
    Phase01SiteGrid, Phase02Precompute, Phase03Zoning, Phase04Upscale,
    Phase05RoomPlacement, Phase06Corridor, Phase07Evaluate,
    Phase08GA, Phase09Repair, Phase10Finalize,
)

logger = logging.getLogger(__name__)


class FloorplanPipeline:
    """
    フロアプランアルゴリズムパイプライン。

    各フェーズは独立したクラスとして実装され、
    PHASE_REGISTRY で番号と紐付けられる。
    """

    def __init__(self):
        # ── デフォルトフェーズを登録 ─────────────────────────────
        self._registry: Dict[int, Any] = {
            1:  Phase01SiteGrid(),
            2:  Phase02Precompute(),
            3:  Phase03Zoning(),
            4:  Phase04Upscale(),
            5:  Phase05RoomPlacement(),
            6:  Phase06Corridor(),
            7:  Phase07Evaluate(),
            8:  Phase08GA(),
            9:  Phase09Repair(),
            10: Phase10Finalize(),
        }

    def register(self, phase_num: int, phase_instance) -> None:
        """
        フェーズを差し替える。

        Parameters
        ----------
        phase_num : int
            差し替えたいフェーズ番号 (1–10)
        phase_instance : BasePhase
            新しいフェーズのインスタンス
        """
        self._registry[phase_num] = phase_instance
        logger.info("Phase %d を %s に差し替えました", phase_num, type(phase_instance).__name__)

    def run(
        self,
        shape:        str   = "rectangle",
        entrance:     tuple = None,
        use_ga:       bool  = True,
        collect_debug: bool = True,
    ) -> Dict[str, Any]:
        """
        パイプラインを全フェーズ実行する。

        Parameters
        ----------
        shape : str
            敷地形状 ("rectangle" | "L字" | "凸字" | "凹字" | "□字")
        entrance : tuple, optional
            玄関座標。None の場合はデフォルト値を使用。
        use_ga : bool
            True の場合 Phase 8 (GA) を実行する。False の場合 Phase 5/6 を直接 Phase 9 に渡す。
        collect_debug : bool
            True の場合 各フェーズの出力を debug_log に収集する。

        Returns
        -------
        dict
            "final" : Phase10Output
            "debug_log" : List[dict] (各フェーズの JSON シリアライズ可能な中間出力)
        """
        if entrance is None:
            entrance = DEFAULT_ENTRANCE.get(shape, (COARSE_H - 1, COARSE_W // 2))

        debug_log: List[Dict[str, Any]] = []
        ctx: Dict[str, Any] = {}

        # ── Phase 1 ──────────────────────────────────────────────
        p1_in = dict(shape=shape, coarse_h=COARSE_H, coarse_w=COARSE_W,
                     cell_size_m=CELL_SIZE_M, entrance=entrance)
        p1_out = self._run_phase(1, p1_in, debug_log, collect_debug)
        ctx.update(p1_out)

        # ── Phase 2 ──────────────────────────────────────────────
        p2_out = self._run_phase(2, ctx, debug_log, collect_debug)
        ctx.update(p2_out)

        # ── Phase 3 ──────────────────────────────────────────────
        p3_out = self._run_phase(3, ctx, debug_log, collect_debug)
        ctx.update(p3_out)

        # ── Phase 4: アップスケール ──────────────────────────────
        p4_in = {**ctx, "scale": SCALE}
        p4_out = self._run_phase(4, p4_in, debug_log, collect_debug)

        # 事前計算マップもアップスケール
        from config import SCALE as S
        def up(m): return np.kron(m, np.ones((S, S), dtype=m.dtype))
        p4_out["south_map"]  = up(ctx["south_map"]).astype(np.float32)
        p4_out["dist_map"]   = up(ctx["dist_map"]).astype(np.float32)
        p4_out["room_program"] = DEFAULT_ROOM_PROGRAM
        p4_out["cell_size_m"]  = CELL_SIZE_M
        ctx.update(p4_out)

        if use_ga:
            # ── Phase 5: 初期個体生成（参照用）────────────────────
            p5_out = self._run_phase(5, ctx, debug_log, collect_debug)
            ctx.update(p5_out)

            # ── Phase 6: 廊下生成（参照用）────────────────────────
            p6_out = self._run_phase(6, ctx, debug_log, collect_debug)
            ctx.update(p6_out)

            # ── Phase 7: 評価（参照用）────────────────────────────
            p7_in = {**ctx,
                     "coverage_limit": COVERAGE_LIMIT,
                     "residential_types": [int(t) for t in RESIDENTIAL_TYPES]}
            p7_out = self._run_phase(7, p7_in, debug_log, collect_debug)
            ctx.update(p7_out)

            # ── Phase 8: GA ────────────────────────────────────────
            p8_in = {
                **ctx,
                "generations": GA_GENERATIONS,
                "pop_size":    GA_POP_SIZE,
                "elite_ratio": GA_ELITE_RATIO,
            }
            p8_out = self._run_phase(8, p8_in, debug_log, collect_debug)
            ctx.update(p8_out)

            # ── Phase 9: 修復 ──────────────────────────────────────
            p9_in = {**ctx, "isolation_threshold": ISOLATION_THRESHOLD}
            p9_out = self._run_phase(9, p9_in, debug_log, collect_debug)
            ctx.update(p9_out)

        else:
            # GA なし — Phase 5/6/7 のみ
            p5_out = self._run_phase(5, ctx, debug_log, collect_debug)
            ctx.update(p5_out)
            p6_out = self._run_phase(6, ctx, debug_log, collect_debug)
            ctx.update(p6_out)
            p7_in = {**ctx,
                     "coverage_limit": COVERAGE_LIMIT,
                     "residential_types": [int(t) for t in RESIDENTIAL_TYPES]}
            p7_out = self._run_phase(7, p7_in, debug_log, collect_debug)
            ctx.update(p7_out)
            ctx["best_room_grid"]    = ctx["room_grid"]
            ctx["best_room_id_grid"] = ctx["room_id_grid"]
            ctx["best_placed_rooms"] = ctx["placed_rooms"]
            ctx["best_scores"]       = ctx["scores"]
            p9_in = {**ctx, "isolation_threshold": ISOLATION_THRESHOLD}
            p9_out = self._run_phase(9, p9_in, debug_log, collect_debug)
            ctx.update(p9_out)

        # ── Phase 10: 最終出力 ────────────────────────────────────
        p10_in = {**ctx,
                  "room_grid":    ctx["room_grid"],
                  "room_id_grid": ctx.get("room_id_grid"),
                  "placed_rooms": ctx.get("placed_rooms", []),
                  "scores":       ctx.get("after_scores", ctx.get("scores", {}))}
        p10_out = self._run_phase(10, p10_in, debug_log, collect_debug)

        return dict(final=p10_out, debug_log=debug_log)

    # ─────────────────────────────────────────────────────────────
    def _run_phase(
        self,
        num: int,
        inputs: Dict[str, Any],
        debug_log: List[Dict[str, Any]],
        collect: bool,
    ) -> Dict[str, Any]:
        phase = self._registry[num]
        output = phase(inputs)
        if collect:
            debug_log.append(self._serialize(num, inputs, output))
        return output

    @staticmethod
    def _serialize(num: int, inputs: Dict, output: Dict) -> Dict[str, Any]:
        """
        NumPy 配列を JSON シリアライズ可能な形式に変換して返す。
        デバッガ用の中間出力として使用する。
        """
        def conv(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v)
            if isinstance(v, dict):
                return {k2: conv(v2) for k2, v2 in v.items()}
            if isinstance(v, list):
                return [conv(i) for i in v]
            if isinstance(v, tuple):
                return list(v)
            return v

        return {"phase": num, "output": {k: conv(v) for k, v in output.items()}}

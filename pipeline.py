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
    DEFAULT_ENTRANCE, ENTRANCE_BY_SIDE, DEFAULT_ENTRANCE_SIDE,
    Zone, RoomType,
    MAX_EXTRA_PUB_ROOMS, MAX_EXTRA_PRI_ROOMS, PROGRAM_OVERFLOW_RATIO,
    SITE_SHAPES,
)


def _expand_program_to_fill(program, pub_target, pri_target):
    """
    部屋プログラムを自動増設し、各ゾーン max 合計が ゾーン面積を超えるよう
    に十分な部屋数を確保する。

    - 各室は自然な上限サイズを保つ（DEFAULT_ROOM_PROGRAM_AREA のまま）
    - PRI: BEDROOM (子供部屋/和室/納戸) を追加
    - PUB: 増設無効 (LDK に D/K/ダイニング全てを含むため)
    - 全体 max 合計が site × PROGRAM_OVERFLOW_RATIO を超えたら終了
    """
    from config import CELL_SIZE_M
    cell_area = CELL_SIZE_M ** 2
    bedroom_min = max(1, round(7.3 / cell_area))
    bedroom_max = max(bedroom_min, round(13.0 / cell_area))

    site_total = pub_target + pri_target
    overflow_target = site_total * PROGRAM_OVERFLOW_RATIO

    prog = list(program)

    def pub_sum():
        return sum(p[2] for p in prog if int(p[3]) == int(Zone.PUBLIC))

    def pri_sum():
        return sum(p[2] for p in prog if int(p[3]) == int(Zone.PRIVATE))

    # 追加 BEDROOM のデフォルト AR 範囲 (正方形寄り)
    bedroom_ar = (1.0, 2.0)

    def _mk_bedroom():
        return (RoomType.BEDROOM, bedroom_min, bedroom_max,
                Zone.PRIVATE, bedroom_ar[0], bedroom_ar[1])

    # PRI 増設 — ゾーン面積を埋めるまで BEDROOM を追加
    added_pri = 0
    while pri_sum() < pri_target and added_pri < MAX_EXTRA_PRI_ROOMS:
        prog.append(_mk_bedroom())
        added_pri += 1

    # 全体 overflow が足りなければ追加で PRI 増設
    while (sum(p[2] for p in prog) < overflow_target
           and added_pri < MAX_EXTRA_PRI_ROOMS):
        prog.append(_mk_bedroom())
        added_pri += 1
    return prog
from phases import (
    Phase01SiteGrid, Phase02Precompute, Phase03Zoning, Phase04Upscale,
    Phase05RoomPlacement, Phase07Evaluate,
    Phase08GA, Phase09Repair, Phase10Finalize, Phase11Corridor,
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
            7:  Phase07Evaluate(),
            8:  Phase08GA(),
            9:  Phase09Repair(),
            10: Phase10Finalize(),
            11: Phase11Corridor(),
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
        shape:         str   = "rectangle",
        entrance:      tuple = None,
        entrance_side: str   = DEFAULT_ENTRANCE_SIDE,
        use_ga:        bool  = True,
        collect_debug: bool  = True,
        site_context = None,
        seed:          int | None = None,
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
            sides = ENTRANCE_BY_SIDE.get(shape, {})
            entrance = sides.get(entrance_side) \
                       or DEFAULT_ENTRANCE.get(shape, None)

        # SiteContext: str/Path → JSON 読み込み、SiteContext インスタンスはそのまま、None → 空
        from site_context import SiteContext
        if site_context is None:
            site_context = SiteContext()
        elif isinstance(site_context, (str,)) or hasattr(site_context, "read_text"):
            site_context = SiteContext.from_json(site_context)

        # seed を context に注入 (Phase 11 の softmax sampling が利用)。
        # 明示 seed 指定時のみ numpy/random グローバル状態をリセットし再現性を
        # 確保する。None (デフォルト) のときは既存の global state を触らない
        # (conftest fixture や他テストが pre-seed している前提の互換性)。
        if seed is not None:
            import numpy as _np
            import random as _random
            _np.random.seed(int(seed))
            _random.seed(int(seed))

        seed_for_ctx = int(seed) if seed is not None else 0
        debug_log: List[Dict[str, Any]] = []
        ctx: Dict[str, Any] = {"site_context": site_context,
                                "seed": seed_for_ctx}

        # ── Phase 1 ──────────────────────────────────────────────
        # coarse_h/w は Phase 1 側で site_mask.shape から自動導出する
        p1_in = dict(shape=shape,
                     cell_size_m=CELL_SIZE_M, entrance=entrance,
                     entrance_side=entrance_side, scale=SCALE)
        p1_out = self._run_phase(1, p1_in, debug_log, collect_debug)
        ctx.update(p1_out)

        # ── Phase 2 ──────────────────────────────────────────────
        p2_out = self._run_phase(2, ctx, debug_log, collect_debug)
        ctx.update(p2_out)

        # ── Phase 3 ──────────────────────────────────────────────
        p3_out = self._run_phase(3, ctx, debug_log, collect_debug)
        ctx.update(p3_out)

        # ── Phase 4: アップスケール (全事前計算マップも一括) ─────
        p4_in = {**ctx, "scale": SCALE}
        p4_out = self._run_phase(4, p4_in, debug_log, collect_debug)

        # 部屋プログラム自動拡張 (ゾーンを部屋 max で埋められない場合の補完)
        fine_zone = p4_out["zone_grid"]
        pub_cells = int((fine_zone == int(Zone.PUBLIC)).sum())
        pri_cells = int((fine_zone == int(Zone.PRIVATE)).sum())
        p4_out["room_program"] = _expand_program_to_fill(
            DEFAULT_ROOM_PROGRAM, pub_cells, pri_cells
        )
        p4_out["cell_size_m"] = CELL_SIZE_M
        ctx.update(p4_out)

        if use_ga:
            # ── Phase 5: 初期個体生成（参照用）────────────────────
            p5_out = self._run_phase(5, ctx, debug_log, collect_debug)
            ctx.update(p5_out)

            # ── Phase 7: 評価（参照用, Phase 6 廃止）──────────────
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
            p5_out = self._run_phase(5, ctx, debug_log, collect_debug)
            ctx.update(p5_out)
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

        # ── Phase 10: 最終フロアプラン (部屋のみ) ─────────────────
        p10_in = {**ctx,
                  "room_grid":    ctx["room_grid"],
                  "room_id_grid": ctx.get("room_id_grid"),
                  "placed_rooms": ctx.get("placed_rooms", []),
                  "scores":       ctx.get("after_scores", ctx.get("scores", {}))}
        p10_out = self._run_phase(10, p10_in, debug_log, collect_debug)
        ctx.update(p10_out)

        # ── Phase 11: 廊下動線 ────────────────────────────────────
        p11_in = {**ctx,
                  "room_grid":    p10_out["room_grid"],
                  "room_id_grid": p10_out["room_id_grid"],
                  "placed_rooms": p10_out.get("room_list", []) and p10_out["placed_rooms"]
                                  if "placed_rooms" in p10_out else ctx.get("placed_rooms", [])}
        # Phase 10 の placed_rooms は返却されないため ctx から引く
        p11_in["placed_rooms"] = ctx.get("placed_rooms", [])
        p11_out = self._run_phase(11, p11_in, debug_log, collect_debug)

        return dict(final=p11_out, debug_log=debug_log)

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

"""
phases/base.py — フェーズ抽象基底クラス

すべてのフェーズはこのクラスを継承し、
`execute()` メソッドを実装する。

差し替え時は同じ基底クラスを継承した新クラスを
pipeline.py の PHASE_REGISTRY に登録するだけでよい。
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import time
import logging

logger = logging.getLogger(__name__)


class BasePhase(ABC):
    """
    フェーズ基底クラス。

    Attributes
    ----------
    phase_num : int
        フェーズ番号 (1–10)
    name : str
        フェーズ名称（ログ・デバッグ用）
    """

    phase_num: int = 0
    name: str = "BasePhase"

    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        パイプラインから呼び出されるエントリポイント。
        入力バリデーション → execute() → 出力バリデーション の順に実行する。
        """
        logger.debug("Phase %d [%s] 開始", self.phase_num, self.name)
        t0 = time.perf_counter()

        validated_in = self.validate_input(inputs)
        output = self.execute(validated_in)
        validated_out = self.validate_output(output)

        elapsed = time.perf_counter() - t0
        logger.debug("Phase %d [%s] 完了 (%.3fs)", self.phase_num, self.name, elapsed)
        return validated_out

    @abstractmethod
    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        フェーズのメインロジック。
        サブクラスで必ずオーバーライドすること。

        Parameters
        ----------
        inputs : dict
            対応する PhaseXInput TypedDict に準拠した辞書

        Returns
        -------
        dict
            対応する PhaseXOutput TypedDict に準拠した辞書
        """
        ...

    def validate_input(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        入力バリデーション。デフォルトはパススルー。
        必要に応じてサブクラスでオーバーライドする。
        """
        return inputs

    def validate_output(self, output: Dict[str, Any]) -> Dict[str, Any]:
        """
        出力バリデーション。デフォルトはパススルー。
        必要に応じてサブクラスでオーバーライドする。
        """
        return output

    def describe(self) -> str:
        """デバッガ用の簡易説明テキストを返す。"""
        return f"Phase {self.phase_num}: {self.name}"

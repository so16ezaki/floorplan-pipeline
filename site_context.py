"""
site_context.py — 外部要件 (SiteContext) 管理モジュール

日本住宅統計のデフォルト方位バイアスを、敷地個別の外部要件で上書きする。
入力は JSON ファイル (LLM が書きやすい形式)。Phase 2 で読み込み、
方位統計を変換して effective_stats を生成 → Phase 3 以降が参照。

ファイル末尾の `_SAMPLE_JSON` が JSON スキーマのサンプル。
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json

DIRS_8 = ("north", "northeast", "east", "southeast",
          "south", "southwest", "west", "northwest")


# ── データ定義 ────────────────────────────────────────────────
@dataclass
class SiteContext:
    """
    敷地固有の外部要件。全フィールド省略可能、空 = 統計デフォルト通り。

    各フィールドの意味・値域・効果は JSON サンプルと apply_context() 参照。
    """
    # ① 外部遮蔽 — 各方位の遮蔽率 [0.0 快晴 - 1.0 完全遮蔽]
    obstruction:       dict  = field(default_factory=dict)
    # ② 道路方位 — 接道している方位 (玄関候補に影響、将来用)
    road_sides:        list  = field(default_factory=list)
    # ③ 騒音源 — 寝室を遠ざけたい方位 (将来用)
    noise_sides:       list  = field(default_factory=list)
    # ④ 眺望方向 — 積極的に LDK を向けたい方位 {dir: boost[0-1]}
    view_sides:        dict  = field(default_factory=dict)
    # ⑤ 嗜好
    avoid_west_sun:    bool  = False   # 西日回避 (west/southwest 減衰)
    honor_kasou:       bool  = True    # 家相 (鬼門/裏鬼門 を水回りから遠ざける)
    prefer_north_living: bool = False  # 北リビング志向 (PUBLIC 南↔北 swap)
    # ⑥ 家族構成 (Phase 5 の部屋別 stats で使用)
    household_type:    str   = "standard"   # standard|dual_family|elderly|wfh
    # ⑦ 真北ズレ (度) — 敷地軸が真北から時計回りに傾いている角度。45°単位で snap
    north_rotation_deg: float = 0.0
    # ⑧ 廊下類型の施工主好み (Phase 11)
    #    dict 例: {"B_hall": 1.5, "A_less": -1.0}
    #    正値=好み、負値=回避。±2.0 で clamp (ハード違反防止)。
    #    softmax の logit 空間で加算される補正項。
    typology_preference:    dict  = field(default_factory=dict)
    # ⑨ 廊下類型 softmax の温度 (施工主好みの強さ)
    #    高い → 確率的 (好みは弱い), 低い → 決定論寄り (好み強い),
    #    0 で完全決定論。None なら config の CORRIDOR_SOFTMAX_T デフォルト。
    typology_temperature:   float | None = None
    # LLM 用フリーノート (アルゴには影響しない、ログ用)
    notes:             str   = ""

    # ─────────────────────────────────────────────────
    @classmethod
    def from_json(cls, path: str | Path | None) -> "SiteContext":
        """JSON ファイルから読み込み。path=None or 存在しない場合は空 context。"""
        if path is None:
            return cls()
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        allowed = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**allowed)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_empty(self) -> bool:
        """外部要件が何も指定されていないか (統計デフォルト適用中)"""
        return (not self.obstruction and not self.road_sides
                and not self.noise_sides and not self.view_sides
                and not self.avoid_west_sun and self.honor_kasou
                and not self.prefer_north_living
                and self.household_type == "standard"
                and self.north_rotation_deg == 0.0
                and not self.typology_preference
                and self.typology_temperature is None)


# ── 変換関数 ──────────────────────────────────────────────────
def _normalize(stats: dict) -> dict:
    total = sum(stats.values())
    if total <= 0:
        n = len(DIRS_8)
        return {d: 1.0 / n for d in DIRS_8}
    return {k: v / total for k, v in stats.items()}


def _rotate_stats(stats: dict, deg: float) -> dict:
    """45° 単位で snap して方位分布を回転する。
    正の deg = 時計回り (真北が物理的東寄りに傾いている敷地)。"""
    if deg == 0:
        return dict(stats)
    shift = int(round(deg / 45.0)) % 8
    if shift == 0:
        return dict(stats)
    out = {d: 0.0 for d in DIRS_8}
    for d, w in stats.items():
        if d not in DIRS_8:
            continue
        src = DIRS_8.index(d)
        out[DIRS_8[(src + shift) % 8]] += w
    return out


def apply_context(stats: dict, ctx: SiteContext, zone_kind: str) -> dict:
    """
    デフォルト統計 stats に SiteContext を適用して effective_stats を返す。
    zone_kind: "public" | "private" | "wet"

    水回りは居室と **逆相関** で動く (居室が避けた方位に水回りが流れる):
      - 南遮蔽 → 居室北化 → 水回り南化
      - 北リビング → 水回り南化
      - 眺望側に居室 → 水回り反対側
      - 西日回避 → 居室が西を捨てる → 水回り西化
      - 家相不問 → 鬼門 (北東) 水回り解禁 (5% → ~12%)
    """
    s = {d: float(stats.get(d, 0.0)) for d in DIRS_8}

    # ① 遮蔽 — 居室は遮蔽方位から重みを奪い、水回りはその方位に流れる
    # 水回りは (a) 遮蔽方位を強く boost + (b) 居室が移動先として使う対向方位を
    # 減衰させる (居室が北に居座る → 水回り北配置が減る、の対称関係)。
    # これで stats が明確に遮蔽方位優位になり北西角の score を崩せる。
    _OPP = {"north":"south","south":"north","east":"west","west":"east",
            "northeast":"southwest","southwest":"northeast",
            "northwest":"southeast","southeast":"northwest"}
    if zone_kind in ("public", "private"):
        for d, loss in ctx.obstruction.items():
            if d in s:
                s[d] *= max(0.0, 1.0 - float(loss))
    elif zone_kind == "wet":
        for d, loss in ctx.obstruction.items():
            if d in s:
                s[d] *= (1.0 + 4.5 * float(loss))
            # 対向方位 (居室が流入する先) を減衰
            opp = _OPP.get(d)
            if opp and opp in s:
                s[opp] *= max(0.0, 1.0 - 0.6 * float(loss))

    # ② 眺望 — PUBLIC に加点、水回りは眺望側を避けて反対方位に流れる
    if zone_kind == "public":
        for d, boost in ctx.view_sides.items():
            if d in s:
                s[d] += float(boost)
    elif zone_kind == "wet":
        for d, boost in ctx.view_sides.items():
            if d in s:
                s[d] *= max(0.0, 1.0 - 0.7 * float(boost))
            opp = _OPP.get(d)
            if opp and opp in s:
                s[opp] += 1.5 * float(boost)

    # ③ 西日回避 — 居室は west/southwest 減衰、水回りはそこに流れる
    if ctx.avoid_west_sun:
        if zone_kind in ("public", "private"):
            s["west"] *= 0.5
            s["southwest"] *= 0.7
        elif zone_kind == "wet":
            s["west"] *= 1.5
            s["southwest"] *= 1.3

    # ④ 家相オフ (水回りのみ) — 鬼門/裏鬼門ペナルティ解除
    # 既定の北東 5% / 南西 3% は家相信仰に基づく低値。解除時は 12% / 8% に
    # 引き上げて方位バイアス top-3 と拮抗させる (リクルート 2020 世代差)。
    if not ctx.honor_kasou and zone_kind == "wet":
        s["northeast"] = max(s["northeast"], 0.12)
        s["southwest"] = max(s["southwest"], 0.08)

    # ⑤ 北リビング志向 — 居室 南↔北 swap、水回りも同時に swap (居室の逆)
    if ctx.prefer_north_living:
        if zone_kind == "public":
            swap_pairs = (("south", "north"),
                          ("southeast", "northeast"),
                          ("southwest", "northwest"))
        elif zone_kind == "wet":
            # 水回り: 北 0.30 / 北西 0.25 → 南 0.30 / 南東 0.25 に逆転
            swap_pairs = (("north", "south"),
                          ("northwest", "southeast"),
                          ("northeast", "southwest"))
        else:
            swap_pairs = ()
        for a, b in swap_pairs:
            s[a], s[b] = s[b], s[a]

    # ⑥ 真北ズレ
    s = _rotate_stats(s, ctx.north_rotation_deg)

    return _normalize(s)


def compute_effective_stats(ctx: SiteContext) -> dict:
    """
    Phase 2 から呼ばれるエントリポイント。
    デフォルト統計 (config.ZONE_DIRECTION_STATS / WET_DIRECTION_STATS) に
    ctx を適用して "public"/"private"/"wet" の 3 系統の effective_stats を返す。
    """
    from config import Zone, ZONE_DIRECTION_STATS, WET_DIRECTION_STATS
    return {
        "public":  apply_context(ZONE_DIRECTION_STATS[Zone.PUBLIC],  ctx, "public"),
        "private": apply_context(ZONE_DIRECTION_STATS[Zone.PRIVATE], ctx, "private"),
        "wet":     apply_context(WET_DIRECTION_STATS,                ctx, "wet"),
    }


# ── JSON サンプル (ドキュメント兼用) ──────────────────────────
_SAMPLE_JSON = """
{
    "obstruction":        {"south": 0.7, "east": 0.3},
    "road_sides":         ["north"],
    "noise_sides":        ["south"],
    "view_sides":         {"east": 0.4},
    "avoid_west_sun":     true,
    "honor_kasou":        true,
    "prefer_north_living": false,
    "household_type":     "wfh",
    "north_rotation_deg": 0,
    "notes":              "南隣に 3 階建て、北に公園。東に桜並木あり"
}
"""

"""⑥ Інтеграл / сума з межами і підстановка «|ₐᵇ» (config/typeset.yaml → int, sum, subst).

Знак — ваш гліф. Розмір — size (hw/typeset/sizing.py):
  natural — гліф у своєму розмірі; під високий вираз поруч (grow_with_operand: ∫ — праворуч, «|ₐᵇ» — ліворуч)
            і, якщо ввімкнено, під високі межі (limits_affect_height) — вищий ступінь драбини (glyphs: «∫» → «∫@2»)
            або розтягування на різницю (stretch_mode zones — лише прямі ділянки; uniform — рівномірно).
  fixed   — як було: знак висотою fixed.height (glyphs — перший наявний з fixed.glyphs).
Межі — праворуч (верхня біля верху знака, нижня біля низу) або над/під (limits: over).
"""
from __future__ import annotations

import numpy as np

from ..box import Box
from ..sizing import check_size_cfg
from ..tall import ink_rows
from .base import Builder


class _Tall(Builder):
    """Знак + межі праворуч (або над/під)."""
    keys: tuple = ()
    operand: str = ""                   # де вираз, під який росте знак: right | left

    def __init__(self, cfg):
        super().__init__(cfg)
        check_size_cfg(cfg, self.section)
        self.size = cfg.get("size", "natural")

    def operand_side(self, node, ts) -> str | None:
        """Бік операнда (typesetter міряє його висоту й кладе в node.extra["span"]) або None — не росте."""
        c = self.cfg
        return self.operand if self.size == "natural" and c.get("grow_with_operand") and self.operand else None

    # ------------------------------------------------------------- знак ----
    def sign(self, node, scale, ts, limits: dict) -> Box:
        return self.sign_fixed(scale, ts) if self.size == "fixed" else self.sign_natural(node, scale, ts, limits)

    def sign_natural(self, node, scale, ts, limits: dict) -> Box:
        c = self.cfg
        span = node.extra.get("span") if c.get("grow_with_operand") else None
        if span is not None:
            span = (span[0] * scale, span[1] * scale)
        fit = ts.sizer.place(ts, c["glyphs"], scale, span, c["pad"] * scale, self.limits_need(limits, scale),
                             lambda rec: self.base_dy(rec, scale, ts), c["stretch_mode"], self.section,
                             c.get("switch"), shift=float(c.get("shift", 0.0)) * scale)
        if fit is None:
            ts.missing.add(c["glyphs"][0])
            return Box(0.3 * scale, 0.7 * scale, 0.3 * scale, [], "empty")
        out = Box(kind=self.section)
        out.add(fit.box, 0.0, fit.dy)
        return out

    def limits_need(self, limits: dict, scale: float) -> float:
        """Найменша висота знака, щоб межі праворуч (обидві) вмістилися одна над одною (limits_affect_height)."""
        c = self.cfg
        if not c.get("limits_affect_height") or c["limits"] == "over" or len(limits) < 2:
            return 0.0
        (_, _, sy0, sy1), (_, _, by0, by1) = limits["sup"], limits["sub"]
        stack = (sy1 - sy0) + (by1 - by0) + c["limit_sep"] * scale
        return stack - c["sup_dy"] * scale + c["sub_dy"] * scale

    def base_dy(self, rec, scale, ts) -> float:
        """natural: базова лінія гліфа в природному положенні (без shift — його додає sizer). bottom = glyph —
        як у редакторі гліфів (як літера рядка); число — низ чорнила на цій висоті над базовою лінією (кроки)."""
        c = self.cfg
        if c["bottom"] == "glyph":
            return 0.0
        return (float(c["bottom"]) - ink_rows(ts.lib, rec)[1]) * scale

    def sign_fixed(self, scale, ts) -> Box:
        """fixed (як до драбини): знак заданої висоти fixed.height над bottom, ширина — fixed.width."""
        c, f = self.cfg, self.cfg["fixed"]
        rec = None
        for k in f["glyphs"]:
            rec = ts.pick(k, quiet=True)
            if rec is not None:
                break
        if rec is None:
            ts.missing.add(f["glyphs"][0])
            return Box(0.3 * scale, 0.7 * scale, 0.3 * scale, [], "empty")
        lo = self.bottom_fixed(rec, ts) * scale
        sy = ts.tall.natural_sy(rec, lo, lo + f["height"] * scale)
        sx = float(np.clip(sy * f["width"], scale * 0.5, scale * 1.6))
        g, dy = ts.tall.fit(rec, lo, lo + f["height"] * scale, sx, c["stretch_mode"], self.section)
        out = Box(kind=self.section)
        out.add(g, 0.0, dy)
        return out

    def bottom_fixed(self, rec, ts) -> float:
        """fixed: низ чорнила знака над базовою лінією рядка (кроки рядка, масштаб 1) + зсув shift.
        bottom = glyph: як стоїть гліф за своєю базовою лінією з редактора — його низ відносно базової лінії,
        у тій самій пропорції до висоти знака (знак висотою fixed.height, а гліф — своєї висоти)."""
        c = self.cfg
        b = c["bottom"]
        if b == "glyph":
            top, bot = ink_rows(ts.lib, rec)
            b = bot * c["fixed"]["height"] / max(top - bot, 1e-3)
        return float(b) + float(c.get("shift", 0.0))

    # ------------------------------------------------------------- межі ----
    def limit_boxes(self, node, scale, ts) -> dict:
        """{sup|sub: (бокс межі, ly0, ly1)} — справжнє чорнило межі по висоті."""
        c = self.cfg
        att = ts.attacher
        out = {}
        for key in ("sup", "sub"):
            part = node.extra.get(key)
            if part is None:
                continue
            lim = ts.hlist(part.children, scale * c["limit_scale"], key, c["edge_px"])
            _, _, ly0, ly1 = att.extent(lim) if lim.items else (0.0, lim.w, 0.0, 0.3 * scale)
            out[key] = (lim, ly0, ly1)
        return out

    def build(self, node, scale, ts):
        """Межі праворуч — за справжнім чорнилом (InkAttacher): між чорнилом знака й межі sup_clear/sub_clear
        у смугах висоти, де є обидва; bearings гліфів межі не враховуються. Над/під (limits: over) — по центру
        чорнила знака."""
        c = self.cfg
        lims = self.limit_boxes(node, scale, ts)
        att = ts.attacher
        sign = self.sign(node, scale, ts, {k: (None, None, ly0, ly1) for k, (_, ly0, ly1) in lims.items()})
        sx0, sx1, sy0, sy1 = att.extent(sign)
        placed = {}
        for key, (lim, ly0, ly1) in lims.items():
            if c["limits"] == "over":
                dy = sy1 + c["limit_gap"] * scale - ly0 if key == "sup" else sy0 - c["limit_gap"] * scale - ly1
            else:                                          # праворуч від знака: верх межі — біля верху знака
                dy = sy1 + c["sup_dy"] * scale - ly1 if key == "sup" else sy0 + c["sub_dy"] * scale - ly0
            placed[key] = [lim, dy, ly0, ly1]
        if "sup" in placed and "sub" in placed:                  # межі не налазять одна на одну
            s, u = placed["sup"], placed["sub"]
            short = (u[1] + u[3] + c["limit_sep"] * scale) - (s[1] + s[2])
            if short > 0:
                s[1] += short / 2
                u[1] -= short / 2
        b = Box(kind=self.section)
        b.add(sign, 0.0, 0.0)
        right = sx1
        for key, (lim, dy, _, _) in placed.items():
            if c["limits"] == "over":
                dx = att.center_dx(sign, lim)
            else:                                          # після розсування dy — остаточна висота
                dx = att.dx(sign, lim, dy, c[f"{key}_clear"] * scale)
            b.add(lim, dx, dy)
            right = max(right, dx + att.extent(lim)[1])
        b.w = max(b.w, right + c["gap"] * scale)
        return b

    def classes(self, node, ts):
        return tuple(self.cfg["classes"])


class IntBuilder(_Tall):
    kinds = ("bigop",)
    section = "int"
    operand = "right"

    def operand_side(self, node, ts):
        if node.value == "sum":                          # ∑ будує SumBuilder (свій розділ конфігу)
            return ts.builders["__sum__"].operand_side(node, ts)
        return super().operand_side(node, ts)

    def build(self, node, scale, ts):
        if node.value == "sum":
            return ts.builders["__sum__"].build(node, scale, ts)
        return super().build(node, scale, ts)


class SumBuilder(_Tall):
    kinds = ("__sum__",)
    section = "sum"
    operand = "right"


class SubstBuilder(_Tall):
    kinds = ("subst",)
    section = "subst"
    operand = "left"

"""⑥ Інтеграл / сума з межами і підстановка «|ₐᵇ» (config/typeset.yaml → int, sum, subst).

У вашому почерку (фото) знак інтеграла — приблизно на висоту рядка, межі — праворуч: верхня біля верху
знака, нижня біля низу. Підстановка «\\Big|» — висока риска з межами так само праворуч.
Знак — ваш гліф (∫ / ∑ / |; для високих — дворядкові ∫@2, |@2) висотою height: stretch_mode zones — розтягнутий
лише на прямих ділянках (кінці як написані), uniform — рівномірно (tall.TallGlyphFitter).
"""
from __future__ import annotations

import numpy as np

from ..box import Box
from .base import Builder


class _Tall(Builder):
    """Знак заданої висоти (bottom..bottom+height над базовою) + межі праворуч (або над/під)."""
    keys: tuple = ()

    def sign(self, scale, ts) -> Box:
        c = self.cfg
        rec = None
        for k in c["glyphs"]:
            rec = ts.pick(k, quiet=True)
            if rec is not None:
                break
        if rec is None:
            ts.missing.add(c["glyphs"][0])
            return Box(0.3 * scale, 0.7 * scale, 0.3 * scale, [], "empty")
        lo = c["bottom"] * scale
        sy = ts.tall.natural_sy(rec, lo, lo + c["height"] * scale)
        sx = float(np.clip(sy * c["width"], scale * 0.5, scale * 1.6))
        g, dy = ts.tall.fit(rec, lo, lo + c["height"] * scale, sx, c["stretch_mode"], self.section)
        out = Box(kind=self.section)
        out.add(g, 0.0, dy)
        return out

    def build(self, node, scale, ts):
        """Межі праворуч — за справжнім чорнилом (InkAttacher): між чорнилом знака й межі sup_clear/sub_clear
        у смугах висоти, де є обидва; bearings гліфів межі не враховуються. Над/під (limits: over) — по центру
        чорнила знака."""
        c = self.cfg
        sign = self.sign(scale, ts)
        att = ts.attacher
        sx0, sx1, sy0, sy1 = att.extent(sign)
        placed = {}
        for key in ("sup", "sub"):
            part = node.extra.get(key)
            if part is None:
                continue
            lim = ts.hlist(part.children, scale * c["limit_scale"], key, c["edge_px"])
            _, _, ly0, ly1 = att.extent(lim) if lim.items else (0.0, lim.w, 0.0, 0.3 * scale)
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

    def build(self, node, scale, ts):
        if node.value == "sum":
            return ts.builders["__sum__"].build(node, scale, ts)
        return super().build(node, scale, ts)


class SumBuilder(_Tall):
    kinds = ("__sum__",)
    section = "sum"


class SubstBuilder(_Tall):
    kinds = ("subst",)
    section = "subst"

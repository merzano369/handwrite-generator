"""⑥ Інтеграл / сума з межами і підстановка «|ₐᵇ» (config/typeset.yaml → int, sum, subst).

У вашому почерку (фото) знак інтеграла — приблизно на висоту рядка, межі — праворуч: верхня біля верху
знака, нижня біля низу. Підстановка «\\Big|» — висока риска з межами так само праворуч.
Знак — ваш гліф (∫ / ∑ / |; для високих — дворядкові ∫@2, |@2), розтягнутий до height.
"""
from __future__ import annotations

import numpy as np

from ..box import Box
from ..ink import extent
from .base import Builder, glyph_box


def _ink_rows(lib, rec):
    a = lib.alpha(rec) > 0.3
    rows = np.nonzero(a.any(1))[0]
    st = rec.step_px
    return (rec.baseline_px - rows.min()) / st, (rec.baseline_px - rows.max() - 1) / st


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
        top, bot = _ink_rows(ts.lib, rec)
        sy = c["height"] * scale / max(top - bot, 1e-3)
        sx = float(np.clip(sy * c["width"], scale * 0.5, scale * 1.6))
        g = glyph_box(rec, sx, self.section, sy=sy)
        out = Box(kind=self.section)
        out.add(g, 0.0, c["bottom"] * scale - bot * sy)
        return out

    def build(self, node, scale, ts):
        c = self.cfg
        b = self.sign(scale, ts)
        sx0, sx1, sy0, sy1 = extent(b, ts.profiles) if b.items else (0.0, b.w, -b.d, b.h)
        right = sx1
        placed = {}
        for key in ("sup", "sub"):
            part = node.extra.get(key)
            if part is None:
                continue
            lim = ts.hlist(part.children, scale * c["limit_scale"], key, c["edge_px"])
            lx0, lx1, ly0, ly1 = extent(lim, ts.profiles) if lim.items else (0.0, lim.w, 0.0, 0.3 * scale)
            if c["limits"] == "over":
                dx = (sx0 + sx1) / 2 - (lx0 + lx1) / 2
                dy = sy1 + c["limit_gap"] * scale - ly0 if key == "sup" else sy0 - c["limit_gap"] * scale - ly1
            else:                                          # праворуч від знака
                if key == "sup":
                    dx = sx1 + c["sup_dx"] * scale - lx0
                    dy = sy1 + c["sup_dy"] * scale - ly1
                else:
                    dx = sx1 + c["sub_dx"] * scale - lx0
                    dy = sy0 + c["sub_dy"] * scale - ly0
            placed[key] = [lim, dx, dy, ly0, ly1]
            right = max(right, dx + lx1)
        if "sup" in placed and "sub" in placed:                  # межі не налазять одна на одну
            s, u = placed["sup"], placed["sub"]
            short = (u[2] + u[4] + c["limit_sep"] * scale) - (s[2] + s[3])
            if short > 0:
                s[2] += short / 2
                u[2] -= short / 2
        for lim, dx, dy, _, _ in placed.values():
            b.add(lim, dx, dy)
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

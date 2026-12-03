"""⑥ Дріб: чисельник над рискою, знаменник під нею (геометрія — з ваших фото, config/typeset.yaml → frac).

Риска на висоті bar_h над базовою лінією; чисельник — на num_gap над рискою (за чорнилом), знаменник —
на den_gap під нею. Риска — по ширині чорнила ширшої частини ± виступи (у вашому почерку риска трохи
коротша за чорнило й зсунута ліворуч — косі гліфи), з легким випадковим нахилом і прогином; малюється
вашою довгою лінією (render: typeset/strokes.py).
"""
from __future__ import annotations

from ..box import Box, StrokeItem
from ..ink import extent
from .base import Builder


class FracBuilder(Builder):
    kinds = ("frac",)
    section = "frac"

    def build(self, node, scale, ts):
        c = self.cfg
        if c["style"] == "inline":                       # a/b у рядок (за бажанням)
            return ts.inline_frac(node, scale)
        s = scale
        # ⑥ 6.2c шматок перенесеного дробу: чисельник або знаменник може бути порожнім — тоді лише риска з іншого боку
        num = ts.hlist(node.children[0].children, s * c["num_scale"], "num", c["edge_px"])             if node.children[0].children else None
        den = ts.hlist(node.children[1].children, s * c["den_scale"], "den", c["edge_px"])             if node.children[1].children else None
        nx0, nx1, ny0, ny1 = extent(num, ts.profiles) if num is not None else (0.0, 0.0, 0.0, 0.0)
        dx0, dx1, dy0, dy1 = extent(den, ts.profiles) if den is not None else (0.0, 0.0, 0.0, 0.0)
        wide = max(nx1 - nx0, dx1 - dx0)
        bar_len = max(wide + (c["over_l"] + c["over_r"]) * s, c["min_bar_ratio"] * wide, c["min_bar"] * s)
        th = c["bar_width"] * s
        bar_y = c["bar_h"] * s
        # центри чорнила чисельника й знаменника — один над одним; риска — з її зсувом
        num_dx = -(nx0 + nx1) / 2
        den_dx = -(dx0 + dx1) / 2
        num_dy = bar_y + th / 2 + c["num_gap"] * s - ny0
        den_dy = bar_y - th / 2 - c["den_gap"] * s - dy1
        bar_cx = (c["over_r"] - c["over_l"]) / 2 * s              # виступи ліворуч/праворуч → зсув центру риски
        lefts = [bar_cx - bar_len / 2] + ([num_dx + nx0] if num is not None else []) +             ([den_dx + dx0] if den is not None else [])
        left = min(lefts) - c["pad"] * s
        sh = -left
        b = Box(kind="frac")
        if num is not None:
            b.add(num, num_dx + sh, num_dy)
        if den is not None:
            b.add(den, den_dx + sh, den_dy)
        x0, x1 = bar_cx - bar_len / 2 + sh, bar_cx + bar_len / 2 + sh
        b.items.append(StrokeItem(ts.wobbly_line(x0, x1, bar_y, c["tilt"], c["tilt_sd"], c["bow_sd"], s), th,
                                  c["density"], "frac"))
        b.w = max(b.w, x1 + c["pad"] * s)
        b.h = max(b.h, bar_y + th)
        b.d = max(b.d, -(bar_y - th))
        return b

    def classes(self, node, ts):
        return tuple(self.cfg["classes"])

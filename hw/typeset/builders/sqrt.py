"""⑥ Корінь: ВАШ гліф «√» (засічка, спуск, підйом) + вираз; дах — окремий елемент (roof/, RoofBuilder).

Гліф розтягується по висоті під вираз (sy; ширина — як написано, у межах stretch): найнижча точка
перекладини — на bar_clear над чорнилом виразу. Вираз ставиться впритул до висхідного штриха знака
(body_anchor: stroke — правий край чорнила знака нижче гачка перекладини) або після точки виходу (tip).
Степені всередині кореня трохи нижчі (script_lift), щоб «²» вмістився під дах без надто високого знака.

Точка виходу знака (звідки продовжується дах) — exit гліфа: ручна з редактора гліфів або автоматична
(кінець верхньої перекладини, roof.anchors). Дах будує RoofBuilder від цієї точки до кінця виразу.
"""
from __future__ import annotations

import numpy as np

from ..box import Box
from ..ink import extent, profile
from ..roof import RoofBuilder
from .base import Builder, glyph_box


class SqrtBuilder(Builder):
    kinds = ("sqrt",)
    section = "sqrt"

    def __init__(self, cfg, roof: RoofBuilder):
        super().__init__(cfg)
        self.roof = roof
        self._shape = {}

    def exit_point(self, rec, ts):
        """Точка виходу даху на гліфі «√» (Anchor, px кропу): ручна/авто з бібліотеки, інакше — авто тут."""
        return rec.exit if rec.exit is not None else self.roof.anchors.anchors(ts.lib, rec)["exit"]

    def shape(self, rec, ts):
        """(правий край чорнила знака нижче гачка, найнижча точка перекладини) — px кропу."""
        ex = self.exit_point(rec, ts)
        ck = (rec.file, round(ex.x, 1), round(ex.y, 1))
        sh = self._shape.get(ck)
        if sh is None:
            a = ts.lib.alpha(rec) > 0.35
            xe, ye = ex.x, ex.y
            rows = np.nonzero(a.any(1))[0]
            hook = int(ye + self.cfg["hook_zone"] * (rows.max() - rows.min()))
            cols = np.nonzero(a[hook:].any(0))[0]
            x_low = float(cols.max() + 1) if len(cols) else float(xe)
            # найнижча точка перекладини (від верху висхідного штриха до точки виходу): вона має бути НАД виразом
            bottoms = []
            for x in range(int(x_low), int(xe) + 1):
                col = np.nonzero(a[:, x])[0]
                if len(col):
                    run = 1
                    while run < len(col) and col[run] == col[run - 1] + 1:
                        run += 1
                    bottoms.append(col[run - 1])
            sh = (x_low, float(np.max(bottoms)) if bottoms else float(ye))
            self._shape[ck] = sh
        return sh

    def build(self, node, scale, ts):
        c = self.cfg
        s = scale
        old = ts.sup_dy_factor
        ts.sup_dy_factor = old * c["script_lift"]            # степені під дахом — трохи нижче
        try:
            body = ts.hlist(node.children[0].children, s, "body")
        finally:
            ts.sup_dy_factor = old
        bx0, bx1, by0, by1 = extent(body, ts.profiles) if body.items else (0.0, body.w, 0.0, 0.5 * s)
        if not c["roof_over_scripts"] and body.items:           # дах — над основними символами (степені можуть стирчати)
            by1 = extent(body, ts.profiles, ("sup", "sub"))[3]
        rec = ts.pick(c["glyph"])
        b = Box(kind="sqrt")
        if rec is None:                                   # немає гліфа — лише дах
            b.add(body, 0.0, 0.0)
            return self._with_roof(b, (bx0, by1 + c["bar_clear"] * s), bx1, s, ts)
        st = rec.step_px
        a = ts.lib.alpha(rec) > 0.35
        rows = np.nonzero(a.any(1))[0]
        ink_bot = (rec.baseline_px - rows.max() - 1) / st
        want_bot = min(by0, 0.0) - c["below"] * s
        # над виразом має бути вся ПЕРЕКЛАДИНА знака (її найнижча точка — на bar_clear над чорнилом виразу),
        # а не найвища точка знака: у деяких ваших «√» висхідний штрих виходить вище перекладини
        bar_low = (rec.baseline_px - self.shape(rec, ts)[1] - 1) / st
        sy = (by1 + c["bar_clear"] * s - want_bot) / max(bar_low - ink_bot, 1e-3)
        sx = float(np.clip(s * c["width"], sy * c["stretch"][0], sy * c["stretch"][1]))
        rad = glyph_box(rec, sx, "radical", sy=sy)
        rad_dy = want_bot - ink_bot * sy
        b.add(rad, 0.0, rad_dy)
        ep = self.exit_point(rec, ts)
        ex, ey = ep.x / st * sx, rad_dy + (rec.baseline_px - ep.y) / st * sy
        if c["body_anchor"] == "tip":
            body_x = max(ex, rad.w * 0.85) + c["gap"] * s - bx0
        else:                                             # впритул до висхідного штриха: на кожній висоті — зазор gap
            Lp, Rp = profile(b, ts.profiles), profile(body, ts.profiles)
            # лише частина знака на висоті виразу: перекладина над ним має НАКРИВАТИ вираз, а не відсувати
            cut = by1 - ts.spacer.geo.cfg["tolerance"]
            hs = Lp.y0 + (np.arange(len(Lp.right)) + 0.5) * Lp.bin
            Lp.left, Lp.right = np.where(hs > cut, np.nan, Lp.left), np.where(hs > cut, np.nan, Lp.right)
            body_x = Lp.width + ts.spacer.geo.box_gap(c["gap"] * s, Lp, 1.0, 0.0, Rp, 1.0, 0.0)
        b.add(body, body_x, 0.0)
        return self._with_roof(b, (ex, ey), max(body_x + bx1, ex), s, ts)

    def _with_roof(self, b: Box, start, body_right: float, s: float, ts) -> Box:
        roof = self.roof.build(start, body_right, s, ts)
        b.add(roof, 0.0, 0.0)
        b.w = max(b.w, roof.w + self.cfg["pad"] * s)
        return b

    def classes(self, node, ts):
        return tuple(self.cfg["classes"])

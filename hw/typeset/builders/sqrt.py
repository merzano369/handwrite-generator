"""⑥ Корінь: ВАШ гліф «√» (засічка, спуск, підйом) + дах над виразом вашою довгою лінією.

Гліф розтягується по висоті під вираз (sy; ширина — як написано, у межах stretch). Дах починається
трохи всередині кінця верхньої перекладини гліфа (overlap), продовжує її напрям і плавно виходить на
горизонталь над виразом (roof_gap над його чорнилом), закінчується за виразом (overhang). Кінець
перекладини гліфа знаходиться автоматично (найправіша точка верхньої смуги чорнила).

Вираз ставиться впритул до висхідного штриха знака (body_anchor: stroke — правий край чорнила знака нижче
гачка перекладини) або після кінця перекладини (tip). Товщина даху — як у перекладини гліфа після
масштабування (roof_width: auto), щоб продовження не було тоншим за сам знак. Степені всередині кореня
трохи нижчі (script_lift), щоб «²» вмістився під дах без надто високого знака.
"""
from __future__ import annotations

import numpy as np

from ..box import Box, StrokeItem
from ..ink import extent, profile
from .base import Builder, glyph_box


class SqrtBuilder(Builder):
    kinds = ("sqrt",)
    section = "sqrt"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._tip = {}
        self._shape = {}

    def shape(self, rec, ts):
        """(правий край чорнила знака нижче гачка, товщина перекладини, найнижча точка перекладини) — px кропу."""
        sh = self._shape.get(rec.id)
        if sh is None:
            a = ts.lib.alpha(rec) > 0.35
            xe, ye, _ = self.tip(rec, ts)
            rows = np.nonzero(a.any(1))[0]
            hook = int(ye + self.cfg["hook_zone"] * (rows.max() - rows.min()))
            low = a[hook:]
            cols = np.nonzero(low.any(0))[0]
            x_low = float(cols.max() + 1) if len(cols) else float(xe)
            # товщина перекладини: біля її кінця (там вона не зливається з висхідним штрихом) —
            # довжина верхнього суцільного відрізка чорнила в кожному стовпчику
            th = []
            for x in range(max(0, int(xe - 0.18 * a.shape[1])), max(1, int(xe - 0.03 * a.shape[1])) + 1):
                col = np.nonzero(a[:, x])[0]
                if len(col):
                    run = 1
                    while run < len(col) and col[run] == col[run - 1] + 1:
                        run += 1
                    th.append(run)
            # найнижча точка перекладини (від верху висхідного штриха до кінця): вона має бути НАД виразом
            bottoms = []
            for x in range(int(x_low), int(xe) + 1):
                col = np.nonzero(a[:, x])[0]
                if len(col):
                    run = 1
                    while run < len(col) and col[run] == col[run - 1] + 1:
                        run += 1
                    bottoms.append(col[run - 1])
            bar_bottom = float(np.max(bottoms)) if bottoms else float(ye)
            sh = (x_low, float(np.median(th)) if th else 4.0, bar_bottom)
            self._shape[rec.id] = sh
        return sh

    def tip(self, rec, ts):
        """Кінець верхньої перекладини гліфа √: (x, y) у px кропу і нахил (вгору +, dy/dx)."""
        t = self._tip.get(rec.id)
        if t is None:
            a = ts.lib.alpha(rec) > 0.35
            rows = np.nonzero(a.any(1))[0]
            r0 = rows.min()
            band = a[r0:r0 + max(3, int(0.18 * a.shape[0]))]
            ys, xs = np.nonzero(band)
            xe = xs.max()
            ye = r0 + ys[xs >= xe - 2].mean()
            sel = xs >= xe - 0.3 * a.shape[1]
            slope = 0.0
            if sel.sum() > 5 and np.ptp(xs[sel]) > 3:
                slope = float(-np.polyfit(xs[sel], r0 + ys[sel], 1)[0])
            t = (float(xe), float(ye), slope)
            self._tip[rec.id] = t
        return t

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
        rec = ts.pick("√")
        b = Box(kind="sqrt")
        if rec is None:                                   # немає гліфа — лише дах
            b.add(body, 0.0, 0.0)
            b.items.append(StrokeItem(((bx0, by1 + c["roof_gap"] * s), (bx1 + c["overhang"] * s, by1 + c["roof_gap"] * s)),
                                      c["roof_width"] * s, c["density"], "sqrt"))
            return b
        st = rec.step_px
        a = ts.lib.alpha(rec) > 0.35
        rows = np.nonzero(a.any(1))[0]
        ink_top, ink_bot = (rec.baseline_px - rows.min()) / st, (rec.baseline_px - rows.max() - 1) / st
        roof_y = by1 + c["roof_gap"] * s
        want_bot = min(by0, 0.0) - c["below"] * s
        # над виразом має бути вся ПЕРЕКЛАДИНА знака (її найнижча точка — на bar_clear над чорнилом виразу),
        # а не найвища точка знака: у деяких ваших «√» висхідний штрих виходить вище перекладини, а при
        # розтягуванні перекладина товстішає й нахиляється
        bar_low = (rec.baseline_px - self.shape(rec, ts)[2] - 1) / st
        sy = (by1 + c["bar_clear"] * s - want_bot) / max(bar_low - ink_bot, 1e-3)
        sx = float(np.clip(s * c["width"], sy * c["stretch"][0], sy * c["stretch"][1]))
        rad = glyph_box(rec, sx, "radical", sy=sy)
        rad_dy = want_bot - ink_bot * sy
        b.add(rad, 0.0, rad_dy)
        xe, ye, slope = self.tip(rec, ts)
        ex, ey = xe / st * sx, rad_dy + (rec.baseline_px - ye) / st * sy
        sl = float(np.clip(slope * sy / max(sx, 1e-6), -0.5, 0.8))
        x_low, bar_px, _ = self.shape(rec, ts)
        if c["body_anchor"] == "tip":
            body_x = max(ex, rad.w * 0.85) + c["gap"] * s - bx0
        else:                                             # впритул до висхідного штриха: на кожній висоті — зазор gap
            Lp, Rp = profile(b, ts.profiles), profile(body, ts.profiles)
            # лише частина знака на висоті виразу: перекладина над ним має НАКРИВАТИ вираз, а не відсувати
            cut = by1 - ts.spacer.geo.cfg["tolerance"]
            hs = Lp.y0 + (np.arange(len(Lp.right)) + 0.5) * Lp.bin
            Lp.left, Lp.right = np.where(hs > cut, np.nan, Lp.left), np.where(hs > cut, np.nan, Lp.right)
            body_x = Lp.width + ts.spacer.geo.box_gap(c["gap"] * s, Lp, 1.0, 0.0, Rp, 1.0, 0.0)
        if c["roof_width"] == "auto":                     # товщина перекладини гліфа після масштабування і компенсації ②
            from ..render import thick_k
            k = thick_k(sx, sy)
            roof_w = float(np.clip(bar_px / st * sy * ts.thick_factor(k) * c["roof_width_scale"],
                                   c["roof_width_min"] * s, c["roof_width_max"] * s))
        else:
            roof_w = float(c["roof_width"]) * s
        b.add(body, body_x, 0.0)
        x_end = max(body_x + bx1, ex) + c["overhang"] * s + ts.rng.uniform(0, c["overhang_jitter"]) * s
        ov = c["overlap"] * s
        top = max(ey, roof_y)
        P0 = np.array([ex - ov, ey - sl * ov])
        P1 = np.array([ex + c["turn"] * 0.4 * s, ey + sl * c["turn"] * 0.4 * s])
        P2 = np.array([ex + c["turn"] * s, top])
        P3 = np.array([min(x_end, ex + c["turn"] * 1.6 * s), top])
        t = np.linspace(0, 1, 16)[:, None]
        bez = ((1 - t) ** 3) * P0 + 3 * ((1 - t) ** 2) * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3
        pts = [tuple(p) for p in bez]
        if x_end > P3[0] + 0.01 * s:
            pts += list(ts.wobbly_line(P3[0], x_end, top, 0.0, c["tilt_sd"], c["bow_sd"], s))[1:]
        b.items.append(StrokeItem(tuple(pts), roof_w, c["density"], "sqrt"))
        b.w = max(b.w, x_end + c["pad"] * s)
        b.h = max(b.h, top + roof_w)
        return b

    def classes(self, node, ts):
        return tuple(self.cfg["classes"])

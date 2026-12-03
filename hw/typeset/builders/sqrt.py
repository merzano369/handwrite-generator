"""⑥ Корінь: ВАШ гліф «√» (засічка, спуск, підйом) + вираз; дах — окремий елемент (roof/, RoofBuilder).

Розмір знака (size):
  natural — знак як написаний (масштаб рядка, без зменшення й сплющування); якщо вираз під ним не вміщається
            (перекладина має бути на bar_clear над чорнилом виразу, низ знака — на below під ним), подовжується
            ЛИШЕ довгий штрих (long_stroke: StretchedGlyphs — рядки з одним штрихом, за напрямком, у якому він
            написаний), засічка внизу й гачок з перекладиною — свого розміру; товщина штриха не змінюється.
            Драбина «√» → «√@2» (TallLadder) — коли в шаблоні з'явиться «√@2», він підхопиться сам.
            Не вміщається під вибраний варіант, але вміщається під інший — береться інший (без розтягування).
            Варіант без довгого штриха (не тягнеться) замінюється іншим варіантом, а якщо таких немає —
            рівномірне збільшення без сплющування (sx = sy).
  fixed   — як було: гліф розтягується по висоті під вираз (sy; ширина — fixed.width, у межах fixed.stretch).
Найнижча точка перекладини — на bar_clear над чорнилом виразу. Вираз ставиться впритул до висхідного штриха знака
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
from dataclasses import replace

from ...core.config import ConfigError
from ...glyph_render.grain import Texture
from .base import Builder, glyph_box


class SqrtBuilder(Builder):
    kinds = ("sqrt",)
    section = "sqrt"

    def __init__(self, cfg, roof: RoofBuilder, stretched=None):
        """stretched — glyphs.stretch.StretchedGlyphs для size: natural (довгий штрих; typeset.stretch ⊕ long_stroke)."""
        super().__init__(cfg)
        self.roof = roof
        self.stretched = stretched
        self._shape = {}
        self.count = 0                                    # номер входження (своя хвиля в кожного розтягнутого знака)
        if cfg["size"] not in ("natural", "fixed"):
            raise ConfigError(f"typeset.sqrt.size={cfg['size']!r} (є: natural, fixed)")
        if cfg["size"] == "natural" and stretched is None:
            raise ConfigError("typeset.sqrt.size: natural потребує розтягування довгого штриха (StretchedGlyphs)")
        self.texture = Texture.from_cfg(cfg["texture"], "typeset.sqrt.texture")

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
        want_bot = min(by0, 0.0) - c["below"] * s
        need_top = by1 + c["bar_clear"] * s
        rec = self.pick(ts, (need_top - want_bot) / s)
        b = Box(kind="sqrt")
        if rec is None:                                   # немає гліфа — лише дах
            b.add(body, 0.0, 0.0)
            return self._with_roof(b, (bx0, need_top), bx1, s, ts)
        if c["size"] == "natural":
            rec, sx, sy, rad_dy = self.natural(rec, s, need_top, want_bot, ts)
        else:
            sx, sy, rad_dy = self.fixed(rec, s, need_top, want_bot, ts)
        st = rec.step_px
        rad = glyph_box(rec, sx, "radical", sy=sy)
        if self.texture is not None:                      # своя текстура знака (менше згладжування, більше зерна)
            rad.items = [replace(it, texture=self.texture) for it in rad.items]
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

    # ------------------------------------------------------------------ розмір ----
    def ink_span(self, rec, ts) -> tuple[float, float]:
        """(низ чорнила, найнижча точка перекладини) над базовою лінією гліфа, кроки (масштаб 1).
        Над виразом має бути вся ПЕРЕКЛАДИНА (а не найвища точка знака: у деяких ваших «√» висхідний штрих
        виходить вище перекладини)."""
        st = rec.step_px
        rows = np.nonzero((ts.lib.alpha(rec) > 0.35).any(1))[0]
        return (rec.baseline_px - rows.max() - 1) / st, (rec.baseline_px - self.shape(rec, ts)[1] - 1) / st

    def pick(self, ts, need: float):
        """Гліф знака: natural — ступінь драбини (√ → √@2, якщо є) за потрібною висотою (кроки, масштаб 1)."""
        key = self.cfg["glyph"]
        if self.cfg["size"] == "natural":
            fam = ts.ladder.family(key)
            if len(fam) > 1:
                rungs = ts.ladder.rungs(fam)
                key = rungs[ts.ladder.choose(rungs, need, self.cfg["switch"])].key
        return ts.pick(key)

    def fixed(self, rec, s, need_top, want_bot, ts):
        """size: fixed — як було: висота під вираз, ширина fixed.width у межах fixed.stretch (sx/sy)."""
        f = self.cfg["fixed"]
        ink_bot, bar_low = self.ink_span(rec, ts)
        sy = (need_top - want_bot) / max(bar_low - ink_bot, 1e-3)
        sx = float(np.clip(s * f["width"], sy * f["stretch"][0], sy * f["stretch"][1]))
        return sx, sy, want_bot - ink_bot * sy

    def natural(self, rec, s, need_top, want_bot, ts):
        """size: natural → (гліф, sx, sy, зсув). Знак у масштабі рядка, на своїй базовій лінії, якщо вираз під ним
        вміщається (інакше зсунутий у межах запасу); не вміщається — подовжується довгий штрих."""
        ink_bot, bar_low = self.ink_span(rec, ts)
        lo, hi = need_top - bar_low * s, want_bot - ink_bot * s   # допустимий зсув: перекладина над виразом, низ під ним
        if lo <= hi:
            return rec, s, s, float(np.clip(0.0, lo, hi))
        for other in ts.lib.variants(rec.key):                    # інший варіант, під який вираз уміщається як є
            if other.id != rec.id:
                ib, bl = self.ink_span(other, ts)
                olo, ohi = need_top - bl * s, want_bot - ib * s
                if olo <= ohi:
                    return other, s, s, float(np.clip(0.0, olo, ohi))
        if lo - hi <= ts.cfg["ladder"]["stretch_min"]:             # бракує дрібниці — не тягнути, низ трохи вище
            return rec, s, s, lo
        span = (need_top - want_bot) / s                          # потрібна висота «низ — перекладина», кроки гліфа
        occ, self.count = self.count, self.count + 1
        for cand in [rec] + [r for r in ts.lib.variants(rec.key) if r.id != rec.id]:
            ib, bl = self.ink_span(cand, ts)                      # інший варіант — своя природна висота
            r2 = self.stretched.make(cand, (span - (bl - ib)) * cand.step_px, occ) if span > bl - ib else None
            if r2 is not None:
                ib2, bl2 = self.ink_span(r2, ts)
                lo2, hi2 = need_top - bl2 * s, want_bot - ib2 * s     # px округлено — лишок до 1 px іде вниз
                return r2, s, s, float(np.clip(0.0, lo2, hi2)) if lo2 <= hi2 else lo2
        k = (need_top - want_bot) / max((bar_low - ink_bot) * s, 1e-6)  # не тягнеться жоден — рівномірно, без сплющування
        return rec, s * k, s * k, want_bot - ink_bot * s * k

    def _with_roof(self, b: Box, start, body_right: float, s: float, ts) -> Box:
        roof = self.roof.build(start, body_right, s, ts)
        b.add(roof, 0.0, 0.0)
        b.w = max(b.w, roof.w + self.cfg["pad"] * s)
        return b

    def classes(self, node, ts):
        return tuple(self.cfg["classes"])

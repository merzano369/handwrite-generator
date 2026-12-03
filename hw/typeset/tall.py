"""⑥ Високий гліф заданої висоти: дужки, що ростуть під вміст, знак інтеграла, риска підстановки.

TallGlyphFitter.fit(rec, lo, hi, sx, mode) → бокс гліфа, чорнило якого накриває висоти [lo, hi] (кроки від
базової лінії), з горизонтальним масштабом sx:
  mode = "zones"   — гліф розтягується лише на прямих ділянках (glyphs/stretch.py), кінці — як написані,
                     масштаб по y = sx (товщина штриха як у звичайних гліфів); немає ділянок або висота менша
                     за природну — рівномірно (як uniform);
  mode = "uniform" — рівномірно по висоті (sy ≠ sx): для прямої риски підстановки це й так непомітно.
TallGlyphFitter.at_least(…) — для size: natural (sizing.py): гліф у своєму розмірі, розтягується (через fit) лише
коли не дотягує до вмісту; не стискає.
"""
from __future__ import annotations

import numpy as np

from ..glyphs.stretch import StretchedGlyphs
from .box import Box
from .builders.base import glyph_box

MODES = ("zones", "uniform")


def ink_rows(lib, rec, threshold: float = 0.3) -> tuple[float, float]:
    """(верх, низ) чорнила гліфа над його базовою лінією, кроки гліфа."""
    a = lib.alpha(rec) > threshold
    rows = np.nonzero(a.any(1))[0]
    if not len(rows):
        return rec.ascent, -rec.descent
    st = rec.step_px
    return (rec.baseline_px - rows.min()) / st, (rec.baseline_px - rows.max() - 1) / st


class TallGlyphFitter:
    def __init__(self, lib, stretched: StretchedGlyphs):
        self.lib = lib
        self.stretched = stretched
        self.count = 0                                      # номер входження високого символу (своя хвиля)

    def natural_sy(self, rec, lo: float, hi: float) -> float:
        """Масштаб, за якого гліф рівномірно накрив би [lo, hi] (від нього рахують ширину sx)."""
        top, bot = ink_rows(self.lib, rec)
        return (hi - lo) / max(top - bot, 1e-3)

    def fit(self, rec, lo: float, hi: float, sx: float, mode: str, role: str = "") -> tuple[Box, float]:
        """(бокс гліфа, зсув його базової лінії) — чорнило від lo до hi."""
        if mode not in MODES:
            raise ValueError(f"typeset: stretch_mode={mode!r} (є: {', '.join(MODES)})")
        want = hi - lo
        if mode == "zones":
            top, bot = ink_rows(self.lib, rec)
            occ, self.count = self.count, self.count + 1
            r2 = self.stretched.make(rec, (want / sx - (top - bot)) * rec.step_px, occ)
            if r2 is not None:
                t2, b2 = ink_rows(self.lib, r2)
                sy = want / max(t2 - b2, 1e-6)              # ≈ sx (поправка на округлення приросту до px)
                return glyph_box(r2, sx, role, sy=sy), lo - b2 * sy
        top, bot = ink_rows(self.lib, rec)
        sy = want / max(top - bot, 1e-3)
        return glyph_box(rec, sx, role, sy=sy), lo - bot * sy

    def at_least(self, rec, scale: float, base_dy: float, span: tuple[float, float] | None, pad: float,
                 min_h: float, mode: str, role: str = "", stretch_min: float = 0.0, shrink: bool = False,
                 free: bool = True, shift: float = 0.0) -> tuple[Box, float]:
        """Гліф у СВОЄМУ розмірі (sx = sy = scale). Не стискає. Усі величини — кроки рядка.
        span — (низ, верх) вмісту, під який росте знак (без запасу), або None; pad — запас над/під вмістом,
        коли знак підганяється під нього; min_h — найменша висота чорнила; shift — зсув знака вгору (завжди).
          * висоти не вистачає більше ніж на stretch_min — розтягнути на різницю (fit: zones — прямі ділянки,
            uniform — рівномірно лише по висоті): чорнило рівно на вміст ± pad (або по центру, якщо min_h більша);
          * shrink=True і гліф вищий за вміст ± pad — пропорційно зменшити до нього (лише для гліфів, нижчого
            ступеня яких немає взагалі, напр. «{@3»);
          * вистачає: free (найнижчий ступінь) — стоїть як літера, базова лінія на base_dy; інакше (вищий ступінь,
            напр. «∫@2») — по центру вмісту. Якщо ж «як літера» знак не накриває вміст (висота збіглася з вмістом,
            а сам вміст стоїть не на лінії, напр. «{@3» системи на три рядки) — теж по центру вмісту."""
        top, bot = ink_rows(self.lib, rec)
        h = (top - bot) * scale
        raw = span[1] - span[0] if span else 0.0
        mid = (span[0] + span[1]) / 2 if span else base_dy + (bot + top) / 2 * scale
        if max(raw, min_h) - h > stretch_min:
            want = max(raw + 2 * pad if span else 0.0, min_h)
            g, dy = self.fit(rec, mid - want / 2, mid + want / 2, scale, mode, role)
            return g, dy + shift
        if shrink and span and h > raw + 2 * pad > 0:
            k = scale * (raw + 2 * pad) / h
            return glyph_box(rec, k, role), mid - (bot + top) / 2 * k + shift
        if not span or (free and self.covers(base_dy, bot * scale, top * scale, span, 2 * pad + stretch_min)):
            return glyph_box(rec, scale, role), base_dy + shift
        return glyph_box(rec, scale, role), mid - (bot + top) / 2 * scale + shift

    @staticmethod
    def covers(dy: float, bot: float, top: float, span: tuple[float, float], tol: float) -> bool:
        """Чорнило [dy + bot, dy + top] накриває вміст span з точністю до tol (кроки)."""
        return dy + bot <= span[0] + tol and dy + top >= span[1] - tol

"""⑥ Високий гліф заданої висоти: дужки, що ростуть під вміст, знак інтеграла, риска підстановки.

TallGlyphFitter.fit(rec, lo, hi, sx, mode) → бокс гліфа, чорнило якого накриває висоти [lo, hi] (кроки від
базової лінії), з горизонтальним масштабом sx:
  mode = "zones"   — гліф розтягується лише на прямих ділянках (glyphs/stretch.py), кінці — як написані,
                     масштаб по y = sx (товщина штриха як у звичайних гліфів); немає ділянок або висота менша
                     за природну — рівномірно (як uniform);
  mode = "uniform" — рівномірно по висоті (sy ≠ sx): для прямої риски підстановки це й так непомітно.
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
            r2 = self.stretched.make(rec, (want / sx - (top - bot)) * rec.step_px)
            if r2 is not None:
                t2, b2 = ink_rows(self.lib, r2)
                sy = want / max(t2 - b2, 1e-6)              # ≈ sx (поправка на округлення приросту до px)
                return glyph_box(r2, sx, role, sy=sy), lo - b2 * sy
        top, bot = ink_rows(self.lib, rec)
        sy = want / max(top - bot, 1e-3)
        return glyph_box(rec, sx, role, sy=sy), lo - bot * sy

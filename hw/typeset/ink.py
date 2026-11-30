"""⑥ Чорнило складеного боксу: межі й профіль (від нього рахуються відступи до/після формули й розміри риски).

Використовує профілі гліфів з ④ (spacing.ink.GlyphInkProfiles) — та сама міра «між чорнилом», що й у тексті.
"""
from __future__ import annotations

import math

import numpy as np

from ..spacing.ink import InkProfile
from .box import Box, GlyphItem, StrokeItem


def _glyph_rows(it: GlyphItem, profiles, bearings: bool = True, fine_bin: float | None = None):
    """Смуги чорнила гліфа в координатах боксу: [(y_низ, y_верх, x_лівий, x_правий)].
    bearings=False — справжній край чорнила (без ручних bearing_l/bearing_r гліфа);
    fine_bin — справжнє чорнило на точній сітці висот (кроки гліфа; ⑥ InkAttacher)."""
    p = profiles.fine(it.rec, fine_bin) if fine_bin else profiles.get(it.rec, bearings)
    if p is None:
        return []
    out = []
    for i, (l, r) in enumerate(zip(p.left, p.right)):
        if not (np.isfinite(l) and np.isfinite(r)):
            continue
        y0 = it.y + (p.y0 + i * p.bin) * it.sy
        out.append((y0, y0 + p.bin * it.sy, it.x + l * it.sx, it.x + r * it.sx))
    return out


def _stroke_rows(st: StrokeItem, step: float = 0.02):
    out = []
    pts = st.pts
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        for k in range(n + 1):
            t = k / n
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            out.append((y - st.width / 2, y + st.width / 2, x - st.width / 2, x + st.width / 2))
    return out


def rows(box: Box, profiles, skip_roles: tuple = (), bearings: bool = True, fine_bin: float | None = None):
    out = []
    for it in box.items:
        if isinstance(it, GlyphItem):
            if it.role not in skip_roles:
                out += _glyph_rows(it, profiles, bearings, fine_bin)
        else:
            out += _stroke_rows(it)
    return out


def extent(box: Box, profiles, skip_roles: tuple = (), bearings: bool = True) -> tuple[float, float, float, float]:
    """(x_лівий, x_правий, y_низ, y_верх) чорнила; порожній бокс — його рамка.
    skip_roles — не враховувати гліфи з цими ролями (напр. степені під дахом кореня).
    bearings=False — справжнє чорнило (без ручних bearings гліфів)."""
    r = rows(box, profiles, skip_roles, bearings)
    if not r and skip_roles:
        r = rows(box, profiles, bearings=bearings)
    if not r:
        return 0.0, box.w, -box.d, box.h
    a = np.array(r)
    return float(a[:, 2].min()), float(a[:, 3].max()), float(a[:, 0].min()), float(a[:, 1].max())


def profile(box: Box, profiles, row_bin: float = 0.025, bearings: bool = True, fine: bool = False) -> InkProfile:
    """Профіль чорнила боксу для ④ Spacer (кроки; x від лівого краю боксу, y над базовою лінією).
    bearings=False — без ручних bearings; fine — справжнє чорнило гліфів на сітці row_bin (⑥ InkAttacher)."""
    r = rows(box, profiles, bearings=bearings, fine_bin=row_bin if fine else None)
    if not r:
        return InkProfile(0.0, row_bin, np.full(1, np.nan), np.full(1, np.nan), box.w)
    a = np.array(r)
    y0 = math.floor(a[:, 0].min() / row_bin) * row_bin
    n = int(math.ceil((a[:, 1].max() - y0) / row_bin)) + 1
    left = np.full(n, np.inf)
    right = np.full(n, -np.inf)
    for lo, hi, xl, xr in r:
        i0, i1 = int((lo - y0) / row_bin), int(math.ceil((hi - y0) / row_bin))
        sl = slice(max(0, i0), min(n, max(i1, i0 + 1)))
        left[sl] = np.minimum(left[sl], xl)
        right[sl] = np.maximum(right[sl], xr)
    left[~np.isfinite(left)] = np.nan
    right[~np.isfinite(right)] = np.nan
    return InkProfile(float(y0), row_bin, left, right, box.w)

"""⑥ Рендер складеної формули (Compound) на сторінці: гліфи з власним масштабом (sx, sy) і штрихи рукою.

Координати боксу (кроки, y вгору) → px сторінки з урахуванням висоти й нахилу лінії зошита в цьому місці.
Штрихи (риска дробу, дах кореня, лінії таблиці) — смуга з вашої довгої лінії (|@2, поверненої на 90°),
вигнута вздовж штриха (той самий механізм, що й лінії з'єднань ③).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from ..joins.stroke import DEFAULTS as STROKE_DEFAULTS, JoinStroke
from ..joins.strips import StripBank
from .box import GlyphItem, StrokeItem
from .handline import HandLine


def glyph_matrix_xy(rec, X: float, Y: float, sx: float, sy: float, angle: float) -> np.ndarray:
    """px гліфа → px сторінки; точка (0, baseline_px) гліфа → (X, Y); sx, sy — px сторінки на px гліфа."""
    c, s = math.cos(angle), math.sin(angle)
    R = np.array([[c, -s], [s, c]])
    M = R @ np.diag([sx, sy])
    off = np.array([X, Y]) - M @ np.array([0.0, rec.baseline_px])
    return np.hstack([M, off[:, None]])


def to_page(geom, line: int, x0_px: float, st: float, bx: float, by: float):
    """Точка боксу (bx, by кроки; y вгору) → px сторінки (лівий край боксу — x0_px на лінії line)."""
    X0 = x0_px + bx * st
    th = geom.angle(line, X0)
    yb = geom.y(line, X0)
    return X0 + by * st * math.sin(th), yb - by * st * math.cos(th), th


class StrokeRenderer:
    """Штрихи формул рукою: смуги з довгих ліній бібліотеки (config/typeset.yaml → strokes); форма, тиск,
    початок і плавне закінчення — HandLine зі стилем свого виду (strokes.styles: frac, sqrt, table, box)."""

    def __init__(self, cfg: dict, lib, gamma: float, edge_px: float):
        self.styles = {k: HandLine(v) for k, v in cfg["styles"].items()}
        sc = copy.deepcopy(STROKE_DEFAULTS)
        sc["texture"].update(mode="strip", strip_blur=cfg["blur"], end_blend=cfg["end_blend"], strip_trim=cfg["trim"])
        self.js = JoinStroke(sc, lib, gamma, edge_px)
        bank = StripBank(lib, cfg["sources"], cfg["trim"])
        if len(bank):
            self.js.strips = bank
            self.js.mode = "strip"
        self.sources = [s.source for s in bank.strips]

    def draw(self, A, pts_px: np.ndarray, width_px: float, density: float, rng, step_px: float, kind: str = "line"):
        style = self.styles.get(kind) or self.styles.get("frac")
        P, w, d = style.build(np.asarray(pts_px, float), width_px, density, step_px, rng)
        if len(P) < 2:
            return
        self.js.draw(A, P, w, d, rng, step_px)


def thick_k(sx: float, sy: float) -> float:
    """Масштаб для компенсації товщини ②: з двох напрямків — ближчий до 1 (нерівномірно розтягнутий знак:
    вертикальні штрихи товщають від sx, горизонтальні від sy — жоден не має стати тоншим за звичайний)."""
    return float(sx if abs(np.log(max(sx, 1e-6))) <= abs(np.log(max(sy, 1e-6))) else sy)


def draw_compound(A, comp, geom, line: int, x0_px: float, text_scale: float, raster, strokes: StrokeRenderer | None,
                  rng):
    st = geom.step(line, x0_px) * text_scale
    for it in comp.box.items:
        if isinstance(it, GlyphItem):
            X, Y, th = to_page(geom, line, x0_px, st, it.x, it.y)
            k = st / it.rec.step_px
            raster.draw(A, it.rec, glyph_matrix_xy(it.rec, X, Y, k * it.sx, k * it.sy, th), edge_px=it.edge_px,
                        thick_k=thick_k(it.sx, it.sy))                   # товщина штриха — як у гліфа рядка
        elif isinstance(it, StrokeItem) and strokes is not None:
            pts = np.array([to_page(geom, line, x0_px, st, x, y)[:2] for x, y in it.pts], float)
            strokes.draw(A, pts, it.width * st, it.density, rng, st, it.kind)

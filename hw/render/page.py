"""Рендер сторінки: гліфи на фоні, чорнило multiply; ⑦ розмиття чорнила як у фото фону (blur, необов'язково).

Колір: кожен піксель фону × (1 − A·(1 − T)), де A — альфа чорнила, T — пропускання чорнила
(виміряне на фото зразків). Так зберігаються світло й текстура паперу фону.
"""
from __future__ import annotations

import math

import numpy as np

from ..glyph_render.raw import GlyphRasterizer, glyph_matrix
from ..layout.simple import Page

DEFAULTS = {
    "transmittance": [0.28, 0.31, 0.53],   # ядро штриха = папір × це (RGB)
    "jpeg_quality": 92,
}


def glyph_transform(geom, line: int, x: float, piece, rec, text_scale: float) -> np.ndarray:
    st = geom.step(line, x) * text_scale
    yb = geom.y(line, x)
    th = geom.angle(line, x)
    off = piece.dy * st
    X, Y = x + off * math.sin(th), yb - off * math.cos(th)
    return glyph_matrix(rec, X, Y, st * piece.scale / rec.step_px, th)


def join_lines(page: Page, text_scale: float, joins) -> list:
    """③ Лінії з'єднання сторінки: [(точки N×2, товщина N, щільність N, rng, крок)] у px сторінки."""
    from ..joins.joiner import entry_for, join_curve
    out = []
    prev = None
    for k, pl in enumerate(page.placed):
        b = pl.box
        if b.join and prev is not None and prev.line == pl.line and prev.box.rec is not None and b.rec is not None:
            pr, cr = prev.box.rec, b.rec
            Mo = glyph_transform(page.geom, prev.line, prev.x, prev.box.piece, pr, text_scale)
            Mi = glyph_transform(page.geom, pl.line, pl.x, b.piece, cr, text_scale)
            en = entry_for(pr, cr)
            pts = join_curve(Mo, pr.exit, Mi, en, joins.cfg, page.geom.angle(pl.line, pl.x))
            so, si = (float(np.sqrt(abs(np.linalg.det(M[:, :2])))) for M in (Mo, Mi))
            step = page.geom.step(pl.line, pl.x) * text_scale
            rng = joins.rng.stream("join_stroke", page.number, k)
            w, d = joins.stroke.profile(pts, pr.exit.width * so, en.width * si, pr.exit.density,
                                        en.density, step, rng)
            out.append((pts, w, d, rng, step))
        prev = pl
    return out


def ink_layer(page: Page, raster: GlyphRasterizer, text_scale: float, shape, joins=None, typeset=None) -> np.ndarray:
    """typeset — об'єкт з .strokes (⑥ StrokeRenderer) і .rng (Rng): штрихи формул; None — формул-боксів немає."""
    from ..typeset.render import draw_compound
    A = np.zeros(shape, np.float32)
    for k, pl in enumerate(page.placed):
        piece = pl.box.piece
        if hasattr(piece, "box") and hasattr(piece, "ink_profile"):          # ⑥ складена формула
            rng = typeset.rng.stream("strokes", page.number, k) if typeset is not None else None
            draw_compound(A, piece, page.geom, pl.line, pl.x, text_scale, raster,
                          typeset.strokes if typeset is not None else None, rng)
            continue
        if pl.box.rec is None:
            continue
        M = glyph_transform(page.geom, pl.line, pl.x, piece, pl.box.rec, text_scale)
        raster.draw(A, pl.box.rec, M, edge_px=getattr(piece, "edge_px", None), thick_k=piece.scale)
    if joins is not None:
        for pts, w, d, rng, step in join_lines(page, text_scale, joins):
            joins.stroke.draw(A, pts, w, d, rng, step)
    return A


def render_page(page: Page, raster: GlyphRasterizer, text_scale: float, ink: dict, joins=None, typeset=None,
                blur=None) -> np.ndarray:
    """joins — об'єкт з .cfg, .stroke (JoinStroke), .rng (Rng); None — без з'єднань.
    blur — ⑦ InkBlur (hw/photo/blur): розмиває альфу чорнила до множення на фон; None — без розмиття."""
    bg = page.geom.image().astype(np.float32)
    A = ink_layer(page, raster, text_scale, bg.shape[:2], joins, typeset)
    if blur is not None:
        A = blur.apply(A, page.geom)
    T = np.array(ink["transmittance"], np.float32)
    out = bg * (1.0 - A[..., None] * (1.0 - T[None, None, :]))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)

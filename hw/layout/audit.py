"""⑥ 6.2a Незалежна перевірка готових сторінок справжнім рендером (python -m hw layout check).

Не той код, що ставить рядки (collide.py — точки й клітинки): тут кожен рядок малюється растеризатором окремо
(як на сторінці), і перевіряються пікселі:
  * зіткнення — піксель чорнила (альфа > threshold) двох різних рядків (до reach_lines ліній один від одного).
    Дозволений дотик (правило автора): піксель лежить у чорнилі ЗВИЧАЙНОГО ТЕКСТУ обох рядків (гліф рядка,
    масштаб 1, без зсуву; без формул і з'єднань), нижче базової лінії верхнього рядка і вище висоти малих літер
    нижнього (геометрія лінії сторінки в цьому стовпчику; обидві межі — з допуском band = layout.collide.min_gap);
  * поза зоною — піксель чорнила поза маскою робочої зони (позначка на полі — окремо, не рахується).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .simple import Page


@dataclass
class PageReport:
    number: int
    clashes: list = field(default_factory=list)       # [(лінія вище, лінія нижче, px, x0, x1, y0, y1)]
    touches: list = field(default_factory=list)       # дозволені дотики хвоста: [(лінія вище, нижче, px)]
    outside_px: int = 0
    outside_box: tuple | None = None

    @property
    def ok(self) -> bool:
        return not self.clashes and self.outside_px == 0


def _layer(page: Page, placed: list, raster, text_scale, shape, joins, typeset) -> np.ndarray:
    from ..render.page import ink_layer
    return ink_layer(Page(page.number, page.geom, placed), raster, text_scale, shape, joins, typeset)


def _is_text(pl) -> bool:
    p = pl.box.piece
    return pl.box.rec is not None and not hasattr(p, "box") and getattr(p, "scale", 1.0) == 1.0 \
        and getattr(p, "dy", 0.0) == 0.0


def audit_page(page: Page, raster, text_scale: float, x_height: float, joins=None, typeset=None,
               threshold: float = 0.1, reach_lines: int = 4, band: float = 0.0) -> PageReport:
    g = page.geom
    shape = (g.H, g.W)
    rep = PageReport(page.number)
    lines = sorted({pl.line for pl in page.placed})
    ink, text = {}, {}
    margin_ink = np.zeros(shape, bool)
    xs = np.arange(g.W, dtype=float)
    for ln in lines:
        own = [pl for pl in page.placed if pl.line == ln]
        body = [pl for pl in own if not pl.margin]
        mg = [pl for pl in own if pl.margin]
        ink[ln] = _layer(page, body, raster, text_scale, shape, joins, typeset) > threshold
        if mg:
            m = _layer(page, mg, raster, text_scale, shape, None, typeset) > threshold
            margin_ink |= m
            ink[ln] |= m
        text[ln] = _layer(page, [pl for pl in own if _is_text(pl)], raster, text_scale, shape, None, None) > threshold
    base = {ln: np.array([g.y(ln, x) for x in xs]) for ln in lines}
    step = {ln: np.array([g.step(ln, x) for x in xs]) * text_scale for ln in lines}
    yy = np.arange(g.H, dtype=float)[:, None]
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            if b - a > reach_lines:
                break
            ov = ink[a] & ink[b]
            if not ov.any():
                continue
            rows, cols = np.nonzero(ov)
            r0, r1 = rows.min(), rows.max() + 1
            c0, c1 = cols.min(), cols.max() + 1
            sub_y = yy[r0:r1]
            below_a = sub_y > (base[a] - band * step[a])[None, c0:c1]                     # нижче базової верхнього
            above_b = sub_y < (base[b] - (x_height - band) * step[b])[None, c0:c1]       # вище малих літер нижнього
            allowed = text[a][r0:r1, c0:c1] & text[b][r0:r1, c0:c1] & below_a & above_b
            o = ov[r0:r1, c0:c1]
            bad = o & ~allowed
            if bad.any():
                br, bc = np.nonzero(bad)
                rep.clashes.append((a, b, int(bad.sum()), int(c0 + bc.min()), int(c0 + bc.max()),
                                    int(r0 + br.min()), int(r0 + br.max())))
            if (o & allowed).any():
                rep.touches.append((a, b, int((o & allowed).sum())))
    z = g.zone() if hasattr(g, "zone") else None
    if z is not None:
        total = np.zeros(shape, bool)
        for m in ink.values():
            total |= m
        out = total & ~z & ~margin_ink
        rep.outside_px = int(out.sum())
        if rep.outside_px:
            r, c = np.nonzero(out)
            rep.outside_box = (int(c.min()), int(c.max()), int(r.min()), int(r.max()))
    return rep


def audit(layout, S) -> list[PageReport]:
    """Усі сторінки верстки (S — pipeline.Setup)."""
    from .collide import measure_x_height
    cc = S.cfg["layout"]["collide"]
    xh = cc["x_height"] if cc["x_height"] is not None else measure_x_height(S.lib, S.spacer.profiles, cc["x_height_keys"])
    return [audit_page(p, S.raster, S.cfg["layout"]["text_scale"], xh, S.joins, S.typeset,
                       reach_lines=cc["reach_lines"], band=cc["min_gap"]) for p in layout.pages]


def format_report(reps: list[PageReport]) -> str:
    out = []
    for r in reps:
        t = sum(n for _, _, n in r.touches)
        head = f"сторінка {r.number}: " + ("OK" if r.ok else "ПОМИЛКИ")
        head += f" (дозволених дотиків хвоста: {len(r.touches)}, {t} px)"
        out.append(head)
        for a, b, n, x0, x1, y0, y1 in r.clashes:
            out.append(f"   зіткнення ліній {a} і {b}: {n} px, x {x0}..{x1}, y {y0}..{y1}")
        if r.outside_px:
            out.append(f"   поза робочою зоною: {r.outside_px} px, x/y {r.outside_box}")
    return "\n".join(out)

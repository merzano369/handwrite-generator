"""⑥ Системи: cases ({ з рядками), \\parts / \\bracket ([ з рядками), \\boxed (рамка).
Config/typeset.yaml → cases, boxed. Таблиць немає: ряд розподілу пишеться рядками «X: …», «P: …».

Рядки — одне під одним з кроком row_step (у вашому почерку рядки системи щільні, ~0,6 кроку), колонки
вирівняні ліворуч з col_gap. Середина системи — на висоті axis над базовою лінією (як риска дробу).
Велика дужка — ваш гліф «{@3» / «[@2», розтягнутий під усю висоту. Рамка — вашою лінією.
"""
from __future__ import annotations

from ..box import Box, StrokeItem
from ..ink import extent
from .base import Builder
from .fences import FenceBuilder


def _grid(rows, scale, ts, c, role):
    """Комірки → бокси, вирівняні в сітку. → (Box без дужок, кількість рядків)."""
    cells = [[ts.hlist(cell.children, scale * c["scale"], role, c.get("edge_px")) for cell in row] for row in rows]
    ncol = max(len(r) for r in cells)
    widths = [0.0] * ncol
    for r in cells:
        for j, cb in enumerate(r):
            widths[j] = max(widths[j], cb.w)
    n = len(cells)
    # базові лінії рядків: крок row_step, але не тісніше, ніж дозволяє чорнило (високий рядок — дріб, корінь)
    ext = []
    for r in cells:
        es = [extent(cb, ts.profiles)[2:] for cb in r if cb.items]
        ext.append((min(e[0] for e in es), max(e[1] for e in es)) if es else (0.0, 0.5 * scale))
    ys = [0.0]
    for i in range(1, n):
        need = -ext[i - 1][0] + ext[i][1] + c["row_gap"] * scale      # низ попереднього + верх наступного
        ys.append(ys[-1] - max(c["row_step"] * scale, need))
    mid = (ys[0] + ys[-1]) / 2
    axis = c["axis"] * scale
    b = Box(kind="grid")
    for i, r in enumerate(cells):
        y = axis + (ys[i] - mid) - c["row_center"] * scale
        x = 0.0
        for j, cb in enumerate(r):
            b.add(cb, x, y)
            x += widths[j] + c["col_gap"] * scale
    return b, widths, n


class CasesBuilder(Builder):
    kinds = ("cases", "bracket")
    section = "cases"

    def __init__(self, cfg, fence_cfg):
        super().__init__(cfg)
        self.fences = FenceBuilder(fence_cfg)

    def build(self, node, scale, ts):
        c = self.cfg
        grid, _, _ = _grid(node.extra["rows"], scale, ts, c, "row")
        gx0, gx1, gy0, gy1 = extent(grid, ts.profiles) if grid.items else (0.0, grid.w, 0.0, 0.5)
        ch = "{" if node.kind == "cases" else "["
        b = Box(kind=node.kind)
        L = self.fences.fence(ch, gy0, gy1, scale, ts, "fence")
        x = 0.0
        if L:
            b.add(L[0], 0.0, L[1])
            x = extent(L[0], ts.profiles)[1] + c["gap"] * scale
        b.add(grid, x - gx0, 0.0)
        if node.kind == "bracket" and c["close_bracket"]:
            x = x - gx0 + gx1 + c["gap"] * scale
            R = self.fences.fence("]", gy0, gy1, scale, ts, "fence")
            if R:
                b.add(R[0], x - extent(R[0], ts.profiles)[0], R[1])
        return b

    def classes(self, node, ts):
        if node.kind == "bracket" and self.cfg["close_bracket"]:
            return "OPEN", "CLOSE"
        return "OPEN", "SYMBOL"


class BoxedBuilder(Builder):
    kinds = ("boxed",)
    section = "boxed"

    def build(self, node, scale, ts):
        c = self.cfg
        body = ts.hlist(node.children[0].children, scale, "body")
        x0, x1, y0, y1 = extent(body, ts.profiles) if body.items else (0.0, body.w, 0.0, 0.5)
        p = c["pad"] * scale
        b = Box(kind="boxed")
        b.add(body, p - x0 + c["line_width"] * scale, 0.0)
        X0, X1, Y0, Y1 = 0.0, p * 2 + (x1 - x0) + 2 * c["line_width"] * scale, y0 - p, y1 + p
        lw, dens = c["line_width"] * scale, c["density"]
        b.items.append(StrokeItem(((X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1), (X0, Y0)), lw, dens, "box"))
        b.w, b.h, b.d = max(b.w, X1), max(b.h, Y1), max(b.d, -Y0)
        return b

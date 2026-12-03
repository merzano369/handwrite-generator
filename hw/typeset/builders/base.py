"""⑥ Спільне для конструкцій: інтерфейс Builder і горизонтальний ряд (hlist) з відступами ④.

Кожна конструкція (дріб, корінь, …) — клас з методом build(node, scale, ts) → Box і своїм розділом
config/typeset.yaml. Typesetter (typesetter.py) лише знаходить потрібний клас за типом вузла.
"""
from __future__ import annotations

from ...markup.mathtree import Node
from ..box import Box, GlyphItem


class Builder:
    kinds: tuple = ()               # типи вузлів дерева, які будує клас
    section: str = ""               # розділ config/typeset.yaml

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def build(self, node: Node, scale: float, ts) -> Box:
        raise NotImplementedError

    # класи для ④ відступів зліва/справа від цієї конструкції
    def classes(self, node: Node, ts) -> tuple[str, str]:
        return "SYMBOL", "SYMBOL"

    # бік сусіднього виразу, під висоту якого росте конструкція (∫ — right, «|ₐᵇ» — left); None — не росте.
    # Typesetter міряє цей вираз (span.OperandSpan) і кладе (низ, верх) у node.extra["span"] (масштаб 1).
    def operand_side(self, node: Node, ts) -> str | None:
        return None


def glyph_box(rec, scale: float, role: str = "", edge_px=None, sy: float | None = None) -> Box:
    """Один гліф: базова лінія гліфа — на базовій лінії боксу, лівий край кропу — x=0."""
    sy = scale if sy is None else sy
    it = GlyphItem(rec, 0.0, 0.0, scale, sy, edge_px, role)
    st = rec.step_px
    return Box(rec.w_px / st * scale, rec.baseline_px / st * sy, (rec.h_px - rec.baseline_px) / st * sy, [it], "glyph")


def empty_box(w: float, h: float = 0.0, d: float = 0.0) -> Box:
    return Box(w, h, d, [], "empty")

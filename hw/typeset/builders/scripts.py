"""⑥ Індекси й степені: x², pᵢ, x²ᵢ (config/typeset.yaml → scripts).

Степінь — дрібніше (scale) і вище (sup_dy, частка кроку від базової лінії); індекс — нижче (sub_dy).
Відступ від основи — за чорнилом основи (gap). edge_px — своя роздільна здатність дрібних гліфів.
Прості випадки в рядку (x^2 у тексті) ставляться без боксу — як гліфи рядка з масштабом і зсувом
(Typesetter.flat_script); тут — складні (дріб у степені, основа з дужками тощо) і всередині формул.
"""
from __future__ import annotations

from ..box import Box
from ..ink import extent
from .base import Builder


class ScriptBuilder(Builder):
    kinds = ("script",)
    section = "scripts"

    def build(self, node, scale, ts):
        c = self.cfg
        base = ts.build(node.children[0], scale)
        b = Box(kind="script")
        b.add(base, 0.0, 0.0)
        bx1 = extent(base, ts.profiles)[1] if base.items else base.w
        x = bx1 + c["gap"] * scale
        for key, dy in (("sup", c["sup_dy"] * ts.sup_dy_factor), ("sub", c["sub_dy"])):
            part = node.extra.get(key)
            if part is None:
                continue
            sc = ts.hlist(part.children, scale * c["scale"], key, c["edge_px"])
            px0 = extent(sc, ts.profiles)[0] if sc.items else 0.0
            b.add(sc, x - px0, dy * scale)
        return b

    def classes(self, node, ts):
        return ts.classes_of(node.children[0])

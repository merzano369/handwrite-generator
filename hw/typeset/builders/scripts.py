"""⑥ Індекси й степені: x², pᵢ, x²ᵢ (config/typeset.yaml → scripts).

Степінь — дрібніше (scale) і вище (sup_dy, частка кроку від базової лінії); індекс — нижче (sub_dy).
Відступ від основи — gap між СПРАВЖНІМ чорнилом основи й степеня (InkAttacher: по смугах висоти, без bearings),
тож степінь з будь-якої букви стоїть однаково, а індекс може підійти під основу, якщо там немає чорнила.
Прості випадки в рядку (x^2 у тексті) ставляться без боксу — як гліфи рядка з масштабом і зсувом
(Typesetter.flat_script, Piece.attach = те саме gap); тут — складні (дріб у степені, основа з дужками тощо).
"""
from __future__ import annotations

from ..box import Box
from .base import Builder


class ScriptBuilder(Builder):
    kinds = ("script",)
    section = "scripts"

    def build(self, node, scale, ts):
        c = self.cfg
        base = ts.build(node.children[0], scale)
        b = Box(kind="script")
        b.add(base, 0.0, 0.0)
        for key, dy in (("sup", c["sup_dy"] * ts.sup_dy_factor), ("sub", c["sub_dy"])):
            part = node.extra.get(key)
            if part is None:
                continue
            sc = ts.hlist(part.children, scale * c["scale"], key, c["edge_px"])
            ov = self.overlap(key, scale)
            b.add(sc, ts.attacher.dx(base, sc, dy * scale, c["gap"] * scale, overlap=ov), dy * scale)
        return b

    def overlap(self, key: str, scale: float) -> float | None:
        """Наскільки степінь (sup) / індекс (sub) може зайти над/під основу (кроки); None — без обмеження."""
        v = self.cfg[f"{key}_overlap"]
        return None if v is None else v * scale

    def classes(self, node, ts):
        return ts.classes_of(node.children[0])

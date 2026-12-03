"""⑥ Приставлення частини формули до сусіда за СПРАВЖНІМ чорнилом: межі інтеграла/підстановки, степені, індекси.

Міра — та сама, що й відступи ④ (InkGeometry.touch: найменший проміжок по смугах висоти, з допуском для косих
штрихів; без спільних смуг — між рамками чорнила), але профілі беруться БЕЗ ручних bearings гліфів: bearings —
це місце біля символу в тексті, а межа чи степінь мають стояти на однаковій відстані від чорнила знака незалежно
від того, яка це буква. Своєї математики тут немає — лише профілі боксів (typeset.ink.profile) і ④ InkGeometry.

Координати — кроки, як у Box: x від лівого краю боксу, y вгору від базової лінії.
"""
from __future__ import annotations

from ..spacing.ink import InkGeometry, InkProfile
from .box import Box
from .ink import extent, profile


class InkAttacher:
    def __init__(self, geo: InkGeometry, profiles):
        self.geo = geo
        self.profiles = profiles

    def profile(self, box: Box) -> InkProfile:
        """Профіль справжнього чорнила боксу (без bearings)."""
        return profile(box, self.profiles, row_bin=self.geo.cfg["row_bin"], bearings=False, fine=True)

    def extent(self, box: Box) -> tuple[float, float, float, float]:
        """(x_лівий, x_правий, y_низ, y_верх) справжнього чорнила; порожній бокс — рамка."""
        return extent(box, self.profiles, bearings=False) if box.items else (0.0, box.w, -box.d, box.h)

    def dx(self, left: Box, right: Box, dy: float, clear: float, left_dy: float = 0.0,
           overlap: float | None = None) -> float:
        """Лівий край right (від лівого краю left), за якого між чорнилом left і right рівно clear.
        right стоїть базовою лінією на висоті dy, left — на left_dy. overlap — див. InkGeometry.box_gap."""
        if not left.items or not right.items:
            return left.w + clear
        L, R = self.profile(left), self.profile(right)
        return left.w + self.geo.box_gap(clear, L, 1.0, left_dy, R, 1.0, dy, weight=1.0, overlap=overlap)

    def center_dx(self, wide: Box, narrow: Box) -> float:
        """Лівий край narrow, за якого центри справжнього чорнила обох боксів збігаються (межі над/під ∑)."""
        a0, a1, _, _ = self.extent(wide)
        b0, b1, _, _ = self.extent(narrow)
        return (a0 + a1) / 2 - (b0 + b1) / 2

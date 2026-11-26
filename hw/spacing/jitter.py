"""④ Маленька випадкова варіація проміжків (рука не ставить символи однаково).

Відхилення ~ нормальне: σ = pct % від проміжку + abs (кроки), обрізане до ±clip·σ.
Окремо для звичайних проміжків (gap), пробілів між словами (word) і прописних пар (cursive — там ще
рідкісний довший проміжок). Можна задати свій pct для класу правого/лівого символу (per_class).
Свій потік випадковості (Rng.stream("spacing")): зміна варіації не змінює вибір гліфів і з'єднання.
"""
from __future__ import annotations

import random


class Jitter:
    def __init__(self, cfg: dict, rng: random.Random):
        self.cfg = cfg
        self.rng = rng

    def _dev(self, value: float, pct: float, abs_: float, clip: float) -> float:
        sd = abs(value) * pct / 100.0 + abs_
        if sd <= 0:
            return 0.0
        d = self.rng.gauss(0.0, sd)
        return max(-clip * sd, min(clip * sd, d))

    def gap(self, value: float, lc: str = "", rc: str = "") -> float:
        c = self.cfg["gap"]
        pct = c["pct"]
        per = c.get("per_class") or {}
        if rc in per:
            pct = per[rc]
        elif lc in per:
            pct = per[lc]
        return value + self._dev(value, pct, c["abs"], c["clip"])

    def word(self, value: float) -> float:
        c = self.cfg["word"]
        return value + self._dev(value, c["pct"], c["abs"], c["clip"])

    def cursive(self, value: float) -> float:
        c = self.cfg["cursive"]
        v = value + self._dev(value, c["pct"], c["abs"], c["clip"])
        if self.rng.random() < c["long_chance"]:
            v += self.rng.uniform(*c["long_extra"])
        return v

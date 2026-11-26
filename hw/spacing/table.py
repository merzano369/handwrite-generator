"""④ Таблиця проміжків «клас лівого | клас правого» → проміжок між чорнилом (кроки лінії).

Пошук (перше знайдене):
  1. пара          «REL|DIGIT»   — точно ці два класи
  2. рядок         «REL|*»       — після цього класу, будь-що праворуч
  3. стовпчик      «*|CLOSE»     — будь-що перед цим класом
  4. default
Потім + кернінг конкретних символів («Г|а»: −0.03), × множник контексту (text/math/script),
× масштаб символів (індекси дрібніші — і проміжки менші).
Кожен результат має «джерело» (яке правило спрацювало) — для прев'ю й налагодження.
"""
from __future__ import annotations

from dataclasses import dataclass

from .classes import ALL


@dataclass(frozen=True)
class GapRule:
    value: float          # кроки (до варіації)
    source: str           # «REL|DIGIT», «REL|*», «*|CLOSE», «default» (+ «+kern»)


class GapTable:
    def __init__(self, cfg: dict):
        self.default = float(cfg["default"])
        self.pairs, self.left, self.right = {}, {}, {}
        for k, v in (cfg.get("table") or {}).items():
            if "|" not in k:
                raise ValueError(f"spacing.table: «{k}» — очікується «ЛІВИЙ|ПРАВИЙ» (класи: {', '.join(ALL)}, або *)")
            l, r = (t.strip() for t in k.split("|", 1))
            for c in (l, r):
                if c != "*" and c not in ALL:
                    raise ValueError(f"spacing.table: «{k}»: невідомий клас {c} (є: {', '.join(ALL)}, *)")
            if l == "*" and r == "*":
                self.default = float(v)
            elif r == "*":
                self.left[l] = float(v)
            elif l == "*":
                self.right[r] = float(v)
            else:
                self.pairs[(l, r)] = float(v)
        self.kerning = {}
        for k, v in (cfg.get("kerning") or {}).items():
            if "|" not in k:
                raise ValueError(f"spacing.kerning: «{k}» — очікується «символ|символ»")
            a, b = k.split("|", 1)
            self.kerning[(a, b)] = float(v)
        self.context_scale = dict(cfg["context_scale"])

    def rule(self, lc: str, rc: str) -> GapRule:
        if (lc, rc) in self.pairs:
            return GapRule(self.pairs[(lc, rc)], f"{lc}|{rc}")
        if lc in self.left:
            return GapRule(self.left[lc], f"{lc}|*")
        if rc in self.right:
            return GapRule(self.right[rc], f"*|{rc}")
        return GapRule(self.default, "default")

    def lookup(self, lc: str, rc: str, lkey: str | None, rkey: str | None, context: str, scale: float) -> GapRule:
        r = self.rule(lc, rc)
        v, src = r.value, r.source
        k = self.kerning.get((lkey, rkey))
        if k is not None:
            v += k
            src += "+kern"
        v *= float(self.context_scale.get(context, 1.0)) * scale
        return GapRule(v, src)

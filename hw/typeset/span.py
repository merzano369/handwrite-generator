"""⑥ Вираз біля високого знака (операнд): під його висоту росте ∫ / риска підстановки.

У дереві формули \\int і \\Big| — окремі вузли без тіла: підінтегральний вираз іде СУСІДНІМИ вузлами того самого
ряду. OperandSpan проходить ряд від знака в його бік (∫ — праворуч, «|ₐᵇ» — ліворуч) до зупинки:
  * символ зі stop (config/typeset.yaml → ladder.stop: «=», «+», «−» …);
  * інший знак, що сам має операнд;
  * кінець ряду.
Висота — об'єднання (низ, верх) чорнила елементів між знаком і зупинкою. Як міряти елемент, вирішує той, хто
складає ряд (Entry.extent): бокс — за справжнім чорнилом, простий символ — за медіаною варіантів (InkHeights),
щоб не вибирати гліф і не витрачати випадковість.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .tall import ink_rows

SIDES = ("left", "right")


class InkHeights:
    """(низ, верх) чорнила символу над базовою лінією: медіана варіантів (кроки, масштаб 1). Кеш за ключем."""

    def __init__(self, lib):
        self.lib = lib
        self._cache: dict[str, tuple[float, float] | None] = {}

    def of(self, key: str) -> tuple[float, float] | None:
        if key not in self._cache:
            vs = self.lib.variants(key)
            if vs:
                tb = np.array([ink_rows(self.lib, r) for r in vs])
                self._cache[key] = (float(np.median(tb[:, 1])), float(np.median(tb[:, 0])))
            else:
                self._cache[key] = None
        return self._cache[key]


@dataclass
class Entry:
    """Елемент ряду для пошуку операнда."""
    key: str                                          # ключ символу / «⟨frac⟩» / « » (пробіл)
    extent: Callable[[], tuple[float, float] | None]  # (низ, верх) чорнила, кроки; None — не враховувати
    side: str | None = None                           # для знака: де його операнд (left/right); інакше None


class OperandSpan:
    def __init__(self, cfg: dict):
        self.stop = set(cfg["stop"])

    def resolve(self, entries: list[Entry]) -> dict[int, tuple[float, float] | None]:
        """{індекс знака: (низ, верх) чорнила його операнда або None — операнда немає}."""
        out = {}
        n = len(entries)
        for i, e in enumerate(entries):
            if e.side is None:
                continue
            if e.side not in SIDES:
                raise ValueError(f"typeset: бік операнда {e.side!r} (є: {', '.join(SIDES)})")
            idx = range(i + 1, n) if e.side == "right" else range(i - 1, -1, -1)
            lo = hi = None
            for j in idx:
                f = entries[j]
                if f.side is not None or f.key in self.stop:
                    break
                ext = f.extent()
                if ext is None:
                    continue
                lo = ext[0] if lo is None else min(lo, ext[0])
                hi = ext[1] if hi is None else max(hi, ext[1])
            out[i] = (lo, hi) if lo is not None else None
        return out

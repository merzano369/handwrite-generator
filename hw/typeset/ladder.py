"""⑥ Драбина високих гліфів: однорядковий знак → дворядковий → … (config/typeset.yaml → ladder).

Ступінь — ключ гліфа з бібліотеки («∫», «∫@2», «(@2», «{@3») і його природна висота чорнила (медіана
варіантів, кроки, масштаб 1). TallLadder лише знаходить ступені й вибирає ступінь під потрібну висоту:
  * нижче за поріг другого ступеня — перший (як написаний; якщо мало — його розтягують, див. sizing.py);
  * поріг ступеня i ≥ 1: switch[i−1] (кроки), якщо задано, інакше його природна висота × (1 − switch_tol).
Про бокси, розтягування й положення знака модуль нічого не знає.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tall import ink_rows


@dataclass(frozen=True)
class Rung:
    key: str            # ключ гліфа: «∫», «∫@2»
    natural: float      # природна висота чорнила (медіана варіантів; кроки, масштаб 1)
    lines: int          # на скільки рядків шаблону написаний


class TallLadder:
    MAX_LINES = 5       # шукати «ch@2» … «ch@5»

    def __init__(self, lib, cfg: dict):
        self.lib = lib
        self.tol = float(cfg["switch_tol"])
        if not 0.0 <= self.tol < 1.0:
            raise ValueError(f"typeset.ladder.switch_tol={self.tol} (має бути від 0 до 1)")
        self._cache: dict[tuple, tuple[Rung, ...]] = {}

    def rungs(self, keys) -> tuple[Rung, ...]:
        """Ступені з keys, що є в бібліотеці НАПРЯМУ (без homoglyphs: «{» → «(» — не фігурна дужка),
        від нижчого до вищого. Ступені мусять зростати за висотою."""
        keys = tuple(keys)
        got = self._cache.get(keys)
        if got is None:
            out = []
            for k in keys:
                vs = self.lib.recs.get(k) or []
                if not vs:
                    continue
                hs = [top - bot for top, bot in (ink_rows(self.lib, r) for r in vs)]
                out.append(Rung(k, float(np.median(hs)), int(vs[0].lines)))
            for a, b in zip(out, out[1:]):
                if b.natural <= a.natural:
                    raise ValueError(f"typeset: ступені драбини мають зростати за висотою: «{a.key}» "
                                     f"({a.natural:.2f}) ≥ «{b.key}» ({b.natural:.2f}) у {list(keys)}")
            got = self._cache[keys] = tuple(out)
        return got

    def family(self, ch: str) -> tuple[str, ...]:
        """Ступені символу без переліку в конфігу: «ch», «ch@2», … (лише наявні напряму)."""
        cand = (ch,) + tuple(f"{ch}@{n}" for n in range(2, self.MAX_LINES + 1))
        return tuple(k for k in cand if self.lib.recs.get(k))

    def thresholds(self, rungs, switch=None) -> list[float]:
        """Поріг (кроки, масштаб 1), з якого береться кожен ступінь; у першого — 0."""
        if switch is not None and len(switch) != len(rungs) - 1:
            raise ValueError(f"typeset: switch {list(switch)} — потрібно {len(rungs) - 1} поріг(и) для "
                             f"{[r.key for r in rungs]}")
        auto = [r.natural * (1.0 - self.tol) for r in rungs[1:]]
        return [0.0] + [float(s) for s in switch] if switch is not None else [0.0] + auto

    def choose(self, rungs, need: float, switch=None) -> int:
        """Індекс найвищого ступеня, поріг якого ≤ need (кроки, масштаб 1)."""
        th = self.thresholds(rungs, switch)
        i = 0
        for j, t in enumerate(th):
            if need >= t:
                i = j
        return i

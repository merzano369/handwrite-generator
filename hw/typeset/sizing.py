"""⑥ Розмір високого знака (∫, риска підстановки, ∑, дужки): size: natural | fixed у розділі знака.

  natural — ваш гліф у СВОЄМУ розмірі (як літери рядка). Вищий ступінь драбини (ladder.py: «∫» → «∫@2») або
            розтягування на різницю — лише коли знак інакше не накриє вираз; стискання немає.
  fixed   — як було до драбини: знак підганяється під задану висоту (розділ fixed: у знака; код — у будівнику).

NaturalSizer — спільна частина для всіх знаків режиму natural; будівники лише кажуть, ЩО накрити (cover),
яка найменша висота (min_h) і де базова лінія знака в природному положенні (base).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .box import Box
from .ladder import Rung, TallLadder
from .tall import TallGlyphFitter

SIZES = ("natural", "fixed")


def check_size_cfg(cfg: dict, section: str) -> None:
    """Перевірка спільних ключів режиму розміру (ValueError з поясненням)."""
    size = cfg.get("size", "natural")
    if size not in SIZES:
        raise ValueError(f"typeset.{section}.size={size!r} (є: {', '.join(SIZES)})")
    sw = cfg.get("switch")
    if sw is not None:
        if not isinstance(sw, (list, tuple)) or not all(isinstance(x, (int, float)) and x > 0 for x in sw):
            raise ValueError(f"typeset.{section}.switch={sw!r}: null або список додатних порогів (кроки)")
        if list(sw) != sorted(sw):
            raise ValueError(f"typeset.{section}.switch={sw!r}: пороги мають зростати")
    for k in ("pad", "margin"):
        if k in cfg and float(cfg[k]) < 0:
            raise ValueError(f"typeset.{section}.{k}={cfg[k]} < 0")
    if size == "fixed" and "fixed" not in cfg:
        raise ValueError(f"typeset.{section}: size: fixed потребує розділу fixed")


@dataclass
class SignFit:
    box: Box            # гліф (масштаб / розтягування вже застосовані)
    dy: float           # базова лінія гліфа над базовою лінією конструкції
    rung: Rung          # який ступінь драбини взято


class NaturalSizer:
    def __init__(self, ladder: TallLadder, fitter: TallGlyphFitter, cfg: dict):
        self.ladder = ladder
        self.fitter = fitter
        self.stretch_min = float(cfg["stretch_min"])
        if self.stretch_min < 0:
            raise ValueError(f"typeset.ladder.stretch_min={self.stretch_min} < 0")

    def place(self, ts, keys, scale: float, span, pad: float, min_h: float, base: Callable, mode: str,
              role: str = "", switch=None, shrink: bool = False, shift: float = 0.0) -> SignFit | None:
        """Знак зі ступенів keys (кроки рядка). span — (низ, верх) вмісту без запасу або None; pad — запас,
        коли знак підганяється під вміст; min_h — найменша висота; base(rec) → базова лінія гліфа в
        природному положенні (як літера); shift — зсув угору. Ступінь вибирається за висотою вмісту (без pad).
        shrink — дозволити пропорційно зменшити НАЙНИЖЧИЙ ступінь (нижчого гліфа в шаблоні немає).
        None — гліфа немає."""
        rungs = self.ladder.rungs(keys)
        if not rungs:
            return None
        need = max(span[1] - span[0] if span else 0.0, min_h)
        i = self.ladder.choose(rungs, need / scale, switch)
        for j in range(i, -1, -1):                     # варіантів вибраного ступеня немає — нижчий
            rec = ts.pick(rungs[j].key, quiet=True)
            if rec is not None:
                box, dy = self.fitter.at_least(rec, scale, base(rec), span, pad, min_h, mode, role,
                                               self.stretch_min * scale, shrink and j == 0, j == 0, shift)
                return SignFit(box, dy, rungs[j])
        return None

"""④ Класи символів для відступів.

Клас визначається за ключем гліфа і контекстом (сусіди, текст/формула/індекс). Усі набори символів —
у config/spacing.yaml (classes), правила контексту вмикаються окремо (rules).

  LETTER   літера (кирилиця, латиниця, грецька)        DIGIT    цифра
  WORD     ціле рукописне слово з банку                 FUNC     функція (sin, ln, arcsin… — слова з банку у формулі)
  REL      знак відношення  = < > ≈ ≤ ≥ ≠ ~ ∈ ⇒ →       BIN      знак дії  + − · × ±
  SLASH    дріб у рядку  /                              PUNCT    розділовий  , ; : . ! ?
  DECIMAL  кома/крапка між цифрами (1,06)               UNARY    унарний мінус/плюс (−x, (−∞)
  OPEN     ( [ {                                        CLOSE    ) ] }
  BAR      |  (модуль)                                  SYMBOL   решта: ∞ √ ∫ % …
"""
from __future__ import annotations

from dataclasses import dataclass

LETTER, DIGIT, WORD, FUNC, REL, BIN, SLASH, PUNCT, DECIMAL, UNARY, OPEN, CLOSE, BAR, SYMBOL = (
    "LETTER", "DIGIT", "WORD", "FUNC", "REL", "BIN", "SLASH", "PUNCT", "DECIMAL", "UNARY", "OPEN", "CLOSE", "BAR", "SYMBOL")
ALL = (LETTER, DIGIT, WORD, FUNC, REL, BIN, SLASH, PUNCT, DECIMAL, UNARY, OPEN, CLOSE, BAR, SYMBOL)

DEFAULTS = {
    "sets": {                         # клас: символи (порядок перевірки — як тут; літери/цифри — за Unicode)
        "REL": "=<>≈≤≥≠~∈∉⇒→",
        "BIN": "+−·×±÷*",
        "SLASH": "/",
        "PUNCT": ",;:.!?",
        "OPEN": "([{",
        "CLOSE": ")]}",
        "BAR": "|",
    },
    "funcs": ["sin", "cos", "tg", "tan", "ctg", "ln", "lg", "log", "exp", "arcsin", "arccos", "arctg",
              "max", "min", "lim"],
    "rules": {
        "decimal": True,              # «,» або «.» між цифрами → DECIMAL
        "unary": True,                # «−»/«+» на початку або після ( = , ; знака дії → UNARY
    },
}


@dataclass(frozen=True)
class Ctx:
    """Контекст пари: text — звичайний текст; math — формула; script — індекс/степінь (масштаб < 1)."""
    name: str


def context(piece) -> str:
    if piece is None:
        return "text"
    if piece.scale < 0.999:
        return "script"
    return "math" if piece.math else "text"


class Classifier:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._map = {}
        for cls, chars in cfg["sets"].items():
            if cls not in ALL:
                raise ValueError(f"spacing.classes.sets: невідомий клас {cls} (є: {', '.join(ALL)})")
            for ch in chars:
                self._map.setdefault(ch, cls)
        self.funcs = set(cfg["funcs"])

    def base(self, key: str | None) -> str:
        """Клас за самим ключем (без контексту)."""
        if not key:
            return SYMBOL
        if key.startswith("w:"):
            w = key[2:].strip(".,:;")
            return FUNC if w in self.funcs else WORD
        if len(key) > 1 and "@" in key:            # багаторядкові: «(@2», «∫@3»
            key = key.split("@")[0]
        if key in self._map:
            return self._map[key]
        if len(key) == 1:
            if key.isdigit():
                return DIGIT
            if key.isalpha():
                return LETTER
        return SYMBOL

    def classify(self, keys: list[str | None]) -> list[str]:
        """Класи для послідовності ключів одного рядка (контекстні правила дивляться на сусідів)."""
        return self.contextual(keys, [self.base(k) for k in keys])

    def contextual(self, keys: list, cls: list[str]) -> list[str]:
        """Контекстні правила поверх базових класів (decimal, unary)."""
        cls = list(cls)
        r = self.cfg["rules"]
        for i, k in enumerate(keys):
            prev = cls[i - 1] if i > 0 else None
            nxt = cls[i + 1] if i + 1 < len(cls) else None
            if r["decimal"] and k in (",", ".") and prev == DIGIT and nxt == DIGIT:
                cls[i] = DECIMAL
            elif r["unary"] and k in ("−", "+", "-") and prev in (None, OPEN, REL, BIN, PUNCT, UNARY, SLASH):
                cls[i] = UNARY
        return cls

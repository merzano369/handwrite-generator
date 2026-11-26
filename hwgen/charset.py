"""Інвентар гліфів: що саме і скільки разів пишеться в аркуші-шаблоні.

Один і той самий список використовують template.py (розкладка клітинок) і extract.py
(зіставлення клітинок із символами), тому змінювати його треба лише тут — а після зміни
перегенерувати template.pdf.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CYR_LOWER = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
CYR_UPPER = "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
LAT_LOWER = "abcdefghiklmnpqrstuvxyz"
LAT_UPPER = "ABCDFMNPX"
DIGITS = "0123456789"
GREEK = "αβγδελμνξπρστφωΦΩ"
# символ → підказка в підписі (щоб не сплутати схожі)
SYMBOLS: list[tuple[str, str]] = [
    ("+", ""), ("−", "мінус"), ("=", ""), ("·", "множ."), (":", ""), (",", "кома"),
    (".", "крапка"), (";", ""), ("!", ""), ("?", ""), ("(", ""), (")", ""), ("[", ""),
    ("]", ""), ("|", ""), ("/", ""), ("≈", ""), ("≤", ""), ("≥", ""), ("<", ""), (">", ""),
    ("≠", ""), ("∞", ""), ("∫", ""), ("∑", ""), ("√", ""), ("∈", ""), ("∉", ""), ("∩", ""),
    ("∪", ""), ("∅", ""), ("⇒", ""), ("~", ""), ("'", "штрих"), ("%", ""), ("–", "тире"),
]
TALL: list[tuple[str, int]] = [("∫", 2), ("{", 3), ("(", 2), (")", 2), ("[", 2), ("]", 2), ("|", 2)]
WORDS: list[str] = [
    "Знайти:", "якщо", "ймов.", "того, що", "відповідає", "тому", "отже", "тобто",
    "варіант", "Дз", "sin", "cos", "arcsin", "ln", "dx", "dt", "M(X)", "D(X)", "F(x)",
    "f(x)", "σ(X)",
    # додатково: дуже часті в зразках короткі слова
    "що", "на", "ф.", "кг", "мм", "Mo", "Me",
]


@dataclass
class GlyphSpec:
    key: str          # ключ, за яким верстальник шукає гліф ("а", "∫@2", "w:якщо")
    label: str        # що надруковано в підписі клітинки
    hint: str         # дрібна підказка (мінус/тире …)
    n: int            # кількість варіантів
    kind: str         # cyr_lower | cyr_upper | lat_lower | lat_upper | digit | greek | symbol | tall | word
    lines: int = 1    # висота клітинки в лініях розлиновки
    width_mm: float = 10.0
    meta: dict = field(default_factory=dict)

    @property
    def safe_id(self) -> str:
        return safe_id(self.key)


def safe_id(key: str) -> str:
    """ASCII-ім'я файлу для ключа гліфа (Windows-безпечне, без колізій регістру)."""
    prefix = ""
    if key.startswith("w:"):
        prefix, key = "w_", key[2:]
    out = []
    for ch in key:
        if ch.isascii() and ch.isalnum():
            # великі латинські позначаємо явно: файлові системи Windows нечутливі до регістру
            out.append(f"^{ch.lower()}" if ch.isupper() else ch)
        elif ch == "@":
            out.append("_h")
        else:
            out.append(f"u{ord(ch):04x}")
    return prefix + "".join(out).replace("^", "-")


def word_width_mm(word: str) -> float:
    # пропис ≈ 3,2 мм на літеру при кроці 7,1 мм, + запас на хвостики й розмах
    return max(18.0, 3.6 * len(word) + 10.0)


def inventory() -> list[GlyphSpec]:
    g: list[GlyphSpec] = []
    for ch in CYR_LOWER:
        g.append(GlyphSpec(ch, ch, "", 4, "cyr_lower", width_mm=13.0))
    for ch in CYR_UPPER:
        g.append(GlyphSpec(ch, ch, "", 3, "cyr_upper", width_mm=12.0))
    for ch in LAT_LOWER:
        g.append(GlyphSpec(ch, ch, "лат.", 3, "lat_lower", width_mm=10.0))
    for ch in LAT_UPPER:
        g.append(GlyphSpec(ch, ch, "лат.", 3, "lat_upper", width_mm=11.0))
    for ch in DIGITS:
        g.append(GlyphSpec(ch, ch, "", 6, "digit", width_mm=9.0))
    for ch in GREEK:
        g.append(GlyphSpec(ch, ch, "", 3, "greek", width_mm=10.0))
    for ch, hint in SYMBOLS:
        g.append(GlyphSpec(ch, ch, hint, 3, "symbol", width_mm=9.0))
    for ch, lines in TALL:
        g.append(GlyphSpec(f"{ch}@{lines}", ch, f"{lines} лінії", 3, "tall", lines=lines,
                           width_mm=11.0 if ch != "{" else 12.0))
    for w in WORDS:
        g.append(GlyphSpec(f"w:{w}", w, "", 3, "word", width_mm=word_width_mm(w)))
    return g


KIND_TITLES = {
    "cyr_lower": "Українські малі (пропис, з хвостиками входу й виходу)",
    "cyr_upper": "Українські великі",
    "lat_lower": "Латиниця малі",
    "lat_upper": "Латиниця великі",
    "digit": "Цифри",
    "greek": "Грецькі літери",
    "symbol": "Символи",
    "tall": "Великі символи (на 2–3 лінії)",
    "word": "Банк слів",
}

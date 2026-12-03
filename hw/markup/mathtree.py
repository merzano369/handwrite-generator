"""Парсер підмножини LaTeX для розмітки розв'язків → дерево вузлів (⑥ typeset).

Перенесено зі старого hwgen/mathparse.py після перевірки на всіх формулах solutions/ (tests/test_stage6.py).

Таблиць немає (\\rowtable — помилка REMOVED): ряд розподілу пишеться рядками «X: …», «P: …».

Підтримується: \\frac, ^, _, \\int, \\sum, \\sqrt, \\left \\right, \\begin{cases}, \\parts,
\\bracket (довільна квадратна дужка з рядками), \\Big|_{}^{}, \\boxed, \\text, \\sin \\cos \\arcsin \\ln …,
символьні команди (\\approx \\le \\infty \\pi \\sigma \\varphi …).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SYMBOLS = {
    "approx": "≈", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "infty": "∞",
    "pi": "π", "sigma": "σ", "varphi": "φ", "phi": "φ", "Phi": "Φ", "alpha": "α", "beta": "β",
    "gamma": "γ", "delta": "δ", "varepsilon": "ε", "epsilon": "ε", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "rho": "ρ", "tau": "τ", "omega": "ω", "Omega": "Ω", "Rightarrow": "⇒", "implies": "⇒",
    "in": "∈", "notin": "∉", "cdot": "·", "times": "·", "sim": "~", "cap": "∩", "cup": "∪",
    "emptyset": "∅", "varnothing": "∅", "pm": "±", "%": "%", "{": "{", "}": "}", "|": "|",
    "lt": "<", "gt": ">", "prime": "'", "ldots": "…", "dots": "…", "to": "→", "mid": "|",
    "lbrace": "{", "rbrace": "}", "lbrack": "[", "rbrack": "]", "Delta": "Δ", "theta": "θ",
}
FUNCS = {"sin", "cos", "tg", "ctg", "tan", "cot", "arcsin", "arccos", "arctg", "ln", "lg", "log", "exp",
         "max", "min", "lim"}
SPACES = {",": 0.08, ";": 0.14, ":": 0.11, "!": -0.05, "quad": 0.5, "qquad": 1.0, " ": 0.14}


@dataclass
class Node:
    kind: str                     # char|group|script|frac|sqrt|bigop|subst|delim|cases|bracket|boxed|text|func|space
    value: object = None          # символ / текст / ширина / назва
    children: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def __repr__(self):
        if self.kind == "char":
            return repr(self.value)
        return f"{self.kind}({self.value!r}, {self.children!r})"


TOKEN_RE = re.compile(r"\\([A-Za-z]+)\*?|\\(.)|(\S)|(\s+)", re.S)


def tokenize(s: str) -> list[tuple[str, str]]:
    out = []
    for m in TOKEN_RE.finditer(s):
        if m.group(1):
            out.append(("cmd", m.group(1)))
        elif m.group(2) is not None:
            c = m.group(2)
            out.append(("rowsep", "\\") if c == "\\" else ("cmd", c))
        elif m.group(3):
            out.append(("ch", m.group(3)))
        # пробіли в математиці ігноруються
    return out


# прибрані команди → пояснення (спільне для обох парсерів: mathtree і inline)
REMOVED = {
    "rowtable": "\\rowtable: таблиці не підтримуються — ряд розподілу пиши рядками «X: 0; 1; …», «P: …»",
}


class ParseError(ValueError):
    pass


class Parser:
    def __init__(self, src: str):
        self.src = src
        self.t = tokenize(src)
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, kind, val=None):
        k, v = self.next()
        if k != kind or (val is not None and v != val):
            raise ParseError(f"очікувалось {val or kind}, а є {v!r} у «{self.src}»")
        return v

    # ------------------------------------------------------------------
    def parse(self) -> Node:
        g = self.parse_list(stop=())
        if self.i < len(self.t):
            raise ParseError(f"зайвий токен {self.peek()[1]!r} у «{self.src}»")
        return g

    def parse_list(self, stop) -> Node:
        items = []
        while True:
            k, v = self.peek()
            if k is None:
                break
            if k == "ch" and v in stop:
                break
            if k == "ch" and v == "&" and "&" in stop:
                break
            if k == "rowsep" and "\\\\" in stop:
                break
            if k == "cmd" and v in ("right", "end") and v in stop:
                break
            atom = self.parse_atom()
            if atom is None:
                continue
            atom = self.parse_scripts(atom)
            items.append(atom)
        return Node("group", children=items)

    def parse_group_arg(self) -> Node:
        k, v = self.peek()
        if k == "ch" and v == "{":
            self.next()
            g = self.parse_list(stop=("}",))
            self.expect("ch", "}")
            return g
        # один токен без дужок: x^2, \frac12
        if k == "ch":
            self.next()
            return Node("group", children=[Node("char", v)])
        atom = self.parse_atom()
        return Node("group", children=[atom] if atom else [])

    def parse_scripts(self, base: Node) -> Node:
        sup = sub = None
        while True:
            k, v = self.peek()
            if k == "ch" and v == "^" and sup is None:
                self.next()
                sup = self.parse_group_arg()
            elif k == "ch" and v == "_" and sub is None:
                self.next()
                sub = self.parse_group_arg()
            elif k == "ch" and v == "'":
                self.next()
                p = Node("char", "'")
                sup = Node("group", children=(sup.children if sup else []) + [p])
            else:
                break
        if sup is None and sub is None:
            return base
        if base.kind in ("bigop", "subst"):
            base.extra["sup"], base.extra["sub"] = sup, sub
            return base
        return Node("script", children=[base], extra=dict(sup=sup, sub=sub))

    def parse_atom(self) -> Node | None:
        k, v = self.next()
        if k == "ch":
            if v == "{":
                g = self.parse_list(stop=("}",))
                self.expect("ch", "}")
                return g
            if v in "^_":
                raise ParseError(f"«{v}» без основи у «{self.src}»")
            if v == "~":
                return Node("char", "~")
            if v == "-":
                return Node("char", "−")
            if v == "*":
                return Node("char", "·")
            return Node("char", v)
        if k == "rowsep":
            raise ParseError(f"\\\\ поза cases/bracket у «{self.src}»")
        # ---- команди
        if v in SPACES:
            return Node("space", SPACES[v])
        if v in SYMBOLS:
            return Node("char", SYMBOLS[v])
        if v in FUNCS:
            return Node("func", v)
        if v in ("frac", "dfrac", "tfrac"):
            return Node("frac", children=[self.parse_group_arg(), self.parse_group_arg()])
        if v == "sqrt":
            return Node("sqrt", children=[self.parse_group_arg()])
        if v in ("int", "sum", "iint"):
            return Node("bigop", "int" if v != "sum" else "sum")
        if v in ("Big", "big", "bigg", "Bigg", "Bigr", "bigr", "Biggr"):
            k2, v2 = self.next()
            if v2 in ("|", "vert"):
                return Node("subst")
            return Node("delim_single", v2)
        if v == "left":
            ld = self._delim_token()
            body = self.parse_list(stop=("right",))
            self.expect("cmd", "right")
            rd = self._delim_token()
            return Node("delim", children=[body], extra=dict(left=ld, right=rd))
        if v == "boxed":
            return Node("boxed", children=[self.parse_group_arg()])
        if v in ("text", "mathrm", "textrm", "mbox"):
            return Node("text", self._raw_group())
        if v == "parts":
            args = [self.parse_group_arg() for _ in range(4)]
            return Node("bracket", "parts", extra=dict(rows=[[args[0], args[1]], [args[2], args[3]]]))
        if v == "bracket":
            self.expect("ch", "{")
            rows = self._rows(stop_close="}")
            self.expect("ch", "}")
            return Node("bracket", "subst", extra=dict(rows=rows))
        if v in REMOVED:
            raise ParseError(f"{REMOVED[v]} у «{self.src}»")
        if v == "begin":
            env = self._raw_group()
            if env != "cases":
                raise ParseError(f"середовище {env} не підтримується")
            rows = self._rows(stop_close=None)
            self.expect("cmd", "end")
            self._raw_group()
            return Node("cases", extra=dict(rows=rows))
        if v in ("displaystyle", "textstyle", "limits", "nolimits", "right", "middle"):
            return None
        raise ParseError(f"невідома команда \\{v} у «{self.src}»")

    def _delim_token(self) -> str:
        k, v = self.next()
        if k == "ch":
            return v
        if k == "cmd":
            return {"{": "{", "}": "}", "|": "|", "lbrace": "{", "rbrace": "}", "vert": "|", "lbrack": "[",
                    "rbrack": "]", "langle": "<", "rangle": ">"}.get(v, ".")
        raise ParseError("очікувався роздільник після \\left/\\right")

    def _raw_group(self) -> str:
        """Сирий текст у {…} (для \\text, \\begin{…}). Беремо з вихідного рядка."""
        # знайти позицію відкриваючої дужки в src за кількістю токенів неможливо — тож відтворюємо з токенів
        self.expect("ch", "{")
        depth, parts = 1, []
        while True:
            k, v = self.next()
            if k is None:
                raise ParseError("незакрита { у \\text")
            if k == "ch" and v == "{":
                depth += 1
            elif k == "ch" and v == "}":
                depth -= 1
                if depth == 0:
                    break
            parts.append(("\\" + v + " ") if k == "cmd" else ("\\\\" if k == "rowsep" else v))
        return "".join(parts)

    def _rows(self, stop_close):
        rows, row = [], []
        stop = ("&", "\\\\", "end") + ((stop_close,) if stop_close else ())
        while True:
            cell = self.parse_list(stop=stop)
            row.append(cell)
            k, v = self.peek()
            if k == "ch" and v == "&":
                self.next()
                continue
            if k == "rowsep":
                self.next()
                rows.append(row)
                row = []
                continue
            break
        if row and any(c.children for c in row):
            rows.append(row)
        return rows


def parse_math(src: str) -> Node:
    return Parser(src).parse()


# \text{…} втрачає пробіли через токенізатор — тому для \text беремо сирий фрагмент окремо
_TEXT_RE = re.compile(r"\\(?:text|mbox|textrm|mathrm)\{([^{}]*)\}")


def protect_text(src: str) -> tuple[str, list[str]]:
    """Замінює \\text{…} на \\text{§N§}, зберігаючи пробіли в окремому списку."""
    saved = []

    def rep(m):
        saved.append(m.group(1))
        return "\\text{§%d§}" % (len(saved) - 1)
    return _TEXT_RE.sub(rep, src), saved

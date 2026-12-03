"""Розмітка рядка → послідовність елементів для верстки (етап 1: усе в один рядок).

Формат рядка (STYLE.md, розділ 12): текст, формули в $…$, директиви @center @right @rightlow @at(0.35).

Етап 1 — без структурної верстки формул: LaTeX розгортається в рядок символів.
  \\frac{a}{b} → a/b (з дужками, якщо частина довша за 1 символ), \\sqrt{x} → √x,
  x^{2} / x_{i} → дрібніший символ зі зсувом угору/вниз, cases/\\parts/\\bracket → рядки через «;».
Справжня верстка формул (дроби, межі інтегралів, дужки на кілька ліній) — етап 6.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .mathtree import REMOVED

DIR_RE = re.compile(r"@(center|rightlow|right|at\(([0-9.]+)\))")

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "varepsilon": "ε", "epsilon": "ε",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "varphi": "φ", "phi": "φ", "omega": "ω", "Phi": "Φ", "Omega": "Ω",
    "infty": "∞", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "approx": "≈",
    "cdot": "·", "times": "·", "Rightarrow": "⇒", "implies": "⇒", "in": "∈", "notin": "∉",
    "cap": "∩", "cup": "∪", "emptyset": "∅", "varnothing": "∅", "sim": "~", "int": "∫", "sum": "∑",
    "%": "%", "{": "(", "}": ")", "pm": "±", "to": "→", "ldots": "…", "cdots": "…", "prime": "'",
}
FUNCS = {"sin", "cos", "tg", "tan", "ctg", "ln", "lg", "log", "exp", "arcsin", "arccos", "arctg", "max", "min", "lim"}
IGNORE = {"left", "right", "Big", "big", "Bigg", "bigg", "displaystyle", "limits", "mathrm", "operatorname", "boxed"}
SPACES = {",": 0.5, ";": 1.0, ":": 1.0, " ": 1.0, "quad": 2.0, "qquad": 3.0, "!": 0.0}
CHAR_MAP = {"-": "−", "*": "·"}

REL = set("=<>≈≤≥≠⇒~∈∉→")
BREAK_AFTER = set("=≈+−⇒")
SCRIPT_SCALE = 0.65
SUP_DY = 0.40
SUB_DY = -0.15


@dataclass
class Piece:
    key: str                  # ключ гліфа: «а», «=», «w:M(X)»
    scale: float = 1.0
    dy: float = 0.0           # зсув угору від базової лінії (кроки × масштаб рядка)
    math: bool = False
    edge_px: float | None = None   # ⑥ своя роздільна здатність (ширина краю, px) — напр. для індексів
    attach: float | None = None    # ⑥ перший гліф степеня/індексу: проміжок до попереднього гліфа — рівно стільки
                                   #   між СПРАВЖНІМ чорнилом (кроки; без bearings і без таблиці відступів)
    attach_overlap: float | None = None   # ⑥ разом з attach: наскільки гліф може зайти лівіше за чорнило основи
                                          #   (кроки; None — без обмеження) — InkGeometry.box_gap(overlap)


@dataclass
class Gap:
    em: float = 1.0           # у одиницях пробілу між словами


@dataclass
class MathChunk:
    """⑥ Формула $…$ без розгортання: її складає typeset (дроби, корені… — у дві поверхи)."""
    src: str


@dataclass
class Part:
    mode: str                 # left | center | right | rightlow | at
    arg: float | None
    items: list = field(default_factory=list)


class MarkupError(ValueError):
    pass


# ---------------------------------------------------------------- рядок ----

def parse_line(line: str, bank: list[str], math_tree: bool = False) -> list[Part]:
    """math_tree — формули лишаються MathChunk (їх складає ⑥ typeset); інакше — розгортаються в рядок (етап 1)."""
    line = unicodedata.normalize("NFC", line)
    parts: list[Part] = []
    cur = Part("left", None)
    for chunk in re.split(r"(\$[^$]*\$)", line):
        if not chunk:
            continue
        if chunk.startswith("$") and chunk.endswith("$") and len(chunk) >= 2:
            if math_tree:
                cur.items.append(MathChunk(chunk[1:-1]))
            else:
                cur.items += math_items(chunk[1:-1], bank)
            continue
        pos = 0
        for m in DIR_RE.finditer(chunk):
            cur.items += text_items(chunk[pos:m.start()], bank)
            if cur.items:
                parts.append(cur)
            name = m.group(1)
            cur = Part("at", float(m.group(2))) if name.startswith("at(") else Part(name, None)
            pos = m.end()
        cur.items += text_items(chunk[pos:], bank)
    if cur.items:
        parts.append(cur)
    for p in parts:
        p.items = _trim_gaps(p.items)
    return [p for p in parts if p.items]


def _trim_gaps(items):
    out = []
    for it in items:
        if isinstance(it, Gap) and (not out or isinstance(out[-1], Gap)):
            if out and isinstance(out[-1], Gap):
                out[-1] = Gap(max(out[-1].em, it.em))
            continue
        out.append(it)
    while out and isinstance(out[-1], Gap):
        out.pop()
    return out


# ----------------------------------------------------------------- текст ----

PUNCT = ".,:;!?()«»"


def _strip(w: str) -> str:
    return "".join(c for c in w if c not in PUNCT)


def text_items(text: str, bank: list[str]) -> list:
    """Текст: слова з банку (цілі рукописні слова) або по літерах. Пробіли → Gap."""
    out: list = []
    words = text.split(" ")
    exact = {w: w for w in bank}
    loose = {_strip(w): w for w in bank if _strip(w) == w}      # без розділових знаків у самому слові банку
    max_n = max((len(w.split()) for w in bank), default=1)
    i = 0
    first = True
    while i < len(words):
        if words[i] == "":
            out.append(Gap())
            i += 1
            continue
        if not first:
            out.append(Gap())
        first = False
        hit = None
        for n in range(min(max_n, len(words) - i), 0, -1):
            cand = " ".join(words[i:i + n])
            if "" in words[i:i + n]:
                continue
            if cand in exact:
                hit = (exact[cand], "", "", n)
                break
            core = cand.strip(PUNCT)
            lead, tail = cand[:len(cand) - len(cand.lstrip(PUNCT))], cand[len(cand.rstrip(PUNCT)):]
            if core in loose:
                hit = (loose[core], lead, tail, n)
                break
        if hit:
            word, lead, tail, n = hit
            out += [Piece(c) for c in lead] + [Piece("w:" + word)] + [Piece(c) for c in tail]
            i += n
        else:
            out += [Piece(CHAR_MAP.get(c, c) if c in "-" else c) for c in words[i]]
            i += 1
    return out


# -------------------------------------------------------------- формули ----

def tokenize(src: str):
    toks, i = [], 0
    while i < len(src):
        c = src[i]
        if c == "\\":
            m = re.match(r"\\([a-zA-Z]+)", src[i:])
            if m:
                toks.append(("cmd", m.group(1)))
                i += len(m.group(0))
            else:
                toks.append(("cmd", src[i + 1] if i + 1 < len(src) else "\\"))
                i += 2
        elif c in "{}^_&":
            toks.append((c, c))
            i += 1
        else:
            toks.append(("ch", c))
            i += 1
    return toks


class _Math:
    def __init__(self, src: str):
        self.t = tokenize(src)
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def group(self, s, dy) -> list:
        """Аргумент команди: {…} або один токен."""
        k, v = self.peek()
        if k == "{":
            self.take()
            out = self.seq(s, dy, stop="}")
            self.take()
            return out
        return self.seq(s, dy, single=True)

    def raw_group(self) -> str:
        k, _ = self.take()
        if k != "{":
            raise MarkupError("очікувалось {")
        depth, start = 1, self.i
        while self.i < len(self.t) and depth:
            kk = self.t[self.i][0]
            depth += (kk == "{") - (kk == "}")
            self.i += 1
        return self.t[start:self.i - 1]

    def seq(self, s=1.0, dy=0.0, stop=None, single=False) -> list:
        out: list = []
        while self.i < len(self.t):
            k, v = self.peek()
            if stop and k == stop:
                break
            if k == "}":
                raise MarkupError("зайва }")
            self.take()
            if k == "ch":
                if v == " ":
                    out.append(Gap())
                else:
                    out.append(Piece(CHAR_MAP.get(v, v), s, dy, True))
            elif k == "{":
                out += self.seq(s, dy, stop="}")
                self.take()
            elif k in "^_":
                sub = self.group(s * SCRIPT_SCALE, dy + (SUP_DY if k == "^" else SUB_DY) * s)
                out += sub
            elif k == "&":
                out.append(Gap())
            elif k == "cmd":
                out += self.command(v, s, dy)
            if single and out:
                break
        return out

    def command(self, name, s, dy) -> list:
        P = lambda c: Piece(c, s, dy, True)
        if name in SYMBOLS:
            return [P(SYMBOLS[name])]
        if name in SPACES:
            return [Gap(SPACES[name])] if SPACES[name] else []
        if name == "\\":
            return [P(";"), Gap()]
        if name in FUNCS:
            return [P(c) for c in name]
        if name in IGNORE:
            return []
        if name == "frac":
            a, b = self.group(s, dy), self.group(s, dy)
            wrap = lambda x: [P("(")] + x + [P(")")] if len([p for p in x if isinstance(p, Piece)]) > 1 else x
            return wrap(a) + [P("/")] + wrap(b)
        if name == "sqrt":
            a = self.group(s, dy)
            return [P("√")] + ([P("(")] + a + [P(")")] if len(a) > 1 else a)
        if name == "text":
            toks = self.raw_group()
            txt = "".join(v for k, v in toks if k == "ch")
            return [Piece(p.key, s, dy, False) if isinstance(p, Piece) else p for p in text_items(txt, [])]
        if name == "begin":
            env = "".join(v for _, v in self.raw_group())
            body = []
            while self.i < len(self.t) and not (self.peek() == ("cmd", "end")):
                body += self.seq(s, dy, single=True)
            self.take()
            self.raw_group()
            if env == "cases":
                return [P("{")] + body
            return body
        if name in ("parts",):
            args = [self.group(s, dy) for _ in range(4)]
            return [P("[")] + args[0] + [P(","), Gap()] + args[1] + [P(";"), Gap()] + args[2] + [P(","), Gap()] + args[3] + [P("]")]
        if name == "bracket":
            return [P("[")] + self.group(s, dy) + [P("]")]
        if name in REMOVED:
            raise MarkupError(REMOVED[name])
        raise MarkupError(f"невідома команда \\{name}")


def math_items(src: str, bank: list[str]) -> list:
    items = _Math(src).seq()
    return _match_math_words(items, bank)


def _match_math_words(items: list, bank: list[str]) -> list:
    """Слова банку у формулах: M(X), D(X), F(x), dx, sin … — якщо всі символи одного розміру/рівня."""
    words = sorted((w for w in bank if " " not in w and not any("а" <= c.lower() <= "я" or c in "іїєґ" for c in w)),
                   key=len, reverse=True)
    out, i = [], 0
    while i < len(items):
        hit = None
        for w in words:
            seg = items[i:i + len(w)]
            if (len(seg) == len(w) and all(isinstance(p, Piece) and p.key == c for p, c in zip(seg, w))
                    and len({(p.scale, p.dy) for p in seg}) == 1):
                nxt = items[i + len(w)] if i + len(w) < len(items) else None
                prv = items[i - 1] if i else None
                if w.isalpha() and ((isinstance(nxt, Piece) and nxt.key.isalpha() and nxt.dy == seg[0].dy)
                                    or (isinstance(prv, Piece) and prv.key.isalpha() and prv.dy == seg[0].dy)):
                    continue
                hit = w
                break
        if hit:
            p = items[i]
            out.append(Piece("w:" + hit, p.scale, p.dy, True))
            i += len(hit)
        else:
            out.append(items[i])
            i += 1
    return out

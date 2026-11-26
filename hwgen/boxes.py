"""Box-модель верстальника (як у TeX): кожен бокс має ширину w, висоту h над базовою лінією
й глибину d під нею. Одиниця — 1 крок ліній розлиновки; y напрямлено ВГОРУ.

Вміст боксу:
  GItem — розміщений гліф (лівий край, базова лінія, масштаби sx/sy);
  SItem — рукописний штрих (риска дробу, рамка, лінія кореня, з'єднання літер, таблиця).

Верхній рівень рядка — список «атомів» (Atom): переносити можна лише між ними, і лише після
знаків з layout.break_after (знак повторюється на початку нового рядка) або на пробілах тексту.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .glyphs import GlyphSet, GlyphVar
from .mathparse import Node, parse_math, protect_text

REL = set("=<>≈≤≥≠⇒~∈∉→")
BIN = set("+−±·")
PUNCT = set(",;")
OPEN = set("([")
CLOSE = set(")]")
CYR_LOWER = set("абвгґдеєжзиіїйклмнопрстуфхцчшщьюя")


@dataclass
class GItem:
    g: GlyphVar
    x: float
    y: float
    sx: float
    sy: float
    nojit: bool = False      # без випадкового повороту/масштабу/зсуву (стик гліфа зі штрихом)

    def moved(self, dx, dy):
        return GItem(self.g, self.x + dx, self.y + dy, self.sx, self.sy, self.nojit)


@dataclass
class SItem:
    pts: list
    width: float = 1.0      # множник товщини пера
    kind: str = "line"

    def moved(self, dx, dy):
        return SItem([(x + dx, y + dy) for x, y in self.pts], self.width, self.kind)


@dataclass
class Box:
    w: float = 0.0
    h: float = 0.0
    d: float = 0.0
    items: list = field(default_factory=list)

    def add(self, other: "Box", dx: float, dy: float):
        self.items.extend(it.moved(dx, dy) for it in other.items)
        self.w = max(self.w, dx + other.w)
        self.h = max(self.h, dy + other.h)
        self.d = max(self.d, -dy + other.d)


@dataclass
class Atom:
    box: Box
    cls: str = "ord"          # ord|rel|bin|punct|open|close|space|text|dir
    gap: float = 0.0          # проміжок перед атомом
    brk: str | None = None    # перенос після атома (символ для повтору) / " " для пробілу
    value: object = None      # для директив


def hpack(atoms: list[Atom]) -> Box:
    b = Box()
    x = 0.0
    for i, a in enumerate(atoms):
        if a.cls == "dir":
            continue
        x += a.gap if i else 0.0
        b.add(a.box, x, 0.0)
        x += a.box.w
    b.w = max(b.w, x)
    return b


class Typesetter:
    def __init__(self, glyphs: GlyphSet, cfg: dict, rng: random.Random):
        self.G = glyphs
        self.L = cfg["layout"]
        self.H = cfg["hand"]
        self.rng = rng
        self.bank = sorted((k[2:] for k in glyphs.vars if k.startswith("w:")), key=lambda w: -len(w.split()))
        self.math_words = sorted((w for w in self.bank if " " not in w and not any(c in CYR_LOWER or c.lower() in CYR_LOWER for c in w)
                                  and w not in ("sin", "cos", "arcsin", "ln")), key=len, reverse=True)
        self._frac_depth = 0
        self._texts: list[str] = []

    # ------------------------------------------------------------ допоміжні ----
    def jit(self, v: float) -> float:
        p = self.H["spacing_pct"] / 100.0
        return v * (1 + self.rng.uniform(-p, p))

    def glyph_box(self, key: str, s: float) -> Box | None:
        g = self.G.pick(key)
        if g is None:
            return None
        return Box(g.width * s, g.ascent * s, g.descent * s, [GItem(g, 0.0, 0.0, s, s)])

    def stretch(self, key: str, lo: float, hi: float, min_sx: float = 0.45, max_sx: float = 1.25) -> Box | None:
        """Гліф, розтягнутий по вертикалі на [lo, hi] (відносно базової лінії)."""
        g = self.G.pick(key)
        if g is None:
            return None
        sy = (hi - lo) / (g.ascent + g.descent)
        sx = min(max(sy, min_sx), max_sx)
        y = lo + g.descent * sy  # базова лінія гліфа
        return Box(g.width * sx, hi, -lo, [GItem(g, 0.0, y, sx, sy)])

    def space(self, w: float) -> Box:
        return Box(w, 0, 0)

    # -------------------------------------------------------------- текст ----
    def text_atoms(self, text: str, s: float = 1.0) -> list[Atom]:
        """Звичайний текст (пропис). Слова шукаються в банку без розділових знаків (NFC);
        знаки «:», «,», «.» … додаються окремими гліфами. Решта слів складається з літер."""
        import unicodedata
        from .glyphs import PUNCT, norm_word
        text = unicodedata.normalize("NFC", text)
        words = text.split(" ")
        atoms: list[Atom] = []
        i = 0
        lead_space = text.startswith(" ")
        if lead_space and text.strip():
            atoms.append(Atom(self.space(0), "space", gap=0.0, brk=" "))
        bank = self.G.bank_map
        max_n = max((len(k.split()) for k in bank), default=1)
        while i < len(words):
            w = words[i]
            if w == "":
                i += 1
                continue
            matched = None
            for n in range(min(max_n, len(words) - i), 0, -1):
                cand = words[i:i + n]
                if any(c == "" for c in cand):
                    continue
                key = norm_word(" ".join(cand))
                if key and key in bank:
                    matched = (bank[key], n)
                    break
            gap = self.L["word_space"] * s if (atoms or lead_space) else 0.0
            if atoms and atoms[-1].cls == "space" and len(atoms) == 1:
                gap = self.L["word_space"] * s
            if atoms and atoms[-1].cls != "space":
                atoms.append(Atom(self.space(0), "space", gap=0.0, brk=" "))
            raw = " ".join(words[i:i + (matched[1] if matched else 1)])
            if raw.strip(PUNCT) == "":          # лише розділові знаки — кожен рівно один раз
                lead, tail = "", raw
            else:
                lead = raw[:len(raw) - len(raw.lstrip(PUNCT))]
                tail = raw[len(raw.rstrip(PUNCT)):]
            bb = Box()
            x = 0.0
            for ch in lead:
                gb = self.glyph_box(ch, s)
                if gb:
                    bb.add(gb, x, 0)
                    x += gb.w + self.jit(self.L["gap"]) * s
            if matched:
                core = self.glyph_box(matched[0], s)
                src = "bank"
            elif raw.strip(PUNCT):
                core = self.word_box(raw.strip(PUNCT), s)
                src = "composed"
            else:
                core, src = None, "punct"
            if core is not None:
                bb.add(core, x, 0)
                x += core.w
            if matched and core is not None and core.items and getattr(core.items[0].g, "kept_tail", "") and tail[:1] == core.items[0].g.kept_tail:
                tail = tail[1:]                  # знак уже є в гліфі слова
            for ch in tail:
                gb = self.glyph_box(ch, s)
                if gb:
                    x += self.jit(self.L["gap"]) * s
                    bb.add(gb, x, 0)
                    x += gb.w
            bb.w = x
            at = Atom(bb, "text", gap=gap if src != "punct" else self.jit(self.L["gap"]) * s)
            if src != "punct":
                at.word_src = src
            atoms.append(at)
            i += matched[1] if matched else 1
        if text.endswith(" ") and atoms:
            atoms.append(Atom(self.space(0), "space", gap=self.L["word_space"] * s, brk=" "))
        return atoms

    def word_box(self, word: str, s: float) -> Box:
        b = Box()
        x = 0.0
        prev: GlyphVar | None = None
        prev_x = 0.0
        prev_dy = 0.0
        for ch in word:
            if ch == " ":
                x += self.L["word_space"] * s
                prev = None
                continue
            g = self.G.pick(ch)
            if g is None:
                x += 0.3 * s
                prev = None
                continue
            dy = 0.0
            if ch in CYR_LOWER and prev is not None and prev.exit and g.entry:
                gx, dy, conn = self._join(prev, prev_x, prev_dy, g, s)
                if conn:
                    b.items.append(conn)
            else:
                gx = x + (self.jit(self.L["gap"]) * s if b.items else 0.0)
            b.items.append(GItem(g, gx, dy, s, s))
            b.h = max(b.h, dy + g.ascent * s)
            b.d = max(b.d, -dy + g.descent * s)
            x = gx + g.width * s
            prev, prev_x, prev_dy = (g if ch in CYR_LOWER else None), gx, dy
        b.w = x
        return b

    def _join(self, prev: GlyphVar, prev_x: float, prev_dy: float, g: GlyphVar, s: float):
        """З'єднання прописних літер: точка входу наступної літери ставиться в точку виходу
        попередньої (обидві — у нижній смузі, де закінчуються хвостики). Невелику різницю висот
        компенсуємо зсувом літери (≤ connect_max_dy) і коротким штрихом; якщо різниця велика —
        лишаємо маленький проміжок (як відрив ручки), а не малюємо довгу «зигзагу»."""
        ex = prev_x + prev.exit[0] * s
        ey = prev_dy + prev.exit[1] * s
        need = ey - g.entry[1] * s
        lim = self.L["connect_max_dy"] * s
        dy = max(-lim, min(lim, need))
        rem = need - dy
        if abs(rem) <= 0.10 * s:
            gx = ex - g.entry[0] * s - 0.012 * s + 0.3 * abs(rem)
            ent = (gx + g.entry[0] * s, dy + g.entry[1] * s)
            conn = SItem([(ex, ey), ent], 0.85, "connect") if math.hypot(ent[0] - ex, ent[1] - ey) > 0.015 * s else None
            return gx, dy, conn
        gx = ex - g.entry[0] * s + 0.05 * s
        return gx, dy, None

    # ---------------------------------------------------------- математика ----
    def math_atoms(self, src: str, s: float = 1.0) -> list[Atom]:
        src2, self._texts = protect_text(src)
        node = parse_math(src2)
        atoms = self.list_atoms(node.children, s, top=True)
        if atoms and atoms[0].brk:      # «≈90,5 %» — не переносити одразу після першого знака
            atoms[0].brk = None
        return atoms

    def math_box(self, node: Node, s: float) -> Box:
        kids = node.children if node.kind == "group" else [node]
        return hpack(self.list_atoms(kids, s, top=False))

    def list_atoms(self, nodes: list[Node], s: float, top: bool) -> list[Atom]:
        """Послідовність вузлів → атоми з проміжками між ними (класи як у TeX)."""
        out: list[Atom] = []
        i = 0
        while i < len(nodes):
            n = nodes[i]
            # автоматичні дужки, що ростуть під дроби/інтеграли: ( … ) , [ … ]
            if _is_char(n, OPEN):
                j = _match_close(nodes, i)
                if j is not None:
                    inner = self.list_atoms(nodes[i + 1:j], s, top)
                    ib = hpack(inner)
                    # ростуть лише навколо «структурно» високого вмісту: дроби, інтеграли, системи…
                    if any(getattr(x_, "tall", False) for x_ in inner) or ib.h > 1.2 * s or ib.d > 0.5 * s:
                        out.extend(self.delim_wrap(_char_of(n), _char_of(nodes[j]), inner, ib, s,
                                                   close_node=nodes[j]))
                        i = j + 1
                        continue
            if n.kind == "delim":
                inner = self.list_atoms(n.children[0].children, s, top)
                out.extend(self.delim_wrap(n.extra["left"], n.extra["right"], inner, hpack(inner), s))
                i += 1
                continue
            if n.kind == "script" and n.children[0].kind == "delim":
                d = n.children[0]
                inner = self.list_atoms(d.children[0].children, s, top)
                out.extend(self.delim_wrap(d.extra["left"], d.extra["right"], inner, hpack(inner), s,
                                           close_node=n))
                i += 1
                continue
            # слово з банку всередині формули: M(X), D(X), F(x), dx, dt …
            mw = self._match_math_word(nodes, i)
            if mw:
                word, ln = mw
                b = self.glyph_box("w:" + word, s)
                last = nodes[i + ln - 1]
                if last.kind == "script":
                    b = self.attach_scripts(b, last.extra.get("sup"), last.extra.get("sub"), s)
                a_ = Atom(b, "ord")
                a_.word_src = "bank"
                out.append(a_)
                i += ln
                continue
            a = self.atom(n, s)
            if (n.kind == "char" and n.value == "," and i > 0 and i + 1 < len(nodes)
                    and _char_of(nodes[i - 1]) and _char_of(nodes[i - 1]).isdigit()
                    and _char_of(nodes[i + 1]) and _char_of(nodes[i + 1]).isdigit()):
                a._decimal = True
            elif top and n.kind == "char" and n.value in ",;":
                a.brk = " "      # «σ=7, δ=5» — можна перенести після коми (без повтору)
            out.append(a)
            i += 1
        self._spacing(out, s)
        return out

    def _match_math_word(self, nodes, i):
        for word in self.math_words:
            n = len(word)
            if i + n > len(nodes):
                continue
            ok = True
            for k, ch in enumerate(word):
                nd = nodes[i + k]
                # скрипт дозволено лише на останньому символі (напр. (M(X))^2 — ні, M(X)^2 — так)
                c = nd.value if nd.kind == "char" else (_char_of(nd) if (nd.kind == "script" and k == n - 1) else None)
                if c != ch:
                    ok = False
                    break
            if ok:
                # не відривати від слова: «dx» не брати з «dxy», «M(X)» — з «M(X^2)» (там X — скрипт, не збіг)
                if i + n < len(nodes) and word.isalpha() and _char_of(nodes[i + n]) and _char_of(nodes[i + n]).isalpha():
                    continue
                if i > 0 and word.isalpha() and _char_of(nodes[i - 1]) and _char_of(nodes[i - 1]).isalpha():
                    continue
                return word, n
        return None

    def delim_wrap(self, l: str, r: str, inner: list[Atom], ib: Box, s: float, close_node=None) -> list[Atom]:
        lo = min(-0.22 * s, -ib.d - 0.06 * s)
        hi = max(0.8 * s, ib.h + 0.06 * s)
        tall = hi - lo > 1.15 * s
        res = []
        if l != ".":
            lb = self.stretch(f"{l}@2" if tall else l, lo, hi) or self.stretch(l, lo, hi)
            if lb:
                res.append(Atom(lb, "open"))
        res.extend(inner)
        if r != ".":
            rb = self.stretch(f"{r}@2" if tall else r, lo, hi) or self.stretch(r, lo, hi)
            if rb:
                if close_node is not None and close_node.kind == "script":
                    rb = self.attach_scripts(rb, close_node.extra.get("sup"), close_node.extra.get("sub"), s)
                res.append(Atom(rb, "close"))
        return res

    def _spacing(self, atoms: list[Atom], s: float):
        L = self.L
        prev = None
        for k, a in enumerate(atoms):
            if a.cls == "bin" and (prev is None or prev.cls in ("rel", "bin", "open", "punct")):
                a.cls = "ord"   # унарний мінус
                a.brk = None
            if k == 0:
                a.gap = 0.0
                prev = a
                continue
            g = self.jit(L["gap"]) * s
            if a.cls == "rel" or prev.cls == "rel":
                g = self.jit(L["rel_space"]) * s
            elif a.cls == "bin" or prev.cls == "bin":
                g = self.jit(L["bin_space"]) * s
            elif prev.cls == "punct":
                g = 0.0 if getattr(prev, "_decimal", False) else self.jit(L["punct_space"]) * s
            elif prev.cls == "func":
                g = self.jit(L["func_space"]) * s
            if a.cls == "punct" and getattr(a, "_decimal", False):
                g = self.jit(L["gap"]) * s * 0.5
            a.gap = g
            prev = a
        # десяткова кома: між цифрами — без пробілу
        for k in range(1, len(atoms) - 1):
            a = atoms[k]
            if getattr(a, "_decimal", False):
                atoms[k + 1].gap = self.jit(L["gap"]) * s * 0.6

    def atom(self, n: Node, s: float) -> Atom:
        k = n.kind
        if k == "char":
            c = n.value
            if c in "()[]|":
                # у зразках звичайні дужки й модульні риски — від трохи нижче лінії до висоти великих літер
                lo, hi = self.L.get("paren_lo", -0.15) * s, self.L.get("paren_hi", 0.8) * s
                g0 = self.G.resolve(c)
                b = None
                if g0 is not None:
                    gv = self.G.vars[g0[0]][0]
                    if gv.ascent + gv.descent < (hi - lo) * 0.95:
                        b = self.stretch(c, lo, hi, min_sx=0.85, max_sx=1.15)
                b = b or self.glyph_box(c, s) or self.fallback_char(c, s)
            else:
                b = self.glyph_box(c, s) or self.fallback_char(c, s)
            cls = ("rel" if c in REL else "bin" if c in BIN else "punct" if c in PUNCT else
                   "open" if c in OPEN else "close" if c in CLOSE else "ord")
            brk = c if (cls in ("rel", "bin") and c in self.L["break_after"]) else None
            return Atom(b, cls, brk=brk)
        if k == "group":
            return Atom(self.math_box(n, s), "ord")
        if k == "space":
            return Atom(self.space(n.value * s), "ord")
        if k == "func":
            gb = self.glyph_box("w:" + n.value, s)
            a = Atom(gb or self.word_box(n.value, s), "func")
            a.word_src = "bank" if gb else "composed"
            return a
        if k == "text":
            txt = n.value
            if txt.startswith("§") and txt.endswith("§"):
                txt = self._texts[int(txt.strip("§"))]
            return Atom(hpack(self.text_atoms(txt, s)), "ord")
        if k == "script":
            base = self.atom(n.children[0], s)
            base.box = self.attach_scripts(base.box, n.extra.get("sup"), n.extra.get("sub"), s,
                                           base_node=n.children[0])
            if base.box.h > 1.0 * s:
                base.tall = True
            return base
        if k == "frac":
            return _tall(Atom(self.frac(n, s), "ord"))
        if k == "sqrt":
            b = self.sqrt(n, s)
            return _tall(Atom(b, "ord")) if b.h > 1.0 * s else Atom(b, "ord")
        if k == "bigop":
            return _tall(Atom(self.bigop(n, s), "op"))
        if k == "subst":
            return _tall(Atom(self.subst(n, s), "close"))
        if k == "cases":
            return _tall(Atom(self.cases(n, s), "ord"))
        if k == "bracket":
            return _tall(Atom(self.bracket(n, s), "ord"))
        if k == "boxed":
            return _tall(Atom(self.boxed(n, s), "ord"))
        if k == "table":
            return _tall(Atom(self.table(n, s), "ord"))
        if k == "delim_single":
            return Atom(self.stretch(f"{n.value}@2", -0.3 * s, 1.0 * s) or self.space(0.2 * s), "ord")
        if k == "delim":
            inner = self.list_atoms(n.children[0].children, s, False)
            return Atom(hpack(self.delim_wrap(n.extra["left"], n.extra["right"], inner, hpack(inner), s)), "ord")
        raise ValueError(f"невідомий вузол {k}")

    def fallback_char(self, c: str, s: float) -> Box:
        if c == "±":
            b = self.glyph_box("+", s)
            if b:
                b.items.append(SItem([(0.05 * s, -0.05 * s), (b.w - 0.05 * s, -0.05 * s)], 1.0))
                return b
        if c == "…":
            dots = [self.glyph_box(".", s) for _ in range(3)]
            bb = Box()
            x = 0.0
            for d in dots:
                if d:
                    bb.add(d, x, 0)
                    x += d.w + 0.02 * s
            return bb
        if c == "→":
            w = 0.5 * s
            return Box(w, 0.4 * s, 0, [SItem([(0, 0.25 * s), (w, 0.25 * s)]), SItem([(w - 0.12 * s, 0.33 * s), (w, 0.25 * s), (w - 0.12 * s, 0.17 * s)])])
        return self.space(0.3 * s)

    # --- конструкції ---------------------------------------------------------
    def attach_scripts(self, base: Box, sup, sub, s: float, base_node: Node | None = None) -> Box:
        L = self.L
        ss = s * L["script_scale"]
        b = Box()
        b.add(base, 0, 0)
        tall = base.h > 0.95 * s
        x = base.w + 0.01 * s
        if sup is not None and sup.children:
            sb = self.math_box(sup, ss)
            only_prime = all(c.kind == "char" and c.value == "'" for c in sup.children)
            up = (base.h - 0.35 * sb.h) if tall else L["script_up"] * s
            if only_prime:
                up = 0.45 * s
            b.add(sb, x, up)
        if sub is not None and sub.children:
            sb = self.math_box(sub, ss)
            # під «структурно» глибокою основою (дужка на 2 лінії, дріб) — нижче; під p, y, φ — як завжди
            structural = base_node is not None and base_node.kind not in ("char", "func")
            down = (base.d + 0.05 * s) if (structural and base.d > 0.5 * s) else L["script_down"] * s
            b.add(sb, x, -down)
        return b

    def frac(self, n: Node, s: float) -> Box:
        L = self.L
        fs = s * (L["frac_scale"] if self._frac_depth == 0 else L["frac_nested_scale"])
        self._frac_depth += 1
        num = self.math_box(n.children[0], fs)
        den = self.math_box(n.children[1], fs)
        self._frac_depth -= 1
        pad = L["frac_pad"] * s
        w = max(num.w, den.w) + 2 * pad
        gap = L["frac_gap"] * s
        if self._frac_depth == 0 and s > 0.9:
            # стиль зошита: знаменник стоїть на лінії, чисельник — у лінії вище
            y_den = max(0.02 * s, den.d * 0.3)
            bar = y_den + den.h + gap
        else:
            bar = L["axis"] * s
            y_den = bar - gap - den.h
        y_num = bar + gap + num.d
        b = Box()
        b.add(num, (w - num.w) / 2 + self.rng.uniform(-0.02, 0.02) * s, y_num)
        b.add(den, (w - den.w) / 2 + self.rng.uniform(-0.02, 0.02) * s, y_den)
        b.items.append(SItem([(0.0, bar), (w, bar + self.rng.uniform(-0.02, 0.02) * s)], 1.0, "frac"))
        b.w = w
        return b

    def sqrt(self, n: Node, s: float) -> Box:
        mode = self.L.get("sqrt_mode", "hybrid")
        if mode == "stroke" or (mode == "hybrid" and not self.G.has("√")):
            return self.sqrt_stroke(n, s)
        if mode == "hybrid":
            return self.sqrt_hybrid(n, s)
        body = self.math_box(n.children[0], s)
        lo, hi = -max(body.d, 0.05 * s) - 0.04 * s, body.h + 0.12 * s
        rad = self.stretch("√", lo, hi, min_sx=0.6, max_sx=1.1)
        b = Box()
        x = 0.0
        x_start, top = 0.0, hi - 0.03 * s
        if rad:
            b.add(rad, 0, 0)
            x = rad.w - 0.03 * s
            gi = rad.items[0]
            tr = self._top_right(gi)
            if tr is not None:
                x_start, top = tr
            else:
                x_start = x - 0.02 * s
        b.add(body, x + 0.04 * s, 0)
        b.items.append(SItem([(x_start - 0.02 * s, top), (x + body.w + 0.1 * s, top + self.rng.uniform(-0.015, 0.015) * s)], 1.0, "sqrt"))
        b.w = x + body.w + 0.12 * s
        b.h = max(b.h, hi)
        return b

    def sqrt_hybrid(self, n: Node, s: float) -> Box:
        """Ліва частина кореня — власний гліф √ автора (засічка, спуск, підйом його рукою);
        риска над виразом починається точно з кінця верхньої перекладини гліфа (з перекриттям)
        і продовжує її, тож виглядає як один рух пера. Гліф — без випадкових відхилень, щоб стик не зсувався."""
        import numpy as np
        body = self.math_box(n.children[0], s)
        lo, hi = -max(body.d, 0.05 * s) - 0.04 * s, body.h + 0.12 * s
        rad = self.stretch("√", lo, hi, min_sx=0.6, max_sx=1.0)
        gi = rad.items[0]
        gi.nojit = True
        g = gi.g
        a = self.G.image(g)
        m = a > 0.4
        rows = np.where(m.any(1))[0]
        st = g.step_px
        # верхня перекладина: верхні ~15 % висоти гліфа; її правий кінець і напрям
        r0 = rows.min()
        band = m[r0:r0 + max(3, int(0.15 * a.shape[0]))]
        ys, xs = np.nonzero(band)
        c_end = xs.max()
        y_end = r0 + ys[xs >= c_end - 2].mean()
        sel = xs >= c_end - 0.25 * a.shape[1]
        slope = 0.0
        if sel.sum() > 5 and np.ptp(xs[sel]) > 3:
            slope = -np.polyfit(xs[sel], r0 + ys[sel], 1)[0]   # dy/dx (вгору +) у px гліфа
        ex = gi.x + c_end / st * gi.sx
        ey = gi.y + (g.baseline_px - y_end) / st * gi.sy
        b = Box()
        b.add(rad, 0, 0)
        x_body = max(ex + 0.02 * s, rad.w - 0.02 * s)
        b.add(body, x_body + 0.03 * s, 0)
        x_end = x_body + 0.03 * s + body.w + (0.07 + self.rng.uniform(0, 0.05)) * s
        # починаємо всередині кінця перекладини і плавно виходимо на горизонталь над виразом
        ov = 0.05 * s
        k = gi.sy / max(gi.sx, 1e-3)
        sl = float(np.clip(slope * k, -0.4, 0.6))          # нахил перекладини в одиницях боксу
        top = max(ey, body.h + 0.08 * s)
        # кубічна Безьє: дотична на початку = продовження перекладини, далі — плавно на горизонталь
        P0 = np.array([ex - ov, ey - sl * ov])
        P1 = np.array([ex + 0.12 * s, ey + sl * 0.12 * s])
        P2 = np.array([ex + 0.32 * s, top])
        P3 = np.array([min(x_end, ex + 0.6 * s), top])
        tt = np.linspace(0, 1, 14)[:, None]
        bez = ((1 - tt) ** 3) * P0 + 3 * ((1 - tt) ** 2) * tt * P1 + 3 * (1 - tt) * tt ** 2 * P2 + tt ** 3 * P3
        pts = [tuple(p) for p in bez]
        if x_end > P3[0] + 0.01 * s:
            pts.append((x_end, top + self.rng.uniform(-0.015, 0.015) * s))
        b.items.append(SItem(pts, 1.0, "sqrt_join"))
        b.w = x_end + 0.04 * s
        b.h = max(b.h, top + 0.03 * s)
        return b

    def sqrt_stroke(self, n: Node, s: float) -> Box:
        """Корінь одним неперервним рухом пера: засічка → вниз → довгий підйом → риска над виразом
        (без відриву ручки, тож стику між знаком і рискою немає)."""
        r = self.rng.uniform
        body = self.math_box(n.children[0], s)
        lo = -max(body.d, 0.05 * s) - 0.05 * s
        hi = body.h + 0.12 * s
        Hh = hi - lo
        w_sign = (0.36 + r(-0.03, 0.03)) * s
        pts = [
            (0.0, lo + (0.40 + r(-0.04, 0.04)) * Hh),                 # початок засічки
            ((0.07 + r(-0.01, 0.01)) * s, lo + (0.47 + r(-0.03, 0.03)) * Hh),  # маленький підйом
            ((0.17 + r(-0.02, 0.02)) * s, lo + r(0.0, 0.03) * Hh),     # гострий низ
            (w_sign - 0.05 * s, hi - 0.10 * Hh),                       # довгий підйом
            (w_sign - 0.01 * s, hi - 0.015 * Hh),                      # м'який поворот угорі
            (w_sign + 0.05 * s, hi),
        ]
        x_body = w_sign + 0.06 * s
        x_end = x_body + body.w + (0.08 + r(0.0, 0.05)) * s
        pts.append((x_end, hi + r(-0.02, 0.02) * s))
        b = Box()
        b.add(body, x_body, 0)
        b.items.append(SItem(pts, 1.0, "sqrt"))
        b.w = x_end + 0.04 * s
        b.h = max(b.h, hi + 0.03 * s)
        b.d = max(b.d, -lo)
        return b

    def _top_right(self, gi: GItem):
        """Правий кінець верхньої частини гліфа (для риски кореня), у координатах боксу."""
        import numpy as np
        a = self.G.image(gi.g)
        m = a > 0.35
        rows = np.where(m.any(1))[0]
        if not len(rows):
            return None
        r0 = rows.min()
        band = m[r0:r0 + max(3, int(0.12 * gi.g.step_px))]
        ys, xs = np.nonzero(band)
        c = xs.max()
        r = r0 + ys[xs >= c - 2].mean()
        st = gi.g.step_px
        return gi.x + c / st * gi.sx, gi.y + (gi.g.baseline_px - r) / st * gi.sy

    def bigop(self, n: Node, s: float) -> Box:
        L = self.L
        key = "∫@2" if n.value == "int" else "∑"
        sup, sub = n.extra.get("sup"), n.extra.get("sub")
        if n.value == "int":
            lo, hi = L["int_lo"] * s, L["int_hi"] * s
            op = self.stretch(key, lo, hi, min_sx=0.55, max_sx=0.9) or self.stretch("∫", lo, hi)
        else:
            op = self.glyph_box("∑", s * 1.15)
        b = Box()
        b.add(op, 0, 0)
        ls = s * L["limit_scale"]
        right = op.w
        if sup is not None and sup.children:
            sb = self.math_box(sup, ls)
            b.add(sb, op.w - 0.02 * s, op.h - sb.h * 0.95)
            right = max(right, op.w - 0.02 * s + sb.w)
        if sub is not None and sub.children:
            sb = self.math_box(sub, ls)
            x = op.w * 0.55 if n.value == "int" else op.w
            b.add(sb, x, -op.d + sb.d * 0.2)
            right = max(right, x + sb.w)
        b.w = right + 0.04 * s
        return b

    def subst(self, n: Node, s: float) -> Box:
        L = self.L
        lo, hi = L["subst_lo"] * s, L["subst_hi"] * s
        bar = self.stretch("|@2", lo, hi, min_sx=0.6) or self.stretch("|", lo, hi)
        b = Box()
        b.add(bar, 0, 0)
        ls = s * L["limit_scale"]
        right = bar.w
        sup, sub = n.extra.get("sup"), n.extra.get("sub")
        if sup is not None and sup.children:
            sb = self.math_box(sup, ls)
            b.add(sb, bar.w + 0.01 * s, hi - sb.h * 0.8)
            right = max(right, bar.w + 0.01 * s + sb.w)
        if sub is not None and sub.children:
            sb = self.math_box(sub, ls)
            b.add(sb, bar.w + 0.01 * s, lo + sb.d * 0.3)
            right = max(right, bar.w + 0.01 * s + sb.w)
        b.w = right + 0.03 * s
        return b

    def _stack_rows(self, rows: list[list[Box]], col_gap: float, pitch_min: float, s: float, comma_after_first=False):
        ncol = max(len(r) for r in rows)
        colw = [max((r[c].w if c < len(r) else 0) for r in rows) for c in range(ncol)]
        blk = Box()
        y = 0.0
        prev_d = None
        for r in rows:
            h = max(c.h for c in r)
            d = max(c.d for c in r)
            if prev_d is not None:
                y -= max(pitch_min, prev_d + h + 0.08 * s)
            x = 0.0
            for c, cell in enumerate(r):
                blk.add(cell, x, y)
                x += colw[c] + col_gap
            prev_d = d
        blk.w = sum(colw) + col_gap * (ncol - 1)
        # як у зошиті: непарна к-сть рядків — середній рядок стоїть на лінії розлиновки;
        # парна — лінія проходить між двома середніми рядками
        n = len(rows)
        ys = []
        yy = 0.0
        pd = None
        for r in rows:
            h = max(c.h for c in r)
            d = max(c.d for c in r)
            if pd is not None:
                yy -= max(pitch_min, pd + h + 0.08 * s)
            ys.append((yy, h, d))
            pd = d
        if n % 2 == 1:
            shift = -ys[n // 2][0] + 0.02 * s
        else:
            ya = ys[n // 2 - 1][0]                     # базова лінія верхнього з середніх рядків
            yb = ys[n // 2][0] + ys[n // 2][1]        # верх нижнього з середніх рядків
            shift = -(ya + yb) / 2
        out = Box()
        out.add(blk, 0, shift)
        return out

    def cases(self, n: Node, s: float) -> Box:
        L = self.L
        rs, cs = s * L["cases_row_scale"], s * L["cases_cond_scale"]
        rows = []
        for r in n.extra["rows"]:
            cells = [self.math_box(r[0], rs)]
            if len(r) > 1:
                cells.append(self.math_box(r[1], cs))
            rows.append(cells)
        blk = self._stack_rows(rows, L["cases_col_gap"] * s, L["cases_row_pitch"] * s, s)
        lo, hi = -blk.d - 0.05 * s, blk.h + 0.05 * s
        brace = self.stretch("{@3", lo, hi, min_sx=0.4, max_sx=0.9) or self.stretch("{", lo, hi)
        b = Box()
        x = 0.0
        if brace:
            b.add(brace, 0, 0)
            x = brace.w + 0.06 * s
        b.add(blk, x, 0)
        return b

    def bracket(self, n: Node, s: float) -> Box:
        L = self.L
        ps = s * L["parts_scale"]
        rows = []
        for r in n.extra["rows"]:
            cells = [self.math_box(c, ps) for c in r]
            if n.value == "parts" and len(cells) > 1:
                comma = self.glyph_box(",", ps)
                if comma:
                    c0 = Box()
                    c0.add(cells[0], 0, 0)
                    c0.add(comma, cells[0].w + 0.02 * s, 0)
                    cells[0] = c0
            rows.append(cells)
        blk = self._stack_rows(rows, 0.22 * s, L["parts_row_pitch"] * s, s)
        lo, hi = -blk.d - 0.06 * s, blk.h + 0.06 * s
        lb = self.stretch("[@2", lo, hi, min_sx=0.45, max_sx=0.8) or self.stretch("[", lo, hi)
        rb = self.stretch("]@2", lo, hi, min_sx=0.45, max_sx=0.8) or self.stretch("]", lo, hi)
        b = Box()
        x = 0.0
        if lb:
            b.add(lb, 0, 0)
            x = lb.w + 0.04 * s
        b.add(blk, x, 0)
        x += blk.w + 0.05 * s
        if rb:
            b.add(rb, x, 0)
            x += rb.w
        b.w = x
        return b

    def boxed(self, n: Node, s: float) -> Box:
        body = self.math_box(n.children[0], s)
        p = self.L["box_pad"] * s
        b = Box()
        b.add(body, p, 0)
        x0, x1, y0, y1 = 0.0, body.w + 2 * p, -body.d - p, body.h + p
        r = self.rng.uniform
        o = 0.04 * s
        b.items += [
            SItem([(x0 - o * r(0, 1), y1 + r(-.02, .02)), (x1 + o * r(0, 1), y1 + r(-.02, .02))], 1.0, "box"),
            SItem([(x1 + r(-.02, .02), y1 + o * r(0, 1)), (x1 + r(-.02, .02), y0 - o * r(0, 1))], 1.0, "box"),
            SItem([(x1 + o * r(0, 1), y0 + r(-.02, .02)), (x0 - o * r(0, 1), y0 + r(-.02, .02))], 1.0, "box"),
            SItem([(x0 + r(-.02, .02), y0 - o * r(0, 1)), (x0 + r(-.02, .02), y1 + o * r(0, 1))], 1.0, "box"),
        ]
        b.w, b.h, b.d = x1 + 0.05 * s, y1 + 0.03 * s, -y0 + 0.03 * s
        return b

    def table(self, n: Node, s: float) -> Box:
        """Ряд розподілу: два рядки на двох лініях розлиновки, вертикальні риски між клітинками."""
        rows = [[self.math_box(c, s) for c in r] for r in n.extra["rows"]]
        ncol = max(len(r) for r in rows)
        pad = 0.18 * s
        colw = [max((r[c].w if c < len(r) else 0) for r in rows) + 2 * pad for c in range(ncol)]
        b = Box()
        for ri, r in enumerate(rows):
            y = 1.0 if ri == 0 else 0.0
            x = 0.0
            for c, cell in enumerate(r):
                b.add(cell, x + (colw[c] - cell.w) / 2, y)
                x += colw[c]
        x = 0.0
        for c in range(ncol - 1):
            x += colw[c]
            b.items.append(SItem([(x + self.rng.uniform(-.02, .02), -0.2), (x + self.rng.uniform(-.02, .02), 1.8)], 1.0, "table"))
        b.items.append(SItem([(0.0, 0.88), (sum(colw), 0.88 + self.rng.uniform(-.03, .03))], 1.0, "table"))
        b.w = sum(colw)
        b.h = max(b.h, 1.8)
        b.d = max(b.d, 0.2)
        return b


# ------------------------------------------------------------------ helpers ----

def _tall(a: Atom) -> Atom:
    a.tall = True
    return a


def _strip_punct(w: str):
    core = w.rstrip(",.:;!?)")
    return core, w[len(core):]


def _char_of(n: Node):
    if n.kind == "char":
        return n.value
    if n.kind == "script" and n.children[0].kind == "char":
        return n.children[0].value
    return None


def _is_char(n: Node, chars) -> bool:
    return _char_of(n) in chars if _char_of(n) else False


def _match_close(nodes, i):
    o = _char_of(nodes[i])
    c = ")" if o == "(" else "]"
    depth = 0
    for j in range(i, len(nodes)):
        ch = _char_of(nodes[j])
        if ch == o:
            depth += 1
        elif ch == c:
            depth -= 1
            if depth == 0:
                return j
    return None

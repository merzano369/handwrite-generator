"""Верстка етапу 1: елементи розмітки → гліфи на лініях сторінок.

* Кожен рядок файлу починається з нової лінії; порожній рядок = порожня лінія; «%…» — коментар.
* Між задачами — порожня лінія. Перша сторінка: заголовок по центру першої лінії + позначка на полі.
* Довгий рядок переноситься по пробілах і після = ≈ + − ⇒ (знак повторюється на новій лінії).
* Гліфи йдуть по відрізках робочої зони лінії, оминаючи дірки.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..glyphs.library import GlyphRec, VariantPicker
from ..markup.inline import BREAK_AFTER, Gap, MathChunk, Part, Piece, parse_line, text_items
from ..spacing.spacer import Spacer

DEFAULTS = {
    "text_scale": 1.0,            # розмір почерку відносно кроку лінії (1 = як у шаблоні: той самий крок 7,1 мм)
    "first_indent": 0.15,         # відступ від початку робочої зони (кроки)
    "blank_lines_between_tasks": 1,
    "header_title": "10 варіант", # по центру першої лінії першої сторінки ("" — без заголовка)
    "header_margin": "Дз 10",     # на полі першої лінії ("" — без)
    "tall_lines": {               # ⑥ високі формули (дроби, системи, інтеграли): місце по вертикалі (просте правило;
        "enabled": True,          #   точна перевірка зіткнень чорнила — етап 6.2)
        "overlap": 0.45,          # чорнило сусідніх рядків може заходити одне в одне не більше ніж на стільки (кроки):
                                  #   хвости «у», «р» і верх великих літер/чисельників — як у звичайному письмі
    },
}


@dataclass
class Box:
    piece: Piece
    rec: GlyphRec | None
    gap: float                    # відступ перед гліфом у групі (кроки)
    w: float                      # ширина (кроки)
    join: bool = False            # ③ з'єднати лінією з попереднім гліфом групи
    cls: str = ""                 # ④ клас символу для відступів (лівий бік)
    cls_r: str = ""               # ④ клас правого боку (⑥ формула: «(…)» — OPEN ліворуч, CLOSE праворуч)
    src: str = ""                 # ④ правило, з якого взявся відступ перед гліфом (для прев'ю)
    ink_gap: float = 0.0          # ④ задуманий проміжок між чорнилом перед гліфом (кроки)


@dataclass
class Group:
    """Неподільна частина рядка (слово / шматок формули між точками переносу)."""
    boxes: list = field(default_factory=list)
    gap_before: float = 0.0
    repeat: Piece | None = None   # якщо перенос після групи — повторити цей знак на новій лінії

    @property
    def width(self) -> float:
        return sum(b.gap + b.w for b in self.boxes)


@dataclass
class Placed:
    line: int
    x: float                      # px сторінки: лівий край кропу гліфа
    box: Box


@dataclass
class Page:
    number: int
    geom: object
    placed: list = field(default_factory=list)


class Layout:
    def __init__(self, picker: VariantPicker, spacer: Spacer, cfg: dict, geoms: dict, bank: list[str],
                 joiner=None, typesetter=None):
        self.picker, self.spacer, self.cfg, self.geoms, self.bank = picker, spacer, cfg, geoms, bank
        self.joiner = joiner          # ③ None — без з'єднань (етап 1)
        self.typesetter = typesetter  # ⑥ None — формули в рядок (етап 1)
        self._last_bottom = None      # ⑥ низ чорнила останнього рядка (кроки) — для місця під високі формули
        self._last_line = 0
        self._last_page = 0
        self.pages: list[Page] = []
        self.cursor = 0
        self.warnings: list[str] = []

    # ------------------------------------------------------------ групи ----
    def box(self, p: Piece, gap: float) -> Box:
        if not isinstance(p, Piece):                     # ⑥ складена формула
            return Box(p, None, gap, p.box.w)
        rec = self.picker.pick(p.key)
        w = rec.width * p.scale if rec else self.spacer.cfg["missing_width"] * p.scale
        return Box(p, rec, gap, w)

    def shape(self, items: list) -> list[Group]:
        """Елементи рядка → неподільні групи з відступами між гліфами (④ Spacer) і з'єднаннями (③)."""
        if any(isinstance(it, MathChunk) for it in items):       # ⑥ формули → атоми
            items = [a for it in items for a in (self.typesetter.atoms(it.src) if isinstance(it, MathChunk) else [it])]
        pieces = [it for it in items if not isinstance(it, Gap)]
        classes = iter(self.spacer.classify(pieces))
        groups, cur = [], Group()
        prev, prev_box, pending = None, None, None          # pending — пробіл (em) перед наступним гліфом
        for it in items:
            if isinstance(it, Gap):
                if cur.boxes:
                    groups.append(cur)
                    cur = Group()
                pending = it.em if pending is None else pending + it.em
                continue
            b = self.box(it, 0.0)
            b.cls = next(classes)
            b.cls_r = b.cls
            if not isinstance(it, Piece):                        # ⑥ свої класи боків формули
                b.cls, b.cls_r = it.cls_l, it.cls_r
            if prev is None:
                g = self.spacer.word_gap(None, None, "", it, b.rec, b.cls, pending) if pending else None
            elif pending is not None:
                g = self.spacer.word_gap(prev, prev_box.rec, prev_box.cls_r, it, b.rec, b.cls, pending)
            else:
                cursive = self.joiner is not None and self.joiner.letters_pair(prev, it)
                g = self.spacer.gap(prev, prev_box.rec, prev_box.cls_r, it, b.rec, b.cls, cursive)
                if cursive and cur.boxes:
                    b.join = self.joiner.decide(prev, cur.boxes[-1].rec, it, b.rec)
            if g is not None:
                b.src, b.ink_gap = g.source, g.ink
            if not cur.boxes:
                cur.gap_before = g.box if g is not None else 0.0
            else:
                b.gap = g.box
            cur.boxes.append(b)
            pending = None
            prev, prev_box = it, b
            if isinstance(it, Piece) and it.math and it.key in BREAK_AFTER and it.scale == 1.0 and it.dy == 0.0:
                cur.repeat = it
                groups.append(cur)
                cur = Group()
        if cur.boxes:
            groups.append(cur)
        return groups

    # ---------------------------------------------------------- сторінки ----
    @property
    def page(self) -> Page:
        return self.pages[-1]

    def new_page(self):
        n = len(self.pages) + 1
        self.pages.append(Page(n, self.geoms["odd" if n % 2 else "even"]))
        self.cursor = 0
        if n == 1:
            self.header()

    def ensure_line(self) -> int:
        if not self.pages or self.cursor >= self.page.geom.n:
            self.new_page()
        while not self.page.geom.segments(self.cursor):
            self.cursor += 1
            if self.cursor >= self.page.geom.n:
                self.new_page()
        return self.cursor

    def header(self):
        g = self.page.geom
        c = self.cfg
        if c["header_title"]:
            groups = self.shape(text_items(c["header_title"], self.bank))
            self.place_part(groups, 0, "center", None, first_x=None)
        if c["header_margin"]:
            groups = self.shape(text_items(c["header_margin"], self.bank))
            width = sum((gr.gap_before if k else 0) + gr.width for k, gr in enumerate(groups))
            # перша лінія, де на полі є суцільний відрізок, у який влізе позначка (оминаючи дірки)
            for i in range(g.n):
                st = g.step(i, 0) * c["text_scale"]
                seg = next((s for s in g.margin_segments(i) if s[1] - s[0] >= width * st), None)
                if seg:
                    x = seg[0]
                    for k, gr in enumerate(groups):
                        x = self._put(gr, i, x + (gr.gap_before * st if k else 0), st)
                    break
            else:
                self.warnings.append("позначка на полі не влізла в жоден відрізок поля")
        self.cursor = 1 if (c["header_title"] or c["header_margin"]) else 0
        if self.cursor:                                   # ⑥ заголовок теж має низ чорнила (місце під високий рядок)
            self._last_line, self._last_page = 0, len(self.pages)
            self._last_bottom = self._placed_bottom(0)

    # ------------------------------------------------------------ рядки ----
    def add_task(self, lines: list[str], first: bool):
        if not first and self.pages:
            self.cursor += self.cfg["blank_lines_between_tasks"]
        for raw in lines:
            s = raw.rstrip()
            if s.strip().startswith("%"):
                continue
            if not s.strip():
                self.ensure_line()
                self.cursor += 1
                continue
            self.add_line(parse_line(s, self.bank, self.typesetter is not None))

    # ---------------------------------------------- ⑥ висота рядка (просте правило) ----
    def _ink_v(self, b: "Box") -> tuple[float, float]:
        """(верх, низ) чорнила атома, кроки над базовою лінією (за профілями ④/⑥)."""
        p = getattr(b.piece, "ink_profile", None)
        sc, dy = 1.0, 0.0
        if p is None:
            if b.rec is None or self.spacer.profiles is None:
                return 0.0, 0.0
            p = self.spacer.profiles.get(b.rec)
            sc, dy = b.piece.scale, b.piece.dy
        ok = [i for i, v in enumerate(p.left) if v == v]
        if not ok:
            return 0.0, 0.0
        return dy + (p.y0 + (max(ok) + 1) * p.bin) * sc, dy + (p.y0 + min(ok) * p.bin) * sc

    def _groups_v(self, groups) -> tuple[float, float]:
        top, bot = 0.0, 0.0
        for gr in groups:
            for b in gr.boxes:
                t, d = self._ink_v(b)
                top, bot = max(top, t), min(bot, d)
        return top, bot

    def _make_room(self, top: float):
        """Пропустити лінії, якщо верх нового рядка налізе на низ попереднього більше, ніж дозволено."""
        tl = self.cfg["tall_lines"]
        if not tl["enabled"] or self._last_bottom is None or self._last_page != len(self.pages):
            return
        clash = (top - self._last_bottom) - (self.cursor - self._last_line) - tl["overlap"]
        if clash > 0:
            self.cursor += int(clash) + 1

    def _placed_bottom(self, line: int) -> float:
        bot = 0.0
        for pl in self.page.placed:
            if pl.line == line:
                bot = min(bot, self._ink_v(pl.box)[1])
        return bot

    def add_line(self, parts: list[Part]):
        i = self.ensure_line()
        x = None
        shaped = [(part, self.shape(part.items)) for part in parts]
        for k, (part, groups) in enumerate(shaped):
            mode = "right" if part.mode == "rightlow" else part.mode
            while groups:
                if x is None:                  # новий фізичний рядок: чи вистачає місця над ним (усі частини,
                    rest = groups + [g for _, gs in shaped[k + 1:] for g in gs]   # що можуть стати на цю лінію)
                    self._make_room(self._groups_v(rest)[0])
                i = self.ensure_line()
                groups, x = self.place_part(groups, i, mode, part.arg, first_x=x)
                self._last_line, self._last_page = i, len(self.pages)
                self._last_bottom = self._placed_bottom(i)
                if groups:                     # перенос: решта з нової лінії, звичайним вирівнюванням
                    self.cursor += 1
                    mode, x = "left", None
        self.cursor += 1

    def place_part(self, groups, i, mode, arg, first_x):
        """Кладе групи на лінію i; повертає (залишок, x кінця)."""
        g = self.page.geom
        segs = g.segments(i)
        a0, a1 = segs[0][0], segs[-1][1]
        st0 = g.step(i, (a0 + a1) / 2) * self.cfg["text_scale"]
        indent = self.cfg["first_indent"] * g.step(i, a0)
        start = a0 + indent if first_x is None else first_x + self.spacer.word() * st0
        total = sum((gr.gap_before if k else 0) + gr.width for k, gr in enumerate(groups)) * st0
        if mode == "center":
            start = max(start, (a0 + a1) / 2 - total / 2)
        elif mode == "right":
            start = max(start, a1 - total)
        elif mode == "at" and arg is not None:
            start = max(start, a0 + arg * (a1 - a0))
        if mode != "left" and start + total > a1:          # вирівняне не влізло — притиснути до правого краю
            left = a0 + indent if first_x is None else first_x + self.spacer.word() * st0
            start = max(left, a1 - total)
        x = start
        placed_any = False
        for k, gr in enumerate(groups):
            st = g.step(i, x) * self.cfg["text_scale"]
            nx = x + (gr.gap_before * st if placed_any else 0.0)
            end = nx + gr.width * st
            si = next((j for j, s in enumerate(segs) if nx < s[1]), len(segs))
            while si < len(segs) and end > segs[si][1] and si + 1 < len(segs):
                si += 1                         # дірка: перескочити на наступний відрізок
                nx = max(nx, segs[si][0])
                end = nx + gr.width * st
            if si >= len(segs) or end > segs[si][1]:
                if not placed_any:
                    if x > a0 + indent + 1:     # не влізло після попередньої частини → нова лінія
                        return groups[k:], None
                    self.warnings.append(f"занадто широкий фрагмент ({gr.width:.1f} кроку) — виходить за край")
                else:
                    rest = groups[k:]
                    last = groups[k - 1]
                    if last.repeat is not None:
                        rest = [self.shape([Piece(last.repeat.key, 1.0, 0.0, True)])[0]] + rest
                    rest[0].gap_before = 0.0
                    return rest, x
            x = self._put(gr, i, nx, st)
            placed_any = True
        return [], x

    def _put(self, gr: Group, i: int, x: float, st: float) -> float:
        for b in gr.boxes:
            x += b.gap * st
            self.page.placed.append(Placed(i, x, b))
            x += b.w * st
        return x


def compose(files: list[str], picker, spacer, cfg, geoms, bank, joiner=None, typesetter=None) -> Layout:
    L = Layout(picker, spacer, cfg, geoms, bank, joiner, typesetter)
    for k, f in enumerate(files):
        with open(f, encoding="utf-8") as fh:
            lines = fh.read().strip("\n").split("\n")
        L.add_task(lines, first=(k == 0))
    if not L.pages:
        L.new_page()
    return L

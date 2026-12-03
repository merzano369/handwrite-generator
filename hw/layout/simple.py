"""Верстка етапу 1: елементи розмітки → гліфи на лініях сторінок.

* Кожен рядок файлу починається з нової лінії; порожній рядок = порожня лінія; «%…» — коментар.
* Між задачами — порожня лінія. Перша сторінка: заголовок по центру першої лінії + позначка на полі.
* Довгий рядок переноситься по пробілах і після = ≈ + − ⇒ (знак повторюється на новій лінії); ⑥ 6.2c з модулем
  wrap.py (Layout.wrapper) — знаки з його конфігу, а дріб і дужки, що не влазять, рвуться на знаках усередині.
* Гліфи йдуть по відрізках робочої зони лінії, оминаючи дірки.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..background.pages import as_background_set
from ..glyphs.library import GlyphRec, VariantPicker
from ..markup.inline import BREAK_AFTER, Gap, MathChunk, Part, Piece, parse_line, text_items
from ..spacing.spacer import Spacer
from .collide import DEFAULTS as COLLIDE_DEFAULTS
from .pager import DEFAULTS as PAGES_DEFAULTS
from .wrap import DEFAULTS as WRAP_DEFAULTS

DEFAULTS = {
    "text_scale": 1.0,            # розмір почерку відносно кроку лінії (1 = як у шаблоні: той самий крок 7,1 мм)
    "first_indent": 0.15,         # відступ від початку робочої зони (кроки)
    "blank_lines_between_tasks": 1,
    "header_title": "10 варіант", # по центру першої лінії першої сторінки ("" — без заголовка)
    "header_margin": "Дз 10",     # на полі першої лінії ("" — без)
    "collide": dict(COLLIDE_DEFAULTS),   # ⑥ 6.2a точна перевірка: чорнило рядків не налазить, не виходить за зону
    "pages": dict(PAGES_DEFAULTS),       # ⑥ 6.2b розрив задач між сторінками (pager.py)
    "wrap": dict(WRAP_DEFAULTS),         # ⑥ 6.2c перенос довгих формул (wrap.py)
    "tall_lines": {               # ⑥ просте правило місця під високі формули — лише коли перевірки collide немає
        "enabled": True,          #   (прев'ю, тести без сторінки)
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
    is_repeat: bool = False       # це сам повторений знак переносу на початку лінії
    own_line: bool = False        # ⑥ 6.2c шматок перенесеної конструкції — лише з нової лінії
    split_done: bool = False      # ⑥ 6.2c уже результат розрізання — вдруге не різати

    @property
    def width(self) -> float:
        return sum(b.gap + b.w for b in self.boxes)


@dataclass
class Placed:
    line: int
    x: float                      # px сторінки: лівий край кропу гліфа
    box: Box
    margin: bool = False          # на полі (позначка «Дз 10») — поза перевіркою робочої зони


@dataclass
class Page:
    number: int
    geom: object
    placed: list = field(default_factory=list)


class Layout:
    def __init__(self, picker: VariantPicker, spacer: Spacer, cfg: dict, geoms, bank: list[str],
                 joiner=None, typesetter=None, checker=None, wrapper=None):
        self.picker, self.spacer, self.cfg, self.bank = picker, spacer, cfg, bank
        self.geoms = as_background_set(geoms)  # фон кожної сторінки (BackgroundSet; словник odd/even — пара)
        self.joiner = joiner          # ③ None — без з'єднань (етап 1)
        self.typesetter = typesetter  # ⑥ None — формули в рядок (етап 1)
        self.checker = checker        # ⑥ 6.2a InkChecker (collide.py); None — просте правило tall_lines
        self.wrapper = wrapper        # ⑥ 6.2c FormulaWrapper (wrap.py); None — перенос лише після = ≈ + − ⇒
        self._overflow = False        # під час заповнення лінії щось вийшло за край (ширше за лінію)
        self._last_bottom = None      # ⑥ низ чорнила останнього рядка (кроки) — для місця під високі формули
        self._last_line = 0
        self._last_page = 0
        self.pages: list[Page] = []
        self.cursor = 0
        self._header_count = 0        # скільки гліфів заголовка на першій сторінці (page_is_fresh)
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
            if self._breaks(it):
                cur.repeat = it
                groups.append(cur)
                cur = Group()
        if cur.boxes:
            groups.append(cur)
        return groups

    def _breaks(self, it) -> bool:
        """Чи можна переносити після цього елемента рядка."""
        if self.wrapper is not None:
            return self.wrapper.breaks(it)
        return isinstance(it, Piece) and it.math and it.key in BREAK_AFTER and it.scale == 1.0 and it.dy == 0.0

    def _repeat_group(self, sign: Piece) -> Group | None:
        """Повторений знак переносу на початку нової лінії (група) або None."""
        if self.wrapper is not None:
            rep = self.wrapper.repeat(sign)
        else:
            rep = Piece(sign.key, 1.0, 0.0, True)
        if rep is None:
            return None
        g = self.shape([rep])[0]
        g.is_repeat = True
        return g

    def _split(self, gr: Group, avail_px: float, full_px: float, st: float) -> list[Group] | None:
        """⑥ 6.2c Група з конструкцією, що не влазить у залишок лінії → групи шматків (перша — у залишок, кожна
        наступна — з нової лінії) або None (рвати нічого / не вміємо — тоді група переноситься цілою)."""
        if self.wrapper is None or self.typesetter is None or gr.split_done:
            return None
        boxes = gr.boxes
        j = next((n for n, b in enumerate(boxes) if self.wrapper.splitter(b.piece) is not None), None)
        if j is None:
            return None
        before = sum(b.gap + b.w for b in boxes[:j]) + (boxes[j].gap if j else 0.0)
        parts = self.wrapper.split(boxes[j].piece, avail_px / st - before, full_px / st, self.typesetter)
        if not parts:
            return None
        pre, post = [b.piece for b in boxes[:j]], [b.piece for b in boxes[j + 1:]]
        chunks = [pre + [parts[0]]] + [[p] for p in parts[1:-1]] + [[parts[-1]] + post]
        out: list[Group] = []
        for n, atoms in enumerate(chunks):
            gs = self.shape(atoms)
            gs[0].gap_before = gr.gap_before if n == 0 else 0.0
            gs[0].own_line = n > 0
            out += gs
        for g in out:
            g.split_done = True
        out[-1].repeat = gr.repeat
        return out

    # ---------------------------------------------------------- сторінки ----
    @property
    def page(self) -> Page:
        return self.pages[-1]

    def new_page(self):
        n = len(self.pages) + 1
        self.pages.append(Page(n, self.geoms.for_page(n)))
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
                        x = self._put(gr, i, x + (gr.gap_before * st if k else 0), st, margin=True)
                    break
            else:
                self.warnings.append("позначка на полі не влізла в жоден відрізок поля")
        self.cursor = 1 if (c["header_title"] or c["header_margin"]) else 0
        self._header_count = len(self.page.placed)
        if self.cursor:                                   # ⑥ заголовок теж має низ чорнила (місце під високий рядок)
            self._last_line, self._last_page = 0, len(self.pages)
            self._last_bottom = self._placed_bottom(0)
            if self.checker is not None:
                self.checker.commit(self.page, 0, [pl for pl in self.page.placed if pl.line == 0])

    # ------------------------------------------------------------ рядки ----
    def add_task(self, lines: list[str], first: bool):
        self.start_task(first)
        for raw in lines:
            self.add_task_line(raw)

    def start_task(self, first: bool) -> None:
        """Порожні лінії перед задачею (крім першої)."""
        if not first and self.pages:
            self.cursor += self.cfg["blank_lines_between_tasks"]

    def add_task_line(self, raw: str) -> list[tuple[int, int]] | None:
        """Рядок файлу задачі → [(сторінка, лінія)] фізичних ліній, які він зайняв; None — коментар або порожній."""
        s = raw.rstrip()
        if s.strip().startswith("%"):
            return None
        if not s.strip():
            self.ensure_line()
            self.cursor += 1
            return None
        return self.add_line(parse_line(s, self.bank, self.typesetter is not None))

    def snapshot(self) -> tuple:
        """⑥ 6.2b Стан верстки, до якого можна повернутися (restore): сторінки й гліфи, курсор, перевірка зіткнень.
        Задача лише додає гліфи в кінець — досить довжин."""
        last = len(self.page.placed) if self.pages else 0
        ck = self.checker.snapshot() if self.checker is not None else None
        return (len(self.pages), last, self.cursor, self._last_bottom, self._last_line, self._last_page,
                len(self.warnings), ck)

    def restore(self, state: tuple) -> None:
        n, last, self.cursor, self._last_bottom, self._last_line, self._last_page, nw, ck = state
        del self.pages[n:]
        if self.pages:
            del self.page.placed[last:]
        del self.warnings[nw:]
        if self.checker is not None:
            self.checker.restore(ck)

    def page_break(self) -> None:
        """⑥ 6.2b Наступний рядок — з нової сторінки (на свіжій сторінці нічого не робить)."""
        if not self.page_is_fresh():
            self.cursor = self.page.geom.n

    def page_is_fresh(self) -> bool:
        """На поточній сторінці ще немає тексту задач (лише заголовок першої сторінки) або вона вже заповнена."""
        if not self.pages or self.cursor >= self.page.geom.n:
            return True
        own = self._header_count if self.page.number == 1 else 0
        return len(self.page.placed) <= own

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

    @staticmethod
    def _mode(part: Part) -> str:
        return "right" if part.mode == "rightlow" else part.mode

    def _fill_line(self, shaped, k: int, groups, mode: str, i: int):
        """Кладе на лінію i частини рядка, починаючи з частини k (залишок groups, вирівнювання mode), доки вони
        влазять. → (k, залишок, вирівнювання) — звідки продовжити на наступній лінії (k = len — усе покладено)."""
        x = None
        while True:
            groups, x = self.place_part(groups, i, mode, shaped[k][0].arg, first_x=x)
            if groups:                         # перенос: решта — з нової лінії, звичайним вирівнюванням
                return k, groups, "left"
            k += 1
            if k >= len(shaped):
                return k, [], "left"
            groups, mode = shaped[k][1], self._mode(shaped[k][0])

    def _fill_checked(self, shaped, k: int, groups, mode: str):
        """⑥ 6.2a Фізичний рядок із перевіркою: поклав → InkChecker → якщо чорнило налазить на рядок вище або
        виходить за робочу зону — прибрати й покласти нижче (bottom — на нову сторінку). → (лінія, продовження)."""
        snap = [(gr, gr.gap_before) for gs in [groups] + [gs for _, gs in shaped[k + 1:]] for gr in gs]
        tries = int(self.checker.cfg["max_tries"])
        for t in range(tries + 1):
            i = self.ensure_line()
            mark = len(self.page.placed)
            self._overflow = False
            res = self._fill_line(shaped, k, groups, mode, i)
            v = self.checker.check(self.page, i, self.page.placed[mark:])
            first = all(not self.page.geom.segments(j) for j in range(i))   # перша робоча лінія сторінки
            # ширше за лінію (верстка вже попередила) — на іншій лінії не стане вужчим: не переставляти
            give_up = t == tries or (v.reason == "bottom" and first) or (v.reason == "side" and self._overflow)
            if v.ok or give_up:
                if not v.ok:
                    self.warnings.append(f"сторінка {self.page.number}, лінія {i}: {v.detail} — не вдалося виправити")
                self.checker.commit(self.page, i)
                return i, res
            del self.page.placed[mark:]
            for gr, gb in snap:                # place_part міг змінити відступ першої групи після переносу
                gr.gap_before = gb
            self.cursor = self.page.geom.n if v.reason == "bottom" else i + 1
        raise AssertionError("недосяжно")

    def add_line(self, parts: list[Part]) -> list[tuple[int, int]]:
        """Рядок розмітки на лінії сторінок. → [(сторінка, лінія)] фізичних ліній, які він зайняв."""
        self.ensure_line()                     # перша сторінка й заголовок — до перевірки місця
        shaped = [(part, self.shape(part.items)) for part in parts]
        if not shaped:
            used = [(self.page.number, self.cursor)]
            self.cursor += 1
            return used
        used = []
        k, groups, mode = 0, shaped[0][1], self._mode(shaped[0][0])
        while k < len(shaped):
            if self.checker is not None:
                i, (k, groups, mode) = self._fill_checked(shaped, k, groups, mode)
            else:                              # просте правило: чи вистачає місця над рядком (усі частини,
                rest = groups + [g for _, gs in shaped[k + 1:] for g in gs]   # що можуть стати на цю лінію)
                self._make_room(self._groups_v(rest)[0])
                i = self.ensure_line()
                k, groups, mode = self._fill_line(shaped, k, groups, mode, i)
            self._last_line, self._last_page = i, len(self.pages)
            self._last_bottom = self._placed_bottom(i)
            used.append((self.page.number, i))
            self.cursor = i + 1
        return used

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
        placed_any = False                     # щось уже лягло на цю лінію в цьому виклику
        content = False                        # лягло щось, крім повтореного знака переносу
        k = 0
        while k < len(groups):
            gr = groups[k]
            if gr.own_line and placed_any:     # ⑥ 6.2c шматок конструкції — з нової лінії
                rest = groups[k:]
                rest[0].gap_before = 0.0
                return rest, x
            st = g.step(i, x) * self.cfg["text_scale"]
            nx = x + (gr.gap_before * st if placed_any else 0.0)
            end = nx + gr.width * st
            si = next((j for j, s in enumerate(segs) if nx < s[1]), len(segs))
            avail_px = segs[si][1] - nx if si < len(segs) else 0.0
            while si < len(segs) and end > segs[si][1] and si + 1 < len(segs):
                si += 1                         # дірка: перескочити на наступний відрізок
                nx = max(nx, segs[si][0])
                end = nx + gr.width * st
            if si >= len(segs) or end > segs[si][1]:
                pieces = self._split(gr, avail_px, a1 - a0 - indent, st)
                if pieces is not None:          # ⑥ 6.2c розрізали — перший шматок має влізти в залишок
                    groups = groups[:k] + pieces + groups[k + 1:]
                    continue
                if not content:
                    if not placed_any and x > a0 + indent + 1:   # не влізло після попередньої частини → нова лінія
                        return groups[k:], None
                    self.warnings.append(f"занадто широкий фрагмент ({gr.width:.1f} кроку) — виходить за край")
                    self._overflow = True       # (після повтореного знака — теж тут: інакше перенос без кінця)
                else:
                    rest = groups[k:]
                    last = groups[k - 1]
                    rep = self._repeat_group(last.repeat) if last.repeat is not None else None
                    if rep is not None:
                        rest = [rep] + rest
                    rest[0].gap_before = 0.0
                    return rest, x
            x = self._put(gr, i, nx, st)
            placed_any = True
            content = content or not gr.is_repeat
            k += 1
        return [], x

    def _put(self, gr: Group, i: int, x: float, st: float, margin: bool = False) -> float:
        for b in gr.boxes:
            x += b.gap * st
            self.page.placed.append(Placed(i, x, b, margin))
            x += b.w * st
        return x


def compose(files: list[str], picker, spacer, cfg, geoms, bank, joiner=None, typesetter=None,
            checker=None, pager=None, wrapper=None) -> Layout:
    """pager — ⑥ 6.2b TaskPager (pager.py): правила розриву задач між сторінками; None — задача рветься де завгодно."""
    L = Layout(picker, spacer, cfg, geoms, bank, joiner, typesetter, checker, wrapper)
    for k, f in enumerate(files):
        with open(f, encoding="utf-8") as fh:
            lines = fh.read().strip("\n").split("\n")
        if pager is not None:
            pager.add_task(L, lines, first=(k == 0))
        else:
            L.add_task(lines, first=(k == 0))
    if not L.pages:
        L.new_page()
    return L

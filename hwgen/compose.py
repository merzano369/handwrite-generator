"""Етап 4/6: розмітка → рядки → сторінки.

Розмітка (solutions/NN.txt):
  * один рядок файлу = один рядок на сторінці; порожній рядок = порожня лінія; «%…» — коментар;
  * формули в $…$, текст — як є;
  * директиви: @center (решта рядка по центру), @right (до правого краю),
    @rightlow (до правого краю на нижній лінії високого блоку), @at(0.4) (з 40 % ширини).

Компонувальник:
  * кладе атоми по відрізках робочої зони лінії (оминаючи дірки);
  * переносить довгий рядок по знаку (=, +, − …) з повтором знака на новому рядку,
    текст — по пробілах;
  * рахує, скільки ліній займає високий блок, перевіряючи зіткнення з попередніми рядками;
  * високий рядок не розривається між сторінками; сторінки чергують фони odd/even.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .boxes import Atom, Box, Typesetter, hpack

DIR_RE = re.compile(r"@(center|rightlow|right|at\(([0-9.]+)\))")


# ------------------------------------------------------------- геометрія фону ----

class PageGeom:
    def __init__(self, img_path: str):
        base = img_path.rsplit(".", 1)[0]
        with open(base + ".json", encoding="utf-8") as fh:
            self.info = json.load(fh)
        self.img_path = img_path
        self.W, self.H = self.info["size"]
        self.lines = self.info["lines"]
        self.n = len(self.lines)

    def _xn(self, x):
        return (np.asarray(x, float) - self.W / 2) / self.W

    def y(self, i: int, x):
        return np.polyval(self.lines[i]["coef"], self._xn(x))

    def step(self, i: int, x):
        return np.polyval(self.lines[i]["step_coef"], self._xn(x))

    def angle(self, i: int, x: float) -> float:
        c = np.polyder(np.poly1d(self.lines[i]["coef"]))
        return math.atan(c(self._xn(x)) / self.W)

    def segments(self, i: int) -> list[tuple[float, float]]:
        return [tuple(s) for s in self.lines[i]["write_segments"]]

    def margin_segments(self, i: int) -> list[tuple[float, float]]:
        return [tuple(s) for s in self.lines[i].get("margin_segments", [])]

    def span(self, i: int) -> tuple[float, float]:
        s = self.segments(i)
        return (s[0][0], s[-1][1]) if s else (0, 0)


# ------------------------------------------------------------------ розмітка ----

def parse_markup_line(line: str):
    """→ список частин [(mode, arg, [(«text»|«math», str), …]), …]."""
    parts = []
    mode, arg = "left", None
    cur = []
    # розбити на $…$ і текст
    chunks = re.split(r"(\$[^$]*\$)", line)
    for ch in chunks:
        if not ch:
            continue
        if ch.startswith("$") and ch.endswith("$") and len(ch) >= 2:
            cur.append(("math", ch[1:-1]))
            continue
        pos = 0
        for m in DIR_RE.finditer(ch):
            t = ch[pos:m.start()]
            if t.strip():
                cur.append(("text", t))
            if cur:
                parts.append((mode, arg, cur))
            cur = []
            name = m.group(1)
            if name.startswith("at("):
                mode, arg = "at", float(m.group(2))
            else:
                mode, arg = name, None
            pos = m.end()
        t = ch[pos:]
        if t:
            cur.append(("text", t))
    if cur:
        parts.append((mode, arg, cur))
    return parts


@dataclass
class Placed:
    atom: Atom
    x: float            # px сторінки
    line: int           # індекс лінії розлиновки (базова)
    seed: int = 0


@dataclass
class Page:
    number: int
    geom: PageGeom
    placed: list = field(default_factory=list)
    extents: list = field(default_factory=list)   # (line, x0, x1, верх, низ) — рамки чорнила
    occ: object = None                             # растр зайнятості чорнилом (1/4 роздільності)
    occ_far: object = None                         # лише елементи, що виходять за межі своєї лінії


class Composer:
    def __init__(self, ts: Typesetter, cfg: dict, geoms: dict[str, PageGeom], verbose=False):
        self.ts = ts
        self.cfg = cfg
        self.geoms = geoms
        self.pages: list[Page] = []
        self.cursor = 0
        self.verbose = verbose
        self.text_scale = cfg["hand"]["text_scale"]
        self.warnings: list[str] = []
        self._seed = 0

    # --------------------------------------------------------------- сторінки ----
    def new_page(self):
        n = len(self.pages) + 1
        g = self.geoms["odd" if n % 2 == 1 else "even"]
        self.pages.append(Page(n, g))
        self.cursor = 0
        if n == 1:
            self.header()

    @property
    def page(self) -> Page:
        return self.pages[-1]

    def header(self):
        P = self.cfg["page"]
        g = self.page.geom
        s = P.get("header_scale", 1.0)
        title = hpack(self.ts.text_atoms(P["header_title"], s))
        mark = hpack(self.ts.text_atoms(P["header_margin"], s * 0.95))
        for i in range(min(3, g.n)):
            ms = g.margin_segments(i)
            st = g.step(i, g.W * 0.2) * self.text_scale
            best = max(ms, key=lambda ab: ab[1] - ab[0]) if ms else None
            if best and (best[1] - best[0]) >= mark.w * st * 0.95 or i == 2:
                if best:
                    x = max(best[0], best[1] - mark.w * st)
                    self.page.placed.append(Placed(Atom(mark), x, i, self._next_seed()))
                    self._occ_add([(Atom(mark), x)], i)
                a, b = g.span(i)
                stc = g.step(i, (a + b) / 2) * self.text_scale
                self.page.placed.append(Placed(Atom(title), (a + b) / 2 - title.w * stc / 2, i, self._next_seed()))
                self._occ_add([(Atom(title), (a + b) / 2 - title.w * stc / 2)], i)
                self.page.extents.append((i, a, b, max(title.h, mark.h), -max(title.d, mark.d)))
                self.cursor = i + 1
                return

    def _next_seed(self):
        self._seed += 1
        return self._seed

    # ------------------------------------------------------------------ задачі ----
    def add_task(self, lines: list[str], first: bool):
        if not self.pages:
            self.new_page()
        if not first:
            for _ in range(self.cfg["page"]["blank_lines_between_tasks"]):
                self.blank()
        for raw in lines:
            line = raw.rstrip("\n")
            if line.strip().startswith("%"):
                continue
            if not line.strip():
                self.blank()
                continue
            self.add_line(line)

    def blank(self):
        if self.cursor > 0:
            self.cursor += 1

    def atoms_for(self, chunks) -> list[Atom]:
        atoms: list[Atom] = []
        for kind, txt in chunks:
            if kind == "text":
                new = self.ts.text_atoms(txt)
            else:
                new = self.ts.math_atoms(txt)
                if atoms and new:
                    new[0].gap = self.cfg["layout"]["word_space"] * 0.6
            if atoms and new and kind == "text" and not txt.startswith(" "):
                new[0].gap = self.ts.jit(self.cfg["layout"]["gap"])
            if new and new[0].cls == "space" and len(new) > 1 and kind == "text":
                new[1].gap = self.cfg["layout"]["word_space"]
            atoms.extend(new)
        # прибрати порожні пробіли на краях
        while atoms and atoms[0].cls == "space":
            atoms.pop(0)
        while atoms and atoms[-1].cls == "space":
            atoms.pop()
        return atoms

    def add_line(self, line: str):
        parts = [(mode, arg, self.atoms_for(ch)) for mode, arg, ch in parse_markup_line(line)]
        parts = [p for p in parts if p[2]]
        low_part = None
        if parts and parts[-1][0] == "rightlow":
            low_part = parts.pop()
        queue = parts
        cont = False
        while queue:
            queue, info = self.place_output_line(queue, cont)
            cont = True
        if low_part:
            self.place_rightlow(low_part[2], info)

    # ------------------------------------------------------- один рядок сторінки ----
    def place_output_line(self, parts, cont: bool):
        """Розміщує скільки влізе з parts на одну (можливо високу) лінію. Повертає (залишок, info)."""
        for attempt in range(3):
            if not self.pages or self.cursor >= self.page.geom.n:
                self.new_page()
            g = self.page.geom
            i = self.cursor
            layout, rest = self._fit(parts, i, cont)
            h = max((a.box.h for a, _ in layout), default=0.0)
            d = max((a.box.d for a, _ in layout), default=0.0)
            # шукати базову лінію без зіткнень; спершу — спробувати трохи зсунути рядок праворуч
            if i < g.n and self._collides(i, layout, h):
                nudged = self._try_nudge(i, layout, h)
                if nudged is not None:
                    layout = nudged
                else:
                    while i < g.n and self._collides(i, layout, h):
                        i += 1
            below = max(0, math.ceil(d - 0.5)) if d > 0.55 else 0
            if i + below >= g.n:
                if self.cursor == 0 and attempt > 0:
                    self.warnings.append("рядок не вміщається на порожній сторінці")
                    break
                self.new_page()
                continue
            if i != self.cursor:
                layout, rest = self._fit(parts, i, cont)   # ширини на новій лінії можуть відрізнятися
            break
        for a, x in layout:
            self.page.placed.append(Placed(a, x, i, self._next_seed()))
        st = g.step(i, g.W / 2) * self.text_scale
        for a, x in layout:
            self.page.extents.extend(_ink_extents(a, x, st, i))
        self._occ_add(layout, i)
        info = dict(line=i, below=below, page=self.page.number)
        self.cursor = i + 1 + below
        return rest, info

    OCC = 4  # зменшення растра зайнятості

    def _occ(self) -> np.ndarray:
        if self.page.occ is None:
            g = self.page.geom
            self.page.occ = np.zeros((g.H // self.OCC + 1, g.W // self.OCC + 1), np.uint8)
            self.page.occ_far = np.zeros_like(self.page.occ)
        return self.page.occ

    def _raster_items(self, layout, i: int, only_far: bool):
        """Маски чорнила атомів рядка (без випадкових відхилень) у растрі зайнятості.
        only_far — лише елементи, що виходять за межі своєї лінії (верх > 0,95 або низ < −0,45)."""
        import cv2
        from .boxes import GItem
        g = self.page.geom
        q = self.OCC
        out = []
        for a, x in layout:
            st = float(g.step(i, x)) * self.text_scale
            structural = getattr(a, "tall", False)
            for it in a.box.items:
                if isinstance(it, GItem):
                    gv = it.g
                    top = it.y + gv.ascent * it.sy
                    bot = it.y - gv.descent * it.sy
                    # «далекі» — лише структурні елементи (дроби, межі, системи) або справді великі виходи;
                    # звичайні виносні літер (у, р, д, б) сусідніх рядків, як у живому письмі, можуть заходити одне в одне
                    far = (structural and (top > 0.95 or bot < -0.32)) or top > 1.15 or bot < -0.6
                    if only_far and not far:
                        continue
                    X = x + it.x * st
                    Y = float(g.y(i, X)) - it.y * st
                    kx, ky = st / gv.step_px * it.sx, st / gv.step_px * it.sy
                    w, h = max(1, int(gv.w_px * kx / q)), max(1, int(gv.h_px * ky / q))
                    m = cv2.resize((self.ts.G.image(gv) > 0.3).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.15
                    out.append((int((Y - gv.baseline_px * ky) / q), int(X / q), m))
                else:
                    ys = [p[1] for p in it.pts]
                    if only_far and not ((structural and (max(ys) > 0.95 or min(ys) < -0.32)) or max(ys) > 1.15 or min(ys) < -0.6):
                        continue
                    pts = np.array([[(x + px * st) / q, (float(g.y(i, x + px * st)) - py * st) / q] for px, py in it.pts])
                    x0, y0 = np.floor(pts.min(0)).astype(int) - 2
                    x1, y1 = np.ceil(pts.max(0)).astype(int) + 2
                    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    cv2.polylines(m, [(pts - [x0, y0]).astype(np.int32)], False, 1, max(1, int(0.05 * st / q)))
                    out.append((y0, x0, m.astype(bool)))
        return out

    def _occ_add(self, layout, i: int):
        occ = self._occ()
        for y0, x0, m in self._raster_items(layout, i, only_far=False):
            self._blit(occ, y0, x0, m, write=True)
        for y0, x0, m in self._raster_items(layout, i, only_far=True):
            self._blit(self.page.occ_far, y0, x0, m, write=True)

    @staticmethod
    def _blit(occ, y0, x0, m, write=False) -> int:
        H, W = occ.shape
        h, w = m.shape
        ya, xa = max(y0, 0), max(x0, 0)
        yb, xb = min(y0 + h, H), min(x0 + w, W)
        if ya >= yb or xa >= xb:
            return 0
        sub = m[ya - y0:yb - y0, xa - x0:xb - x0]
        if write:
            occ[ya:yb, xa:xb] |= sub.astype(np.uint8)
            return 0
        return int((occ[ya:yb, xa:xb].astype(bool) & sub).sum())

    def _try_nudge(self, i: int, layout, h: float):
        """Зсув усього рядка праворуч на 0,15–0,6 кроку, якщо так зникає зіткнення й рядок вміщається."""
        g = self.page.geom
        if not layout:
            return None
        st = float(g.step(i, layout[0][1])) * self.text_scale
        a0, a1 = g.span(i)
        right = max(x + a.box.w * st for a, x in layout)
        for k in (0.15, 0.3, 0.45, 0.6):
            dx = k * st
            if right + dx > a1 + 0.1 * st:
                break
            cand = [(a, x + dx) for a, x in layout]
            if not self._collides(i, cand, h):
                return cand
        return None

    def _collides(self, i: int, layout, h: float) -> bool:
        """Чи перетинається чорнило рядка (на лінії i) з уже розміщеним чорнилом сторінки."""
        import cv2
        if self.page.occ is None:
            return False
        # невеликий запас (1 клітинка ≈ 0,035 кроку): штрихи сусідніх рядків не торкаються
        # запас більший за випадкові відхилення рендеру (поворот ±2°, дрейф, зсув): ≈0,07 кроку для високих елементів
        dil = cv2.dilate(self.page.occ, np.ones((7, 7), np.uint8))
        dil_far = cv2.dilate(self.page.occ_far, np.ones((3, 3), np.uint8))
        lim = int(self.cfg["layout"].get("collision_cells", 2))
        hits = 0
        # високі/глибокі елементи цього рядка vs усе чорнило вище
        for y0, x0, m in self._raster_items(layout, i, only_far=True):
            hits += self._blit(dil, y0, x0, m)
            if hits > lim:
                return True
        # звичайний текст цього рядка vs високі/глибокі елементи рядків вище
        # (звичайні виносні сусідніх рядків, як у живому почерку, можуть заходити один в одного)
        for y0, x0, m in self._raster_items(layout, i, only_far=False):
            hits += self._blit(dil_far, y0, x0, m)
            if hits > lim:
                return True
        # звичайний текст vs звичайний текст: виносні можуть заходити між літерами, але не накладатися масово
        heavy = 0
        for y0, x0, m in self._raster_items(layout, i, only_far=False):
            heavy += self._blit(self.page.occ, y0, x0, m)
            if heavy > int(self.cfg["layout"].get("text_overlap_cells", 12)):
                return True
        return False

    def _fit(self, parts, i: int, cont: bool):
        """Розкладка частин на лінії i. Повертає ([(atom, x)], залишок parts)."""
        g = self.page.geom
        segs = g.segments(i)
        if not segs:
            return [], parts
        L = self.cfg["layout"]
        a0, a1 = segs[0][0], segs[-1][1]
        indent = self.cfg["page"]["first_indent"] * g.step(i, a0)
        x = a0 + (0 if cont else indent)
        out = []
        st_fn = lambda xx: g.step(i, xx) * self.text_scale
        for pi, (mode, arg, atoms) in enumerate(parts):
            w = hpack(atoms).w
            stm = st_fn((a0 + a1) / 2)
            if mode == "center":
                x = max(x + (L["word_space"] * stm if out else 0), (a0 + a1) / 2 - w * stm / 2)
            elif mode == "right":
                x = max(x + (L["word_space"] * stm if out else 0), a1 - w * stm)
            elif mode == "at":
                x = max(x + (L["word_space"] * stm if out else 0), a0 + arg * (a1 - a0))
            elif out:
                x += L["word_space"] * stm
            if mode in ("center", "right", "at") and x + w * stm > a1:
                if not out:
                    x = max(a0, a1 - w * stm)
            placed, k, x_end = self._pack(atoms, x, segs, st_fn, allow_break=mode in ("left", "at"))
            if k < len(atoms):
                if not placed and out:
                    # частина не влізла після попередніх — з нового рядка
                    return out, parts[pi:]
                out.extend(placed)
                rest_atoms = atoms[k:]
                if placed and placed[-1][0].brk and placed[-1][0].brk.strip():
                    dup = self._dup(placed[-1][0])
                    rest_atoms = [dup] + rest_atoms
                while rest_atoms and rest_atoms[0].cls == "space":
                    rest_atoms = rest_atoms[1:]
                if rest_atoms:
                    rest_atoms[0].gap = 0.0
                return out, [("left", None, rest_atoms)] + parts[pi + 1:]
            out.extend(placed)
            x = x_end
        return out, []

    def _pack(self, atoms, x, segs, st_fn, allow_break=True):
        """Пакує атоми з позиції x; повертає (розміщені, скільки взято, x_кінця)."""
        placed = []
        si = 0
        while si < len(segs) and segs[si][1] < x:
            si += 1
        last_break = None
        last_rel = None
        break_list = []
        x_start = x
        for k, a in enumerate(atoms):
            st = st_fn(x)
            gap = a.gap * st if placed else 0.0
            if a.cls == "space" and not placed:
                continue
            nx = x + gap
            end = nx + a.box.w * st
            # перескочити дірку
            while si < len(segs) and end > segs[si][1]:
                if si + 1 < len(segs) and segs[si + 1][1] - segs[si + 1][0] > a.box.w * st:
                    si += 1
                    nx = max(nx, segs[si][0])
                    end = nx + a.box.w * st
                else:
                    break
            if si == len(segs) - 1 and end > segs[si][1] + 0.15 * st:
                # короткий «хвіст» (≤ 0,45 кроку за край зони) — дописати, а не переносити заради 1–2 знаків
                rest_w = end + sum((b.gap + b.box.w) * st for b in atoms[k + 1:])
                if rest_w <= segs[si][1] + 0.45 * st:
                    xx = nx
                    for j, b in enumerate(atoms[k:]):
                        if j:
                            xx += b.gap * st
                        placed.append((b, xx))
                        xx += b.box.w * st
                    return placed, len(atoms), xx
            if si >= len(segs) or end > segs[si][1] + 0.15 * st:
                # перенос: краще по «=»/«≈», якщо рядок при цьому заповнений хоча б на break_min_fill
                span = max(1.0, segs[-1][1] - x_start)
                if allow_break and last_rel is not None and last_rel != last_break:
                    xr = placed[last_rel][1] + placed[last_rel][0].box.w * st
                    if (xr - x_start) / span >= self.cfg["layout"]["break_min_fill"]:
                        last_break = last_rel
                # перелік «p₁=0,3; p₂=0,6; …» — краще після «; », ніж посеред присвоєння «q₂=»
                if allow_break and last_break is not None and placed[last_break][0].cls == "rel":
                    xb = placed[last_break][1]
                    for bi in reversed(break_list):
                        if bi < last_break and placed[bi][0].brk == " " and xb - placed[bi][1] < 2.5 * st:
                            last_break = bi
                            break
                fill = (x - x_start) / span
                if allow_break and last_break is not None:
                    # залишок після переносу коротший за ~1 крок → краще попередній перенос
                    rem_w = sum((b.gap + b.box.w) for b in atoms[last_break + 1:])
                    if rem_w < 1.0 and len(break_list) > 1:
                        for bi in reversed(break_list[:-1]):
                            xb = placed[bi][1] + placed[bi][0].box.w * st
                            if (xb - x_start) / span >= 0.5:
                                last_break = bi
                                break
                if allow_break and last_break is not None and fill >= self.cfg["layout"]["break_min_fill"] * 0.5:
                    keep = placed[:last_break + 1]
                    xe = keep[-1][1] + keep[-1][0].box.w * st if keep else x_start
                    return keep, last_break + 1, xe
                if placed:
                    return placed, k, x
                # атом ширший за весь рядок — кладемо як є
                self.warnings.append(f"занадто широкий фрагмент ({a.box.w:.1f} кроків)")
                placed.append((a, nx))
                return placed, k + 1, end
            placed.append((a, nx))
            if a.brk:
                last_break = len(placed) - 1
                break_list.append(last_break)
                if a.cls == "rel" or a.brk == " ":
                    last_rel = len(placed) - 1
            x = end
        return placed, len(atoms), x

    def _dup(self, a: Atom) -> Atom:
        sym = a.brk
        b = self.ts.glyph_box(sym, 1.0) or Box()
        return Atom(b, a.cls, gap=0.0, brk=sym)

    def place_rightlow(self, atoms, info):
        if info is None:
            return
        g = self.page.geom
        i = min(info["line"] + info["below"], g.n - 1)
        a0, a1 = g.span(i)
        st = g.step(i, a1) * self.text_scale
        w = hpack(atoms).w * st
        x = a1 - w
        # не налазити на розміщене на цій лінії й на нижню частину високого блоку лінії вище
        L0 = info["line"]
        occupied = [e for e in self.page.extents
                    if (e[0] == i and e[3] > -0.5) or (e[0] == L0 and e[0] != i and e[4] < -(i - L0) + 0.9)]
        right_edge = max((e[2] for e in occupied), default=a0)
        if right_edge + self.cfg["layout"]["word_space"] * st > x and right_edge + 0.3 * st + w <= a1:
            x = a1 - w
        if any(e[2] > x for e in occupied):
            i = self.cursor
            if i >= g.n:
                self.new_page()
                g = self.page.geom
                i = 0
            a0, a1 = g.span(i)
            x = a1 - w
            self.cursor = i + 1
        xx = x
        for a in atoms:
            xx += a.gap * st
            self.page.placed.append(Placed(a, xx, i, self._next_seed()))
            self.page.extents.extend(_ink_extents(a, xx, st, i))
            self._occ_add([(a, xx)], i)
            xx += a.box.w * st
        self.cursor = max(self.cursor, i + 1)


def compose(task_files: list[str], ts: Typesetter, cfg: dict, geoms: dict) -> Composer:
    c = Composer(ts, cfg, geoms)
    for k, f in enumerate(task_files):
        with open(f, encoding="utf-8") as fh:
            lines = fh.read().strip("\n").split("\n")
        c.add_task(lines, first=(k == 0))
    return c


def _ink_extents(a: Atom, x: float, st: float, line: int):
    """Рамки чорнила елементів атома: (лінія, x0, x1, верх, низ) — верх/низ у кроках від базової лінії."""
    from .boxes import GItem, SItem
    out = []
    for it in a.box.items:
        if isinstance(it, GItem):
            g = it.g
            pad = 4.0 / g.step_px
            x0 = x + (it.x + pad * it.sx) * st
            x1 = x + (it.x + (g.width - pad) * it.sx) * st
            top = it.y + (g.ascent - pad) * it.sy
            bot = it.y - (g.descent - pad) * it.sy
        else:
            xs = [p[0] for p in it.pts]
            ys = [p[1] for p in it.pts]
            x0, x1 = x + min(xs) * st, x + max(xs) * st
            top, bot = max(ys) + 0.03, min(ys) - 0.03
        out.append((line, x0, x1, top, bot))
    return out

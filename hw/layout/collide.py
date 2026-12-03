"""⑥ 6.2a Зіткнення чорнила між рядками й межі сторінки — під час верстки.

Відбиток рядка (LineFootprint) — клітинки сторінки (cell_px), у яких є чорнило рядка. Точки чорнила беруться
з альфи гліфів (поріг threshold, крок stride_px) і переводяться на сторінку ТИМИ САМИМИ матрицями, що й у рендері
(glyph_transform, glyph_matrix_xy): перспектива, нахил лінії, масштаб, розтягнуті гліфи. Лінії формул (риска
дробу, дах кореня, стики) і з'єднання літер ③ — за своїми точками й товщиною.

Кожна клітинка знає, що в ній:
  TAIL — звичайний текст (гліф рядка, масштаб 1, без зсуву) нижче своєї базової лінії: хвіст «у», «р», «д», «Щ»;
  ASC  — звичайний текст вище висоти малих літер: «б», «в», великі, цифри, крапки «ї»;
  TEXT — решта звичайного тексту (тіло літер на висоті малих) і з'єднання літер ③;
  BODY — формули, лінії формул, степені й індекси (масштаб ≠ 1 або зсув).
Межі зон хвоста й високої частини — з допуском (хвіст — нижче базової + допуск, висока частина — вище висоти
малих літер − допуск): паличка «б» біля самої висоти малих літер — ще висока частина. Незалежна перевірка
(audit.py) бере допуск min_gap, тут — половину: на межі зон перевірка суворіша, і округлення клітинок не
пропускає налазення, яке побачить рендер.
Правило:
  * текст із текстом — зіткнення лише там, де чорнило справді налазить (та сама клітинка); ХВІСТ верхнього рядка
    на ВИСОКІЙ частині нижнього — дозволено (allow_tail_touch, правило автора), нічого не змінюється;
  * біля формул, ліній, степенів — суворо: ближче за min_gap — зіткнення.

InkChecker.check(сторінка, лінія, нові гліфи) → Verdict: ok | clash (зіткнення з рядком вище) | bottom (чорнило
нижче робочої зони — на нову сторінку) | top (вище зони — нижче на лінію) | side (поле, спіраль, дірка).
Робоча зона — маска фону (geom.zone()); позначка на полі (Placed.margin) — поза перевіркою зони.
Незалежна перевірка справжнім рендером — audit.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULTS = {
    "enabled": True,
    "min_gap": 0.04,            # найменший проміжок до чорнила формул / ліній / степенів іншого рядка (кроки);
                                #   текст із текстом — лише справжнє налазення
    "cell_px": 3,               # клітинка відбитка (px сторінки)
    "threshold": 0.1,           # з якої альфи піксель гліфа — чорнило (як у незалежній перевірці audit.py)
    "stride_px": 2,             # крок вибірки точок альфи гліфа (px гліфа)
    "reach_lines": 4,           # з якими рядками вище порівнювати (лінії)
    "allow_tail_touch": True,   # дотик хвоста (у, р, д…) до високої частини рядка нижче (б, в, великі) — дозволено
    "tail_touch_max": None,     # глибина такого дотику (кроки); null — без обмеження
    "x_height": None,           # висота малих літер (кроки); null — виміряти з гліфів x_height_keys
    "x_height_keys": "аонеи",
    "zone": True,               # чорнило — лише в робочій зоні сторінки (маска фону)
    "max_tries": 8,             # скільки разів переставити рядок, поки не стане чисто (далі — попередження)
}

BODY, TAIL, ASC, TEXT = 0, 1, 2, 3


@dataclass
class Verdict:
    ok: bool
    reason: str = ""            # clash | bottom | top | side
    detail: str = ""


class LineFootprint:
    """Клітинки чорнила одного рядка: ink — усе; strict — формули, лінії, степені; text — звичайний текст
    (з хвостами й високими частинами); tail / asc — хвости й високі частини тексту (чисті клітинки)."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray, kinds: np.ndarray, cell: int, step: float):
        self.cell, self.step = cell, step
        self.empty = len(xs) == 0
        if self.empty:
            self.r0 = self.c0 = 0
            self.ink = self.strict = self.text = self.tail = self.asc = np.zeros((0, 0), bool)
            return
        r, c = (ys // cell).astype(int), (xs // cell).astype(int)
        self.r0, self.c0 = int(r.min()), int(c.min())
        shape = (int(r.max()) - self.r0 + 1, int(c.max()) - self.c0 + 1)
        rr, cc = r - self.r0, c - self.c0

        def mask(sel):
            m = np.zeros(shape, bool)
            m[rr[sel], cc[sel]] = True
            return m
        self.ink = mask(np.ones(len(xs), bool))
        self.strict = mask(kinds == BODY)
        self.text = mask(kinds != BODY)
        textbody = mask(kinds == TEXT)
        # клітинка зі змішаним чорнилом — не чиста: хвіст / висока частина лише там, де немає тіла
        self.tail = mask(kinds == TAIL) & ~textbody & ~self.strict
        self.asc = mask(kinds == ASC) & ~textbody & ~self.strict & ~self.tail

    def window(self, mask: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """Частина маски у вікні сторінки [r0, r1) × [c0, c1) (поза відбитком — False)."""
        out = np.zeros((r1 - r0, c1 - c0), bool)
        if self.empty:
            return out
        a0, a1 = max(r0, self.r0), min(r1, self.r0 + mask.shape[0])
        b0, b1 = max(c0, self.c0), min(c1, self.c0 + mask.shape[1])
        if a1 > a0 and b1 > b0:
            out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = mask[a0 - self.r0:a1 - self.r0, b0 - self.c0:b1 - self.c0]
        return out

    def bounds(self) -> tuple[int, int, int, int]:
        return self.r0, self.r0 + self.ink.shape[0], self.c0, self.c0 + self.ink.shape[1]


class InkPoints:
    """Точки чорнила (px сторінки) розставлених гліфів і ліній рядка, з видом точки (BODY / TAIL / ASC)."""

    def __init__(self, cfg: dict, lib, text_scale: float, x_height: float, joins=None):
        self.cfg, self.lib, self.ts, self.xh, self.joins = cfg, lib, text_scale, x_height, joins
        self._glyph: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def glyph_points(self, rec) -> tuple[np.ndarray, np.ndarray]:
        """(u, v) пікселів чорнила альфи гліфа (px гліфа), з кроком stride_px. Кеш."""
        r = self._glyph.get(rec.file)
        if r is None:
            a = self.lib.alpha(rec)
            s = max(1, int(self.cfg["stride_px"]))
            m = a >= self.cfg["threshold"]
            sub = m[::s, ::s]
            v, u = np.nonzero(sub)
            u, v = u * s + 0.5 * (s - 1), v * s + 0.5 * (s - 1)
            # тонкі штрихи можуть проскочити між кроками вибірки — додати контур
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            if cnt:
                c = np.concatenate([k.reshape(-1, 2) for k in cnt])
                u, v = np.concatenate([u, c[:, 0]]), np.concatenate([v, c[:, 1]])
            r = (u.astype(np.float64), v.astype(np.float64))
            self._glyph[rec.file] = r
        return r

    @staticmethod
    def _apply(M: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return M[0, 0] * u + M[0, 1] * v + M[0, 2], M[1, 0] * u + M[1, 1] * v + M[1, 2]

    @staticmethod
    def stroke_points(P: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
        """Точки смуги товщиною width уздовж ламаної P (px сторінки), крок ≈ 1 px."""
        P = np.asarray(P, float)
        if len(P) == 1:
            P = np.vstack([P, P])
        out_x, out_y = [], []
        half = max(width / 2.0, 0.5)
        offs = np.arange(-half, half + 1e-9, 1.0)
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.hypot(*(b - a)))
            n = max(2, int(math.ceil(L)) + 1)
            t = np.linspace(0.0, 1.0, n)[:, None]
            Q = a + (b - a) * t
            d = (b - a) / L if L > 1e-9 else np.array([1.0, 0.0])
            nrm = np.array([-d[1], d[0]])
            pts = (Q[:, None, :] + offs[None, :, None] * nrm[None, None, :]).reshape(-1, 2)
            out_x.append(pts[:, 0])
            out_y.append(pts[:, 1])
        return np.concatenate(out_x), np.concatenate(out_y)

    def of(self, page, line: int, placed: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(x, y, вид, чи на полі) усіх точок чорнила placed (усі — на лінії line)."""
        from ..render.page import glyph_transform
        from ..typeset.render import glyph_matrix_xy, to_page
        from ..typeset.box import GlyphItem
        g = page.geom
        X, Y, K, Mg = [], [], [], []

        def add(x, y, kind, margin):
            X.append(x)
            Y.append(y)
            K.append(np.full(len(x), kind, np.int8) if np.isscalar(kind) else kind)
            Mg.append(np.full(len(x), margin, bool))

        for pl in placed:
            piece = pl.box.piece
            margin = bool(getattr(pl, "margin", False))
            if hasattr(piece, "box") and hasattr(piece, "ink_profile"):            # ⑥ складена формула — тіло
                st = g.step(line, pl.x) * self.ts
                for it in piece.box.items:
                    if isinstance(it, GlyphItem):
                        x0, y0, th = to_page(g, line, pl.x, st, it.x, it.y)
                        k = st / it.rec.step_px
                        u, v = self.glyph_points(it.rec)
                        x, y = self._apply(glyph_matrix_xy(it.rec, x0, y0, k * it.sx, k * it.sy, th), u, v)
                        add(x, y, BODY, margin)
                    elif hasattr(it, "pts") and hasattr(it, "width"):               # риска, дах, стик
                        P = np.array([to_page(g, line, pl.x, st, px, py)[:2] for px, py in it.pts], float)
                        x, y = self.stroke_points(P, it.width * st)
                        add(x, y, BODY, margin)
                continue
            rec = pl.box.rec
            if rec is None:
                continue
            u, v = self.glyph_points(rec)
            x, y = self._apply(glyph_transform(g, line, pl.x, piece, rec, self.ts), u, v)
            text = getattr(piece, "scale", 1.0) == 1.0 and getattr(piece, "dy", 0.0) == 0.0
            if text:
                h = (rec.baseline_px - v) / rec.step_px                       # висота над базовою (кроки)
                band = 0.5 * float(self.cfg["min_gap"])                    # половина допуску audit.py
                kind = np.where(h < band, TAIL, np.where(h > self.xh - band, ASC, TEXT)).astype(np.int8)
            else:
                kind = BODY
            add(x, y, kind, margin)
        if self.joins is not None:                                            # ③ з'єднання літер — тіло тексту
            from ..layout.simple import Page
            from ..render.page import join_lines
            sub = Page(page.number, g, list(placed))
            for pts, w, _, _, _ in join_lines(sub, self.ts, self.joins):
                x, y = self.stroke_points(pts, float(np.mean(w)))
                add(x, y, TEXT, False)
        if not X:
            e = np.zeros(0)
            return e, e, np.zeros(0, np.int8), np.zeros(0, bool)
        return np.concatenate(X), np.concatenate(Y), np.concatenate(K), np.concatenate(Mg)


def measure_x_height(lib, profiles, keys: str) -> float:
    """Висота малих літер (кроки): медіана верху чорнила варіантів keys (профілі ④)."""
    tops = []
    for k in keys:
        for rec in lib.variants(k):
            p = profiles.get(rec)
            ok = np.flatnonzero(np.isfinite(p.left))
            if len(ok):
                tops.append(p.y0 + (ok.max() + 1) * p.bin)
    if not tops:
        raise ValueError(f"layout.collide: немає гліфів {keys!r} для висоти малих літер — задайте x_height")
    return float(np.median(tops))


class InkChecker:
    """Перевірка нового рядка: зіткнення з рядками вище (на тій самій сторінці) і межі робочої зони."""

    def __init__(self, cfg: dict, lib, profiles, text_scale: float, joins=None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        xh = self.cfg["x_height"]
        self.x_height = float(xh) if xh is not None else measure_x_height(lib, profiles, self.cfg["x_height_keys"])
        self.points = InkPoints(self.cfg, lib, text_scale, self.x_height, joins)
        self.ts = text_scale
        self._fps: dict[int, dict[int, LineFootprint]] = {}
        self._pending: tuple | None = None
        self._zone_cache: dict[int, tuple] = {}

    # ----------------------------------------------------------- відбиток ----
    def footprint(self, page, line: int, placed: list) -> tuple[LineFootprint, tuple]:
        x, y, kind, margin = self.points.of(page, line, placed)
        st = page.geom.step(line, page.geom.W / 2) * self.ts
        return LineFootprint(x, y, kind, int(self.cfg["cell_px"]), st), (x, y, margin)

    def snapshot(self) -> dict:
        """Запам'ятовані відбитки (для відкату верстки задачі, 6.2b)."""
        return {pg: dict(lines) for pg, lines in self._fps.items()}

    def restore(self, state: dict) -> None:
        self._fps = {pg: dict(lines) for pg, lines in state.items()}
        self._pending = None

    def commit(self, page, line: int, placed: list | None = None) -> None:
        """Запам'ятати відбиток рядка (останній перевірений або побудований з placed)."""
        if placed is not None:
            fp, _ = self.footprint(page, line, placed)
        else:
            assert self._pending is not None and self._pending[:2] == (page.number, line)
            fp = self._pending[2]
        self._fps.setdefault(page.number, {})[line] = fp
        self._pending = None

    # ------------------------------------------------------------ зіткнення ----
    def clash(self, upper: LineFootprint, lower: LineFootprint) -> tuple[bool, int]:
        """(чи зіткнення, скільки клітинок дозволеного дотику хвоста до високої частини)."""
        if upper.empty or lower.empty:
            return False, 0
        g = int(math.ceil(self.cfg["min_gap"] * min(upper.step, lower.step) / upper.cell))
        a0, a1, b0, b1 = upper.bounds()
        c0, c1, d0, d1 = lower.bounds()
        r0, r1 = max(a0, c0 - g), min(a1, c1 + g)
        q0, q1 = max(b0, d0 - g), min(b1, d1 + g)
        if r1 <= r0 or q1 <= q0:
            return False, 0
        kernel = np.ones((2 * g + 1, 2 * g + 1), np.uint8) if g > 0 else None
        R0, R1, Q0, Q1 = r0 - g, r1 + g, q0 - g, q1 + g          # ширше на g: розширення бачить чорнило біля краю

        def near(m):                                          # маска нижнього рядка, розширена на min_gap
            w = lower.window(m, R0, R1, Q0, Q1)
            if kernel is not None:
                w = cv2.dilate(w.astype(np.uint8), kernel).astype(bool)
            return w[g:g + r1 - r0, g:g + q1 - q0]

        def up(m):
            return upper.window(m, r0, r1, q0, q1)

        def lo(m):
            return lower.window(m, r0, r1, q0, q1)

        # біля формул, ліній, степенів — суворо, з проміжком min_gap
        bad = (up(upper.strict) & near(lower.ink)) | (up(upper.ink) & near(lower.strict))
        u_text, l_text = up(upper.text), lo(lower.text)
        if not self.cfg["allow_tail_touch"]:
            bad |= u_text & l_text
            return bool(bad.any()), 0
        u_tail, l_asc = up(upper.tail), lo(lower.asc)
        # текст із текстом — лише справжнє налазення; хвіст на високій частині — дозволено
        bad |= (u_text & ~u_tail & l_text) | (u_text & l_text & ~l_asc)
        touch = u_tail & l_asc & ~bad
        mx = self.cfg["tail_touch_max"]
        if not bad.any() and mx is not None and touch.any():
            rows = np.flatnonzero(touch.any(1))
            if (rows.max() - rows.min() + 1) * upper.cell > float(mx) * upper.step:
                return True, int(touch.sum())
        return bool(bad.any()), int(touch.sum())

    # ----------------------------------------------------------------- зона ----
    def _zone(self, geom) -> tuple | None:
        z = geom.zone() if hasattr(geom, "zone") else None
        if z is None:
            return None
        key = id(geom)
        c = self._zone_cache.get(key)
        if c is None:
            cols = z.any(0)
            top = np.where(cols, z.argmax(0), z.shape[0])
            bot = np.where(cols, z.shape[0] - 1 - z[::-1].argmax(0), -1)
            c = (z, top, bot)
            self._zone_cache[key] = c
        return c

    def zone_verdict(self, geom, x: np.ndarray, y: np.ndarray, margin: np.ndarray, x_end: float | None = None) -> Verdict:
        """x_end — правий кінець лінії (px): чорнило правіше — вихід убік (side), навіть якщо стовпчик має зону вище/нижче
        (знімок під кутом) — перестановка рядка на іншу лінію тут не допоможе (⑥ 6.2c: занадто широкий фрагмент)."""
        zc = self._zone(geom) if self.cfg["zone"] else None
        if zc is None or not len(x):
            return Verdict(True)
        z, top, bot = zc
        H, W = z.shape
        keep = ~margin
        x, y = x[keep], y[keep]
        if not len(x):
            return Verdict(True)
        xi = np.clip(np.round(x).astype(int), 0, W - 1)
        yi = np.round(y).astype(int)
        inside_img = (x >= 0) & (x < W) & (yi >= 0) & (yi < H)
        out = ~inside_img.copy()
        out[inside_img] = ~z[yi[inside_img], xi[inside_img]]
        if not out.any():
            return Verdict(True)
        has = bot[xi] >= 0                                     # у стовпчику є зона (інакше — поле, спіраль)
        if x_end is not None:
            has &= x <= x_end
        below = out & has & (yi > bot[xi])
        above = out & has & (yi < top[xi])
        n = int(out.sum())
        if below.any():
            return Verdict(False, "bottom", f"{int(below.sum())} точок нижче робочої зони")
        if above.any():
            return Verdict(False, "top", f"{int(above.sum())} точок вище робочої зони")
        return Verdict(False, "side", f"{n} точок на полі / дірці / спіралі")

    # ------------------------------------------------------------ перевірка ----
    def check(self, page, line: int, placed: list) -> Verdict:
        fp, (x, y, margin) = self.footprint(page, line, placed)
        self._pending = (page.number, line, fp)
        prev = self._fps.get(page.number, {})
        for j in sorted(prev):
            if j < line and line - j <= self.cfg["reach_lines"]:
                hit, _ = self.clash(prev[j], fp)
                if hit:
                    return Verdict(False, "clash", f"чорнило лінії {line} налазить на лінію {j}")
        segs = page.geom.segments(line)
        return self.zone_verdict(page.geom, x, y, margin, segs[-1][1] if segs else None)

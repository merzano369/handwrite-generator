"""① Розтягування гліфа по вертикалі лише на прямих ділянках (дужки, знак інтеграла).

Рівномірне розтягування витягує й кінці: засічки «[», закруглення «(», гачки «∫» стають видимо розтягнутими.
Тут гліф ділиться на ділянки:
  StretchZoneFinder   — де штрих прямий (ширина як у штриха, центр лежить на прямій): ці рядки можна тягнути;
  VerticalStretcher   — нова альфа: рядки поза ділянками копіюються 1:1, ділянки розтягуються (лише по y,
                        одне перетворення — без швів; горизонтальна товщина штриха не змінюється);
  StretchedGlyphs     — «віртуальний» GlyphRec розтягнутого гліфа (своя альфа в бібліотеці, origin — джерело),
                        з кешем. Далі з ним працює все як зі звичайним гліфом: растеризатор, компенсація товщини,
                        профілі чорнила, межі боксу.
Координати — px кропу альфи (y вниз).
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

DEFAULTS = {
    "threshold": 0.35,        # з якої альфи піксель — чорнило
    "width_tol": 0.45,        # рядок прямої ділянки: ширина чорнила ≤ товщина штриха × (1 + width_tol)
    "straight_tol": 0.3,      # і центр штриха відхиляється від прямої (у вікні) не більше × товщини штриха
    "window": 0.12,           # вікно перевірки прямоти: частка висоти чорнила (± половина)
    "margin": 0.03,           # ділянка звужується з кожного боку на цю частку висоти чорнила (м'який перехід)
    "min_zone": 0.12,         # коротші ділянки (частка висоти чорнила) не тягнуться
    "min_aspect": 3.0,        # тягнеться лише витягнутий штрих: висота чорнила ≥ min_aspect × товщина штриха
    "end_guard": 0.1,         # верхня й нижня частки висоти чорнила не тягнуться ніколи (закруглення, засічки)
    "balanced": ["{@3", "}@3", "{", "}"],   # симетричні гліфи: ділянка в кожній половині (інакше — найпряміша
                                            #   частина половини), щоб вістря «{» лишалось посередині
    "quant_px": 1,            # приріст висоти округлюється до стількох px (кеш)
}


class StretchZoneFinder:
    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))

    def rows(self, alpha: np.ndarray):
        """Для кожного рядка з чорнилом: (y, лівий x, правий x). Порожні рядки пропускаються."""
        m = alpha >= self.cfg["threshold"]
        ys = np.nonzero(m.any(1))[0]
        out = []
        for y in ys:
            xs = np.nonzero(m[y])[0]
            out.append((int(y), int(xs[0]), int(xs[-1])))
        return out

    def stroke_width(self, rows) -> float:
        w = np.array([r - l + 1 for _, l, r in rows], float)
        return float(np.median(w)) if len(w) else 0.0

    def analyse(self, alpha: np.ndarray):
        """Рядки з чорнилом: y, ширина, відхилення центру від прямої у вікні (px; inf — вікно з розривом)."""
        c = self.cfg
        rows = self.rows(alpha)
        ys = np.array([y for y, _, _ in rows])
        width = np.array([r - l + 1 for _, l, r in rows], float)
        center = np.array([(l + r) / 2 for _, l, r in rows], float)
        ink_h = ys[-1] - ys[0] + 1 if len(ys) else 0
        half = max(2, int(round(c["window"] * ink_h / 2)))
        dev = np.full(len(rows), np.inf)
        for i in range(len(rows)):
            lo, hi = max(0, i - half), min(len(rows), i + half + 1)
            if hi - lo < 3 or ys[hi - 1] - ys[lo] != hi - 1 - lo:      # вікно без розривів
                continue
            yy, cc = ys[lo:hi].astype(float), center[lo:hi]
            k, b = np.polyfit(yy, cc, 1)
            dev[i] = np.abs(cc - (k * yy + b)).max()
        return ys, width, dev, float(np.median(width)) if len(width) else 0.0

    def find(self, alpha: np.ndarray, balanced: bool = False) -> tuple:
        """Прямі ділянки ((y0, y1), …) — рядки [y0, y1) кропу, зверху вниз."""
        c = self.cfg
        ys, width, dev, w0 = self.analyse(alpha)
        if len(ys) < 8:
            return ()
        ink_h = ys[-1] - ys[0] + 1
        if ink_h < c["min_aspect"] * w0:                  # крапка, кома — не штрих
            return ()
        guard = c["end_guard"] * ink_h
        inner = (ys >= ys[0] + guard) & (ys <= ys[-1] - guard)
        narrow = width <= w0 * (1 + c["width_tol"])
        ok = inner & narrow & (dev <= c["straight_tol"] * w0)
        zones = self._runs(ys, ok, ink_h)
        if balanced:
            mid = (ys[0] + ys[-1]) / 2
            for upper in (True, False):
                side = ys < mid if upper else ys >= mid
                if not any((y1 <= mid) if upper else (y0 >= mid) for y0, y1 in zones):
                    z = self._straightest(ys, dev, inner & narrow & side, ink_h)
                    if z is not None:
                        zones = tuple(sorted(zones + (z,)))
        return zones

    def _runs(self, ys, ok, ink_h) -> tuple:
        c = self.cfg
        zones, i = [], 0
        m = int(round(c["margin"] * ink_h))
        while i < len(ys):
            if not ok[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(ys) and ok[j + 1] and ys[j + 1] == ys[j] + 1:
                j += 1
            y0, y1 = int(ys[i]) + m, int(ys[j]) + 1 - m
            if y1 - y0 >= c["min_zone"] * ink_h:
                zones.append((y0, y1))
            i = j + 1
        return tuple(zones)

    def _straightest(self, ys, dev, allowed, ink_h):
        """Ділянка довжиною min_zone з найменшим найбільшим відхиленням серед дозволених рядків (без розривів)."""
        n = int(np.ceil(self.cfg["min_zone"] * ink_h))
        best, best_v = None, np.inf
        for i in range(len(ys) - n + 1):
            sl = slice(i, i + n)
            if not allowed[sl].all() or ys[i + n - 1] - ys[i] != n - 1:
                continue
            v = dev[sl].max()
            if v < best_v:
                best, best_v = (int(ys[i]), int(ys[i]) + n), v
        return best


class VerticalStretcher:
    """Розтягнути рядки ділянок на add_px разом (порівну до довжини), решту — як є."""

    @staticmethod
    def plan(zones: tuple, add_px: int) -> list[tuple[int, int, float]]:
        """[(y0, y1, нова довжина)] для кожної ділянки."""
        total = sum(y1 - y0 for y0, y1 in zones)
        out, left = [], add_px
        for n, (y0, y1) in enumerate(zones):
            a = left if n == len(zones) - 1 else int(round(add_px * (y1 - y0) / total))
            left -= a
            out.append((y0, y1, float(y1 - y0 + a)))
        return out

    @classmethod
    def forward(cls, zones: tuple, add_px: int, y: float) -> float:
        """y кропу джерела → y розтягнутої альфи."""
        shift = 0.0
        for y0, y1, L in cls.plan(zones, add_px):
            if y <= y0:
                break
            if y < y1:
                return y + shift + (y - y0) * (L / (y1 - y0) - 1)
            shift += L - (y1 - y0)
        return y + shift

    @classmethod
    def source_rows(cls, zones: tuple, add_px: int, h: int) -> np.ndarray:
        """Для кожного рядка розтягнутої альфи — рядок джерела (дробовий; поза ділянками — цілий)."""
        out = np.arange(h + add_px, dtype=np.float64)
        shift = 0.0
        src = out.copy()
        for y0, y1, L in cls.plan(zones, add_px):
            o0 = y0 + shift                                  # початок ділянки в новій альфі
            inside = (out >= o0) & (out < o0 + L)
            after = out >= o0 + L
            src[inside] = y0 + (out[inside] - o0) * (y1 - y0) / L
            src[after] = out[after] - (shift + L - (y1 - y0))
            shift += L - (y1 - y0)
        return src

    @classmethod
    def warp(cls, alpha: np.ndarray, zones: tuple, add_px: int) -> np.ndarray:
        if add_px <= 0 or not zones:
            return alpha
        h, w = alpha.shape
        sy = cls.source_rows(zones, add_px, h).astype(np.float32)
        map_y = np.repeat(sy[:, None], w, 1)
        map_x = np.repeat(np.arange(w, dtype=np.float32)[None, :], len(sy), 0)
        return cv2.remap(alpha, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class StretchedGlyphs:
    """Віртуальні гліфи, розтягнуті на прямих ділянках. Альфа реєструється в бібліотеці (lib.add_virtual)."""

    def __init__(self, lib, cfg: dict | None = None):
        self.lib = lib
        self.finder = StretchZoneFinder(cfg)
        self.cfg = self.finder.cfg
        self._zones: dict[str, tuple] = {}
        self._recs: dict[tuple, object] = {}

    def zones(self, rec) -> tuple:
        z = self._zones.get(rec.file)
        if z is None:
            z = self.finder.find(self.lib.alpha(rec), balanced=rec.key in self.cfg["balanced"])
            self._zones[rec.file] = z
        return z

    def make(self, rec, add_px: float):
        """Гліф rec, вищий на add_px px кропу (лише прямі ділянки). None — тягнути нічого (немає ділянок або
        add_px ≤ 0): тоді місце для рівномірного масштабу."""
        q = max(1, int(self.cfg["quant_px"]))
        add = int(round(add_px / q)) * q
        zones = self.zones(rec)
        if add <= 0 or not zones:
            return None
        key = (rec.id, add)
        r = self._recs.get(key)
        if r is None:
            a = VerticalStretcher.warp(self.lib.alpha(rec), zones, add)
            base = VerticalStretcher.forward(zones, add, rec.baseline_px)
            h = a.shape[0]
            r = replace(rec, id=f"{rec.id}~vs{add}", file=f"{rec.file}#vs{add}", h_px=h, baseline_px=base,
                        ascent=base / rec.step_px, descent=(h - base) / rec.step_px, origin=rec.origin or rec.id)
            self.lib.add_virtual(r, a)
            self._recs[key] = r
        return r


SHEET_KEYS = ("[@2", "]@2", "(@2", ")@2", "{@3", "}@3", "|@2", "∫", "∫@2")


def stretch_sheet(lib, out: str, cfg: dict | None = None, keys=SHEET_KEYS, factor: float = 1.8, zoom: int = 2) -> str:
    """Аркуш перевірки: кожен варіант — джерело з позначеними прямими ділянками (зелене), поруч розтягнутий
    на прямих ділянках до factor × висоти і, для порівняння, рівномірно розтягнутий (як було)."""
    from PIL import Image, ImageDraw
    sg = StretchedGlyphs(lib, cfg)
    tiles = []
    for k in keys:
        for rec in lib.variants(k):
            a = lib.alpha(rec)
            h, w = a.shape
            add = int(round(h * (factor - 1)))
            zones = sg.zones(rec)
            r2 = sg.make(rec, add)
            b = lib.alpha(r2) if r2 is not None else a
            u = cv2.resize(a, (w, h + add), interpolation=cv2.INTER_LINEAR)
            H = h + add
            gray = lambda x: (255 - np.clip(x, 0, 1) * 230).astype(np.uint8)
            src = np.stack([gray(a)] * 3, 2)
            for y0, y1 in zones:
                src[y0:y1, :2] = [40, 170, 60]
                src[y0:y1, -2:] = [40, 170, 60]
            pad = lambda im: np.pad(im, ((0, H - im.shape[0]), (4, 4), (0, 0)), constant_values=255)
            tile = np.hstack([pad(src), pad(np.stack([gray(b)] * 3, 2)), pad(np.stack([gray(u)] * 3, 2))])
            tiles.append((f"{rec.id}", tile))
    cols, cell_h = 6, max(t.shape[0] for _, t in tiles) + 22
    cell_w = max(t.shape[1] for _, t in tiles) + 10
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    d = ImageDraw.Draw(img)
    for i, (name, t) in enumerate(tiles):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        img.paste(Image.fromarray(t), (x + 5, y + 18))
        d.text((x + 5, y + 3), f"{name}: zones | stretched | uniform", fill=(0, 0, 0))
    img = img.resize((img.width * zoom, img.height * zoom), Image.NEAREST)
    img.save(out)
    return out

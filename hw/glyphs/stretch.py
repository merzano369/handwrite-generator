"""① Розтягування гліфа по вертикалі лише на прямих ділянках (дужки, знак інтеграла).

Рівномірне розтягування витягує й кінці: засічки «[», закруглення «(», гачки «∫» стають видимо розтягнутими.
Тут гліф ділиться на ділянки:
  StretchZoneFinder   — де штрих прямий (ширина як у штриха, центр лежить на прямій): ці рядки можна тягнути;
  VerticalStretcher   — нова альфа: рядки поза ділянками копіюються 1:1, ділянки розтягуються (лише по y,
                        одне перетворення — без швів; горизонтальна товщина штриха не змінюється);
  StrokeDirection     — direction: along — нові рядки йдуть ЗА НАПРЯМКОМ штриха (похилий, вигнутий «√»), а не
                        строго вертикально: кожен рядок розтягнутої частини зсувається вбік так, щоб штрих
                        продовжувався під своїм кутом; частина під ділянкою зсувається як ціле;
  StretchedGlyphs     — «віртуальний» GlyphRec розтягнутого гліфа (своя альфа в бібліотеці, origin — джерело),
                        з кешем. Далі з ним працює все як зі звичайним гліфом: растеризатор, компенсація товщини,
                        профілі чорнила, межі боксу.
Координати — px кропу альфи (y вниз).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import replace

import cv2
import numpy as np

from ..core.wave import HandWave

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
    "zones": "straight",      # які рядки тягнути: straight — прямі ділянки (дужки, ∫); single — найдовша смуга рядків
                              #   з ОДНИМ штрихом між кінцями (вигнутий довгий штрих «√»)
    "direction": "vertical",  # vertical — нові рядки строго вертикально; along — за напрямком штриха
    "follow": 1.0,            # along: 1 — за місцевим напрямком (вигин зберігається і росте з розтягуванням);
                              #   0 — за середнім напрямком ділянки (вигин не росте); між — суміш
    "direction_sigma": 3.0,   # along: згладжування напрямку штриха (σ, рядків скану)
    # спосіб розтягування (VerticalStretcher)
    "method": "smooth",       # smooth — плавно, без шва, зі згладжуванням; linear — старий (рівномірно в ділянці)
    "spread": 0.06,           # smooth: розмиття ділянок (σ, частка висоти чорнила) — розтягнення плавно росте
                              #   від ×1 і заходить у сусідні рядки; 0 — лише ділянки (з різкою межею)
    "fade_px": 3.0,           # smooth: за скільки px вага гасне до 0 біля кінців, засічок і вістря
    "interp": "cubic",        # smooth: інтерполяція нових рядків (linear | cubic)
    "smooth_full": 1.6,       # smooth: місцеве розтягнення, з якого штрих згладжений повністю (з ×1 — плавно)
    "along_sigma": 3.0,       # smooth: згладжування вздовж штриха (σ, рядків скану): зерно й рваний край
    "grain_sigma": [1.2, 1.2],  # smooth: зерно поперек, лише всередині штриха (σ x, y; px скану)
    "wave": {                 # smooth: невелика хвиля руки в розтягнутій частині (генератор — як у риски дробу)
        "enabled": True,
        "wave_amp": 0.01,     # висота хвилі (кроки лінії гліфа)
        "wave_len": [1.6, 3.2],  # довжина хвилі (кроки), випадково в межах; коротша — дрібне тремтіння
    },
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

    @staticmethod
    def single_rows(alpha: np.ndarray, thr: float) -> np.ndarray:
        """Рядки, де чорнило — одна неперервна смуга (один штрих)."""
        m = alpha >= thr
        runs = (np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 0))), axis=1) == 1).sum(1)
        return runs == 1

    def _single_ok(self, alpha: np.ndarray):
        """zones: single — рядки з одним штрихом між кінцями (end_guard): (ys, ok, ink_h) або None."""
        c = self.cfg
        ys = np.nonzero((alpha >= c["threshold"]).any(1))[0]
        if len(ys) < 8:
            return None
        ink_h = ys[-1] - ys[0] + 1
        guard = c["end_guard"] * ink_h
        one = self.single_rows(alpha, c["threshold"])
        ok = one[ys] & (ys >= ys[0] + guard) & (ys <= ys[-1] - guard)
        return ys, ok, ink_h

    def find(self, alpha: np.ndarray, balanced: bool = False) -> tuple:
        """Прямі ділянки ((y0, y1), …) — рядки [y0, y1) кропу, зверху вниз.
        zones: single — одна ділянка: найдовша смуга рядків з одним штрихом (не коротша за min_zone)."""
        c = self.cfg
        if c["zones"] == "single":
            got = self._single_ok(alpha)
            if got is None:
                return ()
            ys, ok, ink_h = got
            runs = self._runs(ys, ok, ink_h)
            return (max(runs, key=lambda z: z[1] - z[0]),) if runs else ()
        if c["zones"] != "straight":
            raise ValueError(f"typeset.stretch.zones={c['zones']!r} (є: straight, single)")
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

    def allowed(self, alpha: np.ndarray) -> np.ndarray:
        """Рядки кропу, які взагалі можна тягнути (для плавного профілю): не кінці (end_guard), штрих вузький
        (не засічка, не вістря «{»), рядок із чорнилом. Довжина — висота альфи."""
        c = self.cfg
        out = np.zeros(alpha.shape[0], bool)
        if c["zones"] == "single":                       # будь-який рядок з одним штрихом між кінцями
            got = self._single_ok(alpha)
            if got is not None:
                out[got[0][got[1]]] = True
            return out
        ys, width, _, w0 = self.analyse(alpha)
        if len(ys) < 8:
            return out
        ink_h = ys[-1] - ys[0] + 1
        guard = c["end_guard"] * ink_h
        ok = (ys >= ys[0] + guard) & (ys <= ys[-1] - guard) & (width <= w0 * (1 + c["width_tol"]))
        out[ys[ok]] = True
        return out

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


def split_add(weights: list[float], add_px: int) -> list[int]:
    """Приріст кожної частини: add_px пропорційно вазі (цілі px, сума — рівно add_px)."""
    total = float(sum(weights))
    out, left = [], add_px
    for n, w in enumerate(weights):
        a = left if n == len(weights) - 1 else int(round(add_px * w / total))
        left -= a
        out.append(a)
    return out


class StretchProfile:
    """Як рядки джерела переходять у рядки розтягнутої альфи. Задається вагою розтягування кожного рядка s ≥ 0:
    рядки з s = 0 копіюються 1:1; кожна неперервна частина з s > 0 отримує цілий приріст (порівну до ваги), а
    всередині неї рядок y видовжується в k(y) = 1 + a·s(y)/Σs разів. Тому поза частинами зсув — цілі px
    (кінці гліфа — піксель у піксель), а рядок-межа частини не тягнеться, якщо s біля неї спадає до 0."""

    def __init__(self, weights: np.ndarray, add_px: int):
        self.s = np.clip(np.asarray(weights, np.float64), 0.0, None)
        self.h = len(self.s)
        self.add_px = int(add_px)
        on = self.s > 0
        edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
        self.parts = list(zip(edges[::2], edges[1::2]))              # [(y0, y1)] — частини з s > 0
        self.adds = split_add([self.s[y0:y1].sum() for y0, y1 in self.parts], self.add_px) if self.parts else []
        # межі рядків у новій альфі: E[y] — де починається рядок y джерела (E[h] = h + add)
        shift = np.zeros(self.h + 1)
        k = np.ones(self.h)
        done = 0
        for (y0, y1), a in zip(self.parts, self.adds):
            shift[y0 + 1:] = done
            seg = self.s[y0:y1]
            frac = np.cumsum(seg) / seg.sum()
            shift[y0 + 1:y1 + 1] = done + a * frac
            shift[y1:] = done + a                                     # точно ціле — без похибки суми
            k[y0:y1] = 1.0 + a * seg / seg.sum()
            done += a
        self.E = np.arange(self.h + 1, dtype=np.float64) + shift
        self.k = k

    def forward(self, y: float) -> float:
        """y кропу джерела → y розтягнутої альфи (поза частинами — ціле зміщення)."""
        if y <= 0 or y >= self.h:
            return float(y + (0 if y <= 0 else self.add_px))
        return float(np.interp(y, np.arange(self.h + 1), self.E))

    def source_rows(self, h: int | None = None) -> np.ndarray:
        """Для кожного рядка розтягнутої альфи — рядок джерела (дробовий у частинах; поза ними — цілий)."""
        out = np.arange(self.h + self.add_px, dtype=np.float64)
        src = np.interp(out, self.E, np.arange(self.h + 1, dtype=np.float64))
        shift = np.interp(src, np.arange(self.h + 1), self.E) - src              # = out − src
        whole = np.abs(shift - np.round(shift)) < 1e-9
        src[whole] = out[whole] - np.round(shift[whole])                         # рядки 1:1 — точно цілі
        return src

    def row_factor(self, h: int | None = None) -> np.ndarray:
        """Місцеве розтягнення кожного рядка джерела (1 — рядок копіюється як є)."""
        return self.k.copy()

    def peak(self) -> float:
        """Найбільше місцеве розтягнення."""
        return float(self.k.max()) if self.h else 1.0


def zone_mask(h: int, zones: tuple) -> np.ndarray:
    m = np.zeros(h, np.float64)
    for y0, y1 in zones:
        m[y0:y1] = 1.0
    return m


class LinearProfile(StretchProfile):
    """Старий спосіб: уся ділянка тягнеться однаково, сусідній рядок — ×1 (на межі — злам і шов)."""

    def __init__(self, h: int, zones: tuple, add_px: int):
        super().__init__(zone_mask(h, zones), add_px)


class SmoothProfile(StretchProfile):
    """Плавний спосіб: вага рядка — ділянки, розмиті гаусом (σ = spread × висота чорнила): у ділянці ≈ 1, від її
    країв плавно спадає й заходить у сусідні рядки, які теж можна тягнути (allowed: не кінці end_guard, без
    засічок і розривів; там вага плавно гасне до 0 за кілька px). Розтягнення росте від ×1 плавно — без злому
    штриха й шва, і розходиться на більше рядків (короткі ділянки не тягнуться в рази сильніше за гліф)."""

    def __init__(self, h: int, zones: tuple, add_px: int, allowed: np.ndarray, spread_px: float, fade_px: float):
        m = zone_mask(h, zones)
        w = gaussian_1d(m, spread_px) if spread_px > 0 else m
        ok = np.asarray(allowed, np.float64)
        soft = gaussian_1d(ok, fade_px) if fade_px > 0 else ok
        w = w * np.clip(2.0 * soft - 1.0, 0.0, 1.0) * ok                 # біля заборонених рядків — плавно до 0
        w[w < 1e-3] = 0.0
        if not w.any():
            w = m
        super().__init__(w, add_px)


def gaussian_1d(v: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    return np.convolve(np.pad(v, r, mode="edge"), g, mode="valid")


class StretchSmoother:
    """② Згладжування ПЕРЕД розтягуванням, лише там, де рядки тягнуться. Інакше кожна крапинка зерна скану
    й кожен зубчик краю витягуються в смугу.
      1) уздовж штриха: рядок — середнє сусідніх рядків (гаус, along_sigma px скану), зсунутих так, що їхні
         центри штриха лягають на плавну осьову лінію. Діагональні й вигнуті штрихи не розмиваються (зсув іде
         за штрихом), рваний край і зерно вздовж штриха зникають, профіль краю лишається різким;
      2) упоперек, усередині штриха: середнє лише по пікселях штриха (grain_sigma) — без нього зерно поперек
         штриха після розтягування стало б смугами вздовж.
    Частка w рядка — від місцевого розтягнення k: 0 при k = 1 (кінці гліфа — піксель у піксель), 1 при
    k ≥ smooth_full. Нове дрібне зерно кладе вже растеризатор після масштабу (glyph_render/grain.py)."""

    def __init__(self, cfg: dict):
        self.thr = float(cfg["threshold"])
        self.full = float(cfg["smooth_full"])
        self.along = float(cfg["along_sigma"])
        self.grain_sigma = tuple(float(s) for s in cfg["grain_sigma"])       # (σx, σy), px скану
        if self.full <= 1.0:
            raise ValueError("typeset.stretch.smooth_full має бути > 1")

    @staticmethod
    def _blur(a, sigma):
        sx, sy = sigma
        if sx <= 0 and sy <= 0:
            return a
        return cv2.GaussianBlur(a, (0, 0), sigmaX=max(sx, 1e-3), sigmaY=max(sy, 1e-3), borderType=cv2.BORDER_REPLICATE)

    def centers(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Центр штриха в кожному рядку (зважений альфою) і чи рядок — один штрих (одна неперервна смуга)."""
        m = a >= self.thr
        runs = (np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 0))), axis=1) == 1).sum(1)
        mass = a.sum(1)
        x = np.arange(a.shape[1], dtype=np.float64)
        c = (a * x).sum(1) / np.maximum(mass, 1e-9)
        return c, (runs == 1) & (mass > 0)

    def along_stroke(self, a: np.ndarray) -> np.ndarray:
        """Середнє сусідніх рядків, вирівняних по плавній осі штриха (лише рядки з одним штрихом)."""
        if self.along <= 0:
            return a
        h, w = a.shape
        c, ok = self.centers(a)
        okf = ok.astype(np.float64)
        cs = gaussian_1d(c * okf, self.along) / np.maximum(gaussian_1d(okf, self.along), 1e-9)   # плавна вісь
        r = max(1, int(np.ceil(2.5 * self.along)))
        acc = np.zeros_like(a, np.float32)
        wsum = np.zeros(h, np.float32)
        xs = np.arange(w, dtype=np.float32)[None, :]
        ys = np.arange(h)
        for j in range(-r, r + 1):
            yj = np.clip(ys + j, 0, h - 1)
            g = np.exp(-0.5 * (j / self.along) ** 2) * (ok[yj] & ok)
            if not g.any():
                continue
            map_x = (xs + (c[yj] - cs)[:, None]).astype(np.float32)
            map_y = np.repeat(yj[:, None].astype(np.float32), w, 1)
            acc += g[:, None].astype(np.float32) * cv2.remap(a, map_x, map_y, cv2.INTER_CUBIC,
                                                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            wsum += g.astype(np.float32)
        out = a.copy()
        good = wsum > 0
        out[good] = acc[good] / wsum[good, None]
        return out

    def base(self, a: np.ndarray) -> np.ndarray:
        """Повністю згладжений штрих: уздовж штриха (з вирівнюванням осі), потім зерно всередині штриха."""
        b = self.along_stroke(a.astype(np.float32))
        m = (b >= self.thr).astype(np.float32)
        inner = self._blur(b * m, self.grain_sigma) / np.maximum(self._blur(m, self.grain_sigma), 1e-6)
        core = self._blur(m, (0.7, 0.7)) > 0.999                              # глибоко всередині штриха
        return np.where(core, inner, b).astype(np.float32)

    def weight(self, k: np.ndarray) -> np.ndarray:
        w = np.clip((np.asarray(k, float) - 1.0) / (self.full - 1.0), 0.0, 1.0)
        return np.where(k <= 1.0 + 1e-9, 0.0, w)

    def apply(self, a: np.ndarray, k_rows: np.ndarray) -> np.ndarray:
        w = self.weight(k_rows).astype(np.float32)
        if not w.any():
            return a
        a = a.astype(np.float32)
        return (a + w[:, None] * (self.base(a) - a)).astype(np.float32)


class StretchWave:
    """③ Хвиля руки в розтягнутій частині: кожен новий рядок зсувається вбік на wave_amp × крок × HandWave(u)
    (u — рядок розтягнутої альфи, px; та сама хвиля, що в риски дробу, core/wave.py). Сила — 0 у рядках, що
    копіюються 1:1 (кінці гліфа — піксель у піксель), і плавно росте вглиб розтягнутої частини на пів
    найкоротшої хвилі — без зламу на межі. Зсув — у тому самому перетворенні, що й розтягування: товщина не змінюється.
    Випадковість — від seed (гліф, висота, номер входження на сторінці): кожна дужка — своя хвиля."""

    def __init__(self, cfg: dict | None = None):
        c = dict(DEFAULTS["wave"], **(cfg or {}))
        self.enabled = bool(c["enabled"]) and float(c["wave_amp"]) > 0
        self.amp = float(c["wave_amp"])
        self.length = tuple(float(x) for x in c["wave_len"])
        if self.length[0] <= 0 or self.length[1] < self.length[0]:
            raise ValueError("typeset.stretch.wave.wave_len: [від, до], від > 0")

    @staticmethod
    def rng(*key) -> random.Random:
        h = hashlib.sha256(repr(key).encode("utf-8")).digest()
        return random.Random(int.from_bytes(h[:8], "little"))

    def envelope(self, p: "StretchProfile", src_rows: np.ndarray, ramp: float) -> np.ndarray:
        """Сила хвилі для кожного рядка розтягнутої альфи: 0 там, де рядок джерела копіюється 1:1 (кінці гліфа —
        піксель у піксель), а всередині розтягнутої частини плавно (smoothstep) росте до 1 на відстані ramp px
        від найближчого нерозтягнутого рядка — хвиля вмикається поступово, без зламу на межі."""
        k = p.row_factor()
        lo = np.clip(np.floor(src_rows).astype(int), 0, p.h - 1)
        hi = np.clip(np.ceil(src_rows).astype(int), 0, p.h - 1)
        stretched = (k[lo] > 1.0 + 1e-9) | (k[hi] > 1.0 + 1e-9)
        n = len(src_rows)
        flat = np.flatnonzero(~stretched)
        if not len(flat):
            dist = np.full(n, np.inf)
        else:
            i = np.arange(n)
            j = np.clip(np.searchsorted(flat, i), 1, len(flat) - 1) if len(flat) > 1 else np.zeros(n, int)
            dist = np.minimum(np.abs(i - flat[j]), np.abs(i - flat[np.maximum(j - 1, 0)])).astype(float)
        t = np.clip(dist / max(ramp, 1e-6), 0.0, 1.0)
        return np.where(stretched, t * t * (3 - 2 * t), 0.0)

    def offsets(self, p: "StretchProfile", src_rows: np.ndarray, step_px: float, rng: random.Random) -> np.ndarray:
        """Зсув кожного рядка розтягнутої альфи вбік (px; + — праворуч)."""
        if not self.enabled:
            return np.zeros(len(src_rows))
        u = np.arange(len(src_rows), dtype=np.float64)
        ramp = 0.5 * self.length[0] * step_px                         # пів найкоротшої хвилі
        return self.amp * step_px * HandWave(self.length, step_px, rng)(u) * self.envelope(p, src_rows, ramp)


_INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}
PROFILES = {"linear": LinearProfile, "smooth": SmoothProfile}


class StrokeDirection:
    """direction: along — бічний зсув кожного рядка розтягнутої альфи, щоб штрих ішов під своїм кутом.

    У рядку джерела y штрих має нахил k(y) = dx/dy (центр штриха, згладжений). Вертикальне розтягування робить
    штрих крутішим: на новий рядок припадає dx = k·(dsrc/du) замість k. Бракує k·(1 − dsrc/du) на кожен рядок
    розтягнутої альфи — сума цього від верху і є зсув D(u). Поза розтягнутими рядками dsrc/du = 1 — D стала:
    верх гліфа піксель у піксель, низ зсунутий як ціле. Нахил: follow·k(y) + (1 − follow)·медіана k у ділянках."""

    def __init__(self, cfg: dict):
        self.thr = float(cfg["threshold"])
        self.follow = float(cfg["follow"])
        self.sigma = float(cfg["direction_sigma"])
        if not 0.0 <= self.follow <= 1.0:
            raise ValueError("typeset.stretch.follow — від 0 до 1")

    def slope(self, alpha: np.ndarray, zones: tuple) -> np.ndarray:
        """Нахил штриха dx/dy у кожному рядку джерела (поза ділянками — як на їхніх краях)."""
        h = alpha.shape[0]
        a = np.asarray(alpha, np.float64)
        mass = a.sum(1)
        c = (a * np.arange(a.shape[1])).sum(1) / np.maximum(mass, 1e-9)
        ok = StretchZoneFinder.single_rows(alpha, self.thr) & (mass > 0)
        okf = ok.astype(np.float64)
        cs = gaussian_1d(c * okf, self.sigma) / np.maximum(gaussian_1d(okf, self.sigma), 1e-9)
        k = np.gradient(cs)
        inz = zone_mask(h, zones) > 0
        if not inz.any():
            return np.zeros(h)
        y = np.arange(h)
        k = np.interp(y, y[inz], k[inz])                      # поза ділянками — нахил найближчого краю ділянки
        return self.follow * k + (1.0 - self.follow) * float(np.median(k[inz]))

    def offsets(self, alpha: np.ndarray, zones: tuple, p: "StretchProfile", src_rows: np.ndarray) -> np.ndarray:
        """Зсув кожного рядка розтягнутої альфи вбік (px; + — праворуч)."""
        k = self.slope(alpha, zones)
        ks = np.interp(src_rows, np.arange(len(k)), k)
        grow = 1.0 - np.gradient(src_rows) if len(src_rows) > 1 else np.zeros(len(src_rows))
        grow[np.abs(grow) < 1e-9] = 0.0
        return np.cumsum(ks * grow)


class VerticalStretcher:
    """Розтягнути гліф на add_px по вертикалі: прямі ділянки (zones), решта — як є.
    method: smooth — плавний профіль ваг (SmoothProfile) + згладжування перед розтягуванням (StretchSmoother) +
                     інтерполяція interp (cubic);
            linear — старий спосіб (рівномірно в ділянці, без згладжування, лінійна інтерполяція)."""

    def __init__(self, cfg: dict | None = None):
        c = dict(DEFAULTS, **(cfg or {}))
        self.cfg = c
        self.method = c["method"]
        if self.method not in PROFILES:
            raise ValueError(f"typeset.stretch.method={self.method!r} (є: {', '.join(PROFILES)})")
        if c["interp"] not in _INTERP:
            raise ValueError(f"typeset.stretch.interp={c['interp']!r} (є: {', '.join(_INTERP)})")
        self.finder = StretchZoneFinder(c)
        self.smoother = StretchSmoother(c) if self.method == "smooth" else None
        self.wave = StretchWave(c.get("wave")) if self.method == "smooth" else None
        self.interp = _INTERP[c["interp"]] if self.method == "smooth" else cv2.INTER_LINEAR

    def profile(self, alpha: np.ndarray, zones: tuple, add_px: int) -> StretchProfile:
        h = alpha.shape[0]
        if self.method == "linear":
            return LinearProfile(h, zones, add_px)
        ys = np.nonzero((alpha >= self.cfg["threshold"]).any(1))[0]
        ink_h = ys[-1] - ys[0] + 1 if len(ys) else h
        return SmoothProfile(h, zones, add_px, self.finder.allowed(alpha),
                             self.cfg["spread"] * ink_h, self.cfg["fade_px"])

    def forward(self, alpha: np.ndarray, zones: tuple, add_px: int, y: float) -> float:
        if add_px <= 0 or not zones:
            return float(y)
        return self.profile(alpha, zones, add_px).forward(y)

    def warp(self, alpha: np.ndarray, zones: tuple, add_px: int) -> np.ndarray:
        if add_px <= 0 or not zones:
            return alpha
        return self.apply(alpha, self.profile(alpha, zones, add_px))

    def apply(self, alpha: np.ndarray, p: StretchProfile, step_px: float = 0.0,
              rng: random.Random | None = None, lateral: np.ndarray | None = None, pad: tuple = (0, 0)) -> np.ndarray:
        """Розтягнута альфа. step_px і rng — для хвилі (без них — без хвилі). lateral — бічний зсув кожного
        рядка розтягнутої альфи (direction: along, StrokeDirection), pad — (зліва, справа) px нової ширини під нього."""
        h, w = alpha.shape
        src = alpha if self.smoother is None else self.smoother.apply(alpha, p.row_factor())
        rows = p.source_rows()
        sy = rows.astype(np.float32)
        W = w + int(pad[0]) + int(pad[1])
        map_y = np.repeat(sy[:, None], W, 1)
        map_x = np.repeat(np.arange(W, dtype=np.float32)[None, :] - float(pad[0]), len(sy), 0)
        if lateral is not None:
            map_x = map_x - np.asarray(lateral, np.float32)[:, None]
        if self.wave is not None and self.wave.enabled and rng is not None and step_px > 0:
            map_x = map_x - self.wave.offsets(p, rows, step_px, rng).astype(np.float32)[:, None]
        border = cv2.BORDER_REPLICATE if lateral is None else cv2.BORDER_CONSTANT   # зсунуті рядки — без повторення краю
        out = cv2.remap(np.ascontiguousarray(src, np.float32), map_x, map_y, self.interp, borderMode=border,
                        borderValue=0.0)
        return np.clip(out, 0.0, 1.0)


class StretchedGlyphs:
    """Віртуальні гліфи, розтягнуті на прямих ділянках. Альфа реєструється в бібліотеці (lib.add_virtual)."""

    def __init__(self, lib, cfg: dict | None = None):
        self.lib = lib
        self.finder = StretchZoneFinder(cfg)
        self.cfg = self.finder.cfg
        self.stretcher = VerticalStretcher(self.cfg)
        if self.cfg["direction"] not in ("vertical", "along"):
            raise ValueError(f"typeset.stretch.direction={self.cfg['direction']!r} (є: vertical, along)")
        self.direction = StrokeDirection(self.cfg) if self.cfg["direction"] == "along" else None
        self._zones: dict[str, tuple] = {}
        self._recs: dict[tuple, object] = {}

    def zones(self, rec) -> tuple:
        z = self._zones.get(rec.file)
        if z is None:
            z = self.finder.find(self.lib.alpha(rec), balanced=rec.key in self.cfg["balanced"])
            self._zones[rec.file] = z
        return z

    def make(self, rec, add_px: float, occurrence: int = 0):
        """Гліф rec, вищий на add_px px кропу (лише прямі ділянки). None — тягнути нічого (немає ділянок або
        add_px ≤ 0): тоді місце для рівномірного масштабу. occurrence — номер входження (своя хвиля в кожного)."""
        q = max(1, int(self.cfg["quant_px"]))
        add = int(round(add_px / q)) * q
        zones = self.zones(rec)
        if add <= 0 or not zones:
            return None
        wavy = self.stretcher.wave is not None and self.stretcher.wave.enabled
        occ = int(occurrence) if wavy else 0                 # без хвилі всі входження однакові — один гліф
        key = (rec.id, add, occ)
        r = self._recs.get(key)
        if r is None:
            src = self.lib.alpha(rec)
            prof = self.stretcher.profile(src, zones, add)
            lat, pad = None, (0, 0)
            if self.direction is not None:
                lat = self.direction.offsets(src, zones, prof, prof.source_rows())
                pad = (int(np.ceil(max(0.0, -lat.min()))), int(np.ceil(max(0.0, lat.max()))))
            a = self.stretcher.apply(src, prof, rec.step_px, StretchWave.rng(rec.id, add, occ), lat, pad)
            base = prof.forward(rec.baseline_px)
            h, w = a.shape

            def move(pt):                                    # точка гліфа → та сама точка штриха в розтягнутому
                if pt is None:
                    return None
                y = prof.forward(pt.y)
                dx = pad[0] + (float(np.interp(y, np.arange(len(lat)), lat)) if lat is not None else 0.0)
                return replace(pt, x=pt.x + dx, y=y)

            tag = f"vs{add}" + (f"w{occ}" if wavy else "") + (f"a{self.direction.follow:g}" if lat is not None else "")
            r = replace(rec, id=f"{rec.id}~{tag}", file=f"{rec.file}#{tag}", h_px=h, w_px=w, baseline_px=base,
                        width=w / rec.step_px, ascent=base / rec.step_px, descent=(h - base) / rec.step_px,
                        origin=rec.origin or rec.id, entry=move(rec.entry), exit=move(rec.exit),
                        entry_top=move(rec.entry_top),
                        stretch_peak=prof.peak(), stretch_smoothed=self.stretcher.smoother is not None)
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

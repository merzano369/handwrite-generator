"""⑥ Шматок лінії даху: ваш гліф-лінія між точками entry та exit, як написаний.

Геометрія в px кропу гліфа (y вниз): u — уздовж осі entry→exit (0 — entry, length — exit), v — поперек
(n = вісь, повернута на 90°). Гліф не розтягується й не вирівнюється: лише обрізка по u з плавним згасанням
(маска для GlyphRasterizer.draw) і поворот на сторінці.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .anchors import INK


@dataclass(frozen=True)
class LinePiece:
    rec: object
    entry: tuple                 # (x, y) px кропу
    axis: tuple                  # одиничний напрямок entry → exit (y вниз)
    length_px: float
    w_in: float                  # товщина / щільність біля entry та exit (для стику)
    w_out: float
    d_in: float
    d_out: float

    @classmethod
    def from_rec(cls, rec, min_px: float = 4.0) -> "LinePiece | None":
        en, ex = rec.entry, rec.exit
        if en is None or ex is None:
            return None
        d = np.array([ex.x - en.x, ex.y - en.y], float)
        L = float(np.hypot(*d))
        if L < min_px:
            return None
        return cls(rec, (en.x, en.y), tuple((d / L).tolist()), L, en.width, ex.width, en.density, ex.density)

    @property
    def normal(self) -> tuple:
        return (-self.axis[1], self.axis[0])

    def px_per_step(self, scale: float) -> float:
        """px гліфа на крок боксу при масштабі scale (як у гліфа рядка з тим самим масштабом)."""
        return self.rec.step_px / scale

    def length(self, scale: float) -> float:
        """Довжина шматка в кроках боксу."""
        return self.length_px / self.px_per_step(scale)

    def centerline(self, alpha: np.ndarray, u0: float, u1: float, n: int = 12) -> np.ndarray:
        """Середня лінія чорнила між u0 і u1: [(u, v)] px — центр мас альфи поперек осі (смуга ±2 товщини).
        Там, де чорнила немає, v = 0 (на осі)."""
        us = np.linspace(u0, u1, max(2, n))
        half = 2.0 * max(self.w_in, self.w_out, 2.0)
        vs = np.linspace(-half, half, int(2 * half) + 1)
        ex, ey = self.entry
        (ax, ay), (nx, ny) = self.axis, self.normal
        H, W = alpha.shape
        out = []
        for u in us:
            xs = np.clip(np.round(ex + u * ax + vs * nx).astype(int), 0, W - 1)
            ys = np.clip(np.round(ey + u * ay + vs * ny).astype(int), 0, H - 1)
            w = alpha[ys, xs]
            w = np.where(w > INK, w, 0.0)
            out.append((u, float((w * vs).sum() / w.sum()) if w.sum() > 0 else 0.0))
        return np.array(out)

    def window(self, shape: tuple, u0: float, u1: float, fade_in: float, fade_out: float) -> np.ndarray:
        return axis_window(shape, self.entry, self.axis, u0, u1, fade_in, fade_out)


def axis_window(shape: tuple, entry: tuple, axis: tuple, u0: float, u1: float, fade_in: float,
                fade_out: float, curves: tuple = ("smooth", "smooth")) -> np.ndarray:
    """Маска px кропу (тільки читання): 0 поза [u0, u1] уздовж осі, плавне наростання fade_in від u0 і
    згасання fade_out до u1. curves — форма на початку / в кінці: smooth (smoothstep) або power
    (sin: рівнопотужний перехід — sin² + cos² = 1, два шматки внахлест не дають провалу темності). Кешується."""
    r = lambda v: round(float(v), 2)
    bad = set(curves) - set(CURVES)
    if bad:
        raise ValueError(f"форма згасання {sorted(bad)} (є: {', '.join(CURVES)})")
    return _window(tuple(shape), (r(entry[0]), r(entry[1])), (round(axis[0], 5), round(axis[1], 5)),
                   r(u0), r(u1), r(fade_in), r(fade_out), tuple(curves))


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _power(t):
    return np.sin(0.5 * np.pi * np.clip(t, 0.0, 1.0))


CURVES = {"smooth": _smooth, "power": _power}


@lru_cache(maxsize=512)
def _window(shape, entry, axis, u0, u1, fade_in, fade_out, curves=("smooth", "smooth")) -> np.ndarray:
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx - entry[0]) * axis[0] + (yy - entry[1]) * axis[1]     # центри пікселів — цілі координати
    fa, fb = CURVES[curves[0]], CURVES[curves[1]]
    a = fa((u - u0) / fade_in) if fade_in > 0 else (u >= u0).astype(np.float32)
    b = fb((u1 - u) / fade_out) if fade_out > 0 else (u <= u1).astype(np.float32)
    w = (a * b).astype(np.float32)
    w.setflags(write=False)
    return w

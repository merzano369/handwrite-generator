"""⑥ Лінія рукою: риска дробу, лінії таблиць, рамки — один клас, свій стиль на кожен вид.
(Дах кореня — не HandLine: шматки ваших ліній як є, typeset/roof/.)

На ваших фото такі лінії: тонкі (як звичайний штрих), трохи хвилясті, на початку трохи густіші, а в кінці
тоншають і бліднуть (ручка відривається), інколи з ледь помітним загином. Тут ламана з верстки
(кроки → px сторінки) перетворюється на щільний шлях з:
  * хвилею — плавне відхилення по нормалі (сума двох синусоїд з випадковою фазою), wave_amp × крок;
  * тиском — повільна зміна товщини й щільності вздовж (width_jitter, density_jitter);
  * початком — start_len: товщина/щільність від start_width/start_density до повної (0 — одразу повна);
  * закінченням — end_len: плавно тоншає до end_width і блідне до end_density (smoothstep), а не обрубано;
  * загином — flick: останні flick_len кроку загинаються на кут flick_deg (випадково в межах).
Самий штрих малює StrokeRenderer смугою з вашої довгої лінії (render.py).
"""
from __future__ import annotations

import math
import random

import numpy as np

STYLE_DEFAULTS = {
    "wave_amp": 0.006,         # амплітуда хвилі (кроки)
    "wave_len": [0.5, 1.2],    # довжина хвилі (кроки), випадково в межах
    "width_jitter": 0.12,      # повільна зміна товщини (частка)
    "density_jitter": 0.08,    # повільна зміна щільності (частка)
    "start_len": 0.03,         # початок: довжина наростання (кроки); 0 — одразу повна
    "start_width": 0.85,
    "start_density": 1.0,
    "end_len": 0.09,           # закінчення: довжина спаду (кроки)
    "end_width": 0.6,          # товщина в самому кінці (частка) — тоншає, але не загострюється
    "end_density": 0.4,        # щільність у самому кінці (частка) — головне: згасає
    "flick_len": 0.05,         # загин у кінці (кроки); 0 — без загину
    "flick_deg": [-6.0, 14.0], # кут загину (градуси; + — угору)
}


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


class HandLine:
    def __init__(self, style: dict):
        self.s = style

    def build(self, pts: np.ndarray, width: float, density: float, step: float, rng: random.Random):
        """pts — ламана (px сторінки, y вниз). → (P M×2, товщина M, щільність M)."""
        s = self.s
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        if L < 1.0:
            return pts, np.full(len(pts), width), np.full(len(pts), density)
        m = max(8, int(L) + 1)                               # ~1 точка на піксель
        u = np.linspace(0.0, L, m)
        P = np.stack([np.interp(u, cum, pts[:, 0]), np.interp(u, cum, pts[:, 1])], 1)
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        N = np.stack([T[:, 1], -T[:, 0]], 1)                # нормаль «угору» для лінії зліва направо
        t = u / L
        # хвиля
        wl = [rng.uniform(*s["wave_len"]) * step for _ in range(2)]
        ph = [rng.uniform(0, 2 * math.pi) for _ in range(2)]
        wave = sum(math.sqrt(0.5) * np.sin(2 * math.pi * u / w + p) for w, p in zip(wl, ph))
        P = P + N * (s["wave_amp"] * step * wave * np.sin(np.pi * t) ** 0.5)[:, None]   # на кінцях хвиля згасає
        # загин у кінці
        fl = s["flick_len"] * step
        if fl > 0.5 and L > 3 * fl:
            ang = math.radians(rng.uniform(*s["flick_deg"]))
            k = np.clip((u - (L - fl)) / fl, 0.0, 1.0)
            P = P + N * (np.tan(ang) * fl * k ** 2)[:, None]
        # тиск: повільна зміна товщини й щільності
        f1, f2 = rng.uniform(0.8, 1.6), rng.uniform(0, 2 * math.pi)
        slow = np.sin(2 * math.pi * f1 * t + f2)
        w = width * (1.0 + s["width_jitter"] * slow)
        d = density * (1.0 + s["density_jitter"] * np.sin(2 * math.pi * f1 * 0.7 * t + f2 + 1.0))
        # початок і закінчення
        if s["start_len"] > 0:
            a = _smooth(u / max(s["start_len"] * step, 1e-6))
            w *= s["start_width"] + (1 - s["start_width"]) * a
            d *= s["start_density"] + (1 - s["start_density"]) * a
        if s["end_len"] > 0:
            b = _smooth((L - u) / max(s["end_len"] * step, 1e-6))
            w *= s["end_width"] + (1 - s["end_width"]) * b
            d *= s["end_density"] + (1 - s["end_density"]) * b
        return P, np.maximum(w, 0.5), np.clip(d, 0.0, 1.0)

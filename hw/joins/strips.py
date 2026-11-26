"""③ Смуги справжніх штрихів для ліній з'єднання.

Джерело — ваші рукописні рисочки (гліфи «−», «–»): прямі штрихи з тією самою текстурою ручки,
що й літери (смуги від кульки, білі крапки, нерівний край, бліді місця). Кожна рисочка
«розгортається» в смугу: вздовж осі × поперек осі. Модуль stroke.py вигинає смугу вздовж кривої
з'єднання, обрізає до потрібної довжини й підганяє товщину; варіанти чергуються випадково.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Strip:
    alpha: np.ndarray        # H×L, рядок H//2 — вісь штриха; стовпці — уздовж штриха
    width: float             # товщина серцевини, px смуги
    core: float              # типова щільність серцевини (альфа до кривої щільності)
    source: str              # id гліфа


def unroll(a: np.ndarray, trim: float = 0.12, half: float = 1.6, thr: float = 0.15) -> Strip | None:
    """Рисочка (альфа гліфа) → смуга. Вісь — згладжений центр мас кожного стовпця, кінці (заокруглення ручки)
    обрізаються на trim довжини; висота смуги — ±half товщини."""
    H, W = a.shape
    col = a.sum(0)
    xs = np.nonzero(col > thr * col.max())[0]
    if len(xs) < 12:
        return None
    x0, x1 = xs[0], xs[-1]
    cut = int(round((x1 - x0) * trim))
    x0, x1 = x0 + cut, x1 - cut
    if x1 - x0 < 8:
        return None
    u = np.arange(x0, x1 + 1)
    yy = np.arange(H)[:, None]
    yc = (a[:, u] * yy).sum(0) / np.maximum(a[:, u].sum(0), 1e-6)
    yc = np.polyval(np.polyfit(u, yc, 2), u)              # плавна вісь (рисочка може бути трохи вигнута)
    width = float(np.median((a[:, u] > 0.3).sum(0)))
    if width < 1.5:
        return None
    hh = int(np.ceil(half * width)) + 2
    v = np.arange(-hh, hh + 1, dtype=np.float32)
    mx = np.repeat(u[None, :].astype(np.float32), len(v), 0)
    my = (yc[None, :] + v[:, None]).astype(np.float32)
    s = cv2.remap(a.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    core = float(np.median(s[hh - 1:hh + 2].max(0)))
    return Strip(s, width, max(core, 0.2), "")


class StripBank:
    def __init__(self, lib, keys, trim: float = 0.12):
        """keys — рядок символів («−–») або список {key, rotate}: rotate 90 — вертикальну лінію
        (напр. ваші дворядкові «|@2») повернути на 90°, щоб узяти довгу смугу для риски дробу."""
        self.strips: list[Strip] = []
        specs = [{"key": k, "rotate": 0} for k in keys] if isinstance(keys, str) else list(keys)
        for sp in specs:
            for r in lib.variants(sp["key"]):
                if r.key != lib.resolve(sp["key"]):
                    continue
                a = lib.alpha(r)
                if int(sp.get("rotate", 0)) % 180 == 90:
                    a = np.rot90(a, -1)
                st = unroll(np.ascontiguousarray(a), trim)
                if st is not None:
                    st.source = r.id
                    self.strips.append(st)

    def __len__(self):
        return len(self.strips)

    def pick(self, rng: random.Random):
        """Випадкова смуга, випадково віддзеркалена вздовж і/або поперек (більше варіативності)."""
        s = self.strips[rng.randrange(len(self.strips))]
        a = s.alpha
        if rng.random() < 0.5:
            a = a[:, ::-1]
        if rng.random() < 0.5:
            a = a[::-1, :]
        return Strip(np.ascontiguousarray(a), s.width, s.core, s.source)

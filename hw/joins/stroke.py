"""③ Вигляд лінії з'єднання: штрих тієї ж структури, що й гліфи.

* товщина — від товщини хвостика виходу до товщини входу;
* щільність — від щільності чорнила біля виходу до щільності біля входу, та сама крива щільності (gamma);
* текстура (mode: strip) — справжній штрих: смуга з вашої рукописної рисочки («−», «–»; strips.py),
  вигнута вздовж кривої, обрізана до потрібної довжини, підігнана за товщиною; варіанти чергуються;
  mode: flat — гладка лінія з нерівністю щільності лише вздовж (профілі з осей гліфів);
* іноді — бліда ділянка (pale_chance), як пропуск висохлої ручки;
* край — та сама ширина переходу, що й у гліфів (glyph_render.resolution.edge_px).
"""
from __future__ import annotations

import math
import random

import cv2
import numpy as np

from ..glyph_render.raw import density_curve
from .anchors import DEFAULTS as ANCHOR_DEFAULTS, _trace, axis, body_mask, endpoints
from .strips import StripBank

BRUTE_MAX = 4e7          # до стількох пар (піксель × точка кривої) — пряме порівняння (як було), далі — KD-дерево


def nearest(G: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Індекс найближчої точки кривої P для кожного пікселя G. Короткі штрихи — прямим порівнянням; довгі (риска
    перенесеного дробу на весь рядок) — KD-деревом: пряме порівняння там потребувало б десятки ГБ пам'яті."""
    if len(G) * len(P) <= BRUTE_MAX:
        return ((G[:, None, :] - P[None, :, :]) ** 2).sum(2).argmin(1)
    from scipy.spatial import cKDTree
    return cKDTree(P).query(G)[1]

DEFAULTS = {
    "width_scale": 1.0,          # множник товщини лінії відносно хвостиків
    "min_width": 0.025,          # не тонше (кроки)
    "max_width": 0.07,           # не товще (кроки)
    "density_scale": 1.0,        # множник щільності відносно кінців хвостиків
    "min_density": 0.35,         # щільність не нижче (до кривої щільності)
    "texture": {
        "mode": "strip",         # strip — справжній штрих з рисочок; flat — гладка лінія
        "strip_glyphs": "−–",    # з яких гліфів брати смуги (рукописні рисочки)
        "strip_trim": 0.12,      # обрізати кінці рисочки (заокруглення ручки), частка довжини
        "strip_blur": 0.5,       # легке згладжування смуги на сторінці (σ, px), щоб край був як у гліфів
        "end_blend": 0.025,      # плавний перехід у гліф на кінцях лінії (кроки)
        "enabled": True,         # flat: нерівність щільності вздовж
        "strength": 1.0,         # flat: 0 — рівна лінія, 1 — нерівність як у ваших штрихах
        "sample_glyphs": "аеилмнпт",   # flat: з яких літер брати профілі штрихів
    },
    "pale_chance": 0.15,         # шанс блідої ділянки на лінії
    "pale_depth": [0.35, 0.7],   # щільність блідої ділянки (частка)
    "pale_len": [0.02, 0.06],    # довжина блідої ділянки (кроки)
}


class StrokeTexture:
    """Профілі відносної щільності вздовж осей справжніх штрихів (одиниці довжини — кроки)."""

    def __init__(self, lib, letters: str):
        self.profiles: list[tuple[np.ndarray, float]] = []      # (профіль, px на крок)
        cfg = ANCHOR_DEFAULTS
        for k in letters:
            for r in lib.variants(k):
                a = lib.alpha(r)
                sk = axis(a, cfg["axis_threshold"], max(2, int(cfg["spur_len"] * r.step_px)))
                sk &= body_mask(a, cfg["axis_threshold"])
                for e in endpoints(sk):
                    path = _trace(sk, e, int(2 * r.step_px))
                    if len(path) < 0.25 * r.step_px:
                        continue
                    prof = np.array([a[max(0, y - 1):y + 2, max(0, x - 1):x + 2].max() for y, x in path], np.float32)
                    med = float(np.median(prof))
                    if med > 0.2:
                        self.profiles.append((np.clip(prof / med, 0.0, 1.6), r.step_px))

    def sample(self, n: int, length_steps: float, rng: random.Random) -> np.ndarray:
        if not self.profiles or n < 2:
            return np.ones(n, np.float32)
        prof, pps = self.profiles[rng.randrange(len(self.profiles))]
        need = max(2.0, length_steps * pps)
        if len(prof) <= need:
            seg = prof
        else:
            o = rng.uniform(0, len(prof) - need)
            seg = prof[int(o):int(o + need) + 1]
        if rng.random() < 0.5:
            seg = seg[::-1]
        return np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg).astype(np.float32)


class JoinStroke:
    def __init__(self, cfg: dict, lib, gamma: float, edge_px: float):
        self.cfg = cfg
        self.gamma = gamma
        self.sigma = max(0.4, edge_px / 2.8)
        tx = cfg["texture"]
        if tx["mode"] not in ("strip", "flat"):
            raise ValueError(f"joins.stroke.texture.mode={tx['mode']}: strip або flat")
        self.mode = tx["mode"]
        self.strips = StripBank(lib, tx["strip_glyphs"], tx["strip_trim"]) if self.mode == "strip" else None
        if self.strips is not None and not len(self.strips):
            self.mode = "flat"                       # немає рисочок у бібліотеці — гладка лінія
        self.texture = StrokeTexture(lib, tx["sample_glyphs"]) if (tx["enabled"] and self.mode == "flat") else None

    def profile(self, pts: np.ndarray, w0: float, w1: float, d0: float, d1: float, step: float,
                rng: random.Random):
        """Товщина (px) і щільність уздовж лінії."""
        c = self.cfg
        n = len(pts)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        L = s[-1]
        u = s / L if L > 0 else np.linspace(0, 1, n)
        w = ((1 - u) * w0 + u * w1) * c["width_scale"]
        w = np.clip(w, c["min_width"] * step, c["max_width"] * step)
        d = ((1 - u) * d0 + u * d1) * c["density_scale"]
        d = np.maximum(d, c["min_density"])
        if self.mode == "flat" and self.texture is not None:
            t = self.texture.sample(n, L / step, rng)
            d = d * (1.0 + c["texture"]["strength"] * (t - 1.0))
        if rng.random() < c["pale_chance"] and L > 0:
            ln = rng.uniform(*c["pale_len"]) * step
            mid = rng.uniform(0.2, 0.8) * L
            depth = rng.uniform(*c["pale_depth"])
            k = np.clip(np.abs(s - mid) / max(ln / 2, 1e-6), 0, 1)       # 0 у центрі — 1 поза ділянкою
            d = d * (depth + (1 - depth) * k)
        return w, np.clip(d, 0.0, 1.0)

    def draw(self, A: np.ndarray, pts: np.ndarray, w: np.ndarray, d: np.ndarray, rng: random.Random | None = None,
             step: float | None = None):
        """Штрих уздовж pts на шар чорнила A як «над» (як гліфи)."""
        if self.mode == "strip":
            return self.draw_strip(A, pts, w, d, rng or random.Random(0), step or 100.0)
        return self.draw_flat(A, pts, w, d)

    def draw_strip(self, A: np.ndarray, pts: np.ndarray, w: np.ndarray, d: np.ndarray, rng: random.Random,
                   step: float):
        """Справжній штрих: смуга рисочки, вигнута вздовж pts. Кожен піксель біля кривої → (вздовж, поперек)
        → піксель смуги; товщина смуги масштабується до w, щільність — до d."""
        tx = self.cfg["texture"]
        st = self.strips.pick(rng)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(s[-1])
        if L < 1.0:
            return
        n = max(8, int(L * 2))                                 # щільна вибірка кривої (≈0,5 px)
        sn = np.linspace(0, L, n)
        P = np.stack([np.interp(sn, s, pts[:, 0]), np.interp(sn, s, pts[:, 1])], 1)
        wn, dn = np.interp(sn, s, w), np.interp(sn, s, d)
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        pad = int(math.ceil(wn.max() * 1.2 + 3 * self.sigma)) + 2
        x0, y0 = int(math.floor(P[:, 0].min())) - pad, int(math.floor(P[:, 1].min())) - pad
        x1, y1 = int(math.ceil(P[:, 0].max())) + pad, int(math.ceil(P[:, 1].max())) + pad
        H, W = A.shape
        if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
            return
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        G = np.stack([gx.ravel(), gy.ravel()], 1)
        i = nearest(G, P)
        dp = G - P[i]
        along = sn[i] + (dp * T[i]).sum(1)
        across = (dp * N[i]).sum(1)
        k = st.width / np.maximum(wn[i], 0.5)                 # px смуги на px сторінки (поперек)
        km = float(st.width / max(wn.mean(), 0.5))            # уздовж — один масштаб (текстура не розтягується)
        Ls = st.alpha.shape[1]
        off = rng.uniform(0, max(0.0, Ls - 1 - L * km))       # випадковий відрізок смуги потрібної довжини
        col = off + along * km
        period = 2 * (Ls - 1)                                  # довше за смугу — віддзеркалення
        col = np.mod(col, period)
        col = np.where(col > Ls - 1, period - col, col)
        row = st.alpha.shape[0] // 2 + across * k
        patch = cv2.remap(st.alpha, col.reshape(gx.shape).astype(np.float32), row.reshape(gx.shape).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        dens = (dn[i] / st.core).reshape(gx.shape)
        blend = max(1.0, tx["end_blend"] * step)
        e = np.clip(np.minimum(along, L - along) / blend, 0.0, 1.0).reshape(gx.shape)
        e = e * e * (3 - 2 * e)                                # плавно, без шва на кінцях
        patch = np.clip(patch * dens, 0.0, 1.0) * e
        if tx["strip_blur"] > 0:
            patch = cv2.GaussianBlur(patch, (0, 0), tx["strip_blur"])
        patch = density_curve(np.clip(patch, 0.0, 1.0), self.gamma)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        p = patch[ya - y0:yb - y0, xa - x0:xb - x0]
        roi = A[ya:yb, xa:xb]
        roi[:] = 1.0 - (1.0 - roi) * (1.0 - p)

    def draw_flat(self, A: np.ndarray, pts: np.ndarray, w: np.ndarray, d: np.ndarray, ss: int = 4):
        """Гладка лінія (диски вздовж кривої + розмиття до ширини краю гліфів)."""
        pad = int(math.ceil(w.max() / 2 + 3 * self.sigma)) + 2
        x0, y0 = int(math.floor(pts[:, 0].min())) - pad, int(math.floor(pts[:, 1].min())) - pad
        x1, y1 = int(math.ceil(pts[:, 0].max())) + pad, int(math.ceil(pts[:, 1].max())) + pad
        H, W = A.shape
        if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
            return
        cw, ch = (x1 - x0) * ss, (y1 - y0) * ss
        canvas = np.zeros((ch, cw), np.float32)
        q = (pts - [x0, y0]) * ss
        for i in range(len(q)):                     # диски вздовж кривої (кінці — круглі, як у ручки)
            r = max(1, int(round(w[i] * ss / 2)))
            c = (int(round(q[i, 0])), int(round(q[i, 1])))
            cv2.circle(canvas, c, r, float(d[i]), -1)
            if i:
                cv2.line(canvas, (int(round(q[i - 1, 0])), int(round(q[i - 1, 1]))), c,
                         float(min(d[i], d[i - 1])), int(max(1, round((w[i] + w[i - 1]) / 2 * ss))))
        patch = cv2.resize(canvas, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        patch = cv2.GaussianBlur(patch, (0, 0), self.sigma)
        patch = density_curve(np.clip(patch, 0.0, 1.0), self.gamma)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        p = patch[ya - y0:yb - y0, xa - x0:xb - x0]
        roi = A[ya:yb, xa:xb]
        roi[:] = 1.0 - (1.0 - roi) * (1.0 - p)

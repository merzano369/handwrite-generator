"""Етап 5: рендер сторінок — гліфи й штрихи на фоні.

* Гліф ставиться базовою точкою на криву лінії розлиновки, повертається за дотичною до неї,
  масштаб = локальний крок / крок гліфа (перспектива враховується автоматично).
* Імітація руки (config.yaml → hand): поворот, масштаб, зсув від базової лінії, дрейф рядка.
* Риски дробів, рамки, корінь, з'єднання літер — рукописні штрихи: вигин, тремтіння,
  нерівний натиск, звужені кінці.
* Чорнило: альфа-шар → розмиття + зерно → multiply на фото фону (зберігає світло й текстуру).
"""
from __future__ import annotations

import math
import random

import cv2
import numpy as np
from PIL import Image, ImageOps

from .boxes import GItem, SItem
from .compose import Page
from .glyphs import GlyphSet


class LineFrame:
    """Перетворення одиниць рядка (u вздовж, v вгору від базової лінії) → px сторінки."""

    def __init__(self, page: Page, line: int, cfg: dict, rng: random.Random):
        self.g = page.geom
        self.i = line
        self.ts = cfg["hand"]["text_scale"]
        H = cfg["hand"]
        # повільний дрейф: сума синусоїд із випадковими фазами
        self.amp = H["drift_step"]
        self.per = H["drift_period"]
        self.ph = [rng.uniform(0, 2 * math.pi) for _ in range(3)]
        self.k = [rng.uniform(0.6, 1.4) for _ in range(3)]
        self.offset = rng.uniform(-0.5, 0.5) * self.amp
        p = H["line_scale_pct"] / 100
        self.scale = 1 + rng.uniform(-p, p)

    def drift(self, X: float) -> float:
        u = X / max(self.g.step(self.i, X), 1)
        return self.offset + self.amp * sum(math.sin(2 * math.pi * u * kk / self.per + ph)
                                            for kk, ph in zip(self.k, self.ph)) / 2.2

    def point(self, x_atom: float, ux: float, uy: float):
        st0 = self.g.step(self.i, x_atom) * self.ts * self.scale
        X = x_atom + ux * st0
        st = float(self.g.step(self.i, X)) * self.ts * self.scale
        yb = float(self.g.y(self.i, X))
        th = self.g.angle(self.i, X)
        off = (uy + self.drift(X)) * st
        return X + off * math.sin(th), yb - off * math.cos(th), st, th


class Renderer:
    def __init__(self, glyphs: GlyphSet, cfg: dict, seed: int, debug_words: bool = False):
        self.G = glyphs
        self.cfg = cfg
        self.seed = seed
        self.debug_words = debug_words

    def render_page(self, page: Page) -> np.ndarray:
        bg = np.asarray(ImageOps.exif_transpose(Image.open(page.geom.img_path)).convert("RGB"), np.float32)
        H, W = bg.shape[:2]
        A = np.zeros((H, W), np.float32)
        rng = random.Random(self.seed * 1000 + page.number)
        frames = {}
        line_dark = {}
        Hc = self.cfg["hand"]
        ink = self.cfg["ink"]
        for pl in page.placed:
            fr = frames.get(pl.line)
            if fr is None:
                fr = frames[pl.line] = LineFrame(page, pl.line, self.cfg, random.Random(rng.random()))
                line_dark[pl.line] = 1 - rng.uniform(0, ink["line_var"])
            for it in pl.atom.box.items:
                if isinstance(it, GItem):
                    self._glyph(A, it, pl.x, fr, rng, line_dark[pl.line] * (1 - rng.uniform(0, ink["glyph_var"])))
                elif isinstance(it, SItem):
                    self._stroke(A, it, pl.x, fr, rng, line_dark[pl.line])
        # під різкість фото
        if ink["blur_px"] > 0:
            A = cv2.GaussianBlur(A, (0, 0), ink["blur_px"])
        if ink["grain"] > 0:
            nrng = np.random.default_rng(self.seed * 7 + page.number)
            n = cv2.GaussianBlur(nrng.normal(0, 1, A.shape).astype(np.float32), (0, 0), 0.8) * 2.2
            A = np.clip(A * (1 + ink["grain"] * n), 0, 1)
        T = np.array(ink["transmittance"], np.float32)
        out = bg * (1 - A[..., None] * (1 - T[None, None, :]))
        if ink["noise"] > 0:
            nrng = np.random.default_rng(self.seed * 11 + page.number)
            out += nrng.normal(0, ink["noise"], out.shape).astype(np.float32) * np.minimum(A * 3, 1)[..., None]
        img = np.clip(out + 0.5, 0, 255).astype(np.uint8)
        if self.debug_words:
            img = self._debug_words(img, page, frames)
        return img

    def _debug_words(self, img, page, frames):
        """Рамки слів: зелена — слово з банку, червона — складене з окремих літер."""
        img = img.copy()
        for pl in page.placed:
            src = getattr(pl.atom, "word_src", None)
            if src is None:
                continue
            fr = frames.get(pl.line)
            if fr is None:
                continue
            b = pl.atom.box
            corners = [fr.point(pl.x, ux, uy)[:2] for ux, uy in ((0, b.h), (b.w, b.h), (b.w, -b.d), (0, -b.d))]
            pts = np.array(corners, np.int32)
            col = (0, 170, 0) if src == "bank" else (220, 0, 0)
            cv2.polylines(img, [pts], True, col, 4)
        return img

    # ---------------------------------------------------------------- гліф ----
    def _glyph(self, A, it: GItem, x_atom, fr: LineFrame, rng, dark):
        Hc = self.cfg["hand"]
        g = it.g
        a = self.G.image(g)
        X, Y, st, th = fr.point(x_atom, it.x, it.y)
        nojit = getattr(it, "nojit", False)
        Y += 0.0 if nojit else rng.uniform(-Hc["baseline_px"], Hc["baseline_px"])
        p = Hc["scale_pct"] / 100
        js = 1.0 if nojit else 1 + rng.uniform(-p, p)
        k = st / g.step_px * js
        sx, sy = k * it.sx, k * it.sy
        phi = th + (0.0 if nojit else math.radians(rng.uniform(-Hc["rotation_deg"], Hc["rotation_deg"])))
        sh = math.tan(math.radians(Hc["slant_deg"]))
        c, s = math.cos(phi), math.sin(phi)
        R = np.array([[c, -s], [s, c]])
        S = np.array([[sx, -sh * sy], [0, sy]])
        M = R @ S
        off = np.array([X, Y]) - M @ np.array([0.0, g.baseline_px])
        h, w = a.shape
        corners = M @ np.array([[0, w, w, 0], [0, 0, h, h]], float) + off[:, None]
        x0, y0 = int(math.floor(corners[0].min())) - 2, int(math.floor(corners[1].min())) - 2
        x1, y1 = int(math.ceil(corners[0].max())) + 2, int(math.ceil(corners[1].max())) + 2
        Hh, Ww = A.shape
        if x1 <= 0 or y1 <= 0 or x0 >= Ww or y0 >= Hh:
            return
        x0c, y0c, x1c, y1c = max(x0, 0), max(y0, 0), min(x1, Ww), min(y1, Hh)
        Mr = np.hstack([M, (off - [x0c, y0c])[:, None]]).astype(np.float32)
        size = (x1c - x0c, y1c - y0c)
        ink = self.cfg["ink"]
        if ink.get("edge_mode", "sdf") == "sdf":
            # однакова різкість країв для всіх гліфів: край з поля відстаней, ширина переходу — у px сторінки
            d, dens = self.G.sdf(g, ink.get("sdf_threshold", 0.5))
            dw = cv2.warpAffine(d, Mr, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=50.0)
            ww = cv2.warpAffine(dens, Mr, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            k_iso = math.sqrt(abs(sx * sy))        # px сторінки на px гліфа
            edge = ink.get("edge_px", 1.0)
            patch = np.clip(0.5 - dw * k_iso / edge, 0.0, 1.0) * ww
        else:
            src = a
            down = min(sx, sy)
            if down < 0.8:
                src = cv2.GaussianBlur(a, (0, 0), 0.45 / max(down, 0.2))
            patch = cv2.warpAffine(src, Mr, size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        roi = A[y0c:y1c, x0c:x1c]
        roi[:] = 1 - (1 - roi) * (1 - patch * dark)

    # -------------------------------------------------------------- штрихи ----
    def _stroke(self, A, it: SItem, x_atom, fr: LineFrame, rng, dark):
        Sc = self.cfg["strokes"]
        pts = [fr.point(x_atom, ux, uy) for ux, uy in it.pts]
        st = np.mean([p[2] for p in pts])
        P = np.array([[p[0], p[1]] for p in pts], float)
        width_u = Sc["width"] if Sc.get("width") else (self.G.pen_width() or self.G.stroke_w)
        wpx = max(1.2, width_u * st * it.width)
        path = _hand_path(P, rng, Sc, st)
        _draw_path(A, path, wpx, rng, Sc, dark * (0.92 if it.kind == "connect" else 0.97),
                   taper_start=(it.kind != "sqrt_join"))


def _hand_path(P: np.ndarray, rng, Sc, st) -> np.ndarray:
    """Полілінія через точки P з вигином і тремтінням, щільно дискретизована (≈0,5 px)."""
    if len(P) > 6:
        # уже гладка крива (Безьє): лише щільна дискретизація + тремтіння вздовж усієї довжини
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        L = cum[-1]
        if L < 1:
            return P
        u = np.linspace(0, L, max(8, int(L / 0.5)))
        pts = np.stack([np.interp(u, cum, P[:, 0]), np.interp(u, cum, P[:, 1])], 1)
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
        nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
        knots = max(3, int(L / (0.6 * st)) + 2)
        kv = np.array([rng.gauss(0, 1) for _ in range(knots)]) * Sc["wobble"] * st
        wob = np.interp(u / L * (knots - 1), np.arange(knots), kv)
        return pts + wob[:, None] * nrm
    out = []
    for a, b in zip(P[:-1], P[1:]):
        L = np.linalg.norm(b - a)
        if L < 0.5:
            continue
        n = max(4, int(L / 0.5))
        t = np.linspace(0, 1, n)
        d = (b - a) / L
        nrm = np.array([-d[1], d[0]])
        bow = rng.uniform(-1, 1) * Sc["bow"] * L * (0.4 if len(P) > 2 else 1.0)
        # тремтіння: гладкий шум
        knots = max(3, int(L / (0.6 * st)) + 2)
        kv = np.array([rng.gauss(0, 1) for _ in range(knots)]) * Sc["wobble"] * st
        wob = np.interp(t * (knots - 1), np.arange(knots), kv)
        seg = a[None, :] + t[:, None] * (b - a)[None, :] + ((4 * bow * t * (1 - t)) + wob)[:, None] * nrm[None, :]
        out.append(seg)
    return np.vstack(out) if out else P


def _draw_path(A, path: np.ndarray, wpx: float, rng, Sc, dark, taper_start: bool = True):
    if len(path) < 2:
        return
    ss = 3  # суперсемплінг
    x0, y0 = np.floor(path.min(0) - wpx * 2 - 2).astype(int)
    x1, y1 = np.ceil(path.max(0) + wpx * 2 + 2).astype(int)
    Hh, Ww = A.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Ww), min(y1, Hh)
    if x1 <= x0 or y1 <= y0:
        return
    canvas = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.float32)
    n = len(path)
    t = np.linspace(0, 1, n)
    taper = Sc["taper"]
    prof = taper + (1 - taper) * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.35
    if not taper_start:      # продовження вже написаного штриха — без звуження на початку
        prof = np.where(t < 0.5, 1.0, prof)
    knots = 6
    kv = np.array([rng.uniform(-1, 1) for _ in range(knots)])
    press = 1 + Sc["pressure"] * np.interp(t * (knots - 1), np.arange(knots), kv)
    for (px, py), pr, pp in zip(path, prof, press):
        r = max(0.5, wpx * 0.5 * pr * min(pp, 1.15)) * ss
        val = float(np.clip(0.75 + 0.25 * pp, 0, 1))
        cv2.circle(canvas, (int(round((px - x0) * ss)), int(round((py - y0) * ss))), int(round(r)), val, -1, cv2.LINE_AA)
    patch = cv2.resize(canvas, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    roi = A[y0:y1, x0:x1]
    roi[:] = 1 - (1 - roi) * (1 - np.clip(patch, 0, 1) * dark)

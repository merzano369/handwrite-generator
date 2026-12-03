"""Джерела вимірів розмиття: кожне дає набір «у точці (x, y) упоперек напрямку n розмиття σ».

* EdgeProbe — різкі межі в площині паперу на фото фону: край аркуша на тлі столу, краї дірок. Сходинка → σ.
  Спіраль (поза площиною паперу), лінії розлиновки й поля (тонкі, не сходинки) і межі, де жодна сторона не
  папір (текстура столу), не враховуються.
* LineProbe — лінії розлиновки й лінія поля (лежать у площині паперу, по всій сторінці). Профіль упоперек
  лінії = смужка ширини w ⊗ гаус σ. Ширина й σ одного профілю підміняють одна одну, тому ширина — одна на всю
  групу ліній (друк однаковий), підбирається за найменшою сумарною похибкою; група з розкиданими σ (лінія
  надрукована розмито, як на шорсткому папері) відкидається цілком.
* InkEdgeProbe — край штриха згенерованого чорнила (альфа), той самий спосіб, що й EdgeProbe: власна м'якість
  чорнила, яку не треба розмивати вдруге.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from .fit import fit_bars, fit_steps


@dataclass
class Samples:
    """Виміри: x, y (px), nx, ny (одиничний напрямок упоперек краю), s2 = σ² (px²), w — вага, src — джерело."""
    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    nx: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ny: np.ndarray = field(default_factory=lambda: np.zeros(0))
    s2: np.ndarray = field(default_factory=lambda: np.zeros(0))
    w: np.ndarray = field(default_factory=lambda: np.zeros(0))
    src: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))

    @classmethod
    def make(cls, x, y, nx, ny, sigma, weight: float, src: str) -> "Samples":
        x = np.asarray(x, float)
        n = len(x)
        w = np.full(n, float(weight) / max(n, 1))        # уся група важить weight, незалежно від кількості
        return cls(x, np.asarray(y, float), np.asarray(nx, float), np.asarray(ny, float),
                   np.asarray(sigma, float) ** 2, w, np.full(n, src, dtype=object))

    def __len__(self):
        return len(self.x)

    def __add__(self, o: "Samples") -> "Samples":
        return Samples(*(np.concatenate([getattr(self, k), getattr(o, k)]) for k in
                         ("x", "y", "nx", "ny", "s2", "w", "src")))

    def angle(self) -> np.ndarray:
        """Напрямок n (градуси, 0…180): 0 — упоперек вертикального краю, 90 — упоперек горизонтального."""
        return np.degrees(np.arctan2(self.ny, self.nx)) % 180.0

    def counts(self) -> dict:
        return {s: int((self.src == s).sum()) for s in sorted(set(self.src))}


class Sampler:
    """Профілі зображення вздовж напрямків (nx, ny) через точки (x, y): N×T, кубічний сплайн.

    Білінійна інтерполяція сама розмиває профіль (різкий край σ≈0,3 px міряється як 0,6), кубічна — майже ні
    (0,8 → 0,86 при очікуваних 0,85). Сплайн-коефіцієнти рахуються один раз на зображення."""

    def __init__(self, img: np.ndarray):
        self.coef = spline_filter(np.asarray(img, np.float64), order=3, mode="nearest")

    def __call__(self, x, y, nx, ny, t: np.ndarray) -> np.ndarray:
        X = np.asarray(x, float)[:, None] + np.asarray(nx, float)[:, None] * t[None, :]
        Y = np.asarray(y, float)[:, None] + np.asarray(ny, float)[:, None] * t[None, :]
        return map_coordinates(self.coef, [Y.ravel(), X.ravel()], order=3, mode="nearest",
                               prefilter=False).reshape(X.shape)


def _gradients(img: np.ndarray):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return gx, gy, np.hypot(gx, gy)


def _local_max(g: np.ndarray) -> np.ndarray:
    return g >= cv2.dilate(g, np.ones((3, 3), np.uint8))


def _thin(ys, xs, n: int, seed: int):
    if len(ys) <= n:
        return ys, xs
    idx = np.random.default_rng(seed).choice(len(ys), n, replace=False)
    return ys[idx], xs[idx]


def _xn(geom, x):
    return (np.asarray(x, float) - geom.W / 2) / geom.W


def _yn(geom, y):
    return (np.asarray(y, float) - geom.H / 2) / geom.H


class EdgeProbe:
    """Сходинки в площині паперу на фото фону."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def exclude_mask(self, geom) -> np.ndarray:
        """Де НЕ міряти: смуги ліній розлиновки й поля (тонкі лінії — не сходинки) і смуга спіралі."""
        c = self.cfg
        m = np.zeros((geom.H, geom.W), np.uint8)
        band = int(round(c["line_band_px"]))
        xs = np.arange(0, geom.W, 8, dtype=float)
        for L in geom.lines:
            ys = np.polyval(L["coef"], _xn(geom, xs))
            cv2.polylines(m, [np.stack([xs, ys], 1).astype(np.int32)], False, 1, 2 * band + 1)
        info = geom.info
        yy = np.arange(0, geom.H, 8, dtype=float)
        if "margin" in info:
            mx = np.polyval(info["margin"], _yn(geom, yy))
            cv2.polylines(m, [np.stack([mx, yy], 1).astype(np.int32)], False, 1, 2 * band + 1)
        if "spiral" in info:
            sx = np.polyval(info["spiral"], _yn(geom, yy))
            half = int(round(c["spiral_band"] * float(info.get("period_px", 120.0))))
            cv2.polylines(m, [np.stack([sx, yy], 1).astype(np.int32)], False, 1, 2 * half + 1)
        return m.astype(bool)

    def paper_level(self, gray: np.ndarray, geom) -> float:
        z = geom.zone() if hasattr(geom, "zone") else None
        vals = gray[z] if z is not None and z.any() else gray.ravel()
        return float(np.median(vals))

    def samples(self, rgb: np.ndarray, geom) -> Samples:
        c = self.cfg
        img = rgb.astype(np.float32)
        G = [_gradients(img[..., k]) for k in range(img.shape[2])]
        gs = np.stack([g[2] for g in G])
        ch = gs.argmax(axis=0)                        # канал із найсильнішим краєм у кожному пікселі
        g = gs.max(axis=0)
        cand = (g > c["min_gradient"]) & _local_max(g) & ~self.exclude_mask(geom)
        b = int(c["border_px"])
        cand[:b], cand[-b:], cand[:, :b], cand[:, -b:] = False, False, False, False
        ys, xs = np.nonzero(cand)
        ys, xs = _thin(ys, xs, int(c["max_points"]), int(c["seed"]))
        if len(ys) == 0:
            return Samples()
        gray = img.mean(axis=2)
        paper = self.paper_level(gray, geom)
        gray_s = Sampler(gray)
        t = np.arange(-c["half_window"], c["half_window"] + 1e-9, c["step"])
        out = Samples()
        for k in range(img.shape[2]):
            sel = ch[ys, xs] == k
            if not sel.any():
                continue
            y, x = ys[sel], xs[sel]
            gx, gy, gg = G[k]
            nx, ny = gx[y, x] / gg[y, x], gy[y, x] / gg[y, x]
            P = Sampler(img[..., k])(x, y, nx, ny, t)
            sig, q, rms = fit_steps(t, P)
            lo, hi, cc = q[:, 0], q[:, 1], q[:, 2]
            contrast = np.abs(hi - lo)
            Pg = gray_s(x, y, nx, ny, t)
            bright = np.maximum(Pg[:, :6].mean(axis=1), Pg[:, -6:].mean(axis=1))   # світла сторона — папір?
            ok = ((contrast >= c["min_contrast"]) & (np.abs(cc) <= c["max_center_offset"])
                  & (rms <= c["max_rel_rms"] * contrast) & (sig >= c["sigma_range"][0]) & (sig <= c["sigma_range"][1])
                  & (bright >= c["paper_frac"] * paper))
            out = out + Samples.make(x[ok] + nx[ok] * cc[ok], y[ok] + ny[ok] * cc[ok], nx[ok], ny[ok], sig[ok], 1.0,
                                     "edges")
        if len(out):
            out.w[:] = float(c["weight"]) / len(out)
        return out


class LineProbe:
    """Лінії розлиновки (y = f(x)) і лінія поля (x = f(y)): профіль упоперек, ширина — одна на групу."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.report: dict = {}

    def _segment_profiles(self, smp: Sampler, pts: np.ndarray, nrm: np.ndarray, t: np.ndarray, tc: np.ndarray):
        """Профілі кожної точки вздовж лінії, вирівняні за центром темряви, → медіана (T) або None."""
        P = smp(pts[:, 0], pts[:, 1], nrm[:, 0], nrm[:, 1], t)
        base = np.median(P, axis=1, keepdims=True)
        dk = np.clip(base - P, 0, None)
        core = np.abs(t) <= self.cfg["center_window"]
        mass = dk[:, core].sum(axis=1)
        good = mass > self.cfg["min_mass"]
        if good.sum() < self.cfg["min_columns"]:
            return None
        cen = (dk[:, core] * t[core][None, :]).sum(axis=1)[good] / mass[good]
        Pa = np.array([np.interp(tc + c, t, p) for c, p in zip(cen, P[good])])
        return np.median(Pa, axis=0)

    @staticmethod
    def _best_width(tc: np.ndarray, P: np.ndarray, widths):
        """Ширина з найменшою сумарною похибкою по всіх профілях групи → (похибка, w, σ, q, rms)."""
        best = None
        for w in widths:
            sig, q, rms = fit_bars(tc, P, float(w))
            cost = float(np.sum(rms ** 2))
            if best is None or cost < best[0]:
                best = (cost, float(w), sig, q, rms)
        return best

    @staticmethod
    def _channel(samplers: list, pts: np.ndarray, nrm: np.ndarray, tc: np.ndarray) -> int:
        """Канал, у якому лінія найтемніша відносно тла (синя лінія — червоний канал, червона — зелений)."""
        depth = []
        for smp in samplers:
            P = smp(pts[:, 0], pts[:, 1], nrm[:, 0], nrm[:, 1], tc)
            depth.append(float(np.median(np.median(P, axis=1) - P.min(axis=1))))
        return int(np.argmax(depth))

    def _curves(self, geom):
        """Групи кривих: {"ruled": [...], "margin": [...]}; крива — (точки N×2, нормалі N×2) у px."""
        c = self.cfg
        groups = {"ruled": [], "margin": []}
        st = float(c["column_step"])
        for L in geom.lines:
            if L.get("interpolated"):
                continue
            x0, x1 = float(L.get("x_from", 0)), float(L.get("x_to", geom.W))
            xs = np.arange(x0 + c["end_pad"], x1 - c["end_pad"], st)
            if len(xs) < 2:
                continue
            ys = np.polyval(L["coef"], _xn(geom, xs))
            dy = np.polyval(np.polyder(L["coef"]), _xn(geom, xs)) / geom.W
            n = np.stack([-dy, np.ones_like(dy)], 1) / np.sqrt(1 + dy ** 2)[:, None]
            groups["ruled"].append((np.stack([xs, ys], 1), n))
        info = geom.info
        if c["margin"] and "margin" in info:
            y0, y1 = info.get("margin_y_range", [0, geom.H])
            yy = np.arange(y0 + c["end_pad"], y1 - c["end_pad"], st)
            if len(yy) >= 2:
                mx = np.polyval(info["margin"], _yn(geom, yy))
                dx = np.polyval(np.polyder(info["margin"]), _yn(geom, yy)) / geom.H
                n = np.stack([np.ones_like(dx), -dx], 1) / np.sqrt(1 + dx ** 2)[:, None]
                groups["margin"].append((np.stack([mx, yy], 1), n))
        return groups

    def samples(self, rgb: np.ndarray, geom) -> Samples:
        c = self.cfg
        img = rgb.astype(np.float32)
        t = np.arange(-c["half_window"] - 4, c["half_window"] + 4 + 1e-9, c["step"])
        tc = np.arange(-c["half_window"], c["half_window"] + 1e-9, c["step"])
        out = Samples()
        self.report = {}
        samplers = [Sampler(img[..., k]) for k in range(img.shape[2])]
        for name, curves in self._curves(geom).items():
            profs, pos, nrms = [], [], []
            for pts, nrm in curves:
                inside = ((pts[:, 0] > 10) & (pts[:, 0] < geom.W - 10) & (pts[:, 1] > 10) & (pts[:, 1] < geom.H - 10))
                pts, nrm = pts[inside], nrm[inside]
                if len(pts) < 2:
                    continue
                k = self._channel(samplers, pts, nrm, tc)  # канал, у якому лінія найконтрастніша
                nseg = int(c["segments"] if name == "ruled" else c["margin_segments"])
                for sp, sn in zip(np.array_split(pts, nseg), np.array_split(nrm, nseg)):
                    p = self._segment_profiles(samplers[k], sp, sn, t, tc)
                    if p is not None:
                        profs.append(p)
                        pos.append(sp.mean(axis=0))
                        m = sn.mean(axis=0)
                        nrms.append(m / np.linalg.norm(m))
            rep = {"segments": len(profs)}
            self.report[name] = rep
            if len(profs) < c["min_segments"]:
                rep["rejected"] = "мало сегментів"
                continue
            P = np.array(profs)
            best = self._best_width(tc, P, c["width_grid"])
            fine = float(c["width_refine"])
            if fine > 0:                                   # уточнення навколо найкращої з грубої сітки
                gw = sorted(c["width_grid"])
                i = gw.index(best[1])
                lo, hi = gw[max(i - 1, 0)], gw[min(i + 1, len(gw) - 1)]
                best = min(best, self._best_width(tc, P, np.arange(lo, hi + 1e-9, fine)), key=lambda b: b[0])
            _, w, sig, q, rms = best
            amp = np.maximum(q[:, 1], 1e-6)
            ok = (rms <= c["max_rel_rms"] * amp) & (sig >= c["sigma_range"][0]) & (sig <= c["sigma_range"][1])
            rep.update({"width_px": round(w, 2), "kept": int(ok.sum())})
            if ok.sum() < c["min_segments"]:
                rep["rejected"] = "профіль не схожий на смужку ⊗ гаус"
                continue
            med = float(np.median(sig[ok]))
            spread = float(np.subtract(*np.percentile(sig[ok], [75, 25]))) / med
            rep.update({"sigma_median": round(med, 3), "spread": round(spread, 3)})
            if spread > c["max_spread"]:
                rep["rejected"] = f"σ розкидані ({spread:.2f} > {c['max_spread']}) — лінія надрукована нечітко"
                continue
            pos_a, n_a = np.array(pos)[ok], np.array(nrms)[ok]
            out = out + Samples.make(pos_a[:, 0], pos_a[:, 1], n_a[:, 0], n_a[:, 1], sig[ok],
                                     float(c["weight"]) * (1.0 if name == "ruled" else float(c["margin_weight"])),
                                     f"lines:{name}")
        return out


class InkEdgeProbe:
    """Край штриха згенерованого чорнила (альфа 0…1): власна м'якість чорнила."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def samples(self, A: np.ndarray) -> Samples:
        c = self.cfg
        A = np.asarray(A, np.float32)
        gx, gy, g = _gradients(A)
        core = cv2.dilate((A > c["core_alpha"]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        cand = (np.abs(A - 0.5) < c["mid_band"]) & (g > c["min_gradient"]) & core
        ys, xs = np.nonzero(cand)
        ys, xs = _thin(ys, xs, int(c["max_points"]), int(c["seed"]))
        if len(ys) == 0:
            return Samples()
        nx, ny = gx[ys, xs] / g[ys, xs], gy[ys, xs] / g[ys, xs]
        t = np.arange(-c["half_window"], c["half_window"] + 1e-9, c["step"])
        P = Sampler(A)(xs, ys, nx, ny, t)
        mid = len(t) // 2
        k = mid + np.argmax(P[:, mid:], axis=1)            # вершина штриха (далі — інший край)
        peak = P[np.arange(len(P)), k]
        mask = np.arange(len(t))[None, :] <= k[:, None]
        sig, q, rms = fit_steps(t, P, mask)
        cc = q[:, 2]
        ok = ((peak >= c["core_alpha"]) & (P[:, 0] <= c["outside_alpha"]) & (rms <= c["max_rms"])
              & (t[k] >= cc + 2.0 * sig) & (sig >= 0.2) & (sig <= 5.0))
        return Samples.make(xs[ok], ys[ok], nx[ok], ny[ok], sig[ok], 1.0, "ink")

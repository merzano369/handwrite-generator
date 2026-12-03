"""Розмиття шару чорнила (альфи) так, щоб край чорнила став таким, як край на фото фону.

Чорнило вже має власну м'якість краю, і профіль цього краю не гаусів (крива щільності робить край різким,
з «хвостом»), тож просте Σ_фону − σ²_чорнила занижує потрібне розмиття. Тому — калібрування (InkCalibration):
на шматку справжньої альфи сторінки міряється σ краю чорнила (тим самим способом, що й фон) після кількох
відомих гаусів s; з цієї таблиці для σ фону береться потрібне s² і «ефективна власна дисперсія чорнила»
v = σ²_фону − s². Додається Σ_дод(x, y) = strength·(Σ_фону(x, y) − v·I) (від'ємні власні значення — нуль).
Видовження чорнила не враховується: гліфи не мають напрямленого розмиття (виміряне 0,02…0,07 px² — похибка).
Розмивається альфа до множення на фон — фон уже розмитий камерою, його не чіпаємо.

Σ_дод змінюється по кадру лише через розфокус d(x, y) (видовження спільне), тож: кілька рівнів d → для кожного
своє (видовжене) ядро → між сусідніми рівнями — лінійне змішування за картою d. Межі зон не видно.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .field import BlurField
from .probes import InkEdgeProbe

_SUPER = 5          # надвибірка ядра: ядро = гаус, проінтегрований по пікселю


def gaussian_kernel(cov: np.ndarray, min_var: float = 0.02) -> np.ndarray | None:
    """Ядро 2D для коваріації cov (px²). Дисперсія дискретного ядра ≈ cov (поправка на інтегрування по пікселю
    −1/12). None — розмиття не потрібне (найбільше власне значення < min_var)."""
    cov = 0.5 * (np.asarray(cov, float) + np.asarray(cov, float).T)
    ev, V = np.linalg.eigh(cov)
    ev = np.maximum(ev, 0.0)
    if ev.max() < min_var:
        return None
    evc = np.maximum(ev - 1.0 / 12.0, 1e-4)
    C = V @ np.diag(evc) @ V.T
    Ci = np.linalg.inv(C)
    r = int(math.ceil(3.5 * math.sqrt(ev.max()))) + 1
    n = 2 * r + 1
    o = (np.arange(n * _SUPER) + 0.5) / _SUPER - (r + 0.5)
    X, Y = np.meshgrid(o, o)
    g = np.exp(-0.5 * (Ci[0, 0] * X * X + 2 * Ci[0, 1] * X * Y + Ci[1, 1] * Y * Y))
    k = g.reshape(n, _SUPER, n, _SUPER).sum(axis=(1, 3))
    return (k / k.sum()).astype(np.float32)


def kernel_cov(k: np.ndarray) -> np.ndarray:
    """Коваріація дискретного ядра (px²) — для перевірки."""
    n = k.shape[0]
    o = np.arange(n) - n // 2
    X, Y = np.meshgrid(o, o)
    s = k.sum()
    mx, my = (k * X).sum() / s, (k * Y).sum() / s
    cxx = (k * (X - mx) ** 2).sum() / s
    cyy = (k * (Y - my) ** 2).sum() / s
    cxy = (k * (X - mx) * (Y - my)).sum() / s
    return np.array([[cxx, cxy], [cxy, cyy]])


class InkCalibration:
    """σ краю чорнила після гауса s: таблиця на шматку альфи → потрібна додана дисперсія для цільової σ."""

    def __init__(self, probe: InkEdgeProbe, sigmas, crop_px: int):
        self.probe, self.sigmas, self.crop_px = probe, [float(v) for v in sigmas], int(crop_px)
        self.table: np.ndarray | None = None          # рядки (s, виміряна σ)

    def crop(self, A: np.ndarray) -> np.ndarray:
        """Квадрат crop_px із найбільшою кількістю чорнила (сума альфи по блоках 32 px)."""
        c = min(self.crop_px, A.shape[0], A.shape[1])
        small = cv2.resize(A.astype(np.float32), (max(1, A.shape[1] // 32), max(1, A.shape[0] // 32)),
                           interpolation=cv2.INTER_AREA)
        k = max(1, c // 32)
        dens = cv2.boxFilter(small, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
        j, i = np.unravel_index(int(np.argmax(dens)), dens.shape)
        y0 = int(np.clip(j * 32 + 16 - c // 2, 0, A.shape[0] - c))
        x0 = int(np.clip(i * 32 + 16 - c // 2, 0, A.shape[1] - c))
        return A[y0:y0 + c, x0:x0 + c].astype(np.float32)

    def measure(self, A: np.ndarray, min_samples: int) -> bool:
        a = self.crop(A)
        rows = []
        for sg in self.sigmas:
            k = gaussian_kernel(np.eye(2) * sg * sg, 1e-3) if sg > 0 else None
            b = a if k is None else cv2.filter2D(a, -1, k, borderType=cv2.BORDER_CONSTANT)
            smp = self.probe.samples(b)
            if len(smp) < min_samples:
                continue
            rows.append((sg, float(np.median(np.sqrt(smp.s2)))))
        if len(rows) < 3:
            return False
        t = np.array(rows)
        t[:, 1] = np.maximum.accumulate(t[:, 1])      # монотонно (захист від шуму виміру)
        self.table = t
        return True

    def own_variance(self, target_sigma: float) -> float:
        """v = σ²_ціль − s², де s — гаус, після якого край чорнила має σ_ціль (поза таблицею — гаусове
        додавання від крайнього рядка)."""
        s, m = self.table[:, 0], self.table[:, 1]
        if target_sigma <= m[0]:
            return target_sigma ** 2                  # чорнило вже таке м'яке — нічого не додавати
        if target_sigma >= m[-1]:
            return float(m[-1] ** 2 - s[-1] ** 2)
        need = float(np.interp(target_sigma, m, s))
        return target_sigma ** 2 - need ** 2


class InkBlur:
    """Розмиття чорнила під фото фону. fields — джерело поля фону з .field(geom) (source: measured; зазвичай
    ProfileFields — з профілю фону) або None (manual)."""

    def __init__(self, cfg: dict, fields=None):
        self.cfg = cfg
        self.fields = fields
        if cfg["source"] not in ("measured", "manual"):
            raise ValueError(f"blur.source={cfg['source']}: очікується measured або manual")
        if cfg["source"] == "measured" and fields is None:
            raise ValueError("blur.source=measured потребує джерела поля (профіль фону)")
        self.probe = InkEdgeProbe(cfg["ink"]["probe"])
        self.calib = InkCalibration(self.probe, cfg["ink"]["calib_sigmas"], cfg["ink"]["calib_crop_px"])
        self._calibrated: bool | None = None
        self.last: dict = {}

    # ------------------------------------------------------------ складові ----
    def target(self, geom) -> BlurField | None:
        """Σ фону для цієї сторінки (виміряне або задане вручну)."""
        if self.cfg["source"] == "manual":
            m = self.cfg["manual"]
            return BlurField.constant(geom.W, geom.H, m["sigma"], m["motion_px"], m["motion_angle"])
        return self.fields.field(geom)

    def own_variance(self, A: np.ndarray, target_sigma: float) -> float:
        """Ефективна власна дисперсія чорнила (px²) для цільової σ: задана (ink.sigma) або з калібрування
        (один раз — на першій сторінці з досить краями; замало — fallback_sigma)."""
        ic = self.cfg["ink"]
        if ic["sigma"] is not None:
            return float(ic["sigma"]) ** 2
        if self._calibrated is None:
            self._calibrated = self.calib.measure(A, int(ic["min_samples"])) or None
        if not self._calibrated:
            return float(ic["fallback_sigma"]) ** 2
        return self.calib.own_variance(target_sigma)

    def added(self, A: np.ndarray, geom) -> BlurField | None:
        """Σ_дод = strength·(Σ_фону − v·I); None — нічого не додавати."""
        tgt = self.target(geom)
        if tgt is None or float(self.cfg["strength"]) <= 0:
            return None
        v = self.own_variance(A, math.sqrt(float(tgt.d.mean())))
        return tgt.shifted(-v, 0.0, 0.0, float(self.cfg["strength"]))

    # ---------------------------------------------------------- застосування ----
    def apply(self, A: np.ndarray, geom) -> np.ndarray:
        if not A.any():
            return A
        add = self.added(A, geom)
        if add is None:
            return A
        ys, xs = np.nonzero(A > 0)
        dmax = float(add.d.max()) + add.m
        pad = int(math.ceil(3.5 * math.sqrt(max(dmax, 0.0)))) + 3
        y0, y1 = max(0, ys.min() - pad), min(A.shape[0], ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(A.shape[1], xs.max() + pad + 1)
        sub = A[y0:y1, x0:x1].astype(np.float32)
        D = add.d_map(sub.shape, x0, y0)
        lo, hi = float(D.min()), float(D.max())
        n = 1 if hi - lo < 1e-3 else max(2, int(self.cfg["levels"]))
        levels = np.linspace(lo, hi, n)
        mv = float(self.cfg["min_var"])
        blurred = []
        for d in levels:
            k = gaussian_kernel(np.array([[d + add.a, add.b], [add.b, d - add.a]]), mv)
            blurred.append(sub if k is None else cv2.filter2D(sub, -1, k, borderType=cv2.BORDER_CONSTANT))
        if n == 1:
            out = blurred[0]
        else:
            f = (D - lo) / (hi - lo) * (n - 1)
            i = np.clip(np.floor(f).astype(int), 0, n - 2)
            fr = (f - i).astype(np.float32)
            out = np.zeros_like(sub)
            for j in range(n - 1):
                m = i == j
                if m.any():
                    out[m] = (1 - fr[m]) * blurred[j][m] + fr[m] * blurred[j + 1][m]
        res = A.copy()
        res[y0:y1, x0:x1] = np.clip(out, 0.0, 1.0)
        self.last = {"levels_px2": np.round(levels, 3).tolist(), "aniso_px2": [round(add.a, 3), round(add.b, 3)]}
        return res

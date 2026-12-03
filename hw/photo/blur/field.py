"""Поле розмиття кадру: гаус із коваріацією Σ(x, y) = d(x, y)·I + [[a, b], [b, −a]].

* d(x, y) — розфокус (однаковий у всі боки), змінюється по кадру: значення в центрах сітки зон, між ними —
  білінійно.
* (a, b) — видовження, спільне для кадру (змаз від руху камери, астигматизм): σ² уздовж головного напрямку
  d + m, упоперек d − m, m = √(a² + b²), кут головного напрямку θ = ½·atan2(b, a).

Вимір σ упоперек напрямку n у точці p: σ² = nᵀΣn = d(p) + a(nx² − ny²) + 2b·nx·ny — лінійно за (d-сітка, a, b),
тому поле підганяється зваженими найменшими квадратами (Хубер — проти викидів) з регуляризацією:
сусідні зони — схожі (smooth), зона без вимірів — до загального рівня (pull), видовження — до нуля (ridge).
Обережність: кожна складова видовження оцінюється, лише якщо є виміри в обох її напрямках (кошики по 45°, у
кожному ≥ min_share усієї ваги вимірів і ≥ min_count вимірів; сегмент лінії — медіана сотень стовпчиків, тож
рахується вага, а не штуки): a — «горизонталь проти вертикалі» (кошики 0° і 90°), b — «діагональ проти
діагоналі» (45° і 135°); інакше ця складова — нуль. m обмежене max_px2 і 0,95·min d.
"""
from __future__ import annotations

import math

import numpy as np

from .probes import Samples


class BlurField:
    def __init__(self, W: int, H: int, d: np.ndarray, a: float = 0.0, b: float = 0.0, report: dict | None = None):
        self.W, self.H = int(W), int(H)
        self.d = np.asarray(d, float).reshape(np.shape(d))   # gy × gx, px²
        self.a, self.b = float(a), float(b)
        self.report = report or {}

    # ---------------------------------------------------------------- сітка ----
    @property
    def grid(self) -> tuple[int, int]:
        return self.d.shape[1], self.d.shape[0]

    def _coords(self, x, y):
        gx, gy = self.grid
        u = np.clip(np.asarray(x, float) / self.W * gx - 0.5, 0, gx - 1)
        v = np.clip(np.asarray(y, float) / self.H * gy - 0.5, 0, gy - 1)
        return u, v

    @staticmethod
    def bilinear_weights(u, v, gx: int, gy: int) -> np.ndarray:
        """N × (gy·gx): ваги білінійної інтерполяції з центрів зон."""
        u, v = np.atleast_1d(u), np.atleast_1d(v)
        i0 = np.minimum(np.floor(u).astype(int), max(gx - 2, 0))
        j0 = np.minimum(np.floor(v).astype(int), max(gy - 2, 0))
        fu, fv = (u - i0) if gx > 1 else np.zeros_like(u), (v - j0) if gy > 1 else np.zeros_like(v)
        Wt = np.zeros((len(u), gx * gy))
        for dj, wv in ((0, 1 - fv), (1, fv)):
            for di, wu in ((0, 1 - fu), (1, fu)):
                jj, ii = np.minimum(j0 + dj, gy - 1), np.minimum(i0 + di, gx - 1)
                np.add.at(Wt, (np.arange(len(u)), jj * gx + ii), wv * wu)
        return Wt

    def d_at(self, x, y) -> np.ndarray:
        gx, gy = self.grid
        u, v = self._coords(x, y)
        return self.bilinear_weights(u, v, gx, gy) @ self.d.ravel()

    def d_map(self, shape: tuple[int, int], x0: int = 0, y0: int = 0) -> np.ndarray:
        """d на прямокутнику (h, w) з лівим верхнім кутом (x0, y0) — плавно (білінійно між центрами зон)."""
        import cv2
        h, w = shape
        gx, gy = self.grid
        xs = np.arange(x0, x0 + w) + 0.5
        ys = np.arange(y0, y0 + h) + 0.5
        u = np.clip(xs / self.W * gx - 0.5, 0, gx - 1).astype(np.float32)
        v = np.clip(ys / self.H * gy - 0.5, 0, gy - 1).astype(np.float32)
        U, V = np.meshgrid(u, v)
        return cv2.remap(self.d.astype(np.float32), U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # ------------------------------------------------------------ коваріація ----
    def cov(self, x: float, y: float) -> np.ndarray:
        d = float(self.d_at(x, y)[0])
        return np.array([[d + self.a, self.b], [self.b, d - self.a]])

    @property
    def m(self) -> float:
        return math.hypot(self.a, self.b)

    @property
    def angle_deg(self) -> float:
        """Напрямок найсильнішого розмиття (градуси, 0 — горизонталь, 90 — вертикаль)."""
        return math.degrees(0.5 * math.atan2(self.b, self.a)) % 180.0

    def sigma_along(self, x, y, angle_deg: float) -> np.ndarray:
        th = math.radians(angle_deg)
        c, s = math.cos(th), math.sin(th)
        return np.sqrt(np.maximum(self.d_at(x, y) + self.a * (c * c - s * s) + 2 * self.b * c * s, 0.0))

    def shifted(self, dd: float = 0.0, da: float = 0.0, db: float = 0.0, k: float = 1.0) -> "BlurField":
        """k·(Σ + зсув) — для «додати різницю» (Σ фону − Σ чорнила) і сили ефекту."""
        return BlurField(self.W, self.H, k * (self.d + dd), k * (self.a + da), k * (self.b + db), dict(self.report))

    # ---------------------------------------------------------- серіалізація ----
    def to_dict(self) -> dict:
        return {"W": self.W, "H": self.H, "d": np.round(self.d, 4).tolist(), "a": round(self.a, 4),
                "b": round(self.b, 4), "report": self.report}

    @classmethod
    def from_dict(cls, o: dict) -> "BlurField":
        return cls(o["W"], o["H"], np.array(o["d"], float), o["a"], o["b"], o.get("report", {}))

    @classmethod
    def constant(cls, W: int, H: int, sigma: float, motion_px: float = 0.0, motion_angle: float = 0.0) -> "BlurField":
        """Вручну: розфокус σ (px) + змаз довжини motion_px під кутом motion_angle (градуси; дисперсія L²/12)."""
        v = float(motion_px) ** 2 / 12.0
        th = math.radians(motion_angle)
        return cls(W, H, np.full((1, 1), float(sigma) ** 2 + v / 2), v / 2 * math.cos(2 * th),
                   v / 2 * math.sin(2 * th), {"source": "manual"})


def orientation_bins(s: Samples, n_bins: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Кошики напрямку n по 180/n_bins градусів (центри 0, 45, 90, 135): (кількість, частка ваги)."""
    w = 180.0 / n_bins
    k = np.floor(((s.angle() + w / 2) % 180.0) / w).astype(int)
    cnt = np.bincount(k, minlength=n_bins)
    share = np.bincount(k, weights=s.w, minlength=n_bins) / max(float(s.w.sum()), 1e-12)
    return cnt, share


def fit_field(s: Samples, W: int, H: int, cfg: dict) -> BlurField:
    """Поле розмиття з вимірів (див. опис модуля). cfg: grid [gx, gy], smooth, pull, huber, iterations,
    min_var, aniso {enabled, min_share, min_count, ridge, max_px2}."""
    gx, gy = (int(v) for v in cfg["grid"])
    if len(s) == 0:
        raise ValueError("немає вимірів розмиття")
    ac = cfg["aniso"]
    bins, share = orientation_bins(s)
    has = (bins >= int(ac["min_count"])) & (share >= float(ac["min_share"]))
    use_a = bool(ac["enabled"]) and bool(has[0] and has[2])
    use_b = bool(ac["enabled"]) and bool(has[1] and has[3])
    u = np.clip(s.x / W * gx - 0.5, 0, gx - 1)
    v = np.clip(s.y / H * gy - 0.5, 0, gy - 1)
    Bw = BlurField.bilinear_weights(u, v, gx, gy)
    cols = [Bw]
    extra = ([("a", s.nx ** 2 - s.ny ** 2)] if use_a else []) + ([("b", 2 * s.nx * s.ny)] if use_b else [])
    if extra:
        cols.append(np.stack([c for _, c in extra], 1))
    X = np.hstack(cols)
    y = s.s2
    w0 = s.w / s.w.sum()
    order = np.argsort(y)
    cw = np.cumsum(w0[order])
    level = float(y[order][np.searchsorted(cw, 0.5)])          # зважена медіана σ²
    nd = gx * gy
    reg_rows, reg_y = [], []
    lam_s, lam_p = float(cfg["smooth"]), float(cfg["pull"])
    for j in range(gy):
        for i in range(gx):
            k = j * gx + i
            for kk in ([k + 1] if i + 1 < gx else []) + ([k + gx] if j + 1 < gy else []):
                r = np.zeros(X.shape[1])
                r[k], r[kk] = math.sqrt(lam_s), -math.sqrt(lam_s)
                reg_rows.append(r), reg_y.append(0.0)
            r = np.zeros(X.shape[1])
            r[k] = math.sqrt(lam_p)
            reg_rows.append(r), reg_y.append(math.sqrt(lam_p) * level)
    if extra:
        for k in range(nd, nd + len(extra)):
            r = np.zeros(X.shape[1])
            r[k] = math.sqrt(float(ac["ridge"]))
            reg_rows.append(r), reg_y.append(0.0)
    R, Ry = np.array(reg_rows), np.array(reg_y)
    wr = np.ones(len(y))
    beta = np.zeros(X.shape[1])
    for _ in range(int(cfg["iterations"])):
        sw = np.sqrt(w0 * wr)
        A = np.vstack([X * sw[:, None], R])
        rhs = np.concatenate([y * sw, Ry])
        beta = np.linalg.lstsq(A, rhs, rcond=None)[0]
        res = y - X @ beta
        scale = 1.4826 * np.median(np.abs(res)) + 1e-9
        r = np.abs(res) / (float(cfg["huber"]) * scale)
        wr = np.where(r <= 1, 1.0, 1.0 / np.maximum(r, 1e-9))
    d = np.maximum(beta[:nd].reshape(gy, gx), float(cfg["min_var"]))
    coef = {name: float(beta[nd + i]) for i, (name, _) in enumerate(extra)}
    a, b = coef.get("a", 0.0), coef.get("b", 0.0)
    m = math.hypot(a, b)
    cap = min(float(ac["max_px2"]), 0.95 * float(d.min()))
    if m > cap > 0:
        a, b = a * cap / m, b * cap / m
    elif cap <= 0:
        a = b = 0.0
    res = y - X @ beta
    report = {"samples": s.counts(), "bins_0_45_90_135": bins.tolist(), "share_0_45_90_135": np.round(share, 3).tolist(), "aniso_estimated": [n for n, _ in extra],
              "level_px2": round(level, 4), "rms_px2": round(float(np.sqrt(np.average(res ** 2, weights=w0))), 4)}
    cells = np.bincount(np.argmax(Bw, axis=1), minlength=nd).reshape(gy, gx)
    report["samples_per_cell"] = cells.tolist()
    return BlurField(W, H, d, a, b, report)

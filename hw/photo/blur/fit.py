"""Підгонка профілів упоперек краю — пачкою (тисячі профілів за раз, без циклу Python по кожному).

Модель розмиття — гаус: край (сходинка) після розмиття σ — це erf, тонка лінія ширини w — різниця двох erf.
Підгонка — Левенберг–Марквардт одночасно для всіх профілів (N×4 параметри, матриці 4×4 на профіль).
Маска (N×T, 0/1) — які відліки профілю враховувати (наприклад, лише до вершини тонкого штриха чорнила).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

_SQ2 = math.sqrt(2.0)
_ISQ2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _Phi(z):
    return 0.5 * (1.0 + erf(z / _SQ2))


def _phi(z):
    return _ISQ2PI * np.exp(-0.5 * z * z)


def step_model(t: np.ndarray, q: np.ndarray):
    """Сходинка: p = lo + (hi − lo)·Φ((t − c)/σ); q = [lo, hi, c, ln σ] (N×4). → (pred N×T, J N×T×4)."""
    lo, hi, c, ls = (q[:, i:i + 1] for i in range(4))
    s = np.exp(ls)
    z = (t[None, :] - c) / s
    P, f = _Phi(z), _phi(z)
    d = hi - lo
    J = np.stack([1.0 - P, P, -d * f / s, -d * f * z], axis=-1)
    return lo + d * P, J


def bar_model(width: float):
    """Тонка лінія ширини width (px), темніша за тло: p = B − A·[Φ(z₁) − Φ(z₂)]; q = [B, A, c, ln σ]."""
    hw = 0.5 * float(width)

    def model(t: np.ndarray, q: np.ndarray):
        B, A, c, ls = (q[:, i:i + 1] for i in range(4))
        s = np.exp(ls)
        z1 = (t[None, :] - c + hw) / s
        z2 = (t[None, :] - c - hw) / s
        bar = _Phi(z1) - _Phi(z2)
        f1, f2 = _phi(z1), _phi(z2)
        dc = (-f1 + f2) / s
        dls = -f1 * z1 + f2 * z2
        J = np.stack([np.ones_like(bar), -bar, -A * dc, -A * dls], axis=-1)
        return B - A * bar, J
    return model


def lm_fit(model, t: np.ndarray, P: np.ndarray, q0: np.ndarray, mask: np.ndarray | None = None,
           iters: int = 40, ls_range: tuple[float, float] = (math.log(0.15), math.log(8.0))):
    """Левенберг–Марквардт для N профілів одночасно. → (q N×4, rms N — по врахованих відліках)."""
    P = np.asarray(P, np.float64)
    q = np.array(q0, np.float64)
    M = np.ones_like(P) if mask is None else np.asarray(mask, np.float64)
    lam = np.full(len(q), 1e-2)

    def cost(qq):
        pred, _ = model(t, qq)
        return np.sum(M * (pred - P) ** 2, axis=1)

    cur = cost(q)
    eye = np.eye(4)
    for _ in range(iters):
        pred, J = model(t, q)
        r = M * (P - pred)
        JM = J * M[..., None]
        H = np.einsum("nti,ntj->nij", JM, J)
        g = np.einsum("nti,nt->ni", J, r)
        Hd = H + lam[:, None, None] * (H * eye + 1e-9 * eye)
        try:
            dq = np.linalg.solve(Hd, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dq = np.zeros_like(q)
        qn = q + dq
        qn[:, 3] = np.clip(qn[:, 3], *ls_range)
        new = cost(qn)
        ok = np.isfinite(new) & (new < cur)
        q[ok], cur[ok] = qn[ok], new[ok]
        lam = np.where(ok, lam * 0.3, lam * 10.0)
        lam = np.clip(lam, 1e-7, 1e7)
    n = np.maximum(M.sum(axis=1), 1.0)
    return q, np.sqrt(cur / n)


def step_init(t: np.ndarray, P: np.ndarray, mask: np.ndarray | None = None, edge: int = 4) -> np.ndarray:
    """Початкові [lo, hi, c, ln 1] сходинок: рівні — краї профілю, c — перетин середини."""
    M = np.ones_like(P, bool) if mask is None else mask.astype(bool)
    lo = P[:, :edge].mean(axis=1)
    last = np.array([np.flatnonzero(m)[-1] if m.any() else P.shape[1] - 1 for m in M])
    idx = np.clip(last[:, None] - np.arange(edge)[None, :], 0, P.shape[1] - 1)
    hi = np.take_along_axis(P, idx, axis=1).mean(axis=1)
    mid = 0.5 * (lo + hi)
    above = (P - mid[:, None]) * np.sign(hi - lo)[:, None] > 0
    above &= M
    first = np.where(above.any(axis=1), above.argmax(axis=1), P.shape[1] // 2)
    c = t[np.clip(first, 0, len(t) - 1)]
    return np.stack([lo, hi, c, np.zeros_like(lo)], axis=1)


def fit_steps(t: np.ndarray, P: np.ndarray, mask: np.ndarray | None = None, iters: int = 40):
    """Сходинки (краї) → (σ N, q N×4, rms N)."""
    q, rms = lm_fit(step_model, t, P, step_init(t, P, mask), mask, iters)
    return np.exp(q[:, 3]), q, rms


def fit_bars(t: np.ndarray, P: np.ndarray, width: float, iters: int = 40):
    """Тонкі темні лінії відомої ширини → (σ N, q N×4, rms N)."""
    B = np.percentile(P, 90, axis=1)
    A = np.maximum(B - P.min(axis=1), 1.0)
    c = t[np.argmin(P, axis=1)]
    q0 = np.stack([B, A, c, np.zeros_like(B)], axis=1)
    q, rms = lm_fit(bar_model(width), t, P, q0, None, iters)
    return np.exp(q[:, 3]), q, rms

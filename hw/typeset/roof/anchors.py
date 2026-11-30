"""⑥ Автоматичні точки для даху кореня (провайдер для GlyphLibrary.add_anchor_provider).

  «√»   exit  — кінець верхньої перекладини (найправіша точка верхньої смуги чорнила) з напрямком перекладини;
                звідси продовжується дах
  «|@2» entry — один кінець штриха (верхній), exit — інший (нижній): шматок лінії між ними кладеться
                уздовж даху від entry до exit; кінці трохи всередині (trim), щоб не брати заокруглення ручки
Ручні точки (редактор гліфів → overrides.yaml) мають перевагу; ці — лише типові.
Товщина й щільність біля точки — для стику шматків (як у точок з'єднань літер ③).
"""
from __future__ import annotations

import cv2
import numpy as np

from ...glyphs.library import Anchor

INK = 0.35                     # поріг чорнила для геометрії (як у SqrtBuilder)


def stroke_at(a: np.ndarray, x: float, y: float, radius: float) -> tuple[float, float]:
    """Товщина штриха (px) і щільність чорнила біля точки: максимум карти відстаней і альфи в околі."""
    m = (a > 0.3).astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    r = max(2, int(round(radius)))
    y0, y1 = max(0, int(y) - r), min(a.shape[0], int(y) + r + 1)
    x0, x1 = max(0, int(x) - r), min(a.shape[1], int(x) + r + 1)
    win_d, win_a = dt[y0:y1, x0:x1], a[y0:y1, x0:x1]
    if win_d.size == 0 or win_d.max() <= 0:
        return 2.0, 0.5
    return float(2 * win_d.max()), float(np.median(win_a[win_a > 0.3])) if (win_a > 0.3).any() else 0.5


def radical_exit(a: np.ndarray) -> Anchor:
    """Кінець верхньої перекладини «√»: (x, y) px кропу, напрямок перекладини (y вниз), товщина, щільність."""
    m = a > INK
    rows = np.nonzero(m.any(1))[0]
    r0 = rows.min()
    band = m[r0:r0 + max(3, int(0.18 * m.shape[0]))]
    ys, xs = np.nonzero(band)
    xe = xs.max()
    ye = r0 + ys[xs >= xe - 2].mean()
    sel = xs >= xe - 0.3 * m.shape[1]
    slope = 0.0                                   # dy/dx у px кропу (y вниз)
    if sel.sum() > 5 and np.ptp(xs[sel]) > 3:
        slope = float(np.polyfit(xs[sel], r0 + ys[sel], 1)[0])
    d = np.array([1.0, slope]) / np.hypot(1.0, slope)
    w, dens = stroke_at(a, xe - 0.04 * m.shape[1], ye, 0.05 * m.shape[1])
    return Anchor(float(xe), float(ye), "top", (float(d[0]), float(d[1])), w, dens)


def line_ends(a: np.ndarray, trim: float) -> tuple[Anchor, Anchor] | None:
    """Кінці прямого штриха (головна вісь чорнила): entry — верхній, exit — нижній; trim — частка довжини,
    на яку точки зсуваються всередину (заокруглення ручки на кінцях не беремо)."""
    ys, xs = np.nonzero(a > INK)
    if len(xs) < 20:
        return None
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    v = vt[0]
    if v[1] < 0 or (abs(v[1]) < 1e-9 and v[0] < 0):
        v = -v                                    # entry — верхній (лівий) кінець
    t = (P - c) @ v
    lo, hi = np.percentile(t, 0.5), np.percentile(t, 99.5)
    cut = (hi - lo) * trim
    out = []
    for tt, outward in ((lo + cut, -v), (hi - cut, v)):
        near = np.abs(t - tt) <= 1.5
        q = P[near].mean(0) if near.any() else c + tt * v
        w, dens = stroke_at(a, q[0], q[1], 4)
        out.append(Anchor(float(q[0]), float(q[1]), "tail", (float(outward[0]), float(outward[1])), w, dens))
    return out[0], out[1]


class RoofAnchors:
    """Провайдер точок: exit для гліфів знака кореня, entry/exit для гліфів-ліній даху. Ролі точок — для
    підписів у редакторі гліфів."""

    ROLES = {
        "radical": {"exit": "Вихід даху: звідки продовжується дах кореня (тягніть усередину перекладини — "
                            "дах на неї заходить; стрілка — напрямок перекладини)"},
        "piece": {"entry": "Початок шматка лінії даху (ліворуч на даху)",
                  "exit": "Кінець шматка лінії даху (праворуч на даху); довжина шматка — між точками"},
    }

    def __init__(self, radical: str, piece: str, trim: float):
        self.keys = {"radical": radical, "piece": piece}
        self.trim = trim
        self._cache: dict = {}

    @classmethod
    def from_cfg(cls, typeset_cfg: dict) -> "RoofAnchors":
        """З розділів config/typeset.yaml: sqrt.glyph (знак) і sqrt_roof.piece / piece_trim (лінія)."""
        r = typeset_cfg["sqrt_roof"]
        return cls(typeset_cfg["sqrt"]["glyph"], r["piece"], r["piece_trim"])

    def role(self, lib, key: str) -> str | None:
        for role, k in self.keys.items():
            if key == k or key == lib.resolve(k):
                return role
        return None

    def roles(self, lib, key: str) -> dict | None:
        """{поле: підпис} для гліфа (None — гліф не стосується даху)."""
        r = self.role(lib, key)
        return dict(self.ROLES[r]) if r else None

    def anchors(self, lib, rec) -> dict | None:
        role = self.role(lib, rec.key)
        if role is None:
            return None
        ck = (rec.file, role, self.trim)
        got = self._cache.get(ck)
        if got is None:
            a = lib.alpha(rec)
            if role == "radical":
                got = {"exit": radical_exit(a)}
            else:
                ends = line_ends(a, self.trim)
                got = {"entry": ends[0], "exit": ends[1]} if ends else {}
            self._cache[ck] = got
        return got

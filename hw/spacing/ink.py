"""④ Відстань між ЧОРНИЛОМ двох сусідніх символів (а не між рамками картинок).

Профіль символу — для кожної смуги висоти (крок row_bin, одиниці — кроки лінії, 0 = базова лінія,
вгору +) найлівіший і найправіший піксель чорнила. Відстань між лівим L і правим R символом —
найменший горизонтальний проміжок між правим краєм L і лівим краєм R у смугах, де чорнило є в обох
(з допуском по висоті tolerance: косі штрихи «бачать» сусіда трохи вище/нижче). Якщо спільних смуг
немає (крапка після «у», апостроф) — проміжок між рамками чорнила (ink box). Обидві міри змішуються
(profile_weight). Тією самою функцією міряються ваші фото-зразки (measure.py) і ставляться гліфи
(spacer.py), тож числа в config/spacing.yaml означають одне й те саме.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

DEFAULTS = {
    "threshold": 0.25,          # з якої альфи піксель — чорнило (для країв)
    "row_bin": 0.025,           # висота смуги профілю, кроки
    "tolerance": 0.06,          # допуск по висоті, кроки (косі штрихи)
    "profile_weight": 1.0,      # 1 — за профілем (оптично), 0 — між рамками чорнила
    "min_pixels": 2,            # менше пікселів у смузі — смуга порожня (шум)
    "box_classes": ["DECIMAL", "PUNCT"],   # для цих класів — між рамками чорнила (кома з хвостиком не підлазить під цифру)
    "attach_row_bin": 0.01,     # ⑥ приставлення (межі інтеграла, степені): точніша сітка висот, ніж для відступів
}


@dataclass
class InkProfile:
    """Краї чорнила символу. y0 — нижня межа першої смуги (кроки над базовою), bin — висота смуги.
    left/right — x країв (кроки від лівого краю рамки), NaN — у смузі чорнила немає."""
    y0: float
    bin: float
    left: np.ndarray
    right: np.ndarray
    width: float                # ширина рамки (кроки)

    @property
    def ink_left(self) -> float:
        v = self.left[np.isfinite(self.left)]
        return float(v.min()) if len(v) else 0.0

    @property
    def ink_right(self) -> float:
        v = self.right[np.isfinite(self.right)]
        return float(v.max()) if len(v) else self.width

    def to_json(self):
        enc = lambda a: [None if not np.isfinite(t) else round(float(t), 4) for t in a]
        return {"y0": self.y0, "bin": self.bin, "left": enc(self.left), "right": enc(self.right), "width": self.width}

    @classmethod
    def from_json(cls, d):
        dec = lambda a: np.array([np.nan if t is None else t for t in a], float)
        return cls(d["y0"], d["bin"], dec(d["left"]), dec(d["right"]), d["width"])


def profile_from_mask(m: np.ndarray, baseline_px: float, step_px: float, row_bin: float,
                      min_pixels: int = 2) -> InkProfile:
    """Маска чорнила (H×W bool) → профіль у кроках."""
    H, W = m.shape
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return InkProfile(0.0, row_bin, np.full(1, np.nan), np.full(1, np.nan), W / step_px)
    h = (baseline_px - (ys + 0.5)) / step_px            # висота пікселя над базовою, кроки
    y0 = np.floor(h.min() / row_bin) * row_bin
    b = ((h - y0) / row_bin).astype(int)
    n = int(b.max()) + 1
    left = np.full(n, np.inf)
    right = np.full(n, -np.inf)
    np.minimum.at(left, b, xs / step_px)
    np.maximum.at(right, b, (xs + 1) / step_px)
    cnt = np.bincount(b, minlength=n)
    empty = cnt < min_pixels
    left[empty] = np.nan
    right[empty] = np.nan
    return InkProfile(float(y0), row_bin, left, right, W / step_px)


def _world(p: InkProfile, scale: float, dy: float, grid0: float, gbin: float, n: int, side: str) -> np.ndarray:
    """Профіль символу (масштаб scale, зсув dy) на спільній сітці висот; x — у кроках сторінки."""
    out = np.full(n, np.inf if side == "left" else -np.inf)
    vals = p.left if side == "left" else p.right
    ok = np.isfinite(vals)
    if not ok.any():
        return out
    yc = dy + (p.y0 + (np.nonzero(ok)[0] + 0.5) * p.bin) * scale
    idx = np.clip(((yc - grid0) / gbin).astype(int), 0, n - 1)
    if side == "left":
        np.minimum.at(out, idx, vals[ok] * scale)
    else:
        np.maximum.at(out, idx, vals[ok] * scale)
    return out


def _spread(a: np.ndarray, k: int, side: str) -> np.ndarray:
    """Допуск по висоті: край «видно» в сусідніх ±k смугах."""
    if k <= 0:
        return a
    p = np.pad(a, k, constant_values=np.inf if side == "left" else -np.inf)
    st = np.stack([p[i:i + len(a)] for i in range(2 * k + 1)])
    return st.min(0) if side == "left" else st.max(0)


class InkGeometry:
    """Скільки треба відступити рамкою, щоб між ЧОРНИЛОМ вийшло задане значення."""

    def __init__(self, cfg: dict, sides: int = 2):
        """sides — до скількох профілів застосовувати допуск по висоті: 2 (④ відступи, як міряні фото —
        сусіди «бачать» один одного на 2 × tolerance), 1 (⑥ приставлення — рівно на tolerance)."""
        self.cfg = cfg
        self.sides = sides

    def touch(self, L: InkProfile | None, sL: float, dyL: float, R: InkProfile | None, sR: float, dyR: float,
              weight: float | None = None) -> float:
        """Відстань між чорнилом L і R, коли рамки стоять впритул (рамковий проміжок 0), кроки сторінки.
        Без профілю (немає гліфа) — рамка = чорнило."""
        if L is None or R is None:
            return 0.0
        box = (R.ink_left * sR) + (L.width - L.ink_right) * sL
        w = float(self.cfg["profile_weight"] if weight is None else weight)
        if w <= 0:
            return box
        gbin = self.cfg["row_bin"] * min(sL, sR)
        lo = min(dyL + L.y0 * sL, dyR + R.y0 * sR)
        hi = max(dyL + (L.y0 + len(L.left) * L.bin) * sL, dyR + (R.y0 + len(R.left) * R.bin) * sR)
        n = max(1, int(np.ceil((hi - lo) / gbin)) + 1)
        k = int(round(self.cfg["tolerance"] / gbin))
        lr = _spread(_world(L, sL, dyL, lo, gbin, n, "right"), k if self.sides == 2 else 0, "right")
        rl = _spread(_world(R, sR, dyR, lo, gbin, n, "left"), k, "left")
        both = np.isfinite(lr) & np.isfinite(rl)
        if not both.any():
            return box
        prof = float(np.min(rl[both] + (L.width * sL - lr[both])))
        return w * prof + (1 - w) * box

    @classmethod
    def for_attach(cls, cfg: dict) -> "InkGeometry":
        """Та сама міра для ⑥ приставлення меж/степенів: точніша сітка висот (attach_row_bin) і допуск по висоті
        лише з одного боку (рядки чорнила сусідів — не далі за tolerance один від одного)."""
        return cls(dict(cfg, row_bin=cfg["attach_row_bin"]), sides=1)

    def box_gap(self, ink_gap: float, L, sL, dyL, R, sR, dyR, weight: float | None = None,
                overlap: float | None = None) -> float:
        """Рамковий проміжок (те, що ставить верстка), за якого між чорнилом буде ink_gap.
        overlap — ⑥ степінь: чорнило R може зайти лівіше за найправіше чорнило L (по ВСІЙ висоті, а не лише в
        спільних смугах) щонайбільше на overlap кроків. Інакше висока дрібна деталь основи (крапка «i» у «sin»)
        була б єдиною «спільною смугою», і степінь ставав би над основою. None — без обмеження."""
        g = ink_gap - self.touch(L, sL, dyL, R, sR, dyR, weight)
        if overlap is None or L is None or R is None:
            return g
        return max(g, -overlap - (R.ink_left * sR + (L.width - L.ink_right) * sL))


def rescale(p: InkProfile, base_px: float, step_px: float, base2_px: float, step2_px: float) -> InkProfile:
    """Профіль, обчислений для (базова лінія, крок) → для інших (правки baseline/scale з overrides.yaml).
    Точний перерахунок: висота h = (baseline − y)/step, x = px/step."""
    k = step_px / step2_px
    y0 = (p.y0 * step_px + (base2_px - base_px)) / step2_px
    return InkProfile(y0, p.bin * k, p.left * k, p.right * k, p.width * k)


class GlyphInkProfiles:
    """Профілі чорнила всіх гліфів. Кеш glyphs/derived/<source>/ink_profiles.json — для СИРИХ гліфів (без правок),
    перераховується сам, якщо змінились параметри або набір гліфів. Ручні правки застосовуються під час читання:
    baseline/scale — точним перерахунком (rescale), bearing_l/bearing_r — зсувом країв. Тому правки в
    overrides.yaml і незбережені правки редактора не потребують перерахунку кешу."""

    def __init__(self, lib, cfg: dict):
        self.lib, self.cfg = lib, cfg
        self._p: dict[tuple, InkProfile] = {}
        base = lib.disk                                   # кеш — для гліфів з диска (ручна рамка — окремо, get)
        first = next(iter(base.values()))
        self.path = os.path.join(os.path.dirname(first.file), "ink_profiles.json")
        ids = sorted(f"{r.id}:{r.baseline_px:.3f}:{r.step_px:.3f}" for r in base.values())
        sig = {k: cfg[k] for k in ("threshold", "row_bin", "min_pixels")}
        sig["ids"] = hashlib.sha1("|".join(ids).encode()).hexdigest()    # набір сирих гліфів
        sig["version"] = 2
        self.sig = sig
        data = None
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("signature") != sig:
                data = None
        if data is None:
            data = {"signature": sig, "glyphs": {gid: self._compute(r).to_json() for gid, r in base.items()}}
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
        self._raw = data["glyphs"]

    def _compute(self, r) -> InkProfile:
        a = self.lib.alpha(r)
        return profile_from_mask(a > self.cfg["threshold"], r.baseline_px, r.step_px, self.cfg["row_bin"],
                                 self.cfg["min_pixels"])

    def _cut(self, b) -> InkProfile:
        key = ("cut", b.file, round(b.baseline_px, 4), round(b.step_px, 4))
        p = self._p.get(key)
        if p is None:
            p = self._p[key] = self._compute(b)
        return p

    def raw(self, gid: str) -> InkProfile:
        """Профіль сирого гліфа (як на диску), кроки сирого гліфа."""
        d = self._raw.get(gid)
        return InkProfile.from_json(d) if d else self._compute(self.lib.disk[gid])

    def fine(self, rec, row_bin: float) -> InkProfile:
        """Профіль справжнього чорнила (без bearings) на іншій сітці висот — прямо з альфи гліфа з правками
        baseline/scale (⑥ приставлення: точніше, ніж кешовані смуги row_bin). Кеш у пам'яті."""
        key = ("fine", rec.file, round(rec.baseline_px, 4), round(rec.step_px, 4), row_bin)
        p = self._p.get(key)
        if p is None:
            p = profile_from_mask(self.lib.alpha(rec) > self.cfg["threshold"], rec.baseline_px, rec.step_px, row_bin,
                                  self.cfg["min_pixels"])
            self._p[key] = p
        return p

    def get(self, rec, bearings: bool = True) -> InkProfile | None:
        """Профіль гліфа з правками. bearings=False — справжній край чорнила, без ручних bearing_l/bearing_r
        (⑥ приставлення меж інтеграла, степенів: там важить чорнило, а не місце біля символу в тексті)."""
        if rec is None:
            return None
        bl, br = (rec.bearing_l, rec.bearing_r) if bearings else (0.0, 0.0)
        key = (rec.id, rec.file, round(rec.baseline_px, 4), round(rec.step_px, 4), bl, br)
        p = self._p.get(key)
        if p is None:
            b = self.lib.base.get(rec.id)
            if b is not None and b.file != self.lib.disk[rec.id].file:   # ручна рамка/підсилення (cutout.py):
                p = self._cut(b)                                        #   інше зображення — свій профіль
            else:
                p = self.raw(rec.id) if b is not None else self._compute(rec)
            if b is not None and (abs(b.baseline_px - rec.baseline_px) > 1e-6 or abs(b.step_px - rec.step_px) > 1e-6):
                p = rescale(p, b.baseline_px, b.step_px, rec.baseline_px, rec.step_px)
            if bl or br:                                   # ручні поля: + — більше місця з цього боку
                p = InkProfile(p.y0, p.bin, p.left - bl, p.right + br, p.width)   # уявне чорнило ширше → більше місця
            if len(self._p) > 5000:
                self._p.clear()
            self._p[key] = p
        return p

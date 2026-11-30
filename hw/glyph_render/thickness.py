"""② Компенсація товщини штриха при масштабуванні гліфа (карта відстаней).

Гліф, зменшений у k разів (степінь, індекс, чисельник) або збільшений (розтягнутий «√», «∫», дужки),
стає тоншим/товщим разом із формою — а рука пише однією кулькою. Тут форма лишається масштабованою,
а товщина штриха повертається до звичайної (як у гліфа рядка тексту):

  товщина гліфа w (px кропу) — медіана 2·відстані до краю на осі штриха;
  після масштабу k на сторінці штрих мав би w·k (у px гліфа-рядка) — потрібно w, тож межу штриха
  зсуваємо на d = strength · w/2 · (1/k − 1) px кропу ДО масштабування:
    d > 0 (гліф зменшено) — штрих розширюється: пікселі зовні в межах d отримують альфу найближчого
                            пікселя штриха (текстура чорнила продовжується, а не заливається рівно);
    d < 0 (гліф збільшено) — штрих звужується: пікселі всередині ближче |d| до краю гаснуть.
  Межа штриха — на 0,5 px від центрів крайніх пікселів; новий край — плавний (піксель), далі його доводить
  до спільної ширини краю модуль роздільної здатності.
Сирі гліфи не змінюються; результат кешується в пам'яті за (файл, k).

Звуження (гліф збільшено) — mode:
  uniform      — з кожного місця штриха знімається однакова глибина |d| (від медіанної товщини): тонкі й бліді
                 місця (висхідний штрих «√» — швидкий рух ручки) зникають, лишаються окремі точки;
  proportional — кожне місце звужується пропорційно своїй ширині (як при масштабі 1/k), але не більше |d|;
                 вісь штриха лишається завжди; штрих — за нижчим порогом shrink_threshold (блідий штрих без дір).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

DEFAULTS = {
    "enabled": True,
    "strength": 1.0,           # 0 — без компенсації, 1 — повна (товщина як у гліфа рядка)
    "threshold": 0.35,         # з якої альфи піксель — штрих (для карти відстаней)
    "k_min": 0.3,              # масштаби поза [k_min, k_max] обрізаються (захист від крайнощів)
    "k_max": 3.0,
    "min_change_px": 0.15,     # зсув межі менший за це (px кропу) — не застосовувати
    "mode": "uniform",         # звуження збільшених: uniform — однакова глибина; proportional — за місцевою шириною
    "shrink_threshold": 0.15,  # proportional: з якої альфи піксель — штрих (нижче за threshold: блідий штрих цілий)
}


class ThicknessCompensator:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._w: dict[str, float] = {}
        self._cache: dict[tuple, tuple] = {}

    def stroke_width(self, key: str, a: np.ndarray) -> float:
        """Типова товщина штриха гліфа, px кропу: 2 × медіана відстані до краю на осі (локальні максимуми)."""
        w = self._w.get(key)
        if w is None:
            m = (a > self.cfg["threshold"]).astype(np.uint8)
            if not m.any():
                w = 0.0
            else:
                dist = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                             cv2.DIST_L2, 5)[1:-1, 1:-1]
                ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist > 0.5)
                v = dist[ridge]
                w = float(2 * np.median(v)) if len(v) else float(2 * dist.max())
            self._w[key] = w
        return w

    def offset_px(self, key: str, a: np.ndarray, k: float) -> float:
        c = self.cfg
        if not c["enabled"] or c["strength"] <= 0:
            return 0.0
        k = float(np.clip(k, c["k_min"], c["k_max"]))
        d = c["strength"] * self.stroke_width(key, a) / 2.0 * (1.0 / k - 1.0)
        return 0.0 if abs(d) < c["min_change_px"] else d

    @staticmethod
    def offset(a: np.ndarray, d: float, thr: float, k: float | None = None,
               shrink_thr: float | None = None) -> tuple[np.ndarray, int]:
        """Зсунути межу штриха на d px (+ — ширше, − — вужче). → (альфа, поле pad px з кожного боку).
        k і shrink_thr — режим proportional для звуження (див. опис модуля); None — uniform."""
        if d == 0:
            return a, 0
        pad = int(math.ceil(max(d, 0))) + 2
        ap = cv2.copyMakeBorder(a.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
        m = ap > thr
        if d > 0:
            # зовні: альфа найближчого пікселя штриха × плавний край на відстані d
            inv = (~m).astype(np.uint8)
            dist, lab = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            vals = np.concatenate([[0.0], ap[m]]).astype(np.float32)          # мітки — у порядку рядків
            near = vals[lab]
            # межа штриха — на 0,5 px від центрів крайніх пікселів; нова межа — ще на d далі
            ramp = np.clip(d + 1.0 - dist, 0.0, 1.0)
            grown = np.where(m, ap, near * ramp)
            return np.maximum(ap, grown).astype(np.float32), pad
        dd = -d
        dist_in = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        if k is not None and shrink_thr is not None:
            return ThicknessCompensator._shrink_proportional(ap, m, dist_in, dd, shrink_thr).astype(np.float32), pad
        fac = np.clip(dist_in - dd, 0.0, 1.0)
        return (ap * fac).astype(np.float32), pad

    @staticmethod
    def _ridge_half(m: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(вісь штриха, місцева півширина кожного пікселя штриха) — відстань до краю на НАЙБЛИЖЧІЙ точці осі
        (не найбільша поруч: товстий сусід, напр. гачок «√», не робить тонкий штрих «товстим»)."""
        ridge = m & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist > 0)
        if not ridge.any():
            return ridge, np.zeros_like(dist)
        _, lab = cv2.distanceTransformWithLabels((~ridge).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        vals = np.concatenate([[0.0], dist[ridge]]).astype(np.float32)          # мітки — у порядку рядків
        return ridge, np.where(m, vals[lab], 0.0)

    @staticmethod
    def _shrink_proportional(ap, m, dist, dd: float, shrink_thr: float) -> np.ndarray:
        """Звужена альфа: uniform + повернене чорнило тонких місць (та сама ЧАСТКА місцевої ширини скрізь). Штрих — за нижчим порогом shrink_thr (блідий штрих
        цілий); частка підібрана так, щоб типовий штрих став таким самим, як у uniform (межа 0,35 — на dd усередину):
        знімається dd + ширина м'якого краю (між порогами), поділені на типову півширину за нижчим порогом.
        Вісь штриха (скелет) не гасне: на ній — найсильніше чорнило з сусідніх пікселів (те, що вже було поруч),
        тож штрих лишається суцільним і там, де вузький місток між темними ділянками щойно звузився."""
        ridge35, _ = ThicknessCompensator._ridge_half(m, dist)
        m15 = ap > shrink_thr
        dist15 = cv2.distanceTransform(m15.astype(np.uint8), cv2.DIST_L2, 5)
        _, half15 = ThicknessCompensator._ridge_half(m15, dist15)
        if not ridge35.any():
            return ap * np.clip(dist - dd, 0.0, 1.0)
        band = float(np.median(dist15[ridge35] - dist[ridge35]))               # м'який край між порогами, px
        frac = float(np.clip((dd + band) / max(float(np.median(dist15[ridge35])), 1e-6), 0.0, 0.9))
        out = ap * np.clip(dist15 - frac * half15, 0.0, 1.0)
        out = np.maximum(out, ap * np.clip(dist - dd, 0.0, 1.0))  # не тонше за uniform: товсті штрихи — як були
        axis = cv2.ximgproc.thinning(m15.astype(np.uint8) * 255) > 0          # суцільний скелет штриха
        near = cv2.dilate(ap, np.ones((3, 3), np.uint8))                        # найсильніше чорнило поруч
        return np.where(axis, np.maximum(out, near), out)                      # вісь штриха не гасне ніколи

    def apply(self, key: str, a: np.ndarray, k: float) -> tuple[np.ndarray, int]:
        """Альфа гліфа для масштабу k відносно гліфа рядка (з компенсованою товщиною) і поле pad."""
        d = self.offset_px(key, a, k)
        if d == 0:
            return a, 0
        ck = (key, round(d, 2))
        hit = self._cache.get(ck)
        if hit is None:
            prop = self.cfg.get("mode", "uniform") == "proportional" and d < 0
            if self.cfg.get("mode", "uniform") not in ("uniform", "proportional"):
                raise ValueError(f"glyph_render.thickness.mode={self.cfg['mode']!r} (є: uniform, proportional)")
            kk = float(np.clip(k, self.cfg["k_min"], self.cfg["k_max"]))
            hit = self.offset(a, round(d, 2), self.cfg["threshold"], kk if prop else None,
                              self.cfg["shrink_threshold"] if prop else None)
            if len(self._cache) > 3000:
                self._cache.clear()
            self._cache[ck] = hit
        return hit

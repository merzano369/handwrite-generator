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
    def offset(a: np.ndarray, d: float, thr: float) -> tuple[np.ndarray, int]:
        """Зсунути межу штриха на d px (+ — ширше, − — вужче). → (альфа, поле pad px з кожного боку)."""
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
        fac = np.clip(dist_in - dd, 0.0, 1.0)
        return (ap * fac).astype(np.float32), pad

    def apply(self, key: str, a: np.ndarray, k: float) -> tuple[np.ndarray, int]:
        """Альфа гліфа для масштабу k відносно гліфа рядка (з компенсованою товщиною) і поле pad."""
        d = self.offset_px(key, a, k)
        if d == 0:
            return a, 0
        ck = (key, round(d, 2))
        hit = self._cache.get(ck)
        if hit is None:
            hit = self.offset(a, round(d, 2), self.cfg["threshold"])
            if len(self._cache) > 3000:
                self._cache.clear()
            self._cache[ck] = hit
        return hit

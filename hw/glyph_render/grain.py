"""② Дрібне зерно збільшених і розтягнутих гліфів: зерно — ПІСЛЯ масштабу, у пікселях сторінки.

Зерно чорнила — частина скану гліфа. Коли гліф збільшується (√ під дріб, ∫, дужки, риска підстановки, ∑) або
розтягується по прямих ділянках, зерно збільшується разом із ним: дрібні крапинки стають плямами й смугами.
Тут для таких гліфів:
  1) до масштабу — штрих згладжується всередині (нормоване гаусове середнє лише по пікселях штриха, σ — px скану):
     форма і повільна зміна щільності лишаються, а зерно скану прибирається; рваний край скану трохи
     згладжується (edge_sigma), бо після збільшення він теж стає крупним;
  2) після масштабу (на сторінці), до кривої щільності — накладається нове дрібне зерно: шум із розміром плями size_px (px сторінки)
     і відносним розкидом strength (виміряно на звичайних літерах на сторінці: ≈ 0,10). Множення — чорнило лише
     темнішає/світлішає там, де воно вже є; межі штриха не рухаються.
Збільшення e = масштаб відносно гліфа рядка × розтягнення віртуального гліфа (висота / висота джерела).
Перехід плавний: e ≤ enlarge_from — гліф як є (звичайні літери, індекси, дроби не змінюються), e ≥ enlarge_full —
повністю; між ними — частка w. Зерно детерміноване: залежить від гліфа й місця на сторінці.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULTS = {
    "enabled": True,
    "enlarge_from": 1.1,      # збільшення (× гліф рядка), до якого гліф лишається як є
    "enlarge_full": 1.4,      # з якого — повністю згладжений штрих + нове зерно
    "smooth_sigma": 2.0,      # згладжування штриха до масштабу (σ, px скану)
    "edge_sigma": 0.8,        # згладжування рваного краю до масштабу (σ, px скану); 0 — край як є
    "threshold": 0.35,        # з якої альфи піксель — штрих
    "strength": 0.10,         # відносний розкид щільності нового зерна (звичайні літери на сторінці ≈ 0,10)
    "size_px": 1.0,           # розмір плями зерна (σ шуму, px сторінки); більше — крупніше зерно
    "edge_fade": 0.6,         # на краю штриха (альфа нижче за це) зерно слабшає пропорційно — без білих крапок
}


@dataclass(frozen=True)
class Texture:
    """Своя текстура елемента (⑥ дах кореня, знак «√»), поверх автоматики FineGrain:
    smooth — частка згладжування зерна скану до масштабу (0 — як є, 1 — повністю); None — за збільшенням (авто);
    noise  — множник сили нового дрібного зерна (1 — як у збільшених гліфів)."""
    smooth: float | None = None
    noise: float = 1.0

    @classmethod
    def from_cfg(cls, cfg: dict | None, where: str = "texture") -> "Texture | None":
        if not cfg:
            return None
        sm, nz = cfg.get("smooth"), float(cfg.get("noise", 1.0))
        if sm is not None and not 0.0 <= float(sm) <= 1.0:
            raise ValueError(f"{where}.smooth — від 0 до 1 (або null — авто)")
        if nz < 0:
            raise ValueError(f"{where}.noise — не менше 0")
        t = cls(None if sm is None else round(float(sm), 1), nz)
        return None if t == cls() else t


class FineGrain:
    def __init__(self, cfg: dict):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        if self.cfg["enlarge_full"] <= self.cfg["enlarge_from"]:
            raise ValueError("glyph_render.grain: enlarge_full має бути більшим за enlarge_from")
        self._cache: dict[tuple, np.ndarray] = {}

    # -------------------------------------------------------------- скільки ----
    @staticmethod
    def stretch_of(rec, lib) -> float:
        """Розтягнення віртуального гліфа: більше з розтягнення по висоті й найбільшого місцевого розтягнення
        рядків (прямі ділянки тягнуться сильніше за гліф загалом). 1 — звичайний гліф."""
        o = getattr(rec, "origin", None)
        if not o or o == rec.id or o not in lib.base:
            return 1.0
        return max(1.0, rec.h_px / max(lib.base[o].h_px, 1), float(getattr(rec, "stretch_peak", 1.0)))

    def weight(self, enlarge: float) -> float:
        """Частка обробки 0..1 за збільшенням (округлено до 0,1 — для кешу)."""
        c = self.cfg
        if not c["enabled"]:
            return 0.0
        w = (enlarge - c["enlarge_from"]) / (c["enlarge_full"] - c["enlarge_from"])
        return round(float(np.clip(w, 0.0, 1.0)), 1)

    # ------------------------------------------------------- до масштабу ----
    def base(self, a: np.ndarray, edge: bool = True) -> np.ndarray:
        """Штрих без зерна скану: усередині — середнє лише по пікселях штриха; м'який край — легко згладжений
        (edge=False — край як є: гліф уже згладжений раніше, напр. розтягнутий stretch.py)."""
        m = a >= self.cfg["threshold"]
        mf = m.astype(np.float32)
        sg = float(self.cfg["smooth_sigma"])
        local = cv2.GaussianBlur(a * mf, (0, 0), sg) / np.maximum(cv2.GaussianBlur(mf, (0, 0), sg), 1e-6)
        es = float(self.cfg["edge_sigma"])
        edge = cv2.GaussianBlur(a, (0, 0), es) if es > 0 and edge else a
        return np.where(m, local, edge).astype(np.float32)

    def smooth(self, key: str, a: np.ndarray, w: float, edge: bool = True) -> np.ndarray:
        """Альфа для масштабування: a + w·(base − a). Кеш за (ключ, w, edge)."""
        if w <= 0:
            return a
        ck = (key, w, a.shape, edge)
        r = self._cache.get(ck)
        if r is None:
            r = (a + w * (self.base(a.astype(np.float32), edge) - a)).astype(np.float32)
            if len(self._cache) > 2000:
                self._cache.clear()
            self._cache[ck] = r
        return r

    # ---------------------------------------------------- після масштабу ----
    def noise(self, shape, seed: int) -> np.ndarray:
        """Шум розміру shape: середнє 0, розкид 1, пляма ≈ size_px."""
        rng = np.random.default_rng(seed)
        n = rng.standard_normal(shape).astype(np.float32)
        sg = float(self.cfg["size_px"])
        if sg > 0:
            n = cv2.GaussianBlur(n, (0, 0), sg)
        sd = float(n.std())
        return n / sd if sd > 1e-6 else n

    def overlay(self, patch: np.ndarray, w: float, seed: int, noise: float = 1.0) -> np.ndarray:
        """Нове зерно на альфі сторінки (множенням: нуль лишається нулем). noise — множник сили (Texture)."""
        s = self.cfg["strength"] * w * noise
        if s <= 0 or patch.size == 0:
            return patch
        edge = np.clip(patch / max(self.cfg["edge_fade"], 1e-6), 0.0, 1.0)      # м'який край — слабше (без «солі»)
        return np.clip(patch * (1.0 + s * edge * self.noise(patch.shape, seed)), 0.0, 1.0)

    @staticmethod
    def seed(rec_id: str, M: np.ndarray) -> int:
        h = hashlib.sha256(f"{rec_id}|{M[0, 2]:.1f}|{M[1, 2]:.1f}".encode()).digest()
        return int.from_bytes(h[:4], "little")

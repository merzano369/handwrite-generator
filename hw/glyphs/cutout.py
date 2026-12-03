"""Ручне обрізання гліфа з сирої клітинки: рамка (crop), підсилення чорнила (gain, boosts).

Навіщо: автоматика (derive.py) будує рамку лише за помітним чорнилом, тож бліді дрібні частини — крапка «і», «ї»,
нижня точка «:» — лишаються за рамкою або стираються як шум. Ручна правка варіанта в glyphs/overrides.yaml:

  crop:   [x0, y0, x1, y1]          рамка в px СИРОЇ клітинки (glyphs/<source>/<id>.png); без поля — авто-рамка
  gain:   2.0                       підсилення чорнила всього гліфа (1 — як є)
  boosts: [[x0, y0, x1, y1, 3.0]]   підсилення в прямокутниках (px сирої клітинки); множиться на gain

Альфа рахується тим самим способом, що й у derive.py (синява / синява ядра набору, поріг шуму — з параметрів
index.json), лише з підсиленням ДО порогу шуму: блідий штрих, який автоматика стерла б, лишається.
Без правок — рівно той самий гліф, що на диску. Файли на диску не змінюються.

Координати: усе в гліфі (базова лінія, точки з'єднань) рахується від лівого верхнього кута його рамки. Нова рамка
зсуває початок координат на (auto_x0 − x0, auto_y0 − y0) — точки з'єднань автоматики зсуваються на стільки ж,
тобто лишаються на тому самому місці штриха (shift_anchor). Ручні точки в overrides.yaml — у координатах тієї
рамки, з якою вони записані (редактор зсуває їх під час збереження нової рамки).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace

import numpy as np
from PIL import Image

from ..core import config as C
from .derive import blueness

FIELDS = ("crop", "gain", "boosts")


def shift_anchor(a, dx: float, dy: float):
    """Точка (Anchor) у координатах іншої рамки: той самий піксель штриха."""
    return None if a is None else replace(a, x=a.x + dx, y=a.y + dy)


class ManualCut:
    """Шар «зображення» гліфа між диском і ручними правками метрик/точок (GlyphLibrary.apply)."""

    def __init__(self, raw_dir: str, core: float, params: dict):
        self.raw_dir = raw_dir
        self.core = float(core)
        self.paper_pct = float(params["paper_percentile"])
        self.noise_floor = float(params["noise_floor"])
        self._alpha: dict[str, np.ndarray] = {}
        self._blue: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------- перевірка ----
    @staticmethod
    def wanted(ov: dict | None) -> bool:
        return bool(ov) and any(f in ov for f in FIELDS)

    @staticmethod
    def _box(v, W: int, H: int, who: str, what: str) -> tuple[int, int, int, int]:
        try:
            x0, y0, x1, y1 = (int(round(float(t))) for t in v)
        except (TypeError, ValueError):
            raise C.ConfigError(f"overrides.yaml: {who}: {what} — [x0, y0, x1, y1], а не {v!r}") from None
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            raise C.ConfigError(f"overrides.yaml: {who}: {what} {[x0, y0, x1, y1]} — поза клітинкою {W}×{H} "
                                f"або порожня (потрібно 0 ≤ x0 < x1 ≤ {W}, 0 ≤ y0 < y1 ≤ {H})")
        return x0, y0, x1, y1

    def parse(self, rec, ov: dict) -> tuple[tuple, float, tuple]:
        """(рамка, gain, ((x0, y0, x1, y1, g), …)) з перевіркою; ConfigError — щось не так."""
        W, H = rec.cell_w, rec.cell_h
        crop = self._box(ov["crop"], W, H, rec.id, "crop") if ov.get("crop") is not None else tuple(rec.cell_crop)
        try:
            gain = float(ov.get("gain", 1.0))
        except (TypeError, ValueError):
            raise C.ConfigError(f"overrides.yaml: {rec.id}: gain — число, а не {ov.get('gain')!r}") from None
        if gain <= 0:
            raise C.ConfigError(f"overrides.yaml: {rec.id}: gain має бути > 0")
        boosts = []
        for b in ov.get("boosts") or []:
            if not isinstance(b, (list, tuple)) or len(b) != 5:
                raise C.ConfigError(f"overrides.yaml: {rec.id}: boosts — список [x0, y0, x1, y1, підсилення], а не {b!r}")
            box = self._box(b[:4], W, H, rec.id, "boosts")
            g = float(b[4])
            if g <= 0:
                raise C.ConfigError(f"overrides.yaml: {rec.id}: підсилення в boosts має бути > 0")
            boosts.append((*box, g))
        return crop, gain, tuple(boosts)

    # ---------------------------------------------------------------- альфа ----
    def blue(self, rec) -> np.ndarray:
        """Синява сирої клітинки / синява ядра (без порогу шуму)."""
        b = self._blue.get(rec.id)
        if b is None:
            rgb = np.asarray(Image.open(os.path.join(self.raw_dir, rec.id + ".png")).convert("RGB"))
            b = blueness(rgb, self.paper_pct) / self.core
            self._blue[rec.id] = b
        return b

    def cell_alpha(self, rec, gain: float = 1.0, boosts: tuple = ()) -> np.ndarray:
        """Альфа всієї клітинки з підсиленням (як derive.py; підсилення — до порогу шуму)."""
        k = np.full(self.blue(rec).shape, gain, np.float32)
        for x0, y0, x1, y1, g in boosts:
            k[y0:y1, x0:x1] *= g
        a = np.clip(self.blue(rec) * k, 0.0, 1.0)
        a[a < self.noise_floor] = 0.0
        return np.round(a * 255) / 255.0                  # як PNG на диску (derive.py пише uint8)

    def apply(self, rec, ov: dict | None):
        """Гліф з диска → гліф з ручною рамкою/підсиленням (той самий rec, якщо правок немає)."""
        if not self.wanted(ov):
            return rec
        if rec.cell_crop is None:
            raise C.ConfigError(f"overrides.yaml: {rec.id}: обрізання лише для гліфів з клітинки шаблону")
        crop, gain, boosts = self.parse(rec, ov)
        tag = hashlib.sha1(json.dumps([crop, gain, boosts]).encode()).hexdigest()[:10]
        key = f"{rec.file}#cut{tag}"
        x0, y0, x1, y1 = crop
        if key not in self._alpha:
            self._alpha[key] = np.ascontiguousarray(self.cell_alpha(rec, gain, boosts)[y0:y1, x0:x1], np.float32)
        ax0, ay0 = rec.cell_crop[0], rec.cell_crop[1]
        dx, dy = ax0 - x0, ay0 - y0                        # координати гліфа з диска → нової рамки
        w, h = x1 - x0, y1 - y0
        base = rec.baseline_px + dy
        st = rec.step_px
        return replace(rec, file=key, w_px=w, h_px=h, baseline_px=base, width=w / st, ascent=base / st,
                       descent=(h - base) / st, cell_crop=crop,
                       entry=shift_anchor(rec.entry, dx, dy), exit=shift_anchor(rec.exit, dx, dy),
                       entry_top=shift_anchor(rec.entry_top, dx, dy))

    def alpha(self, key: str) -> np.ndarray | None:
        return self._alpha.get(key)

    @staticmethod
    def offset(disk_rec, rec) -> tuple[float, float]:
        """Зсув координат: точка гліфа з диска (x, y) → (x + dx, y + dy) у гліфі rec."""
        if rec.cell_crop is None or disk_rec.cell_crop is None:
            return 0.0, 0.0
        return float(disk_rec.cell_crop[0] - rec.cell_crop[0]), float(disk_rec.cell_crop[1] - rec.cell_crop[1])

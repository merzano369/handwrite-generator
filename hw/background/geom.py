"""Геометрія фону: лінії розлиновки як поліноми + робоча зона.

Читає inputs/backgrounds/<name>.json (формат аналізатора фонів):
  y(x)    = polyval(coef, xn),       xn = (x − W/2)/W
  step(x) = polyval(step_coef, xn)   — локальний крок ліній (перспектива)
  write_segments — де можна писати на лінії (оминаючи дірки), margin_segments — на полі.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from PIL import Image, ImageOps


class PageGeom:
    def __init__(self, json_path: str):
        with open(json_path, encoding="utf-8") as fh:
            info = json.load(fh)
        self.info = info
        self.image_path = os.path.join(os.path.dirname(json_path), info["file"])
        self.W, self.H = info["size"]
        self.lines = info["lines"]
        self.n = len(self.lines)

    def _xn(self, x):
        return (np.asarray(x, float) - self.W / 2) / self.W

    def y(self, i: int, x) -> float:
        return float(np.polyval(self.lines[i]["coef"], self._xn(x)))

    def step(self, i: int, x) -> float:
        return float(np.polyval(self.lines[i]["step_coef"], self._xn(x)))

    def angle(self, i: int, x) -> float:
        d = np.polyval(np.polyder(self.lines[i]["coef"]), self._xn(x)) / self.W
        return math.atan(float(d))

    def segments(self, i: int) -> list[tuple[float, float]]:
        return [tuple(s) for s in self.lines[i]["write_segments"]]

    def margin_segments(self, i: int) -> list[tuple[float, float]]:
        return [tuple(s) for s in self.lines[i].get("margin_segments", [])]

    def image(self) -> np.ndarray:
        return np.asarray(ImageOps.exif_transpose(Image.open(self.image_path)).convert("RGB"))


class FlatGeom:
    """Рівні горизонтальні лінії з постійним кроком на білому тлі — для тестів і прев'ю."""

    def __init__(self, W: int, H: int, step: float, top: float, n: int, x0: float = 0.0, x1: float | None = None):
        self.W, self.H, self._step, self.top, self.n = W, H, float(step), float(top), n
        self.x0, self.x1 = x0, (W if x1 is None else x1)

    def y(self, i, x):
        return self.top + i * self._step

    def step(self, i, x):
        return self._step

    def angle(self, i, x):
        return 0.0

    def segments(self, i):
        return [(self.x0, self.x1)]

    def margin_segments(self, i):
        return []

    def image(self):
        return np.full((self.H, self.W, 3), 255, np.uint8)

"""Хвиля руки: плавне відхилення лінії — сума двох синусоїд з випадковою довжиною й фазою.

Один генератор на всі лінії рукою: риска дробу, таблиці, рамки (typeset/handline.py) і розтягнуті високі символи
(glyphs/stretch.py — дужки, «{», ∫). Довжини — в тих самих одиницях, що й u (px), амплітуда — множник.
"""
from __future__ import annotations

import math
import random

import numpy as np


class HandWave:
    """wave(u) ∈ ≈[−1, 1]: дві синусоїди з довжиною wave_len × step (випадково в межах) і випадковою фазою,
    кожна з вагою √½ (розкид суми ≈ як в однієї синусоїди)."""

    def __init__(self, wave_len, step: float, rng: random.Random):
        self.lengths = [rng.uniform(*wave_len) * step for _ in range(2)]
        self.phases = [rng.uniform(0, 2 * math.pi) for _ in range(2)]

    def __call__(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, float)
        return sum(math.sqrt(0.5) * np.sin(2 * math.pi * u / w + p) for w, p in zip(self.lengths, self.phases))

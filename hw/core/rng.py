"""Окремий генератор випадковості на кожне призначення.

stream("variants") і stream("spacing") незалежні: зміна одного модуля не змінює вибір в іншому.
"""
from __future__ import annotations

import hashlib
import random


class Rng:
    def __init__(self, seed: int):
        self.seed = int(seed)

    def stream(self, *key) -> random.Random:
        h = hashlib.sha256(repr((self.seed,) + key).encode("utf-8")).digest()
        return random.Random(int.from_bytes(h[:8], "little"))

"""④ Розпізнавання символів на фото-зразках порівнянням з ВАШИМИ гліфами (той самий почерк).

Потрібне лише вимірам відступів: щоб знати, між якими класами (цифра|=, (|X …) виміряно проміжок.
Ознаки символу: форма (чорнило в рамці, зведене до N×N і розмите) + розмір і положення відносно
базової лінії (у кроках лінії). Найближчий гліф бібліотеки → його ключ → клас (classes.py).
Широкі шматки (злиті прописні слова, дроби) не розпізнаються: клас CHUNK.
"""
from __future__ import annotations

import cv2
import numpy as np

CHUNK = "CHUNK"

DEFAULTS = {
    "size": 20,               # форма зводиться до size×size
    "blur": 1.5,              # розмиття форми (стійкість до товщини)
    "geom_weight": 1.0,       # вага розміру/положення відносно форми
    "k": 5,                   # голосування за КЛАСОМ серед k найближчих гліфів (на бібліотеці: клас вірно ≈ 86 %)
    "chunk_width": 0.75,      # ширший за це (кроки) — шматок (слово/дріб), не символ
    "max_dist": 0.9,          # далі за це від найближчого гліфа — не розпізнано (SYMBOL?)
    # формули: окремі кириличні літери в них рідкісні (прописні слова — шматки), тож їх у порівнянні немає
    "keys": "0123456789=+−·<>≈≤()[]|,;:.!?axnpqtXMDPNσφδαβλπ∞√",
}


def _shape(m: np.ndarray, size: int, blur: float) -> np.ndarray:
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros(size * size, np.float32)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = sub.shape
    s = max(h, w)
    pad = np.zeros((s, s), np.float32)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = sub
    v = cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)
    if blur > 0:
        v = cv2.GaussianBlur(v, (0, 0), blur)
    v = v.ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _geom(m: np.ndarray, baseline_px: float, step_px: float) -> np.ndarray:
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros(4, np.float32)
    top = (baseline_px - ys.min()) / step_px
    bot = (baseline_px - ys.max()) / step_px
    return np.array([top, bot, (xs.max() - xs.min() + 1) / step_px, top - bot], np.float32)


class SymbolMatcher:
    def __init__(self, lib, classifier, cfg: dict | None = None, threshold: float = 0.25):
        self.cfg = cfg or DEFAULTS
        self.cls = classifier
        S, G, K = [], [], []
        for k in self.cfg["keys"]:
            for r in lib.variants(k):
                if r.key != k:                  # омогліф — пропустити (рахується під своїм ключем)
                    continue
                m = lib.alpha(r) > threshold
                S.append(_shape(m, self.cfg["size"], self.cfg["blur"]))
                G.append(_geom(m, r.baseline_px, r.step_px))
                K.append(k)
        self.S, self.G, self.K = np.array(S), np.array(G), K

    def match(self, m: np.ndarray, baseline_px: float, step_px: float) -> tuple[str, str, float]:
        """→ (ключ, клас, відстань). Широкий шматок → (?, CHUNK, 0)."""
        g = _geom(m, baseline_px, step_px)
        if g[2] > self.cfg["chunk_width"]:
            return "?", CHUNK, 0.0
        s = _shape(m, self.cfg["size"], self.cfg["blur"])
        d = np.linalg.norm(self.S - s, axis=1) + self.cfg["geom_weight"] * np.abs(self.G - g).sum(1) / 4
        order = np.argsort(d)[:self.cfg["k"]]
        if d[order[0]] > self.cfg["max_dist"]:
            return "?", "SYMBOL?", float(d[order[0]])
        votes: dict[str, float] = {}
        for j in order:
            c = self.cls.base(self.K[j])
            votes[c] = votes.get(c, 0.0) + 1.0 / (1.0 + d[j])
        best = max(votes, key=votes.get)
        key = next(self.K[j] for j in order if self.cls.base(self.K[j]) == best)
        return key, best, float(d[order[0]])

"""② Відображення гліфа, режим raw: гліф точно як написаний.

Дозволено лише: масштаб (крок гліфа → локальний крок сторінки), поворот за нахилом лінії,
ресемплінг і крива щільності. Форма штриха (де є чорнило, а де ні) — без змін.

Крива щільності a' = 1 − (1 − a)^γ робить штрих темнішим: бліді ділянки темніють сильно,
ядро майже не змінюється, а нуль лишається нулем, тож межі штриха ті самі.
γ = 1 — без змін. Застосовується після ресемплінгу (компенсує розмиття краю при збільшенні).
γ береться з glyphs/overrides.yaml (density_gamma для символу чи варіанта), інакше з конфігу.

Однакова роздільність (resolution): гліфи масштабуються по-різному (текст ×1,35, індекси ×0,9 відносно
скану). Скан має власну м'якість краю штриха (оптика сканера), і після масштабу вона множиться на s:
великі гліфи виходять розмитими/«піксельними» (край ≈ 4,5 px сторінки), дрібні — чіткішими (≈ 3 px).
Вирівнювання: усі гліфи отримують ОДНАКОВУ ширину краю edge_px у пікселях сторінки.
Фільтр застосовується до альфи в просторі скану: сила t > 0 — гаусове згладжування σ = t px скану,
t < 0 — підсилення різкості (unsharp, кількість −t). Ширина краю на сторінці ≈ s · E(t), де E(t) —
таблиця, один раз виміряна на гліфах набору (calibrate). Для кожного гліфа t підбирається з таблиці.
Межа штриха (ізолінія 0,5) практично не зсувається.
Згладжування (t > 0) обмежене resolution.blur_max (за замовчуванням 0): тонкий штрих зменшеного гліфа
(межі ∫, індекси, ∫, риска підстановки) від гауса блідне всередині й виглядає розмитим, «акварельним» —
тому зменшені гліфи лишаються зі своїм (різкішим) краєм, а різкість лише підсилюється у збільшених.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..glyphs.library import GlyphLibrary, GlyphRec
from .grain import DEFAULTS as GRAIN_DEFAULTS, FineGrain
from .thickness import DEFAULTS as THICKNESS_DEFAULTS, ThicknessCompensator

DEFAULTS = {
    "mode": "raw",              # етап 1: лише raw
    "interpolation": "cubic",   # linear | cubic | lanczos — ресемплінг при масштабуванні
    "density_gamma": 1.0,       # крива щільності: 1 — як є; 1,5–2,5 — темніше (форма не змінюється)
    "resolution": {
        "enabled": False,       # однакова видима роздільність усіх гліфів (великих і дрібних)
        "edge_px": 3.5,         # однакова ширина краю штриха, px сторінки (менше — різкіше, більше — м'якше)
        "sharpen_sigma": 1.2,   # радіус підсилення різкості, px скану
        "sharpen_max": 1.5,     # найбільша сила підсилення різкості (більше — помітніше зерно скану)
        "blur_max": 0.0,        # найбільше згладжування (σ, px скану) зменшених гліфів; 0 — не розмивати ніколи
    },
    "thickness": THICKNESS_DEFAULTS,   # компенсація товщини штриха зменшених/збільшених гліфів (thickness.py)
    "grain": GRAIN_DEFAULTS,           # дрібне зерно збільшених/розтягнутих гліфів — після масштабу (grain.py)
}

CALIB_KEYS = "абвгдежзиклмнопрстуфхцчшщ0123456789"

_INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def glyph_matrix(rec: GlyphRec, X: float, Y: float, scale: float, angle: float) -> np.ndarray:
    """Афінна матриця 2×3: px гліфа → px сторінки. Точка (0, baseline_px) гліфа → (X, Y).
    scale — px сторінки на px гліфа; angle — нахил лінії (рад, y вниз)."""
    c, s = math.cos(angle), math.sin(angle)
    M = np.array([[c * scale, -s * scale], [s * scale, c * scale]])
    off = np.array([X, Y]) - M @ np.array([0.0, rec.baseline_px])
    return np.hstack([M, off[:, None]])


def density_curve(a: np.ndarray, gamma: float) -> np.ndarray:
    if gamma == 1.0:
        return a
    return 1.0 - np.power(1.0 - np.clip(a, 0.0, 1.0), gamma)


def edge_width(a: np.ndarray) -> float:
    """Середня ширина переходу краю штриха: пікселі 0,1 < a < 0,9 на одиницю довжини контуру a = 0,5."""
    m = (a > 0.5).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cs)
    return float(((a > 0.1) & (a < 0.9)).sum() / max(per, 1.0))


def apply_filter(a: np.ndarray, t: float, sharpen_sigma: float) -> np.ndarray:
    """t > 0 — згладжування σ = t; t < 0 — підсилення різкості з кількістю −t; 0 — без змін."""
    if abs(t) < 1e-3:
        return a
    if t > 0:
        return cv2.GaussianBlur(a, (0, 0), t)
    return np.clip(a + (-t) * (a - cv2.GaussianBlur(a, (0, 0), sharpen_sigma)), 0.0, 1.0)


def pad_for(t: float, sharpen_sigma: float) -> int:
    return int(math.ceil(3 * (t if t > 0 else sharpen_sigma))) + 1


CALIB_SCALES = [0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5, 1.7, 2.0]


def _calib_render(a: np.ndarray, t: float, s: float, sharpen_sigma: float, interp: int) -> np.ndarray:
    p = pad_for(t, sharpen_sigma)
    ap = apply_filter(cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_CONSTANT, value=0.0), t, sharpen_sigma)
    M = np.array([[s, 0, 3.0], [0, s, 3.0]], np.float32)
    size = (int(ap.shape[1] * s) + 6, int(ap.shape[0] * s) + 6)
    return np.clip(cv2.warpAffine(ap, M, size, flags=interp, borderValue=0.0), 0.0, 1.0)


def calib_grid(sharpen_max: float):
    return [round(float(x), 3) for x in np.linspace(-sharpen_max, 0, 7)] + [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def edge_table(alphas: list, ts, scales, sharpen_sigma: float, interp: int) -> np.ndarray:
    """E[s][t] — ширина краю в px СТОРІНКИ після фільтра t і масштабу s (медіана по alphas).
    Вимірюється тим самим ресемплінгом, що й рендер."""
    E = np.zeros((len(scales), len(ts)))
    for i, sc in enumerate(scales):
        for j, t in enumerate(ts):
            E[i, j] = np.median([edge_width(_calib_render(a, t, sc, sharpen_sigma, interp)) for a in alphas])
        E[i] = np.maximum.accumulate(E[i])         # монотонність по t (захист від шуму вимірювання)
    return E


def measurable(a: np.ndarray, min_perimeter: float = 60.0) -> bool:
    """Чи досить у гліфа контуру, щоб виміряти край окремо (крапка, кома — ні)."""
    cs, _ = cv2.findContours((a > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return sum(cv2.arcLength(c, True) for c in cs) >= min_perimeter


class GlyphRasterizer:
    def __init__(self, lib: GlyphLibrary, cfg: dict):
        if cfg["mode"] != "raw":
            raise ValueError(f"glyph_render.mode={cfg['mode']}: на етапі 1 підтримується лише raw")
        if float(cfg["density_gamma"]) <= 0:
            raise ValueError("glyph_render.density_gamma має бути > 0")
        self.lib = lib
        self.interp = _INTERP[cfg["interpolation"]]
        self.gamma = float(cfg["density_gamma"])
        self.res = cfg["resolution"]
        self.thick = ThicknessCompensator(cfg["thickness"])
        self.grain = FineGrain(cfg["grain"])
        self._smooth: dict = {}
        self._calib = None          # {"sig":…, "global": E, "glyphs": {id: E | None}}
        self._dirty = False

    # ------------------------------------------------- калібрування краю ----
    def _cache_path(self) -> str:
        import os
        first = next(iter(self.lib.recs.values()))[0]
        return os.path.join(os.path.dirname(first.file), "resolution_calib.json")

    def _load_calib(self):
        import json
        import os
        r = self.res
        ts = calib_grid(r["sharpen_max"])
        sig = {"ts": ts, "scales": CALIB_SCALES, "sharpen_sigma": r["sharpen_sigma"], "interp": int(self.interp),
               "version": 3}
        path = self._cache_path()
        data = None
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("signature") != sig:
                data = None
        if data is None:
            alphas = [self.lib.alpha(x) for k in CALIB_KEYS for x in self.lib.variants(k)[:1]]
            data = {"signature": sig, "global": edge_table(alphas, ts, CALIB_SCALES, r["sharpen_sigma"], self.interp).tolist(),
                    "glyphs": {}}
            self._dirty = True
        self._calib = {"sig": sig, "ts": np.array(ts), "scales": np.array(CALIB_SCALES),
                       "global": np.array(data["global"]),
                       "glyphs": {k: (np.array(v) if v is not None else None) for k, v in data["glyphs"].items()}}

    def flush(self):
        """Записати нові виміри гліфів у кеш (glyphs/derived/<source>/resolution_calib.json)."""
        if not self._dirty or self._calib is None:
            return
        import json
        c = self._calib
        data = {"signature": c["sig"], "global": np.round(c["global"], 4).tolist(),
                "glyphs": {k: (np.round(v, 4).tolist() if v is not None else None) for k, v in c["glyphs"].items()}}
        with open(self._cache_path(), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        self._dirty = False

    def edge_table_for(self, rec: GlyphRec) -> np.ndarray:
        """Таблиця E[s][t] саме цього гліфа (або спільна, якщо край не виміряти — крапка, кома)."""
        if self._calib is None:
            self._load_calib()
        c = self._calib
        gid = rec.origin or rec.id                       # віртуальний (розтягнутий) гліф — край як у джерела
        if gid not in c["glyphs"]:
            a = self.lib.alpha(self.lib.base[gid]) if gid in self.lib.base else self.lib.alpha(rec)
            c["glyphs"][gid] = (edge_table([a], c["ts"], c["scales"], self.res["sharpen_sigma"], self.interp)
                                if measurable(a) else None)
            self._dirty = True
        E = c["glyphs"][gid]
        return c["global"] if E is None else E

    def filter_strength(self, rec: GlyphRec, s: float, edge_px: float | None = None) -> float:
        """Сила фільтра t, за якої ширина краю цього гліфа на сторінці при масштабі s = edge_px
        (edge_px — своя для цього гліфа, напр. ⑥ індекси; None — загальна resolution.edge_px)."""
        E = self.edge_table_for(rec)
        ts, scales = self._calib["ts"], self._calib["scales"]
        s = float(np.clip(s, scales[0], scales[-1]))
        i = int(np.clip(np.searchsorted(scales, s) - 1, 0, len(scales) - 2))
        w = (s - scales[i]) / (scales[i + 1] - scales[i])
        row = (1 - w) * E[i] + w * E[i + 1]                    # E(t) для цього масштабу
        t = float(np.interp(self.res["edge_px"] if edge_px is None else edge_px, row, ts))
        return min(t, float(self.res["blur_max"]))            # зменшені гліфи не розмиваються понад blur_max

    def source(self, rec: GlyphRec, s: float, edge_px: float | None = None, thick_k: float = 1.0,
               grain_w: float = 0.0, grain_edge: bool = True):
        """Альфа гліфа для масштабу s (+ відступ pad px з кожного боку під згладжування).
        thick_k — масштаб гліфа відносно гліфа рядка (степінь 0,65; розтягнутий «√» 1,6): товщина штриха
        повертається до звичайної (компенсація через карту відстаней, thickness.py).
        grain_w — частка згладжування зерна скану (збільшені гліфи, grain.py); 0 — гліф як є.
        grain_edge — чи згладжувати й край (False — гліф уже згладжений перед розтягуванням, stretch.py)."""
        a0 = self.lib.alpha(rec)
        key0 = rec.file
        if grain_w > 0:
            a0 = self.grain.smooth(rec.file, a0, grain_w, grain_edge)
            key0 = f"{rec.file}|g{grain_w}" + ("" if grain_edge else "|ne")
        a, pad0 = self.thick.apply(key0, a0, thick_k) if thick_k != 1.0 else (a0, 0)
        if not self.res["enabled"]:
            return a, pad0
        t = round(self.filter_strength(rec, s, edge_px), 2)
        if abs(t) < 0.02:
            return a, pad0
        key = (key0, t, pad0, a.shape)
        c = self._smooth.get(key)
        if c is None or c[2] is not a:
            pad = pad_for(t, self.res["sharpen_sigma"])
            ap = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
            c = (apply_filter(ap, t, self.res["sharpen_sigma"]), pad + pad0, a)
            if len(self._smooth) > 4000:
                self._smooth.clear()
            self._smooth[key] = c
        return c[0], c[1]

    def draw(self, A: np.ndarray, rec: GlyphRec, M: np.ndarray, darkness: float = 1.0, edge_px: float | None = None,
             thick_k: float = 1.0, weight: np.ndarray | None = None, enlarge: float | None = None,
             texture=None):
        """Накладає альфу гліфа на шар чорнила A (H×W, 0..1) як «над»: A = 1 − (1−A)(1−a).
        thick_k — масштаб відносно гліфа рядка (для компенсації товщини штриха).
        weight — множник альфи в px гліфа (розмір як у альфи): обрізати частину гліфа й плавно згасити
        (⑥ шматок лінії даху кореня); форма штриха всередині не змінюється.
        enlarge — збільшення відносно гліфа рядка для дрібного зерна (None — thick_k); розтягнення віртуального
        гліфа додається само (grain.py).
        texture — grain.Texture: своя частка згладжування (замість авто за збільшенням) і сила нового зерна."""
        s = math.sqrt(abs(np.linalg.det(M[:, :2])))     # px сторінки на px скану
        gw = self.grain.weight((thick_k if enlarge is None else enlarge) * self.grain.stretch_of(rec, self.lib))
        if texture is not None and texture.smooth is not None:
            gw = texture.smooth
        noise = 1.0 if texture is None else texture.noise
        a, pad = self.source(rec, s, edge_px, thick_k, gw, not rec.stretch_smoothed)
        if weight is not None:
            w = cv2.copyMakeBorder(weight.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
            if w.shape != a.shape:
                raise ValueError(f"weight {weight.shape} не відповідає гліфу {rec.id} {self.lib.alpha(rec).shape}")
            a = a * w
        if pad:                                           # відступ під згладжування: зсув початку координат
            M = M.copy()
            M[:, 2] -= M[:, :2] @ np.array([pad, pad], float)
        h, w = a.shape
        corners = M[:, :2] @ np.array([[0, w, w, 0], [0, 0, h, h]], float) + M[:, 2:3]
        x0, y0 = int(math.floor(corners[0].min())) - 2, int(math.floor(corners[1].min())) - 2
        x1, y1 = int(math.ceil(corners[0].max())) + 2, int(math.ceil(corners[1].max())) + 2
        H, W = A.shape
        x0c, y0c, x1c, y1c = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1c <= x0c or y1c <= y0c:
            return
        Mr = M.copy()
        Mr[:, 2] -= [x0c, y0c]
        patch = cv2.warpAffine(a, Mr.astype(np.float32), (x1c - x0c, y1c - y0c), flags=self.interp,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        g = rec.density_gamma if rec.density_gamma is not None else self.gamma
        patch = np.clip(patch, 0.0, 1.0)
        if gw > 0:                                        # зерно — після масштабу, дрібне (px сторінки)
            patch = self.grain.overlay(patch, gw, self.grain.seed(rec.id, M), noise)
        patch = density_curve(patch, g) * darkness
        roi = A[y0c:y1c, x0c:x1c]
        roi[:] = 1.0 - (1.0 - roi) * (1.0 - patch)

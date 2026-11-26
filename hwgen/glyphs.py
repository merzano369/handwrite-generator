"""Набір гліфів: завантаження, метрики в одиницях кроку, вибір варіантів, заміни.

Одиниця довжини верстальника = 1 крок ліній розлиновки. Для гліфа:
  width   = ширина зображення / step_px
  ascent  = від базової лінії до верху зображення
  descent = від базової лінії до низу зображення
  entry/exit — точки входу/виходу штриха (x від лівого краю, y вгору від базової лінії)
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .extract import load_exclude

# схожі символи: якщо гліфа немає — пробуємо замінник
HOMOGLYPHS = {
    "a": "а", "а": "a", "e": "е", "е": "e", "o": "о", "о": "o", "p": "р", "р": "p", "c": "с", "с": "c",
    "x": "х", "х": "x", "y": "у", "у": "y", "i": "і", "і": "i", "A": "А", "А": "A", "B": "В", "В": "B",
    "C": "С", "С": "C", "E": "Е", "Е": "E", "H": "Н", "Н": "H", "K": "К", "К": "K", "M": "М", "М": "M",
    "O": "О", "О": "O", "P": "Р", "Р": "P", "T": "Т", "Т": "T", "X": "Х", "Х": "X", "-": "−", "−": "–",
    "–": "−", "‑": "−", "Ф": "Φ", "Φ": "Ф", "ε": "є", "*": "·", "×": "·", "Ω": "Ω", "j": "і", "ó": "о",
    "Q": "О", "S": "С", "s": "с", "w": "ш", "W": "Ш", "R": "Р", "L": "Л", "U": "u", "V": "v", "Y": "у",
    "Z": "z", "G": "С", "I": "|", "J": "j", "ϕ": "φ", "θ": "о", "к": "k", "k": "к",
}


PUNCT = ".,:;!?()«»"


def norm_word(w: str) -> str:
    """NFC, без розділових знаків, пробіли нормалізовані — ключ для пошуку в банку слів."""
    import unicodedata
    w = unicodedata.normalize("NFC", w)
    w = "".join(ch for ch in w if ch not in PUNCT)
    return " ".join(w.split())


@dataclass
class GlyphVar:
    key: str
    file: str
    variant: int
    kind: str
    lines: int
    width: float
    ascent: float
    descent: float
    entry: tuple | None
    exit: tuple | None
    step_px: float
    w_px: int
    h_px: int
    baseline_px: float
    mirror: bool = False
    kept_tail: str = ""

    def mirrored(self) -> "GlyphVar":
        g = GlyphVar(**{**self.__dict__})
        g.mirror = not self.mirror
        if self.entry and self.exit:
            g.entry = (self.width - self.exit[0], self.exit[1])
            g.exit = (self.width - self.entry[0], self.entry[1])
        return g


class GlyphSet:
    def __init__(self, glyph_dir: str, seed: int = 0):
        self.dir = glyph_dir
        with open(os.path.join(glyph_dir, "index.json"), encoding="utf-8") as fh:
            idx = json.load(fh)
        self.ink_rgb = idx.get("ink_rgb", [72, 80, 126])
        excl = load_exclude(glyph_dir)
        self.vars: dict[str, list[GlyphVar]] = {}
        for key, lst in idx["glyphs"].items():
            out = []
            for m in lst:
                if m["file"][:-4] in excl:
                    continue
                st = m["step_px"]
                ent = (m["entry"][0] / st, (m["baseline"] - m["entry"][1]) / st) if m.get("entry") else None
                ext = (m["exit"][0] / st, (m["baseline"] - m["exit"][1]) / st) if m.get("exit") else None
                out.append(GlyphVar(key=key, file=m["file"], variant=m["variant"], kind=m["kind"],
                                    lines=m["lines"], width=m["w"] / st, ascent=m["baseline"] / st,
                                    descent=(m["h"] - m["baseline"]) / st, entry=ent, exit=ext,
                                    step_px=st, w_px=m["w"], h_px=m["h"], baseline_px=m["baseline"]))
            if out:
                self.vars[key] = out
        self._img_cache: dict[str, np.ndarray] = {}
        self._sdf_cache: dict = {}
        # банк слів: нормалізовані (NFC, без розділових знаків) ключі → ключ гліфа
        self.bank_map: dict[str, str] = {}
        for key in self.vars:
            if key.startswith("w:"):
                self.bank_map[norm_word(key[2:])] = key
        # у гліфах слів, де в клітинці був написаний кінцевий розділовий знак («Знайти:», «ймов.»),
        # відрізаємо його — знак додається окремим гліфом
        for key, lst in self.vars.items():
            if key.startswith("w:"):
                for g in lst:
                    self._trim_lead_specks(g)
                    if key[-1] in ".,:;":
                        self._trim_tail_punct(g)
        self.word_scale_report = self._normalize_word_scale()
        self.rng = random.Random(seed)
        self._last: dict[str, str] = {}
        # точки входу/виходу прописних літер — у нижній смузі (там закінчуються хвостики),
        # а не просто крайні точки чорнила (ними часто є верх літери чи виносний елемент)
        for lst in self.vars.values():
            for g in lst:
                if g.kind == "cyr_lower":
                    g.entry, g.exit = self._band_points(g)
        self.missing: set[str] = set()
        self.force_variant: int | None = None
        self.stroke_w = self._measure_stroke()

    # ---------------------------------------------------------------- пошук ----
    def has(self, key: str) -> bool:
        return self.resolve(key) is not None

    def resolve(self, key: str):
        """Повертає (ключ, дзеркально?) для наявного гліфа або None."""
        if key in self.vars:
            return key, False
        if key == "}" or key == "}@3":
            if "{@3" in self.vars:
                return "{@3", True
        if key in ("{",) and "{@3" in self.vars:
            return "{@3", False
        if key in HOMOGLYPHS and HOMOGLYPHS[key] in self.vars:
            return HOMOGLYPHS[key], False
        return None

    def pick(self, key: str) -> GlyphVar | None:
        r = self.resolve(key)
        if r is None:
            if key.strip():
                self.missing.add(key)
            return None
        k, mirror = r
        lst = self.vars[k]
        if self.force_variant is not None:          # регресійний тест: кожен варіант по черзі
            v = lst[self.force_variant % len(lst)]
            return v.mirrored() if mirror else v
        cands = [v for v in lst if v.file != self._last.get(k)] or lst
        v = self.rng.choice(cands)
        self._last[k] = v.file
        return v.mirrored() if mirror else v

    def _xh(self, g: GlyphVar) -> float | None:
        """Висота малої літери (кроки): медіана по стовпцях від базової лінії до верху чорнила."""
        a = self._raw(g)
        m = a > 0.3
        cols = np.where(m.any(0))[0]
        if len(cols) < 3:
            return None
        tops = np.array([np.argmax(m[:, c]) for c in cols])
        h = (g.baseline_px - tops) / g.step_px
        h = h[h > 0.08]
        return float(np.percentile(h, 35)) if len(h) else None

    def _normalize_word_scale(self):
        """Слова банку масштабуються так, щоб висота їхніх малих літер = висоті окремих малих літер."""
        ref = [self._xh(g) for k in "аосеимнптшх" for g in self.vars.get(k, [])]
        ref = [r for r in ref if r]
        if not ref:
            return []
        xr = float(np.median(ref))
        rep = []
        for key, lst in self.vars.items():
            if not key.startswith("w:"):
                continue
            w = key[2:]
            if sum(ch in "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя" for ch in w) < 0.6 * len(w.replace(" ", "")):
                continue
            for g in lst:
                xw = self._xh(g)
                if not xw:
                    continue
                f = float(np.clip(xr / xw, 0.75, 1.3))
                g.step_px /= f
                g.width *= f
                g.ascent *= f
                g.descent *= f
                if g.entry:
                    g.entry = (g.entry[0] * f, g.entry[1] * f)
                if g.exit:
                    g.exit = (g.exit[0] * f, g.exit[1] * f)
                rep.append((g.file, round(xw, 3), round(xr, 3), round(f, 2)))
        return rep

    def _trim_lead_specks(self, g: GlyphVar):
        """Цятки ручки зліва від тіла слова (до першої великої частини) — прибрати."""
        a = self._raw(g).copy()
        n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.12).astype(np.uint8))
        if n <= 2:
            return
        total = st[1:, cv2.CC_STAT_AREA].sum()
        big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.06 * total]
        if not big:
            return
        body_left = min(st[k, 0] for k in big)
        cut = [k for k in range(1, n) if k not in big and st[k, 0] + st[k, 2] <= body_left + 0.03 * g.step_px]
        if not cut:
            return
        for k in cut:                          # разом з блідим ореолом навколо
            a[cv2.dilate((lab == k).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)] = 0
        x0 = max(0, body_left - 4)
        a = a[:, x0:]
        self._img_cache[g.file] = a
        g.w_px = a.shape[1]
        g.width = g.w_px / g.step_px
        if g.entry:
            g.entry = (g.entry[0] - x0 / g.step_px, g.entry[1])
        if g.exit:
            g.exit = (g.exit[0] - x0 / g.step_px, g.exit[1])

    def _trim_tail_punct(self, g: GlyphVar):
        a = self._raw(g).copy()
        n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.12).astype(np.uint8))
        if n <= 2:
            g.kept_tail = g.key[-1]
            return
        total = st[1:, cv2.CC_STAT_AREA].sum()
        W = a.shape[1]
        big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.06 * total]
        body_right = max(st[k, 0] + st[k, 2] for k in big) if big else 0
        cut = []
        for k in range(1, n):
            x, y, w, h, ar = st[k]
            # дрібна компонента праворуч від основного тіла слова — кінцевий розділовий знак
            if k not in big and (x + w / 2 >= body_right - 0.15 * g.step_px or x + w / 2 >= 0.78 * W):
                cut.append(k)
        if not cut:
            g.kept_tail = g.key[-1]      # знак злитий зі словом — окремо не додавати
            return
        for k in cut:                          # разом з блідим ореолом навколо
            a[cv2.dilate((lab == k).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)] = 0
        new_w = min(W, body_right + 4)
        a = a[:, :new_w]
        self._img_cache[g.file] = a
        g.w_px = new_w
        g.width = new_w / g.step_px

    def sdf(self, g: GlyphVar, threshold: float = 0.5):
        """(поле відстаней до краю штриха в px гліфа: < 0 усередині, > 0 зовні; густина 0..1).
        Край на сторінці будується з однаковою шириною переходу для всіх гліфів —
        незалежно від різкості скану й масштабу."""
        key = (g.file, threshold)
        c = self._sdf_cache.get(key)
        if c is None:
            a = self._raw(g)
            # контур на половині висоти профілю штриха = природна ширина (лише легке згладжування шуму)
            sm = cv2.GaussianBlur(a, (0, 0), 0.5)
            # 2× для субпіксельної точності контуру
            up = cv2.resize(sm, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
            if g.kind == "word":           # слова: бліді ділянки теж штрих (товщину потім вирівнює зсув)
                threshold = min(threshold, 0.3)
            th = min(threshold, 0.6 * float(up.max())) if up.max() > 0 else threshold
            m = (up > th).astype(np.uint8)
            if m.all() or not m.any():          # вироджений випадок — без поля відстаней
                m = (up > 0.5 * up.max()).astype(np.uint8)
            # бліді ділянки (ручка погано писала): по осі штриха, знайденій на низькому порозі,
            # — «трубка» ≈ 75 % типової ширини штриха гліфа; так немає розривів і штрих не товщає
            # вісь штриха — на низькому порозі по розмитій альфі (бліді ділянки ручки теж штрих);
            # «трубка» йде лише вздовж наявного чорнила, нових штрихів не додає
            up_lo = cv2.resize(cv2.GaussianBlur(a, (0, 0), 0.8), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
            lo = cv2.morphologyEx((up_lo > 0.06).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            sk = cv2.ximgproc.thinning(lo * 255) > 0 if lo.any() else np.zeros(lo.shape, bool)
            dhi = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            skh = cv2.ximgproc.thinning(m * 255) > 0
            r_typ = float(np.median(dhi[skh])) if skh.any() else 3.0
            r = max(1, int(round(0.75 * r_typ)))
            tube = cv2.dilate(sk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            m = (m | tube).astype(np.uint8)
            # крихітні відірвані цятки (не крапки там, де вони законні) — прибрати
            label = g.key[2:] if g.key.startswith("w:") else g.key.split("@")[0]
            if not any(ch in "іїijё;:!?.,·%" for ch in label):
                n_, lab_, st_, _ = cv2.connectedComponentsWithStats(m)
                if n_ > 2:
                    tot = st_[1:, cv2.CC_STAT_AREA].sum()
                    for k_ in range(1, n_):
                        if st_[k_, cv2.CC_STAT_AREA] < 0.015 * tot:
                            m[lab_ == k_] = 0
            din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
            d = np.clip((dout - din) / 2.0, -60, 60)
            # одна ручка — одна товщина: зсув контуру до еталонної ширини штриха (px гліфа при 2×)
            ref = self.pen_width()
            if ref and m.any():
                skm = cv2.ximgproc.thinning(m * 255) > 0
                dm = cv2.distanceTransform(m, cv2.DIST_L2, 5)
                if skm.any():
                    w_now = 2 * float(np.median(dm[skm])) / 2.0          # px гліфа (1×)
                    w_tgt = ref * g.step_px
                    delta = float(np.clip((w_now - w_tgt) / 2.0, -0.4 * w_now, 0.4 * w_now))
                    d = d + delta
                    # мінімальна ширина вздовж осі штриха: стоншування не розриває бліді/вузькі ділянки
                    dsk = cv2.distanceTransform((~skm).astype(np.uint8), cv2.DIST_L2, 5) / 2.0
                    d = np.minimum(d, dsk - 0.35 * w_tgt)
            d = cv2.resize(d, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
            d = cv2.GaussianBlur(d, (0, 0), 0.6)
            inside = a[sm > threshold]
            ref = float(np.percentile(inside, 75)) if inside.size else 1.0
            dens = np.clip(a / max(ref, 1e-3), 0.0, 1.0) * 0.18 + 0.82   # легка нерівність натиску
            c = (d.astype(np.float32), dens.astype(np.float32))
            self._sdf_cache[key] = c
        d, dens = c
        return (d[:, ::-1], dens[:, ::-1]) if g.mirror else (d, dens)

    def pen_width(self) -> float | None:
        """Еталонна товщина пера (кроки): медіана ширини штриха окремих малих літер."""
        if getattr(self, "_pen", None) is None:
            vals = []
            for k in "аосеимнптшхвдкл":
                for g in self.vars.get(k, []):
                    a = self._raw(g)
                    m = (cv2.GaussianBlur(a, (0, 0), 0.5) > 0.5).astype(np.uint8)
                    if m.sum() < 20:
                        continue
                    sk = cv2.ximgproc.thinning(m * 255) > 0
                    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
                    if sk.any():
                        vals.append(2 * float(np.median(dt[sk])) / g.step_px)
            self._pen = float(np.median(vals)) if vals else 0.0
        return self._pen or None

    def _raw(self, g: GlyphVar) -> np.ndarray:
        a = self._img_cache.get(g.file)
        if a is None:
            im = Image.open(os.path.join(self.dir, g.file))
            a = np.asarray(im.getchannel("A"), np.float32) / 255.0
            self._img_cache[g.file] = a
        return a

    def image(self, g: GlyphVar) -> np.ndarray:
        """Альфа гліфа (float32 0..1)."""
        a = self._img_cache.get(g.file)
        if a is None:
            im = Image.open(os.path.join(self.dir, g.file))
            a = np.asarray(im.getchannel("A"), np.float32) / 255.0
            self._img_cache[g.file] = a
        return a[:, ::-1] if g.mirror else a

    def _band_points(self, g: GlyphVar):
        a = self.image(g)
        st, b = g.step_px, g.baseline_px
        r0, r1 = int(max(0, b - 0.42 * st)), int(min(a.shape[0], b + 0.06 * st))
        m = a[r0:r1] > 0.35
        cols = np.where(m.any(0))[0]
        if len(cols) == 0:
            return g.entry, g.exit

        def pt(c0, c1):
            ys, xs = np.nonzero(m[:, c0:c1 + 1])
            return (float(c0 + xs.mean()) / st, (b - (r0 + ys.mean())) / st)
        return pt(cols[0], min(cols[0] + 3, cols[-1])), pt(max(cols[-1] - 3, cols[0]), cols[-1])

    def edge_x(self, g: GlyphVar, y_u: float, side: str):
        """Крайня (ліва/права) точка чорнила гліфа на висоті y_u (кроків над базовою лінією),
        у межах лівих/правих 45 % ширини. Повертає x у кроках від лівого краю або None."""
        a = self.image(g)
        row = int(round(g.baseline_px - y_u * g.step_px))
        r0, r1 = max(0, row - 2), min(a.shape[0], row + 3)
        if r1 <= r0:
            return None
        band = (a[r0:r1] > 0.35).any(0)
        w = a.shape[1]
        if side == "right":
            lim = int(w * 0.55)
            cols = np.where(band[lim:])[0]
            return (lim + cols.max()) / g.step_px if len(cols) else None
        lim = int(w * 0.45)
        cols = np.where(band[:lim])[0]
        return cols.min() / g.step_px if len(cols) else None

    def x_height(self) -> float | None:
        """Медіанна висота малих літер без виносних (кроків) — для калібрування hand.text_scale."""
        vals = []
        for key in "аоснкмви" + "acmnoxsvuz":
            for g in self.vars.get(key, []):
                a = self.image(g)
                rows = np.where((a > 0.35).any(1))[0]
                if len(rows):
                    vals.append((g.baseline_px - rows.min()) / g.step_px)
        return float(np.median(vals)) if vals else None

    def _measure_stroke(self) -> float:
        """Медіанна товщина штриха гліфів у кроках (для намальованих рисок)."""
        vals = []
        for key in ("а", "о", "1", "x", "n", "a", "=", "+", "2", "3"):
            for g in self.vars.get(key, [])[:2]:
                a = self.image(g)
                m = (a > 0.4).astype(np.uint8)
                if m.sum() < 20:
                    continue
                dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
                sk = cv2.ximgproc.thinning(m * 255)
                v = dt[sk > 0]
                if len(v):
                    vals.append(2 * np.median(v) / g.step_px)
        return float(np.median(vals)) if vals else 0.048

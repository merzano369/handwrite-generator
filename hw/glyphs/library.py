"""① Бібліотека гліфів: гліф як дані + вибір варіанта.

Дані = glyphs/derived/<source>/index.json (альфа чорнила з сирих клітинок)
     ⊕ glyphs/overrides.yaml (ручні правки) ⊕ glyphs/exclude.txt.
Під час завантаження гліфи НЕ змінюються: GlyphRec = те, що записано на диску.

Одиниці: кроки ліній розлиновки; y вгору від базової лінії.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field, replace

import numpy as np
import yaml
from PIL import Image

from ..core import config as C
from .cutout import FIELDS as CUT_FIELDS, ManualCut

DEFAULTS = {
    "root": "glyphs",
    "source": "scan",                   # scan | photo — з якого набору сирих клітинок
    "ink_threshold": 0.35,              # з якої альфи піксель — чорнило (авто-верхня межа гліфа)
    "no_repeat": True,                  # не ставити той самий варіант двічі підряд
    "homoglyphs": {                     # якщо гліфа немає — пробуємо замінник
        "e": "е", "o": "о", "j": "і", "w": "ш", "E": "Е", "O": "О", "T": "Т", "H": "Н", "K": "К",
        "C": "С", "S": "С", "R": "Р", "L": "Л", "U": "u", "V": "v", "Y": "у", "Z": "z", "G": "С",
        "I": "|", "J": "j", "Q": "О", "W": "Ш", "ϕ": "φ", "ε": "є", "θ": "о", "ó": "о",
        "-": "−", "—": "−", "‑": "−", "*": "·", "×": "·", "Ф": "Φ", "–": "−",
        "{": "(", "}": ")",            # однорядкової фігурної дужки в шаблоні немає (є лише {@3)
    },
}


@dataclass(frozen=True)
class Anchor:
    """Точка входу/виходу для з'єднань (③). Координати — px кропу альфи гліфа."""
    x: float
    y: float
    kind: str                         # exit: bottom|top; entry: tail|top
    dir: tuple | None = None          # напрямок хвостика назовні (dx, dy), y вниз; None — типовий
    width: float = 4.0                # товщина штриха біля точки, px кропу
    density: float = 0.8              # щільність чорнила біля точки (альфа до кривої щільності)
    manual: bool = False              # задана вручну (overrides.yaml)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Anchor | None":
        if not d:
            return None
        return cls(float(d["x"]), float(d["y"]), d.get("kind", ""), tuple(d["dir"]) if d.get("dir") else None,
                   float(d.get("width", 4.0)), float(d.get("density", 0.8)), bool(d.get("manual", False)))


@dataclass(frozen=True)
class GlyphRec:
    id: str              # ім'я файлу без .png: стабільний ідентифікатор варіанта
    key: str             # символ / «w:слово» / «∫@2»
    variant: int
    kind: str
    lines: int
    file: str            # абсолютний шлях до альфи
    step_px: float       # крок лінії в px гліфа
    w_px: int
    h_px: int
    baseline_px: float   # від верху кропу до базової лінії
    width: float         # кроки
    ascent: float
    descent: float
    density_gamma: float | None = None   # з overrides.yaml; None — глобальне значення з glyph_render.yaml
    entry: Anchor | None = None          # ③ точка входу (anchors.json ⊕ overrides.yaml)
    exit: Anchor | None = None           # ③ точка виходу
    entry_top: Anchor | None = None      # ③ вхід після верхнього виходу (в|и): верх першого штриха
    join_in: bool = True                 # ③ чи можна з'єднувати з попередньою літерою
    join_out: bool = True                # ③ чи можна з'єднувати з наступною
    bearing_l: float = 0.0               # ④ ручна добавка місця зліва від чорнила (кроки; − — тісніше)
    bearing_r: float = 0.0               # ④ ручна добавка місця справа від чорнила
    origin: str | None = None            # віртуальний гліф (розтягнутий, stretch.py): id гліфа-джерела
    stretch_peak: float = 1.0            # віртуальний гліф: найбільше місцеве розтягнення рядків (stretch.py)
    stretch_smoothed: bool = False       # віртуальний гліф: штрих уже згладжений перед розтягуванням (stretch.py,
                                         #   method smooth) — grain.py не розмиває край удруге (товщав би)
    top: float | None = None             # ⑤ ручна верхня межа: висота над базовою лінією (кроки); None — авто
                                         #   (верх чорнила, GlyphLibrary.top) — на генерацію поки не впливає
    cell_crop: tuple | None = None       # рамка гліфа в px сирої клітинки (x0, y0, x1, y1); None — не з клітинки
    cell_w: int = 0                      # розмір сирої клітинки, px
    cell_h: int = 0


class GlyphLibrary:
    """Гліфи як дані. disk — записи як на диску (з авто-точками після attach_anchors); base — disk ⊕ ручне
    обрізання (cutout.py: crop/gain/boosts варіанта — інше зображення, точки зсунуті під нову рамку; без цих
    полів base = disk); recs — те, чим користується генератор: base ⊕ overrides.yaml (шар символу, потім шар варіанта),
    без виключених (exclude.txt і exclude: true). Ручні правки можна перезастосувати (apply) — редактор
    так показує незбережені зміни, а потім повертає збережені."""

    def __init__(self, recs: dict[str, list[GlyphRec]], homoglyphs: dict[str, str], overrides: dict | None = None,
                 base: dict[str, GlyphRec] | None = None, excluded_file: set[str] | None = None):
        self.recs = recs
        self.homoglyphs = homoglyphs
        self.overrides = overrides or {}
        self.base = base if base is not None else {r.id: r for lst in recs.values() for r in lst}
        self.disk = dict(self.base)          # як на диску; base перебудовується з disk у apply (ручне обрізання)
        self.cut = None                      # cutout.ManualCut (load) — None: ручного обрізання немає
        self.excluded_file = excluded_file or set()
        self.ink_threshold = float(DEFAULTS["ink_threshold"])
        self.anchor_providers: list = []      # ③/⑥ автоматичні точки для гліфів, яких не покриває anchors.json
        self._alpha: dict[str, np.ndarray] = {}
        self._ink_top: dict[str, float] = {}

    @classmethod
    def load(cls, cfg: dict | None = None, config_dir: str | None = None) -> "GlyphLibrary":
        cfg = cfg or C.load("glyphs", DEFAULTS, config_dir)
        root = C.abspath(cfg["root"])
        ddir = os.path.join(root, "derived", cfg["source"])
        idx_path = os.path.join(ddir, "index.json")
        if not os.path.exists(idx_path):
            raise FileNotFoundError(f"немає {idx_path} — спершу python -m hw derive")
        with open(idx_path, encoding="utf-8") as fh:
            idx = json.load(fh)
        excl = load_exclude(os.path.join(root, "exclude.txt"))
        ov = load_overrides(os.path.join(root, "overrides.yaml"))
        base: dict[str, GlyphRec] = {}
        for key, lst in idx["glyphs"].items():
            for m in lst:
                gid = m["file"][:-4]
                st = m["step_px"]
                base[gid] = GlyphRec(id=gid, key=key, variant=m["variant"], kind=m["kind"], lines=m["lines"],
                                     file=os.path.join(ddir, m["file"]), step_px=st, w_px=m["w"], h_px=m["h"],
                                     baseline_px=m["baseline"], width=m["w"] / st, ascent=m["baseline"] / st,
                                     descent=(m["h"] - m["baseline"]) / st,
                                     cell_crop=tuple(m["crop"]) if "crop" in m else None,
                                     cell_w=int(m.get("w_px", 0)), cell_h=int(m.get("h_px", 0)))
        lib = cls({}, cfg["homoglyphs"], ov, base, excl)
        lib.ink_threshold = float(cfg["ink_threshold"])
        if "core_blueness" in idx and "params" in idx:
            lib.cut = ManualCut(os.path.join(root, cfg["source"]), idx["core_blueness"], idx["params"])
        lib.apply(ov)
        return lib

    def effective(self, gid: str, overrides: dict | None = None) -> GlyphRec | None:
        """Запис гліфа з ручними правками (None — виключений)."""
        ov = self.overrides if overrides is None else overrides
        r = self.cut_rec(gid, ov)
        if gid in self.excluded_file:
            return None
        r = apply_overrides(r, ov.get(r.key) or {}, ov.get(gid) or {})
        if r is None:
            return None
        return apply_join_overrides(r, ov.get(r.key) or {}, ov.get(gid) or {})

    def apply(self, overrides: dict) -> None:
        """Перезастосувати ручні правки до всіх гліфів (порядок символів і варіантів — як на диску)."""
        self.overrides = overrides
        for gid in self.disk:                 # base = disk ⊕ ручне обрізання (той самий dict — посилання не губляться)
            self.base[gid] = self.cut_rec(gid, overrides)
        recs: dict[str, list[GlyphRec]] = {}
        for gid, b in self.base.items():
            r = self.effective(gid, overrides)
            if r is not None:
                recs.setdefault(b.key, []).append(r)
        self.recs = recs

    def attach_anchors(self, anchors: dict) -> None:
        """③ Точки з anchors.json (автоматика) → base.entry/exit; поверх — ручні правки overrides.yaml."""
        g = anchors.get("glyphs", {})
        for gid, r in self.disk.items():
            a = g.get(gid, {})
            self.disk[gid] = replace(r, entry=Anchor.from_dict(a.get("entry")), exit=Anchor.from_dict(a.get("exit")),
                                     entry_top=Anchor.from_dict(a.get("entry_top")))
        self._provide_anchors()
        self.apply(self.overrides)

    def add_anchor_provider(self, provider) -> None:
        """Джерело автоматичних точок для інших гліфів (напр. ⑥ корінь і лінія даху: roof.anchors).
        provider.anchors(lib, rec) → {"entry"|"exit"|"entry_top": Anchor} або None; заповнює лише точки,
        яких у base ще немає (anchors.json літер має перевагу), ручні правки overrides.yaml — поверх."""
        self.anchor_providers.append(provider)
        self._provide_anchors()
        self.apply(self.overrides)

    def _provide_anchors(self) -> None:
        """Точки рахуються на гліфах з диска (координати рамки з диска); ручна рамка зсуває їх у apply."""
        for p in self.anchor_providers:
            for gid, r in self.disk.items():
                got = p.anchors(self, r) or {}
                upd = {k: v for k, v in got.items() if v is not None and getattr(r, k) is None}
                if upd:
                    self.disk[gid] = replace(r, **upd)

    # ------------------------------------------------------ ручне обрізання ----
    def cut_rec(self, gid: str, overrides: dict | None = None) -> GlyphRec:
        """Гліф з диска з ручною рамкою/підсиленням варіанта (cutout.py); без правок — як на диску.
        Ці поля — лише для варіанта (у кожного своя клітинка), шар символу їх не має."""
        ov = self.overrides if overrides is None else overrides
        r = self.disk[gid]
        kov = ov.get(r.key) or {}
        bad = [f for f in CUT_FIELDS if f in kov]
        if bad:
            raise C.ConfigError(f"overrides.yaml: {r.key}: {bad} задаються лише для варіанта (у кожного своя клітинка)")
        vov = ov.get(gid) or {}
        if self.cut is None:
            if ManualCut.wanted(vov):
                raise C.ConfigError(f"overrides.yaml: {gid}: обрізання недоступне (немає параметрів derive в index.json)")
            return r
        return self.cut.apply(r, vov)

    def offset(self, gid: str, overrides: dict | None = None) -> tuple[float, float]:
        """Зсув координат гліфа з диска → гліфа з ручною рамкою: (x, y) → (x + dx, y + dy)."""
        return ManualCut.offset(self.disk[gid], self.cut_rec(gid, overrides))

    # ------------------------------------------------------------------ пошук ----
    def resolve(self, key: str) -> str | None:
        if key in self.recs:
            return key
        h = self.homoglyphs.get(key)
        if h is not None and h in self.recs:
            return h
        return None

    def variants(self, key: str) -> list[GlyphRec]:
        k = self.resolve(key)
        return self.recs[k] if k else []

    def bank_words(self) -> list[str]:
        return [k[2:] for k in self.recs if k.startswith("w:")]

    def add_virtual(self, rec: GlyphRec, alpha: np.ndarray) -> None:
        """Віртуальний гліф (не з диска; напр. розтягнутий на прямих ділянках): альфа за ключем rec.file.
        У base/recs не потрапляє — вибір варіантів і редактор його не бачать."""
        self._alpha[rec.file] = np.ascontiguousarray(alpha, np.float32)

    def alpha(self, rec: GlyphRec) -> np.ndarray:
        a = self._alpha.get(rec.file)
        if a is None and self.cut is not None:
            a = self.cut.alpha(rec.file)               # гліф з ручною рамкою (cutout.py)
        if a is None:
            a = np.asarray(Image.open(rec.file), np.float32) / 255.0
            self._alpha[rec.file] = a
        return a

    # ------------------------------------------------------ верхня межа ----
    def ink_top_px(self, rec: GlyphRec) -> float | None:
        """Верхній рядок чорнила (альфа ≥ ink_threshold), px від верху кропу; None — чорнила немає.
        Не залежить від правок (baseline/scale змінюють лише одиниці, а не зображення)."""
        v = self._ink_top.get(rec.file)
        if v is None:
            rows = np.flatnonzero((self.alpha(rec) >= self.ink_threshold).any(axis=1))
            v = float(rows[0]) if rows.size else float("nan")
            self._ink_top[rec.file] = v
        return None if np.isnan(v) else v

    def auto_top(self, rec: GlyphRec) -> float | None:
        """Авто-верхня межа: верх чорнила над базовою лінією гліфа, кроки (з правками baseline/scale в rec)."""
        y = self.ink_top_px(rec)
        return None if y is None else (rec.baseline_px - y) / rec.step_px

    def top(self, rec: GlyphRec) -> float | None:
        """Верхня межа гліфа, кроки над базовою лінією: ручна (overrides.yaml) або авто (верх чорнила)."""
        return rec.top if rec.top is not None else self.auto_top(rec)


class VariantPicker:
    """Випадковий варіант без повторів підряд. Свій RNG (Rng.stream("variants"))."""

    def __init__(self, lib: GlyphLibrary, rng: random.Random, no_repeat: bool = True):
        self.lib = lib
        self.rng = rng
        self.no_repeat = no_repeat
        self.last: dict[str, str] = {}
        self.missing: set[str] = set()

    def pick(self, key: str) -> GlyphRec | None:
        lst = self.lib.variants(key)
        if not lst:
            if key.strip():
                self.missing.add(key)
            return None
        k = lst[0].key
        cands = [r for r in lst if r.id != self.last.get(k)] if self.no_repeat else lst
        r = self.rng.choice(cands or lst)
        self.last[k] = r.id
        return r


# ------------------------------------------------------- exclude / overrides ----

def load_exclude(path: str) -> set[str]:
    out = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            s = line.split("#", 1)[0].strip()
            if s:
                out.add(s[:-4] if s.endswith(".png") else s)
    return out


EXIT_BOTTOM_MAX = 0.28        # ручний вихід не вище цього (кроки над базовою лінією) — «знизу», вище — «зверху»


OVERRIDE_FIELDS = {"baseline", "scale", "density_gamma", "exclude", "note",
                   "entry", "exit", "entry_top", "entry_type", "joinable_in", "joinable_out",
                   "bearing_l", "bearing_r", "top", "crop", "gain", "boosts"}


def load_overrides(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    for target, fields in data.items():
        bad = set(fields or {}) - OVERRIDE_FIELDS
        if bad:
            raise C.ConfigError(f"overrides.yaml: {target}: невідомі поля {sorted(bad)} (є: {sorted(OVERRIDE_FIELDS)})")
    return data


def apply_overrides(r: GlyphRec, *layers: dict) -> GlyphRec | None:
    """Шари від загального (ключ) до конкретного (варіант). baseline — зсув у кроках (+ = гліф вище)."""
    for ov in layers:
        if not ov:
            continue
        if ov.get("exclude"):
            return None
        if "baseline" in ov:
            b = r.baseline_px + float(ov["baseline"]) * r.step_px
            r = replace(r, baseline_px=b, ascent=b / r.step_px, descent=(r.h_px - b) / r.step_px)
        if "density_gamma" in ov:
            g = float(ov["density_gamma"])
            if g <= 0:
                raise C.ConfigError(f"overrides.yaml: {r.id}: density_gamma має бути > 0")
            r = replace(r, density_gamma=g)
        for f in ("bearing_l", "bearing_r", "top"):          # варіант перекриває символ
            if f in ov:
                r = replace(r, **{f: float(ov[f])})
        if "scale" in ov:
            st = r.step_px / float(ov["scale"])
            r = replace(r, step_px=st, width=r.w_px / st, ascent=r.baseline_px / st, descent=(r.h_px - r.baseline_px) / st)
    return r


def _manual_anchor(v, old: Anchor | None, kind: str, who: str) -> Anchor | None:
    """entry/exit з overrides.yaml: none | [x, y] | {x, y, dir: [dx, dy], width, density} (px кропу)."""
    if v is None or v is False or (isinstance(v, str) and v.lower() == "none"):
        return None
    if isinstance(v, (list, tuple)) and len(v) == 2:
        v = {"x": v[0], "y": v[1]}
    if not isinstance(v, dict) or "x" not in v or "y" not in v:
        raise C.ConfigError(f"overrides.yaml: {who}: точка має бути none, [x, y] або {{x, y, dir}}")
    base = old or Anchor(0, 0, kind)
    d = v.get("dir")
    return Anchor(float(v["x"]), float(v["y"]), v.get("kind", base.kind or kind), tuple(d) if d else None,
                  float(v.get("width", base.width)), float(v.get("density", base.density)), True)


def apply_join_overrides(r: GlyphRec, *layers: dict) -> GlyphRec:
    for ov in layers:
        if not ov:
            continue
        if "entry" in ov:
            r = replace(r, entry=_manual_anchor(ov["entry"], r.entry, "tail", r.id))
        if "exit" in ov:
            ex = _manual_anchor(ov["exit"], r.exit, "bottom", r.id)
            if ex is not None and not (isinstance(ov["exit"], dict) and "kind" in ov["exit"]):
                # тип ручного виходу — за висотою точки (а не з автоматики): нижче ⅓ x-висоти — вихід знизу
                h = (r.baseline_px - ex.y) / r.step_px
                ex = replace(ex, kind="bottom" if h <= EXIT_BOTTOM_MAX else "top")
            r = replace(r, exit=ex)
        if "entry_top" in ov:
            r = replace(r, entry_top=_manual_anchor(ov["entry_top"], r.entry_top, "top", r.id))
        if "entry_type" in ov and r.entry is not None:
            if ov["entry_type"] not in ("tail", "top"):
                raise C.ConfigError(f"overrides.yaml: {r.id}: entry_type — tail або top")
            r = replace(r, entry=replace(r.entry, kind=ov["entry_type"]))
        if "joinable_in" in ov:
            r = replace(r, join_in=bool(ov["joinable_in"]))
        if "joinable_out" in ov:
            r = replace(r, join_out=bool(ov["joinable_out"]))
    return r

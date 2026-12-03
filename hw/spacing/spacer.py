"""④ Spacer — єдина точка, яка каже верстці «скільки між двома символами».

Складається з окремих частин (кожну можна налаштувати, замінити або вимкнути):
  Classifier   (classes.py)  — клас символу з урахуванням сусідів (1,06 → DECIMAL; −x → UNARY);
  GapTable     (table.py)    — проміжок між ЧОРНИЛОМ за парою класів + кернінг + контекст;
  Jitter       (jitter.py)   — маленька випадкова варіація;
  InkGeometry  (ink.py)      — перерахунок «між чорнилом» → «між рамками», які ставить верстка.
mode: box — старий режим (числа таблиці — між рамками картинок, без профілів) — для порівняння.

Усі числа — у кроках лінії; config/spacing.yaml.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import classes as K
from .classes import Classifier, context
from .ink import DEFAULTS as INK_DEFAULTS, GlyphInkProfiles, InkGeometry
from .jitter import Jitter
from .table import GapTable

DEFAULTS = {
    "mode": "ink",                    # ink — між чорнилом (профілі гліфів); box — між рамками картинок
    "default": 0.118,                 # якщо жодне правило таблиці не підійшло
    "word": 0.34,                     # пробіл між словами (між чорнилом)
    "table": {},                      # «ЛІВИЙ|ПРАВИЙ»: проміжок; «ЛІВИЙ|*», «*|ПРАВИЙ» — загальніші
    "kerning": {},                    # «символ|символ»: добавка (кроки), напр. «Г|а»: -0.03
    "context_scale": {"text": 1.0, "math": 1.0, "script": 0.85},
    "cursive_gap": 0.11,              # ③ між прописними літерами слова (між чорнилом; лінію малюють поверх)
    "missing_width": 0.3,             # місце під відсутній гліф (кроки)
    "jitter": {
        "gap": {"pct": 6.0, "abs": 0.004, "clip": 2.0, "per_class": {}},
        "word": {"pct": 6.0, "abs": 0.008, "clip": 2.0},
        "cursive": {"pct": 8.0, "abs": 0.006, "clip": 2.5, "long_chance": 0.06, "long_extra": [0.06, 0.16]},
    },
    "ink": INK_DEFAULTS,
    "classes": K.DEFAULTS,
}


@dataclass
class GapResult:
    box: float           # проміжок між рамками (те, що ставить верстка), кроки
    ink: float           # задуманий проміжок між чорнилом (з варіацією), кроки
    source: str          # правило, яке спрацювало
    lc: str = ""
    rc: str = ""


class Spacer:
    def __init__(self, cfg: dict, rng: random.Random | None = None, lib=None, profiles=None):
        """lib — бібліотека гліфів (для профілів чорнила); profiles — готові GlyphInkProfiles (щоб не вантажити знову)."""
        if cfg["mode"] not in ("ink", "box"):
            raise ValueError(f"spacing.mode={cfg['mode']}: ink або box")
        self.cfg = cfg
        self.classifier = Classifier(cfg["classes"])
        self.table = GapTable(cfg)
        self.jitter = Jitter(cfg["jitter"], rng or random.Random(0))
        self.geo = InkGeometry(cfg["ink"])
        self.attach_geo = InkGeometry.for_attach(cfg["ink"])   # ⑥ степінь до основи (Piece.attach)
        if cfg["mode"] != "ink":
            self.profiles = None
        else:
            self.profiles = profiles or (GlyphInkProfiles(lib, cfg["ink"]) if lib is not None else None)

    # ---------------------------------------------------------------- класи ----
    def classify(self, pieces: list) -> list[str]:
        return self.classifier.classify([p.key for p in pieces])

    # ------------------------------------------------------------- проміжки ----
    def _profile(self, piece, rec, bearings: bool = True):
        """Профіль чорнила атома: гліфа (з бібліотеки) або складеної формули (⑥ Compound.ink_profile).
        bearings=False — справжній край чорнила гліфа (без ручних bearings)."""
        p = getattr(piece, "ink_profile", None)
        if p is not None:
            return p
        if self.profiles is None:
            return None
        if not bearings:                          # ⑥ приставлення — справжнє чорнило на точній сітці
            return self.profiles.fine(rec, self.attach_geo.cfg["row_bin"]) if rec is not None else None
        return self.profiles.get(rec)

    def _to_box(self, ink: float, pp, prec, cp, crec, pc: str = "", cc: str = "", bearings: bool = True,
                overlap: float | None = None) -> float:
        if self.cfg["mode"] != "ink":
            return ink
        L, R = self._profile(pp, prec, bearings), self._profile(cp, crec, bearings)
        if L is None or R is None:
            return ink
        sL = 1.0 if getattr(pp, "ink_profile", None) is not None else pp.scale
        sR = 1.0 if getattr(cp, "ink_profile", None) is not None else cp.scale
        dL = 0.0 if getattr(pp, "ink_profile", None) is not None else pp.dy
        dR = 0.0 if getattr(cp, "ink_profile", None) is not None else cp.dy
        boxed = pc in self.cfg["ink"]["box_classes"] or cc in self.cfg["ink"]["box_classes"]
        # ⑥ складена формула: між рамками її чорнила — інакше сусід «пірнає» між межами інтеграла/підстановки
        boxed = boxed or getattr(pp, "ink_profile", None) is not None or getattr(cp, "ink_profile", None) is not None
        if not bearings:                          # ⑥ приставлення: справжнє чорнило, за профілем, точна сітка
            return self.attach_geo.box_gap(ink, L, sL, dL, R, sR, dR, 1.0, overlap=overlap)
        return self.geo.box_gap(ink, L, sL, dL, R, sR, dR, 0.0 if boxed else None)

    def gap_profiles(self, pc: str, cc: str, lkey, rkey, context: str, scale: float, L, R,
                     compound: bool = False) -> GapResult:
        """⑥ Проміжок між двома вже складеними частинами формули (профілі — у кроках сторінки, масштаб 1).
        compound — хоч одна частина складена (дріб, інтеграл…): міра між рамками чорнила."""
        r = self.table.lookup(pc, cc, lkey, rkey, context, scale)
        ink = self.jitter.gap(r.value, pc, cc)
        if self.cfg["mode"] != "ink" or L is None or R is None:
            return GapResult(ink, ink, r.source, pc, cc)
        boxed = compound or pc in self.cfg["ink"]["box_classes"] or cc in self.cfg["ink"]["box_classes"]
        return GapResult(self.geo.box_gap(ink, L, 1.0, 0.0, R, 1.0, 0.0, 0.0 if boxed else None), ink, r.source, pc, cc)

    def gap(self, pp, prec, pc: str, cp, crec, cc: str, cursive: bool = False) -> GapResult:
        """Проміжок перед символом cp (після pp) усередині слова/фрагмента."""
        attach = getattr(cp, "attach", None)
        if attach is not None:                  # ⑥ степінь/індекс до основи: задане значення між справжнім чорнилом
            return GapResult(self._to_box(attach, pp, prec, cp, crec, bearings=False,
                                          overlap=getattr(cp, "attach_overlap", None)), attach, "attach", pc, cc)
        if cursive:
            ink = max(0.0, self.jitter.cursive(self.cfg["cursive_gap"]))
            src = "cursive"
        else:
            cs = {context(pp), context(cp)}
            ctx = "script" if "script" in cs else ("math" if "math" in cs else "text")
            r =self.table.lookup(pc, cc, pp.key, cp.key, ctx, min(pp.scale, cp.scale))
            ink = self.jitter.gap(r.value, pc, cc)
            src = r.source
        return GapResult(self._to_box(ink, pp, prec, cp, crec, pc, cc), ink, src, pc, cc)

    def word_gap(self, pp, prec, pc: str, cp, crec, cc: str, em: float = 1.0) -> GapResult:
        """Пробіл між словами (em — у пробілах: «\\,» = 0,5 тощо)."""
        ink = max(0.0, self.jitter.word(self.cfg["word"] * em))
        if pp is None:
            return GapResult(ink, ink, "word", pc, cc)
        return GapResult(self._to_box(ink, pp, prec, cp, crec, pc, cc), ink, "word", pc, cc)

    def word(self, em: float = 1.0) -> float:
        """Пробіл без знання сусідів (між частинами рядка @center/@right) — між рамками."""
        return self.cfg["word"] * em

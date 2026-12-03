"""⑥ Box-модель формули: лише дані (без зображень).

Координати — кроки лінії, x праворуч від лівого краю боксу, y ВГОРУ від базової лінії боксу.
  GlyphItem   гліф: запис, положення його базової лінії, масштаб (sx, sy — для дужок, що ростуть по висоті)
  StrokeItem  штрих рукою: ламана/крива (риска дробу, лінії таблиці), товщина, щільність
  SegmentItem шматок вашого гліфа-лінії як є (дах кореня): обрізаний уздовж осі entry→exit, повернутий, з
              плавними кінцями; без розтягування (масштаб — як у гліфів)
  JoinItem    стик між шматками: крива з товщиною й щільністю від кінця одного шматка до початку наступного
              (малюється так само, як лінія з'єднання літер ③)
  Box         w — ширина; h — висота над базовою; d — глибина під базовою; items
Конструкції (builders/) складають бокси з менших боксів: add(child, dx, dy).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class GlyphItem:
    rec: object                    # GlyphRec
    x: float                       # лівий край кропу гліфа
    y: float                       # базова лінія гліфа (над базовою лінією боксу)
    sx: float = 1.0                # масштаб по x (1 — як у рядку тексту)
    sy: float = 1.0                # масштаб по y (≠ sx — розтягнута дужка)
    edge_px: float | None = None   # своя ширина краю (роздільна здатність) для цього гліфа; None — загальна
    role: str = ""                 # для налагодження/тестів: num, den, sup, sub, radical, fence…
    texture: object = None         # grain.Texture — своя текстура (⑥ знак «√»); None — авто

    def moved(self, dx: float, dy: float) -> "GlyphItem":
        return replace(self, x=self.x + dx, y=self.y + dy)

    @property
    def width(self) -> float:
        return self.rec.w_px / self.rec.step_px * self.sx

    @property
    def top(self) -> float:
        return self.y + self.rec.baseline_px / self.rec.step_px * self.sy

    @property
    def bottom(self) -> float:
        return self.y - (self.rec.h_px - self.rec.baseline_px) / self.rec.step_px * self.sy


@dataclass(frozen=True)
class StrokeItem:
    pts: tuple                     # ((x, y), …) — кроки, y вгору
    width: float                   # товщина (кроки)
    density: float = 0.9           # щільність чорнила (альфа до кривої щільності)
    kind: str = "line"             # frac, box, sqrt (дах без ліній у бібліотеці) …
    edge_px: float | None = None

    def moved(self, dx: float, dy: float) -> "StrokeItem":
        return replace(self, pts=tuple((x + dx, y + dy) for x, y in self.pts))


@dataclass(frozen=True)
class SegmentItem:
    """Шматок гліфа-лінії (px гліфа: entry — початок осі, axis — одиничний напрямок entry→exit, y вниз).
    Точка entry стоїть у (x, y) боксу, вісь — під кутом angle (рад, y вгору). Видима частина — від u0 до u1
    px уздовж осі; fade_in/fade_out — довжина плавного згасання на кінцях (px гліфа).
    pts/width — середня лінія видимої частини (кроки боксу) і товщина: для меж і профілю чорнила."""
    rec: object
    entry: tuple
    axis: tuple
    x: float
    y: float
    angle: float
    scale: float
    u0: float
    u1: float
    fade_in: float
    fade_out: float
    pts: tuple
    width: float
    density: float = 1.0
    edge_px: float | None = None
    kind: str = "roof"
    texture: object = None         # grain.Texture — своя текстура (⑥ дах трохи гладший); None — як скан
    curves: tuple = ("smooth", "smooth")   # форма згасання на початку / в кінці: smooth (smoothstep) | power
                                           #   (рівнопотужний перехід — два шматки внахлест без провалу)

    def moved(self, dx: float, dy: float) -> "SegmentItem":
        return replace(self, x=self.x + dx, y=self.y + dy, pts=tuple((x + dx, y + dy) for x, y in self.pts))


@dataclass(frozen=True)
class JoinItem:
    """Стик: крива pts (кроки, y вгору); товщина w0 → w1 (кроки), щільність d0 → d1 (до кривої щільності).
    fade0/fade1 — довжина плавного наростання на початку / згасання в кінці (кроки): назустріч згасанню
    шматків, які стик перекриває."""
    pts: tuple
    w0: float
    w1: float
    d0: float
    d1: float
    fade0: float = 0.0
    fade1: float = 0.0
    kind: str = "roof_join"

    @property
    def width(self) -> float:
        return max(self.w0, self.w1)

    def moved(self, dx: float, dy: float) -> "JoinItem":
        return replace(self, pts=tuple((x + dx, y + dy) for x, y in self.pts))


@dataclass
class Box:
    w: float = 0.0
    h: float = 0.0
    d: float = 0.0
    items: list = field(default_factory=list)
    kind: str = "hlist"

    def add(self, child: "Box", dx: float, dy: float) -> None:
        """Вставити дочірній бокс: його базова лінія — на висоті dy, лівий край — на dx."""
        self.items += [it.moved(dx, dy) for it in child.items]
        self.h = max(self.h, child.h + dy)
        self.d = max(self.d, child.d - dy)
        self.w = max(self.w, dx + child.w)

    def glyphs(self, role: str | None = None) -> list[GlyphItem]:
        return [i for i in self.items if isinstance(i, GlyphItem) and (role is None or i.role == role)]

    def strokes(self, kind: str | None = None) -> list[StrokeItem]:
        return [i for i in self.items if isinstance(i, StrokeItem) and (kind is None or i.kind == kind)]

    def segments(self) -> list[SegmentItem]:
        return [i for i in self.items if isinstance(i, SegmentItem)]

    def joins(self) -> list[JoinItem]:
        return [i for i in self.items if isinstance(i, JoinItem)]

    def tag(self, role: str) -> "Box":
        """Позначити всі гліфи роллю (для перевірок: num, den, sup …), якщо ще не позначені."""
        self.items = [replace(i, role=role) if isinstance(i, GlyphItem) and not i.role else i for i in self.items]
        return self

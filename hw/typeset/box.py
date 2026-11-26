"""⑥ Box-модель формули: лише дані (без зображень).

Координати — кроки лінії, x праворуч від лівого краю боксу, y ВГОРУ від базової лінії боксу.
  GlyphItem   гліф: запис, положення його базової лінії, масштаб (sx, sy — для дужок, що ростуть по висоті)
  StrokeItem  штрих рукою: ламана/крива (риска дробу, дах кореня, лінії таблиці), товщина, щільність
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
    kind: str = "line"             # frac, sqrt, table, box …
    edge_px: float | None = None

    def moved(self, dx: float, dy: float) -> "StrokeItem":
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

    def tag(self, role: str) -> "Box":
        """Позначити всі гліфи роллю (для перевірок: num, den, sup …), якщо ще не позначені."""
        self.items = [replace(i, role=role) if isinstance(i, GlyphItem) and not i.role else i for i in self.items]
        return self

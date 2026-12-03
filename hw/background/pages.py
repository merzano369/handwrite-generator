"""Набір фонів: який фон отримує сторінка N.

Фони ділять на два стоси за боком пружини (поле spiral_side у <фон>.json):
  left  — пружина ліворуч (лицьовий бік аркуша) → непарні сторінки 1, 3, 5, …
  right — пружина праворуч (зворот)            → парні сторінки 2, 4, 6, …
Сторінки чергують стоси, а в кожному стосі фони йдуть по черзі в порядку імен файлів (номерів фото),
по колу: стор. 1 → left[0], стор. 2 → right[0], стор. 3 → left[1], … Жодного випадку.

Конфіг — розділ backgrounds у config/paths.yaml (BackgroundSet.DEFAULTS).
"""
from __future__ import annotations

import glob
import json
import os

from .geom import PageGeom

SIDES = ("left", "right")


class BackgroundSet:
    DEFAULTS = {
        "dir": "inputs/backgrounds",   # каталог з <фон>.json (результат python -m hw backgrounds analyze)
        "files": "auto",               # auto — усі <фон>.json каталогу за іменем; або список імен без .json
        "start": 0,                    # з якого за порядком фону кожного стосу почати (зсув по колу)
    }

    def __init__(self, left: list, right: list, start: int = 0):
        if not left or not right:
            raise ValueError(f"потрібен хоча б один фон з пружиною ліворуч і праворуч (є: {len(left)} / {len(right)})")
        self.stacks = {"left": list(left), "right": list(right)}
        self.start = int(start)

    # ------------------------------------------------------------ створення ----
    @classmethod
    def from_cfg(cls, cfg: dict) -> "BackgroundSet":
        from ..core import config as C
        cfg = dict(cls.DEFAULTS, **(cfg or {}))
        d = C.abspath(cfg["dir"])
        if cfg["files"] == "auto":
            paths = sorted(p for p in glob.glob(os.path.join(d, "*.json")))
        else:
            paths = [os.path.join(d, f"{name}.json") for name in cfg["files"]]
        stacks = {s: [] for s in SIDES}
        for p in paths:
            side = cls.side_of(p)
            if side is not None:
                stacks[side].append(PageGeom(p))
        return cls(stacks["left"], stacks["right"], cfg["start"])

    @classmethod
    def pair(cls, odd, even) -> "BackgroundSet":
        """Один фон на непарні й один на парні сторінки (прев'ю, тести, рівні лінії на білому)."""
        return cls([odd], [even])

    @staticmethod
    def side_of(json_path: str) -> str | None:
        """Бік пружини з <фон>.json; None — файл не геометрія фону (немає lines/spiral_side)."""
        with open(json_path, encoding="utf-8") as fh:
            info = json.load(fh)
        if not isinstance(info, dict) or "lines" not in info or info.get("spiral_side") not in SIDES:
            return None
        return info["spiral_side"]

    # --------------------------------------------------------------- вибір ----
    @staticmethod
    def side_for_page(n: int) -> str:
        return "left" if n % 2 else "right"

    def for_page(self, n: int):
        """Фон сторінки n (з 1)."""
        stack = self.stacks[self.side_for_page(n)]
        return stack[((n - 1) // 2 + self.start) % len(stack)]

    def all(self) -> list:
        """Усі різні фони (для підготовки профілів), у порядку чергування сторінок."""
        out, seen = [], set()
        L, R = self.stacks["left"], self.stacks["right"]
        for i in range(max(len(L), len(R))):
            for st in (L, R):
                if i < len(st) and id(st[i]) not in seen:
                    seen.add(id(st[i]))
                    out.append(st[i])
        return out

    def items(self):
        """(назва фону, геометрія) — назва з імені файлу фото."""
        for g in self.all():
            path = getattr(g, "image_path", None)
            yield (os.path.splitext(os.path.basename(path))[0] if path else f"flat{id(g)}"), g

    def __len__(self) -> int:
        return len(self.all())


def as_background_set(geoms) -> BackgroundSet:
    """BackgroundSet як є; старий словник {"odd": g, "even": g} — пара фонів."""
    if isinstance(geoms, BackgroundSet):
        return geoms
    if isinstance(geoms, dict) and set(geoms) == {"odd", "even"}:
        return BackgroundSet.pair(geoms["odd"], geoms["even"])
    raise TypeError(f"очікується BackgroundSet або {{'odd': …, 'even': …}}, отримано {type(geoms).__name__}")

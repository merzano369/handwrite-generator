"""③ З'єднання малих українських літер: правила (що з чим) і геометрія лінії.

Позиції гліфів НЕ змінюються — їх визначає модуль відступів. Тут лише:
  * cursive_pair — чи пара взагалі «прописна» (дві малі українські літери тексту поспіль);
  * Joiner.decide — з'єднувати цю пару чи ні (таблиця літер, точки гліфів, випадковий відрив);
  * join_curve — крива Безьє від виходу лівого гліфа до входу правого (px сторінки).
Вигляд лінії (товщина, щільність, текстура) — модуль stroke.py.
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..glyphs.library import Anchor, GlyphRec
from ..markup.inline import Piece
from .anchors import CYR_LOWER
from .stroke import DEFAULTS as STROKE_DEFAULTS

DEFAULTS = {
    "enabled": True,
    "lift_chance": 0.05,        # загальний шанс НЕ з'єднувати пару (якщо літери немає в таблиці)
    "tension": 0.4,             # плавність кривої (частка відстані для дотичних)
    "top_entry_angle": 60,      # кут підходу лінії до верхньої точки входу (градуси від горизонталі)
    "exit_angle": 25,           # типовий кут виходу, якщо напрямок хвостика невідомий (градуси вгору)
    "tail_entry_angle": 20,     # типовий кут підходу до входу-хвостика, якщо напрямок невідомий
    "exit_min_angle": -35,
    "top_exit_max_angle": 0,    # верхній вихід (о, в, б, ю) не піднімається вище горизонталі — без «горбів»      # хвостик униз сильніше за це — лінія все одно йде не нижче (градуси)
    "letters": {},              # таблиця літер: entry/exit/lift (див. config/joins.yaml)
    "stroke": STROKE_DEFAULTS,  # вигляд лінії — див. stroke.py
}


def cursive_pair(prev: Piece | None, cur: Piece | None) -> bool:
    """Дві малі українські літери тексту поспіль (не формула, не індекс, не слово з банку)."""
    if prev is None or cur is None:
        return False
    for p in (prev, cur):
        if p.math or p.scale != 1.0 or p.dy != 0.0 or len(p.key) != 1 or p.key not in CYR_LOWER:
            return False
    return True


class Joiner:
    def __init__(self, cfg: dict, rng: random.Random):
        self.cfg = cfg
        self.rng = rng
        self.letters = cfg.get("letters") or {}

    @property
    def enabled(self) -> bool:
        return bool(self.cfg["enabled"])

    def letters_pair(self, prev: Piece | None, cur: Piece | None) -> bool:
        return self.enabled and cursive_pair(prev, cur)

    def decide(self, prev: Piece, prev_rec: GlyphRec | None, cur: Piece, cur_rec: GlyphRec | None) -> bool:
        """З'єднувати пару? Випадковий відрив тягнеться для кожної прописної пари (потік «joins»),
        тому рішення не залежать від відступів і переносів."""
        if not self.letters_pair(prev, cur):
            return False
        rule = self.letters.get(prev.key, {})
        lift = float(rule.get("lift", self.cfg["lift_chance"]))
        roll = self.rng.random()
        if rule.get("exit") == "none" or self.letters.get(cur.key, {}).get("entry") == "none":
            return False
        if prev_rec is None or cur_rec is None or prev_rec.exit is None or cur_rec.entry is None:
            return False
        if not (prev_rec.join_out and cur_rec.join_in):
            return False
        return roll >= lift


# ----------------------------------------------------------------- геометрія ----

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _elev(v) -> float:
    """Кут над горизонталлю (градуси), y сторінки вниз."""
    return math.degrees(math.atan2(-v[1], v[0]))


def _from_elev(deg: float):
    r = math.radians(deg)
    return np.array([math.cos(r), -math.sin(r)])


def map_point(M: np.ndarray, a: Anchor):
    return M[:, :2] @ np.array([a.x, a.y]) + M[:, 2]


def map_dir(M: np.ndarray, d):
    return _unit(M[:, :2] @ np.asarray(d, float))


def tangents(M_out: np.ndarray, ex: Anchor, M_in: np.ndarray, en: Anchor, cfg: dict, line_angle: float = 0.0):
    """Напрямки руху на початку (з виходу) й у кінці (у вхід) лінії, px сторінки.

    Вихід продовжує хвостик (назовні), але не круто вниз; вхід — проти напрямку хвостика входу
    (рука рухається у літеру). Верхній вхід — під top_entry_angle."""
    tilt = math.degrees(line_angle)
    if ex.dir is not None:
        t0 = map_dir(M_out, ex.dir)
        e = _elev(t0)
        if t0[0] <= 0.05:                                  # хвостик назад/вертикально — типовий вихід
            e = cfg["exit_angle"] + (-tilt)
        e = min(max(e, cfg["exit_min_angle"] - tilt), (cfg["top_exit_max_angle"] if ex.kind == "top" else 80) - tilt)
        t0 = _from_elev(e)
    else:
        t0 = _from_elev((0.0 if ex.kind == "top" else cfg["exit_angle"]) - tilt)
    if en.kind == "top" and ex.kind == "top":
        t1 = _from_elev(-15 - tilt)                       # верх → верх: майже горизонтально, трохи вниз у штрих
    elif en.kind == "top":
        t1 = _from_elev(cfg["top_entry_angle"] - tilt)
    elif en.dir is not None:
        t1 = -map_dir(M_in, en.dir)
        e = _elev(t1)
        if t1[0] <= 0.05:
            e = cfg["tail_entry_angle"] - tilt
        e = min(max(e, -30 - tilt), 80 - tilt)
        t1 = _from_elev(e)
    else:
        t1 = _from_elev(cfg["tail_entry_angle"] - tilt)
    return t0, t1


def entry_for(prev_rec: GlyphRec, cur_rec: GlyphRec) -> Anchor:
    """Куди входить лінія: після верхнього виходу — у верх першого штриха (якщо є), інакше — звичайний вхід."""
    if prev_rec.exit is not None and prev_rec.exit.kind == "top" and cur_rec.entry is not None             and cur_rec.entry.kind == "tail" and cur_rec.entry_top is not None:
        return cur_rec.entry_top
    return cur_rec.entry


def join_curve(M_out: np.ndarray, ex: Anchor, M_in: np.ndarray, en: Anchor, cfg: dict,
               line_angle: float = 0.0, n: int | None = None) -> np.ndarray:
    """Кубічна крива Безьє вихід → вхід (px сторінки), N×2. Кінці точно в точках гліфів."""
    p0, p3 = map_point(M_out, ex), map_point(M_in, en)
    t0, t1 = tangents(M_out, ex, M_in, en, cfg, line_angle)
    return bezier(p0, t0, p3, t1, cfg["tension"], n)


def bezier(p0, t0, p3, t1, tension: float, n: int | None = None, per_unit: float = 1.5) -> np.ndarray:
    """Кубічна крива Безьє p0 → p3 з дотичними t0 (вихід) і t1 (вхід); довжина дотичних — tension × відстань.
    n — кількість точок (типово per_unit на одиницю відстані, не менше 8). Спільна для ③ з'єднань літер і
    ⑥ стиків шматків даху кореня."""
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    d = float(np.linalg.norm(p3 - p0))
    if d < 1e-6:
        return np.array([p0, p3])
    k = tension * d
    p1, p2 = p0 + np.asarray(t0, float) * k, p3 - np.asarray(t1, float) * k
    n = n or max(8, int(d * per_unit))
    t = np.linspace(0.0, 1.0, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3

"""Тести 6.2a: чорнило рядків не налазить одне на одне, не виходить за робочу зону (layout/collide.py).

Результат перевіряє НЕЗАЛЕЖНА перевірка справжнім рендером (layout/audit.py), а не той код, що ставить рядки.
Кожен випадок має контроль: без перевірки зіткнення справді є (інакше тест нічого б не довів).
"""
from __future__ import annotations

import copy
import glob
import os
import random

import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.glyphs.library import VariantPicker
from hw.layout import simple as LS
from hw.layout.audit import audit, audit_page
from hw.layout.collide import ASC, BODY, TAIL, TEXT, InkChecker, LineFootprint, Verdict
from hw.markup.inline import parse_line
from hw.core.config import ROOT
from hw.pipeline import Setup, collect

W, H, STEP, TOP = 2400, 1400, 100, 150


@pytest.fixture(scope="module")
def S():
    return Setup(11)


def layout_cfg(S, ts=1.0, **over):
    cfg = copy.deepcopy(S.cfg["layout"])
    cfg.update(header_title="", header_margin="", text_scale=ts)
    cfg["tall_lines"]["enabled"] = False          # контроль — без жодного правила місця
    cfg["collide"].update(over)
    return cfg


def run(S, lines, ts=1.0, check=True, seed=1, n=10, zone_y=None, **over):
    """Верстка рядків на рівній сторінці → (верстка, звіти незалежної перевірки)."""
    g = FlatGeom(W, H, STEP, TOP, n, 60, W - 60, zone_y=zone_y)
    cfg = layout_cfg(S, ts, **over)
    ch = InkChecker(cfg["collide"], S.lib, S.spacer.profiles, ts, S.joins) if check else None
    L = LS.Layout(VariantPicker(S.lib, random.Random(seed)), S.spacer, cfg, {"odd": g, "even": g},
                  S.lib.bank_words(), S.joiner, S.typesetter, ch)
    for s in lines:
        L.add_line(parse_line(s, S.lib.bank_words(), True))
    xh = ch.x_height if ch else InkChecker(cfg["collide"], S.lib, S.spacer.profiles, ts).x_height
    reps = [audit_page(p, S.raster, ts, xh, S.joins, S.typeset, band=cfg["collide"]["min_gap"]) for p in L.pages]
    return L, reps


def lines_of(L, page=0):
    return sorted({p.line for p in L.pages[page].placed})


def clashes(reps):
    return sum(len(r.clashes) for r in reps)


def touches(reps):
    return sum(n for r in reps for _, _, n in r.touches)


TAILS = "у у у у у у у у у у у у у у"
TALL = "Б Б Б Б Б Б Б Б Б Б Б Б Б Б"
ROUND = "о о о о о о о о о о о о о о"
FRACS = r"$\frac{1}{2} \frac{1}{2} \frac{1}{2} \frac{1}{2} \frac{1}{2}$"


# ------------------------------------------------------------ правило хвоста ----
def test_tail_on_tall_letter_changes_nothing(S):
    """Правило автора: хвіст «у» на високій «Б» рядка нижче — рядок лишається на своїй лінії."""
    seen_touch = 0
    for seed in (1, 2, 3):
        L, reps = run(S, [TAILS, TALL], seed=seed)
        assert lines_of(L) == [0, 1], seed
        assert clashes(reps) == 0, seed
        seen_touch += touches(reps)
    assert seen_touch > 0                                        # хвости справді торкаються «Б»


def test_tail_touch_forbidden_by_config_moves_line(S):
    for seed in (1, 2, 3):
        _, raw = run(S, [TAILS, TALL], check=False, seed=seed)
        if touches(raw):
            L, reps = run(S, [TAILS, TALL], seed=seed, allow_tail_touch=False)
            assert lines_of(L) == [0, 2] and clashes(reps) == 0 and touches(reps) == 0
            return
    pytest.fail("жоден seed не дав дотику — контроль не спрацював")


def test_tail_into_round_letter_moves_line(S):
    """Хвіст влазить у тіло «о» (більший почерк) — це зіткнення: рядок нижче на лінію."""
    _, raw = run(S, [TAILS, ROUND], ts=1.2, check=False)
    assert clashes(raw) >= 1                                     # контроль
    L, reps = run(S, [TAILS, ROUND], ts=1.2)
    assert lines_of(L) == [0, 2] and clashes(reps) == 0


def test_text_over_fraction_is_strict(S):
    _, raw = run(S, [TAILS, FRACS], ts=1.1, check=False)
    assert clashes(raw) >= 1
    L, reps = run(S, [TAILS, FRACS], ts=1.1)
    assert lines_of(L)[1] >= 2 and clashes(reps) == 0


def test_plain_text_lines_not_skipped(S):
    """Звичайний текст без зіткнень — лінія за лінією, без пропусків."""
    lines = ["мама ми нема", "сон ане вона", "ми нема сам"]                # без хвостів: налазити нічому
    _, raw = run(S, lines, check=False)
    assert clashes(raw) == 0                                                # контроль
    L, reps = run(S, lines)
    assert lines_of(L) == [0, 1, 2] and clashes(reps) == 0


# ------------------------------------------------------------- межі сторінки ----
def test_ink_below_zone_goes_to_next_page(S):
    """Хвости на останній лінії виходять за низ робочої зони — рядок переходить на нову сторінку."""
    n = 5
    zone = (0, TOP + (n - 1) * STEP + 0.15 * STEP)               # під останньою лінією — лише 0,15 кроку
    lines = ["мама", "ми", "сон", "нема", TAILS]
    _, raw = run(S, lines, check=False, n=n, zone_y=zone)
    assert sum(r.outside_px for r in raw) > 0                    # контроль: хвости під зоною
    L, reps = run(S, lines, n=n, zone_y=zone)
    assert len(L.pages) == 2
    assert lines_of(L, 0) == [0, 1, 2, 3] and lines_of(L, 1) == [0]
    assert all(r.outside_px == 0 for r in reps) and clashes(reps) == 0


def test_formula_taller_than_page_warns_and_stops(S):
    """Не влазить ніде (зона нижча за рядок) — без нескінченного перенесення: попередження в консолі."""
    zone = (TOP - 0.2 * STEP, TOP + 0.1 * STEP)
    L, _ = run(S, [TAILS], zone_y=zone, n=3)
    assert any("не вдалося виправити" in w for w in L.warnings)
    assert len(L.pages) <= 2


def test_tall_formula_above_zone_moves_down(S):
    zone = (TOP - 0.5 * STEP, H)                                  # над першою лінією — лише пів кроку
    _, raw = run(S, [FRACS], check=False, zone_y=zone)
    assert sum(r.outside_px for r in raw) > 0
    L, reps = run(S, [FRACS], zone_y=zone)
    assert lines_of(L)[0] >= 1 and all(r.outside_px == 0 for r in reps)


def test_margin_label_exempt_from_zone(S):
    ch = InkChecker(S.cfg["layout"]["collide"], S.lib, S.spacer.profiles, 1.0)
    g = FlatGeom(W, H, STEP, TOP, 10, 60, W - 60, zone_y=(0, H))
    x = np.array([10.0, 20.0])                                   # ліворуч від зони (x0 = 60)
    y = np.array([200.0, 210.0])
    assert ch.zone_verdict(g, x, y, np.array([True, True])).ok
    v = ch.zone_verdict(g, x, y, np.array([False, False]))
    assert not v.ok and v.reason == "side"
    assert ch.zone_verdict(FlatGeom(W, H, STEP, TOP, 10), x, y, np.array([False, False])).ok   # зони немає


# --------------------------------------------------------------- відбиток ----
def fp(cells: dict, step=100.0, cell=3):
    """Синтетичний відбиток: {(рядок, стовпчик): вид}."""
    ys = np.array([r * cell + 1.0 for r, _ in cells])
    xs = np.array([c * cell + 1.0 for _, c in cells])
    return LineFootprint(xs, ys, np.array(list(cells.values()), np.int8), cell, step)


def test_clash_rule_units(S):
    ch = InkChecker(S.cfg["layout"]["collide"], S.lib, S.spacer.profiles, 1.0)
    tail = fp({(10, 5): TAIL})
    assert ch.clash(tail, fp({(10, 5): ASC})) == (False, 1)              # хвіст на високій частині — можна
    assert ch.clash(tail, fp({(10, 5): TEXT}))[0]                        # хвіст у тілі літери — ні
    assert not ch.clash(tail, fp({(11, 5): TEXT}))[0]                    # текст поруч без налазення — можна
    assert ch.clash(fp({(10, 5): TEXT}), fp({(10, 5): ASC}))[0]          # тіло на високій частині — ні
    assert ch.clash(tail, fp({(11, 5): BODY}))[0]                        # біля формули — запас min_gap
    assert not ch.clash(tail, fp({(40, 5): BODY}))[0]                    # формула далеко — можна
    assert ch.clash(fp({(10, 5): BODY}), fp({(11, 6): TEXT}))[0]
    strict = InkChecker(dict(S.cfg["layout"]["collide"], allow_tail_touch=False), S.lib, S.spacer.profiles, 1.0)
    assert strict.clash(tail, fp({(10, 5): ASC}))[0]
    deep = InkChecker(dict(S.cfg["layout"]["collide"], tail_touch_max=0.05), S.lib, S.spacer.profiles, 1.0)
    col = {(r, 5): TAIL for r in range(10, 16)}                           # 6 клітинок × 3 px = 18 px > 5 px
    assert deep.clash(fp(col), fp({k: ASC for k in col}))[0]             # глибший за tail_touch_max
    assert not deep.clash(fp({(10, 5): TAIL}), fp({(10, 5): ASC}))[0]   # 3 px ≤ 5 px


def test_footprint_covers_rendered_ink(S):
    """Відбиток (точки альфи через матриці рендеру) накриває справжнє чорнило рядка, а не значно більше."""
    import cv2
    from hw.layout.audit import _layer
    files = sorted(glob.glob(os.path.join(ROOT, "solutions", "*.txt")))[:1]
    L = S.compose(files)
    page = L.pages[0]
    ch = InkChecker(S.cfg["layout"]["collide"], S.lib, S.spacer.profiles, S.cfg["layout"]["text_scale"], S.joins)
    shape = (page.geom.H, page.geom.W)
    for line in sorted({p.line for p in page.placed})[:6]:
        own = [p for p in page.placed if p.line == line]
        ink = _layer(page, own, S.raster, S.cfg["layout"]["text_scale"], shape, S.joins, S.typeset) > 0.3
        f, _ = ch.footprint(page, line, own)
        cells = np.zeros(((shape[0] + 2) // 3 + 1, (shape[1] + 2) // 3 + 1), bool)
        cells[f.r0:f.r0 + f.ink.shape[0], f.c0:f.c0 + f.ink.shape[1]] = f.ink
        near = cv2.dilate(cells.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(ink)
        recall = near[ys // 3, xs // 3].mean()
        assert recall >= 0.99, (line, recall)                           # чорнило — у відбитку
        ink_cells = np.zeros_like(cells)
        ink_cells[ys // 3, xs // 3] = True
        ink_near = cv2.dilate(ink_cells.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        precision = ink_near[cells].mean()
        assert precision >= 0.9, (line, precision)                       # і не набагато більше


def test_x_height_measured(S):
    ch = InkChecker(S.cfg["layout"]["collide"], S.lib, S.spacer.profiles, 1.0)
    assert 0.3 < ch.x_height < 0.7


def test_checker_switch(S):
    assert S.make_checker() is not None
    off = Setup(11, sets=["layout.collide.enabled=false"])
    assert off.make_checker() is None


# -------------------------------------------------------- сторінки розв'язків ----
def test_solution_pages_clean(S):
    """Сторінки з розв'язків (перші 3 файли): незалежна перевірка — 0 зіткнень, 0 чорнила поза зоною.
    Контроль: стара верстка (просте правило tall_lines) на тих самих файлах мала зіткнення."""
    files = collect([os.path.join(ROOT, "solutions")])[:3]
    reps = audit(S.compose(files), S)
    assert all(r.ok for r in reps), [(r.number, r.clashes, r.outside_px) for r in reps if not r.ok]
    old = Setup(11, sets=["layout.collide.enabled=false"])
    assert sum(len(r.clashes) for r in audit(old.compose(files), old)) >= 1

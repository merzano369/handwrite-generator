"""Тести: високі знаки (∫, ∑, риска підстановки) стоять за базовою лінією гліфа з редактора (typeset.<знак>.bottom
= glyph) зі зсувом shift; раніше низ був зашитий числом −0,25 і знак сповзав під лінію.

Очікуване положення: низ чорнила гліфа відносно ЙОГО базової лінії (як поставлено в редакторі), у пропорції до
висоти знака (size: natural — знак як написаний, пропорція 1; fixed — під fixed.height). Контроль: зі старим
числом bottom = −0,25 знак справді стоїть на чверть кроку нижче.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.layout import simple as LS
from hw.layout.simple import Page
from hw.markup.inline import parse_line
from hw.pipeline import Setup
from hw.render.page import ink_layer
from hw.typeset.box import GlyphItem
from hw.typeset.tall import ink_rows

B = chr(92)
TOL = 0.03                     # кроки
CASES = {                      # розділ конфігу → (формула, роль знака)
    "int": ("$x" + B + "int_{0}^{1}x" + B + ",dx$", "int"),
    "int_bare": ("$x" + B + "int x" + B + ",dx$", "int"),
    "subst": ("$x" + B + "Big|_{0}^{1}$", "subst"),   # невисокий вираз: риска не росте (ріст — test_tall_ladder)
    "sum": ("$x" + B + "sum x_ip_i$", "sum"),
}


def setup(*sets):
    return Setup(42, sets=list(sets))


def sign_of(S, src, role):
    """(GlyphItem знака, бокс конструкції) з першої формули рядка."""
    for a in S.typesetter.atoms(src.strip("$")):
        box = getattr(a, "box", None)
        if box is None:
            continue
        stack = [(box, 0.0)]
        while stack:
            b, oy = stack.pop()
            for it in b.items:
                if isinstance(it, GlyphItem) and it.role == role:
                    return it, box
                if hasattr(it, "items"):
                    stack.append((it, oy))
    raise LookupError(role)


def ink_bottom(S, it) -> float:
    """Низ чорнила знака над базовою лінією рядка (кроки) — з боксу (у боксі верхнього рівня знак без зсуву).
    Знак тут не має рости під вираз (size natural): інакше він стоїть на виразі, а не за редактором."""
    assert "~vs" not in it.rec.id and it.sy == pytest.approx(it.sx), it.rec.id
    return it.y + ink_rows(S.lib, it.rec)[1] * it.sy


def editor_rec(S, it):
    """Гліф із бібліотеки (як у редакторі), з якого зроблено знак (розтягнутий — віртуальний, origin — його джерело)."""
    gid = it.rec.origin or it.rec.id
    rec = next((r for r in S.lib.variants(it.rec.key) if r.id == gid), None)
    assert rec is not None, gid
    return rec


def scale_of(S, section, rec) -> float:
    """У скільки разів знак більший за гліф з редактора: size natural — 1 (як написаний); fixed — під fixed.height."""
    c = S.cfg["typeset"][section]
    if c["size"] == "natural":
        return 1.0
    top, bot = ink_rows(S.lib, rec)
    return c["fixed"]["height"] / (top - bot)


def expected(S, section, it) -> float:
    """Як стоїть гліф за своєю базовою лінією з редактора, у пропорції до висоти знака."""
    c = S.cfg["typeset"][section]
    rec = editor_rec(S, it)
    return ink_rows(S.lib, rec)[1] * scale_of(S, section, rec) + c["shift"]


@pytest.fixture(scope="module")
def S():
    return setup()


@pytest.mark.parametrize("case", list(CASES))
def test_sign_sits_on_editor_baseline(S, case):
    src, role = CASES[case]
    section = role
    it, _ = sign_of(S, src, role)
    assert abs(ink_bottom(S, it) - expected(S, section, it)) <= TOL
    old = setup(f"typeset.{section}.bottom=-0.25")                       # контроль: як було
    it0, _ = sign_of(old, src, role)
    assert abs(ink_bottom(old, it0) - (-0.25)) <= TOL
    # різниця з «як було» — рівно відстань від −0,25 до положення за редактором (знак не сповзає під лінію)
    assert abs((ink_bottom(S, it) - ink_bottom(old, it0)) - (expected(S, section, it) + 0.25)) <= 2 * TOL


def test_rendered_page_matches(S):
    """Справжній рендер: низ чорнила ∫ і риски підстановки на сторінці — там, де задумано (і не під лінією)."""
    STEP = 118.0
    g = FlatGeom(3000, 900, STEP, 300, 4, 60, 2900)
    cfg = dict(copy.deepcopy(S.cfg["layout"]), header_title="", header_margin="")
    for case in ("int", "subst"):
        src, role = CASES[case]
        L = LS.Layout(S.picker, S.spacer, cfg, {"odd": g, "even": g}, S.lib.bank_words(), S.joiner, S.typesetter)
        L.add_line(parse_line(src, S.lib.bank_words(), True))
        pl = next(p for p in L.page.placed if hasattr(p.box.piece, "box"))
        it, box = None, pl.box.piece.box
        it = next(x for x in box.items if isinstance(x, GlyphItem) and x.role == role) if any(
            isinstance(x, GlyphItem) and x.role == role for x in box.items) else None
        if it is None:                                                   # знак — у вкладеному боксі
            inner = next(x for x in box.items if hasattr(x, "items"))
            it = next(x for x in inner.items if isinstance(x, GlyphItem) and x.role == role)
        sub = copy.copy(pl.box.piece)
        sub.box = copy.copy(box)
        sub.box.items = [x for x in box.items if x is it or (hasattr(x, "items") and it in x.items)]
        one = Page(1, g, [type(pl)(pl.line, pl.x, type(pl.box)(sub, None, 0.0, pl.box.w))])
        A = ink_layer(one, S.raster, 1.0, (g.H, g.W), S.joins, S.typeset)
        y1 = np.nonzero((A > 0.3).any(1))[0].max()
        low = (g.y(pl.line, 0) - y1 - 1) / STEP
        assert abs(low - expected(S, role, it)) <= TOL, (case, low)
        # не на чверть кроку під лінією (стара помилка: −0,25). Точне місце — за редактором (рядок вище): size
        # natural — знак як написаний, тож і хвостик ∫ під лінією такий, як у гліфа з редактора (≈ −0,08)
        assert low > -0.25 / 2


@pytest.mark.parametrize("case", ["int", "subst", "sum"])
def test_shift_moves_sign_and_limits(case):
    """shift: + вгору / − вниз рівно на задане; межі (0, 1) — разом зі знаком; за замовчуванням 0."""
    src, role = CASES[case]
    S0 = setup()
    assert S0.cfg["typeset"][role]["shift"] == 0.0
    S1 = setup(f"typeset.{role}.shift=0.1")
    S2 = setup(f"typeset.{role}.shift=-0.1")
    it0, b0 = sign_of(S0, src, role)
    it1, b1 = sign_of(S1, src, role)
    it2, b2 = sign_of(S2, src, role)
    assert abs((ink_bottom(S1, it1) - ink_bottom(S0, it0)) - 0.1) <= 0.01
    assert abs((ink_bottom(S2, it2) - ink_bottom(S0, it0)) + 0.1) <= 0.01
    sub0 = [x for x in b0.items if hasattr(x, "items") and any(getattr(g, "role", "") == "sub" for g in x.items)]
    sub1 = [x for x in b1.items if hasattr(x, "items") and any(getattr(g, "role", "") == "sub" for g in x.items)]
    if sub0:
        y0 = min(g.y for g in sub0[0].items)
        y1 = min(g.y for g in sub1[0].items)
        assert abs((y1 - y0) - 0.1) <= 0.02                              # межа піднялась разом зі знаком


def test_follows_editor_baseline_change():
    """Зсунули базову лінію гліфа (як у редакторі) — знак на сторінці зсунувся відповідно (той самий варіант)."""
    S = setup()
    src, role = CASES["int"]
    rec = S.lib.variants("∫")[0]
    pick = S.typesetter.pick
    d = 0.2                                                              # частка кроку гліфа

    def fixed(r):
        return lambda key, quiet=False: r if key == "∫" else pick(key, quiet)
    S.typesetter.pick = fixed(rec)
    it0, _ = sign_of(S, src, role)
    S.typesetter.pick = fixed(replace(rec, baseline_px=rec.baseline_px - d * rec.step_px))   # лінія вище на 0,2 →
    it1, _ = sign_of(S, src, role)                                       #   чорнило відносно неї нижче
    S.typesetter.pick = pick
    k = scale_of(S, "int", rec)
    assert abs((ink_bottom(S, it0) - ink_bottom(S, it1)) - d * k) <= TOL

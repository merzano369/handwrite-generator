"""Тести: драбина високих знаків (typeset.ladder, size: natural) — ∫ → ∫@2, риска підстановки | → |@2, дужки.

Правило: знак — ваш гліф у СВОЄМУ розмірі; вищий ступінь або розтягування на різницю — лише коли знак не накриває
вираз поруч (∫ — праворуч, «|ₐᵇ» — ліворуч, дужка — вміст); стискання немає (крім «{@3», якого нижче немає).
Висоти міряються незалежно: ink_rows за альфою гліфа (не через профілі, якими користується код вибору).
"""
from __future__ import annotations

import copy
import random

import pytest

from hw.glyphs.library import VariantPicker
from hw.pipeline import Setup
from hw.spacing.spacer import Spacer
from hw.typeset.box import Box, GlyphItem
from hw.typeset.ladder import TallLadder
from hw.typeset.span import Entry, OperandSpan
from hw.typeset.tall import ink_rows
from hw.typeset.typesetter import Compound, Typesetter

INT = ("∫", "∫@2")
BAR = ("|", "|@2")
TOL = 0.012                      # кроки: округлення приросту розтягування до цілого px


@pytest.fixture(scope="module")
def S():
    return Setup(42)


def make_ts(S, seed=1, grow=True, **over):
    """Typesetter з власними налаштуваннями: розділ__ключ=значення. grow — ∫ і «|ₐᵇ» ростуть під вираз поруч
    (grow_with_operand; у config/typeset.yaml вимкнено — тут вмикаємо, щоб перевірити саму механіку)."""
    cfg = copy.deepcopy(S.cfg["typeset"])
    for sec in ("int", "subst"):
        cfg[sec]["grow_with_operand"] = grow
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    picker = VariantPicker(S.lib, random.Random(seed))
    spacer = Spacer(S.cfg["spacing"], random.Random(seed), profiles=S.spacer.profiles)
    return Typesetter(cfg, S.lib, picker, spacer, random.Random(seed), S.lib.bank_words())


def first(ts, src, role):
    """(знак, Compound) — перший гліф з роллю role у формулі."""
    for a in ts.atoms(src):
        if isinstance(a, Compound):
            g = a.box.glyphs(role)
            if g:
                return g[0], a
    raise AssertionError(f"немає {role} у {src}")


def ink(S, g: GlyphItem) -> tuple[float, float]:
    """(низ, верх) чорнила гліфа на сторінці формули (кроки)."""
    top, bot = ink_rows(S.lib, g.rec)
    return g.y + bot * g.sy, g.y + top * g.sy


def source(S, g: GlyphItem):
    """Гліф бібліотеки, з якого зроблено знак (розтягнутий — віртуальний, origin — джерело)."""
    gid = g.rec.origin or g.rec.id
    return next(r for r in S.lib.variants(g.rec.key) if r.id == gid)


def stretched(g) -> bool:
    return "~vs" in g.rec.id or abs(g.sy - g.sx) > 1e-6


# ---------------------------------------------------------------- драбина ----

def test_rungs_found(S):
    lad = TallLadder(S.lib, S.cfg["typeset"]["ladder"])
    r = lad.rungs(INT)
    assert [x.key for x in r] == list(INT) and r[0].natural < r[1].natural
    assert [x.lines for x in r] == [1, 2]
    assert lad.family("(") == ("(", "(@2")
    assert S.lib.variants("{")                                       # «{» у рядку — замінник «(» …
    assert lad.family("{") == ("{@3",)                               # … але в драбину він не потрапляє


def test_rungs_must_grow_and_switch_checked(S):
    lad = TallLadder(S.lib, S.cfg["typeset"]["ladder"])
    with pytest.raises(ValueError):
        lad.rungs(("∫@2", "∫"))
    with pytest.raises(ValueError):
        lad.thresholds(lad.rungs(INT), [1.0, 2.0])
    with pytest.raises(ValueError):
        TallLadder(S.lib, {"switch_tol": 1.5})


def test_choose_by_threshold(S):
    lad = TallLadder(S.lib, S.cfg["typeset"]["ladder"])
    r = lad.rungs(INT)
    thr = r[1].natural * (1 - lad.tol)
    assert lad.thresholds(r)[1] == pytest.approx(thr)
    assert lad.choose(r, 0.1) == 0 and lad.choose(r, thr - 1e-6) == 0 and lad.choose(r, thr) == 1
    assert lad.choose(r, 9.0) == 1                                   # вище за останній — останній (тягнеться)
    assert lad.choose(r, 1.29, [1.3]) == 0 and lad.choose(r, 1.3, [1.3]) == 1


# --------------------------------------------------------------- операнд ----

def test_operand_span_rules():
    sp = OperandSpan({"stop": "=+"})
    e = lambda k, lo, hi, side=None: Entry(k, lambda: None if lo is None else (lo, hi), side)
    row = [e("a", -0.5, 2.0), e("⟨int⟩", 0, 0, "right"), e("x", -0.1, 0.6), e(" ", None, None),
           e("⟨frac⟩", -0.4, 1.3), e("=", -9, 9), e("y", -3, 3)]
    assert sp.resolve(row) == {1: (-0.4, 1.3)}                        # до «=»; пробіл не враховується
    row = [e("y", -3, 3), e("+", 0, 1), e("⟨frac⟩", -0.4, 1.3), e("x", 0, 0.5), e("⟨subst⟩", 0, 0, "left"),
           e("z", -5, 5)]
    assert sp.resolve(row) == {4: (-0.4, 1.3)}                        # ліворуч до «+»
    row = [e("⟨int⟩", 0, 0, "right"), e("⟨int⟩", 0, 0, "right"), e("x", 0, 0.5)]
    assert sp.resolve(row) == {0: None, 1: (0, 0.5)}                  # інший знак — зупинка
    with pytest.raises(ValueError):
        sp.resolve([e("⟨int⟩", 0, 0, "up")])


# -------------------------------------------------------------- інтеграл ----

def test_plain_integral_natural(S):
    ts = make_ts(S)
    for src in (r"\int x\,dx", r"\int_{0}^{1}x\,dx"):
        g, _ = first(ts, src, "int")
        assert g.rec.key == "∫" and not stretched(g)
        assert g.sx == pytest.approx(1.0) and g.sy == pytest.approx(1.0)
        assert g.y == pytest.approx(0.0)                             # на базовій лінії з редактора, як літера


def test_integral_grows_on_one_line_glyph(S):
    ts = make_ts(S)
    g, a = first(ts, r"\int\frac{a}{b}dx", "int")
    lo, hi = a.node.extra["span"]
    r = ts.ladder.rungs(INT)
    assert r[0].natural < hi - lo < ts.ladder.thresholds(r)[1]       # сценарій: вищий за ∫, нижчий за поріг ∫@2
    assert g.rec.key == "∫" and "~vs" in g.rec.id                    # однорядковий, розтягнутий на зонах
    assert g.sy == pytest.approx(g.sx, rel=0.03)
    pad = ts.cfg["int"]["pad"]
    b, t = ink(S, g)
    assert b == pytest.approx(lo - pad, abs=TOL) and t == pytest.approx(hi + pad, abs=TOL)


def test_two_line_glyph_natural_on_center(S):
    ts = make_ts(S)
    r = ts.ladder.rungs(INT)
    thr = ts.ladder.thresholds(r)[1]
    span = (-0.5, -0.5 + (thr + r[1].natural) / 2 * 0.98)            # між порогом і природною висотою ∫@2
    fit = ts.sizer.place(ts, INT, 1.0, span, 0.04, 0.0, lambda rec: 0.0, "zones", "int")
    g = fit.box.glyphs()[0]
    g = GlyphItem(g.rec, g.x, g.y + fit.dy, g.sx, g.sy)
    assert fit.rung.key == "∫@2" and not stretched(g)
    b, t = ink(S, g)
    assert (b + t) / 2 == pytest.approx(sum(span) / 2, abs=1e-6)    # по центру виразу
    assert b <= span[0] and t >= span[1]


def test_integral_two_line_stretched(S):
    ts = make_ts(S)
    g, a = first(ts, r"\int\frac{\frac{\frac{a}{b}}{c}}{\frac{c}{\frac{d}{e}}}dx", "int")
    lo, hi = a.node.extra["span"]
    assert hi - lo > ts.ladder.rungs(INT)[1].natural
    assert g.rec.key == "∫@2" and "~vs" in g.rec.id
    pad = ts.cfg["int"]["pad"]
    b, t = ink(S, g)
    assert b == pytest.approx(lo - pad, abs=TOL) and t == pytest.approx(hi + pad, abs=TOL)


def test_never_shrinks_and_rung_monotone(S):
    ts = make_ts(S)
    prev = -1
    for k in range(1, 31):
        h = 0.1 * k
        fit = ts.sizer.place(ts, INT, 1.0, (-h / 2, h / 2), 0.04, 0.0, lambda rec: 0.0, "zones", "int")
        i = [x.key for x in ts.ladder.rungs(INT)].index(fit.rung.key)
        assert i >= prev
        prev = i
        g = fit.box.glyphs()[0]
        top, bot = ink_rows(S.lib, g.rec)
        stop, sbot = ink_rows(S.lib, source(S, g))
        assert (top - bot) * g.sy >= (stop - sbot) - 1e-6            # не нижчий за написаний
        assert g.sx == pytest.approx(1.0)


def test_switch_from_config(S):
    g0, _ = first(make_ts(S), r"\int\frac{a}{b}dx", "int")
    g1, a1 = first(make_ts(S, int__switch=[1.0]), r"\int\frac{a}{b}dx", "int")
    assert g0.rec.key == "∫" and g1.rec.key == "∫@2"
    assert not stretched(g1)                                         # ∫@2 і так вищий за вираз
    b, t = ink(S, g1)
    lo, hi = a1.node.extra["span"]
    assert b <= lo and t >= hi


def test_operand_stops_at_relation(S):
    g, a = first(make_ts(S), r"\int_{0}^{1}x\,dx=\frac{\frac{a}{b}}{c}", "int")
    assert a.node.extra["span"][1] < 1.0
    assert g.rec.key == "∫" and not stretched(g)


def test_grow_with_operand_off(S):
    g, _ = first(make_ts(S, grow=False), r"\int\frac{\frac{a}{b}}{\frac{c}{d}}dx", "int")
    assert g.rec.key == "∫" and not stretched(g) and g.y == pytest.approx(0.0)
    g, _ = first(make_ts(S, grow=False), r"\left(\frac{\frac{a}{b}}{c}\right)\Big|_{0}^{1}", "subst")
    assert g.rec.key == "|" and not stretched(g)


def test_grow_on_in_config(S):
    """Рішення автора: у config/typeset.yaml знаки ростуть під дріб поруч (∫ і риска підстановки)."""
    assert S.cfg["typeset"]["int"]["grow_with_operand"] is True
    assert S.cfg["typeset"]["subst"]["grow_with_operand"] is True
    ts = S.make_typesetter(S.picker, S.spacer, "t-cfg")
    g, _ = first(ts, r"\int\frac{\frac{a}{b}}{\frac{c}{d}}dx", "int")
    assert g.rec.key == "∫@2" or stretched(g)
    g, _ = first(ts, r"\left(\frac{\frac{a}{b}}{c}\right)\Big|_{0}^{1}", "subst")
    assert g.rec.key == "|@2" or stretched(g)


def test_integral_inside_parentheses(S):
    ts = make_ts(S)
    g, _ = first(ts, r"\left(\int\frac{a}{b}dx\right)", "int")       # знак у вкладеному ряду (hlist)
    assert stretched(g)


def test_span_kept_for_rebuild(S):
    """Перебудова вузла (як при переносі рядка) — той самий вираз, та сама висота знака."""
    ts = make_ts(S)
    g, a = first(ts, r"\int\frac{a}{b}dx", "int")
    again = ts.build(a.node, 1.0).glyphs("int")[0]
    assert ink(S, again)[1] - ink(S, again)[0] == pytest.approx(ink(S, g)[1] - ink(S, g)[0], abs=TOL)


def test_limits_affect_height_option(S):
    src = r"\int_{-\frac{\pi}{2}}^{\frac{\pi}{2}}x\,dx"
    g0, _ = first(make_ts(S), src, "int")
    assert g0.rec.key == "∫" and not stretched(g0)                   # за замовчуванням межі не впливають
    ts = make_ts(S, int__limits_affect_height=True)
    g1, a1 = first(ts, src, "int")
    b, t = ink(S, g1)
    assert t - b > ink(S, g0)[1] - ink(S, g0)[0] + 0.05              # знак виріс під межі
    lim = [i for i in a1.box.glyphs() if i.role != "int"]
    assert lim
    ic = ts.cfg["int"]
    # межі вмістилися одна над одною без розсування: верхня не вище верху знака, нижня не нижче низу
    assert max(ink(S, i)[1] for i in lim) <= t + ic["sup_dy"] + 0.02
    assert min(ink(S, i)[0] for i in lim) >= b + ic["sub_dy"] - 0.02


def test_fixed_mode_is_previous_behaviour(S):
    ts = make_ts(S, int__size="fixed")
    h = ts.cfg["int"]["fixed"]["height"]
    for src in (r"\int x\,dx", r"\int\frac{\frac{a}{b}}{\frac{c}{d}}dx"):
        g, _ = first(ts, src, "int")
        b, t = ink(S, g)
        assert t - b == pytest.approx(h, abs=TOL)                    # фіксована висота, вираз не впливає


# ------------------------------------------------------------ підстановка ----

def test_subst_ladder(S):
    ts = make_ts(S)
    g, _ = first(ts, r"x^2\Big|_{0}^{1}", "subst")
    assert g.rec.key == "|" and not stretched(g)
    g, a = first(ts, r"\frac{(t+1)^2}{2}\Big|_{-1}^{x}", "subst")
    lo, hi = a.node.extra["span"]
    assert g.rec.key == "|" and g.sy > g.sx                          # однорядкова, рівномірно розтягнута
    pad = ts.cfg["subst"]["pad"]
    b, t = ink(S, g)
    assert b == pytest.approx(lo - pad, abs=TOL) and t == pytest.approx(hi + pad, abs=TOL)
    g, a = first(ts, r"\left(\frac{\frac{a}{b}}{\frac{c}{d}}\right)\Big|_{0}^{1}", "subst")
    assert g.rec.key == "|@2"


def test_subst_operand_stops_at_relation(S):
    g, a = first(make_ts(S), r"\frac{\frac{a}{b}}{c}=x^2\Big|_{0}^{1}", "subst")
    assert a.node.extra["span"][1] < 1.0 and g.rec.key == "|" and not stretched(g)


# ------------------------------------------------------------------- сума ----

def test_sum_natural_and_fixed_option(S):
    g, _ = first(make_ts(S), r"\sum x_ip_i", "sum")
    assert g.rec.key == "∑" and not stretched(g) and g.sx == pytest.approx(1.0)
    ts = make_ts(S, sum__size="fixed")
    g, _ = first(ts, r"\sum x_ip_i", "sum")
    b, t = ink(S, g)
    assert t - b == pytest.approx(ts.cfg["sum"]["fixed"]["height"], abs=TOL)


# ----------------------------------------------------------------- дужки ----

def test_fence_ladder(S):
    ts = make_ts(S)
    _, a = first(ts, r"\left(x\right)", "fence")
    assert all(f.rec.key in "()" and not stretched(f) for f in a.box.glyphs("fence"))
    _, a = first(ts, r"\left(\frac{a}{b}\right)", "fence")
    body = Box(items=[i for i in a.box.items if getattr(i, "role", "") != "fence"])
    _, _, cy0, cy1 = ts.attacher.extent(body)
    m = ts.cfg["fences"]["margin"]
    for f in a.box.glyphs("fence"):
        assert f.rec.key in "()" and "~vs" in f.rec.id                # однорядкова, розтягнута
        b, t = ink(S, f)
        assert b == pytest.approx(cy0 - m, abs=TOL) and t == pytest.approx(cy1 + m, abs=TOL)
    _, a = first(ts, r"\left(\frac{\frac{\frac{a}{b}}{c}}{\frac{c}{\frac{d}{e}}}\right)", "fence")
    assert {f.rec.key for f in a.box.glyphs("fence")} == {"(@2", ")@2"}


def test_fence_never_shrinks_except_brace(S):
    ts = make_ts(S)
    for src in (r"\left(\frac{a}{b}\right)", r"\left[\frac{\frac{a}{b}}{\frac{c}{d}}\right]"):
        _, a = first(ts, src, "fence")
        for f in a.box.glyphs("fence"):
            top, bot = ink_rows(S.lib, f.rec)
            stop, sbot = ink_rows(S.lib, source(S, f))
            assert (top - bot) * f.sy >= (stop - sbot) - 1e-6
    cases = r"\begin{cases}x, & x>0\\0, & x\le 0\end{cases}"
    f, _ = first(ts, cases, "fence")
    assert f.rec.key == "{@3" and f.sx < 1.0                         # «{@3» — дозволено зменшитися
    f, _ = first(make_ts(S, fences__shrink=""), cases, "fence")
    assert f.rec.key == "{@3" and f.sx == pytest.approx(1.0)          # без shrink — як написано


def test_brace_same_height_as_content_is_centered(S):
    """Гліф «{@3» майже тієї самої висоти, що вміст (не тягнеться і не стискається): раніше ставав «як літера»
    на базову лінію й стирчав угору над системою (задача 19, ДЗ 12) — тепер по центру вмісту."""
    ts = make_ts(S)
    rec = S.lib.variants("{@3")[0]
    top, bot = ink_rows(S.lib, rec)
    h = top - bot
    span = (-h / 2 + 0.2, h / 2 + 0.2 - 0.01)          # вміст на висоту гліфа, центр на 0,2 над лінією
    pad, smin = 0.04, 0.04
    g, dy = ts.tall.at_least(rec, 1.0, 0.0, span, pad, 0.0, "zones", "fence", smin, shrink=True, free=True)
    assert dy + bot <= span[0] + 1e-6 and dy + top >= span[1] - 1e-6
    assert dy + (bot + top) / 2 == pytest.approx(sum(span) / 2, abs=1e-6)


def test_free_glyph_covering_content_stays_on_baseline(S):
    """Контроль: якщо «як літера» знак накриває вміст — він, як і раніше, на базовій лінії (base_dy)."""
    ts = make_ts(S)
    rec = S.lib.variants("(")[0]
    top, bot = ink_rows(S.lib, rec)
    span = (bot + 0.02, top - 0.03)
    _, dy = ts.tall.at_least(rec, 1.0, 0.0, span, 0.04, 0.0, "zones", "fence", 0.04, free=True)
    assert dy == pytest.approx(0.0)


def test_cases_brace_always_covers_rows(S):
    """Система з задачі 19 на багатьох seed: фігурна дужка щоразу накриває всі рядки (± margin)."""
    src = r"\begin{cases}0, & x\le0\\ \frac{1}{5}, & 0<x\le5\\ 0, & x>5\end{cases}"
    tol = 2 * S.cfg["typeset"]["fences"]["margin"] + S.cfg["typeset"]["ladder"]["stretch_min"]
    for seed in range(40):
        ts = make_ts(S, seed)
        f, a = first(ts, src, "fence")
        body = Box(items=[i for i in a.box.items if getattr(i, "role", "") != "fence"])
        _, _, cy0, cy1 = ts.attacher.extent(body)
        b, t = ink(S, f)
        assert b <= cy0 + tol and t >= cy1 - tol, (seed, b, t, cy0, cy1)


def test_fence_fixed_mode_is_previous_behaviour(S):
    _, a = first(make_ts(S, fences__size="fixed"), r"\left(\frac{a}{b}\right)", "fence")
    assert {f.rec.key for f in a.box.glyphs("fence")} == {"(@2", ")@2"}   # як було: поріг tall → @2


# ------------------------------------------------------------ загальне ----

def test_deterministic(S):
    src = r"\int_{0}^{1}\frac{x}{2}dx=\frac{1}{4}\Big|_{0}^{1}"
    a = [(g.rec.id, round(g.y, 6), round(g.sy, 6)) for c in make_ts(S, 7).atoms(src) if isinstance(c, Compound)
         for g in c.box.glyphs()]
    b = [(g.rec.id, round(g.y, 6), round(g.sy, 6)) for c in make_ts(S, 7).atoms(src) if isinstance(c, Compound)
         for g in c.box.glyphs()]
    assert a == b


@pytest.mark.parametrize("over", [
    {"int__size": "big"}, {"int__switch": [2.0, 1.0]}, {"int__switch": "1.5"}, {"int__pad": -0.1},
    {"fences__size": "tiny"}, {"fences__margin": -0.1},
])
def test_config_validation(S, over):
    with pytest.raises(ValueError):
        make_ts(S, **over)


def test_fixed_needs_its_section(S):
    from hw.typeset.builders.bigop import SubstBuilder
    cfg = {k: v for k, v in S.cfg["typeset"]["subst"].items() if k != "fixed"}
    with pytest.raises(ValueError):
        SubstBuilder(dict(cfg, size="fixed"))


def test_ladder_config_validation(S):
    with pytest.raises(ValueError):
        make_ts(S, ladder__stretch_min=-0.1)
    with pytest.raises(ValueError):
        make_ts(S, ladder__switch_tol=1.0)
    with pytest.raises(ValueError):                                  # порогів має бути (ступенів − 1)
        first(make_ts(S, int__switch=[1.0, 1.5]), r"\int x\,dx", "int")

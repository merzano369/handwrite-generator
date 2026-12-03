"""Тести 6.2c: перенос довгих формул (layout/wrap.py).

Правило автора: формула пишеться до краю рядка, перенос — на останньому знаку, що влазить, знак повторюється на
новій лінії; дріб і дужки, що не влазять, рвуться на знаках усередині (у дробі — і чисельник, і знаменник).
Кожен випадок має контроль: без модуля переносу формула справді виходить за край.
"""
from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.joins.stroke import BRUTE_MAX, nearest
from hw.layout.wrap import DEFAULTS, BreakPolicy, FormulaWrapper
from hw.markup.inline import Piece, parse_line
from hw.markup.mathtree import Node
from hw.pipeline import Setup
from hw.typeset.typesetter import Compound
from test_pager import fresh_layout

B = chr(92)
X1 = 2340                     # правий край робочої зони тестової сторінки (px), крок 100 px
L1 = "abcdefghkmnpqrstuvwxyz"
FR = [B + "frac{%d}{%d}" % (i, i + 1) for i in range(1, 36, 2)]


@pytest.fixture(scope="module")
def S():
    return Setup(11)


def lay(S, src, wrap=True, check=True, n=12, **wc):
    g = FlatGeom(2400, 160 + n * 100, 100, 150, n, 60, X1)
    cfg = copy.deepcopy(S.cfg["layout"])
    cfg.update(header_title="", header_margin="")
    W = FormulaWrapper(dict(cfg["wrap"], **wc)) if wrap else None
    L = fresh_layout(S, cfg, g, check, W)
    L.add_line(parse_line(src, S.lib.bank_words(), True))
    return L


def right_edge(L) -> float:
    return max(pl.x + pl.box.w * 100 for p in L.pages for pl in p.placed)


def lines(L):
    """[(сторінка, лінія) → [атоми по порядку]]."""
    out = {}
    for p in L.pages:
        for pl in p.placed:
            out.setdefault((p.number, pl.line), []).append(pl.box.piece)
    return [out[k] for k in sorted(out)]


def chunks(L, kind):
    """Compound-шматки конструкції kind (вузли) по порядку."""
    return [a.node for ln in lines(L) for a in ln if isinstance(a, Compound) and a.node is not None
            and (a.node.kind == kind or (a.node.kind == "script" and a.node.children[0].kind == kind))]


def chars(group: Node) -> str:
    return "".join(c.value for c in group.children if c.kind == "char")


# ------------------------------------------------------------- точки переносу ----
def test_policy_signs_and_repeat():
    p = BreakPolicy(DEFAULTS)
    assert p.breaks(Piece("+", 1.0, 0.0, True)) and p.breaks(Piece("·", 1.0, 0.0, True))
    assert p.breaks(Piece("+", 1.0, 0.21, True))                      # «+» біля дробу (піднятий до риски)
    assert not p.breaks(Piece("+", 0.65, 0.4, True))                  # у степені — ні
    assert not p.breaks(Piece("<", 1.0, 0.0, True)) and not p.breaks(Piece("≤", 1.0, 0.0, True))   # автор: без них
    assert not p.breaks(Piece("+", 1.0, 0.0, False))                  # не формула
    r = p.repeat(Piece("−", 1.0, 0.21, True))
    assert r.key == "−" and r.dy == 0.21                              # повтор — на тій самій висоті
    assert BreakPolicy(dict(DEFAULTS, repeat_sign=False)).repeat(Piece("+", 1.0, 0.0, True)) is None


def test_segments_and_lead():
    p = BreakPolicy(DEFAULTS)
    nodes = [Node("char", c) for c in "a+b−c"]
    segs = p.segments(nodes)
    assert ["".join(n.value for n in s) for s in segs] == ["a+", "b−", "c"]
    assert [n.value for n in p.lead(segs[1])] == ["−"] and p.lead(segs[2]) == []


# ---------------------------------------------------------------- на сторінці ----
def test_sum_of_fractions_breaks_at_lifted_plus(S):
    """18 дробів через «+»: «+» біля дробів — точки переносу, на новій лінії знову «+»."""
    src = "$P=" + "+".join(FR) + "$"
    L0 = lay(S, src, wrap=False)
    assert right_edge(L0) > X1 + 50 and L0.warnings                    # контроль: без модуля — за край
    L = lay(S, src)
    assert right_edge(L) <= X1 + 1 and not L.warnings
    ls = lines(L)
    assert len(ls) >= 2
    assert getattr(ls[0][-1], "key", "") == "+" and getattr(ls[1][0], "key", "") == "+"
    assert ls[1][0].dy == ls[0][-1].dy != 0.0                         # повторений — так само піднятий


def test_delim_split_keeps_fences(S):
    """\\left( … \\right)² з плюсами: «(» на першій лінії, «)» і степінь — на останній, рвуться на «+»."""
    src = "$F=" + B + "left(" + "+".join(FR[:15] + FR[:5]) + B + "right)^2$"
    L0 = lay(S, src, wrap=False)
    assert right_edge(L0) > X1 + 50                                    # контроль
    L = lay(S, src)
    assert right_edge(L) <= X1 + 1 and not L.warnings
    ch = chunks(L, "delim")
    assert len(ch) >= 2
    d = [c.children[0] if c.kind == "script" else c for c in ch]
    assert d[0].extra["left"] == "(" and d[0].extra["right"] == "."
    assert d[-1].extra["left"] == "." and d[-1].extra["right"] == ")" and ch[-1].kind == "script"
    assert all(x.extra["left"] == "." and x.extra["right"] == "." for x in d[1:-1])
    for a, b in zip(d, d[1:]):                                         # кінець шматка — «+», початок наступного — «+»
        assert a.children[0].children[-1].value == "+" and b.children[0].children[0].value == "+"


def test_long_numerator_denominator_under_widest_bar(S):
    src = "$y=" + B + "frac{" + "+".join(L1 + "abcdefg") + "}{2}$"
    L0 = lay(S, src, wrap=False)
    assert right_edge(L0) > X1 + 50                                    # контроль
    L = lay(S, src)
    assert right_edge(L) <= X1 + 1 and not L.warnings
    comps = [a for ln in lines(L) for a in ln if isinstance(a, Compound) and a.node.kind == "frac"]
    assert len(comps) >= 2
    with_den = [c for c in comps if c.node.children[1].children]
    assert len(with_den) == 1 and chars(with_den[0].node.children[1]) == "2"
    assert with_den[0].box.w == max(c.box.w for c in comps)            # знаменник — під найдовшою рискою
    for a, b in zip(comps, comps[1:]):
        assert chars(a.node.children[0]).endswith("+") and chars(b.node.children[0]).startswith("+")


def test_long_denominator_numerator_over_widest_bar(S):
    src = "$y=" + B + "frac{1}{" + "+".join(L1 + "abcdefg") + "}$"
    assert right_edge(lay(S, src, wrap=False)) > X1 + 50               # контроль
    L = lay(S, src)
    assert right_edge(L) <= X1 + 1 and not L.warnings
    comps = [a for ln in lines(L) for a in ln if isinstance(a, Compound) and a.node.kind == "frac"]
    assert len(comps) >= 2
    with_num = [c for c in comps if c.node.children[0].children]
    assert len(with_num) == 1 and with_num[0].box.w == max(c.box.w for c in comps)


def test_both_long_break_each_at_own_signs(S):
    """Довгі обидві частини: кожен шматок — частина чисельника над частиною знаменника; чисельник рветься на «+»,
    знаменник — на «−»; шматки влазять у лінію (разом, а не кожна частина окремо)."""
    src = "$y=" + B + "frac{" + "+".join(L1 + "abcdefg") + "}{" + "−".join(L1 + "abcdefgh") + "}$"
    assert right_edge(lay(S, src, wrap=False)) > X1 + 50               # контроль
    L = lay(S, src)
    assert right_edge(L) <= X1 + 1 and not L.warnings
    fr = chunks(L, "frac")
    assert len(fr) >= 2
    num = [chars(f.children[0]) for f in fr]
    den = [chars(f.children[1]) for f in fr]
    assert all(n and d for n, d in zip(num, den))                      # схожа довжина — обидві в кожному шматку
    assert all(n.endswith("+") for n in num[:-1]) and all(d.endswith("−") for d in den[:-1])
    assert all(n.startswith("+") for n in num[1:]) and all(d.startswith("−") for d in den[1:])
    assert "".join(n[1:] if k else n for k, n in enumerate(num)) == "+".join(L1 + "abcdefg")   # нічого не втрачено


def test_fitting_formula_unchanged(S):
    """Дужки й дроби, що влазять, верстаються біт у біт як без модуля (на рівних лініях)."""
    src = "$F=" + B + "left(" + B + "frac{1}{2}+" + B + "frac{3}{4}" + B + "right)^2+" + B + "frac{a+b}{c}$"

    def placed(L):
        return [(pl.line, round(pl.x, 4), getattr(pl.box.piece, "key", "")) for p in L.pages for pl in p.placed]
    assert placed(lay(S, src)) == placed(lay(S, src, wrap=False))


def test_unsplittable_overflow_terminates(S):
    """Корінь ширший за лінію (не рветься) після «=»: попередження, без нескінченного переносу (раніше — сотні
    порожніх сторінок) і без марних перестановок рядка перевіркою 6.2a."""
    src = "$y=" + B + "sqrt{" + "+".join(c + "^2" for c in L1 + "ab") + "}$"
    for wrap in (False, True):
        L = lay(S, src, wrap=wrap)
        assert len(L.pages) == 1 and L.warnings
        used = sorted({pl.line for pl in L.page.placed})
        assert used[-1] <= 2, used                                     # не зсунуто на 8 ліній нижче


def test_repeat_sign_off(S):
    src = "$P=" + "+".join(FR) + "$"
    ls = lines(lay(S, src, repeat_sign=False))
    assert getattr(ls[1][0], "key", "") != "+"


def test_small_remainder_moves_block_whole(S):
    """Залишок рядка менший за min_head — дріб починається з нової лінії (перший шматок там)."""
    src = "$y=" + B + "frac{" + "+".join(L1 + "abcdefg") + "}{2}$"
    L = lay(S, src, min_head=50.0)                                     # нічого не влазить у залишок
    ls = lines(L)
    assert all(not isinstance(a, Compound) for a in ls[0])             # «y=» сам; дріб — з нової лінії


def test_wrap_switch(S):
    assert S.make_wrapper() is not None
    assert Setup(11, sets=["layout.wrap.enabled=false"]).make_wrapper() is None


# ---------------------------------------------------------- рендер довгої риски ----
def test_stroke_nearest_kdtree_matches_brute():
    rng = np.random.default_rng(0)
    P = np.cumsum(rng.normal(0, 1, (400, 2)), 0)
    G = rng.uniform(P.min(0), P.max(0), (3000, 2))
    assert len(G) * len(P) <= BRUTE_MAX
    brute = nearest(G, P)
    from scipy.spatial import cKDTree
    kd = cKDTree(P).query(G)[1]
    d = lambda i: ((G - P[i]) ** 2).sum(1)
    assert np.allclose(d(brute), d(kd))                                # та сама відстань до найближчої точки


def test_overflow_on_photo_page_not_moved_down(S):
    """Справжня сторінка (знімок під кутом): чорнило за правим краєм лінії потрапляє в стовпчики, де зона нижче, —
    це вихід убік, а не «вище зони»: рядок не переставляється на 8 ліній нижче (без модуля переносу — 18 дробів)."""
    from hw.layout import simple as LS
    cfg = dict(S.cfg["layout"], header_title="", header_margin="")
    L = LS.Layout(S.picker, S.spacer, cfg, S.geoms(), S.lib.bank_words(), S.joiner, S.typesetter, S.make_checker())
    L.add_line(parse_line("$P=" + "+".join(FR) + "$", S.lib.bank_words(), True))
    assert L.warnings                                                  # справді ширше за лінію
    assert max(pl.line for pl in L.page.placed) <= 2

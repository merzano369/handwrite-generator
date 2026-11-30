"""Тести: межі інтеграла/підстановки, степені й індекси — за справжнім чорнилом (InkAttacher);
дужки й знак інтеграла — розтягування лише на прямих ділянках (glyphs/stretch.py, typeset/tall.py).

Проміжки міряються НЕЗАЛЕЖНО від коду, що їх ставить: прямо з альфи гліфів (рядки пікселів), без профілів
чорнила й без InkGeometry.
"""
from __future__ import annotations

import copy
import random
from dataclasses import replace

import cv2
import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.glyphs.stretch import StretchedGlyphs, StretchZoneFinder, VerticalStretcher, stretch_sheet
from hw.markup.inline import parse_line
from hw.pipeline import Setup
from hw.typeset.box import Box, GlyphItem
from hw.typeset.tall import ink_rows
from hw.typeset.typesetter import Compound, Typesetter

LIMIT_KEYS = ["a", "b", "x", "t", "n", "0", "1", "2", "π", "−", "к"]
TOL = 0.06                       # допуск по висоті (кроки) — як spacing.ink.tolerance


@pytest.fixture(scope="module")
def S():
    s = Setup(11)
    s.lib.apply({})              # механіка — на сирих гліфах
    return s


def make_ts(S, seed=1, **over):
    cfg = copy.deepcopy(S.cfg["typeset"])
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    from hw.glyphs.library import VariantPicker
    from hw.spacing.spacer import Spacer
    picker = VariantPicker(S.lib, random.Random(seed))
    spacer = Spacer(S.cfg["spacing"], random.Random(seed), profiles=S.spacer.profiles)   # своя варіація — відтворювано
    return Typesetter(cfg, S.lib, picker, spacer, random.Random(seed), S.lib.bank_words())


def compound(ts, src, kind):
    at = [a for a in ts.atoms(src) if isinstance(a, Compound) and a.box.kind == kind]
    assert at, f"немає {kind} у {src}"
    return at[0].box


# ------------------------------------------------- незалежна міра чорнила ----

def pixel_rows(S, items, thr):
    """Рядки чорнила гліфів (з альфи): масив [y_низ, y_верх, x_лівий, x_правий] у кроках боксу."""
    out = []
    for it in items:
        a = S.lib.alpha(it.rec) >= thr
        st = it.rec.step_px
        for yy in np.nonzero(a.any(1))[0]:
            xs = np.nonzero(a[yy])[0]
            ytop = it.y + (it.rec.baseline_px - yy) / st * it.sy
            out.append((ytop - it.sy / st, ytop, it.x + xs[0] / st * it.sx, it.x + (xs[-1] + 1) / st * it.sx))
    return np.array(out)


def ink_gap(L, R, tol=0.0):
    """Найменший горизонтальний проміжок від правого краю L до лівого краю R у рядках, що перекриваються
    по висоті (з допуском tol). None — спільних рядків немає."""
    best = None
    for y0, y1, _, xr in L:
        m = (R[:, 1] >= y0 - tol) & (R[:, 0] <= y1 + tol)
        if m.any():
            g = R[m, 2].min() - xr
            best = g if best is None else min(best, g)
    return best


def check_clear(S, left_items, right_items, clear):
    thr = S.spacer.cfg["ink"]["threshold"]
    L, R = pixel_rows(S, left_items, thr), pixel_rows(S, right_items, thr)
    same = ink_gap(L, R)
    near = ink_gap(L, R, TOL)
    if near is None:                                       # спільних рядків немає — між рамками чорнила
        box = R[:, 2].min() - L[:, 3].max()
        assert box == pytest.approx(clear, abs=0.012)
        return None, box
    assert same is None or same >= clear - 0.012          # ніде не ближче за clear (і не налазить)
    assert near <= clear + 0.03                            # і не далі, ніж треба
    return same, near


# --------------------------------------------------------- профілі без bearings ----

def test_bare_profile_ignores_bearings(S):
    r = S.lib.variants("a")[0]
    moved = replace(r, bearing_l=0.2, bearing_r=0.15)
    p0, p1 = S.spacer.profiles.get(r, False), S.spacer.profiles.get(moved, False)
    assert np.allclose(p0.left, p1.left, equal_nan=True) and np.allclose(p0.right, p1.right, equal_nan=True)
    q = S.spacer.profiles.get(moved)
    assert q.ink_left == pytest.approx(p0.ink_left - 0.2) and q.ink_right == pytest.approx(p0.ink_right + 0.15)


# ------------------------------------------------------------ межі ∫ і |ₐᵇ ----

@pytest.mark.parametrize("kind,src", [("int", r"\int_{%s}^{%s}"), ("subst", r"F\Big|_{%s}^{%s}")])
def test_limits_exact_ink_clearance_all_variants(S, kind, src):
    keys = [k for k in LIMIT_KEYS if S.lib.resolve(k)]
    assert len(keys) >= 8
    n = 0
    for seed in range(3):                                  # різні варіанти гліфів
        ts = make_ts(S, seed)
        c = ts.cfg[kind]
        for lo, hi in zip(keys, keys[1:] + keys[:1]):
            b = compound(ts, "$" + src % (lo, hi) + "$", kind)
            sign = b.glyphs(kind)
            for role in ("sup", "sub"):
                check_clear(S, sign, b.glyphs(role), c[f"{role}_clear"])
                n += 1
    assert n >= 40


def test_limit_position_does_not_depend_on_bearings(S):
    def pos():
        b = compound(make_ts(S, 3), r"$\int_{a}^{1} x$", "int")
        return [(i.role, round(i.x, 9), round(i.y, 9)) for i in b.glyphs()]
    a = pos()
    try:
        S.lib.apply({"a": {"bearing_l": 0.25, "bearing_r": 0.2}, "1": {"bearing_l": -0.1}})
        assert pos() == a
    finally:
        S.lib.apply({})


def test_sum_limits_centred_on_true_ink(S):
    ts = make_ts(S, 2)
    b = compound(ts, r"$\sum_{k}^{n}$", "sum")
    att = ts.attacher
    sx0, sx1, _, _ = att.extent(Box(items=b.glyphs("sum")))
    for role in ("sup", "sub"):
        lx0, lx1, _, _ = att.extent(Box(items=b.glyphs(role)))
        assert (lx0 + lx1) / 2 == pytest.approx((sx0 + sx1) / 2, abs=1e-6)


# ------------------------------------------------------------ степені й індекси ----

def test_box_scripts_exact_ink_clearance(S):
    gap = S.cfg["typeset"]["scripts"]["gap"]
    for seed in range(3):
        ts = make_ts(S, seed)
        for src in (r"$e^{\frac{x}{2}}$", r"$y_{1}^{2}$", r"$P_{k}^{n}$", r"$x_{\frac{1}{2}}$"):
            b = compound(ts, src, "script")
            base = [i for i in b.glyphs() if i.role == ""]
            for role in ("sup", "sub"):
                if b.glyphs(role):
                    check_clear(S, base, b.glyphs(role), gap)


def layout_line(S, text, seed=5):
    from hw.layout.simple import DEFAULTS as LD, Layout
    from hw.spacing.spacer import Spacer
    g = FlatGeom(W=3000, H=600, step=120, top=300, n=1, x0=20, x1=2980)
    sp = Spacer(S.cfg["spacing"], random.Random(seed), profiles=S.spacer.profiles)
    ts = make_ts(S, seed)
    from hw.glyphs.library import VariantPicker
    L = Layout(VariantPicker(S.lib, random.Random(seed)), sp, dict(LD, header_title="", header_margin=""),
               {"odd": g, "even": g}, [], None, ts)
    L.add_line(parse_line(text, [], True))
    return L.pages[0].placed, 120.0


def flat_item(p, step):
    """Розміщений гліф рядка → GlyphItem у кроках (x — лівий край кропу, y — базова лінія гліфа)."""
    pc = p.box.piece
    return GlyphItem(p.box.rec, p.x / step, pc.dy, pc.scale, pc.scale)


@pytest.mark.parametrize("text,base_key", [("$x^2$", "x"), ("$a^n$", "a"), ("$b_k$", "b"), ("$e^t$", "e")])
def test_flat_scripts_same_gap_on_true_ink(S, text, base_key):
    gap = S.cfg["typeset"]["scripts"]["gap"]
    pl, st = layout_line(S, text)
    glyphs = [p for p in pl if p.box.rec is not None]
    assert len(glyphs) == 2 and glyphs[1].box.piece.attach == pytest.approx(gap)
    check_clear(S, [flat_item(glyphs[0], st)], [flat_item(glyphs[1], st)], gap)


def test_flat_script_does_not_depend_on_bearings(S):
    def xs():
        pl, _ = layout_line(S, "$x^2+1$", seed=8)
        return [round(p.x, 6) for p in pl if p.box.rec is not None][:2]
    a = xs()
    try:
        S.lib.apply({"2": {"bearing_l": 0.3}, "x": {"bearing_r": 0.25}})
        b = xs()
    finally:
        S.lib.apply({})
    assert a == b


def test_sup_and_sub_together_stack(S):
    """y_1^2 у рядку — степінь над індексом (ScriptBuilder), а не один за одним."""
    ts = make_ts(S, 4)
    b = compound(ts, "$y_1^2$", "script")
    sup, sub = Box(items=b.glyphs("sup")), Box(items=b.glyphs("sub"))
    s0, s1, sy0, _ = ts.attacher.extent(sup)
    u0, u1, _, uy1 = ts.attacher.extent(sub)
    assert u0 < s1 and s0 < u1                       # по горизонталі чорнило перекривається — один над одним
    assert sy0 > uy1 - 0.1


def test_text_spacing_still_uses_bearings(S):
    """Відступи між звичайними символами формули, як і раніше, з bearings."""
    def xs():
        ts = make_ts(S, 6)
        b = ts.hlist(_nodes("a+b"), 1.0)
        return [i.x for i in b.glyphs()]
    a = xs()
    try:
        S.lib.apply({"+": {"bearing_l": 0.2}})
        b = xs()
    finally:
        S.lib.apply({})
    assert b[1] - a[1] == pytest.approx(0.2, abs=1e-6)


def _nodes(src):
    from hw.markup.mathtree import parse_math
    return parse_math(src).children


# ------------------------------------------------------------ прямі ділянки ----

def finder(S):
    return StretchZoneFinder(S.cfg["typeset"]["stretch"])


def test_zones_skip_bracket_serifs(S):
    f = finder(S)
    for k in ("[@2", "]@2"):
        for r in S.lib.variants(k):
            a = S.lib.alpha(r)
            ys, width, _, w0 = f.analyse(a)
            zones = f.find(a)
            assert zones, r.id
            serif = ys[width > w0 * (1 + f.cfg["width_tol"])]
            assert len(serif) > 0, r.id                     # засічки справді є
            for y0, y1 in zones:
                assert not ((serif >= y0) & (serif < y1)).any(), r.id
            cover = sum(y1 - y0 for y0, y1 in zones) / (ys[-1] - ys[0] + 1)
            assert cover >= 0.5, (r.id, cover)              # риска тягнеться на більшій частині


def test_zones_keep_parenthesis_ends(S):
    f = finder(S)
    for k in ("(@2", ")@2", "∫@2", "∫"):
        for r in S.lib.variants(k):
            ys = f.analyse(S.lib.alpha(r))[0]
            h = ys[-1] - ys[0] + 1
            zones = f.find(S.lib.alpha(r))
            assert zones, r.id
            assert zones[0][0] >= ys[0] + f.cfg["end_guard"] * h - 1
            assert zones[-1][1] <= ys[-1] + 1 - f.cfg["end_guard"] * h + 1


def test_brace_zones_balanced(S):
    f = finder(S)
    for r in S.lib.variants("{@3"):
        ys = f.analyse(S.lib.alpha(r))[0]
        mid = (ys[0] + ys[-1]) / 2
        zones = f.find(S.lib.alpha(r), balanced=True)
        assert any(y1 <= mid for _, y1 in zones) and any(y0 >= mid for y0, _ in zones), (r.id, zones)


# ------------------------------------------------------------ розтягування ----

def test_warp_keeps_ends_pixel_exact(S):
    sg = StretchedGlyphs(S.lib, S.cfg["typeset"]["stretch"])
    for k in ("[@2", "(@2", "{@3", "∫@2"):
        for r in S.lib.variants(k):
            a = S.lib.alpha(r)
            zones = sg.zones(r)
            add = 57
            b = VerticalStretcher.warp(a, zones, add)
            assert b.shape == (a.shape[0] + add, a.shape[1])
            y0, y1 = zones[0][0], zones[-1][1]
            assert np.array_equal(b[:y0], a[:y0])                       # верхній кінець — як написано
            assert np.array_equal(b[y1 + add:], a[y1:])                 # нижній — як написано
            assert VerticalStretcher.forward(zones, add, a.shape[0]) == a.shape[0] + add


def test_warp_does_not_thicken_stroke(S):
    f = finder(S)
    for r in S.lib.variants("[@2") + S.lib.variants("(@2"):
        a = S.lib.alpha(r)
        zones = f.find(a)
        b = VerticalStretcher.warp(a, zones, a.shape[0])               # удвічі вище
        w_src = np.median([len(np.nonzero(row >= f.cfg["threshold"])[0]) for row in a[zones[0][0]:zones[0][1]]])
        add0 = VerticalStretcher.forward(zones, a.shape[0], zones[0][0])
        add1 = VerticalStretcher.forward(zones, a.shape[0], zones[0][1])
        w_dst = np.median([len(np.nonzero(row >= f.cfg["threshold"])[0]) for row in b[int(add0):int(add1)]])
        assert abs(w_dst - w_src) <= 1.0, r.id


def test_fence_zones_cover_content_and_keep_proportion(S):
    ts = make_ts(S, 1)
    b = compound(ts, r"$\left[\frac{\frac{a}{b}}{\frac{c}{d}}\right]$", "delim")
    fences = b.glyphs("fence")
    assert len(fences) == 2
    body = Box(items=[i for i in b.items if not (isinstance(i, GlyphItem) and i.role == "fence")])
    _, _, cy0, cy1 = ts.attacher.extent(body)
    m = ts.cfg["fences"]["margin"]
    for fe in fences:
        assert "~vs" in fe.rec.id and fe.rec.origin                    # віртуальний розтягнутий гліф
        assert fe.sy == pytest.approx(fe.sx, rel=0.02)                 # кінці — у своїй пропорції
        top, bot = ink_rows(S.lib, fe.rec)
        assert fe.y + top * fe.sy == pytest.approx(cy1 + m, abs=0.01)
        assert fe.y + bot * fe.sy == pytest.approx(cy0 - m, abs=0.01)


def test_rendered_stroke_width_like_normal_glyph(S):
    """Товщина вертикального штриха розтягнутої дужки на сторінці — як у нерозтягнутого гліфа того ж масштабу."""
    r = S.lib.variants("[@2")[0]
    sg = StretchedGlyphs(S.lib, S.cfg["typeset"]["stretch"])
    r2 = sg.make(r, r.h_px)
    from hw.typeset.render import glyph_matrix_xy

    def width(rec):
        A = np.zeros((900, 300), np.float32)
        k = 120 / rec.step_px
        S.raster.draw(A, rec, glyph_matrix_xy(rec, 100, 700, k, k, 0.0), thick_k=1.0)
        m = (A > 0.35).astype(np.uint8)
        d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        ys = np.nonzero(m.any(1))[0]
        mid = d[ys[0] + (ys[-1] - ys[0]) // 3: ys[-1] - (ys[-1] - ys[0]) // 3]
        return 2 * np.median(mid.max(1)[mid.max(1) > 0])
    assert width(r2) == pytest.approx(width(r), rel=0.1)


def test_fallbacks_and_modes(S):
    sg = StretchedGlyphs(S.lib, S.cfg["typeset"]["stretch"])
    r = S.lib.variants("[@2")[0]
    assert sg.make(r, -10) is None and sg.make(r, 0) is None             # нижче природного — не тягнути
    dot = S.lib.variants(".")[0]
    assert sg.make(dot, 50) is None                                     # немає прямих ділянок
    ts = make_ts(S, 1)
    g, _ = ts.tall.fit(r, -0.5, 1.5, 0.5, "uniform")
    it = g.glyphs()[0]
    assert it.rec is r and it.sy != pytest.approx(it.sx)
    with pytest.raises(ValueError):
        ts.tall.fit(r, 0, 1, 0.5, "wrong")
    b = compound(ts, r"$F\Big|_{a}^{b}$", "subst")
    assert all("~vs" not in i.rec.id for i in b.glyphs("subst"))       # риска підстановки — рівномірно


def test_integral_sign_stretched_on_zones(S):
    ts = make_ts(S, 1)
    b = compound(ts, r"$\int_{0}^{1}$", "int")
    sign = b.glyphs("int")[0]
    if ts.tall.stretched.zones(S.lib.base[sign.rec.origin or sign.rec.id]):
        assert "~vs" in sign.rec.id and sign.sy == pytest.approx(sign.sx, rel=0.03)


def test_virtual_glyph_not_in_library_and_calib_from_origin(S):
    sg = StretchedGlyphs(S.lib, S.cfg["typeset"]["stretch"])
    r = S.lib.variants("(@2")[0]
    r2 = sg.make(r, 40)
    assert r2.id not in S.lib.base and all(r2.id != x.id for x in S.lib.variants("(@2"))
    assert S.raster.edge_table_for(r2) is S.raster.edge_table_for(r)


def test_stretch_sheet(S, tmp_path):
    p = stretch_sheet(S.lib, str(tmp_path / "s.png"), S.cfg["typeset"]["stretch"], keys=("[@2", "(@2"))
    img = cv2.imread(p)
    assert img is not None and img.shape[0] > 100

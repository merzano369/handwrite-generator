"""Тести етапу 6.1 — верстка формул (на справжніх гліфах і ваших фото).

  python -m pytest tests -q
"""
from __future__ import annotations

import copy
import glob
import math
import os
import random
import re

import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.core.config import ROOT
from hw.markup.inline import Gap, Piece, parse_line
from hw.markup.mathtree import parse_math, protect_text
from hw.pipeline import Setup
from hw.typeset.box import GlyphItem, StrokeItem
from hw.typeset.ink import extent
from hw.typeset.typesetter import Compound, Typesetter


@pytest.fixture(scope="module")
def S():
    s = Setup(7)
    s.lib.apply({})                     # механіка — на сирих гліфах (ваші правки перевіряються в test_glyph_edit)
    return s


def ts_with(S, **over):
    """Typesetter з власними налаштуваннями (розділ.ключ=значення)."""
    cfg = copy.deepcopy(S.cfg["typeset"])
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    return Typesetter(cfg, S.lib, S.picker, S.spacer, random.Random(1), S.lib.bank_words())


def compound(ts, src, kind=None):
    at = [a for a in ts.atoms(src) if isinstance(a, Compound)]
    assert at, f"немає складеної конструкції в {src}"
    if kind:
        at = [a for a in at if a.box.kind == kind]
        assert at, f"немає {kind} у {src}"
    return at[0]


def sub_extent(ts, box, role):
    from hw.typeset.box import Box
    b = Box(items=[i for i in box.items if isinstance(i, GlyphItem) and i.role == role])
    return extent(b, ts.profiles)


def SOLUTION_FORMULAS():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "solutions", "*.txt"))):
        for line in open(f, encoding="utf-8"):
            out += re.findall(r"\$([^$]*)\$", line)
    return out


# ---------------------------------------------------------------- парсер ----

def test_parser_all_solution_formulas():
    fs = SOLUTION_FORMULAS()
    assert len(fs) > 100
    kinds = {}

    def walk(n):
        kinds[n.kind] = kinds.get(n.kind, 0) + 1
        for c in n.children:
            walk(c)
        for k in ("sup", "sub"):
            if n.extra.get(k) is not None:
                walk(n.extra[k])
        for row in n.extra.get("rows") or []:
            for c in row:
                walk(c)
    for f in fs:
        walk(parse_math(protect_text(f)[0]))
    assert kinds["frac"] >= 100 and kinds["sqrt"] >= 10 and kinds["cases"] >= 5 and kinds["subst"] >= 10


def test_all_solutions_typeset_no_missing(S):
    ts = S.make_typesetter(S.picker, S.spacer, "test-all")
    n = 0
    for f in SOLUTION_FORMULAS():
        n += sum(isinstance(a, Compound) for a in ts.atoms(f))
    assert n > 100
    assert ts.missing == set(), f"немає гліфів: {ts.missing}"


# ------------------------------------------------------------------ дріб ----

def _frac_geom(ts, src=r"\frac{1-1,06}{\sigma}"):
    c = compound(ts, src, "frac").box
    bar = c.strokes("frac")[0]
    ys = [y for _, y in bar.pts]
    nx0, nx1, ny0, ny1 = sub_extent(ts, c, "num")
    dx0, dx1, dy0, dy1 = sub_extent(ts, c, "den")
    return c, bar, ys, (nx0, nx1, ny0, ny1), (dx0, dx1, dy0, dy1)


def test_frac_geometry_matches_config(S):
    ts = ts_with(S, frac__tilt=0.0, frac__tilt_sd=0.0, frac__bow_sd=0.0)
    fc = ts.cfg["frac"]
    c, bar, ys, n, d = _frac_geom(ts)
    assert max(ys) - min(ys) < 1e-9                               # без нахилу — рівна
    y = ys[0]
    assert y == pytest.approx(fc["bar_h"])
    assert n[2] - (y + bar.width / 2) == pytest.approx(fc["num_gap"], abs=1e-6)   # чисельник над рискою
    assert (y - bar.width / 2) - d[3] == pytest.approx(fc["den_gap"], abs=1e-6)   # знаменник під рискою
    assert (n[0] + n[1]) / 2 == pytest.approx((d[0] + d[1]) / 2, abs=1e-6)        # один над одним
    L = bar.pts[-1][0] - bar.pts[0][0]
    wide = max(n[1] - n[0], d[1] - d[0])
    assert L >= fc["min_bar_ratio"] * wide - 1e-9
    assert L == pytest.approx(max(wide + fc["over_l"] + fc["over_r"], fc["min_bar_ratio"] * wide, fc["min_bar"]))


def test_frac_follows_bar_height(S):
    a = _frac_geom(ts_with(S, frac__tilt_sd=0.0, frac__bow_sd=0.0, frac__bar_h=0.42))
    b = _frac_geom(ts_with(S, frac__tilt_sd=0.0, frac__bow_sd=0.0, frac__bar_h=0.55))
    assert b[3][2] - a[3][2] == pytest.approx(0.13, abs=1e-6)     # чисельник
    assert b[4][3] - a[4][3] == pytest.approx(0.13, abs=1e-6)     # знаменник


def test_frac_geometry_independent_of_spacing(S):
    from hw.spacing.spacer import Spacer
    cfg = dict(S.cfg["spacing"], default=0.3, table={})
    sp = Spacer(cfg, random.Random(0), profiles=S.spacer.profiles)
    ts0 = ts_with(S, frac__tilt=0.0, frac__tilt_sd=0.0, frac__bow_sd=0.0)   # без нахилу: кінці риски не залежать від її довжини
    ts1 = Typesetter(ts0.cfg, S.lib, S.picker, sp, random.Random(1), S.lib.bank_words())
    g0, g1 = _frac_geom(ts0), _frac_geom(ts1)
    assert g0[2] == pytest.approx(g1[2])                          # висота риски
    assert g0[3][2] == pytest.approx(g1[3][2]) and g0[4][3] == pytest.approx(g1[4][3])


def test_frac_bar_drawn_from_long_handwritten_line(S):
    assert S.typeset is not None
    src = S.typeset.strokes.sources
    assert src and all(s.startswith("u007c_h2") for s in src[:3])  # ваші дворядкові «|», повернуті на 90°


def test_frac_rendered_gaps(S):
    """На рендері: проміжки риска–чисельник/знаменник = config (±0,03 кроку: товщина, розмиття, ресемплінг)."""
    from hw.typeset.render import draw_compound
    from hw.typeset.box import Box
    ts = ts_with(S, frac__tilt=0.0, frac__tilt_sd=0.0, frac__bow_sd=0.0)
    comp = compound(ts, r"\frac{x+1}{2}", "frac")
    step = 120.0
    g = FlatGeom(W=800, H=600, step=step, top=350, n=1, x0=10, x1=790)

    def layer(items):
        A = np.zeros((600, 800), np.float32)
        part = Compound(Box(comp.box.w, comp.box.h, comp.box.d, items, "frac"), "SYMBOL", "SYMBOL", None)
        draw_compound(A, part, g, 0, 100.0, 1.0, S.raster, S.typeset.strokes, random.Random(0))
        return A > 0.3
    bar = layer(comp.box.strokes())
    num = layer(comp.box.glyphs("num"))
    den = layer(comp.box.glyphs("den"))
    rows = lambda m: np.nonzero(m.any(1))[0]
    fc = ts.cfg["frac"]
    assert (rows(bar).min() - rows(num).max() - 1) / step == pytest.approx(fc["num_gap"], abs=0.03)
    assert (rows(den).min() - rows(bar).max() - 1) / step == pytest.approx(fc["den_gap"], abs=0.03)
    assert (350 - rows(bar).mean()) / step == pytest.approx(fc["bar_h"], abs=0.03)


def test_ops_next_to_frac_raised_to_bar(S):
    ts = ts_with(S)
    at = ts.atoms(r"x=-\frac{1}{2}")
    minus = next(a for a in at if isinstance(a, Piece) and a.key == "−")
    assert minus.dy == pytest.approx(ts.cfg["frac"]["bar_h"] - ts._op_center)
    plain = next(a for a in ts.atoms("x=-1") if isinstance(a, Piece) and a.key == "−")
    assert plain.dy == 0.0


def test_inline_style_flattens(S):
    ts = ts_with(S, frac__style="inline")
    c = compound(ts, r"\frac{1}{2}")
    assert not c.box.strokes() and any(i.rec.key == "/" for i in c.box.glyphs())


# --------------------------------------------------------------- індекси ----

def test_simple_scripts_are_line_pieces(S):
    ts = ts_with(S, scripts__edge_px=2.5)
    at = ts.atoms("x^2+a_1")
    sc = ts.cfg["scripts"]
    sup = next(a for a in at if isinstance(a, Piece) and a.key == "2")
    sub = next(a for a in at if isinstance(a, Piece) and a.key == "1")
    assert sup.scale == pytest.approx(sc["scale"]) and sup.dy == pytest.approx(sc["sup_dy"])
    assert sub.dy == pytest.approx(sc["sub_dy"]) and sup.edge_px == 2.5


def test_complex_script_box(S):
    ts = ts_with(S)
    c = compound(ts, r"e^{\frac{x}{2}}", "script")
    sup = [i for i in c.box.items if getattr(i, "role", "") in ("sup", "num", "den")]
    assert sup and min(i.y for i in c.box.glyphs("num")) > 0.2


def test_edge_px_changes_resolution(S):
    """Своя роздільна здатність гліфа (згладжування дозволене blur_max): більша ширина краю — м'якший край."""
    from hw.glyph_render.raw import GlyphRasterizer, edge_width
    from hw.typeset.render import glyph_matrix_xy
    gr = S.cfg["glyph_render"]
    R = GlyphRasterizer(S.lib, dict(gr, resolution=dict(gr["resolution"], blur_max=3.0)))
    r = S.lib.variants("2")[0]
    out = []
    for e in (2.0, 7.0):
        A = np.zeros((300, 300), np.float32)
        k = 100 / r.step_px
        R.draw(A, r, glyph_matrix_xy(r, 100, 200, k, k, 0.0), edge_px=e)
        out.append(edge_width(A))
    assert out[1] > out[0] * 1.5


@pytest.mark.parametrize("src,kind,role", [(r"\int_{0}^{1}x", "int", "int"), (r"\Big|_{0}^{\pi}", "subst", "subst"),
                                           (r"\int_{0}^{1}x", "int", "sup")])
def test_small_tall_glyphs_not_blurred(S, src, kind, role):
    """∫ (тягнеться по ділянках, масштаб ~0,6), риска підстановки (|@2 ×0,5) і межі: рендер не робить край
    м'якшим, ніж у того самого гліфа без фільтра роздільності, а ядро штриха лишається темним
    (без «акварельного» розмиття). Перевіряється на кількох виборах варіантів."""
    from hw.glyph_render.raw import GlyphRasterizer, edge_width
    from hw.typeset.render import glyph_matrix_xy, thick_k
    gr = S.cfg["glyph_render"]
    plain = GlyphRasterizer(S.lib, dict(gr, resolution=dict(gr["resolution"], enabled=False)))
    st = 125.0
    def render(R, it):
        A = np.zeros((900, 700), np.float32)
        k = st / it.rec.step_px
        R.draw(A, it.rec, glyph_matrix_xy(it.rec, 250, 650, k * it.sx, k * it.sy, 0.0), thick_k=thick_k(it.sx, it.sy))
        return A
    from hw.glyphs.library import VariantPicker
    from hw.spacing.spacer import Spacer
    for seed in range(4):                         # свої picker/spacer — не зсуває вибір варіантів іншим тестам
        ts = Typesetter(S.cfg["typeset"], S.lib, VariantPicker(S.lib, random.Random(seed)),
                        Spacer(S.cfg["spacing"], random.Random(seed), profiles=S.spacer.profiles),
                        random.Random(seed), S.lib.bank_words())
        it = compound(ts, src, kind).box.glyphs(role)[0]
        A, A0 = render(S.raster, it), render(plain, it)
        assert edge_width(A) <= edge_width(A0) * 1.03, (it.rec.id, edge_width(A), edge_width(A0))
        assert np.percentile(A[A > 0.05], 90) >= 0.95, it.rec.id


# ----------------------------------------------------------------- корінь ----

def roof_parts(c):
    from hw.typeset.box import JoinItem, SegmentItem
    return [i for i in c.items if isinstance(i, SegmentItem)], [i for i in c.items if isinstance(i, JoinItem)]


def test_sqrt_roof(S):
    """Дах — шматки вашої лінії: перший починається на overlap ДО точки виходу знака (заходить у перекладину),
    дах горизонтальний, за чорнилом виразу на overhang."""
    ts = ts_with(S, sqrt_roof__overhang_jitter=0.0, sqrt_roof__tilt_sd=0.0)
    rc = ts.cfg["sqrt_roof"]
    c = compound(ts, r"\sqrt{a^2-x^2}", "sqrt").box
    segs, _ = roof_parts(c)
    assert segs and not c.strokes("sqrt")
    rad = c.glyphs("radical")[0]
    ex = ts.builders["sqrt"].exit_point(rad.rec, ts)
    tx = rad.x + ex.x / rad.rec.step_px * rad.sx
    ty = rad.y + (rad.rec.baseline_px - ex.y) / rad.rec.step_px * rad.sy
    assert segs[0].x == pytest.approx(tx - rc["overlap"]) and segs[0].y == pytest.approx(ty)
    assert all(s.angle == pytest.approx(0.0) for s in segs)
    from hw.typeset.box import Box
    bx1 = extent(Box(items=[i for i in c.glyphs() if i.role != "radical"]), ts.profiles)[1]   # вираз зі степенями
    end = segs[-1].pts[-1][0]
    assert end == pytest.approx(bx1 + rc["overhang"], abs=0.02)                   # за виразом
    assert rad.sx == pytest.approx(rad.sy)                                         # size: natural — без сплющування


def test_sqrt_roof_over_scripts_option(S):
    def roof_y(over):
        ts = ts_with(S, sqrt__roof_over_scripts=over, sqrt_roof__tilt_sd=0.0)
        c = compound(ts, r"\sqrt{a^2}", "sqrt").box
        segs, _ = roof_parts(c)
        return min(y - s.width / 2 for s in segs for _, y in s.pts), sub_extent(ts, c, "sup")[3]
    low, sup_top = roof_y(False)
    high, _ = roof_y(True)
    assert high > low and high >= sup_top                    # true — дах над степенем; false — степінь може стирчати


# --------------------------------------------------------- дужки, інтеграл ----

def test_tall_parentheses_around_fraction(S):
    ts = ts_with(S)
    c = compound(ts, r"\varphi(\frac{1-1,06}{\sigma})", "delim").box
    fences = c.glyphs("fence")
    # дужки росли під дріб: ступінь драбини (size: natural) — однорядкова «(», розтягнута (дріб нижчий за «(@2»)
    assert {f.rec.key for f in fences} == {"(", ")"} and all("~vs" in f.rec.id for f in fences)
    _, _, cy0, cy1 = extent(type(c)(items=[i for i in c.items if getattr(i, "role", "") != "fence"]), ts.profiles)
    for f in fences:
        fe = sub_extent(ts, type(c)(items=[f]), "fence")
        assert fe[3] >= cy1 - 0.02 and fe[2] <= cy0 + 0.02


def test_integral_limits_side_and_separated(S):
    ts = ts_with(S)
    ic = ts.cfg["int"]
    c = compound(ts, r"\int_{-\infty}^{\frac{\pi}{2}}", "int").box
    sign = sub_extent(ts, c, "int")
    sup = sub_extent(ts, c, "sup") if c.glyphs("sup") else sub_extent(ts, c, "num")
    sub = sub_extent(ts, c, "sub")
    assert sup[0] > sign[0] and sub[0] > sign[0]                                     # праворуч від знака
    assert sup[2] - sub[3] >= ic["limit_sep"] - 1e-6                                 # не налазять


def test_neighbour_does_not_dive_between_limits(S):
    """Після «|ₐᵇ» сусід не заходить під межі: між рамками чорнила."""
    from hw.layout.simple import DEFAULTS as LD, Layout
    g = FlatGeom(W=2000, H=600, step=120, top=300, n=1, x0=20, x1=1980)
    L = Layout(S.picker, S.spacer, dict(LD, header_title="", header_margin=""), {"odd": g, "even": g}, [], None,
               S.make_typesetter(S.picker, S.spacer, "t-dive"))
    L.add_line(parse_line(r"$e^t\Big|_{-\infty}^{x}=e^x$", [], True))
    pl = L.pages[0].placed
    k = next(i for i, p in enumerate(pl) if isinstance(p.box.piece, Compound))
    comp, eq = pl[k], pl[k + 1]
    cx1 = comp.x / 120 + extent(comp.box.piece.box, S.typesetter.profiles)[1]
    eq_left = eq.x / 120 + S.spacer.profiles.get(eq.box.rec).ink_left
    assert eq_left >= cx1 + 0.02


# -------------------------------------------------------------- системи ----

def test_cases_rows_do_not_overlap(S):
    ts = ts_with(S)
    cc = ts.cfg["cases"]
    c = compound(ts, r"\begin{cases}0, & x\le-1\\ \frac{x+1}{2}, & -1<x\le1\\ 1, & x>1\end{cases}", "cases").box
    assert c.glyphs("fence")[0].rec.key == "{@3"
    rows = sorted({round(i.y, 6) for i in c.glyphs("row")}, reverse=True)
    assert len(rows) >= 3
    # рядки за чорнилом не перетинаються (з урахуванням дробу в другому рядку)
    by_row = []
    for it in c.glyphs("row") + c.glyphs("num") + c.glyphs("den"):
        by_row.append(it)
    fe = sub_extent(ts, c, "fence")
    _, _, gy0, gy1 = extent(type(c)(items=[i for i in c.items if getattr(i, "role", "") != "fence"]), ts.profiles)
    assert fe[3] >= gy1 - 0.03 and fe[2] <= gy0 + 0.03                           # дужка накриває всі рядки


def test_bracket_closed_both_sides(S):
    ts = ts_with(S)
    c = compound(ts, r"\bracket{x=c\sin t, & dx=c\cos t\\ x=0}", "bracket").box
    # квадратна дужка з обох боків (ступінь драбини — за висотою рядків: тут «[», розтягнута на 2 рядки)
    fences = c.glyphs("fence")
    assert sorted(f.rec.key for f in fences) == ["[", "]"] and all("~vs" in f.rec.id for f in fences)


# ------------------------------------------------------------ без таблиць ----

ROWTABLE = r"\rowtable{X|0|1}{P|0,4|0,6}"


def test_rowtable_rejected_by_both_parsers():
    """Таблиць немає: \\rowtable — помилка розмітки з підказкою, а не мовчазний пропуск."""
    from hw.markup.inline import MarkupError
    from hw.markup.mathtree import ParseError
    with pytest.raises(ParseError, match="таблиці не підтримуються"):
        parse_math(ROWTABLE)
    with pytest.raises(MarkupError, match="таблиці не підтримуються"):
        parse_line(f"${ROWTABLE}$", [])


def test_typesetter_has_no_table(S):
    ts = ts_with(S)
    assert "table" not in ts.builders
    assert "table" not in S.cfg["typeset"] and "table" not in S.cfg["typeset"]["strokes"]["styles"]
    with pytest.raises(Exception, match="таблиці не підтримуються"):
        ts.atoms(ROWTABLE)


def test_solutions_and_examples_without_tables():
    """Розв'язки й приклади розмітки не містять таблиць; ряд розподілу — рядками «X: …», «P: …»."""
    files = glob.glob(os.path.join(ROOT, "solutions", "*.txt")) + glob.glob(os.path.join(ROOT, "examples", "*.txt"))
    assert files
    bad = [f for f in files if "rowtable" in open(f, encoding="utf-8").read()]
    assert bad == []


def test_distribution_row_as_lines(S):
    """Ряд розподілу без таблиці верстається звичайним рядком: без ліній, без складених конструкцій."""
    ts = ts_with(S)
    for src in (r"X:\ 0;\ 1;\ 2;\ 3", r"P:\ 0,028;\ 0,306;\ 0,504;\ 0,162"):
        atoms = ts.atoms(src)
        assert atoms and not any(isinstance(a, Compound) for a in atoms)
    assert ts.missing == set()


# ------------------------------------------------------------ верстка ----

def test_text_lines_unchanged_by_typeset(S):
    """Рядок без формул розставляється однаково з typeset і без нього."""
    from hw.core.rng import Rng
    from hw.glyphs.library import VariantPicker
    from hw.layout.simple import DEFAULTS as LD, Layout
    from hw.spacing.spacer import Spacer

    def run(with_ts):
        rng = Rng(5)
        pk = VariantPicker(S.lib, rng.stream("variants"))
        sp = Spacer(S.cfg["spacing"], rng.stream("spacing"), profiles=S.spacer.profiles)
        g = FlatGeom(W=3000, H=900, step=120, top=150, n=6, x0=40, x1=2960)
        L = Layout(pk, sp, dict(LD, header_title="", header_margin=""), {"odd": g, "even": g}, S.lib.bank_words(), None,
                   S.make_typesetter(pk, sp, "t") if with_ts else None)
        L.add_task(["Знайти ймовірність того, що виграє команда"], first=True)
        return [(p.line, round(p.x, 6), p.box.rec.id) for p in L.pages[0].placed]
    assert run(True) == run(False)


def test_disabled_typeset_flattens(S):
    s2 = Setup(7, sets=["typeset.enabled=false"])
    assert s2.typesetter is None
    parts = parse_line(r"$\frac{1}{2}$", [], s2.typesetter is not None)
    assert all(isinstance(i, (Piece, Gap)) for p in parts for i in p.items)


def test_tall_lines_get_room_on_pages(S):
    """Сторінки з розв'язків: чорнило сусідніх рядків заходить одне в одне не більше, ніж дозволено (layout.tall_lines)."""
    from hw.layout import simple as LS
    files = sorted(glob.glob(os.path.join(ROOT, "solutions", "*.txt")))[:3]
    L = LS.compose(files, S.picker, S.spacer, S.cfg["layout"], S.geoms(), S.lib.bank_words(), None,
                   S.make_typesetter(S.picker, S.spacer, "t-pages"))
    tol = S.cfg["layout"]["tall_lines"]["overlap"]
    for pg in L.pages:
        lines = {}
        for p in pg.placed:
            t, d = L._ink_v(p.box)
            lo, hi = lines.get(p.line, (0.0, 0.0))
            lines[p.line] = (min(lo, d), max(hi, t))
        ks = sorted(lines)
        for a, b in zip(ks, ks[1:]):
            assert (lines[b][1] - lines[a][0]) - (b - a) <= tol + 1e-6, (pg.number, a, b)


# ------------------------------------------------------------- виміри ----

def test_fraction_measurement_from_photos(tmp_path):
    """Геометрія дробів з ваших фото: перевірені дроби знаходяться, медіана висоти риски — як у config."""
    from hw.typeset.measure import fit, measure_all
    p = measure_all(os.path.join(ROOT, "inputs", "samples"), str(tmp_path))
    r = fit(p, os.path.join(ROOT, "inputs", "samples", "fraction_labels.yaml"))
    assert r["n"] == 8
    assert r["bar_h"]["median"] == pytest.approx(0.42, abs=0.01)
    assert r["num_gap"]["median"] == pytest.approx(0.105, abs=0.01)


# ------------------------------------------------- корінь: правки 2026-11-26 ----

@pytest.mark.parametrize("src", [r"\sqrt{2}", r"\sqrt{D(X)}", r"\sqrt{a^2-x^2}", r"\sqrt{\frac{c^2}{2}}"])
def test_sqrt_body_close_to_radical(S, src):
    """Вираз — впритул до висхідного штриха знака (зазор gap між чорнилом), не після кінця перекладини."""
    from hw.typeset.ink import profile
    from hw.typeset.box import Box
    for seed in range(3):                                  # різні варіанти вашого «√»
        ts = ts_with(S, sqrt_roof__overhang_jitter=0.0)
        ts.rng = random.Random(seed)
        c = compound(ts, src, "sqrt").box
        rad = c.glyphs("radical")[0]
        body = Box(items=[i for i in c.items if isinstance(i, GlyphItem) and i.role != "radical"]
                   + [i for i in c.items if isinstance(i, StrokeItem) and i.kind != "sqrt"])
        bx0, bx1, by0, by1 = extent(body, ts.profiles)
        rp = profile(Box(w=c.w, items=[rad]), ts.profiles)
        bp = profile(Box(w=c.w, items=body.items), ts.profiles)
        # зазор — до ВИСХІДНОГО ШТРИХА (правий край чорнила знака нижче гачка, x_low), а не до будь-якого чорнила
        # знака: у «√» v3 кінець перекладини загинається вниз, і в розтягнутому знаку (над дробом) цей загин
        # опускається на висоту виразу — але ПРАВІШЕ від нього, над виразом; це не налізання на штрих
        x_low = rad.x + ts.builders["sqrt"].shape(rad.rec, ts)[0] / rad.rec.step_px * rad.sx
        rp.right = np.minimum(rp.right, x_low)
        # зазор на ОДНАКОВІЙ висоті (смуги профілю), лише на висоті виразу під перекладиною
        gaps = []
        for i, (r_) in enumerate(rp.right):
            h = rp.y0 + (i + 0.5) * rp.bin
            if not (by0 <= h <= by1) or not np.isfinite(r_):
                continue
            j = int((h - bp.y0) / bp.bin)
            if 0 <= j < len(bp.left) and np.isfinite(bp.left[j]):
                gaps.append(bp.left[j] - r_)
        assert gaps, (src, seed)
        assert min(gaps) >= -0.01, (src, seed, min(gaps))                      # не налазить на штрих
        assert min(gaps) <= ts.cfg["sqrt"]["gap"] + 0.15, (src, seed, min(gaps))   # і не відсунуто за перекладину


def test_sqrt_bar_above_body_and_scripts_under_roof(S):
    ts = ts_with(S, sqrt_roof__tilt_sd=0.0)
    sc = ts.cfg["sqrt"]
    for seed in range(3):
        ts.rng = random.Random(seed)
        c = compound(ts, r"\sqrt{a^2-x^2}", "sqrt").box
        rad = c.glyphs("radical")[0]
        x_low, bar_bottom = ts.builders["sqrt"].shape(rad.rec, ts)
        bar_low = rad.y + (rad.rec.baseline_px - bar_bottom - 1) / rad.rec.step_px * rad.sy
        top_all = max(sub_extent(ts, c, "body")[3], sub_extent(ts, c, "sup")[3])
        assert bar_low >= top_all + sc["bar_clear"] - 1e-6               # перекладина над виразом зі степенем
        segs, _ = roof_parts(c)
        roof_bottom = min(y - s.width / 2 for s in segs for _, y in s.pts[1:])
        assert roof_bottom >= sub_extent(ts, c, "sup")[3] - 1e-6          # «²» під дахом


def test_sqrt_roof_is_your_line_unscaled(S):
    """Шматки даху — ваш гліф-лінія в масштабі рядка (як інші гліфи), товщина — ваша (з точок лінії)."""
    ts = ts_with(S)
    for src in (r"\sqrt{2}", r"\sqrt{D(X)}"):
        c = compound(ts, src, "sqrt").box
        for sg in roof_parts(c)[0]:
            assert sg.scale == 1.0 and sg.rec.key == ts.cfg["sqrt_roof"]["piece"]
            assert sg.width == pytest.approx((sg.rec.entry.width + sg.rec.exit.width) / 2 / sg.rec.step_px)


# ------------------------------------------- ② компенсація товщини штриха ----

def _stroke_w(A):
    import cv2
    m = (A > 0.5).astype(np.uint8)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ridge = (d >= cv2.dilate(d, np.ones((3, 3), np.uint8))) & (d > 0.5)
    return float(2 * np.mean(d[ridge]))


@pytest.mark.parametrize("key", ["2", "а", "x"])
def test_thickness_kept_when_scaled(S, key):
    """Зменшений (степінь ×0,65) і збільшений (×1,8) гліф — товщина штриха як у гліфа рядка (±25 %);
    без компенсації — помітно тонший/товщий."""
    from hw.typeset.render import glyph_matrix_xy
    r = S.lib.variants(key)[0]

    def width(k, tk):
        A = np.zeros((520, 520), np.float32)
        kk = 120 / r.step_px * k
        S.raster.draw(A, r, glyph_matrix_xy(r, 100, 380, kk, kk, 0.0), thick_k=tk)
        return _stroke_w(A)
    base = width(1.0, 1.0)
    for k in (0.65, 1.8):
        off, on = width(k, 1.0), width(k, k)
        assert abs(on - base) <= 0.25 * base, (key, k, base, on)
        assert abs(on - base) < abs(off - base), (key, k, base, off, on)


def test_thickness_offset_keeps_texture_and_direction():
    """Зсув межі за картою відстаней: + ширше, − вужче; усередині штриха альфа (текстура) не змінюється."""
    from hw.glyph_render.thickness import ThicknessCompensator
    rng = np.random.default_rng(0)
    a = np.zeros((40, 60), np.float32)
    a[15:25, 10:50] = 0.6 + 0.4 * rng.random((10, 40))            # «штрих» з нерівною щільністю
    grow, p1 = ThicknessCompensator.offset(a, 2.0, 0.35)
    shrink, p2 = ThicknessCompensator.offset(a, -2.0, 0.35)
    area = lambda x: int((x > 0.35).sum())
    assert area(grow) > area(a) > area(shrink)
    core = grow[p1 + 18:p1 + 22, p1 + 15:p1 + 45]
    assert np.allclose(core, a[18:22, 15:45])                    # текстура всередині — та сама
    assert ThicknessCompensator.offset(a, 0.0, 0.35)[0] is a


def test_thickness_disabled_is_identity(S):
    from hw.glyph_render.raw import DEFAULTS as RD, GlyphRasterizer
    cfg = copy.deepcopy(S.cfg["glyph_render"])
    cfg["thickness"]["enabled"] = False
    R = GlyphRasterizer(S.lib, cfg)
    r = S.lib.variants("2")[0]
    a0, p0 = R.source(r, 1.0, None, 1.0)
    a1, p1 = R.source(r, 1.0, None, 0.65)
    assert p0 == p1 and np.array_equal(a0, a1)


# ---------------------------------------------------- ⑥ лінія рукою ----

def test_handline_ends_fade_and_wave_bounded():
    from hw.typeset.handline import HandLine, STYLE_DEFAULTS
    st = dict(STYLE_DEFAULTS, flick_len=0.0)
    H = HandLine(st)
    step = 120.0
    pts = np.array([[0.0, 100.0], [300.0, 100.0]])
    P, w, d = H.build(pts, 5.0, 0.8, step, random.Random(3))
    mid = slice(len(w) // 3, 2 * len(w) // 3)
    assert w[-1] <= 5.0 * st["end_width"] * (1 + st["width_jitter"]) + 1e-6   # кінець тоншає …
    assert d[-1] <= 0.8 * st["end_density"] * (1 + st["density_jitter"]) + 1e-6  # … і згасає
    assert d[mid].min() > d[-1] * 1.5                                          # плавно, не обрубано
    assert np.abs(np.diff(d[-int(st["end_len"] * step):])).max() < 0.1           # без стрибка
    assert np.abs(P[:, 1] - 100.0).max() <= st["wave_amp"] * step * 1.5 + 1e-6   # хвиля мала
    assert np.abs(P[:, 1] - 100.0).max() > 0.1                                  # але є (не ідеально рівна)
    P2, _, _ = H.build(pts, 5.0, 0.8, step, random.Random(3))
    assert np.array_equal(P, P2)                                                # детерміновано


def test_handline_flick_within_angle():
    from hw.typeset.handline import HandLine, STYLE_DEFAULTS
    st = dict(STYLE_DEFAULTS, wave_amp=0.0, flick_len=0.1, flick_deg=[5.0, 10.0])
    P, _, _ = HandLine(st).build(np.array([[0.0, 0.0], [300.0, 0.0]]), 5.0, 0.8, 120.0, random.Random(1))
    rise = -(P[-1, 1] - P[-13, 1])                                              # y вниз → угору = мінус
    assert rise > 0                                                             # загин угору
    assert rise <= math.tan(math.radians(10.0)) * 12.0 * 1.1


def test_stroke_styles_per_kind(S):
    """Кожен вид лінії має свій стиль; дах кореня — не HandLine, а ваші лінії як є (sqrt_roof)."""
    st = S.cfg["typeset"]["strokes"]["styles"]
    assert set(st) >= {"frac", "box"} and "sqrt" not in st and "table" not in st
    assert st["frac"]["end_len"] > 0
    assert set(S.typeset.strokes.styles) == set(st)


def test_sqrt_roof_thin_like_strokes(S):
    """Дах кореня — товщиною як штрих гліфа рядка (компенсація ② з масштабом рядка), а не як розтягнутий знак
    (size: fixed — знак масштабується); у size: natural і знак, і дах — у масштабі рядка."""
    ts = ts_with(S, sqrt__size="fixed")
    c = compound(ts, r"\sqrt{D(X)}", "sqrt").box
    rad = c.glyphs("radical")[0]
    for sg in roof_parts(c)[0]:
        assert sg.scale == 1.0 < rad.sy                                         # не масштаб розтягнутого знака
    c = compound(S.make_typesetter(S.picker, S.spacer, "t-roof"), r"\sqrt{D(X)}", "sqrt").box
    rad = c.glyphs("radical")[0]
    assert all(sg.scale == 1.0 for sg in roof_parts(c)[0]) and rad.sx == rad.sy == 1.0
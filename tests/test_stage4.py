"""Тести етапу 4 — відступи між чорнилом (на справжніх гліфах і фото).

  python -m pytest tests -q
"""
from __future__ import annotations

import math
import os
import random

import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.core.config import ROOT, load
from hw.core.rng import Rng
from hw.glyph_render.raw import DEFAULTS as RENDER_DEFAULTS, GlyphRasterizer
from hw.glyphs.library import GlyphLibrary, VariantPicker, apply_overrides
from hw.layout.simple import DEFAULTS as LAYOUT_DEFAULTS, Layout
from hw.markup.inline import Piece
from hw.render.page import ink_layer
from hw.spacing import classes as K
from hw.spacing.classes import Classifier
from hw.spacing.ink import InkGeometry, profile_from_mask
from hw.spacing.jitter import Jitter
from hw.spacing.spacer import DEFAULTS as SD, Spacer
from hw.spacing.table import GapTable


@pytest.fixture(scope="module")
def lib():
    """Сирі гліфи (без ручних правок glyphs/overrides.yaml): ці тести перевіряють механіку, а не ваші правки.
    Правки (bearings, baseline, scale, exclude, точки) перевіряються в test_glyph_edit.py."""
    L = GlyphLibrary.load()
    L.apply({})
    return L


@pytest.fixture(scope="module")
def cfg():
    return load("spacing", SD)


def _nojit(cfg):
    c = dict(cfg)
    c["jitter"] = {k: dict(v, pct=0.0, abs=0.0, long_chance=0.0) if k == "cursive" else dict(v, pct=0.0, abs=0.0)
                   for k, v in cfg["jitter"].items()}
    return c


# ---------------------------------------------------------------- класи ----

def test_classes_context(cfg):
    C = Classifier(cfg["classes"])
    assert C.classify(list("1,06")) == ["DIGIT", "DECIMAL", "DIGIT", "DIGIT"]
    assert C.classify(["a", ",", "b"]) == ["LETTER", "PUNCT", "LETTER"]          # не між цифрами — розділовий
    assert C.classify(["(", "−", "∞", ")"]) == ["OPEN", "UNARY", "SYMBOL", "CLOSE"]
    assert C.classify(["1", "−", "2"]) == ["DIGIT", "BIN", "DIGIT"]
    assert C.classify(["−", "x"])[0] == "UNARY"
    assert C.classify(["=", "−", "3"])[1] == "UNARY"
    assert C.base("w:sin") == "FUNC" and C.base("w:Знайти:") == "WORD"
    assert C.base("(@2") == "OPEN" and C.base("|") == "BAR" and C.base("ж") == "LETTER"


def test_unknown_class_in_config_rejected(cfg):
    with pytest.raises(ValueError):
        GapTable(dict(cfg, table={"DIGT|REL": 0.1}))
    with pytest.raises(ValueError):
        Classifier(dict(cfg["classes"], sets={"RELL": "="}))


# ------------------------------------------------------------- таблиця ----

def test_table_priority_kerning_context(cfg):
    T = GapTable(dict(cfg, default=0.1, table={"REL|DIGIT": 0.2, "REL|*": 0.15, "*|CLOSE": 0.05},
                      kerning={"=|1": 0.03}, context_scale={"text": 1.0, "math": 1.0, "script": 0.5}))
    assert T.lookup("REL", "DIGIT", "=", "2", "math", 1).source == "REL|DIGIT"
    assert T.lookup("REL", "LETTER", "=", "x", "math", 1).value == pytest.approx(0.15)
    assert T.lookup("DIGIT", "CLOSE", "1", ")", "math", 1).source == "*|CLOSE"
    assert T.lookup("DIGIT", "DIGIT", "1", "2", "math", 1).source == "default"
    r = T.lookup("REL", "DIGIT", "=", "1", "math", 1)
    assert r.value == pytest.approx(0.23) and r.source.endswith("+kern")
    assert T.lookup("REL", "DIGIT", "=", "2", "script", 0.65).value == pytest.approx(0.2 * 0.5 * 0.65)


# ------------------------------------------------------ між чорнилом ----

def test_ink_gap_independent_of_crop_padding(lib, cfg):
    """Та сама пара гліфів з різним запасом порожнечі в кропі → однаковий проміжок між чорнилом."""
    geo = InkGeometry(cfg["ink"])
    a, b = lib.variants("1")[0], lib.variants("2")[0]
    A, B = lib.alpha(a) > 0.25, lib.alpha(b) > 0.25
    L = profile_from_mask(A, a.baseline_px, a.step_px, cfg["ink"]["row_bin"])
    R = profile_from_mask(B, b.baseline_px, b.step_px, cfg["ink"]["row_bin"])
    pad = 15
    Lp = profile_from_mask(np.pad(A, ((0, 0), (0, pad))), a.baseline_px, a.step_px, cfg["ink"]["row_bin"])
    Rp = profile_from_mask(np.pad(B, ((0, 0), (pad, 0))), b.baseline_px, b.step_px, cfg["ink"]["row_bin"])
    g0 = geo.box_gap(0.12, L, 1, 0, R, 1, 0)
    g1 = geo.box_gap(0.12, Lp, 1, 0, Rp, 1, 0)
    assert g0 - g1 == pytest.approx(pad / a.step_px + pad / b.step_px, abs=0.01)   # рамка інша …
    assert geo.touch(L, 1, 0, R, 1, 0) + g0 == pytest.approx(geo.touch(Lp, 1, 0, Rp, 1, 0) + g1, abs=1e-6)  # … чорнило те саме


def _rendered_gaps(lib, cfg, text, step=120.0):
    """Рендер рядка без варіації → проміжки між чорнилом сусідніх гліфів, виміряні НА КАРТИНЦІ."""
    g = FlatGeom(W=2400, H=400, step=step, top=220, n=1, x0=40, x1=2360)
    sp = Spacer(_nojit(cfg), random.Random(0), lib)
    L = Layout(VariantPicker(lib, Rng(3).stream("variants")), sp, dict(LAYOUT_DEFAULTS, header_title="", header_margin=""),
               {"odd": g, "even": g}, [], None)
    L.add_task([text], first=True)
    pg = L.pages[0]
    raster = GlyphRasterizer(lib, dict(RENDER_DEFAULTS, resolution=dict(RENDER_DEFAULTS["resolution"], enabled=False)))
    geo = InkGeometry(cfg["ink"])
    out = []
    for p0, p1 in zip(pg.placed, pg.placed[1:]):
        A0 = np.zeros((400, 2400), np.float32)
        A1 = np.zeros((400, 2400), np.float32)
        from hw.render.page import glyph_transform
        raster.draw(A0, p0.box.rec, glyph_transform(g, 0, p0.x, p0.box.piece, p0.box.rec, 1.0))
        raster.draw(A1, p1.box.rec, glyph_transform(g, 0, p1.x, p1.box.piece, p1.box.rec, 1.0))
        P0 = profile_from_mask(A0 > cfg["ink"]["threshold"], 220, step, cfg["ink"]["row_bin"])
        P1 = profile_from_mask(A1 > cfg["ink"]["threshold"], 220, step, cfg["ink"]["row_bin"])
        boxed = p0.box.cls in cfg["ink"]["box_classes"] or p1.box.cls in cfg["ink"]["box_classes"]
        d = geo.touch(P0, 1, 0, P1, 1, 0, 0.0 if boxed else None) - P0.width   # обидва профілі — від x=0 сторінки
        out.append((p1.box.src, p1.box.ink_gap, d))
    return out


def test_rendered_gaps_match_table(lib, cfg):
    """Виміряний на рендері проміжок між чорнилом = значення таблиці (±0,02 кроку: ресемплінг, поріг)."""
    gaps = _rendered_gaps(lib, cfg, "$P(X<1)=0,05+12$")
    assert len(gaps) >= 10
    for src, want, got in gaps:
        assert got == pytest.approx(want, abs=0.02), (src, want, got)


def test_bearing_override_adds_space(lib, cfg):
    r = lib.variants("1")[0]
    r2 = apply_overrides(r, {"bearing_r": 0.05})
    sp = Spacer(_nojit(cfg), random.Random(0), lib)
    R = lib.variants("2")[0]
    g0 = sp.gap(Piece("1", math=True), r, "DIGIT", Piece("2", math=True), R, "DIGIT").box
    sp.profiles._p.pop(r.id, None)
    g1 = sp.gap(Piece("1", math=True), r2, "DIGIT", Piece("2", math=True), R, "DIGIT").box
    assert g1 - g0 == pytest.approx(0.05, abs=1e-6)


def test_box_mode_uses_plain_boxes(lib, cfg):
    sp = Spacer(dict(_nojit(cfg), mode="box"), random.Random(0), lib)
    r = sp.gap(Piece("1", math=True), lib.variants("1")[0], "DIGIT", Piece("2", math=True), lib.variants("2")[0], "DIGIT")
    assert r.box == pytest.approx(r.ink)


# ------------------------------------------------------------ варіація ----

def test_jitter_small_and_clipped():
    cfg = {"gap": {"pct": 6.0, "abs": 0.004, "clip": 2.0, "per_class": {"DECIMAL": 0.0}},
           "word": {"pct": 6.0, "abs": 0.008, "clip": 2.0},
           "cursive": {"pct": 8.0, "abs": 0.006, "clip": 2.5, "long_chance": 0.0, "long_extra": [0.1, 0.2]}}
    J = Jitter(cfg, random.Random(1))
    v = np.array([J.gap(0.12) for _ in range(20000)])
    sd = 0.12 * 0.06 + 0.004
    assert abs(v.std() - sd) < 0.2 * sd                       # σ як задано (з урахуванням обрізання)
    assert (np.abs(v - 0.12) <= 2.0 * sd + 1e-9).all()        # не більше clip·σ
    assert np.median(v) == pytest.approx(0.12, abs=0.001)
    d = np.array([J.gap(0.1, "DIGIT", "DECIMAL") for _ in range(500)])
    assert np.allclose(d, 0.1, atol=2 * 0.004 + 1e-9)         # per_class: свій pct (лишився abs, обрізаний 2σ)


def test_spacing_change_does_not_change_variants_or_joins(lib, cfg):
    from hw.joins import anchors as JA
    from hw.joins.joiner import DEFAULTS as JD, Joiner
    jc = load("joins", JD)
    lib.attach_anchors(JA.ensure(lib, jc["letters"]))
    sig = []
    for over in ({}, {"word": 0.6, "default": 0.2, "table": {}}):
        rng = Rng(9)
        g = FlatGeom(W=3000, H=900, step=120, top=150, n=6, x0=40, x1=2960)
        L = Layout(VariantPicker(lib, rng.stream("variants")), Spacer(dict(cfg, **over), rng.stream("spacing"), lib),
                   dict(LAYOUT_DEFAULTS, header_title="", header_margin=""), {"odd": g, "even": g}, [],
                   Joiner(jc, rng.stream("joins")))
        L.add_task(["ймовірність того, що $P(X<1)=0,05$ мама"], first=True)
        sig.append([(p.box.rec.id if p.box.rec else None, p.box.join) for p in L.pages[0].placed])
    assert sig[0] == sig[1]


# ------------------------------------------------------- виміри на фото ----

def test_photo_measurement_sane(lib, cfg):
    """Фото-зразок: знайдено лінії з кроком як у зошиті, проміжки між символами в розумних межах."""
    from hw.spacing.measure import DEFAULTS as MD, load_page, measure_photo
    from hw.spacing.recognize import SymbolMatcher
    path = os.path.join(ROOT, "inputs", "samples", "IMG_0426.JPG")
    P = load_page(path)
    assert 100 < P.step < 180 and len(P.rows) > 15
    C = Classifier(cfg["classes"])
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        gaps, info = measure_photo(path, d, MD, cfg["ink"], SymbolMatcher(lib, C), C)
    v = np.array([g["ink"] for g in gaps if g["lc"] != "CHUNK" and g["rc"] != "CHUNK"])
    assert len(v) > 100
    assert 0.06 < float(np.median(v)) < 0.2

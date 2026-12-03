"""Тести даху кореня (⑥ roof/): ваші лінії «|@2» як є, точки виходу/входу, стики, налаштування в редакторі.

  python -m pytest tests/test_roof.py -q
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import threading
import urllib.request

import numpy as np
import pytest
import yaml

from hw.background.geom import FlatGeom
from hw.core import config as C
from hw.glyphs.library import Anchor, VariantPicker
from hw.pipeline import Setup
from hw.typeset.box import Box, JoinItem, SegmentItem, StrokeItem
from hw.typeset.render import draw_compound, draw_segment, segment_matrix
from hw.typeset.roof import LinePiece, RoofAnchors, axis_window
from hw.typeset.typesetter import Compound, Typesetter

LONG = r"\sqrt{(x_1-x_2)^2+(y_1-y_2)^2}"


@pytest.fixture(scope="module")
def S():
    s = Setup(7)
    s.lib.apply({})                         # механіка — на сирих гліфах (без ваших ручних правок)
    return s


class Forced(VariantPicker):
    """Для символу key — завжди цей варіант (з поточними правками бібліотеки); решта — випадково."""

    def __init__(self, lib, key, gid, seed=3):
        super().__init__(lib, random.Random(seed))
        self.key, self.gid = key, gid

    def pick(self, key):
        return self.lib.effective(self.gid) if key == self.key else super().pick(key)


def ts_with(S, picker=None, **over):
    cfg = copy.deepcopy(S.cfg["typeset"])
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    return Typesetter(cfg, S.lib, picker or VariantPicker(S.lib, random.Random(3)), S.spacer, random.Random(1),
                      S.lib.bank_words())


def sqrt_box(ts, src):
    return [a for a in ts.atoms(src) if isinstance(a, Compound) and a.box.kind == "sqrt"][0].box


def plain(ts):
    """Без випадковості даху: нахил і виступ — точно як у конфігу."""
    ts.cfg["sqrt_roof"].update(tilt_sd=0.0, overhang_jitter=0.0)
    return ts


# ------------------------------------------------------- спільна крива ----

def test_join_curve_uses_shared_bezier():
    """③ join_curve після винесення кривої — та сама Безьє (кінці в точках, дотичні з tangents)."""
    from hw.joins.joiner import bezier, join_curve, map_point, tangents
    cfg = {"tension": 0.4, "exit_angle": 25, "tail_entry_angle": 20, "top_entry_angle": 60, "exit_min_angle": -35,
           "top_exit_max_angle": 0}
    M1 = np.array([[1.0, 0, 100], [0, 1.0, 200]])
    M2 = np.array([[1.0, 0, 160], [0, 1.0, 205]])
    ex, en = Anchor(10, 30, "bottom", (1.0, -0.3)), Anchor(2, 28, "tail", (-1.0, 0.4))
    got = join_curve(M1, ex, M2, en, cfg)
    p0, p3 = map_point(M1, ex), map_point(M2, en)
    t0, t1 = tangents(M1, ex, M2, en, cfg)
    assert np.allclose(got, bezier(p0, t0, p3, t1, 0.4))
    assert np.allclose(got[0], p0) and np.allclose(got[-1], p3)


# ------------------------------------------------------ авто-точки ----

def test_auto_points_radical_and_line(S):
    for r in S.lib.variants("√"):
        a = S.lib.alpha(r) > 0.35
        ex = r.exit
        assert ex is not None and not ex.manual
        assert ex.x >= np.nonzero(a.any(0))[0].max() - 2           # кінець перекладини — найправіше чорнило
        assert ex.y <= 0.3 * r.h_px                                 # угорі
        assert ex.dir[0] > 0.9                                      # напрямок — праворуч уздовж перекладини
    for r in S.lib.variants("|@2"):
        en, ex = r.entry, r.exit
        assert en.y < ex.y                                          # entry — верхній кінець штриха
        ys = np.nonzero((S.lib.alpha(r) > 0.35).any(1))[0]
        L = math.hypot(ex.x - en.x, ex.y - en.y)
        assert 0.85 * (ys.max() - ys.min()) <= L <= ys.max() - ys.min() + 2   # майже весь штрих (без кінчиків)
        assert 2.0 <= en.width <= 15 and 0.2 <= en.density <= 1.0


def test_provider_does_not_touch_letters_and_manual_wins(S):
    from hw.joins import anchors as JA
    data = JA.ensure(S.lib, S.cfg["joins"]["letters"])
    gid = next(g for g, v in data["glyphs"].items() if v.get("exit"))
    assert S.lib.base[gid].exit.x == pytest.approx(data["glyphs"][gid]["exit"]["x"])   # anchors.json літер — без змін
    assert RoofAnchors.from_cfg(S.cfg["typeset"]).anchors(S.lib, S.lib.base[gid]) is None
    rid = S.lib.variants("√")[0].id
    try:
        S.lib.apply({rid: {"exit": {"x": 40, "y": 9}}})
        r = S.lib.effective(rid)
        assert (r.exit.x, r.exit.y, r.exit.manual) == (40.0, 9.0, True)
    finally:
        S.lib.apply({})


# ------------------------------------------------------- геометрія даху ----

def test_manual_radical_exit_moves_roof_start(S):
    rid = S.lib.variants("√")[0].id
    starts = []
    try:
        for ov in ({}, {rid: {"exit": {"x": 30, "y": 9}}}):
            S.lib.apply(ov)
            ts = plain(ts_with(S, Forced(S.lib, "√", rid)))
            c = sqrt_box(ts, r"\sqrt{a^2-x^2}")
            rad = c.glyphs("radical")[0]
            ex = rad.rec.exit
            seg = c.segments()[0]
            assert seg.x == pytest.approx(rad.x + ex.x / rad.rec.step_px * rad.sx - ts.cfg["sqrt_roof"]["overlap"])
            starts.append(seg.x)
    finally:
        S.lib.apply({})
    assert starts[1] < starts[0] - 0.2                      # точку виходу перенесли ліворуч — дах почався раніше


@pytest.mark.parametrize("overlap", [0.0, 0.08])
def test_roof_overlaps_bar(S, overlap):
    ts = plain(ts_with(S, sqrt_roof__overlap=overlap))
    c = sqrt_box(ts, r"\sqrt{D(X)}")
    rad, seg = c.glyphs("radical")[0], c.segments()[0]
    ex = rad.x + rad.rec.exit.x / rad.rec.step_px * rad.sx
    assert ex - seg.x == pytest.approx(overlap)
    assert seg.fade_in == pytest.approx(ts.cfg["sqrt_roof"]["start_fade"] * seg.rec.step_px)


def test_long_roof_chains_different_variants_with_joins(S):
    """Старий спосіб стиків (sqrt_roof.joins: bridge): проміжок + лінія стику. Новий (overlap) —
    tests/test_roof_texture.py."""
    ts = plain(ts_with(S, sqrt_roof__joins="bridge"))
    rc = ts.cfg["sqrt_roof"]
    c = sqrt_box(ts, LONG)
    segs, joins = c.segments(), c.joins()
    assert len(segs) >= 2 and len(joins) == len(segs) - 1
    assert all(a.rec.id != b.rec.id for a, b in zip(segs, segs[1:]))          # сусідні — різні варіанти
    for a, b, j in zip(segs, segs[1:], joins):
        assert b.x - a.pts[-1][0] == pytest.approx(rc["join_gap"], abs=0.01)    # проміжок між шматками
        assert j.pts[0][0] < a.pts[-1][0] and j.pts[-1][0] > b.x               # стик перекриває згасання обох
        assert j.fade0 == pytest.approx(rc["join_fade"]) and j.fade1 == pytest.approx(rc["join_fade"])
        assert a.fade_out == pytest.approx(rc["join_fade"] * a.rec.step_px)
    assert segs[-1].fade_out == pytest.approx(rc["end_fade"] * segs[-1].rec.step_px)


def test_pieces_not_stretched_and_last_not_too_short(S):
    for seed in range(4):
        ts = plain(ts_with(S, VariantPicker(S.lib, random.Random(seed))))
        mp = ts.cfg["sqrt_roof"]["min_piece"]
        for src in (r"\sqrt{2}", r"\sqrt{a^2-x^2}", LONG):
            segs = sqrt_box(ts, src).segments()
            for sg in segs:
                L = LinePiece.from_rec(sg.rec).length_px
                assert sg.u0 == 0.0 and sg.u1 <= L + 1e-6                     # лише обрізка, без розтягування
                assert sg.scale == 1.0
            if len(segs) > 1:
                assert segs[-1].u1 / segs[-1].rec.step_px >= mp - 1e-6


def test_roof_above_body_and_scripts(S):
    from hw.typeset.ink import extent
    ts = plain(ts_with(S))
    for src in (r"\sqrt{a^2-x^2}", LONG, r"\sqrt{\frac{c^2}{2}}"):
        c = sqrt_box(ts, src)
        body = Box(items=[i for i in c.glyphs() if i.role != "radical"])
        top = extent(body, ts.profiles)[3]
        for sg in c.segments():
            assert min(y for _, y in sg.pts) - sg.width / 2 >= top - 1e-6, src


def test_fallback_without_line_glyphs(S):
    class NoLines(VariantPicker):
        def pick(self, key):
            return None if key == "|@2" else super().pick(key)
    ts = plain(ts_with(S, NoLines(S.lib, random.Random(1))))
    c = sqrt_box(ts, r"\sqrt{2}")
    assert not c.segments() and len(c.strokes("sqrt")) == 1
    assert c.strokes("sqrt")[0].width == pytest.approx(ts.cfg["sqrt_roof"]["fallback_width"])


# -------------------------------------------------------------- рендер ----

def test_weight_mask_in_rasterizer(S):
    from hw.typeset.render import glyph_matrix_xy
    r = S.lib.variants("|@2")[0]
    M = glyph_matrix_xy(r, 60, 250, 1.2, 1.2, 0.0)
    shp = S.lib.alpha(r).shape
    A0, A1, A2 = (np.zeros((300, 200), np.float32) for _ in range(3))
    S.raster.draw(A0, r, M)
    S.raster.draw(A1, r, M, weight=np.ones(shp, np.float32))
    S.raster.draw(A2, r, M, weight=np.zeros(shp, np.float32))
    assert np.allclose(A0, A1) and A2.max() == 0.0
    with pytest.raises(ValueError):
        S.raster.draw(A0, r, M, weight=np.ones((3, 3), np.float32))


def test_window_cuts_and_fades():
    w = axis_window((60, 20), (10.0, 5.0), (0.0, 1.0), 0.0, 30.0, 5.0, 10.0)
    col = w[:, 10]
    assert col[4] == 0.0 and col[36] == 0.0                     # до entry і після u1 — нічого
    assert col[20] == pytest.approx(1.0)                        # посередині — повністю
    assert 0.0 < col[8] < 1.0 and 0.0 < col[30] < 1.0           # плавні кінці
    assert np.all(np.diff(col[25:36]) <= 1e-6)                  # згасання монотонне
    assert not w.flags.writeable


def test_segment_rendered_along_roof_and_cut(S):
    ts = plain(ts_with(S))
    c = sqrt_box(ts, LONG)
    sg = c.segments()[-1]                                       # останній — обрізаний
    g = FlatGeom(W=2000, H=500, step=120, top=400, n=1, x0=20, x1=1980)
    st = g.step(0, 0)
    A = np.zeros((500, 2000), np.float32)
    draw_segment(A, sg, g, 0, 0.0, st, S.raster)
    ys, xs = np.nonzero(A > 0.05)
    assert len(xs) > 50
    M = segment_matrix(sg, g, 0, 0.0, st)
    assert abs(np.linalg.det(M[:, :2])) == pytest.approx((st / sg.rec.step_px * sg.scale) ** 2)   # як у гліфа
    x_end = sg.pts[-1][0] * st
    assert xs.max() <= x_end + 0.03 * st                         # за точкою обрізки чорнила немає
    assert xs.min() >= sg.x * st - 0.03 * st
    assert np.ptp(ys) < 0.25 * st                               # горизонтально (вертикальний гліф повернуто)


def test_whole_long_roof_has_no_gaps(S):
    """Уздовж даху немає розривів: на кожному стовпчику під шматками й стиками є чорнило."""
    ts = plain(ts_with(S))
    comp = [a for a in ts.atoms(LONG) if isinstance(a, Compound)][0]
    segs = comp.box.segments()
    g = FlatGeom(W=2000, H=500, step=120, top=400, n=1, x0=20, x1=1980)
    A = np.zeros((500, 2000), np.float32)
    draw_compound(A, Compound(Box(comp.box.w, comp.box.h, comp.box.d, segs + comp.box.joins(), "sqrt"), "S", "S", None),
                  g, 0, 0.0, 1.0, S.raster, S.typeset.strokes, random.Random(1))
    st = g.step(0, 0)
    x0, x1 = int((segs[0].x + 0.1) * st), int((segs[-1].pts[-1][0] - 0.2) * st)
    col = A[:, x0:x1].max(0)
    assert col.min() > 0.3, float(col.min())


# ------------------------------------------------------- запис конфігу ----

def test_update_section_keeps_comments(tmp_path):
    src = os.path.join(C.CONFIG_DIR, "typeset.yaml")
    shutil.copy(src, tmp_path / "typeset.yaml")
    before = open(tmp_path / "typeset.yaml", encoding="utf-8").read().splitlines()
    C.update_section("typeset", "sqrt_roof", {"overlap": 0.07, "end_fade": 0.2}, str(tmp_path), str(tmp_path / "bk"))
    after = open(tmp_path / "typeset.yaml", encoding="utf-8").read().splitlines()
    assert len(after) == len(before)
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert len(changed) == 2 and all("#" in b for _, b in changed)            # коментарі на місці
    assert all(a.index("#") == b.index("#") for a, b in changed)
    data = yaml.safe_load(open(tmp_path / "typeset.yaml", encoding="utf-8"))
    assert data["sqrt_roof"]["overlap"] == 0.07 and data["sqrt_roof"]["end_fade"] == 0.2
    assert data["frac"] == yaml.safe_load(open(src, encoding="utf-8"))["frac"]
    assert len(os.listdir(tmp_path / "bk")) == 1


def test_update_section_adds_missing_key_and_section(tmp_path):
    (tmp_path / "x.yaml").write_text("a:\n  k: 1   # коментар\n  nested:\n    k2: 5\n\nb:\n  z: 2\n", encoding="utf-8")
    C.update_section("x", "a", {"new": 0.5, "k": 3}, str(tmp_path))
    C.update_section("x", "c", {"q": "|@2"}, str(tmp_path))
    d = yaml.safe_load((tmp_path / "x.yaml").read_text(encoding="utf-8"))
    assert d == {"a": {"k": 3, "nested": {"k2": 5}, "new": 0.5}, "b": {"z": 2}, "c": {"q": "|@2"}}
    assert "# коментар" in (tmp_path / "x.yaml").read_text(encoding="utf-8")


# ----------------------------------------------------------- редактор ----

@pytest.fixture()
def ed(tmp_path):
    from hw.glyph_edit.editor import GlyphEditor, load_cfg
    from hw.glyph_edit.store import OverridesStore
    s = Setup(42)
    real = os.path.join(C.abspath(s.cfg["glyphs"]["root"]), "overrides.yaml")
    (tmp_path / "overrides.yaml").write_text(OverridesStore(real).header(), encoding="utf-8")
    shutil.copy(os.path.join(C.CONFIG_DIR, "typeset.yaml"), tmp_path / "typeset.yaml")
    E = GlyphEditor(s, load_cfg(), OverridesStore(str(tmp_path / "overrides.yaml"), str(tmp_path / "bk"), 3),
                    config_dir=str(tmp_path))
    return E


def test_editor_card_roles_and_params(ed):
    rad, line, letter = ed.keys["√"][0], ed.keys["|@2"][0], ed.keys["а"][0]
    c = ed.card(rad)
    assert set(c["joins"]["roles"]) == {"exit"} and c["params"] == ["sqrt_roof"]
    assert c["joins"]["auto"]["exit"] is not None
    c = ed.card(line)
    assert set(c["joins"]["roles"]) == {"entry", "exit"} and c["params"] == ["sqrt_roof"]
    c = ed.card(letter)
    assert c["joins"]["roles"] is None and c["params"] == []
    assert any("sqrt" in ln for ln in ed.preview_lines([rad])) and any("sqrt" in ln for ln in ed.preview_lines([line]))


def test_editor_points_for_line_change_piece_length(ed):
    line = ed.keys["|@2"][0]
    b = ed.lib.base[line]
    ed.save({line: {"entry": {"x": b.entry.x, "y": b.entry.y + 40}}})
    r = ed.lib.effective(line)
    assert LinePiece.from_rec(r).length_px == pytest.approx(LinePiece.from_rec(b).length_px - 40, abs=3)


def test_editor_preview_with_params_writes_nothing(ed):
    rad = ed.keys["√"][0]
    cfg_before = copy.deepcopy(ed.S.cfg["typeset"]["sqrt_roof"])
    file_before = open(os.path.join(ed.params["sqrt_roof"].config_dir, "typeset.yaml"), encoding="utf-8").read()
    a = ed.preview({}, [rad])
    b = ed.preview({}, [rad], params={"sqrt_roof": {"overhang": 0.4, "overlap": 0.2}})
    assert a.shape != b.shape or not np.array_equal(a, b)
    assert ed.S.cfg["typeset"]["sqrt_roof"] == cfg_before
    assert open(os.path.join(ed.params["sqrt_roof"].config_dir, "typeset.yaml"), encoding="utf-8").read() == file_before
    with pytest.raises(C.ConfigError):
        ed.preview({}, [rad], params={"sqrt_roof": {"overlap": 9}})
    with pytest.raises(C.ConfigError):
        ed.preview({}, [rad], params={"sqrt_roof": {"nope": 1}})


def test_editor_save_params(ed):
    d = ed.params["sqrt_roof"].config_dir
    ed.save_params({"sqrt_roof": {"overlap": 0.06}})
    assert yaml.safe_load(open(os.path.join(d, "typeset.yaml"), encoding="utf-8"))["sqrt_roof"]["overlap"] == 0.06
    assert ed.S.cfg["typeset"]["sqrt_roof"]["overlap"] == 0.06               # генератор одразу бачить нове значення
    assert open(os.path.join(C.CONFIG_DIR, "typeset.yaml"), encoding="utf-8").read().count("overlap: 0.06") == 0


def test_server_params_api(ed):
    from hw.glyph_edit.server import make_server
    srv = make_server(ed, 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    post = lambda p, body: urllib.request.urlopen(urllib.request.Request(base + p, json.dumps(body).encode(),
                                                                         {"Content-Type": "application/json"}))
    try:
        groups = json.load(urllib.request.urlopen(base + "/api/params"))
        g = next(x for x in groups if x["id"] == "sqrt_roof")
        assert {p["key"] for p in g["params"]} >= {"overlap", "end_fade", "join_gap", "join_fade"}
        rad = ed.keys["√"][0]
        img = post("/api/preview", {"changes": {}, "gids": [rad], "params": {"sqrt_roof": {"overlap": 0.1}}}).read()
        assert img[:4] == b"\x89PNG"
        assert json.load(post("/api/params/save", {"params": {"sqrt_roof": {"end_fade": 0.2}}}))["saved"] == \
            {"sqrt_roof": {"end_fade": 0.2}}
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/params/save", {"params": {"sqrt_roof": {"end_fade": -5}}})
        assert e.value.code == 400
        assert urllib.request.urlopen(base + "/params.js").status == 200
    finally:
        srv.shutdown()
        srv.server_close()

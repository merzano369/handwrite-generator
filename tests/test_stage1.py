"""Тести етапів 0–1 на СПРАВЖНІХ гліфах (glyphs/scan, glyphs/derived/scan).

  python -m pytest tests -q

Етап 0 — сирі клітинки вирізані правильно.
Етап 1 — гліф на сторінці = гліф як написаний (лише масштаб і нахил), стоїть на лінії, правильного розміру.
"""
from __future__ import annotations

import json
import math
import os
import random

import cv2
import numpy as np
import pytest
from PIL import Image

from hw.background.geom import FlatGeom, PageGeom
from hw.core.config import ROOT
from hw.core.rng import Rng
from hw.glyph_render.raw import DEFAULTS as RENDER_DEFAULTS, GlyphRasterizer, density_curve, glyph_matrix
from hw.glyphs.library import GlyphLibrary, VariantPicker, apply_overrides
from hw.layout.simple import DEFAULTS as LAYOUT_DEFAULTS, Layout
from hw.markup.inline import Gap, Piece, math_items, parse_line, text_items
from hw.core.config import load
from hw.spacing.spacer import DEFAULTS as SPACING_DEFAULTS, Spacer

RAW = os.path.join(ROOT, "glyphs", "scan")
DER = os.path.join(ROOT, "glyphs", "derived", "scan")


@pytest.fixture(scope="module")
def lib():
    """Сирі гліфи (без ручних правок glyphs/overrides.yaml): ці тести перевіряють механіку, а не ваші правки.
    Правки (bearings, baseline, scale, exclude, точки) перевіряються в test_glyph_edit.py."""
    L = GlyphLibrary.load()
    L.apply({})
    return L


@pytest.fixture(scope="module")
def raw_index():
    with open(os.path.join(RAW, "index.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _hsv(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


# ============================================================ етап 0 ====

def test_all_template_cells_cut(raw_index):
    with open(os.path.join(ROOT, "hw", "data", "template_layout.json"), encoding="utf-8") as fh:
        layout = json.load(fh)
    expected = sum(len(p["cells"]) for p in layout["pages"])
    got = sum(len(v) for v in raw_index["glyphs"].values())
    assert got == expected


def test_baseline_matches_printed_dotted_line(raw_index):
    """Базова лінія з розкладки збігається з надрукованим пунктиром у клітинці (≤ 0,04 кроку)."""
    bad, total = [], 0
    for lst in raw_index["glyphs"].values():
        for m in lst:
            rgb = np.asarray(Image.open(os.path.join(RAW, m["file"])).convert("RGB"))
            hsv = _hsv(rgb)
            gray = (hsv[..., 1] < 40) & (hsv[..., 2] < 225)          # друковане сіре, не синє чорнило
            st, b = m["step_px"], m["baseline_px"]
            y0, y1 = int(b - 0.25 * st), int(b + 0.25 * st)
            prof = gray[y0:y1, int(0.1 * gray.shape[1]):int(0.9 * gray.shape[1])].sum(1)
            if prof.max() < 5:
                continue
            total += 1
            found = y0 + int(np.argmax(prof))
            if abs(found - b) > 0.04 * st:
                bad.append((m["file"], round((found - b) / st, 3)))
    assert total > 600
    assert len(bad) <= 0.03 * total, bad[:20]


# ============================================================ альфа ====

def test_alpha_keeps_ink_and_drops_print(raw_index):
    """Синє чорнило лишається (альфа ≥ 0,3), сіра друкована розмітка зникає (альфа < 0,1)."""
    with open(os.path.join(DER, "index.json"), encoding="utf-8") as fh:
        der = json.load(fh)["glyphs"]
    rng = random.Random(0)
    metas = [m for lst in der.values() for m in lst]
    lost, leaked = [], []
    for m in rng.sample(metas, 120):
        rgb = np.asarray(Image.open(os.path.join(RAW, m["file"])).convert("RGB"))
        x0, y0, x1, y1 = m["crop"]
        a = np.asarray(Image.open(os.path.join(DER, m["file"])), np.float32) / 255
        hsv = _hsv(rgb[y0:y1, x0:x1])
        ink = (hsv[..., 1] > 90) & (hsv[..., 2] < 200) & (hsv[..., 0] > 100) & (hsv[..., 0] < 135)
        near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        gray = (hsv[..., 1] < 30) & (hsv[..., 2] < 170) & ~near_ink
        if ink.sum() > 20 and (a[ink] >= 0.3).mean() < 0.97:
            lost.append(m["file"])
        if gray.sum() > 5 and (a[gray] < 0.1).mean() < 0.99:
            leaked.append(m["file"])
    assert not lost, f"втрачено чорнило: {lost}"
    assert not leaked, f"лишилась друкована розмітка: {leaked}"


def test_glyph_loaded_unchanged(lib):
    """Бібліотека не змінює гліф під час завантаження: альфа = файл, метрики = index.json."""
    with open(os.path.join(DER, "index.json"), encoding="utf-8") as fh:
        der = json.load(fh)["glyphs"]
    m = der["а"][0]
    r = next(r for r in lib.variants("а") if r.id == m["file"][:-4])
    assert (r.w_px, r.h_px, r.baseline_px) == (m["w"], m["h"], m["baseline"])
    b = GlyphLibrary.load().base[r.id]                     # і з ручними правками сирий запис лишається як на диску
    assert (b.w_px, b.h_px, b.baseline_px) == (m["w"], m["h"], m["baseline"])
    a = np.asarray(Image.open(os.path.join(DER, m["file"])), np.float32) / 255
    assert np.array_equal(lib.alpha(r), a)


# ===================================================== сире відображення ====

def _render_one(lib, rec, step, angle=0.0, interp="linear", gamma=1.0, res=None):
    H = int(step * 4)
    A = np.zeros((H, int(rec.w_px * step / rec.step_px) + 200), np.float32)
    cfg = dict(RENDER_DEFAULTS, interpolation=interp, density_gamma=gamma,
               resolution=dict(RENDER_DEFAULTS["resolution"], **(res or {"enabled": False})))
    R = GlyphRasterizer(lib, cfg)
    X, Y = 100.0, rec.baseline_px * step / rec.step_px + 60.0     # верх гліфа — рівно в цілому пікселі
    M = glyph_matrix(rec, X, Y, step / rec.step_px, angle)
    R.draw(A, rec, M)
    return A, M, (X, Y)


@pytest.mark.parametrize("key", ["а", "ж", "Д", "5", "φ", "w:Знайти:"])
def test_render_shape_equals_glyph(lib, key):
    """Масштаб 1:1 → на сторінці рівно та сама альфа, піксель у піксель (гліф не змінено)."""
    rec = lib.variants(key)[0]
    A, M, (X, Y) = _render_one(lib, rec, rec.step_px)
    a = lib.alpha(rec)
    page = A[60:60 + a.shape[0], 100:100 + a.shape[1]]
    assert np.abs(page - a).max() < 1e-4
    assert abs(A.sum() - a.sum()) < 1e-2                    # поза гліфом нічого не намальовано


@pytest.mark.parametrize("gamma", [1.5, 2.0, 3.0])
def test_density_curve_darkens_without_changing_shape(lib, gamma):
    """Крива щільності: де чорнила не було — його нема; де було — темніше (або так само на ядрі)."""
    rec = lib.variants("ж")[0]
    A1, _, _ = _render_one(lib, rec, rec.step_px)
    Ag, _, _ = _render_one(lib, rec, rec.step_px, gamma=gamma)
    assert np.array_equal(A1 > 0, Ag > 0)                     # межі штриха ті самі
    assert np.all(Ag >= A1 - 1e-6)                            # ніде не світліше
    pale = (A1 > 0.05) & (A1 < 0.5)
    assert Ag[pale].mean() > A1[pale].mean() * 1.3            # бліді ділянки помітно темніші
    assert np.allclose(density_curve(np.array([0.0, 1.0]), gamma), [0.0, 1.0])


def test_density_override_per_glyph(lib):
    """density_gamma з overrides.yaml (символ або варіант) має пріоритет над конфігом."""
    rec = lib.variants("а")[0]
    r = apply_overrides(rec, {"density_gamma": 3.0}, {})
    assert r.density_gamma == 3.0 and rec.density_gamma is None
    r2 = apply_overrides(rec, {"density_gamma": 3.0}, {"density_gamma": 1.2})    # варіант > символ
    assert r2.density_gamma == 1.2
    A_cfg, _, _ = _render_one(lib, rec, rec.step_px, gamma=1.0)
    A_ov, _, _ = _render_one(lib, r, r.step_px, gamma=1.0)
    assert A_ov.sum() > A_cfg.sum()


def test_cli_set_overrides_and_rejects_typos():
    from hw.core.config import ConfigError
    from hw.pipeline import apply_sets
    cfg = {"glyph_render": {"density_gamma": 1.0}, "spacing": {"word_gap": 0.3}}
    apply_sets(cfg, ["glyph_render.density_gamma=2.5", "spacing.word_gap=0.4"])
    assert cfg["glyph_render"]["density_gamma"] == 2.5 and cfg["spacing"]["word_gap"] == 0.4
    with pytest.raises(ConfigError):
        apply_sets(cfg, ["glyph_render.densty_gamma=2"])


def _edge_width(A):
    """Середня ширина переходу краю штриха (px сторінки): пікселі 0,1 < a < 0,9 на одиницю довжини контуру."""
    m = (A > 0.5).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cs)
    return ((A > 0.1) & (A < 0.9)).sum() / max(per, 1.0)


def test_resolution_equal_for_big_and_small(lib):
    """Повне вирівнювання (згладжування дозволене, blur_max великий): м'якість краю однакова для тексту
    (×1,35 від скану) і індексу (×0,88); без вирівнювання — різна."""
    rec = lib.variants("8")[0]
    big, small = rec.step_px * 1.35, rec.step_px * 0.88
    off = [_edge_width(_render_one(lib, rec, st, interp="cubic")[0]) for st in (big, small)]
    on = [_edge_width(_render_one(lib, rec, st, interp="cubic", res={"enabled": True, "edge_px": 3.5, "blur_max": 3.0})[0])
          for st in (big, small)]
    assert abs(on[0] - on[1]) / on[0] < 0.08, on
    assert abs(off[0] - off[1]) / off[0] > abs(on[0] - on[1]) / on[0], (off, on)


def test_resolution_blur_max_default_never_blurs(lib):
    """За замовчуванням (blur_max = 0) зменшений гліф не розмивається: край як без вирівнювання,
    а збільшений — і далі підсилюється (край не ширший, ніж без вирівнювання)."""
    assert RENDER_DEFAULTS["resolution"]["blur_max"] == 0.0
    rec = lib.variants("8")[0]
    on = {"enabled": True, "edge_px": 3.5}
    small = rec.step_px * 0.6
    e_off = _edge_width(_render_one(lib, rec, small, interp="cubic")[0])
    e_on = _edge_width(_render_one(lib, rec, small, interp="cubic", res=on)[0])
    assert abs(e_on - e_off) / e_off < 0.03, (e_off, e_on)
    big = rec.step_px * 1.7
    assert _edge_width(_render_one(lib, rec, big, interp="cubic", res=on)[0]) <=         _edge_width(_render_one(lib, rec, big, interp="cubic")[0]) * 1.01


@pytest.mark.parametrize("cap", [0.0, 0.3, 1.0])
def test_resolution_filter_strength_capped(lib, cap):
    """Сила фільтра ніколи не більша за blur_max — для будь-якого масштабу."""
    cfg = dict(RENDER_DEFAULTS, resolution=dict(RENDER_DEFAULTS["resolution"], enabled=True, blur_max=cap))
    R = GlyphRasterizer(lib, cfg)
    rec = lib.variants("8")[0]
    ts = [R.filter_strength(rec, s) for s in (0.45, 0.6, 0.8, 1.0, 1.35, 2.0)]
    assert max(ts) <= cap + 1e-9, ts
    assert min(ts) < 0                       # великі гліфи — підсилення різкості лишилось


def test_resolution_keeps_stroke_outline(lib):
    """Згладжування не зсуває межу штриха: маска a > 0,5 майже та сама (IoU ≥ 0,9)."""
    rec = lib.variants("ж")[0]
    st = rec.step_px * 1.35
    A0 = _render_one(lib, rec, st, interp="cubic")[0]
    A1 = _render_one(lib, rec, st, interp="cubic", res={"enabled": True, "edge_px": 3.5})[0]
    m0, m1 = A0 > 0.5, A1 > 0.5
    assert (m0 & m1).sum() / (m0 | m1).sum() >= 0.9


@pytest.mark.parametrize("k", [0.7, 1.43, 2.0])
def test_scale_follows_step(lib, k):
    rec = lib.variants("б")[0]
    A, _, _ = _render_one(lib, rec, rec.step_px * k, interp="cubic")
    rows = np.where((A > 0.35).any(1))[0]
    a = lib.alpha(rec)
    rows0 = np.where((a > 0.35).any(1))[0]
    ratio = (rows[-1] - rows[0] + 1) / (rows0[-1] - rows0[0] + 1)
    assert abs(ratio - k) / k < 0.04, ratio


@pytest.mark.parametrize("angle", [0.0, math.radians(3), math.radians(-5)])
def test_baseline_point_lands_on_line(lib, angle):
    rec = lib.variants("а")[0]
    M = glyph_matrix(rec, 321.0, 654.0, 1.37, angle)
    p = M[:, :2] @ np.array([0.0, rec.baseline_px]) + M[:, 2]
    q = M[:, :2] @ np.array([rec.w_px, rec.baseline_px]) + M[:, 2]
    assert np.allclose(p, [321.0, 654.0])
    assert math.isclose(math.atan2(q[1] - p[1], q[0] - p[0]), angle, abs_tol=1e-9)   # базова лінія — уздовж лінії


def test_x_height_matches_samples(lib):
    """Висота малої літери ≈ 0,45 кроку (виміряно на фото зразків), допуск ±0,07."""
    v = []
    for k in "аоснкмвиеш":
        for r in lib.variants(k):
            rows = np.where((lib.alpha(r) > 0.35).any(1))[0]
            v.append((r.baseline_px - rows.min()) / r.step_px)
    xh = float(np.median(v))
    assert abs(xh - 0.45) <= 0.07, xh


# ============================================================ розмітка ====

def test_math_flattened_inline():
    keys = lambda items: "".join(p.key for p in items if isinstance(p, Piece))
    assert keys(math_items(r"\frac{1}{2}", [])) == "1/2"
    assert keys(math_items(r"\frac{x+1}{2a}", [])) == "(x+1)/(2a)"
    assert keys(math_items(r"\sqrt{D(X)}", [])) == "√(D(X))"
    assert keys(math_items(r"P(X<1)\approx0,5", [])) == "P(X<1)≈0,5"
    sup = math_items("x^{2}", [])
    assert sup[1].scale < 1 and sup[1].dy > 0
    sub = math_items("x_{0,75}", [])
    assert all(p.dy < 0 for p in sub[1:])


def test_bank_words_used_whole(lib):
    bank = lib.bank_words()
    m = math_items("M(X)=\\int x f(x)dx", bank)
    assert [p.key for p in m if isinstance(p, Piece) and p.key.startswith("w:")] == ["w:M(X)", "w:f(x)", "w:dx"]
    t = text_items("Знайти: ймов. того, що", bank)
    assert [p.key for p in t if isinstance(p, Piece)] == ["w:Знайти:", "w:ймов.", "w:того, що"]


def test_directives_split_line():
    parts = parse_line("17. @center $f(x)$ @rightlow Знайти: $M(X)$", [])
    assert [p.mode for p in parts] == ["left", "center", "rightlow"]


# ============================================================== верстка ====

def _spcfg(over=None):
    return dict(load("spacing", SPACING_DEFAULTS), **(over or {}))


def _layout(lib, seed=1, spacing=None):
    g = FlatGeom(W=2400, H=1200, step=120, top=150, n=8, x0=60, x1=2340)
    sp = Spacer(_spcfg(spacing), Rng(seed).stream("spacing"), lib)
    pk = VariantPicker(lib, Rng(seed).stream("variants"))
    cfg = dict(LAYOUT_DEFAULTS, header_title="", header_margin="")
    return Layout(pk, sp, cfg, {"odd": g, "even": g}, lib.bank_words())


def test_no_same_variant_twice_in_row(lib):
    pk = VariantPicker(lib, random.Random(3))
    ids = [pk.pick("а").id for _ in range(200)]
    assert all(a != b for a, b in zip(ids, ids[1:]))


def test_spacing_change_does_not_change_variants(lib):
    text = "ймовірність того, що похибка $P(X<1)=0,05$"
    ids = []
    for gap in (0.05, 0.2):
        L = _layout(lib, spacing={"default": gap, "table": {}})
        L.add_task([text], first=True)
        ids.append([p.box.rec.id for p in L.pages[0].placed if p.box.rec])
    assert ids[0] == ids[1]


def test_long_line_wraps_with_repeated_sign(lib):
    L = _layout(lib)
    L.add_task(["$" + "=".join(["a+b"] * 40) + "$"], first=True)
    lines = sorted({p.line for p in L.pages[0].placed})
    assert len(lines) > 1
    for ln in lines[1:]:
        first = min((p for p in L.pages[0].placed if p.line == ln), key=lambda p: p.x)
        assert first.box.piece.key in "=+"


def test_glyphs_stay_inside_write_zone(lib):
    """На справжніх фонах: жоден гліф не виходить за робочу зону й не стоїть на дірці."""
    geoms = {k: PageGeom(os.path.join(ROOT, "inputs", "backgrounds", f"page_{k}.json")) for k in ("odd", "even")}
    sp = Spacer(_spcfg(), Rng(5).stream("spacing"), lib)
    pk = VariantPicker(lib, Rng(5).stream("variants"))
    cfg = dict(LAYOUT_DEFAULTS, header_title="", header_margin="")
    L = Layout(pk, sp, cfg, geoms, lib.bank_words())
    for f in sorted(os.listdir(os.path.join(ROOT, "solutions"))):
        L.add_task(open(os.path.join(ROOT, "solutions", f), encoding="utf-8").read().strip().split("\n"), first=not L.pages)
    out = []
    for page in L.pages:
        g = page.geom
        for p in page.placed:
            st = g.step(p.line, p.x)
            x1 = p.x + p.box.w * st
            if not any(a - 1 <= p.x and x1 <= b + 0.15 * st for a, b in g.segments(p.line)):
                out.append((page.number, p.line, p.box.piece.key, int(p.x)))
    assert not out, out[:20]

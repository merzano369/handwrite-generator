"""Дрібне зерно збільшених гліфів (hw/glyph_render/grain.py) і пропорційне звуження товщини (thickness.py)."""
from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from hw.glyph_render.grain import DEFAULTS as GRAIN_DEFAULTS, FineGrain
from hw.glyph_render.raw import GlyphRasterizer
from hw.glyph_render.thickness import ThicknessCompensator
from hw.glyphs.stretch import StretchedGlyphs
from hw.pipeline import Setup
from hw.typeset.render import glyph_matrix_xy

ST = 120.0                      # px сторінки на крок (як у прев'ю формул)


@pytest.fixture(scope="module")
def S():
    s = Setup(11)
    s.lib.apply({})
    return s


def raster(S, **grain):
    cfg = copy.deepcopy(S.cfg["glyph_render"])
    cfg["grain"].update(grain)
    return GlyphRasterizer(S.lib, cfg)


def render(R, rec, k=1.0, sy=None, enlarge=None):
    s = ST / rec.step_px
    sx, syy = s * k, s * (k if sy is None else sy)
    A = np.zeros((int(rec.h_px * syy) + 60, int(rec.w_px * sx) + 60), np.float32)
    R.draw(A, rec, glyph_matrix_xy(rec, 30.0, 30.0 + rec.baseline_px * syy, sx, syy, 0.0), thick_k=k, enlarge=enlarge)
    return A


def core(A, d=2.0):
    m = A > 0.35
    dist = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return m & (dist >= d)


def spot_len(A, axis, maxlag=40):
    """Довжина плями зерна (px): перший лаг, де кореляція відхилень альфи в ядрі штриха < 0,5."""
    m = A > 0.35
    mf = m.astype(np.float32)
    dev = A - cv2.GaussianBlur(A * mf, (0, 0), 3) / np.maximum(cv2.GaussianBlur(mf, (0, 0), 3), 1e-6)
    c = core(A)
    for lag in range(1, maxlag + 1):
        if axis == 0:
            a, b, mm = dev[:-lag], dev[lag:], c[:-lag] & c[lag:]
        else:
            a, b, mm = dev[:, :-lag], dev[:, lag:], c[:, :-lag] & c[:, lag:]
        if mm.sum() < 20 or np.corrcoef(a[mm], b[mm])[0, 1] < 0.5:
            return lag
    return maxlag


# ------------------------------------------------------------------ частка ----
def test_weight_ramp_and_disabled():
    g = FineGrain(GRAIN_DEFAULTS)
    lo, hi = GRAIN_DEFAULTS["enlarge_from"], GRAIN_DEFAULTS["enlarge_full"]
    assert g.weight(0.65) == 0.0 and g.weight(1.0) == 0.0 and g.weight(lo) == 0.0
    assert g.weight(hi) == 1.0 and g.weight(3.0) == 1.0
    mids = [g.weight(x) for x in np.linspace(lo, hi, 7)]
    assert mids == sorted(mids) and 0.0 < mids[3] < 1.0
    assert FineGrain(dict(GRAIN_DEFAULTS, enabled=False)).weight(3.0) == 0.0


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        FineGrain(dict(GRAIN_DEFAULTS, enlarge_from=1.4, enlarge_full=1.2))


# --------------------------------------------------------- до масштабу ----
def test_base_removes_scan_grain_keeps_shape(S):
    """Прибирається дрібне зерно; повільна зміна натиску вздовж штриха (і край) лишається."""
    g = FineGrain(dict(GRAIN_DEFAULTS, edge_sigma=0.0))
    for k in ["√", "∫", "|@2", "[@2"]:
        for rec in S.lib.variants(k):
            a = S.lib.alpha(rec)
            b = g.base(a)
            m = a >= GRAIN_DEFAULTS["threshold"]
            assert np.array_equal(b[~m], a[~m])                          # поза штрихом — як було
            c = core(a, 1.5)
            grain = lambda x: np.abs(x - cv2.GaussianBlur(x, (0, 0), 1.0))[c].mean()   # дрібні крапинки
            assert grain(b) < 0.5 * grain(a)                             # зерно скану прибрано (у 3–4 рази)
            assert abs(b[m].mean() - a[m].mean()) < 0.05                 # щільність та сама


def test_smooth_zero_weight_is_identity(S):
    g = FineGrain(GRAIN_DEFAULTS)
    a = S.lib.alpha(S.lib.variants("√")[0])
    assert g.smooth("x", a, 0.0) is a


# ------------------------------------------------------ після масштабу ----
def test_overlay_multiplicative_and_deterministic():
    g = FineGrain(GRAIN_DEFAULTS)
    p = np.zeros((60, 40), np.float32)
    p[10:50, 15:25] = 0.8
    o1, o2 = g.overlay(p, 1.0, 7), g.overlay(p, 1.0, 7)
    assert np.array_equal(o1, o2)                                        # те саме місце — те саме зерно
    assert not np.array_equal(o1, g.overlay(p, 1.0, 8))
    assert np.all(o1[p == 0] == 0)                                       # межі штриха не рухаються
    assert 0.0 <= o1.min() and o1.max() <= 1.0
    r = o1[15:45, 17:23] / 0.8 - 1
    assert 0.5 * GRAIN_DEFAULTS["strength"] < r.std() < 1.5 * GRAIN_DEFAULTS["strength"]
    assert np.array_equal(FineGrain(dict(GRAIN_DEFAULTS, strength=0.0)).overlay(p, 1.0, 7), p)


def test_stretch_of_virtual_glyph(S):
    sg = StretchedGlyphs(S.lib, S.cfg["typeset"]["stretch"])
    rec = S.lib.variants("∫")[0]
    r2 = sg.make(rec, rec.h_px)                                          # удвічі вищий
    assert FineGrain.stretch_of(rec, S.lib) == 1.0
    assert r2.stretch_peak >= r2.h_px / rec.h_px                         # ділянки тягнуться не слабше за гліф
    assert FineGrain.stretch_of(r2, S.lib) == pytest.approx(max(r2.h_px / rec.h_px, r2.stretch_peak))


# ------------------------------------------------------------- рендер ----
def test_text_and_shrunk_glyphs_unchanged(S):
    """Звичайні літери, індекси, дроби (збільшення ≤ enlarge_from) — піксель у піксель як без модуля."""
    on, off = raster(S), raster(S, enabled=False)
    for k in "аx2π":
        for rec in S.lib.variants(k)[:2]:
            for kk in (1.0, 0.85, 0.65, 0.39):
                assert np.array_equal(render(on, rec, kk), render(off, rec, kk))


def test_enlarged_glyph_grain_stays_fine(S):
    """√ ×2: пляма зерна — як у гліфа без збільшення (дрібна), а не збільшена вдвічі."""
    on = raster(S)
    old = raster(S, enabled=False)
    old.thick.cfg = dict(old.thick.cfg, mode="uniform")                  # «до» — справжній старий шлях
    magnified = 0
    for rec in S.lib.variants("√"):
        nat = spot_len(render(old, rec, 1.0), 0)
        before = spot_len(render(old, rec, 2.0), 0)
        after = spot_len(render(on, rec, 2.0), 0)
        assert after <= max(nat, 2), (rec.id, nat, after)                # зерно — як у гліфа без збільшення
        magnified += before > max(nat, 2)
    assert magnified >= 1                                                # старий шлях справді збільшував зерно


def test_stretched_glyph_no_streaks(S):
    """∫ і дужки, розтягнуті по прямих ділянках ×2: смуги зерна вздовж штриха зникають."""
    sg = StretchedGlyphs(S.lib, S.cfg["typeset"]["stretch"])
    on, off = raster(S), raster(S, enabled=False)
    for key in ["∫", "[@2", "(@2"]:
        for rec in S.lib.variants(key):
            r2 = sg.make(rec, rec.h_px)
            if r2 is None:
                continue
            before, after = spot_len(render(off, r2), 0), spot_len(render(on, r2), 0)
            assert after <= 3 and after <= before, (rec.id, before, after)


def test_uniform_stretch_uses_enlarge(S):
    """Рівномірно розтягнута риска підстановки (sy ≫ sx): збільшення — за більшим масштабом, не за thick_k."""
    on, off = raster(S), raster(S, enabled=False)
    rec = S.lib.variants("|")[0]
    assert not np.array_equal(render(on, rec, 1.0, sy=2.5, enlarge=2.5), render(off, rec, 1.0, sy=2.5, enlarge=2.5))
    assert np.array_equal(render(on, rec, 1.0, sy=2.5, enlarge=1.0), render(off, rec, 1.0, sy=2.5, enlarge=1.0))


# ------------------------------------------------ пропорційне звуження ----
def thick(mode, **kw):
    return ThicknessCompensator(dict({"enabled": True, "strength": 1.0, "threshold": 0.35, "k_min": 0.3, "k_max": 3.0,
                                      "min_change_px": 0.15, "mode": mode, "shrink_threshold": 0.15}, **kw))


def n_parts(a, thr=0.35):
    return cv2.connectedComponents((a > thr).astype(np.uint8))[0] - 1


def test_proportional_keeps_pale_sqrt_stroke(S):
    """Збільшений «√» (k = 2,5): блідий висхідний штрих не розпадається на точки (uniform — розпадається)."""
    uni, prop = thick("uniform"), thick("proportional")
    broke = 0
    for rec in S.lib.variants("√"):
        a = S.lib.alpha(rec)
        au, _ = uni.apply(rec.file, a, 2.5)
        ap, _ = prop.apply(rec.file, a, 2.5)
        for thr in (0.35, 0.15):                                         # видимий штрих і поріг звуження
            assert n_parts(ap, thr) <= n_parts(a, thr), (rec.id, thr)    # штрих цілий
        assert (ap > 0.35).sum() >= (au > 0.35).sum()
        broke += n_parts(au) > n_parts(a)
    assert broke >= 1                                                    # саме та вада, яку виправляємо


def test_proportional_never_thinner_than_uniform(S):
    uni, prop = thick("uniform"), thick("proportional")
    for k in ["√", "∫", "[@2"]:
        for rec in S.lib.variants(k):
            a = S.lib.alpha(rec)
            au, pu = uni.apply(rec.file, a, 2.0)
            ap, pp = prop.apply(rec.file, a, 2.0)
            assert pu == pp and np.all(ap >= au - 1e-6)


def test_shrinking_same_in_both_modes(S):
    """Зменшені гліфи (степені, індекси) — розширення штриха однакове в обох режимах."""
    uni, prop = thick("uniform"), thick("proportional")
    for rec in S.lib.variants("x"):
        a = S.lib.alpha(rec)
        assert np.array_equal(uni.apply(rec.file, a, 0.65)[0], prop.apply(rec.file, a, 0.65)[0])


def test_bad_thickness_mode():
    with pytest.raises(ValueError):
        thick("whatever").apply("k", np.pad(np.ones((20, 6), np.float32), 5), 2.0)

"""Тести: плавне розтягування високих символів без розривів (glyphs/stretch.py, method: smooth).

Що перевіряється (НЕЗАЛЕЖНО від коду, що розтягує: прямо з альфи, рядки пікселів):
  * немає шва: місцеве розтягнення між сусідніми рядками змінюється плавно (у старого способу — стрибок);
  * немає злому штриха: вісь штриха розтягнутого гліфа без різких змін нахилу;
  * немає смуг: пляма зерна вздовж штриха на сторінці — дрібна, як у звичайних літер;
  * згладжування не розмиває діагональ і не товщає штрих; рядки, що не тягнуться, — піксель у піксель.
"""
from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from hw.glyph_render.grain import FineGrain
from hw.glyph_render.raw import GlyphRasterizer
from hw.glyphs.stretch import (DEFAULTS, LinearProfile, SmoothProfile, StretchedGlyphs, StretchSmoother,
                               VerticalStretcher)
from hw.pipeline import Setup
from hw.typeset.render import glyph_matrix_xy

KEYS = ("(@2", ")@2", "[@2", "]@2", "{@3", "}@3", "∫@2", "∫")
ST = 83.7 * 1.35
THR = DEFAULTS["threshold"]


@pytest.fixture(scope="module")
def S():
    s = Setup(11)
    s.lib.apply({})
    return s


def cfg(S, **over):
    return dict(S.cfg["typeset"]["stretch"], **over)


def cases(S):
    sg = StretchedGlyphs(S.lib, cfg(S))
    for k in KEYS:
        for r in S.lib.variants(k):
            z = sg.zones(r)
            if z:
                yield r, S.lib.alpha(r), z


def axis(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Вісь штриха (центр рядка, зважений альфою) — лише рядки з одним штрихом."""
    m = b >= THR
    runs = (np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 0))), axis=1) == 1).sum(1)
    ys = np.nonzero(runs == 1)[0]
    x = np.arange(b.shape[1])
    return ys, (b[ys] * x).sum(1) / b[ys].sum(1)


def bend(b: np.ndarray, lo: float, hi: float, span: int = 6) -> float:
    """Найбільша зміна нахилу осі штриха (px на рядок) між сусідніми відрізками довжини span, для рядків
    [lo, hi] — «злам»."""
    ys, c = axis(b)
    worst = 0.0
    for i in range(span, len(ys) - span):
        if ys[i + span] - ys[i - span] != 2 * span or not lo <= ys[i] <= hi:   # лише неперервний один штрих
            continue
        worst = max(worst, abs((c[i + span] - c[i]) / span - (c[i] - c[i - span]) / span))
    return worst


# ------------------------------------------------------------------ профіль ----
def test_profile_exact_total_and_monotone():
    w = np.zeros(120)
    w[30:50] = 1.0
    w[70:100] = np.linspace(0.2, 1.0, 30)
    for add in (1, 17, 240):
        p = SmoothProfile(120, ((30, 50), (70, 100)), add, np.ones(120, bool), 4.0, 2.0)
        assert p.forward(120) == 120 + add and p.forward(0) == 0
        assert sum(p.adds) == add and all(isinstance(a, int) for a in p.adds)
        assert np.all(np.diff(p.E) > 0)                                # кожен рядок має додатну довжину
        src = p.source_rows()
        assert len(src) == 120 + add and np.all(np.diff(src) >= 0)
        assert np.allclose(p.E[np.round(src).astype(int)[src == np.round(src)]],
                           np.arange(120 + add)[src == np.round(src)])
        assert np.isclose(np.sum(p.row_factor()), 120 + add)


def test_profile_not_stretched_rows_are_integer_copies():
    p = SmoothProfile(100, ((40, 60),), 50, np.r_[np.zeros(20), np.ones(60), np.zeros(20)].astype(bool), 5.0, 2.0)
    src = p.source_rows()
    y0, y1 = p.parts[0][0], p.parts[-1][1]
    assert np.array_equal(src[:y0], np.arange(y0))                      # над частиною — ті самі рядки
    assert np.array_equal(src[y1 + 50:], np.arange(y1, 100))            # під нею — зсув на цілий приріст
    assert y0 >= 20 and y1 <= 80                                        # заборонені рядки не тягнуться


def test_no_seam_stretch_changes_smoothly(S):
    """Шов: стрибок місцевого розтягнення між сусідніми рядками. Старий спосіб — увесь приріст одним кроком
    (злам і шов на межі ділянки); новий — плавно, у кілька разів менший крок."""
    sm, li = VerticalStretcher(cfg(S, method="smooth")), VerticalStretcher(cfg(S, method="linear"))
    for r, a, z in cases(S):
        add = a.shape[0]
        ks, kl = sm.profile(a, z, add).row_factor(), li.profile(a, z, add).row_factor()
        jump_s, jump_l = np.abs(np.diff(ks)).max(), np.abs(np.diff(kl)).max()
        assert jump_s <= 0.35 * jump_l, (r.id, jump_s, jump_l)
        assert sm.profile(a, z, add).peak() <= 1.15 * li.profile(a, z, add).peak(), r.id   # не концентрує сильніше


def test_no_kink_at_zone_boundaries(S):
    """Злам штриха на межі прямої ділянки (×3): старий спосіб різко міняє нахил (рядок ×1 поруч із рядком ×5),
    новий — плавно. Вимір — вісь штриха у вікні ±6 рядків джерела навколо кожної межі ділянки."""
    sm, li = VerticalStretcher(cfg(S, method="smooth")), VerticalStretcher(cfg(S, method="linear"))
    tot_s = tot_l = 0.0
    for r, a, z in cases(S):
        add = 2 * a.shape[0]
        ps, pl = sm.profile(a, z, add), li.profile(a, z, add)
        bs, bl = sm.apply(a, ps), li.apply(a, pl)
        for zb in [y for zz in z for y in zz]:
            ks = bend(bs, ps.forward(zb - 6), ps.forward(zb + 6))
            kl = bend(bl, pl.forward(zb - 6), pl.forward(zb + 6))
            k0 = bend(a, zb - 6, zb + 6)                                 # вигин, який є в написаному гліфі
            assert ks <= kl + 0.05, (r.id, zb, ks, kl)                   # ніде помітно не гірше
            if r.key in ("{@3", "}@3", "∫@2", "[@2", "]@2"):             # тут шов старого способу — найпомітніший
                assert ks <= max(0.6 * kl, k0 + 0.03, 0.08), (r.id, zb, ks, kl, k0)
            tot_s, tot_l = tot_s + ks, tot_l + kl
    assert tot_s <= 0.65 * tot_l, (tot_s, tot_l)


# ---------------------------------------------------------- згладжування ----
def synthetic_diagonal(slope=0.6, width=5.0, h=80, w=80, noise=0.15, seed=3, ss=8):
    """Діагональний штрих зі згладженим краєм, як у скані (частка площі пікселя, суперсемплінг ss×ss)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32)
    yy, xx = (yy + 0.5) / ss, (xx + 0.5) / ss
    inside = (np.abs(xx - (15 + slope * yy)) <= width / 2).astype(np.float32)
    a = inside.reshape(h, ss, w, ss).mean((1, 3)) * 0.85
    a = a * (1 + noise * rng.standard_normal(a.shape).astype(np.float32))
    return np.clip(a, 0, 1).astype(np.float32)


def test_along_stroke_keeps_diagonal_sharp():
    """Згладжування йде вздовж штриха: діагональ не розмивається (ширина й блідий край — як були), зерно —
    у рази менше."""
    sm = StretchSmoother(DEFAULTS)
    a = synthetic_diagonal()
    b = sm.base(a)
    inner = slice(15, 65)
    wa = (a[inner] >= THR).sum(1)
    wb = (b[inner] >= THR).sum(1)
    assert abs(np.median(wb) - np.median(wa)) <= 1
    fringe_a = ((a[inner] > 0.03) & (a[inner] < THR)).sum()
    fringe_b = ((b[inner] > 0.03) & (b[inner] < THR)).sum()
    assert fringe_b <= 1.3 * fringe_a + 10                               # без сірого «мазка» обабіч
    clean = synthetic_diagonal(noise=0.0)
    core = (clean[inner] > 0.8)
    assert np.std(b[inner][core]) < 0.4 * np.std(a[inner][core])


def test_vertical_blur_would_smear_diagonal():
    """Контроль тесту вище: просте вертикальне розмиття (як було б без вирівнювання осі) розмиває діагональ."""
    a = synthetic_diagonal()
    v = cv2.GaussianBlur(a, (0, 0), sigmaX=0.1, sigmaY=DEFAULTS["along_sigma"])
    inner = slice(15, 65)
    fa = ((a[inner] > 0.03) & (a[inner] < THR)).sum()
    fv = ((v[inner] > 0.03) & (v[inner] < THR)).sum()
    assert fv > 1.3 * fa + 10


def test_smoother_untouched_where_not_stretched():
    sm = StretchSmoother(DEFAULTS)
    a = synthetic_diagonal()
    k = np.ones(a.shape[0])
    assert np.array_equal(sm.apply(a, k), a)
    k[30:50] = 3.0
    b = sm.apply(a, k)
    assert np.array_equal(b[:30], a[:30]) and np.array_equal(b[50:], a[50:])
    assert not np.array_equal(b[30:50], a[30:50])
    w = sm.weight(np.array([1.0, 1.0 + 1e-6, (1 + DEFAULTS["smooth_full"]) / 2, DEFAULTS["smooth_full"], 9.0]))
    assert w[0] == 0 and 0 < w[1] < 0.01 and 0.4 < w[2] < 0.6 and w[3] == 1 and w[4] == 1


# ----------------------------------------------------------------- сторінка ----
def spot_len_v(A, maxlag=40):
    """Довжина плями зерна вздовж штриха (px сторінки): лаг, де кореляція відхилень альфи в ядрі < 0,5."""
    m = A > THR
    mf = m.astype(np.float32)
    dev = A - cv2.GaussianBlur(A * mf, (0, 0), 3) / np.maximum(cv2.GaussianBlur(mf, (0, 0), 3), 1e-6)
    dist = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    c = m & (dist >= 2.0)
    for lag in range(1, maxlag + 1):
        a, b, mm = dev[:-lag], dev[lag:], c[:-lag] & c[lag:]
        if mm.sum() < 20 or np.corrcoef(a[mm], b[mm])[0, 1] < 0.5:
            return lag
    return maxlag


def page(S, rec, k=1.0, R=None):
    R = R or S.raster
    s = ST / rec.step_px * k
    A = np.zeros((int(rec.h_px * s) + 60, int(rec.w_px * s) + 60), np.float32)
    R.draw(A, rec, glyph_matrix_xy(rec, 30.0, 30.0 + rec.baseline_px * s, s, s, 0.0), thick_k=k)
    return A


def test_page_no_grain_streaks_at_3x(S):
    """На сторінці (растеризатор + нове дрібне зерно): дужки, «{», ∫ ×3 — пляма зерна вздовж штриха дрібна,
    як у звичайних літер (не смуги)."""
    sg = StretchedGlyphs(S.lib, cfg(S))
    ref = float(np.median([spot_len_v(page(S, r)) for k in "аінп" for r in S.lib.variants(k)[:2]]))
    for k in ("(@2", "[@2", "{@3", "∫@2"):
        for rec in S.lib.variants(k):
            rn = sg.make(rec, 2 * rec.h_px)
            if rn is not None:
                assert spot_len_v(page(S, rn)) <= max(ref + 1, 3), rec.id


def row_width(row: np.ndarray, thr: float = THR) -> float:
    """Ширина штриха в рядку між перетинами порогу, з лінійною інтерполяцією (не залежить від того, як рядок ліг
    на піксельну сітку; розмитий край зсуває перетини назовні — видно як товщання)."""
    on = np.flatnonzero(row >= thr)
    if not len(on):
        return 0.0
    i, j = on[0], on[-1]
    left = i - ((row[i] - thr) / (row[i] - row[i - 1]) if i > 0 and row[i] > row[i - 1] else 0.0)
    right = j + ((row[j] - thr) / (row[j] - row[j + 1]) if j + 1 < len(row) and row[j] > row[j + 1] else 0.0)
    return float(right - left)


def stroke_px(A):
    """Ширина штриха: середня субпіксельна ширина рядка, середня третина висоти (рядки з одним штрихом)."""
    ys = np.nonzero((A > THR).any(1))[0]
    q = (ys[-1] - ys[0]) // 3
    rows = [r for r in A[ys[0] + q:ys[-1] - q]
            if (np.diff(np.r_[0, (r >= THR).astype(np.int8)]) == 1).sum() == 1]
    return float(np.mean([row_width(r) for r in rows]))


def test_stretch_does_not_thicken_stroke_at_3x(S):
    """Розтягування ×3 (з хвилею) не змінює товщини штриха: в альфі й на сторінці без дрібного зерна — як у
    написаного гліфа (субпіксельна ширина)."""
    sg = StretchedGlyphs(S.lib, cfg(S))
    rc = copy.deepcopy(S.cfg["glyph_render"])
    rc["grain"]["enabled"] = False
    plain = GlyphRasterizer(S.lib, rc)
    for k in ("[@2", "]@2", "(@2", ")@2", "∫@2"):
        for rec in S.lib.variants(k):
            rn = sg.make(rec, 2 * rec.h_px, 1)
            if rn is None:
                continue
            assert stroke_px(S.lib.alpha(rn)) == pytest.approx(stroke_px(S.lib.alpha(rec)), abs=0.25), rec.id
            assert stroke_px(page(S, rn, R=plain)) == pytest.approx(stroke_px(page(S, rec, R=plain)), abs=0.3), rec.id


def test_page_edge_not_blurred_twice(S):
    """Повний растеризатор: старий спосіб розмивав край розтягнутого гліфа вдруге (grain.py) — штрих товщав;
    новий (штрих уже згладжений у stretch.py) — ні. Залишок від дрібного зерна після масштабу (6.1c-1, усі
    збільшені гліфи) — у межах 0,5 px."""
    new, old = StretchedGlyphs(S.lib, cfg(S)), StretchedGlyphs(S.lib, cfg(S, method="linear"))
    for k in ("[@2", "]@2", "(@2", ")@2", "∫@2"):
        for rec in S.lib.variants(k):
            rn = new.make(rec, 2 * rec.h_px, 1)
            if rn is None:
                continue
            nat, w_new = stroke_px(page(S, rec)), stroke_px(page(S, rn))
            w_old = stroke_px(page(S, old.make(rec, 2 * rec.h_px)))
            assert w_new <= nat + 0.5, (rec.id, nat, w_new)
            assert w_new < w_old - 0.15, (rec.id, w_new, w_old)


def test_peak_recorded_and_used_by_grain(S):
    sg = StretchedGlyphs(S.lib, cfg(S))
    rec = S.lib.variants("{@3")[0]
    r2 = sg.make(rec, rec.h_px // 3)
    assert r2.stretch_peak > r2.h_px / rec.h_px                          # ділянки тягнуться сильніше за гліф
    assert FineGrain.stretch_of(r2, S.lib) == pytest.approx(r2.stretch_peak)


def test_config_validation(S):
    with pytest.raises(ValueError):
        VerticalStretcher(cfg(S, method="wrong"))
    with pytest.raises(ValueError):
        VerticalStretcher(cfg(S, interp="nearest"))
    with pytest.raises(ValueError):
        StretchSmoother(dict(DEFAULTS, smooth_full=1.0))
    assert VerticalStretcher(cfg(S)).method == "smooth"                  # новий спосіб — за замовчуванням


def test_linear_profile_is_binary_zones():
    p = LinearProfile(50, ((10, 20),), 10)
    assert np.allclose(p.row_factor()[10:20], 2.0) and np.allclose(p.row_factor()[:10], 1.0)


# ------------------------------------------------------------ хвиля (6.1c-3) ----
def test_handline_wave_unchanged_after_refactor():
    """Риска дробу, таблиці, рамки: хвиля з HandWave — рівно стара формула (незалежна копія старого коду)."""
    import math
    import random
    from hw.typeset.handline import STYLE_DEFAULTS, HandLine
    st = dict(STYLE_DEFAULTS, flick_len=0.0, width_jitter=0.0, density_jitter=0.0, start_len=0.0, end_len=0.0)
    pts = np.array([[10.0, 50.0], [400.0, 50.0]])
    for seed in range(4):
        P, _, _ = HandLine(st).build(pts, 6.0, 0.9, 113.0, random.Random(seed))
        rng = random.Random(seed)
        wl = [rng.uniform(*st["wave_len"]) * 113.0 for _ in range(2)]
        ph = [rng.uniform(0, 2 * math.pi) for _ in range(2)]
        u = np.linspace(0.0, 390.0, len(P))
        wave = sum(math.sqrt(0.5) * np.sin(2 * math.pi * u / w + p) for w, p in zip(wl, ph))
        want = 50.0 - st["wave_amp"] * 113.0 * wave * np.sin(np.pi * u / 390.0) ** 0.5   # нормаль «угору» (y вниз)
        assert np.allclose(P[:, 1], want, atol=1e-9)


def wave_cfg(S, **w):
    return cfg(S, wave=dict(S.cfg["typeset"]["stretch"]["wave"], **w))


def test_wave_off_or_zero_is_previous_result(S):
    rec = S.lib.variants("{@3")[0]
    off = StretchedGlyphs(S.lib, wave_cfg(S, enabled=False)).make(rec, rec.h_px, 5)
    zero = StretchedGlyphs(S.lib, wave_cfg(S, wave_amp=0.0)).make(rec, rec.h_px, 5)
    assert "w" not in off.id.split("~")[1] and off.id == zero.id                 # без хвилі — один гліф на всі
    assert np.array_equal(S.lib.alpha(off), S.lib.alpha(zero))


def test_wave_amplitude_only_where_stretched(S):
    """Вісь штриха з хвилею відходить від осі без хвилі на ≈ wave_amp × крок — лише там, де рядки тягнуться;
    кінці гліфа — піксель у піксель; товщина штриха — та сама."""
    on, off = StretchedGlyphs(S.lib, cfg(S)), StretchedGlyphs(S.lib, wave_cfg(S, enabled=False))
    amp = S.cfg["typeset"]["stretch"]["wave"]["wave_amp"]
    for k in ("(@2", "[@2", "{@3", "∫@2"):
        for rec in S.lib.variants(k):
            r0 = off.make(rec, 2 * rec.h_px)
            if r0 is None:
                continue
            best = 0.0
            for occ in range(4):                                     # хвиля випадкова: нижня межа — на кількох
                best = max(best, _wave_check(S, on, off, rec, r0, occ, amp))
            assert best >= 0.5 * amp * rec.step_px, (rec.id, best, amp * rec.step_px)


def _wave_check(S, on, off, rec, r0, occ, amp) -> float:
    """Перевірки одного входження; повертає найбільший зсув осі (px гліфа)."""
    rw = on.make(rec, 2 * rec.h_px, occ)
    aw, a0 = S.lib.alpha(rw), S.lib.alpha(r0)
    assert aw.shape == a0.shape
    src = S.lib.alpha(rec)
    p = off.stretcher.profile(src, off.zones(rec), 2 * rec.h_px)
    y0, y1 = int(p.E[p.parts[0][0]]), int(np.ceil(p.E[p.parts[-1][1]]))
    assert np.array_equal(aw[:y0], a0[:y0]) and np.array_equal(aw[y1:], a0[y1:]), rec.id   # кінці
    ys_w, cw = axis(aw)
    ys_0, c0 = axis(a0)
    common, iw, i0 = np.intersect1d(ys_w, ys_0, return_indices=True)
    d = np.abs(cw[iw] - c0[i0])
    inside = (common >= y0) & (common < y1)
    assert d[~inside].max(initial=0) < 1e-6, rec.id
    dmax = float(d[inside].max())
    assert dmax <= 1.5 * amp * rec.step_px, (rec.id, occ, dmax, amp * rec.step_px)   # ≤ √2 × висота
    mid = slice(y0 + (y1 - y0) // 4, y1 - (y1 - y0) // 4)
    mass_w, mass_0 = aw[mid].sum(1).mean(), a0[mid].sum(1).mean()
    assert mass_w == pytest.approx(mass_0, rel=0.02), (rec.id, occ)          # чорнила в рядку — стільки ж
    assert stroke_px(aw) == pytest.approx(stroke_px(a0), abs=0.25), (rec.id, occ)
    return dmax


def test_wave_differs_per_occurrence_and_is_deterministic(S):
    rec = S.lib.variants("[@2")[0]
    sg = StretchedGlyphs(S.lib, cfg(S))
    r0, r1 = sg.make(rec, rec.h_px, 0), sg.make(rec, rec.h_px, 1)
    assert r0.id != r1.id and not np.array_equal(S.lib.alpha(r0), S.lib.alpha(r1))
    assert sg.make(rec, rec.h_px, 0) is r0                                     # кеш
    again = StretchedGlyphs(S.lib, cfg(S))
    a_again = again.stretcher.apply(S.lib.alpha(rec), again.stretcher.profile(S.lib.alpha(rec), again.zones(rec), rec.h_px),
                                    rec.step_px, again.stretcher.wave.rng(rec.id, rec.h_px, 1))
    assert np.array_equal(a_again, S.lib.alpha(r1))                            # той самий вхід — та сама хвиля


def test_wave_keeps_zone_boundaries_smooth(S):
    """Хвиля не повертає злам на межах ділянок: сила хвилі росте плавно разом із розтягненням."""
    on, off = StretchedGlyphs(S.lib, cfg(S)), StretchedGlyphs(S.lib, wave_cfg(S, enabled=False))
    for k in ("{@3", "[@2", "∫@2"):
        for rec in S.lib.variants(k):
            add = 2 * rec.h_px
            rw, r0 = on.make(rec, add, 2), off.make(rec, add)
            p = off.stretcher.profile(S.lib.alpha(rec), off.zones(rec), add)
            for zb in [y for zz in off.zones(rec) for y in zz]:
                lo, hi = p.forward(zb - 6), p.forward(zb + 6)
                assert bend(S.lib.alpha(rw), lo, hi) <= bend(S.lib.alpha(r0), lo, hi) + 0.03, (rec.id, zb)


def test_each_tall_symbol_on_page_gets_own_wave(S):
    """Номер входження: дві однакові високі дужки в одному рядку — різні віртуальні гліфи (своя хвиля)."""
    from test_attach_stretch import make_ts
    from hw.typeset.typesetter import Compound
    ts = make_ts(S, 1)
    src = r"$\left[\frac{\frac{a}{b}}{\frac{c}{d}}\right]+\left[\frac{\frac{a}{b}}{\frac{c}{d}}\right]$"
    fences = [it for at in ts.atoms(src) if isinstance(at, Compound) for it in at.box.glyphs("fence")]
    ids = [it.rec.id for it in fences]
    assert len(ids) == 4 and all("~vs" in i for i in ids), ids
    assert len(set(ids)) == 4, ids                                              # кожна дужка — своя хвиля
    assert ts.tall.count >= 4


def test_wave_config_validation(S):
    with pytest.raises(ValueError):
        VerticalStretcher(wave_cfg(S, wave_len=[0.0, 1.0]))
    with pytest.raises(ValueError):
        VerticalStretcher(wave_cfg(S, wave_len=[2.0, 1.0]))

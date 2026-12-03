"""⑦ Розмиття чорнила як у фото фону (hw/photo/blur).

Синтетичні фони з ВІДОМИМ розмиттям (сцена малюється з надвибіркою ×4, розмивається незалежним від модуля
гаусом, зменшується) → модуль має повернути ці числа. На справжніх фонах — край чорнила після розмиття
дорівнює краю фону в кожному напрямку.
"""
from __future__ import annotations

import copy
import json
import math

import cv2
import numpy as np
import pytest
from scipy.signal import fftconvolve

from hw.background.geom import FlatGeom, PageGeom
from hw.photo.blur import DEFAULTS, make
from hw.photo.blur.apply import InkBlur, gaussian_kernel, kernel_cov
from hw.photo.blur.estimator import BlurEstimator
from hw.photo.blur.field import BlurField, fit_field
from hw.photo.blur.fit import bar_model, fit_bars, fit_steps, step_model
from hw.photo.blur.probes import EdgeProbe, InkEdgeProbe, LineProbe, Samples

SS = 4                    # надвибірка синтетичної сцени
W, H = 1200, 1600


# ------------------------------------------------------------------ допоміжне ----
def ref_kernel(sx: float, sy: float, angle_deg: float = 0.0, ss: int = SS) -> np.ndarray:
    """Незалежне від модуля ядро гауса (у px надвибірки): σ уздовж angle — sx, упоперек — sy."""
    th = math.radians(angle_deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    C = R @ np.diag([(sx * ss) ** 2, (sy * ss) ** 2]) @ R.T
    Ci = np.linalg.inv(C)
    r = int(4 * max(sx, sy) * ss) + 1
    o = np.arange(-r, r + 1)
    X, Y = np.meshgrid(o, o)
    k = np.exp(-0.5 * (Ci[0, 0] * X * X + 2 * Ci[0, 1] * X * Y + Ci[1, 1] * Y * Y))
    return k / k.sum()


def blur_down(hi: np.ndarray, k: np.ndarray | None) -> np.ndarray:
    """Розмити сцену надвибірки й зменшити в SS разів (по каналах)."""
    out = []
    for c in range(hi.shape[2]):
        ch = hi[..., c] if k is None else fftconvolve(hi[..., c], k, mode="same")
        out.append(cv2.resize(ch, (hi.shape[1] // SS, hi.shape[0] // SS), interpolation=cv2.INTER_AREA))
    return np.stack(out, -1)


def scene(line_w: float = 4.0, holes: bool = True, fuzzy_lines: bool = False, seed: int = 0):
    """Сцена ×SS: стіл, аркуш, лінії розлиновки (сині), лінія поля (червона), дірки. → (зображення, info json)."""
    rng = np.random.default_rng(seed)
    hi = np.zeros((H * SS, W * SS, 3), np.float32)
    hi[:] = (70, 50, 40)                                   # стіл
    px0, py0, px1, py1 = 90, 70, 1130, 1540
    hi[py0 * SS:py1 * SS, px0 * SS:px1 * SS] = (235, 232, 228)
    lines = []
    step = 90.0
    for i in range(14):
        y = 160 + i * step
        wv = line_w * (rng.uniform(0.4, 2.2) if fuzzy_lines else 1.0)
        if fuzzy_lines:                                    # лінія з різною шириною по сегментах
            for seg in range(6):
                xa, xb = 150 + seg * 160, 150 + (seg + 1) * 160
                wseg = line_w * rng.uniform(0.3, 2.5)
                cv2.rectangle(hi, (xa * SS, int((y - wseg / 2) * SS)), (xb * SS, int((y + wseg / 2) * SS)),
                              (150, 180, 225), -1)
        else:
            cv2.rectangle(hi, (150 * SS, int(round((y - wv / 2) * SS))), (1110 * SS, int(round((y + wv / 2) * SS))),
                          (150, 180, 225), -1)
        lines.append({"index": i, "coef": [0.0, y], "step_coef": [step], "x_from": 150.0, "x_to": 1110.0,
                      "write_segments": [[200, 1100]], "interpolated": False})
    mx = 260.0
    cv2.rectangle(hi, (int((mx - 2) * SS), 100 * SS), (int((mx + 2) * SS), 1500 * SS), (225, 150, 160), -1)
    hl = []
    if holes:
        for (hx, hy, r) in [(160, 300, 60), (160, 800, 60), (160, 1300, 60), (700, 500, 70), (900, 1100, 70)]:
            cv2.circle(hi, (hx * SS, hy * SS), r * SS, (60, 45, 35), -1)
            hl.append({"x": hx, "y": hy, "r": r})
    info = {"file": "bg.png", "size": [W, H], "lines": lines, "margin": [0.0, 0.0, mx],
            "margin_y_range": [100.0, 1500.0], "period_px": step, "holes": hl}
    return hi, info


def write_bg(tmp_path, img: np.ndarray, info: dict, name: str = "bg") -> PageGeom:
    info = dict(info, file=f"{name}.png")
    cv2.imwrite(str(tmp_path / f"{name}.png"), cv2.cvtColor(np.clip(img + 0.5, 0, 255).astype(np.uint8),
                                                           cv2.COLOR_RGB2BGR))
    (tmp_path / f"{name}.json").write_text(json.dumps(info), encoding="utf-8")
    return PageGeom(str(tmp_path / f"{name}.json"))


def strokes_alpha(sigma: float, shape=(700, 700), seed: int = 1) -> np.ndarray:
    """Альфа «чорнила»: широкі штрихи різних напрямків, розмиті гаусом sigma (незалежне ядро)."""
    hi = np.zeros((shape[0] * SS, shape[1] * SS), np.float32)
    rng = np.random.default_rng(seed)
    for _ in range(40):
        x0, y0 = rng.uniform(60, shape[1] - 60), rng.uniform(60, shape[0] - 60)
        a = rng.uniform(0, math.pi)
        L = rng.uniform(60, 160)
        p0 = (int((x0 - L / 2 * math.cos(a)) * SS), int((y0 - L / 2 * math.sin(a)) * SS))
        p1 = (int((x0 + L / 2 * math.cos(a)) * SS), int((y0 + L / 2 * math.sin(a)) * SS))
        cv2.line(hi, p0, p1, 1.0, int(rng.uniform(7, 10) * SS))
    a = hi[..., None]
    out = blur_down(a, ref_kernel(sigma, sigma) if sigma > 0 else None)[..., 0]
    return np.clip(out, 0, 1).astype(np.float32)


def cfg(**over):
    c = copy.deepcopy(DEFAULTS)
    c["enabled"] = True
    for k, v in over.items():
        c[k] = v
    return c


# ---------------------------------------------------------------- підгонка ----
@pytest.mark.parametrize("s", [0.6, 1.0, 1.6, 2.4])
def test_fit_steps_recovers_sigma(s):
    t = np.arange(-9, 9.01, 0.25)
    rng = np.random.default_rng(0)
    q = np.tile([200.0, 40.0, 0.0, math.log(s)], (300, 1))
    q[:, 2] = rng.uniform(-1, 1, 300)
    P, _ = step_model(t, q)
    P += rng.normal(0, 2.0, P.shape)
    sig, _, _ = fit_steps(t, P)
    assert abs(np.median(sig) - s) / s < 0.03


def test_fit_bars_known_width():
    t = np.arange(-8, 8.01, 0.25)
    rng = np.random.default_rng(1)
    for s in (0.8, 1.3, 2.0):
        P, _ = bar_model(4.0)(t, np.tile([240.0, 30.0, 0.2, math.log(s)], (100, 1)))
        P += rng.normal(0, 1.0, P.shape)
        sig, _, _ = fit_bars(t, P, 4.0)
        assert abs(np.median(sig) - s) / s < 0.04


def test_step_fit_respects_mask():
    """Тонкий штрих: профіль до вершини (маска) дає σ краю, а не ширину штриха."""
    t = np.arange(-6, 6.01, 0.25)
    P, _ = bar_model(5.0)(t, np.array([[0.0, -1.0, 2.5, math.log(1.0)]]))   # світла смужка 0→1→0, центр +2,5
    mask = (t <= 2.5)[None, :]
    sig, _, _ = fit_steps(t, P, mask)
    assert abs(sig[0] - 1.0) < 0.08


# ------------------------------------------------------------------- ядро ----
@pytest.mark.parametrize("cov", [[[1.0, 0.0], [0.0, 1.0]], [[2.5, 0.0], [0.0, 1.2]], [[1.8, 0.6], [0.6, 1.1]],
                                 [[0.5, 0.0], [0.0, 0.5]]])
def test_kernel_variance_equals_requested(cov):
    k = gaussian_kernel(np.array(cov))
    assert np.allclose(kernel_cov(k), cov, atol=0.04)


def test_kernel_none_when_negligible():
    assert gaussian_kernel(np.eye(2) * 0.005, min_var=0.02) is None
    assert gaussian_kernel(np.array([[-0.3, 0], [0, -0.1]])) is None      # від'ємне → нуль → без розмиття


# ------------------------------------------------------------------- джерела ----
@pytest.fixture(scope="module")
def iso_bg(tmp_path_factory):
    d = tmp_path_factory.mktemp("iso")
    hi, info = scene()
    return write_bg(d, blur_down(hi, ref_kernel(1.5, 1.5)), info)


def test_edge_probe_isotropic(iso_bg):
    s = EdgeProbe(DEFAULTS["measure"]["edges"]).samples(iso_bg.image(), iso_bg)
    assert len(s) > 200
    sig = np.sqrt(s.s2)
    assert abs(np.median(sig) - 1.5) / 1.5 < 0.06
    ang = s.angle()
    for lo, hi in ((0, 22.5), (67.5, 112.5)):                # обидва напрямки країв аркуша
        m = (ang >= lo) & (ang < hi) | ((ang >= 157.5) if lo == 0 else False)
        assert m.sum() > 30 and abs(np.median(sig[m]) - 1.5) / 1.5 < 0.08


def test_edge_probe_skips_lines_and_table(iso_bg):
    """Лінії розлиновки/поля (тонкі) і межі, де жодна сторона не папір, — не виміри країв."""
    s = EdgeProbe(DEFAULTS["measure"]["edges"]).samples(iso_bg.image(), iso_bg)
    near_line = np.zeros(len(s), bool)
    for L in iso_bg.lines:
        near_line |= np.abs(s.y - L["coef"][1]) < 5
    near_line |= np.abs(s.x - 260) < 5
    assert near_line.sum() == 0


def test_line_probe_width_and_sigma(iso_bg):
    p = LineProbe(DEFAULTS["measure"]["lines"])
    s = p.samples(iso_bg.image(), iso_bg)
    r = p.report["ruled"]
    assert "rejected" not in r
    assert abs(r["width_px"] - 4.0) <= 0.5
    m = s.src == "lines:ruled"
    assert abs(np.median(np.sqrt(s.s2[m])) - 1.5) / 1.5 < 0.08
    assert np.allclose(np.abs(s.ny[m]), 1.0, atol=1e-3)     # упоперек горизонтальних ліній — вертикаль


def test_line_probe_rejects_fuzzy_lines(tmp_path):
    hi, info = scene(fuzzy_lines=True, holes=False, seed=3)
    g = write_bg(tmp_path, blur_down(hi, ref_kernel(1.4, 1.4)), info)
    p = LineProbe(DEFAULTS["measure"]["lines"])
    s = p.samples(g.image(), g)
    assert "rejected" in p.report["ruled"]
    assert not (s.src == "lines:ruled").any()


def test_ink_probe_measures_alpha_edge():
    for s in (0.8, 1.4):
        smp = InkEdgeProbe(DEFAULTS["ink"]["probe"]).samples(strokes_alpha(s))
        assert len(smp) > 300
        assert abs(np.median(np.sqrt(smp.s2)) - s) / s < 0.07


# -------------------------------------------------------------------- поле ----
def synth_samples(d_fn, a, b, n=4000, angles=(0, 45, 90, 135), seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, W, n), rng.uniform(0, H, n)
    th = np.radians(rng.choice(angles, n) + rng.uniform(-10, 10, n))
    nx, ny = np.cos(th), np.sin(th)
    s2 = d_fn(x, y) + a * (nx ** 2 - ny ** 2) + 2 * b * nx * ny + rng.normal(0, noise, n)
    return Samples.make(x, y, nx, ny, np.sqrt(np.maximum(s2, 0.01)), 1.0, "synthetic")


FCFG = DEFAULTS["measure"]["field"]


def test_field_recovers_known_aniso_and_gradient():
    s = synth_samples(lambda x, y: 1.5 + 1.0 * y / H, 0.3, -0.2)
    f = fit_field(s, W, H, FCFG)
    assert abs(f.a - 0.3) < 0.04 and abs(f.b + 0.2) < 0.04
    assert f.d_at(600, 100)[0] < f.d_at(600, 1500)[0] - 0.6                 # низ кадру м'якший
    assert abs(f.d_at(600, 800)[0] - 2.0) < 0.12
    assert sorted(f.report["aniso_estimated"]) == ["a", "b"]


def test_field_cautious_without_directions():
    s = synth_samples(lambda x, y: np.full_like(x, 2.0), 0.4, 0.3, angles=(90,))
    f = fit_field(s, W, H, FCFG)
    assert f.a == 0.0 and f.b == 0.0 and f.report["aniso_estimated"] == []
    s = synth_samples(lambda x, y: np.full_like(x, 2.0), 0.4, 0.3, angles=(0, 90))
    f = fit_field(s, W, H, FCFG)
    assert f.report["aniso_estimated"] == ["a"] and f.b == 0.0 and abs(f.a - 0.4) < 0.05


def test_field_caps_elongation():
    s = synth_samples(lambda x, y: np.full_like(x, 4.0), 2.5, 0.0)
    f = fit_field(s, W, H, dict(FCFG, aniso=dict(FCFG["aniso"], max_px2=0.5)))
    assert abs(f.m - 0.5) < 1e-6


def test_field_constant_motion():
    f = BlurField.constant(W, H, 1.0, motion_px=6.0, motion_angle=90.0)
    assert abs(f.sigma_along(0, 0, 90)[0] ** 2 - (1.0 + 36 / 12)) < 1e-6   # уздовж змазу: σ² + L²/12
    assert abs(f.sigma_along(0, 0, 0)[0] - 1.0) < 1e-6
    assert abs(f.angle_deg - 90.0) < 1e-6


def test_field_serialization_roundtrip():
    f = BlurField(W, H, np.array([[1.0, 2.0], [3.0, 4.0]]), 0.1, -0.2, {"x": 1})
    g = BlurField.from_dict(json.loads(json.dumps(f.to_dict())))
    assert np.allclose(g.d, f.d) and g.a == f.a and g.b == f.b


# ----------------------------------------------------------- вимір фону ----
def test_estimator_anisotropic_end_to_end(tmp_path):
    """Змаз по горизонталі (σx 2,0, σy 1,4) → поле: уздовж x 2,0, уздовж y 1,4, напрямок 0°."""
    hi, info = scene()
    g = write_bg(tmp_path, blur_down(hi, ref_kernel(2.0, 1.4, 0.0)), info)
    f = BlurEstimator(DEFAULTS["measure"]).measure(g)
    assert "a" in f.report["aniso_estimated"]
    assert abs(np.median(f.sigma_along(np.full(5, 600.0), np.linspace(300, 1300, 5), 0)) - 2.0) / 2.0 < 0.08
    assert abs(np.median(f.sigma_along(np.full(5, 600.0), np.linspace(300, 1300, 5), 90)) - 1.4) / 1.4 < 0.08
    assert f.angle_deg < 10 or f.angle_deg > 170


def test_estimator_spatial_change(tmp_path):
    """Верх кадру σ 1,1, низ σ 2,0 (плавний перехід) → поле зверху чіткіше, ніж знизу."""
    hi, info = scene()
    top, bot = blur_down(hi, ref_kernel(1.1, 1.1)), blur_down(hi, ref_kernel(2.0, 2.0))
    wgt = np.clip((np.arange(H)[:, None, None] - 500) / 600.0, 0, 1)
    g = write_bg(tmp_path, top * (1 - wgt) + bot * wgt, info)
    f = BlurEstimator(DEFAULTS["measure"]).measure(g)
    st, sb = math.sqrt(f.d_at(600, 250)[0]), math.sqrt(f.d_at(600, 1400)[0])
    assert abs(st - 1.1) < 0.2 and abs(sb - 2.0) < 0.25


def test_blur_part_in_profile(tmp_path, monkeypatch):
    """Поле розмиття — частина профілю фону: міряється раз, далі читається з <фон>_profile.yaml."""
    from hw.background.profile import ProfileStore
    from hw.photo.blur.estimator import BlurPart, ProfileFields
    hi, info = scene(holes=False)
    g = write_bg(tmp_path, blur_down(hi, ref_kernel(1.3, 1.3)), info)
    f1 = ProfileFields(ProfileStore([BlurPart(DEFAULTS["measure"])])).field(g)
    assert (tmp_path / "bg_profile.yaml").exists()
    part = BlurPart(DEFAULTS["measure"])
    monkeypatch.setattr(part, "build", lambda geom: (_ for _ in ()).throw(AssertionError("профіль не використано")))
    f2 = ProfileFields(ProfileStore([part])).field(g)
    assert np.allclose(f2.d, f1.d) and f2.a == f1.a
    c = copy.deepcopy(DEFAULTS["measure"])
    c["edges"]["min_contrast"] = 45.0
    assert BlurPart(c).signature() != BlurPart(DEFAULTS["measure"]).signature()   # інші налаштування — перебудова
    assert ProfileFields(ProfileStore([BlurPart(DEFAULTS["measure"])])).field(FlatGeom(400, 300, 50, 50, 3)) is None


# ------------------------------------------------------- розмиття чорнила ----
class _G:
    """Сторінка без фото для source: manual."""
    W, H = 700, 700


def test_inkblur_reaches_target_sigma():
    A = strokes_alpha(0.7)
    c = cfg(source="manual", manual={"sigma": 1.6, "motion_px": 0.0, "motion_angle": 0.0})
    B = InkBlur(c).apply(A, _G())
    s = InkEdgeProbe(DEFAULTS["ink"]["probe"]).samples(B)
    assert abs(np.median(np.sqrt(s.s2)) - 1.6) / 1.6 < 0.05


def test_inkblur_motion_direction():
    """Змаз 5 px по вертикалі: край упоперек вертикалі м'якший, упоперек горизонталі — як розфокус."""
    A = strokes_alpha(0.7, seed=4)
    c = cfg(source="manual", manual={"sigma": 1.3, "motion_px": 5.0, "motion_angle": 90.0})
    B = InkBlur(c).apply(A, _G())
    s = InkEdgeProbe(DEFAULTS["ink"]["probe"]).samples(B)
    ang, sig = s.angle(), np.sqrt(s.s2)
    v = np.median(sig[(ang > 70) & (ang < 110)])
    h = np.median(sig[(ang < 20) | (ang > 160)])
    assert abs(v - math.sqrt(1.3 ** 2 + 25 / 12)) / v < 0.08
    assert abs(h - 1.3) / 1.3 < 0.08


def test_inkblur_nothing_when_ink_already_soft():
    A = strokes_alpha(1.0)
    c = cfg(source="manual", manual={"sigma": 1.0, "motion_px": 0.0, "motion_angle": 0.0})
    c["ink"] = dict(c["ink"], sigma=1.2)
    assert np.array_equal(InkBlur(c).apply(A, _G()), A)
    c = cfg(source="manual", strength=0.0)
    assert np.array_equal(InkBlur(c).apply(A, _G()), A)


def test_inkblur_smooth_between_zones():
    """Розфокус змінюється по кадру: ширина довгої лінії росте плавно, без стрибків на межах зон."""
    A = np.zeros((200, 1200), np.float32)
    A[95:105, 20:1180] = 1.0
    c = cfg(source="measured")
    c["ink"] = dict(c["ink"], sigma=0.5)

    class Est:
        def field(self, geom):
            return BlurField(1200, 200, np.array([[0.5, 2.0, 5.0, 9.0]]))
    B = InkBlur(c, Est()).apply(A, type("G", (), {"W": 1200, "H": 200})())
    col = B[:, 40:1160].astype(np.float64)
    yy = np.arange(col.shape[0])[:, None]
    m = col.sum(axis=0)
    c = (col * yy).sum(axis=0) / m
    sd = np.sqrt((col * (yy - c) ** 2).sum(axis=0) / m)                  # ширина профілю (другий момент), px
    assert abs(m.std() / m.mean()) < 1e-3                                  # чорнила в кожному стовпчику стільки ж
    # смужка 10 px: дисперсія 100/12; додано d − 0,25 (власна 0,5²): ліворуч 0,25, праворуч 8,75 px²
    assert abs(sd[0] - math.sqrt(100 / 12 + 0.25)) < 0.05
    assert abs(sd[-1] - math.sqrt(100 / 12 + 8.75)) < 0.05
    assert np.diff(sd).min() > -1e-3                                       # лише росте
    assert np.diff(sd).max() < 0.01                                        # без стрибків (на 1 px — < 0,01 px)


def test_inkblur_keeps_ink_amount():
    """Розмиття не додає й не забирає чорнила (сума альфи та сама)."""
    A = strokes_alpha(0.7)
    B = InkBlur(cfg(source="manual")).apply(A, _G())
    assert abs(B.sum() - A.sum()) / A.sum() < 0.005


def test_make_disabled_returns_none():
    assert make(dict(DEFAULTS, enabled=False)) is None


# ------------------------------------------------------ справжні фони ----
@pytest.fixture(scope="module")
def real():
    from hw.pipeline import Setup, collect
    S = Setup(42)
    assert S.blur is not None, "config/blur.yaml: enabled: true"
    L = S.compose(collect(["solutions"])[:2])
    return S, L


def test_real_backgrounds_measured(real):
    S, _ = real
    for key, g in S.geoms().items():
        f = S.blur.fields.field(g)
        # σ у px фото росте з роздільністю (IMG_0685/0686 — 5712 px, крок ліній ≈ 170 px): зводимо до кадру
        # 4032 px (крок ≈ 125 px), для якого й підібрано вікно 1,0–2,5 px
        sig = np.sqrt(f.d) * 125.0 / g.info["period_px"]
        assert 1.0 < sig.min() and sig.max() < 2.5, (key, sig.round(2).tolist())
        assert f.m <= S.cfg["blur"]["measure"]["field"]["aniso"]["max_px2"] + 1e-9


def test_real_page_ink_edge_matches_background(real):
    """Головне: після розмиття край чорнила = край фону в кожному напрямку (±7 %), до — помітно різкіший."""
    from hw.render import page as RP
    S, L = real
    probe = InkEdgeProbe(dict(S.cfg["blur"]["ink"]["probe"], max_points=12000))
    for p in L.pages[:2]:
        A = RP.ink_layer(p, S.raster, S.cfg["layout"]["text_scale"], (p.geom.H, p.geom.W), S.joins, S.typeset)
        B = S.blur.apply(A, p.geom)
        f = S.blur.target(p.geom)
        for X, after in ((A, False), (B, True)):
            s = probe.samples(X)
            ang, sig = s.angle(), np.sqrt(s.s2)
            for th, m in ((0, (ang < 22.5) | (ang > 157.5)), (90, (ang > 67.5) & (ang < 112.5))):
                ink, bg = np.median(sig[m]), np.median(f.sigma_along(s.x[m], s.y[m], th))
                if after:
                    assert abs(ink - bg) / bg < 0.07, (p.number, th, ink, bg)
                else:
                    assert ink < 0.75 * bg


def test_disabled_page_is_identical(real):
    """blur=None — сторінка та сама, що й без модуля (чорнило multiply на фото без змін)."""
    from hw.render import page as RP
    S, L = real
    p = L.pages[0]
    ts = S.cfg["layout"]["text_scale"]
    img = RP.render_page(p, S.raster, ts, S.cfg["ink"], S.joins, S.typeset, None)
    bg = p.geom.image().astype(np.float32)
    A = RP.ink_layer(p, S.raster, ts, bg.shape[:2], S.joins, S.typeset)
    T = np.array(S.cfg["ink"]["transmittance"], np.float32)
    ref = np.clip(bg * (1.0 - A[..., None] * (1.0 - T[None, None, :])) + 0.5, 0, 255).astype(np.uint8)
    assert np.array_equal(img, ref)
    from hw.pipeline import Setup
    assert Setup(42, sets=["blur.enabled=false"]).blur is None

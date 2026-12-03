"""Дах кореня без видимих стиків (sqrt_roof.joins: overlap) і вирівняна текстура (grain.Texture):
дах — трохи гладший (scan-зерно щільних ліній |@2), розтягнутий знак «√» — із зерном, як у літер.

Рельєф міряється на рендері окремих шарів одного кореня (дах / знак / літери): дрібне зерно = розкид
(альфа − розмита альфа) усередині штриха, відносно середньої темності.
"""
from __future__ import annotations

import copy
import random

import cv2
import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.core.config import ConfigError
from hw.glyph_render.grain import Texture
from hw.glyphs.library import VariantPicker
from hw.pipeline import Setup
from hw.typeset.box import Box, GlyphItem, JoinItem, SegmentItem
from hw.typeset.render import draw_compound
from hw.typeset.roof import axis_window
from hw.typeset.typesetter import Compound, Typesetter

LONG = r"\sqrt{(x_1-x_2)^2+(y_1-y_2)^2+(z_1-z_2)^2}"      # дах із кількох шматків


@pytest.fixture(scope="module")
def S():
    return Setup(42)


def make_ts(S, seed=1, **over):
    cfg = copy.deepcopy(S.cfg["typeset"])
    for k, v in over.items():
        d = cfg
        path = k.split("__")
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = v
    return Typesetter(cfg, S.lib, VariantPicker(S.lib, random.Random(seed)), S.spacer, random.Random(seed),
                      S.lib.bank_words())


def comp(ts, src):
    return [a for a in ts.atoms(src) if isinstance(a, Compound) and a.box.kind == "sqrt"][0]


def layer(S, c, items, step=110.0, W=2000, H=600):
    A = np.zeros((H, W), np.float32)
    g = FlatGeom(W=W, H=H, step=step, top=380, n=1, x0=10, x1=W - 10)
    part = Compound(Box(c.box.w, c.box.h, c.box.d, items, "x"), "SYMBOL", "SYMBOL", None)
    draw_compound(A, part, g, 0, 100.0, 1.0, S.raster, S.typeset.strokes, random.Random(0))
    return A


def roof_items(c):
    return [i for i in c.box.items if isinstance(i, (SegmentItem, JoinItem))]


def grain(A):
    """Дрібне зерно всередині штриха (відносно темності)."""
    core = cv2.erode((A > 0.25).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    hp = A - cv2.GaussianBlur(A, (0, 0), 1.5)
    return float(hp[core].std() / A[core].mean())


def along_roof(A):
    """Темність даху вздовж (на кожен стовпчик — сума по висоті смуги) і висота середньої лінії."""
    cols = np.nonzero(A.max(0) > 0.3)[0]
    x0, x1 = cols[0] + 25, cols[-1] - 25                     # без кінців (початок на перекладині, згасання)
    sub = A[:, x0:x1]
    mass = sub.sum(0)
    yc = (sub * np.arange(A.shape[0])[:, None]).sum(0) / np.maximum(mass, 1e-6)
    return mass, yc


# --------------------------------------------------------------- форма згасання ----

def test_power_curves_crossfade_sum_to_one():
    """Рівнопотужний перехід: згасання одного шматка² + наростання іншого² = 1 у кожній точці перекриття."""
    shape, entry, axis = (5, 200), (0.0, 2.0), (1.0, 0.0)
    out = axis_window(shape, entry, axis, 0.0, 100.0, 0.0, 40.0, ("smooth", "power"))[2, 60:101]
    inn = axis_window(shape, (60.0, 2.0), axis, 0.0, 100.0, 40.0, 0.0, ("power", "smooth"))[2, 60:101]
    assert np.allclose(out ** 2 + inn ** 2, 1.0, atol=0.02)
    with pytest.raises(ValueError):
        axis_window(shape, entry, axis, 0.0, 100.0, 5.0, 5.0, ("smooth", "кривa"))


# ------------------------------------------------------------------ стики даху ----

def test_overlap_roof_has_no_join_strokes_and_pieces_overlap(S):
    ts = make_ts(S, sqrt_roof__overhang_jitter=0.0)
    c = comp(ts, LONG)
    segs = [i for i in c.box.items if isinstance(i, SegmentItem)]
    assert len(segs) >= 2 and not [i for i in c.box.items if isinstance(i, JoinItem)]
    ov = ts.cfg["sqrt_roof"]["join_overlap"]
    for a, b in zip(segs, segs[1:]):
        assert a.pts[-1][0] - b.pts[0][0] == pytest.approx(ov, abs=0.02)      # наступний заходить на попередній
        assert a.curves[1] == "power" and b.curves[0] == "power"


def test_bridge_mode_as_before(S):
    ts = make_ts(S, sqrt_roof__joins="bridge")
    c = comp(ts, LONG)
    segs = [i for i in c.box.items if isinstance(i, SegmentItem)]
    joins = [i for i in c.box.items if isinstance(i, JoinItem)]
    assert len(joins) == len(segs) - 1 >= 1 and all(s.curves == ("smooth", "smooth") for s in segs)


def roof_p1(S, monkeypatch, joins, key):
    """Сторінковий рендер (колір, як на фото): темність середини лінії даху вздовж — найсвітліший 1 % відносно
    медіани (без початку на перекладині й кінця, що згасає). Світла зарубка на стику знижує це число."""
    from hw.pipeline import lines_image
    roof = copy.deepcopy(S.cfg["typeset"]["sqrt_roof"])
    roof.update(joins=joins, overhang_jitter=0.0)
    monkeypatch.setitem(S.cfg["typeset"], "sqrt_roof", roof)
    img = lines_image(S, [".", f"${LONG}$"], seed_key=key, width=2400, step=150).astype(float)
    dark = 1 - img.mean(2) / 255
    band = int(np.argmax((dark > 0.4).sum(1)))                 # найдовша горизонтальна смуга — дах
    sub = dark[band - 8:band + 9]
    cols = np.nonzero(sub.max(0) > 0.4)[0]
    core = np.sort(sub, axis=0)[-3:].mean(0)[cols[0] + 60:cols[-1] - 30]
    sm = np.convolve(core, np.ones(3) / 3, mode="same")
    return float(np.percentile(sm, 1) / np.median(sm))


def test_roof_has_no_light_notches_at_joins(S, monkeypatch):
    """Уздовж даху немає світлих зарубок на стиках (overlap); контроль — старий спосіб (bridge) їх має
    (тест справді бачить стики): виміряно 0,82–0,84 проти 0,90–0,91."""
    keys = ("rj", "rk", "rl")
    new = min(roof_p1(S, monkeypatch, "overlap", k) for k in keys)
    old = max(roof_p1(S, monkeypatch, "bridge", k) for k in keys)
    assert new >= 0.87, new
    assert old <= new - 0.04, (old, new)


def test_roof_centerline_has_no_step(S):
    """Середня лінія даху без уступів на стиках: висота змінюється плавно (стрибок між сусідніми стовпчиками
    менший за 1 px сторінки)."""
    for seed in range(4):
        ts = make_ts(S, seed, sqrt_roof__overhang_jitter=0.0)
        c = comp(ts, LONG)
        _, yc = along_roof(layer(S, c, roof_items(c)))
        yc = np.convolve(yc, np.ones(3) / 3, mode="valid")
        assert np.abs(np.diff(yc)).max() < 1.0, (seed, np.abs(np.diff(yc)).max())


# ------------------------------------------------------------------- текстура ----

def test_texture_config_validated(S):
    assert Texture.from_cfg({"smooth": None, "noise": 1.0}) is None           # нейтральна — як без неї
    assert Texture.from_cfg({"smooth": 0.5, "noise": 2}) == Texture(0.5, 2.0)
    for bad in ({"smooth": 1.5}, {"smooth": -0.1}, {"noise": -1}):
        with pytest.raises(ValueError):
            Texture.from_cfg(bad)
    with pytest.raises(ConfigError):
        make_ts(S, sqrt_roof__joins="шов")
    with pytest.raises(ConfigError):
        make_ts(S, sqrt_roof__join_overlap=0.5)                               # не менше за min_piece


def test_roof_smoother_than_raw_scan(S):
    """Дах зі згладженням (texture.smooth) — менше зерна, ніж скан як є; форма/темність майже ті самі."""
    def measure(tex):
        ts = make_ts(S, 2, sqrt_roof__texture=tex, sqrt_roof__overhang_jitter=0.0)
        c = comp(ts, LONG)
        A = layer(S, c, roof_items(c))
        return grain(A), float(A[A > 0.25].mean())
    g0, d0 = measure({"smooth": None, "noise": 1.0})
    g1, d1 = measure(S.cfg["typeset"]["sqrt_roof"]["texture"])
    assert g1 < g0 * 0.95 and d1 == pytest.approx(d0, abs=0.03)


def test_stretched_sign_grain_like_letters(S):
    """Розтягнутий знак «√» — із зерном, як у літер виразу (а не гладкий): у межах ±30 %; без своєї текстури
    (noise 1) — помітно гладший (контроль)."""
    def ratio(tex):
        out = []
        for seed in range(3):
            ts = make_ts(S, seed, sqrt__texture=tex)
            c = comp(ts, r"\sqrt{\frac{1}{2\pi}}")
            rad = [i for i in c.box.items if isinstance(i, GlyphItem) and i.role == "radical"]
            let = [i for i in c.box.items if isinstance(i, GlyphItem) and i.role != "radical"]
            assert "~vs" in rad[0].rec.id
            A = layer(S, c, rad)
            rows = np.nonzero(A.max(1) > 0.25)[0]
            h = rows[-1] - rows[0]
            A[:rows[0] + int(0.3 * h)] = 0                     # лише середина — довгий (розтягнутий) штрих
            A[rows[0] + int(0.7 * h):] = 0
            out.append(grain(A) / grain(layer(S, c, let)))
        return float(np.mean(out))
    now, plain = ratio(S.cfg["typeset"]["sqrt"]["texture"]), ratio({"smooth": None, "noise": 1.0})
    assert 0.7 <= now <= 1.3, now
    assert plain < now - 0.1, (plain, now)


def test_short_sign_texture_untouched(S):
    """Короткий корінь (знак не збільшений) — як скан: своя текстура знака на нього не діє."""
    ts1 = make_ts(S, 1)
    ts0 = make_ts(S, 1, sqrt__texture={"smooth": None, "noise": 1.0})
    c1, c0 = comp(ts1, r"\sqrt{2}"), comp(ts0, r"\sqrt{2}")
    r1 = [i for i in c1.box.items if isinstance(i, GlyphItem) and i.role == "radical"]
    r0 = [i for i in c0.box.items if isinstance(i, GlyphItem) and i.role == "radical"]
    assert np.array_equal(layer(S, c1, r1), layer(S, c0, r0))

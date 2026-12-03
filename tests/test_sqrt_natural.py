"""Корінь у природному розмірі (typeset.sqrt.size: natural) і розтягування довгого штриха ЗА НАПРЯМКОМ
(glyphs/stretch.py: zones single, direction along).

Вимоги автора: знак не менший за написаний; збільшується, лише коли вираз не вміщається; тягнеться лише довгий
штрих — під тим кутом, під яким він написаний; товщина лінії — як у звичайних символів, хоч який високий знак.
"""
from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from hw.core.config import ConfigError
from hw.glyphs.stretch import DEFAULTS as SD, StretchedGlyphs, StretchZoneFinder, StrokeDirection
from hw.pipeline import Setup
from hw.typeset.ink import extent
from hw.typeset.typesetter import Compound, Typesetter


@pytest.fixture(scope="module")
def S():
    return Setup(42)


def make_ts(S, seed=1, **over):
    cfg = copy.deepcopy(S.cfg["typeset"])
    for k, v in over.items():
        path = k.split("__")
        d = cfg
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = v
    from hw.glyphs.library import VariantPicker
    return Typesetter(cfg, S.lib, VariantPicker(S.lib, random.Random(seed)), S.spacer, random.Random(seed),
                      S.lib.bank_words())


def sqrt_box(ts, src):
    return [a for a in ts.atoms(src) if isinstance(a, Compound) and a.box.kind == "sqrt"][0].box


def radical(box):
    return box.glyphs("radical")[0]


def body_extent(ts, box):
    from hw.typeset.box import Box, GlyphItem, StrokeItem
    items = [i for i in box.items if isinstance(i, GlyphItem) and i.role != "radical"] + \
            [i for i in box.items if isinstance(i, StrokeItem)]
    return extent(Box(items=items), ts.profiles)


def stretched(rec):
    return "~vs" in rec.id


# ------------------------------------------------- синтетичний похилий штрих ----

def slanted(h=80, w=60, k=0.25, thick=5, x0=12, tick=True):
    """Альфа: довгий похилий штрих x = x0 + k·y (зверху вниз праворуч), зверху — гачок-перекладина, знизу — засічка."""
    a = np.zeros((h, w), np.float32)
    for y in range(6, h - 6):
        c = x0 + k * y
        a[y, int(round(c - thick / 2)):int(round(c + thick / 2))] = 1.0
    a[2:7, x0:x0 + 35] = 1.0                                      # перекладина зверху (рядки з одним штрихом,
    if tick:                                                      #   але в end_guard — не тягнуться)
        cb = int(round(x0 + k * (h - 7)))
        a[h - 8:h - 2, cb - 14:cb] = 1.0
    return a


def centres(a, rows):
    out = []
    for y in rows:
        xs = np.nonzero(a[y] >= 0.5)[0]
        out.append(xs.mean() if len(xs) else np.nan)
    return np.array(out)


def widths(a, rows):
    return np.array([(a[y] >= 0.5).sum() for y in rows], float)


def cfg_along(**over):
    c = dict(SD, zones="single", direction="along", follow=1.0, method="smooth")
    c["wave"] = dict(SD["wave"], enabled=False)
    c.update(over)
    return c


class FakeLib:
    """Мінімальна бібліотека для StretchedGlyphs: альфа за файлом, add_virtual."""

    def __init__(self):
        self._a = {}

    def alpha(self, rec):
        return self._a[rec.file]

    def add_virtual(self, rec, a):
        self._a[rec.file] = a


def top_pad(a, b, rows=8):
    """Зсув верху розтягнутої альфи відносно джерела (ціле поле зліва): де верхні рядки збігаються."""
    for p in range(0, b.shape[1] - a.shape[1] + 1):
        if np.array_equal(b[:rows, p:p + a.shape[1]], a[:rows]):
            return p
    return None


def fake_rec(a, lib, entry=None, exit=None):
    from hw.glyphs.library import GlyphRec
    r = GlyphRec(id="syn", key="√", variant=1, kind="symbol", lines=1, file="syn.png", step_px=40.0,
                 w_px=a.shape[1], h_px=a.shape[0], baseline_px=a.shape[0] - 4.0, width=a.shape[1] / 40,
                 ascent=1.0, descent=0.1, entry=entry, exit=exit)
    lib._a[r.file] = a
    return r


# ------------------------------------------------------------- ділянка ----

def test_single_zone_is_long_single_stroke():
    a = slanted()
    z = StretchZoneFinder(cfg_along()).find(a)
    assert len(z) == 1
    y0, y1 = z[0]
    assert 8 <= y0 <= 20 and 60 <= y1 <= 74                     # між перекладиною й засічкою (кінці не тягнуться)
    assert StretchZoneFinder(cfg_along(min_zone=0.95)).find(a) == ()     # коротша за min_zone — не тягнеться


def test_zones_option_validated():
    with pytest.raises(ValueError):
        StretchZoneFinder(cfg_along(zones="інше")).find(slanted())


# ---------------------------------------------------- розтягування за напрямком ----

@pytest.mark.parametrize("k", [0.25, -0.2, 0.0])
def test_along_keeps_angle_and_thickness(k):
    """Новий штрих іде під тим самим кутом (нахил центрів = k), товщина рядка — як у джерела.
    Вертикальне розтягування робить штрих крутішим (нахил k/розтягнення) — для контролю."""
    a = slanted(k=k, x0=12 if k >= 0 else 40)
    lib = FakeLib()
    rec = fake_rec(a, lib)
    add = 60
    r = StretchedGlyphs(lib, cfg_along()).make(rec, add)
    b = lib.alpha(r)
    assert b.shape[0] == a.shape[0] + add
    rows = np.arange(25, b.shape[0] - 25)
    c = centres(b, rows)
    slope = np.polyfit(rows[~np.isnan(c)], c[~np.isnan(c)], 1)[0]
    assert slope == pytest.approx(k, abs=0.03)
    assert np.median(widths(b, rows)) == pytest.approx(np.median(widths(a, np.arange(20, 60))), abs=1.0)
    if k:
        rv = StretchedGlyphs(FakeLib() if False else lib, cfg_along(direction="vertical")).make(rec, add)
        cv = centres(lib.alpha(rv), rows)
        sv = np.polyfit(rows[~np.isnan(cv)], cv[~np.isnan(cv)], 1)[0]
        assert abs(sv) < abs(k) * 0.75                           # вертикально — крутіше (контроль)


def test_along_top_exact_bottom_rigid():
    """Верх (перекладина) — піксель у піксель (лише поле pad зліва); низ (засічка) — той самий, зсунутий як ціле
    на add по вертикалі й на k·add убік (за напрямком штриха)."""
    k = 0.25
    a = slanted(k=k)
    lib = FakeLib()
    rec = fake_rec(a, lib)
    add = 50
    r = StretchedGlyphs(lib, cfg_along()).make(rec, add)
    b = lib.alpha(r)
    pad = top_pad(a, b)
    assert pad is not None and pad <= 1                           # верх — точна копія (нахил праворуч — поле ≈ 0)
    ya, yb = np.arange(a.shape[0] - 8, a.shape[0]), np.arange(b.shape[0] - 8, b.shape[0])
    ma, mb = a[ya], b[yb]
    cx = lambda m: (m * np.arange(m.shape[1])).sum() / m.sum()
    assert cx(mb) - cx(ma) == pytest.approx(k * add, abs=1.0)
    assert mb.sum() == pytest.approx(ma.sum(), rel=0.05)


def test_along_moves_points_with_stroke():
    """Точки гліфа переносяться на ту саму точку штриха: вихід угорі — лише поле зліва; точка внизу — разом
    із засічкою (на add нижче, на k·add убік)."""
    from hw.glyphs.library import Anchor
    k = -0.2
    a = slanted(k=k, x0=40)
    lib = FakeLib()
    rec = fake_rec(a, lib, entry=Anchor(30.0, 75.0, "tail"), exit=Anchor(70.0, 4.0, "top"))
    add = 40
    r = StretchedGlyphs(lib, cfg_along()).make(rec, add)
    pad = top_pad(a, lib.alpha(r))
    assert pad is not None and abs(pad - (-k * add)) <= 1.5       # поле зліва — під зсув засічки ліворуч
    assert (r.exit.x, r.exit.y) == pytest.approx((70.0 + pad, 4.0), abs=0.05)
    assert r.entry.y == pytest.approx(75.0 + add, abs=0.05)
    assert r.entry.x == pytest.approx(30.0 + pad + k * add, abs=1.0)
    assert r.w_px == lib.alpha(r).shape[1] and r.width == pytest.approx(r.w_px / r.step_px)


def test_follow_zero_uses_mean_direction():
    """follow 0 — один нахил для всієї ділянки (медіана), follow 1 — місцевий; перевірка меж follow."""
    d0 = StrokeDirection(cfg_along(follow=0.0))
    a = slanted(k=0.2)
    k0 = d0.slope(a, ((15, 65),))
    assert np.allclose(k0, k0[0]) and k0[0] == pytest.approx(0.2, abs=0.03)
    with pytest.raises(ValueError):
        StrokeDirection(cfg_along(follow=1.5))
    with pytest.raises(ValueError):
        StretchedGlyphs(FakeLib(), cfg_along(direction="вбік"))


def test_vertical_default_unchanged_width():
    """Дужки, ∫ (direction: vertical за замовчуванням) — ширина та сама, без бічного зсуву."""
    a = slanted(k=0.0)
    lib = FakeLib()
    rec = fake_rec(a, lib)
    c = dict(SD, zones="single")
    r = StretchedGlyphs(lib, c).make(rec, 30)
    assert lib.alpha(r).shape == (a.shape[0] + 30, a.shape[1]) and "a" not in r.id.split("~")[1].replace("vs", "")


# ---------------------------------------------------------------- корінь ----

@pytest.mark.parametrize("src", [r"\sqrt{2}", r"\sqrt{x}", r"\sqrt{a}", r"\sqrt{n}"])
def test_short_body_natural_sign(S, src):
    """Вираз уміщається під написаний знак — знак як є: не розтягнутий, не зменшений, не сплющений.
    (Не «3»: деякі ваші «3» вищі за перекладину будь-якого «√» — тоді знак за правилом трохи подовжується.)"""
    for seed in range(4):
        ts = make_ts(S, seed)
        rad = radical(sqrt_box(ts, src))
        assert not stretched(rad.rec) and rad.sx == rad.sy == 1.0, (src, seed, rad.rec.id, rad.sx, rad.sy)


def test_natural_sign_same_size_for_short_bodies(S):
    """Розмір знака не стрибає з кожним виразом: для коротких виразів — той самий гліф у тому самому розмірі."""
    ts = make_ts(S)
    sizes = set()
    for src in (r"\sqrt{2}", r"\sqrt{x}", r"\sqrt{a}", r"\sqrt{3}", r"\sqrt{n}"):
        rad = radical(sqrt_box(ts, src))
        sizes.add((rad.rec.id, rad.rec.h_px, rad.sx, rad.sy))
    for gid, h, sx, sy in sizes:
        assert h == S.lib.base[gid].h_px and sx == sy == 1.0


@pytest.mark.parametrize("src", [r"\sqrt{\frac{c^2}{2}}", r"\sqrt{\frac{1}{2\pi}}", r"\sqrt{\frac{a+b}{c-d}}"])
def test_tall_body_stretches_long_stroke_only(S, src):
    """Вираз не вміщається — подовжується довгий штрих: знак розтягнутий (віртуальний гліф), масштаб рядка
    (sx = sy = 1, тож товщина ліній як у символів), перекладина — на bar_clear над виразом, низ — під виразом."""
    for seed in range(3):
        ts = make_ts(S, seed)
        box = sqrt_box(ts, src)
        rad = radical(box)
        assert stretched(rad.rec) and rad.sx == rad.sy == 1.0, (src, seed)
        b = ts.builders["sqrt"]
        ib, bl = b.ink_span(rad.rec, ts)
        bx0, bx1, by0, by1 = body_extent(ts, box)
        c = ts.cfg["sqrt"]
        bar = rad.y + bl
        assert bar >= by1 + c["bar_clear"] - 1e-6
        assert bar == pytest.approx(by1 + c["bar_clear"], abs=2.0 / rad.rec.step_px)   # не вище потрібного (≤ 2 px)
        assert rad.y + ib <= min(by0, 0.0) - c["below"] + 2.0 / rad.rec.step_px


def test_tall_sign_keeps_stroke_thickness(S):
    """Товщина довгого штриха в розтягнутому знаку — як у написаному (у px гліфа, той самий масштаб рядка)."""
    ts = make_ts(S)
    rad = radical(sqrt_box(ts, r"\sqrt{\frac{1}{2\pi}}"))
    src = S.lib.base[rad.rec.origin]
    fz = ts.builders["sqrt"].stretched
    z = fz.zones(src)[0]
    a0, a1 = S.lib.alpha(src), S.lib.alpha(rad.rec)
    w0 = np.median(widths(a0, np.arange(*z)))
    mid = np.arange(int(a1.shape[0] * 0.35), int(a1.shape[0] * 0.65))
    one = StretchZoneFinder.single_rows(a1, 0.5)[mid]
    w1 = np.median(widths(a1, mid[one]))
    assert w1 == pytest.approx(w0, abs=1.5)


def test_stretched_sign_follows_written_direction(S):
    """Розтягнутий знак іде за напрямком штриха: подовжена частина нахилена як написаний штрих, а не
    випрямлена у вертикаль (контроль — той самий знак, розтягнутий вертикально)."""
    src_ts = make_ts(S)
    rad = radical(sqrt_box(src_ts, r"\sqrt{rac{rac{a}{b}}{rac{c}{d}}}"))
    src = S.lib.base[rad.rec.origin]
    add = (rad.rec.h_px - src.h_px)

    def slope_of(direction):
        sg = StretchedGlyphs(S.lib, {**src_ts.cfg["stretch"], **src_ts.cfg["sqrt"]["long_stroke"],
                                     "direction": direction})
        a1 = S.lib.alpha(sg.make(src, add))
        rows = np.arange(int(a1.shape[0] * 0.3), int(a1.shape[0] * 0.7))
        rows = rows[StretchZoneFinder.single_rows(a1, 0.5)[rows]]
        return np.polyfit(rows, centres(a1, rows), 1)[0]
    fz = src_ts.builders["sqrt"].stretched
    z = fz.zones(src)[0]
    k_loc = StrokeDirection({**fz.cfg, "follow": 1.0}).slope(S.lib.alpha(src), (z,))[z[0]:z[1]]
    k_along, k_vert = slope_of("along"), slope_of("vertical")
    assert np.median(k_loc) > 0.03                                 # ваш «√»: штрих похилий (контроль даних)
    assert k_along > k_vert + 0.03                                 # за напрямком — нахил зберігається, не випрямлюється
    assert k_along <= float(k_loc.max()) + 0.02                    # і не нахиленіший за найпохиліше місце штриха


def test_roof_starts_at_moved_exit(S):
    """Дах починається від точки виходу розтягнутого знака (перенесеної разом із перекладиною)."""
    ts = make_ts(S, sqrt_roof__overhang_jitter=0.0, sqrt_roof__tilt_sd=0.0)
    box = sqrt_box(ts, r"\sqrt{\frac{c^2}{2}}")
    rad = radical(box)
    from hw.typeset.box import SegmentItem
    seg = [i for i in box.items if isinstance(i, SegmentItem)][0]
    ex = ts.builders["sqrt"].exit_point(rad.rec, ts)
    tx = rad.x + ex.x / rad.rec.step_px * rad.sx
    ty = rad.y + (rad.rec.baseline_px - ex.y) / rad.rec.step_px * rad.sy
    assert seg.x == pytest.approx(tx - ts.cfg["sqrt_roof"]["overlap"]) and seg.y == pytest.approx(ty)
    src = S.lib.base[rad.rec.origin]
    assert ex.y == pytest.approx(src.exit.y if src.exit else ex.y, abs=0.01)           # перекладина — не зсунута


def test_variant_without_long_stroke_replaced_then_uniform(S):
    """Варіант, у якого довгий штрих не знайдено, замінюється іншим; не тягнеться жоден — рівномірне збільшення
    без сплющування (sx = sy > 1)."""
    ts = make_ts(S)
    for seed in range(6):
        ts.rng = random.Random(seed)
        rad = radical(sqrt_box(ts, r"\sqrt{\frac{1}{2\pi}}"))
        assert ts.builders["sqrt"].stretched.zones(S.lib.base[rad.rec.origin])
    ts = make_ts(S, sqrt__long_stroke__min_zone=0.99)
    rad = radical(sqrt_box(ts, r"\sqrt{\frac{1}{2\pi}}"))
    assert not stretched(rad.rec) and rad.sx == pytest.approx(rad.sy) and rad.sx > 1.0


def test_small_overflow_is_not_stretched(S):
    """Бракує менше за ladder.stretch_min — знак не тягнеться (лише зсувається)."""
    ts = make_ts(S, ladder__stretch_min=10.0)
    rad = radical(sqrt_box(ts, r"\sqrt{\frac{c^2}{2}}"))
    assert not stretched(rad.rec) and rad.sx == rad.sy == 1.0


def test_sqrt_in_script_uses_script_scale(S):
    """Корінь у степені: природний знак у масштабі степеня (без розтягування й сплющування)."""
    ts = make_ts(S)
    at = [a for a in ts.atoms(r"e^{\sqrt{2}}") if isinstance(a, Compound)][0]
    from hw.typeset.box import Box

    def find(b):
        for it in b.items:
            if getattr(it, "role", "") == "radical":
                return it
            if isinstance(it, Box) or hasattr(it, "items"):
                got = find(it)
                if got is not None:
                    return got
        return None
    rad = find(at.box)
    assert rad is not None and rad.sx == rad.sy < 1.0 and not stretched(rad.rec)


def test_fixed_mode_as_before(S):
    ts = make_ts(S, sqrt__size="fixed")
    f = ts.cfg["sqrt"]["fixed"]
    for src in (r"\sqrt{2}", r"\sqrt{\frac{c^2}{2}}"):
        rad = radical(sqrt_box(ts, src))
        assert not stretched(rad.rec)
        assert f["stretch"][0] - 1e-9 <= rad.sx / rad.sy <= f["stretch"][1] + 1e-9


def test_config_validated(S):
    with pytest.raises(ConfigError):
        make_ts(S, sqrt__size="великий")
    with pytest.raises(ValueError):
        make_ts(S, sqrt__long_stroke__direction="вбік")


def test_deterministic(S):
    a = radical(sqrt_box(make_ts(S, 3), r"\sqrt{\frac{c^2}{2}}"))
    b = radical(sqrt_box(make_ts(S, 3), r"\sqrt{\frac{c^2}{2}}"))
    assert a.rec.id == b.rec.id and (a.x, a.y) == (b.x, b.y)

"""Тести етапу 3 — з'єднання малих українських літер (на справжніх гліфах).

  python -m pytest tests -q
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from hw.background.geom import FlatGeom
from hw.core.config import load
from hw.core.rng import Rng
from hw.glyph_render.raw import DEFAULTS as RENDER_DEFAULTS, GlyphRasterizer
from hw.glyphs.library import GlyphLibrary, VariantPicker, apply_join_overrides
from hw.joins import anchors as JA
from hw.joins.joiner import DEFAULTS as JOIN_DEFAULTS, Joiner, cursive_pair, entry_for, join_curve, map_dir, tangents
from hw.joins.stroke import JoinStroke
from hw.layout.simple import DEFAULTS as LAYOUT_DEFAULTS, Layout
from hw.markup.inline import Piece, text_items
from hw.pipeline import Joins
from hw.render.page import glyph_transform, ink_layer, join_lines
from hw.spacing.spacer import DEFAULTS as SPACING_DEFAULTS, Spacer

TEXT = "Знайти ймовірність того, що виграє команда сім очок мама наш дорога вона обидва"


@pytest.fixture(scope="module")
def jcfg():
    return load("joins", JOIN_DEFAULTS)


@pytest.fixture(scope="module")
def lib(jcfg):
    L = GlyphLibrary.load()
    L.attach_anchors(JA.ensure(L, jcfg["letters"]))
    return L


def _geom():
    return FlatGeom(W=4000, H=900, step=120, top=150, n=6, x0=60, x1=3940)


def _layout(lib, jcfg, seed=1, spacing=None, joins=True):
    rng = Rng(seed)
    sp = dict(load("spacing", SPACING_DEFAULTS), **(spacing or {}))
    picker = VariantPicker(lib, rng.stream("variants"))
    joiner = Joiner(jcfg, rng.stream("joins")) if joins else None
    g = _geom()
    lay = dict(LAYOUT_DEFAULTS, header_title="", header_margin="")
    L = Layout(picker, Spacer(sp, rng.stream("spacing"), lib), lay, {"odd": g, "even": g}, [], joiner)
    L.add_task([TEXT], first=True)
    return L, rng


def _joins(lib, jcfg, rng):
    return Joins(jcfg, JoinStroke(jcfg["stroke"], lib, 2.0, 3.5), rng)


def _raster(lib):
    return GlyphRasterizer(lib, dict(RENDER_DEFAULTS, density_gamma=2.0))


def test_line_starts_and_ends_on_ink(lib, jcfg):
    """Кінці лінії лежать на чорнилі гліфів (точка виходу лівого й входу правого)."""
    L, rng = _layout(lib, jcfg)
    page = L.pages[0]
    raster = _raster(lib)
    A = ink_layer(page, raster, 1.0, (900, 4000))            # лише гліфи
    lines = join_lines(page, 1.0, _joins(lib, jcfg, rng))
    assert len(lines) >= 10
    for pts, w, d, *_ in lines:
        for p in (pts[0], pts[-1]):
            x, y = int(round(p[0])), int(round(p[1]))
            assert A[y - 3:y + 4, x - 3:x + 4].max() > 0.3, f"кінець лінії не на чорнилі: {p}"


def test_no_kink_at_exit(lib, jcfg):
    """Лінія продовжує хвостик виходу без зламу (кут між хвостиком і початком лінії ≤ 40°, якщо хвостик
    не дивиться круто вниз — тоді лінія обмежена exit_min_angle)."""
    L, _ = _layout(lib, jcfg)
    page = L.pages[0]
    prev, checked = None, 0
    for pl in page.placed:
        if pl.box.join and prev is not None:
            pr, cr = prev.box.rec, pl.box.rec
            Mo = glyph_transform(page.geom, prev.line, prev.x, prev.box.piece, pr, 1.0)
            Mi = glyph_transform(page.geom, pl.line, pl.x, pl.box.piece, cr, 1.0)
            if pr.exit.dir is not None:
                d = map_dir(Mo, pr.exit.dir)
                elev = math.degrees(math.atan2(-d[1], d[0]))
                if d[0] > 0.05 and elev >= jcfg["exit_min_angle"]:
                    pts = join_curve(Mo, pr.exit, Mi, entry_for(pr, cr), jcfg, 0.0, n=200)
                    t = pts[3] - pts[0]
                    t = t / np.linalg.norm(t)
                    ang = math.degrees(math.acos(float(np.clip(t @ d, -1, 1))))
                    assert ang <= 40, f"{pr.id}→{cr.id}: злам {ang:.0f}°"
                    checked += 1
        prev = pl
    assert checked >= 3


def test_forbidden_pairs_and_non_letters_not_joined(lib, jcfg):
    assert not cursive_pair(Piece("З"), Piece("н"))            # велика на початку слова
    assert not cursive_pair(Piece("а"), Piece("b"))             # латиниця
    assert not cursive_pair(Piece("а"), Piece("5"))             # цифра
    assert not cursive_pair(Piece("а"), Piece("'"))             # апостроф
    assert not cursive_pair(Piece("а", math=True), Piece("б", math=True))   # формула
    assert not cursive_pair(Piece("а", scale=0.65), Piece("б", scale=0.65)) # індекс
    assert not cursive_pair(Piece("w:слово"), Piece("а"))       # слово з банку
    assert cursive_pair(Piece("а"), Piece("б"))
    L, _ = _layout(lib, jcfg)
    prev = None
    for pl in L.pages[0].placed:
        if pl.box.join:
            assert cursive_pair(prev.box.piece, pl.box.piece)
            assert prev.box.rec.exit is not None and pl.box.rec.entry is not None
        prev = pl


def test_joins_disabled_equals_stage1(lib, jcfg):
    """Без з'єднань — точно вихід етапу 1 (ті самі позиції й варіанти, без ліній)."""
    off = dict(jcfg, enabled=False)
    L1, _ = _layout(lib, off)
    L0, _ = _layout(lib, jcfg, joins=False)
    a = [(p.line, round(p.x, 6), p.box.rec.id if p.box.rec else None, p.box.join) for p in L1.pages[0].placed]
    b = [(p.line, round(p.x, 6), p.box.rec.id if p.box.rec else None, p.box.join) for p in L0.pages[0].placed]
    assert a == b
    assert not any(j for *_, j in a)


def test_spacing_change_does_not_change_joins(lib, jcfg):
    """Зміна відступів не змінює ні точок, ні рішень з'єднання."""
    La, _ = _layout(lib, jcfg)
    Lb, _ = _layout(lib, jcfg, spacing={"cursive_gap": 0.15, "word": 0.5})
    sig = lambda L: [(p.box.rec.id if p.box.rec else None, p.box.join,
                      p.box.rec.exit if p.box.rec else None) for p in L.pages[0].placed]
    assert sig(La) == sig(Lb)
    assert [p.x for p in La.pages[0].placed] != [p.x for p in Lb.pages[0].placed]


def test_line_width_matches_tails(lib, jcfg):
    """Товщина лінії біля кінців ≈ товщина хвостиків (у межах обмежень min/max_width)."""
    L, rng = _layout(lib, jcfg)
    page = L.pages[0]
    st = jcfg["stroke"]
    prev = None
    lines = iter(join_lines(page, 1.0, _joins(lib, jcfg, rng)))
    for pl in page.placed:
        if pl.box.join and prev is not None:
            pts, w, d, *_ = next(lines)
            Mo = glyph_transform(page.geom, prev.line, prev.x, prev.box.piece, prev.box.rec, 1.0)
            s = math.sqrt(abs(np.linalg.det(Mo[:, :2])))
            want = np.clip(prev.box.rec.exit.width * s * st["width_scale"], st["min_width"] * 120, st["max_width"] * 120)
            assert abs(w[0] - want) < 0.05 * want + 0.01
        prev = pl


def test_lift_chance_statistics(jcfg):
    """Частка відривів ≈ lift_chance (для літери з таблиці — її lift)."""
    from hw.glyphs.library import Anchor, GlyphRec
    a = Anchor(0, 0, "bottom")
    rec = GlyphRec("x", "н", 1, "", 1, "", 80, 10, 10, 8, 0.1, 0.1, 0.0, entry=a, exit=a)
    for key, p in (("н", jcfg["lift_chance"]), ("р", jcfg["letters"]["р"]["lift"])):
        J = Joiner(jcfg, random.Random(5))
        n = 20000
        lifts = sum(not J.decide(Piece(key), rec, Piece("а"), rec) for _ in range(n))
        sd = math.sqrt(p * (1 - p) / n)
        assert abs(lifts / n - p) < 4 * sd + 1e-3, (key, lifts / n, p)


def test_manual_anchor_override(lib):
    r = lib.variants("а")[0]
    r2 = apply_join_overrides(r, {"exit": [10, 20], "joinable_in": False})
    assert (r2.exit.x, r2.exit.y, r2.exit.manual) == (10.0, 20.0, True) and not r2.join_in
    assert apply_join_overrides(r, {"exit": "none"}).exit is None


def test_cursive_gap_mostly_short(jcfg):
    """Відступ між прописними: зазвичай близько cursive_gap, довгі — рідко."""
    cfg = load("spacing", SPACING_DEFAULTS)
    sp = Spacer(cfg, random.Random(3))
    g = np.array([sp.gap(Piece("а"), None, "LETTER", Piece("б"), None, "LETTER", True).ink for _ in range(5000)])
    c, j = cfg["cursive_gap"], cfg["jitter"]["cursive"]
    sd = c * j["pct"] / 100 + j["abs"]
    long_ = (g > c + j["clip"] * sd + 1e-9).mean()
    assert abs(np.median(g) - c) < 0.01
    assert long_ < 2 * j["long_chance"]


# ----------------------------------------------------------- текстура лінії ----

def _one_join(lib, jcfg, mode="strip", seed=1):
    L, rng = _layout(lib, jcfg, seed)
    page = L.pages[0]
    cfg = dict(jcfg["stroke"], texture=dict(jcfg["stroke"]["texture"], mode=mode))
    J = Joins(jcfg, JoinStroke(cfg, lib, 2.0, 3.5), rng)
    lines = join_lines(page, 1.0, J)
    return J, lines


def test_strip_reproduces_real_dash(lib, jcfg):
    """Пряма лінія з товщиною, як у рисочки, = пікселі справжньої рисочки (та сама текстура ручки)."""
    import cv2
    tx = dict(jcfg["stroke"]["texture"], mode="strip", strip_blur=0.0, end_blend=0.001)
    cfg = dict(jcfg["stroke"], texture=tx, min_width=0.0, max_width=1.0, width_scale=1.0)
    S = JoinStroke(cfg, lib, 1.0, 3.5)
    st0 = S.strips.strips[0]
    for seed in range(20):                      # знайти випадок без віддзеркалень, зі зсувом 0..
        rng = random.Random(seed)
        st = S.strips.pick(random.Random(seed))
        if np.array_equal(st.alpha, st0.alpha):
            break
    Ls = st0.alpha.shape[1]
    L = Ls - 1
    pts = np.stack([np.linspace(100, 100 + L, 200), np.full(200, 100.0)], 1)
    w = np.full(200, st0.width)
    d = np.full(200, st0.core)
    A = np.zeros((300, 400), np.float32)
    S.draw(A, pts, w, d, random.Random(seed), 100.0)
    hh = st0.alpha.shape[0] // 2
    got = A[100 - hh:100 + hh + 1, 100 + 3:100 + L - 3]
    want = st0.alpha[:, 3:L - 3]
    c = np.corrcoef(got.ravel(), want.ravel())[0, 1]
    assert c > 0.9, c


def test_strip_differs_from_flat(lib, jcfg):
    """strip — не гладка лінія: у серцевині є нерівність, як у справжніх штрихах (білі цятки, смуги)."""
    import cv2
    res = {}
    for mode in ("strip", "flat"):
        J, lines = _one_join(lib, jcfg, mode)
        vals = []
        for pts, w, d, rng, step in lines:
            A = np.zeros((900, 4000), np.float32)
            J.stroke.draw(A, pts, w, d, rng, step)
            m = A > 0.5 * A.max()
            vals.append(float(np.abs(A - cv2.blur(A, (3, 3)))[m].mean()))
        res[mode] = float(np.median(vals))
    assert res["strip"] > res["flat"], res


def test_strip_source_is_handwritten_dash(lib, jcfg):
    from hw.joins.strips import StripBank
    bank = StripBank(lib, jcfg["stroke"]["texture"]["strip_glyphs"])
    assert len(bank) >= 4
    assert {s.source[:5] for s in bank.strips} <= {"u2212", "u2013"}


def test_strip_deterministic(lib, jcfg):
    outs = []
    for _ in range(2):
        J, lines = _one_join(lib, jcfg)
        A = np.zeros((900, 4000), np.float32)
        for pts, w, d, rng, step in lines:
            J.stroke.draw(A, pts, w, d, rng, step)
        outs.append(A)
    assert np.array_equal(outs[0], outs[1])


def test_strip_no_seam_at_ends(lib, jcfg):
    """Кінець лінії не дає плями: альфа лінії в самій точці виходу/входу ≈ 0 (лінія плавно входить у гліф)."""
    J, lines = _one_join(lib, jcfg)
    for pts, w, d, rng, step in lines[:15]:
        A = np.zeros((900, 4000), np.float32)
        J.stroke.draw(A, pts, w, d, rng, step)
        for p in (pts[0], pts[-1]):
            x, y = int(round(p[0])), int(round(p[1]))
            assert A[y, x] < 0.35

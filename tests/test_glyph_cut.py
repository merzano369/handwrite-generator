"""Тести ручного обрізання гліфа (glyphs/cutout.py, редактор: fields/crop.py).

Головне — точки з'єднань: нова рамка зсуває початок координат гліфа, і точки (автоматичні й ручні) мають
лишитися на тому самому пікселі штриха, а з'єднання на сторінці — там само, де були.
Справжній glyphs/overrides.yaml не змінюється (редактор пише в тимчасову копію).
"""
from __future__ import annotations

import os
import random
import urllib.request

import numpy as np
import pytest
import yaml

from hw.core.config import ConfigError, abspath
from hw.glyph_edit.editor import ForcedPicker, GlyphEditor, load_cfg
from hw.glyph_edit.server import make_server
from hw.glyph_edit.store import OverridesStore
from hw.joins import anchors as JA
from hw.pipeline import Setup

PT = "u0432_v2"          # мала «в» — має автоматичні вхід і вихід
DOT = "u0456_v2"         # «і» v2 — бліда крапка за авто-рамкою
Q = 1 / 255 + 1e-6       # index.json зберігає синяву ядра з 4 знаками → окремі пікселі можуть відрізнятися на 1/255


@pytest.fixture(scope="module")
def S():
    return Setup(42)


@pytest.fixture()
def lib(S):
    saved = S.lib.overrides
    yield S.lib
    S.lib.apply(saved)


@pytest.fixture()
def ed(S, tmp_path):
    real = os.path.join(abspath(S.cfg["glyphs"]["root"]), "overrides.yaml")
    tmp = tmp_path / "overrides.yaml"
    tmp.write_text(OverridesStore(real).header(), encoding="utf-8")
    E = GlyphEditor(S, load_cfg(), OverridesStore(str(tmp), str(tmp_path / "backups"), keep=3))
    yield E
    S.lib.apply(OverridesStore(real).load())


def with_ov(lib, gid, **fields):
    ov = {k: dict(v) for k, v in lib.overrides.items()}
    ov[gid] = {**(ov.get(gid) or {}), **fields}
    return ov


def empty_grow(lib, gid, want=(4, 6, 3, 5)):
    """Рамка, ширша за авто на want px з кожного боку (л, в, п, н), але лише по порожньому паперу
    (альфа клітинки там 0) — щоб зображення гліфа не змінилось, а лише зсунулись координати."""
    d = lib.disk[gid]
    a = lib.cut.cell_alpha(d)
    x0, y0, x1, y1 = d.cell_crop
    l, t, r, b = want
    while l and a[y0:y1, x0 - l:x0].any():
        l -= 1
    while t and a[y0 - t:y0, x0 - l:x1].any():
        t -= 1
    while r and a[y0 - t:y1, x1:x1 + r].any():
        r -= 1
    while b and a[y1:y1 + b, x0 - l:x1 + r].any():
        b -= 1
    assert l and t, "немає порожнього паперу зліва/зверху — тест не перевірить зсув"
    return [x0 - l, y0 - t, x1 + r, y1 + b]


# ------------------------------------------------------------- бібліотека ----

def test_no_cut_fields_means_disk_glyph(lib):
    for gid in (PT, DOT, "1_v1"):
        assert lib.base[gid] == lib.disk[gid] or "crop" in (lib.overrides.get(gid) or {})
        r = lib.cut_rec(gid, {})
        assert r is lib.disk[gid]


def test_auto_crop_gives_same_glyph(lib):
    for gid in (PT, DOT, "1_v1", "u0430_v1"):
        d = lib.disk[gid]
        r = lib.cut_rec(gid, {gid: {"crop": list(d.cell_crop)}})
        assert (r.w_px, r.h_px, r.baseline_px, r.cell_crop) == (d.w_px, d.h_px, d.baseline_px, d.cell_crop)
        assert r.entry == d.entry and r.exit == d.exit and r.entry_top == d.entry_top
        assert np.abs(lib.alpha(r) - lib.alpha(d)).max() <= Q


def test_bigger_crop_keeps_old_image_at_offset(lib):
    d = lib.disk[DOT]
    x0, y0, x1, y1 = d.cell_crop
    box = [x0 - 6, y0 - 15, x1 + 9, y1 + 3]
    r = lib.cut_rec(DOT, {DOT: {"crop": box}})
    dx, dy = x0 - box[0], y0 - box[1]
    assert (r.w_px, r.h_px) == (box[2] - box[0], box[3] - box[1])
    assert r.baseline_px == pytest.approx(d.baseline_px + dy)
    assert r.ascent == pytest.approx(r.baseline_px / r.step_px) and r.width == pytest.approx(r.w_px / r.step_px)
    a, a0 = lib.alpha(r), lib.alpha(d)
    assert np.abs(a[dy:dy + d.h_px, dx:dx + d.w_px] - a0).max() <= Q
    assert lib.offset(DOT, {DOT: {"crop": box}}) == (dx, dy)


def test_baseline_in_steps_does_not_move_with_crop(lib):
    """Базова лінія й верх гліфа в кроках — ті самі (рамка лише додала порожнє місце)."""
    box = empty_grow(lib, PT)
    ov = with_ov(lib, PT, crop=box)
    e0, e1 = lib.effective(PT), lib.effective(PT, ov)
    y_old = lib.ink_top_px(e0)
    assert lib.auto_top(e1) == pytest.approx(lib.auto_top(e0))
    assert e1.baseline_px - lib.ink_top_px(lib.cut_rec(PT, ov)) == pytest.approx(e0.baseline_px - y_old)


def test_gain_before_noise_floor_brings_back_pale_dot(lib):
    d = lib.disk[DOT]
    x0, y0, x1, y1 = d.cell_crop
    dot = [x0 + 15, y0 - 16, x1 + 8, y0 - 4]                    # бліда крапка «і» v2 над авто-рамкою
    plain = lib.cut.cell_alpha(d)[dot[1]:dot[3], dot[0]:dot[2]]
    boosted = lib.cut.cell_alpha(d, 1.0, ((*dot, 4.0),))[dot[1]:dot[3], dot[0]:dot[2]]
    assert plain.max() < 0.2 and boosted.max() > 0.4 and (boosted > 0.2).sum() >= 4


def test_boost_changes_only_inside_rectangle(lib):
    d = lib.disk[DOT]
    box = [10, 10, 40, 30]
    a0, a1 = lib.cut.cell_alpha(d), lib.cut.cell_alpha(d, 1.0, ((*box, 3.0),))
    out = np.ones_like(a0, bool)
    out[10:30, 10:40] = False
    assert np.array_equal(a0[out], a1[out])
    assert (a1[~out] >= a0[~out]).all()


def test_gain_scales_whole_glyph(lib):
    d = lib.disk[PT]
    a1, a2 = lib.cut.cell_alpha(d), lib.cut.cell_alpha(d, 2.0)
    assert (a2 >= a1).all() and a2.sum() > a1.sum() * 1.2


def test_cut_fields_only_for_variant_and_validated(lib):
    d = lib.disk[DOT]
    bad = [{d.key: {"crop": list(d.cell_crop)}},                      # шар символу
           {DOT: {"crop": [0, 0, d.cell_w + 1, 10]}},                 # поза клітинкою
           {DOT: {"crop": [20, 20, 20, 30]}},                         # порожня
           {DOT: {"gain": 0}},
           {DOT: {"boosts": [[1, 2, 3]]}},
           {DOT: {"boosts": [[1, 2, 30, 40, -1]]}}]
    for ov in bad:
        with pytest.raises(ConfigError):
            lib.effective(DOT, ov)


def test_overrides_file_accepts_cut_fields(lib, tmp_path):
    from hw.glyphs.library import load_overrides
    p = tmp_path / "o.yaml"
    p.write_text(f"{DOT}:\n  crop: [1, 2, 50, 60]\n  gain: 1.5\n  boosts: [[1, 2, 10, 10, 3.0]]\n", encoding="utf-8")
    assert load_overrides(str(p))[DOT]["gain"] == 1.5


# --------------------------------------------------- автоматичні точки ----

@pytest.mark.parametrize("box_of", [
    lambda lib, d: empty_grow(lib, PT),                                                  # більша рамка
    lambda lib, d: [d.cell_crop[0] + 1, d.cell_crop[1] + 1, d.cell_crop[2] - 1, d.cell_crop[3]],   # менша
    lambda lib, d: [d.cell_crop[0] - 3, d.cell_crop[1] + 2, d.cell_crop[2] + 5, d.cell_crop[3] + 1],  # змішано
])
def test_auto_points_stay_on_same_stroke_pixel(lib, box_of):
    d = lib.disk[PT]
    assert d.entry is not None and d.exit is not None
    box = box_of(lib, d)
    r = lib.cut_rec(PT, {PT: {"crop": box}})
    dx, dy = d.cell_crop[0] - box[0], d.cell_crop[1] - box[1]
    for f in ("entry", "exit", "entry_top"):
        a, b = getattr(d, f), getattr(r, f)
        if a is None:
            assert b is None
            continue
        assert (b.x, b.y) == pytest.approx((a.x + dx, a.y + dy))
        assert (b.kind, b.dir, b.width, b.density, b.manual) == (a.kind, a.dir, a.width, a.density, a.manual)
        # той самий піксель клітинки: x + x0 не змінюється
        assert b.x + box[0] == pytest.approx(a.x + d.cell_crop[0]) and b.y + box[1] == pytest.approx(a.y + d.cell_crop[1])
        A0, A1 = lib.alpha(d), lib.alpha(r)
        yi, xi = int(round(a.y)), int(round(a.x))
        if 0 <= yi < d.h_px and 0 <= xi < d.w_px and 0 <= yi + dy < r.h_px and 0 <= xi + dx < r.w_px:
            assert abs(A1[yi + dy, xi + dx] - A0[yi, xi]) <= Q


def test_effective_points_shift_through_all_layers(lib):
    """Через effective (з правками baseline/scale символу) точки так само зсунуті."""
    box = empty_grow(lib, PT)
    dx, dy = lib.disk[PT].cell_crop[0] - box[0], lib.disk[PT].cell_crop[1] - box[1]
    ov0 = {lib.disk[PT].key: {"baseline": 0.02, "scale": 1.1}}
    ov1 = {**ov0, PT: {"crop": box}}
    e0, e1 = lib.effective(PT, ov0), lib.effective(PT, ov1)
    assert (e1.exit.x, e1.exit.y) == pytest.approx((e0.exit.x + dx, e0.exit.y + dy))
    assert (e1.entry.x, e1.entry.y) == pytest.approx((e0.entry.x + dx, e0.entry.y + dy))
    # висота точки над базовою лінією в кроках — та сама (тип виходу «знизу/зверху» не змінюється)
    h = lambda e, p: (e.baseline_px - p.y) / e.step_px
    assert h(e1, e1.exit) == pytest.approx(h(e0, e0.exit)) and e1.exit.kind == e0.exit.kind


def test_anchors_json_stays_in_disk_coordinates(lib, monkeypatch, tmp_path):
    """anchors.json рахується на гліфах з диска: рамка не змінює збережені точки (інакше зсув був би подвійним)."""
    monkeypatch.setattr(JA, "_path", lambda _lib: str(tmp_path / "anchors.json"))   # справжній кеш не чіпаємо
    box = empty_grow(lib, PT)
    before = JA.build(lib, {})["glyphs"][PT]
    lib.apply(with_ov(lib, PT, crop=box))
    after = JA.build(lib, {})["glyphs"][PT]
    for f in ("entry", "exit", "entry_top"):
        assert after[f] == before[f]


def test_roof_points_shift_too(lib):
    """⑥ Точки даху кореня (провайдер авто-точок) зсуваються так само."""
    gid = next(g for g, r in lib.disk.items() if r.key == "√" and r.exit is not None)
    d = lib.disk[gid]
    box = [max(0, d.cell_crop[0] - 2), max(0, d.cell_crop[1] - 3), d.cell_crop[2], d.cell_crop[3]]
    r = lib.cut_rec(gid, {gid: {"crop": box}})
    dx, dy = d.cell_crop[0] - box[0], d.cell_crop[1] - box[1]
    assert (r.exit.x, r.exit.y) == pytest.approx((d.exit.x + dx, d.exit.y + dy))


# ------------------------------------------------- рендер: з'єднання там само ----

def _render(S, gids, text):
    from hw.joins.joiner import Joiner
    from hw.pipeline import lines_image
    forced = {}
    for g in gids:
        r = S.lib.effective(g)
        forced.setdefault(r.key, []).append(r)
    jc = dict(S.cfg["joins"])
    jc["lift_chance"] = 0.0
    jc["letters"] = {k: {f: v for f, v in rule.items() if f != "lift"} for k, rule in jc["letters"].items()}
    return lines_image(S, [text], picker=ForcedPicker(S.lib, forced, random.Random(1)),
                       joiner=Joiner(jc, random.Random(1)), seed_key="cut-test", width=900, step=105, crop=False,
                       bank=False)


def _blur_ink(img):
    import cv2
    return cv2.GaussianBlur((255 - img.mean(2)).astype(np.float32), (0, 0), 2.0)


def test_render_identical_when_crop_only_adds_paper(S, lib, monkeypatch):
    """Рамка, ширша лише на порожній папір (у «в», «е», «м» посеред рядка): сторінка та сама — гліфи, відступи
    й з'єднання (автоматичні точки зсунуті рівно на зсув рамки). Контроль: якщо точки НЕ зсувати, з'єднання
    з'їжджають — тест це бачить (тобто він справді перевіряє точки, а не лише гліфи).
    Перша літера рядка («а») без рамки: початок рядка ставиться за рамкою гліфа, не за чорнилом (див. звіт)."""
    import hw.glyphs.cutout as CU
    lib.apply({})                                                    # лише автоматичні точки
    cut = [PT] + [lib.variants(k)[0].id for k in "ем"]
    gids = [lib.variants("а")[0].id] + cut
    text = "ава ам вам вем"
    before = _blur_ink(_render(S, gids, text))
    ov = {g: {"crop": empty_grow(lib, g)} for g in cut}
    lib.apply(ov)
    after = _blur_ink(_render(S, gids, text))
    assert np.abs(before - after).max() < 3, "сторінка змінилась від рамки, що додала лише папір"
    monkeypatch.setattr(CU, "shift_anchor", lambda a, dx, dy: a)    # контроль: точки не зсуваються
    lib.apply({})
    lib.apply(ov)
    broken = _blur_ink(_render(S, gids, text))
    assert np.abs(before - broken).max() > 30, "тест не помічає зсуву точок з'єднань"


def test_render_joins_follow_manual_points_after_crop(S, ed):
    """Ручні точки + нова рамка, збережені редактором: сторінка та сама, що з ручними точками без рамки."""
    gids = [PT] + [S.lib.variants(k)[0].id for k in "ам"]
    d = S.lib.disk[PT]
    ed.save({PT: {"exit": {"x": round(d.exit.x - 1.5, 1), "y": round(d.exit.y, 1)},
                  "entry": [round(d.entry.x + 1, 1), round(d.entry.y - 1, 1)]}})
    text = "ава мам ава"
    before = _blur_ink(_render(S, gids, text))
    ed.save({PT: {"crop": empty_grow(S.lib, PT)}})
    after = _blur_ink(_render(S, gids, text))
    assert np.abs(before - after).max() < 3
    lay = ed.store.load()[PT]
    ed.store.save({PT: {**lay, "exit": {"x": round(d.exit.x - 1.5, 1), "y": round(d.exit.y, 1)}}})   # «забули» зсунути
    ed.lib.apply(ed.store.load())
    broken = _blur_ink(_render(S, gids, text))
    assert np.abs(before - broken).max() > 30, "тест не помічає незсунутої ручної точки"


# ------------------------------------------------------------- редактор ----

def test_editor_shifts_manual_points_on_crop_save(ed):
    d = ed.lib.disk[PT]
    ed.save({PT: {"exit": {"x": 30.0, "y": 20.0, "dir": [0.9, -0.436]}, "entry": [5.0, 18.0], "entry_top": "none"}})
    box = [d.cell_crop[0] - 4, d.cell_crop[1] - 7, d.cell_crop[2] + 2, d.cell_crop[3] + 1]
    ed.save({PT: {"crop": box}})
    lay = ed.store.load()[PT]
    assert lay["exit"] == {"x": 34.0, "y": 27.0, "dir": [0.9, -0.436]}
    assert lay["entry"] == [9.0, 25.0]
    assert lay["entry_top"] == "none"
    e = ed.lib.effective(PT)
    assert (e.exit.x, e.exit.y, e.entry.x, e.entry.y) == (34.0, 27.0, 9.0, 25.0)
    assert e.entry_top is None and e.exit.dir == (0.9, -0.436)


def test_editor_crop_round_trip_returns_points_exactly(ed):
    d = ed.lib.disk[PT]
    pts = {"exit": [31.3, 19.7], "entry": {"x": 4.2, "y": 17.9}}
    ed.save({PT: dict(pts)})
    x0, y0, x1, y1 = d.cell_crop
    for box in ([x0 - 5, y0 - 3, x1 + 1, y1 + 2], [x0 - 1, y0 - 9, x1 + 4, y1], [x0 + 1, y0 + 1, x1, y1]):
        ed.save({PT: {"crop": box}})
        lay = ed.store.load()[PT]
        dx, dy = x0 - box[0], y0 - box[1]
        assert lay["exit"] == [round(31.3 + dx, 1), round(19.7 + dy, 1)]
        assert lay["entry"] == {"x": round(4.2 + dx, 1), "y": round(17.9 + dy, 1)}
    ed.save({PT: {"crop": None}})                                   # назад до авто-рамки
    lay = ed.store.load()[PT]
    assert lay["exit"] == pts["exit"] and lay["entry"] == pts["entry"] and "crop" not in lay


def test_editor_gain_and_boosts_do_not_move_points(ed):
    ed.save({PT: {"exit": [30.0, 20.0]}})
    ed.save({PT: {"gain": 1.5, "boosts": [[1, 1, 20, 20, 2.0]]}})
    assert ed.store.load()[PT]["exit"] == [30.0, 20.0]


def test_editor_reset_crop_via_reset_keeps_shift_consistent(ed):
    d = ed.lib.disk[PT]
    ed.save({PT: {"exit": [30.0, 20.0]}})
    ed.save({PT: {"crop": [d.cell_crop[0] - 3, d.cell_crop[1] - 2, d.cell_crop[2], d.cell_crop[3]]}})
    ed.reset([PT], ["crop", "gain", "boosts"])
    assert ed.store.load()[PT] == {"exit": [30.0, 20.0]}
    ed.reset([PT])                                                  # усе разом (точки прибираються) — без помилки
    assert PT not in ed.store.load()


def test_editor_rejects_points_and_crop_together(ed):
    d = ed.lib.disk[PT]
    ed.save({PT: {"exit": [30.0, 20.0]}})
    before = open(ed.store.path, encoding="utf-8").read()
    box = [d.cell_crop[0] - 3, d.cell_crop[1] - 2, d.cell_crop[2], d.cell_crop[3]]
    with pytest.raises(ConfigError, match="разом"):
        ed.save({PT: {"crop": box, "exit": [31.0, 20.0]}})
    with pytest.raises(ConfigError):
        ed.preview({PT: {"crop": box, "entry": [3.0, 3.0]}}, [PT])
    assert open(ed.store.path, encoding="utf-8").read() == before
    ed.save({PT: {"crop": box, "entry": None}})                       # прибрати точку разом з рамкою — можна
    assert ed.store.load()[PT]["exit"] == [33.0, 22.0]


def test_editor_rejects_crop_that_cuts_off_manual_point(ed):
    d = ed.lib.disk[PT]
    ed.save({PT: {"exit": [d.w_px - 1.0, 20.0]}})
    before = open(ed.store.path, encoding="utf-8").read()
    x0, y0, x1, y1 = d.cell_crop
    with pytest.raises(ConfigError, match="поза новою рамкою"):
        ed.save({PT: {"crop": [x0, y0, x1 - 8, y1]}})                # точка біля правого краю, рамку звузили справа
    with pytest.raises(ConfigError, match="поза новою рамкою"):
        ed.save({PT: {"crop": [x0 + 4, y0, x1 - 6, y1]}})            # зсув зліва + звуження справа
    assert open(ed.store.path, encoding="utf-8").read() == before


def test_editor_preview_uses_shifted_points(ed):
    d = ed.lib.disk[PT]
    ed.save({PT: {"exit": [30.0, 20.0]}})
    box = [d.cell_crop[0] - 4, d.cell_crop[1] - 2, d.cell_crop[2], d.cell_crop[3]]
    assert ed.clean({PT: {"crop": box}})[PT]["exit"] == [34.0, 22.0]
    ed.preview({PT: {"crop": box}}, [PT])
    assert ed.store.load()[PT] == {"exit": [30.0, 20.0]}             # прев'ю нічого не записало
    assert ed.lib.effective(PT).exit.x == 30.0                       # і бібліотека повернулась до збереженого


def test_editor_field_validation(ed):
    d = ed.lib.disk[DOT]
    for bad in ({d.key: {"crop": [1, 1, 20, 20]}},                   # лише для варіанта
                {DOT: {"crop": [-1, 0, 20, 20]}},
                {DOT: {"crop": [0, 0, d.cell_w + 5, 20]}},
                {DOT: {"crop": [5, 5, 6, 30]}},                      # менше 2 px
                {DOT: {"gain": 50}},
                {DOT: {"boosts": [[1, 1, 20, 20, 99]]}},
                {DOT: {"boosts": [[1, 1, 20]]}}):
        with pytest.raises(ConfigError):
            ed.save(bad)
    ed.save({DOT: {"boosts": [[1, 1, 20, 20, 2]]}})
    ed.save({DOT: {"boosts": []}})                                   # порожній список — поле прибрано
    assert DOT not in ed.store.load()


def test_editor_dot_glyph_end_to_end(ed):
    """«і» v2: рамка з крапкою + підсилення крапки → у гліфі є крапка над тілом."""
    d = ed.lib.disk[DOT]
    x0, y0, x1, y1 = d.cell_crop
    dot = [x0 + 15, y0 - 16, x1 + 8, y0 - 4]
    ed.save({DOT: {"crop": [x0, y0 - 18, x1 + 10, y1], "boosts": [dot + [4.0]]}})
    r = ed.lib.effective(DOT)
    a = ed.lib.alpha(r)
    assert (a[:16] > 0.3).sum() >= 4                                  # крапка — у верхніх 16 px нової рамки
    assert r.baseline_px == pytest.approx(d.baseline_px + 18)
    card = ed.card(DOT)
    assert card["crop"]["crop"] == [x0, y0 - 18, x1 + 10, y1] and card["crop"]["auto"] == list(d.cell_crop)
    assert (card["w"], card["h"]) == (r.w_px, r.h_px)
    assert ed.preview({}, [DOT]).ndim == 3


def test_ink_profile_includes_boosted_dot(S, ed):
    d = ed.lib.disk[DOT]
    x0, y0, x1, y1 = d.cell_crop
    p0 = S.spacer.profiles.get(ed.lib.effective(DOT))
    ed.save({DOT: {"crop": [x0, y0 - 18, x1 + 10, y1], "boosts": [[x0 + 15, y0 - 16, x1 + 8, y0 - 4, 4.0]]}})
    p1 = S.spacer.profiles.get(ed.lib.effective(DOT))
    top = lambda p: p.y0 + p.bin * len(p.left)
    assert top(p1) > top(p0) + 0.05                                   # крапка вище тіла — профіль вищий


def test_server_cell_images(ed):
    import json
    from PIL import Image
    import io
    srv = make_server(ed, 0)
    import threading
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        d = ed.lib.disk[DOT]
        for q in ("view=scan", "view=ink&gain=2&boosts=" + urllib.request.quote(json.dumps([[1, 1, 20, 20, 3]]))):
            im = Image.open(io.BytesIO(urllib.request.urlopen(f"{base}/api/cell/{DOT}.png?{q}").read()))
            assert im.size == (d.cell_w, d.cell_h)
        c = json.loads(urllib.request.urlopen(f"{base}/api/glyph/{DOT}").read())
        assert c["crop"]["available"] and c["crop"]["auto"] == list(d.cell_crop)
        cfg = json.loads(urllib.request.urlopen(f"{base}/api/config").read())
        assert cfg["gain_range"] and cfg["boost_range"]
        assert urllib.request.urlopen(f"{base}/crop.js").status == 200
    finally:
        srv.shutdown()
        srv.server_close()

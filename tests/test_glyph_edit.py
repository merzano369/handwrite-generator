"""Тести ⑤ редактора гліфів (на тимчасовій копії overrides.yaml — справжній файл не змінюється).

Покривають: сховище (атомарність, довідка, резервні копії), групи полів (точки, відступи, метрики),
масові зміни й рівні правок, прев'ю без запису, «нічого не зламалось», API сервера.
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import urllib.request

import numpy as np
import pytest
import yaml

from hw.core.config import ConfigError, abspath
from hw.glyph_edit.editor import GlyphEditor, load_cfg
from hw.glyph_edit.store import OverridesStore
from hw.glyphs.library import load_overrides
from hw.markup.inline import Piece
from hw.pipeline import Setup

PT = "u0432_v2"          # мала «в» — має точки з'єднань


@pytest.fixture(scope="module")
def setup():
    return Setup(42)


@pytest.fixture()
def ed(setup, tmp_path):
    real = os.path.join(abspath(setup.cfg["glyphs"]["root"]), "overrides.yaml")
    head = OverridesStore(real).header()                    # лише довідка, без ваших правок
    tmp = tmp_path / "overrides.yaml"
    tmp.write_text(head + '"ж":\n  density_gamma: 2.4\n  note: "чуже поле"\n', encoding="utf-8")
    store = OverridesStore(str(tmp), str(tmp_path / "backups"), keep=3)
    E = GlyphEditor(setup, load_cfg(), store)
    yield E
    E.store = OverridesStore(real)
    setup.lib.apply(E.store.load())                         # бібліотека Setup — знову за справжнім файлом


def one(E, key, v=0):
    return E.keys[key][v]


# ---------------------------------------------------------------- сховище ----

def test_store_keeps_header_and_foreign_fields_and_backs_up(ed):
    head = ed.store.header()
    assert "Ручні правки" in head
    ed.save({one(ed, "1"): {"bearing_l": 0.02}})
    ed.save({one(ed, "2"): {"bearing_r": -0.01}})
    text = open(ed.store.path, encoding="utf-8").read()
    assert text.startswith(head.rstrip("\n"))
    data = yaml.safe_load(text)
    assert data["ж"] == {"density_gamma": 2.4, "note": "чуже поле"}
    assert data[one(ed, "1")] == {"bearing_l": 0.02}
    backups = os.listdir(ed.store.backups_dir)
    assert len(backups) == 2 and all(f.startswith("overrides_") for f in backups)


def test_invalid_batch_changes_nothing(ed):
    before = open(ed.store.path, encoding="utf-8").read()
    for bad in ({one(ed, "1"): {"bearing_l": 0.02}, one(ed, "2"): {"bearing_r": 9}},   # одна погана — весь пакет
                {one(ed, "1"): {"wrong": 1}},
                {"1": {"exit": [3, 3]}},                                           # точки — лише для варіанта
                {"нема_такого": {"bearing_l": 0.1}},
                {one(ed, "1"): {"scale": 5}},
                {PT: {"exit": [999, 1]}}):
        with pytest.raises(ConfigError):
            ed.save(bad)
    assert open(ed.store.path, encoding="utf-8").read() == before


# ------------------------------------------------------------- рівні правок ----

def test_layers_variant_overrides_key_for_bearings(ed):
    g1, g2 = one(ed, "1", 0), one(ed, "1", 1)
    ed.save({"1": {"bearing_l": 0.03}, g2: {"bearing_l": -0.01}})
    lib = ed.lib
    assert lib.effective(g1).bearing_l == 0.03          # символ — для всіх варіантів
    assert lib.effective(g2).bearing_l == -0.01         # варіант перекриває
    ed.reset([g2], ["bearing_l"])
    assert lib.effective(g2).bearing_l == 0.03


def test_baseline_layers_add_and_scale(ed):
    g = one(ed, "2")
    b = ed.lib.base[g]
    ed.save({"2": {"baseline": 0.02}, g: {"baseline": 0.01, "scale": 1.1}})
    r = ed.lib.effective(g)
    assert r.baseline_px == pytest.approx(b.baseline_px + 0.03 * b.step_px)
    assert r.step_px == pytest.approx(b.step_px / 1.1)


def test_exclude_and_unexclude(ed):
    g = one(ed, "3")
    ed.save({g: {"exclude": True}})
    assert g not in [r.id for r in ed.lib.variants("3")]
    assert ed.card(g)["metrics"]["excluded"]
    ed.save({g: {"exclude": None}})
    assert g in [r.id for r in ed.lib.variants("3")]


def test_points_still_work(ed):
    auto = ed.card(PT)["joins"]["auto"]["exit"]
    ed.save({PT: {"exit": {"x": 30, "y": 40, "dir": [1, -1]}, "joinable_in": False}})
    r = ed.lib.effective(PT)
    assert (r.exit.x, r.exit.y, r.exit.manual) == (30.0, 40.0, True) and not r.join_in
    ed.reset([PT])
    c = ed.card(PT)
    assert c["joins"]["effective"]["exit"]["x"] == auto["x"] and c["layers"]["variant"] == {}


# ------------------------------------------------------- відступи в тексті ----

def _gap_box(ed, setup, gl, gr):
    """Рамковий проміжок між двома гліфами, який дає справжній Spacer (без варіації)."""
    from hw.spacing.spacer import Spacer
    cfg = dict(setup.cfg["spacing"])
    cfg["jitter"] = {k: dict(v, pct=0.0, abs=0.0, long_chance=0.0) if k == "cursive" else dict(v, pct=0.0, abs=0.0)
                     for k, v in cfg["jitter"].items()}
    sp = Spacer(cfg, random.Random(0), profiles=setup.spacer.profiles)
    L, R = ed.lib.effective(gl), ed.lib.effective(gr)
    return sp.gap(Piece(L.key, math=True), L, "DIGIT", Piece(R.key, math=True), R, "DIGIT").box


@pytest.mark.parametrize("d", [0.05, -0.03])
def test_bearing_changes_gap_exactly(ed, setup, d):
    a, b = one(ed, "1"), one(ed, "2")
    g0 = _gap_box(ed, setup, a, b)
    ed.save({a: {"bearing_r": d}})
    g1 = _gap_box(ed, setup, a, b)
    ed.save({a: {"bearing_r": None}, b: {"bearing_l": d}})
    g2 = _gap_box(ed, setup, a, b)
    assert g1 - g0 == pytest.approx(d, abs=1e-6)
    assert g2 - g0 == pytest.approx(d, abs=1e-6)


def test_no_edits_no_change(ed, setup):
    """Без правок розстановка тексту така сама, як до редактора (бібліотека з порожнім шаром правок)."""
    from hw.background.geom import FlatGeom
    from hw.core.rng import Rng
    from hw.glyphs.library import VariantPicker
    from hw.layout.simple import DEFAULTS as LD, Layout
    from hw.spacing.spacer import Spacer

    def layout():
        rng = Rng(4)
        g = FlatGeom(W=3000, H=900, step=120, top=150, n=6, x0=40, x1=2960)
        L = Layout(VariantPicker(ed.lib, rng.stream("variants")), Spacer(setup.cfg["spacing"], rng.stream("spacing"),
                   profiles=setup.spacer.profiles), dict(LD, header_title="", header_margin=""),
                   {"odd": g, "even": g}, [], None)
        L.add_task(["Знайти: $M(X)=1,06$ кг, ймовірність"], first=True)
        return [(p.box.rec.id, round(p.x, 6)) for p in L.pages[0].placed if p.box.rec]
    ed.lib.apply({})
    a = layout()
    ed.save({one(ed, "1"): {"bearing_l": 0.1}})
    ed.save({one(ed, "1"): {"bearing_l": None}})
    ed.lib.apply({k: v for k, v in ed.store.load().items() if k == "ж"})   # лише чуже поле (не впливає на розстановку)
    assert layout() == a


# ------------------------------------------------------------------ прев'ю ----

def test_preview_uses_unsaved_and_writes_nothing(ed):
    before = open(ed.store.path, encoding="utf-8").read()
    g = one(ed, "1")
    a = ed.preview({}, [g])
    b = ed.preview({g: {"bearing_l": 0.2}}, [g])
    assert a.shape[0] == b.shape[0] and (a.shape != b.shape or not np.array_equal(a, b))
    assert open(ed.store.path, encoding="utf-8").read() == before
    assert ed.lib.effective(g).bearing_l == 0.0                # бібліотека повернулась до збереженого стану


def test_preview_multi_and_joins(ed):
    img = ed.preview({}, [PT, one(ed, "1"), one(ed, "=")], "ймовірність $x=1$")
    assert img.ndim == 3 and img.shape[0] > 200


# --------------------------------------------------------------------- API ----

def test_server_api(ed):
    from hw.glyph_edit.server import make_server
    srv = make_server(ed, 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(p):
        return urllib.request.urlopen(base + p)

    def post(p, body):
        return urllib.request.urlopen(urllib.request.Request(base + p, json.dumps(body).encode(), {"Content-Type": "application/json"}))
    try:
        cfg = json.load(get("/api/config"))
        assert cfg["default_scope"] == "variant" and cfg["steps"]["bearing"][0] > 0
        lst = json.load(get("/api/glyphs"))
        assert len(lst) == len(ed.lib.base) and {"id", "cls", "manual", "excluded"} <= set(lst[0])
        g = one(ed, "1")
        c = json.load(get(f"/api/glyph/{g}"))
        assert c["bearings"]["contour"] and "metrics" in c and "joins" in c
        assert get(f"/api/img/{g}.png?axis=0").read()[:4] == b"\x89PNG"
        assert post("/api/preview", {"changes": {g: {"bearing_l": 0.1}}, "gids": [g], "text": "$1+1$"}).read()[:4] == b"\x89PNG"
        assert json.load(post("/api/save", {"changes": {g: {"bearing_l": 0.04}, "1": {"baseline": 0.01}}}))["saved"] == 2
        assert load_overrides(ed.store.path)[g] == {"bearing_l": 0.04}
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/save", {"changes": {g: {"bearing_l": 5}}})
        assert e.value.code == 400
        json.load(post("/api/reset", {"targets": [g, "1"]}))
        assert g not in load_overrides(ed.store.path) and "1" not in load_overrides(ed.store.path)
        for f in ("/", "/app.js", "/metrics.js", "/points.js", "/style.css"):
            assert get(f).status == 200
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------- верхня межа ----

def _median_auto_top(ed, keys):
    vals = [ed.lib.auto_top(ed.lib.base[g]) for k in keys for g in ed.keys.get(k, [])]
    vals = [v for v in vals if v is not None]
    assert vals, keys
    return float(np.median(vals))


def test_top_auto_follows_ink(ed):
    """Авто-верхня межа — верх чорнила: малі без виносних нижчі за літери з виносними й великі; у межах кроку."""
    low = _median_auto_top(ed, "аеиномпс")
    asc = _median_auto_top(ed, "бвй")
    caps = _median_auto_top(ed, "АВЕКМНОПРСТ")
    assert 0.3 < low < 0.6                                   # STYLE.md: x-висота ≈ 0,45 кроку
    assert asc > low + 0.15 and caps > low + 0.2
    for g in ed.keys["о"]:                                   # верх чорнила — справді верхній рядок з чорнилом
        r = ed.lib.base[g]
        a = ed.lib.alpha(r)
        y = ed.lib.ink_top_px(r)
        assert (a[int(y)] >= ed.lib.ink_threshold).any() and not (a[: int(y)] >= ed.lib.ink_threshold).any()


def test_top_auto_moves_with_baseline_and_scale_manual_does_not(ed):
    g = one(ed, "н")
    t0 = ed.lib.auto_top(ed.lib.base[g])
    ed.save({g: {"baseline": 0.05}})
    assert ed.lib.top(ed.lib.effective(g)) == pytest.approx(t0 + 0.05, abs=1e-6)
    ed.save({g: {"baseline": None, "scale": 1.2}})
    assert ed.lib.top(ed.lib.effective(g)) == pytest.approx(t0 * 1.2, abs=1e-6)
    ed.save({g: {"top": 0.5}})
    for change in ({"scale": None}, {"baseline": -0.04}):
        ed.save({g: change})
        r = ed.lib.effective(g)
        assert r.top == 0.5 and ed.lib.top(r) == 0.5          # ручне значення — у кроках над базовою лінією
    c = ed.card(g)["top"]
    assert c["manual"] == 0.5 and c["value"] == 0.5 and c["auto"] == pytest.approx(t0 - 0.04, abs=1e-4)


def test_top_layers_reset_and_limits(ed):
    g1, g2 = one(ed, "а", 0), one(ed, "а", 1)
    before = open(ed.store.path, encoding="utf-8").read()
    for bad in ({g1: {"top": 9}}, {g1: {"top": 0}}, {"а": {"top": "x"}}, {g1: {"top": 0.5}, g2: {"top": -1}}):
        with pytest.raises(ConfigError):
            ed.save(bad)
    assert open(ed.store.path, encoding="utf-8").read() == before
    ed.save({"а": {"top": 0.46}, g2: {"top": 0.5}})
    assert ed.lib.effective(g1).top == 0.46                 # символ — для всіх варіантів
    assert ed.lib.effective(g2).top == 0.5                  # варіант перекриває символ
    assert load_overrides(ed.store.path)["а"] == {"top": 0.46}
    assert "top" in [x for x in ed.list() if x["id"] == g1][0]["manual_key"]
    ed.reset([g2], ["top"])
    assert ed.lib.effective(g2).top == 0.46
    ed.reset(["а"], ["top"])
    r = ed.lib.effective(g1)
    assert r.top is None and ed.lib.top(r) == pytest.approx(ed.lib.auto_top(r))   # знову авто


def test_top_does_not_change_generation(ed, setup):
    """Верхня межа поки лише зберігається: прев'ю (справжні модулі розстановки) не змінюється."""
    gids = [one(ed, "н"), one(ed, "1")]
    a = ed.preview({}, gids, "ніхто $x=1$")
    b = ed.preview({one(ed, "н"): {"top": 0.9}, "1": {"top": 0.2}}, gids, "ніхто $x=1$")
    assert np.array_equal(a, b)


def test_server_top(ed):
    from hw.glyph_edit.server import make_server
    srv = make_server(ed, 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(p, body):
        return urllib.request.urlopen(urllib.request.Request(base + p, json.dumps(body).encode(), {"Content-Type": "application/json"}))
    try:
        cfg = json.load(urllib.request.urlopen(base + "/api/config"))
        assert cfg["top_range"] == load_cfg()["top_range"] and cfg["steps"]["top"][0] > 0
        g = one(ed, "Т")
        c = json.load(urllib.request.urlopen(f"{base}/api/glyph/{g}"))["top"]
        assert c["manual"] is None and c["value"] == c["auto"] and c["ink_top_px"] is not None
        assert json.load(post("/api/save", {"changes": {g: {"top": 0.95}}}))["saved"] == 1
        assert load_overrides(ed.store.path)[g] == {"top": 0.95}
        c = json.load(urllib.request.urlopen(f"{base}/api/glyph/{g}"))["top"]
        assert c["manual"] == 0.95 and c["value"] == 0.95
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/save", {"changes": {g: {"top": 7}}})
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_web_init_waits_for_all_scripts():
    """Старт редактора — після DOMContentLoaded: інакше вкладки параметрів («Дріб», paramtab.js) можуть мовчки
    не створитися, якщо відповіді сервера прийдуть раніше, ніж довантажиться paramtab.js (так зникала «Дріб»)."""
    import re
    web = os.path.join(os.path.dirname(abspath("hw/glyph_edit/editor.py")), "web")
    app = open(os.path.join(web, "app.js"), encoding="utf-8").read()
    html = open(os.path.join(web, "index.html"), encoding="utf-8").read()
    assert 'window.addEventListener("DOMContentLoaded", async () => {' in app
    assert "Ed.initParamTabs" in app and not re.search(r"^\(async \(\) => \{", app, re.M)
    scripts = re.findall(r'<script src="/([\w.]+)"', html)
    assert scripts[0] == "app.js" and "paramtab.js" in scripts and "crop.js" in scripts

"""⑤ Вкладка «Дріб» у редакторі гліфів: запис вкладених розділів конфігу, параметри-пари, вкладки параметрів,
прев'ю з незаписаними значеннями (риска, чисельник, знаменник), API сервера."""
from __future__ import annotations

import copy
import json
import os
import shutil
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import yaml

from hw.core import config as C
from hw.glyph_edit.params import ConfigParams
from hw.pipeline import Setup

TYPESET = os.path.join(C.CONFIG_DIR, "typeset.yaml")


def ink(img) -> float:
    return float((255 - img.astype(np.float64)).sum())


# ---------------------------------------------- запис вкладених розділів ----

def test_update_nested_section_changes_only_its_keys(tmp_path):
    shutil.copy(TYPESET, tmp_path / "typeset.yaml")
    before_text = open(tmp_path / "typeset.yaml", encoding="utf-8").read()
    before = before_text.splitlines()
    src = yaml.safe_load(before_text)
    C.update_section("typeset", "strokes.styles.frac", {"wave_amp": 0.011, "wave_len": [0.4, 0.9]}, str(tmp_path),
                     str(tmp_path / "bk"))
    after = open(tmp_path / "typeset.yaml", encoding="utf-8").read().splitlines()
    assert len(after) == len(before)
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert len(changed) == 2
    assert all(("#" in a) == ("#" in b) for a, b in changed)
    assert all(a.index("#") == b.index("#") for a, b in changed if "#" in a)   # коментарі на тих самих місцях
    d = yaml.safe_load(open(tmp_path / "typeset.yaml", encoding="utf-8"))
    assert d["strokes"]["styles"]["frac"]["wave_amp"] == 0.011
    assert d["strokes"]["styles"]["frac"]["wave_len"] == [0.4, 0.9]
    # сусідні стилі з тими самими ключами, решта розділу strokes і інші розділи — без змін
    others = [k for k in src["strokes"]["styles"] if k != "frac"]
    assert others                                                               # є сусідні стилі (box …)
    assert all(d["strokes"]["styles"][k] == src["strokes"]["styles"][k] for k in others)
    assert {k: v for k, v in d["strokes"].items() if k != "styles"} == \
        {k: v for k, v in src["strokes"].items() if k != "styles"}
    assert d["frac"] == src["frac"]
    assert len(os.listdir(tmp_path / "bk")) == 1


def test_update_nested_missing_key_and_section(tmp_path):
    (tmp_path / "x.yaml").write_text("a:\n  k: 1\n  s:\n    t:\n      q: 2   # к\n    u:\n      q: 3\nb:\n  q: 4\n",
                                     encoding="utf-8")
    C.update_section("x", "a.s.t", {"q": 5, "new": [1, 2]}, str(tmp_path))
    d = yaml.safe_load((tmp_path / "x.yaml").read_text(encoding="utf-8"))
    assert d == {"a": {"k": 1, "s": {"t": {"q": 5, "new": [1, 2]}, "u": {"q": 3}}}, "b": {"q": 4}}
    assert "# к" in (tmp_path / "x.yaml").read_text(encoding="utf-8")
    with pytest.raises(C.ConfigError):
        C.update_section("x", "a.s.nope", {"q": 1}, str(tmp_path))
    with pytest.raises(C.ConfigError):
        C.update_section("x", "a.k", {"q": 1}, str(tmp_path))      # k — число, не розділ


def test_update_nested_keeps_crlf(tmp_path):
    (tmp_path / "x.yaml").write_bytes(b"a:\r\n  s:\r\n    q: 2   # c\r\n  z: 1\r\n")
    C.update_section("x", "a.s", {"q": 7}, str(tmp_path))
    raw = (tmp_path / "x.yaml").read_bytes()
    assert raw == b"a:\r\n  s:\r\n    q: 7   # c\r\n  z: 1\r\n"


# ------------------------------------------------------- параметри-пари ----

def _cfg():
    return {"typeset": {"strokes": {"styles": {"frac": {"wave_len": [0.5, 1.2], "wave_amp": 0.006}}}}}


SPEC = {"id": "t", "title": "T", "config": "typeset", "section": "strokes.styles.frac", "tab": "frac",
        "keys": {"wave_len": {"label": "", "min": 0.1, "max": 3.0, "step": 0.05, "pair": True},
                 "wave_amp": {"label": "", "min": 0.0, "max": 0.03, "step": 0.001}}}


def test_pair_param_validation():
    p = ConfigParams(SPEC, _cfg())
    assert p.values == {"wave_len": [0.5, 1.2], "wave_amp": 0.006}
    assert p.clean({"wave_len": [0.3, "0.7"], "wave_amp": 0.01}) == {"wave_len": [0.3, 0.7], "wave_amp": 0.01}
    for bad in ([0.9, 0.3], [0.05, 1.0], 0.5, [0.3], [0.3, "x"]):
        with pytest.raises(C.ConfigError):
            p.clean({"wave_len": bad})
    with pytest.raises(C.ConfigError):
        p.clean({"wave_amp": [0.01, 0.02]})
    with pytest.raises(C.ConfigError):                                         # пара в описі, число в конфігу
        ConfigParams(dict(SPEC, keys={"wave_amp": dict(SPEC["keys"]["wave_len"])}), _cfg())
    with pytest.raises(C.ConfigError):
        ConfigParams(dict(SPEC, section="strokes.styles.nope"), _cfg())


def test_pair_temporarily_restores_same_object():
    cfg = _cfg()
    sec = cfg["typeset"]["strokes"]["styles"]["frac"]
    p = ConfigParams(SPEC, cfg)
    with p.temporarily({"wave_len": [1.0, 2.0]}):
        assert sec["wave_len"] == [1.0, 2.0]                     # модулі тримають посилання на цей самий dict
    assert sec == {"wave_len": [0.5, 1.2], "wave_amp": 0.006}
    assert p.applies_to("|@2") is False                          # група вкладки — не біля гліфів


# ------------------------------------------------------------- редактор ----

@pytest.fixture()
def ed(tmp_path):
    from hw.glyph_edit.editor import GlyphEditor, load_cfg
    from hw.glyph_edit.store import OverridesStore
    s = Setup(42)
    real = os.path.join(C.abspath(s.cfg["glyphs"]["root"]), "overrides.yaml")
    (tmp_path / "overrides.yaml").write_text(OverridesStore(real).header(), encoding="utf-8")
    shutil.copy(TYPESET, tmp_path / "typeset.yaml")
    return GlyphEditor(s, load_cfg(), OverridesStore(str(tmp_path / "overrides.yaml"), str(tmp_path / "bk"), 3),
                       config_dir=str(tmp_path))


def test_frac_tab_groups(ed):
    info = {t["id"]: t for t in ed.tab_info()}
    assert info["frac"]["title"] == "Дріб"
    assert info["frac"]["groups"] == ["frac_parts", "frac_bar", "frac_line"]
    assert any(r"\frac" in ln for ln in info["frac"]["preview"])
    keys = {pid: set(ed.params[pid].keys) for pid in info["frac"]["groups"]}
    assert {"num_scale", "den_scale"} <= keys["frac_parts"]
    assert {"bar_width", "tilt", "density"} <= keys["frac_bar"]
    assert {"wave_amp", "wave_len", "end_density", "flick_deg"} <= keys["frac_line"]
    assert ed.card(ed.keys["|@2"][0])["params"] == ["sqrt_roof"]          # дріб — на вкладці, не біля гліфа


def test_unknown_tab_is_error(ed):
    from hw.glyph_edit.editor import GlyphEditor
    with pytest.raises(C.ConfigError):
        ed.tab_preview("nope")
    cfg = copy.deepcopy(ed.cfg)
    cfg["param_tabs"] = []
    with pytest.raises(C.ConfigError):
        GlyphEditor(ed.S, cfg, ed.store, config_dir=ed.params["frac_bar"].config_dir)


def test_tab_preview_params_change_render_and_write_nothing(ed):
    d = ed.params["frac_bar"].config_dir
    file_before = open(os.path.join(d, "typeset.yaml"), encoding="utf-8").read()
    live_before = copy.deepcopy(ed.S.cfg["typeset"])
    a = ed.tab_preview("frac")
    assert np.array_equal(a, ed.tab_preview("frac"))                       # те саме — те саме (без випадковості)
    variants = {
        "bar": {"frac_bar": {"bar_width": 0.1}},
        "line": {"frac_line": {"wave_amp": 0.03, "wave_len": [0.2, 0.3]}},
        "parts": {"frac_parts": {"num_scale": 1.1, "den_scale": 1.1}},
    }
    for name, params in variants.items():
        b = ed.tab_preview("frac", params=params)
        assert b.shape != a.shape or not np.array_equal(a, b), name
    assert ed.S.cfg["typeset"] == live_before                               # живий конфіг повернувся
    assert open(os.path.join(d, "typeset.yaml"), encoding="utf-8").read() == file_before
    with pytest.raises(C.ConfigError):
        ed.tab_preview("frac", params={"frac_line": {"wave_len": [2.0, 1.0]}})


def test_bar_width_and_density_change_bar_ink(ed):
    text = r"$\frac{11}{11}$"
    thin = ed.preview({}, [], text, params={"frac_bar": {"bar_width": 0.02}})
    thick = ed.preview({}, [], text, params={"frac_bar": {"bar_width": 0.1}})
    pale = ed.preview({}, [], text, params={"frac_bar": {"density": 0.3}})
    full = ed.preview({}, [], text, params={"frac_bar": {"density": 1.2}})
    assert ink(thick) > ink(thin) * 1.05
    assert ink(full) > ink(pale)


def test_save_frac_params_nested_and_top(ed):
    d = ed.params["frac_line"].config_dir
    real_before = open(TYPESET, encoding="utf-8").read()
    saved = ed.save_params({"frac_line": {"wave_amp": 0.004, "flick_deg": [-3.0, 8.0]},
                            "frac_bar": {"bar_width": 0.05}, "frac_parts": {"num_scale": 0.9}})
    assert saved["frac_line"] == {"wave_amp": 0.004, "flick_deg": [-3.0, 8.0]}
    y = yaml.safe_load(open(os.path.join(d, "typeset.yaml"), encoding="utf-8"))
    assert y["strokes"]["styles"]["frac"]["wave_amp"] == 0.004
    assert y["strokes"]["styles"]["frac"]["flick_deg"] == [-3.0, 8.0]
    assert y["frac"]["bar_width"] == 0.05 and y["frac"]["num_scale"] == 0.9
    assert y["strokes"]["styles"]["box"] == yaml.safe_load(open(TYPESET, encoding="utf-8"))["strokes"]["styles"]["box"]
    live = ed.S.cfg["typeset"]
    assert live["strokes"]["styles"]["frac"]["wave_amp"] == 0.004 and live["frac"]["bar_width"] == 0.05
    assert open(TYPESET, encoding="utf-8").read() == real_before                 # справжній config/ не чіпали


def test_server_tabs_api(ed):
    from hw.glyph_edit.server import make_server
    srv = make_server(ed, 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    post = lambda p, body: urllib.request.urlopen(urllib.request.Request(base + p, json.dumps(body).encode(),
                                                                         {"Content-Type": "application/json"}))
    try:
        tabs = json.load(urllib.request.urlopen(base + "/api/tabs"))
        assert [t["id"] for t in tabs] == ["frac"]
        groups = {g["id"]: g for g in json.load(urllib.request.urlopen(base + "/api/params"))}
        wl = next(p for p in groups["frac_line"]["params"] if p["key"] == "wave_len")
        assert wl["pair"] is True and len(wl["value"]) == 2 and groups["frac_line"]["tab"] == "frac"
        img = post("/api/tab_preview", {"tab": "frac", "params": {"frac_bar": {"bar_width": 0.06}}, "text": "$a$"}).read()
        assert img[:4] == b"\x89PNG"
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/tab_preview", {"tab": "frac", "params": {"frac_bar": {"bar_width": 9}}})
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/tab_preview", {"tab": "nope"})
        assert e.value.code == 400
        for f in ("/paramtab.js", "/params.js", "/app.js", "/index.html"):
            assert urllib.request.urlopen(base + f).status == 200
    finally:
        srv.shutdown()
        srv.server_close()

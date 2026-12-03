"""⑧ Студія почерку: опис і запис налаштувань, майстер, команди, файли, сервер з усіма розділами.

Усе на справжніх конфігах і гліфах; файли пишуться лише в тимчасові каталоги (config/ автора не змінюється).
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

import pytest
import yaml

from hw.core import config as C
from hw.studio.config import DEFAULTS as SD, load_cfg
from hw.studio.files import FileAccess, FileSlot
from hw.studio.http import Request, StudioContext
from hw.studio.jobs import JobRunner
from hw.studio.schema import ConfigSchema, comment_map
from hw.studio.sections.wizard import Step, WizardSection
from hw.studio.server import Studio, make_server


@pytest.fixture()
def cfgdir(tmp_path):
    """Копія справжніх config/*.yaml у тимчасовому каталозі."""
    d = tmp_path / "config"
    d.mkdir()
    for f in os.listdir(C.CONFIG_DIR):
        if f.endswith(".yaml"):
            shutil.copy(os.path.join(C.CONFIG_DIR, f), d / f)
    return str(d)


def schema(cfgdir) -> ConfigSchema:
    return ConfigSchema(load_cfg(cfgdir)["sections"]["settings"], cfgdir)


def leaves(fields):
    for f in fields:
        if f["type"] == "group":
            yield from leaves(f["children"])
        else:
            yield f


# ------------------------------------------------------- опис налаштувань ----

def test_every_config_file_is_editable():
    """Кожен config/*.yaml має джерело типових значень у студії — «усі налаштування» справді всі."""
    files = {f[:-5] for f in os.listdir(C.CONFIG_DIR) if f.endswith(".yaml")}
    assert files <= set(SD["sections"]["settings"]["sources"]), files - set(SD["sections"]["settings"]["sources"])


def test_schema_covers_every_key_with_current_values(cfgdir):
    """Кожен ключ DEFAULTS кожного модуля є у формі (крім явно схованих), значення — як читає генератор."""
    sc = schema(cfgdir)
    for name in sc.names():
        d = sc.describe(name)
        cur = C.load(name, sc.defaults(name), cfgdir)

        def check(defaults, fields, path):
            by_key = {f["key"]: f for f in fields}
            for k, v in defaults.items():
                dotted = ".".join([name, *path, k])
                if dotted in sc.hidden:
                    assert k not in by_key
                    continue
                assert k in by_key, dotted
                f = by_key[k]
                if f["type"] == "group":
                    check(v, f["children"], path + [k])
                else:
                    node = cur
                    for p in path + [k]:
                        node = node[p]
                    assert f["value"] == node, dotted
                    assert f["changed"] == (node != v)
        check(sc.defaults(name), d["fields"], [])


def test_field_types(cfgdir):
    sc = schema(cfgdir)
    by = {".".join(f["path"]): f for f in leaves(sc.describe("glyph_render")["fields"])}
    assert by["density_gamma"]["type"] == "number"
    assert by["resolution.enabled"]["type"] == "bool"
    assert by["interpolation"]["type"] == "choice" and by["interpolation"]["choices"] == ["linear", "cubic", "lanczos"]
    lay = {".".join(f["path"]): f for f in leaves(sc.describe("layout")["fields"])}
    assert lay["blank_lines_between_tasks"]["type"] == "int"
    assert lay["header_title"]["type"] == "text"
    assert lay["collide.tail_touch_max"]["type"] == "yaml"            # null — лише текстом
    assert lay["pages.condition_prefixes"]["type"] == "yaml"
    assert lay["header_title"]["hint"].startswith("по центру першої лінії")
    sp = {".".join(f["path"]): f for f in leaves(sc.describe("spacing")["fields"])}
    assert sp["table"]["type"] == "yaml" and "LETTER|*" in yaml.safe_load(sp["table"]["text"])
    ink = {".".join(f["path"]): f for f in leaves(sc.describe("ink")["fields"])}
    assert ink["transmittance"]["type"] == "numlist"


def test_comment_map_paths_and_continuations():
    text = ("# шапка\n\na: 1   # перше\n  # продовження\nb:\n  c: \"x # не коментар\"  # справжній\n"
            "# над d\nd: [1, 2]\n")
    m = comment_map(text)
    assert m[("a",)]["hint"] == "перше продовження"
    assert m[("b", "c")]["hint"] == "справжній"
    assert m[("d",)]["note"] == "над d"


# ------------------------------------------------------- запис налаштувань ----

def test_save_keeps_comments_and_backs_up(cfgdir):
    sc = schema(cfgdir)
    path = os.path.join(cfgdir, "layout.yaml")
    before = open(path, encoding="utf-8").read().splitlines()
    sc.save("layout", [[["header_title"], "11 варіант"], [["collide", "min_gap"], 0.05],
                       [["wrap", "split", "frac"], False]])
    after = open(path, encoding="utf-8").read().splitlines()
    assert len(after) == len(before)
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert len(changed) == 3 and all("#" in b for _, b in changed)            # коментарі на місці
    cur = C.load("layout", sc.defaults("layout"), cfgdir)
    assert cur["header_title"] == "11 варіант" and cur["collide"]["min_gap"] == 0.05
    assert cur["wrap"]["split"]["frac"] is False
    assert os.listdir(os.path.join(cfgdir, "backups"))


def test_save_yaml_block_and_missing_section(cfgdir):
    """Таблиця (YAML-блок) записується цілою; ключ, якого немає у файлі, — дописується з розділом."""
    sc = schema(cfgdir)
    sc.save("spacing", [[["kerning"], "{'Г|а': -0.03}"], [["table"], "{'LETTER|*': 0.2, 'DIGIT|DIGIT': 0.1}"]])
    cur = C.load("spacing", sc.defaults("spacing"), cfgdir)
    assert cur["kerning"] == {"Г|а": -0.03}
    assert cur["table"] == {"LETTER|*": 0.2, "DIGIT|DIGIT": 0.1}
    text = open(os.path.join(cfgdir, "spacing.yaml"), encoding="utf-8").read()
    assert "# ④ Відступи" in text and "cursive_gap" in text                    # решта файлу — як була
    os.remove(os.path.join(cfgdir, "ink.yaml"))                               # немає файлу — лише типові
    sc.save("ink", [[["jpeg_quality"], 90]])
    assert C.load("ink", sc.defaults("ink"), cfgdir)["jpeg_quality"] == 90


@pytest.mark.parametrize("change", [
    [["layout", ["text_scale"], "багато"]],                  # не число
    [["layout", ["blank_lines_between_tasks"], 1.5]],        # не ціле
    [["layout", ["collide", "enabled"], "так"]],             # не так/ні
    [["glyph_render", ["interpolation"], "bicubic"]],        # не з варіантів
    [["layout", ["nope"], 1]],                               # невідомий ключ
    [["layout", ["collide"], 1]],                            # розділ, а не параметр
    [["spacing", ["context_scale", "text"], float("nan")]],
    [["ink", ["transmittance"], [0.1, 0.2]]],                # не та довжина
    [["spacing", ["table"], "{a: [1"]],                      # зламаний YAML
    [["layout", ["text_scale"], 1.1], ["layout", ["nope"], 1]],   # одна погана зміна — не пишеться нічого
])
def test_bad_values_are_rejected_without_writing(cfgdir, change):
    from hw.studio.sections.settings import SettingsSection
    ctx = StudioContext(os.path.dirname(cfgdir), cfgdir, 42, None)
    sec = SettingsSection("settings", load_cfg(cfgdir)["sections"]["settings"], ctx)
    snap = {f: open(os.path.join(cfgdir, f), encoding="utf-8").read() for f in os.listdir(cfgdir) if f.endswith(".yaml")}
    drafts = {}
    for name, path, value in change:
        drafts.setdefault(name, []).append([path, value])
    with pytest.raises(C.ConfigError):
        sec.save(drafts)
    assert snap == {f: open(os.path.join(cfgdir, f), encoding="utf-8").read() for f in snap}


def test_group_not_replaced_whole_and_null_fields(cfgdir):
    """Розділ (група) не перезаписується цілим блоком — лише його параметри; null-поле приймає число й null."""
    sc = schema(cfgdir)
    with pytest.raises(C.ConfigError):
        sc.clean("glyph_render", [[["thickness"], "{bad: 1}"]])
    assert sc.clean("layout", [[["collide", "x_height"], "0.4"]]) == [(["collide", "x_height"], 0.4)]
    assert sc.clean("layout", [[["collide", "x_height"], "null"]]) == [(["collide", "x_height"], None)]
    with pytest.raises(C.ConfigError):
        sc.clean("studio", [[["sections"], "{}"]])                            # схований параметр


def test_preview_uses_unsaved_values(cfgdir):
    """Прев'ю з незаписаним розміром почерку — інше, ніж з файлів; файли не змінюються."""
    from hw.studio.sections.settings import SettingsSection
    ctx = StudioContext(os.path.dirname(cfgdir), cfgdir, 42, None)
    sec = SettingsSection("settings", load_cfg(cfgdir)["sections"]["settings"], ctx)
    before = open(os.path.join(cfgdir, "layout.yaml"), encoding="utf-8").read()
    a = sec.preview({}, "Знайти: $x^2$")
    b = sec.preview({"layout": [[["text_scale"], 1.3]]}, "Знайти: $x^2$")
    assert a.shape != b.shape or (a != b).any()
    assert (b < 128).sum() > (a < 128).sum() * 1.2                            # більший почерк — більше чорнила
    assert open(os.path.join(cfgdir, "layout.yaml"), encoding="utf-8").read() == before


# --------------------------------------------------------------- майстер ----

def make_ctx(tmp_path):
    return StudioContext(str(tmp_path), str(tmp_path / "config"), 42, None)


def test_step_states(tmp_path):
    ctx = make_ctx(tmp_path)
    st = Step({"id": "cut", "title": "t", "done": ["out/*.json"], "after": ["in/*.jpg"]}, ctx)
    assert st.state()["status"] == "todo"
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "in" / "a.jpg").write_bytes(b"x")
    os.utime(tmp_path / "in" / "a.jpg", (time.time() - 100,) * 2)
    (tmp_path / "out" / "i.json").write_text("{}")
    assert st.state()["status"] == "done"
    os.utime(tmp_path / "in" / "a.jpg", (time.time() + 100,) * 2)           # нові скани новіші за результат
    s = st.state()
    assert s["status"] == "stale" and s["newer"] == ["in/a.jpg"]
    y = Step({"id": "g", "title": "t", "done": ["o.yaml"], "check": "yaml_nonempty"}, ctx)
    (tmp_path / "o.yaml").write_text("# лише коментар\n", encoding="utf-8")
    assert y.state()["status"] == "todo"
    (tmp_path / "o.yaml").write_text("a: {exclude: true}\n", encoding="utf-8")
    assert y.state()["status"] == "done"
    assert Step({"id": "i", "title": "t", "check": "info"}, ctx).state()["status"] == "info"
    with pytest.raises(C.ConfigError):
        Step({"id": "x", "title": "t"}, ctx)                                  # без done


def test_wizard_marks_first_todo_as_next(tmp_path):
    w = WizardSection("wizard", copy.deepcopy(SD["sections"]["wizard"]), make_ctx(tmp_path))
    steps = w.state()
    assert all(s["status"] in ("todo", "info") for s in steps)                # порожній проєкт
    assert [s["id"] for s in steps if s["next"]] == ["sheets"]
    (tmp_path / "inputs" / "glyph_sheets").mkdir(parents=True)
    (tmp_path / "inputs" / "glyph_sheets" / "p1.jpg").write_bytes(b"x")
    assert [s["id"] for s in w.state() if s["next"]] == ["cut"]
    r = json.loads(w.handle(Request("GET", "/state")).body)
    assert r["done"] == 1 and r["total"] == len([s for s in steps if s["status"] != "info"])


def test_wizard_jobs_and_sections_exist():
    """Кожен крок майстра веде в наявний розділ, а його команда — наявна команда розділу."""
    secs = SD["sections"]
    for st in secs["wizard"]["steps"]:
        assert st["section"] in secs and st["section"] in SD["enabled"], st["id"]
        if st.get("job"):
            sid, jid = st["job"].split(".")
            assert jid in {j["id"] for j in secs[sid]["jobs"]}, st["id"]


def test_job_commands_are_real_cli_commands():
    """Команди розділів — справжні команди `python -m hw` (argparse їх приймає)."""
    import argparse
    from hw import __main__ as M
    parsed = []
    orig = argparse.ArgumentParser.parse_args

    def fake(self, args=None, namespace=None):
        ns = orig(self, args, namespace)
        parsed.append(ns)
        raise SystemExit(0)
    for s in SD["sections"].values():
        for j in s.get("jobs") or []:
            argparse.ArgumentParser.parse_args = fake
            try:
                with pytest.raises(SystemExit):
                    M.main(j["args"])
            finally:
                argparse.ArgumentParser.parse_args = orig
            assert parsed[-1].cmd == j["args"][0], j


# --------------------------------------------------------------- команди ----

def test_job_runner_runs_logs_and_blocks_second(tmp_path):
    done = []
    jr = JobRunner(str(tmp_path), base=[sys.executable, "-c"], on_done=done.append)
    j = jr.start("a.b", "тест", ["import time; print('привіт'); time.sleep(0.6); print('кінець')"], ["glyphs"])
    with pytest.raises(C.ConfigError):
        jr.start("a.c", "друга", ["print(1)"])                                # не поверх першої
    jr.wait(j, 20)
    for _ in range(100):
        if done:
            break
        time.sleep(0.02)
    assert j.code == 0 and "привіт" in j.log and "кінець" in j.log and done == [j]
    bad = jr.wait(jr.start("a.d", "погана", ["raise SystemExit(3)"]), 20)
    assert bad.code == 3 and not bad.info()["ok"]
    assert jr.get("a.b") is j


def test_spacing_apply_writes_measured_table(cfgdir, tmp_path):
    from hw.spacing.fit import apply
    fit = tmp_path / "fit.yaml"
    fit.write_text(yaml.safe_dump({"default": 0.12, "word": 0.35, "left": {"DIGIT": 0.11}, "right": {"REL": 0.13},
                                   "pairs": {"DIGIT|DIGIT": 0.1}}), encoding="utf-8")
    old = C.load("spacing", {**__import__("hw.spacing.spacer", fromlist=["DEFAULTS"]).DEFAULTS}, cfgdir)["table"]
    apply(str(fit), cfgdir)
    from hw.spacing.spacer import DEFAULTS
    cur = C.load("spacing", DEFAULTS, cfgdir)
    assert cur["default"] == 0.12 and cur["word"] == 0.35
    assert cur["table"]["DIGIT|*"] == 0.11 and cur["table"]["*|REL"] == 0.13 and cur["table"]["DIGIT|DIGIT"] == 0.1
    assert cur["table"]["FUNC|*"] == old["FUNC|*"]                            # оцінки без вимірів лишаються
    assert "cursive_gap: 0.075" in open(os.path.join(cfgdir, "spacing.yaml"), encoding="utf-8").read()


# ----------------------------------------------------------------- файли ----

def test_file_slot_rejects_bad_names_and_types(tmp_path):
    ctx = make_ctx(tmp_path)
    s = FileSlot({"id": "s", "title": "Скани", "dir": "inputs/sheets", "types": ["jpg", "png"]}, ctx)
    assert s.save("p1.JPG", b"abc") == "inputs/sheets/p1.JPG"
    for bad in ["../x.jpg", "..\\x.jpg", "a/b.jpg", "x.exe", "", "..", "c:x.jpg", "x.jpg\x00.png"]:
        with pytest.raises(C.ConfigError):
            s.save(bad, b"1")
    assert [f["name"] for f in s.files()] == ["p1.JPG"]
    assert not (tmp_path / "x.jpg").exists() and not (tmp_path / "inputs" / "x.jpg").exists()
    with pytest.raises(C.ConfigError):
        s.write_text("a.jpg", "x")                                            # не текстове місце
    s.delete("p1.JPG")
    assert s.files() == []
    h = FileSlot({"id": "b", "title": "Фони", "dir": "bg", "types": ["jpg", "png"], "hide": ["*_zone.png"]}, ctx)
    (tmp_path / "bg").mkdir()
    (tmp_path / "bg" / "a_zone.png").write_bytes(b"1")
    h.save("a.JPG", b"1")
    assert [f["name"] for f in h.files()] == ["a.JPG"]                       # службова маска не видна
    for bad in ("a_zone.png", "A_ZONE.PNG"):
        with pytest.raises(C.ConfigError):
            h.delete(bad)                                                     # і не видаляється з студії
    assert (tmp_path / "bg" / "a_zone.png").exists()


def test_file_access_only_allowed(tmp_path):
    ctx = make_ctx(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "page_01.jpg").write_bytes(b"1")
    (tmp_path / "secret.txt").write_text("x")
    s = FileSlot({"id": "t", "title": "Т", "dir": "solutions", "types": ["txt"], "edit": True}, ctx)
    s.write_text("1.txt", "a\r\nb")
    acc = FileAccess(ctx, [s], ["out/*.jpg"])
    assert acc.allowed("out/page_01.jpg").endswith("page_01.jpg")
    assert acc.allowed("solutions/1.txt") and open(acc.allowed("solutions/1.txt")).read() == "a\nb"
    for bad in ["secret.txt", "../secret.txt", "out/../secret.txt", str(tmp_path / "secret.txt"), "out/none.jpg"]:
        with pytest.raises(C.ConfigError):
            acc.allowed(bad)


# ---------------------------------------------------------------- сервер ----

@pytest.fixture()
def studio(tmp_path, cfgdir):
    """Студія на тимчасовому корені: config — копія, гліфи — справжні (лише читання), overrides — копія."""
    root = tmp_path
    cfg = load_cfg(cfgdir)
    real_root = C.abspath(yaml.safe_load(open(os.path.join(cfgdir, "glyphs.yaml"), encoding="utf-8"))["root"])
    g = root / "glyphs"
    g.mkdir()
    shutil.copy(os.path.join(real_root, "overrides.yaml"), g / "overrides.yaml")
    for sub in ("scan", "derived", "photo"):
        if os.path.isdir(os.path.join(real_root, sub)):
            os.symlink(os.path.join(real_root, sub), g / sub, target_is_directory=True) if os.name != "nt" else \
                shutil.copytree(os.path.join(real_root, sub), g / sub)
    if os.path.exists(os.path.join(real_root, "exclude.txt")):
        shutil.copy(os.path.join(real_root, "exclude.txt"), g / "exclude.txt")
    C.update_section("glyphs", "", {"root": str(g).replace("\\", "/")}, cfgdir)
    return Studio(cfg, root=str(root), config_dir=cfgdir)


def http(base, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"} if body is not None else {})
    try:
        r = urllib.request.urlopen(req, timeout=120)
        return r.status, r.read(), r.headers.get("Content-Type")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type")


def test_server_all_sections(studio, tmp_path):
    srv = make_server(studio, 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    import threading
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, body, ct = http(base, "/")
        assert code == 200 and b"shell.js" in body and ct.startswith("text/html")
        for f in ("shell.js", "theme.css", "wizard.js", "workspace.js", "settings.js", "glyphs.js"):
            assert http(base, "/studio/" + f)[0] == 200, f
        assert http(base, "/studio/../server.py")[0] == 404
        secs = json.loads(http(base, "/studio/api/sections")[1])
        assert [s["id"] for s in secs] == SD["enabled"]
        for s in secs:                                                        # скрипт кожного розділу є
            assert http(base, "/studio/" + s["script"])[0] == 200
        # майстер
        st = json.loads(http(base, "/studio/api/wizard/state")[1])
        assert st["steps"][0]["id"] == "sheets"
        # гліфи: сторінка редактора й його API
        assert json.loads(http(base, "/studio/api/glyphs/status")[1])["ready"]
        code, body, _ = http(base, "/glyphs/")
        assert code == 200 and b"/app.js" in body
        assert http(base, "/app.js")[0] == 200
        assert len(json.loads(http(base, "/api/glyphs")[1])) > 100
        # налаштування: опис, перевірка, прев'ю, запис
        idx = json.loads(http(base, "/studio/api/settings/index")[1])
        assert {x["name"] for x in idx} == set(SD["sections"]["settings"]["sources"])
        d = json.loads(http(base, "/studio/api/settings/config?name=layout")[1])
        assert any(f["key"] == "header_title" for f in d["fields"])
        bad = json.loads(http(base, "/studio/api/settings/check", {"drafts": {"layout": [[["text_scale"], "x"]]}})[1])
        assert "layout" in bad["errors"]
        code, png, ct = http(base, "/studio/api/settings/preview", {"drafts": {"layout": [[["text_scale"], 1.2]]}, "text": "Знайти:"})
        assert code == 200 and ct == "image/png" and png[:4] == b"\x89PNG"
        code, body, _ = http(base, "/studio/api/settings/save", {"drafts": {"layout": [[["header_title"], "Тест"]]}})
        assert code == 200, body
        assert C.load("layout", studio.sections["settings"].schema.defaults("layout"),
                      studio.ctx.config_dir)["header_title"] == "Тест"
        assert http(base, "/studio/api/settings/save", {"drafts": {"layout": [[["nope"], 1]]}})[0] == 400
        # файли: завантаження, список, правка тексту, недозволене
        code, body, _ = http(base, "/studio/api/template/upload?slot=sheets&name=p1.jpg", raw=b"\xff\xd8x")
        assert code == 200 and (tmp_path / "inputs" / "glyph_sheets" / "p1.jpg").read_bytes() == b"\xff\xd8x"
        assert http(base, "/studio/api/template/upload?slot=sheets&name=..%2Fevil.jpg", raw=b"1")[0] == 400
        assert http(base, "/studio/api/template/upload?slot=sheets&name=evil.py", raw=b"1")[0] == 400
        ws = json.loads(http(base, "/studio/api/template/state")[1])
        assert ws["slots"][0]["files"][0]["name"] == "p1.jpg"
        assert [j["id"] for j in ws["jobs"]] == ["cut", "derive", "anchors"]
        assert http(base, "/studio/api/solutions/text", {"slot": "solutions", "name": "1.txt", "text": "Знайти: $x$"})[0] == 200
        t = json.loads(http(base, "/studio/api/solutions/text?slot=solutions&name=1.txt")[1])
        assert t["text"] == "Знайти: $x$"
        assert http(base, "/studio/api/solutions/file?path=solutions/1.txt")[1] == "Знайти: $x$".encode()
        assert http(base, "/studio/api/solutions/file?path=config/layout.yaml")[0] == 400
        assert http(base, "/studio/api/template/job", {"id": "rm"})[0] == 400        # лише описані команди
        # невідоме
        assert http(base, "/studio/api/nope/state")[0] == 404
        assert http(base, "/studio/guide")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_disabled_section_disappears(cfgdir, tmp_path):
    (open(os.path.join(cfgdir, "studio.yaml"), "w", encoding="utf-8")
     .write("enabled: [wizard, settings]\n"))
    s = Studio(load_cfg(cfgdir), root=str(tmp_path), config_dir=cfgdir)
    assert list(s.sections) == ["wizard", "settings"]
    assert s.route("GET", "/studio/api/template/state", {}).code == 404
    assert s.route("GET", "/api/glyphs", {}).code == 404                      # без розділу гліфів — немає й API
    with open(os.path.join(cfgdir, "studio.yaml"), "w", encoding="utf-8") as fh:
        fh.write("enabled: [wizard, nope]\n")
    with pytest.raises(C.ConfigError):
        load_cfg(cfgdir)


def test_glyphs_section_without_glyphs_explains(cfgdir, tmp_path):
    """Нова людина без гліфів: розділ не падає, а пояснює причину; після команди «glyphs» — пробує знову."""
    C.update_section("glyphs", "", {"root": str(tmp_path / "empty").replace("\\", "/")}, cfgdir)
    s = Studio(load_cfg(cfgdir), root=str(tmp_path), config_dir=cfgdir)
    r = json.loads(s.route("GET", "/studio/api/glyphs/status", {}).body)
    assert r["ready"] is False and r["error"]
    assert s.route("GET", "/api/glyphs", {}).code == 503


# ------------------------------------------------- запис конфігу (розширення) ----

def test_update_section_root_keys_and_continuation(tmp_path):
    (tmp_path / "x.yaml").write_text("# шапка\na: 1      # перше\n          # продовження\nb:\n  a: 5\n", encoding="utf-8")
    C.update_section("x", "", {"a": 2, "new": "т"}, str(tmp_path))
    text = (tmp_path / "x.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(text) == {"a": 2, "b": {"a": 5}, "new": "т"}           # вкладене b.a — не чіпається
    assert "# перше" in text and "# продовження" in text and text.startswith("# шапка")


def test_update_section_create_nested(tmp_path):
    (tmp_path / "x.yaml").write_text("a:\n  k: 1\nb: 2\n", encoding="utf-8")
    C.update_section("x", "a.s.t", {"q": 3}, str(tmp_path), create=True)
    assert yaml.safe_load((tmp_path / "x.yaml").read_text(encoding="utf-8")) == {"a": {"k": 1, "s": {"t": {"q": 3}}}, "b": 2}
    with pytest.raises(C.ConfigError):
        C.update_section("x", "b.c", {"q": 1}, str(tmp_path), create=True)  # b — число, не розділ
    C.update_section("x", "z.y", {"q": 1}, str(tmp_path), create=True)
    assert yaml.safe_load((tmp_path / "x.yaml").read_text(encoding="utf-8"))["z"] == {"y": {"q": 1}}


def test_update_section_block_values(tmp_path):
    (tmp_path / "x.yaml").write_text("t:\n  \"A|*\": 0.1   # n=5\n  \"B|*\": 0.2\nk: {}\nafter: 1  # лишається\n",
                                     encoding="utf-8")
    C.update_section("x", "", {"t": {"A|*": 0.3, "C|D": 0.4}, "k": {"Г|а": -0.03}}, str(tmp_path))
    text = (tmp_path / "x.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(text) == {"t": {"A|*": 0.3, "C|D": 0.4}, "k": {"Г|а": -0.03}, "after": 1}
    assert "# лишається" in text
    C.update_section("x", "", {"t": {}}, str(tmp_path))                     # блок → порожній скаляр
    assert yaml.safe_load((tmp_path / "x.yaml").read_text(encoding="utf-8")) == {"t": {}, "k": {"Г|а": -0.03}, "after": 1}

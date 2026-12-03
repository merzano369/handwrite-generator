"""⑧ Опис параметрів config/<name>.yaml для форм студії — з типових значень модуля (DEFAULTS) і коментарів yaml.

Список параметрів не ведеться вручну: новий ключ у DEFAULTS модуля сам з'являється у формі. Тип поля — з типового
значення: так/ні → перемикач, число → поле числа, рядок → текст (або вибір, якщо варіанти перелічено:
config/studio.yaml → settings.choices чи коментар «a | b | c»), список чисел → кілька полів, непорожній словник →
вкладена група, решта (порожній словник-таблиця, список рядків чи словників, null) → текст YAML.
Підказки — коментарі yaml біля ключа (і блок коментарів над ним).
Перевірка — той самий config.load (невідомий ключ — помилка); запис — config.update_section (коментарі лишаються).
"""
from __future__ import annotations

import copy
import importlib
import os
import re

import yaml

from ..core import config as C

KEY_RE = re.compile(r"^(\s*)(?:\"([^\"]+)\"|'([^']+)'|([^\s:#\"'][^:#]*?))\s*:(?=\s|$)(.*)$")


def _inline_comment(rest: str) -> str:
    """Коментар після значення (# не в лапках)."""
    q = None
    for i, ch in enumerate(rest):
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "#" and (i == 0 or rest[i - 1] in " \t"):
            return rest[i + 1:].strip()
    return ""


def comment_map(text: str) -> dict[tuple, dict]:
    """{шлях ключа: {"hint": коментар у рядку (+ рядки-продовження), "note": блок коментарів над ключем}}."""
    out: dict[tuple, dict] = {}
    stack: list[tuple[int, str]] = []
    pending: list[str] = []
    last: tuple | None = None
    last_indent = -1
    for line in text.splitlines():
        s = line.strip()
        if not s:
            pending, last = [], None
            continue
        ind = len(line) - len(line.lstrip(" \t"))
        if s.startswith("#"):
            body = s.lstrip("#").strip()
            if last is not None and ind > last_indent:          # продовження коментаря попереднього ключа
                h = out[last]["hint"]
                out[last]["hint"] = (h + " " + body).strip()
            else:
                pending.append(body)
                last = None
            continue
        m = KEY_RE.match(line)
        if not m or s.startswith("- "):
            last = None
            continue
        key = m.group(2) or m.group(3) or m.group(4)
        while stack and stack[-1][0] >= ind:
            stack.pop()
        path = tuple(k for _, k in stack) + (key,)
        stack.append((ind, key))
        out[path] = {"hint": _inline_comment(m.group(5)), "note": " ".join(p for p in pending if p)}
        pending, last, last_indent = [], path, ind
    return out


def load_object(ref: str):
    """«пакет.модуль:ІМ'Я[.атрибут]» → об'єкт (DEFAULTS модуля)."""
    mod, _, attr = ref.partition(":")
    obj = importlib.import_module(mod)
    for a in attr.split("."):
        obj = getattr(obj, a)
    return obj


class ConfigSchema:
    TYPES = ("bool", "int", "number", "text", "choice", "numlist", "yaml", "group")

    def __init__(self, cfg: dict, config_dir: str | None = None):
        """cfg — config/studio.yaml → settings: sources {файл: "модуль:DEFAULTS"}, titles, choices {"файл.шлях": [...]},
        hidden ["файл.шлях", …]."""
        self.config_dir = config_dir or C.CONFIG_DIR
        self.sources: dict = dict(cfg["sources"])
        self.titles: dict = dict(cfg.get("titles") or {})
        self.choices: dict = {k: list(v) for k, v in (cfg.get("choices") or {}).items()}
        self.hidden = set(cfg.get("hidden") or [])
        self._defaults: dict = {}

    # ------------------------------------------------------------- джерела ----
    def names(self) -> list[str]:
        return list(self.sources)

    def defaults(self, name: str) -> dict:
        if name not in self.sources:
            raise C.ConfigError(f"невідомий конфіг «{name}» (є: {', '.join(self.sources)})")
        if name not in self._defaults:
            self._defaults[name] = copy.deepcopy(load_object(self.sources[name]))
        return self._defaults[name]

    def file(self, name: str) -> str:
        return os.path.join(self.config_dir, f"{name}.yaml")

    def user(self, name: str) -> dict:
        """Те, що записано у файлі (без типових значень)."""
        p = self.file(name)
        if not os.path.exists(p):
            return {}
        with open(p, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def current(self, name: str) -> dict:
        return C.load(name, self.defaults(name), self.config_dir)

    # --------------------------------------------------------------- опис ----
    def kind(self, name: str, path: tuple, default, value, hint: str) -> tuple[str, list | None]:
        dotted = ".".join((name,) + path)
        if dotted in self.choices:
            return "choice", self.choices[dotted]
        if default is None:                                  # null — «вимкнено/авто»: лише текстом (число або null)
            return "yaml", None
        probe = default
        if isinstance(probe, bool):
            return "bool", None
        if isinstance(probe, (int, float)):
            return ("int" if isinstance(default, int) and isinstance(value, int) and not isinstance(value, bool)
                    else "number"), None
        if isinstance(probe, str):
            m = re.match(r"^\s*([\w.-]+(?:\s*\|\s*[\w.-]+)+)\s*(?:$|[—:(;,])", hint or "")
            opts = [o.strip() for o in m.group(1).split("|")] if m else []
            if opts and value in opts:
                return "choice", opts
            return "text", None
        if isinstance(default, dict) and default:
            return "group", None
        if isinstance(default, list) and default and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                         for x in default):
            return "numlist", None
        return "yaml", None

    def _fields(self, name: str, defaults: dict, values: dict, comments: dict, path: tuple) -> list[dict]:
        out = []
        for k, d in defaults.items():
            p = path + (k,)
            if ".".join((name,) + p) in self.hidden:
                continue
            v = values.get(k, d)
            c = comments.get(p, {})
            kind, opts = self.kind(name, p, d, v, c.get("hint", ""))
            f = {"path": list(p), "key": k, "type": kind, "hint": c.get("hint", ""), "note": c.get("note", "")}
            if kind == "group":
                f["children"] = self._fields(name, d, v if isinstance(v, dict) else {}, comments, p)
                f["changed"] = any(ch["changed"] for ch in f["children"])
            else:
                f.update(value=copy.deepcopy(v), default=copy.deepcopy(d), changed=v != d)
                if kind == "yaml":
                    f["text"] = self.yaml_text(v)
                if opts is not None:
                    f["choices"] = opts
            out.append(f)
        return out

    @staticmethod
    def yaml_text(v) -> str:
        if v is None:
            return "null"
        return yaml.safe_dump(v, allow_unicode=True, sort_keys=False, default_flow_style=None, width=100).strip() \
            .removesuffix("...").strip()

    def describe(self, name: str) -> dict:
        p = self.file(name)
        text = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
        comments = comment_map(text)
        intro = []
        for line in text.splitlines():                      # шапка файлу — коментарі до першого ключа
            if line.strip().startswith("#"):
                intro.append(line.strip().lstrip("#").strip())
            elif line.strip():
                break
        return {"name": name, "title": self.titles.get(name, name), "file": f"config/{name}.yaml",
                "intro": " ".join(intro), "fields": self._fields(name, self.defaults(name), self.current(name),
                                                               comments, ())}

    def index(self) -> list[dict]:
        out = []
        for n in self.sources:
            d = self.describe(n)

            def count(fs):
                return sum(count(f["children"]) if f["type"] == "group" else int(f["changed"]) for f in fs)
            out.append({"name": n, "title": d["title"], "file": d["file"], "changed": count(d["fields"])})
        return out

    # ------------------------------------------------------------ зміни ----
    def _field(self, name: str, path: list) -> tuple[dict, object]:
        """(опис поля, типове значення) за шляхом."""
        d = self.defaults(name)
        cur = self.current(name)
        node_d, node_v = d, cur
        for k in path[:-1]:
            if not isinstance(node_d, dict) or k not in node_d or not isinstance(node_d[k], dict):
                raise C.ConfigError(f"{name}: немає розділу {'.'.join(map(str, path[:-1]))}")
            node_d, node_v = node_d[k], node_v.get(k, {}) if isinstance(node_v, dict) else {}
        k = path[-1] if path else None
        if k not in node_d:
            raise C.ConfigError(f"{name}: невідомий параметр «{'.'.join(map(str, path))}»")
        if ".".join([name] + list(map(str, path))) in self.hidden:
            raise C.ConfigError(f"{name}: параметр «{'.'.join(path)}» не правиться в студії")
        kind, opts = self.kind(name, tuple(path), node_d[k], node_v.get(k, node_d[k]), "")
        if kind == "text":                                   # варіанти з коментаря — щоб перевірити вибір
            c = comment_map(open(self.file(name), encoding="utf-8").read()).get(tuple(path), {}) \
                if os.path.exists(self.file(name)) else {}
            kind, opts = self.kind(name, tuple(path), node_d[k], node_v.get(k, node_d[k]), c.get("hint", ""))
        return {"type": kind, "choices": opts, "current": node_v.get(k, node_d[k])}, node_d[k]

    def clean_value(self, name: str, path: list, value):
        f, default = self._field(name, path)
        t, where = f["type"], f"{name}.{'.'.join(map(str, path))}"
        if t == "group":
            raise C.ConfigError(f"{where}: це розділ — змінюйте його параметри окремо")
        if t == "bool":
            if not isinstance(value, bool):
                raise C.ConfigError(f"{where}: так/ні, а не {value!r}")
            return value
        if t in ("int", "number"):
            if isinstance(value, bool):
                raise C.ConfigError(f"{where}: число, а не {value!r}")
            try:
                x = float(value)
            except (TypeError, ValueError):
                raise C.ConfigError(f"{where}: число, а не {value!r}") from None
            if x != x or x in (float("inf"), float("-inf")):
                raise C.ConfigError(f"{where}: число, а не {value!r}")
            if t == "int":
                if x != int(x):
                    raise C.ConfigError(f"{where}: ціле число, а не {value!r}")
                return int(x)
            return round(x, 9)
        if t == "choice":
            if value not in f["choices"]:
                raise C.ConfigError(f"{where}: один з {', '.join(map(str, f['choices']))}, а не {value!r}")
            return value
        if t == "text":
            if not isinstance(value, str):
                raise C.ConfigError(f"{where}: текст, а не {value!r}")
            return value
        if t == "numlist":
            n = len(f["current"]) if isinstance(f["current"], list) else len(default)
            if not isinstance(value, list) or len(value) != n:
                raise C.ConfigError(f"{where}: {n} числа, а не {value!r}")
            return [self.clean_number(where, x) for x in value]
        # yaml: текст → значення
        if not isinstance(value, str):
            raise C.ConfigError(f"{where}: очікується текст YAML")
        try:
            return yaml.safe_load(value)
        except yaml.YAMLError as e:
            raise C.ConfigError(f"{where}: помилка YAML — {str(e).splitlines()[0]}") from None

    @staticmethod
    def clean_number(where: str, x):
        if isinstance(x, int) and not isinstance(x, bool):
            return x
        try:
            v = float(x) if not isinstance(x, bool) else float("nan")
        except (TypeError, ValueError):
            v = float("nan")
        if v != v or v in (float("inf"), float("-inf")):
            raise C.ConfigError(f"{where}: число, а не {x!r}")
        return round(v, 9)

    def clean(self, name: str, changes: list) -> list[tuple[list, object]]:
        """[[шлях, значення], …] → перевірені пари; уся зміна перевіряється тим самим config.load (до запису)."""
        out = [(list(p), self.clean_value(name, list(p), v)) for p, v in changes]
        user = copy.deepcopy(self.user(name))
        for p, v in out:
            node = user
            for k in p[:-1]:
                if not isinstance(node.get(k), dict):
                    node[k] = {}
                node = node[k]
            node[p[-1]] = v
        C._merge(self.defaults(name), user, name)            # невідомий ключ у YAML-блоці — помилка тут
        return out

    def save(self, name: str, changes: list, backups_dir: str | None = None) -> list[str]:
        clean = self.clean(name, changes)
        by_section: dict[str, dict] = {}
        for p, v in clean:
            if any("." in str(k) for k in p[:-1]):
                raise C.ConfigError(f"{name}: крапка в назві розділу {p[:-1]} — запишіть у файлі вручну")
            by_section.setdefault(".".join(p[:-1]), {})[p[-1]] = v
        bk = backups_dir or os.path.join(self.config_dir, "backups")
        for sec, vals in by_section.items():
            C.update_section(name, sec, vals, self.config_dir, bk, create=True)
        self.current(name)                                    # записане читається генератором
        return [".".join(map(str, p)) for p, _ in clean]

    def sets(self, drafts: dict) -> list[str]:
        """Незаписані значення {файл: [[шлях, значення]]} → «файл.шлях=значення» для Setup (прев'ю)."""
        import json
        out = []
        for name, changes in (drafts or {}).items():
            for p, v in self.clean(name, changes):
                out.append(f"{name}.{'.'.join(map(str, p))}={json.dumps(v, ensure_ascii=False)}")
        return out

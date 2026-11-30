"""Конфіги модулів: config/<name>.yaml поверх типових значень модуля.

Невідомий ключ у YAML = помилка (а не мовчазне ігнорування): так опечатка в назві параметра
не «вимикає» налаштування непомітно.
"""
from __future__ import annotations

import copy
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_DIR = os.path.join(ROOT, "config")


class ConfigError(ValueError):
    pass


def _merge(defaults: dict, user: dict, path: str) -> dict:
    out = copy.deepcopy(defaults)
    for k, v in (user or {}).items():
        if k not in defaults:
            raise ConfigError(f"{path}: невідомий параметр «{k}» (є: {', '.join(defaults)})")
        d = defaults[k]
        if isinstance(d, dict) and d and isinstance(v, dict):
            out[k] = _merge(d, v, f"{path}.{k}")
        else:
            out[k] = v
    return out


def load(name: str, defaults: dict, config_dir: str | None = None) -> dict:
    """config/<name>.yaml ⊕ defaults. Відсутній файл = лише типові значення."""
    path = os.path.join(config_dir or CONFIG_DIR, f"{name}.yaml")
    user = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
    return _merge(defaults, user, name)


def abspath(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _yaml_scalar(v) -> str:
    """Значення для одного рядка YAML (як записав би користувач: 0.05, true, "|@2", [0.75, 1.15])."""
    return yaml.safe_dump(v, default_flow_style=True, allow_unicode=True, width=10**6).strip().removesuffix("...").strip()


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" 	"))


def _section_span(lines: list[str], path: list[str]) -> tuple[int, int, str] | None:
    """Рядки розділу за шляхом ключів (["strokes", "styles", "frac"]): (заголовок, кінець тіла, відступ ключів
    тіла); None — розділу немає. Тіло — наступні рядки, глибші за заголовок (і порожні/коментарі між ними)."""
    import re
    lo, hi, indent = 0, len(lines), ""
    span = None
    for seg in path:
        head = re.compile(rf"^{re.escape(indent)}{re.escape(seg)}:\s*(#.*)?$")
        start = next((i for i in range(lo, hi) if head.match(lines[i].rstrip("\r\n"))), None)
        if start is None:
            return None
        end = start + 1
        while end < hi and (lines[end].strip() == "" or lines[end].lstrip().startswith("#")
                            or _indent(lines[end]) > len(indent)):
            end += 1
        while end > start + 1 and lines[end - 1].strip() == "":
            end -= 1                                       # порожні рядки після розділу — не його
        body = [ln for ln in lines[start + 1:end] if ln.strip() and not ln.lstrip().startswith("#")]
        child = (body[0][:_indent(body[0])] if body else indent + "  ")
        lo, hi, indent = start + 1, end, child
        span = (start, end, child)
    return span


def _dig(data, path: list[str]):
    for seg in path:
        data = data.get(seg) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def update_section(name: str, section: str, values: dict, config_dir: str | None = None,
                   backups_dir: str | None = None) -> str:
    """Змінити значення ключів розділу config/<name>.yaml, ЗБЕРІГАЮЧИ коментарі й порядок рядків
    (редактор гліфів → параметри модулів). section — розділ верхнього рівня («sqrt_roof») або вкладений через
    крапку («strokes.styles.frac»): змінюються лише ключі самого розділу, вкладені глибше й сусідні — ні.
    Ключ, якого в розділі немає, дописується в кінець розділу; розділ верхнього рівня, якого немає, — у кінець
    файлу (вкладеного — ConfigError). Запис атомарний (тимчасовий файл → перевірка → заміна), перед
    ним — резервна копія в backups_dir (якщо задано). → шлях файлу."""
    import re
    import shutil
    import time
    path = os.path.join(config_dir or CONFIG_DIR, f"{name}.yaml")
    keys_path = section.split(".")
    raw = open(path, encoding="utf-8", newline="").read() if os.path.exists(path) else ""
    eol = "\r\n" if "\r\n" in raw else "\n"                  # переноси рядків файлу зберігаються (Windows — CRLF)
    lines = raw.splitlines(keepends=True)
    span = _section_span(lines, keys_path)
    if span is None:
        if len(keys_path) > 1:
            raise ConfigError(f"{name}.yaml: немає розділу {section}")
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += eol
        lines += [eol, f"{section}:{eol}"]
        span = (len(lines) - 1, len(lines), "  ")
    start, end, indent = span
    todo = dict(values)
    for i in range(start + 1, end):
        m = re.match(r"^(\s+)([^\s:#][^:#]*?):(\s*)([^#\r\n]*?)(\s*#.*)?(\r?\n)?$", lines[i])
        if not m:
            continue
        key = m.group(2)
        if key in todo and m.group(1) == indent:           # вкладені глибше — не чіпаємо
            val = _yaml_scalar(todo.pop(key))
            old = m.group(4)
            pad = val.ljust(len(old)) if m.group(5) else val       # коментар лишається на тому ж місці
            lines[i] = f"{m.group(1)}{key}:{m.group(3) or ' '}{pad}{m.group(5) or ''}{m.group(6) or eol}"
    extra = [f"{indent}{k}: {_yaml_scalar(v)}{eol}" for k, v in todo.items()]
    lines[end:end] = extra
    text = "".join(lines)
    data = _dig(yaml.safe_load(text) or {}, keys_path)
    for k, v in values.items():                            # записане читається так, як задумано
        if data.get(k) != v:
            raise ConfigError(f"{name}.yaml: {section}.{k} не записалося ({data.get(k)!r} ≠ {v!r})")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    if backups_dir and os.path.exists(path):
        os.makedirs(backups_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(backups_dir, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**6:06d}.yaml"))
    os.replace(tmp, path)
    return path

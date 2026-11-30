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


def update_section(name: str, section: str, values: dict, config_dir: str | None = None,
                   backups_dir: str | None = None) -> str:
    """Змінити значення ключів розділу config/<name>.yaml, ЗБЕРІГАЮЧИ коментарі й порядок рядків
    (редактор гліфів → параметри даху кореня). Ключ, якого в розділі немає, дописується в кінець розділу;
    розділ, якого немає, — у кінець файлу. Запис атомарний (тимчасовий файл → перевірка → заміна), перед
    ним — резервна копія в backups_dir (якщо задано). → шлях файлу."""
    import re
    import shutil
    import time
    path = os.path.join(config_dir or CONFIG_DIR, f"{name}.yaml")
    lines = open(path, encoding="utf-8").read().splitlines(keepends=True) if os.path.exists(path) else []
    head = re.compile(rf"^{re.escape(section)}:\s*(#.*)?$")
    start = next((i for i, ln in enumerate(lines) if head.match(ln.rstrip("\r\n"))), None)
    if start is None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines += ["\n", f"{section}:\n"]
        start = len(lines) - 1
    end = start + 1
    while end < len(lines) and (lines[end].strip() == "" or lines[end].lstrip().startswith("#") or lines[end][:1] in " \t"):
        end += 1
    while end > start + 1 and lines[end - 1].strip() == "":
        end -= 1                                           # порожні рядки після розділу — не його
    todo = dict(values)
    indent = None                                          # відступ ключів розділу (вкладені — глибше, не чіпаємо)
    for i in range(start + 1, end):
        m = re.match(r"^(\s+)([^\s:#][^:#]*?):(\s*)([^#\r\n]*?)(\s*#.*)?(\r?\n)?$", lines[i])
        if not m:
            continue
        indent = indent or m.group(1)
        key = m.group(2)
        if key in todo and m.group(1) == indent:
            val = _yaml_scalar(todo.pop(key))
            old = m.group(4)
            pad = val.ljust(len(old)) if m.group(5) else val       # коментар лишається на тому ж місці
            lines[i] = f"{m.group(1)}{key}:{m.group(3) or ' '}{pad}{m.group(5) or ''}{m.group(6) or chr(10)}"
    extra = [f"{indent or '  '}{k}: {_yaml_scalar(v)}\n" for k, v in todo.items()]
    lines[end:end] = extra
    text = "".join(lines)
    data = yaml.safe_load(text) or {}
    for k, v in values.items():                            # записане читається так, як задумано
        if (data.get(section) or {}).get(k) != v:
            raise ConfigError(f"{name}.yaml: {section}.{k} не записалося ({(data.get(section) or {}).get(k)!r} ≠ {v!r})")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    if backups_dir and os.path.exists(path):
        os.makedirs(backups_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(backups_dir, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**6:06d}.yaml"))
    os.replace(tmp, path)
    return path

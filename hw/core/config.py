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


def _is_block(v) -> bool:
    """Значення, яке пишеться блоком на кількох рядках (непорожній словник або список зі словниками/списками)."""
    return (isinstance(v, dict) and bool(v)) or (isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v))


def _render_kv(indent: str, key: str, v, eol: str) -> list[str]:
    """Рядки «ключ: значення» з відступом: скаляр і короткий список — в один рядок, блок — на кількох."""
    if not _is_block(v):
        return [f"{indent}{key}: {_yaml_scalar(v)}{eol}"]
    body = yaml.safe_dump(v, allow_unicode=True, sort_keys=False, default_flow_style=False, width=120)
    return [f"{indent}{key}:{eol}"] + [f"{indent}  {ln}{eol}" for ln in body.splitlines()]


def _block_end(lines: list[str], i: int, end: int, indent: str) -> int:
    """Кінець значення ключа в рядку i: рядки глибше за ключ (і порожні між ними); порожні в кінці — не його."""
    j = i + 1
    while j < end and (lines[j].strip() == "" or _indent(lines[j]) > len(indent)):
        j += 1
    while j > i + 1 and lines[j - 1].strip() == "":
        j -= 1
    return j


def _create_section(lines: list[str], keys_path: list[str], eol: str, name: str) -> list[str]:
    """Дописати розділ, якого немає (і проміжні), у кінець найглибшого наявного предка."""
    data = yaml.safe_load("".join(lines)) or {}
    node = data
    for k, seg in enumerate(keys_path):                    # ключ-не-розділ на шляху — помилка, а не дублікат
        if not isinstance(node, dict):
            raise ConfigError(f"{name}.yaml: {'.'.join(keys_path[:k])} — не розділ")
        if seg not in node:
            break
        node = node[seg]
    else:
        raise ConfigError(f"{name}.yaml: {'.'.join(keys_path)} — не розділ")
    have = 0
    while have < len(keys_path) and _section_span(lines, keys_path[:have + 1]) is not None:
        have += 1
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += eol
    if have == 0:
        at, indent = len(lines), ""
        lines = lines + [eol]
        at += 1
    else:
        _, at, indent = _section_span(lines, keys_path[:have])
    new = [f"{indent}{'  ' * n}{seg}:{eol}" for n, seg in enumerate(keys_path[have:])]
    return lines[:at] + new + lines[at:]


def update_section(name: str, section: str, values: dict, config_dir: str | None = None,
                   backups_dir: str | None = None, create: bool = False) -> str:
    """Змінити значення ключів розділу config/<name>.yaml, ЗБЕРІГАЮЧИ коментарі й порядок рядків
    (редактор гліфів → параметри модулів; студія → налаштування). section — розділ верхнього рівня
    («sqrt_roof»), вкладений через крапку («strokes.styles.frac») або "" — ключі верхнього рівня файлу.
    Змінюються лише ключі самого розділу, вкладені глибше й сусідні — ні. Ключ, якого в розділі немає,
    дописується в кінець розділу; розділ верхнього рівня, якого немає, — у кінець файлу; вкладеного — лише з
    create=True (інакше ConfigError). Значення-словник чи список словників пишеться блоком (коментарі всередині
    старого блоку не зберігаються). Запис атомарний (тимчасовий файл → перевірка → заміна), перед ним — резервна
    копія в backups_dir (якщо задано). → шлях файлу."""
    import re
    import shutil
    import time
    path = os.path.join(config_dir or CONFIG_DIR, f"{name}.yaml")
    keys_path = section.split(".") if section else []
    raw = open(path, encoding="utf-8", newline="").read() if os.path.exists(path) else ""
    eol = "\r\n" if "\r\n" in raw else "\n"                  # переноси рядків файлу зберігаються (Windows — CRLF)
    lines = raw.splitlines(keepends=True)
    if not keys_path:
        start, end, indent = -1, len(lines), ""
    else:
        span = _section_span(lines, keys_path)
        if span is None:
            if len(keys_path) > 1 and not create:
                raise ConfigError(f"{name}.yaml: немає розділу {section}")
            lines = _create_section(lines, keys_path, eol, name)
            span = _section_span(lines, keys_path)
        start, end, indent = span
    todo = dict(values)
    out = lines[:start + 1]
    i = start + 1
    while i < end:
        m = re.match(r"^([ \t]*)([^\s:#][^:#]*?):([ \t]*)([^#\r\n]*?)([ \t]*#.*)?(\r?\n)?$", lines[i])
        key = m.group(2).strip().strip("\"'") if m else None
        if not m or key not in todo or m.group(1) != indent:  # вкладені глибше — не чіпаємо
            out.append(lines[i])
            i += 1
            continue
        v = todo.pop(key)
        j = _block_end(lines, i, end, indent)
        if _is_block(v):
            out += _render_kv(indent, m.group(2), v, m.group(6) or eol)
        else:
            val = _yaml_scalar(v)
            old = m.group(4)
            pad = val.ljust(len(old)) if m.group(5) else val       # коментар лишається на тому ж місці
            out.append(f"{m.group(1)}{m.group(2)}:{m.group(3) or ' '}{pad}{m.group(5) or ''}{m.group(6) or eol}")
            if old.strip():                                     # рядки-продовження коментаря лишаються
                out += lines[i + 1:j]
            # інакше був блок, став скаляр — старий блок прибирається
        i = j
    if todo and out and not out[-1].endswith("\n"):
        out[-1] += eol
    for k, v in todo.items():
        out += _render_kv(indent, k, v, eol)
    out += lines[end:]
    text = "".join(out)
    loaded = yaml.safe_load(text) or {}
    data = loaded if not keys_path else _dig(loaded, keys_path)
    for k, v in values.items():                            # записане читається так, як задумано
        if data.get(k) != v:
            raise ConfigError(f"{name}.yaml: {section or '(корінь)'}.{k} не записалося ({data.get(k)!r} ≠ {v!r})")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    if backups_dir and os.path.exists(path):
        os.makedirs(backups_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(backups_dir, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**6:06d}.yaml"))
    os.replace(tmp, path)
    return path

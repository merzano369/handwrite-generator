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

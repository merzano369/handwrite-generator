"""⑤ Параметри модулів у редакторі гліфів: числа з config/<файл>.yaml, які налаштовуються з прев'ю.

Опис груп — glyph_edit.yaml → params (файл, розділ, які ключі, межі, крок, для яких символів показувати).
Перший користувач — дах кореня (typeset.sqrt_roof): у вкладці точок для «√» і «|@2» з'являються повзунки,
прев'ю перемальовується з НЕзаписаними значеннями, «Зберегти» записує їх у config/<файл>.yaml (коментарі й
порядок рядків зберігаються, резервна копія — config/backups/). Нова група — лише рядок у конфігу.
"""
from __future__ import annotations

import copy
import os
from contextlib import contextmanager

from ..core import config as C


class ConfigParams:
    def __init__(self, spec: dict, cfg: dict, config_dir: str | None = None):
        """spec — {id, title, config, section, keys: {ключ: {label, min, max, step}}, glyphs: [символи]};
        cfg — живі конфіги Setup (S.cfg): прев'ю й генератор читають саме їх."""
        self.id, self.title = spec["id"], spec["title"]
        self.config, self.section = spec["config"], spec["section"]
        self.keys: dict = spec["keys"]
        self.glyphs = list(spec.get("glyphs") or [])
        self.cfg = cfg
        self.config_dir = config_dir
        sec = self.cfg[self.config].get(self.section)
        if sec is None:
            raise C.ConfigError(f"glyph_edit.params.{self.id}: немає розділу {self.config}.{self.section}")
        bad = [k for k in self.keys if k not in sec]
        if bad:
            raise C.ConfigError(f"glyph_edit.params.{self.id}: у {self.config}.{self.section} немає {bad}")

    @property
    def values(self) -> dict:
        return self.cfg[self.config][self.section]

    def applies_to(self, key: str) -> bool:
        return not self.glyphs or key in self.glyphs

    def describe(self) -> dict:
        return {"id": self.id, "title": self.title, "file": f"config/{self.config}.yaml", "section": self.section,
                "glyphs": self.glyphs,
                "params": [dict(spec, key=k, value=self.values[k]) for k, spec in self.keys.items()]}

    def clean(self, values: dict | None) -> dict:
        """{ключ: число} → перевірене (ConfigError — нічого не приймається)."""
        out = {}
        for k, v in (values or {}).items():
            spec = self.keys.get(k)
            if spec is None:
                raise C.ConfigError(f"{self.title}: невідомий параметр «{k}» (є: {', '.join(self.keys)})")
            try:
                x = float(v)
            except (TypeError, ValueError):
                raise C.ConfigError(f"{self.title}: {k} — число, а не {v!r}") from None
            if not (spec["min"] - 1e-9 <= x <= spec["max"] + 1e-9):
                raise C.ConfigError(f"{self.title}: {k}={x} поза межами [{spec['min']}, {spec['max']}]")
            out[k] = round(x, 6)
        return out

    @contextmanager
    def temporarily(self, values: dict | None):
        """Прев'ю з незаписаними значеннями: живий конфіг змінено лише всередині with."""
        clean = self.clean(values)
        old = copy.deepcopy(self.values)
        self.values.update(clean)
        try:
            yield
        finally:
            self.values.clear()
            self.values.update(old)

    def save(self, values: dict | None) -> dict:
        clean = self.clean(values)
        if clean:
            d = self.config_dir or C.CONFIG_DIR
            C.update_section(self.config, self.section, clean, d, os.path.join(d, "backups"))
            self.values.update(clean)
        return clean

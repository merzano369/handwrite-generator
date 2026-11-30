"""⑤ Параметри модулів у редакторі гліфів: числа з config/<файл>.yaml, які налаштовуються з прев'ю.

Опис груп — glyph_edit.yaml → params (файл, розділ, які ключі, межі, крок; де показувати). Група показується:
  * біля гліфа (glyphs: [символи]) — напр. дах кореня для «√» і «|@2» у вкладці точок;
  * або на окремій вкладці (tab: id з glyph_edit.yaml → param_tabs) — напр. «Дріб»: риска, чисельник, знаменник.
Розділ — верхнього рівня («frac») або вкладений через крапку («strokes.styles.frac»). Параметр — одне число
або пара «від–до» (pair: true; напр. wave_len: [0.5, 1.2]). Прев'ю перемальовується з НЕзаписаними значеннями,
«Зберегти» записує їх у config/<файл>.yaml (коментарі й порядок рядків зберігаються, резервна копія —
config/backups/). Нова група чи вкладка — лише опис у конфігу.
"""
from __future__ import annotations

import copy
import os
from contextlib import contextmanager

from ..core import config as C


class ConfigParams:
    def __init__(self, spec: dict, cfg: dict, config_dir: str | None = None):
        """spec — {id, title, config, section, keys: {ключ: {label, min, max, step, pair?}}, glyphs?: [символи],
        tab?: id вкладки}; cfg — живі конфіги Setup (S.cfg): прев'ю й генератор читають саме їх."""
        self.id, self.title = spec["id"], spec["title"]
        self.config, self.section = spec["config"], spec["section"]
        self.path = self.section.split(".")
        self.keys: dict = spec["keys"]
        self.glyphs = list(spec.get("glyphs") or [])
        self.tab = spec.get("tab")
        self.cfg = cfg
        self.config_dir = config_dir
        sec = self.find(cfg, self.config, self.path)
        if sec is None:
            raise C.ConfigError(f"glyph_edit.params.{self.id}: немає розділу {self.config}.{self.section}")
        bad = [k for k in self.keys if k not in sec]
        if bad:
            raise C.ConfigError(f"glyph_edit.params.{self.id}: у {self.config}.{self.section} немає {bad}")
        for k, s in self.keys.items():
            if s.get("pair") and not (isinstance(sec[k], (list, tuple)) and len(sec[k]) == 2):
                raise C.ConfigError(f"glyph_edit.params.{self.id}: {k} — пара, а в конфігу {sec[k]!r}")

    @staticmethod
    def find(cfg: dict, config: str, path: list[str]) -> dict | None:
        """Розділ живого конфігу за шляхом; None — немає."""
        d = cfg.get(config)
        for seg in path:
            d = d.get(seg) if isinstance(d, dict) else None
        return d if isinstance(d, dict) else None

    @property
    def values(self) -> dict:
        return self.find(self.cfg, self.config, self.path)

    def applies_to(self, key: str) -> bool:
        """Показувати біля гліфа? Група вкладки — лише на своїй вкладці."""
        return self.tab is None and (not self.glyphs or key in self.glyphs)

    def describe(self) -> dict:
        return {"id": self.id, "title": self.title, "file": f"config/{self.config}.yaml", "section": self.section,
                "glyphs": self.glyphs, "tab": self.tab,
                "params": [dict(spec, key=k, value=copy.deepcopy(self.values[k])) for k, spec in self.keys.items()]}

    def _number(self, k: str, v, spec: dict) -> float:
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise C.ConfigError(f"{self.title}: {k} — число, а не {v!r}") from None
        if not (spec["min"] - 1e-9 <= x <= spec["max"] + 1e-9):
            raise C.ConfigError(f"{self.title}: {k}={x} поза межами [{spec['min']}, {spec['max']}]")
        return round(x, 6)

    def clean(self, values: dict | None) -> dict:
        """{ключ: число | [від, до]} → перевірене (ConfigError — нічого не приймається)."""
        out = {}
        for k, v in (values or {}).items():
            spec = self.keys.get(k)
            if spec is None:
                raise C.ConfigError(f"{self.title}: невідомий параметр «{k}» (є: {', '.join(self.keys)})")
            if spec.get("pair"):
                if not (isinstance(v, (list, tuple)) and len(v) == 2):
                    raise C.ConfigError(f"{self.title}: {k} — пара [від, до], а не {v!r}")
                lo, hi = (self._number(k, x, spec) for x in v)
                if lo > hi:
                    raise C.ConfigError(f"{self.title}: {k} — «від» ({lo}) більше за «до» ({hi})")
                out[k] = [lo, hi]
            else:
                out[k] = self._number(k, v, spec)
        return out

    @contextmanager
    def temporarily(self, values: dict | None):
        """Прев'ю з незаписаними значеннями: живий конфіг змінено лише всередині with (той самий об'єкт —
        модулі, що тримають посилання на розділ, бачать зміни)."""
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

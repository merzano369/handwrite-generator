"""⑤ Метрики гліфа (①): baseline, scale, exclude, note.

baseline — зсув базової лінії, кроки (+ — гліф стоїть вище); шари символу й варіанта додаються.
scale — масштаб гліфа (1 — як написано); шари множаться.
exclude — не використовувати варіант/символ (exclude.txt — окремий ручний файл, тут лише показується).
"""
from __future__ import annotations

from .base import ConfigError, FieldGroup


class MetricFields(FieldGroup):
    name = "metrics"
    fields = ("baseline", "scale", "exclude", "note")

    def clean(self, field, value, rec, target_is_key):
        if field == "exclude":
            return bool(value)
        if field == "note":
            return str(value)
        try:
            v = round(float(value), 4)
        except (TypeError, ValueError):
            raise ConfigError(f"{rec.id}: {field} — число, а не {value!r}") from None
        if field == "baseline":
            lim = float(self.cfg["baseline_limit"])
            if abs(v) > lim:
                raise ConfigError(f"{rec.id}: baseline={v} — більше за межу ±{lim} кроку (glyph_edit.baseline_limit)")
        else:
            lo, hi = self.cfg["scale_range"]
            if not (lo <= v <= hi):
                raise ConfigError(f"{rec.id}: scale={v} — поза межами [{lo}, {hi}] (glyph_edit.scale_range)")
        return v

    def describe(self, editor, gid, eff):
        b = editor.lib.base[gid]
        return {
            "raw_baseline_px": b.baseline_px,
            "baseline_px": eff.baseline_px if eff else b.baseline_px,
            "raw_step_px": b.step_px,
            "step_px": eff.step_px if eff else b.step_px,
            "excluded": eff is None,
            "excluded_file": gid in editor.lib.excluded_file,
        }

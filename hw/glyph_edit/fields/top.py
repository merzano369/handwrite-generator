"""⑤ Верхня межа гліфа: top — висота верхньої межі над базовою лінією, кроки лінії.

Пара до baseline: базова лінія — нижня межа, top — верхня. Задається для символу (усі варіанти) або для
варіанта (перекриває символ). Без ручного значення — авто: верх чорнила гліфа (GlyphLibrary.auto_top), тож
авто змінюється разом з baseline/scale, а ручне значення лишається на своїй висоті в кроках лінії.
На генерацію поки не впливає: зберігається в overrides.yaml і доступне як GlyphRec.top / GlyphLibrary.top.
"""
from __future__ import annotations

from .base import ConfigError, FieldGroup


class TopFields(FieldGroup):
    name = "top"
    fields = ("top",)

    def clean(self, field, value, rec, target_is_key):
        try:
            v = round(float(value), 4)
        except (TypeError, ValueError):
            raise ConfigError(f"{rec.id}: top — число (кроки над базовою лінією), а не {value!r}") from None
        lo, hi = self.cfg["top_range"]
        if not (lo <= v <= hi):
            raise ConfigError(f"{rec.id}: top={v} — поза межами [{lo}, {hi}] кроку (glyph_edit.top_range)")
        return v

    def describe(self, editor, gid, eff):
        """ink_top_px — верх чорнила в px кропу (від нього інтерфейс рахує авто під незбережені baseline/scale);
        manual — ручне значення з урахуванням шарів (None — авто); value — що діє зараз (кроки)."""
        b = editor.lib.base[gid]
        rec = eff or b
        y = editor.lib.ink_top_px(b)
        return {
            "ink_top_px": None if y is None else round(y, 2),
            "manual": rec.top,
            "auto": _r(editor.lib.auto_top(rec)),
            "value": _r(editor.lib.top(rec)),
        }


def _r(v):
    return None if v is None else round(v, 4)

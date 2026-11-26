"""⑤ Відступи гліфа (④): bearing_l, bearing_r — добавка місця зліва/справа від чорнила (кроки).

+ — сусіди стоять далі, − — ближче. Діє для всіх сусідів (на відміну від таблиці класів). Варіант
перекриває символ. Для інтерфейсу — контур чорнила по висоті (від нього рахується відступ).
"""
from __future__ import annotations

import numpy as np

from .base import ConfigError, FieldGroup


class BearingFields(FieldGroup):
    name = "bearings"
    fields = ("bearing_l", "bearing_r")

    def clean(self, field, value, rec, target_is_key):
        try:
            v = round(float(value), 4)
        except (TypeError, ValueError):
            raise ConfigError(f"{rec.id}: {field} — число (кроки), а не {value!r}") from None
        lim = float(self.cfg["bearing_limit"])
        if abs(v) > lim:
            raise ConfigError(f"{rec.id}: {field}={v} — більше за межу ±{lim} кроку (glyph_edit.bearing_limit)")
        return v

    def describe(self, editor, gid, eff):
        """Контур сирого гліфа в px кропу: смуги [y_верх, y_низ, x_лівий, x_правий] + межі чорнила."""
        b = editor.lib.base[gid]
        out = {"bearing_l": eff.bearing_l if eff else 0.0, "bearing_r": eff.bearing_r if eff else 0.0, "contour": []}
        prof = editor.profiles.raw(gid) if editor.profiles is not None else None
        if prof is None:
            return out
        st, bl = b.step_px, b.baseline_px
        rows = []
        for i, (l, r) in enumerate(zip(prof.left, prof.right)):
            if not (np.isfinite(l) and np.isfinite(r)):
                continue
            h0 = prof.y0 + i * prof.bin
            rows.append([round(bl - (h0 + prof.bin) * st, 2), round(bl - h0 * st, 2), round(l * st, 2), round(r * st, 2)])
        out["contour"] = rows
        out["ink_left_px"] = round(prof.ink_left * st, 2)
        out["ink_right_px"] = round(prof.ink_right * st, 2)
        return out

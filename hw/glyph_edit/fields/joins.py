"""⑤ Точки з'єднань (③): entry, exit, entry_top, entry_type, joinable_in, joinable_out.

Точки — у px кропу конкретного варіанта, тому задаються лише для варіанта; тип входу й прапорці
«з'єднувати» можна задати й для всього символу.
"""
from __future__ import annotations

from dataclasses import asdict

from ...glyphs.library import Anchor
from .base import ConfigError, FieldGroup

POINTS = ("entry", "exit", "entry_top")


def anchor_json(a: Anchor | None):
    if a is None:
        return None
    d = asdict(a)
    d["dir"] = list(a.dir) if a.dir else None
    return d


def clean_point(v):
    if v is None or v == "none":
        return "none"
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return [round(float(v[0]), 1), round(float(v[1]), 1)]
    if not isinstance(v, dict) or "x" not in v or "y" not in v:
        raise ConfigError(f"точка має бути none, [x, y] або {{x, y, dir}}, а не {v!r}")
    out = {"x": round(float(v["x"]), 1), "y": round(float(v["y"]), 1)}
    if v.get("dir"):
        dx, dy = (float(t) for t in v["dir"])
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        out["dir"] = [round(dx / n, 3), round(dy / n, 3)]
    return out


class JoinFields(FieldGroup):
    name = "joins"
    fields = ("entry", "exit", "entry_top", "entry_type", "joinable_in", "joinable_out")
    variant_only = POINTS

    def clean(self, field, value, rec, target_is_key):
        if field in POINTS:
            v = clean_point(value)
            if isinstance(v, (dict, list)):
                x, y = (v["x"], v["y"]) if isinstance(v, dict) else v
                if not (-2 <= x <= rec.w_px + 2 and -2 <= y <= rec.h_px + 2):
                    raise ConfigError(f"{rec.id}: {field} поза гліфом ({x}, {y}); розмір {rec.w_px}×{rec.h_px}")
            return v
        if field == "entry_type":
            if value not in ("tail", "top"):
                raise ConfigError(f"{rec.id}: entry_type — tail або top")
            return value
        return bool(value)

    def describe(self, editor, gid, eff):
        b = editor.lib.base[gid]
        return {
            "auto": {k: anchor_json(getattr(b, k)) for k in POINTS},
            "effective": {k: anchor_json(getattr(eff, k)) if eff else None for k in POINTS},
            "join_in": eff.join_in if eff else True, "join_out": eff.join_out if eff else True,
            "rule": editor.letters.get(b.key, {}),
            "roles": editor.point_roles(b.key),        # ⑥ підписи точок (корінь, лінія даху) або None
        }

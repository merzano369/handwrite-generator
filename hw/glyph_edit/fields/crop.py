"""⑤ Обрізання гліфа з сирої клітинки (glyphs/cutout.py): crop, gain, boosts — лише для варіанта.

crop   — рамка [x0, y0, x1, y1] у px сирої клітинки (без поля — авто-рамка derive.py);
gain   — підсилення чорнила всього гліфа (1 — як є);
boosts — підсилення в прямокутниках [[x0, y0, x1, y1, g], …] (px сирої клітинки), множиться на gain.

Нова рамка зсуває початок координат гліфа. Автоматичні точки з'єднань зсуває бібліотека; ручні точки
(overrides.yaml) зсуває GlyphEditor під час збереження/прев'ю нової рамки — shift_points нижче.
"""
from __future__ import annotations

from .base import ConfigError, FieldGroup

POINTS = ("entry", "exit", "entry_top")


def shift_point(v, dx: float, dy: float):
    """Ручна точка з overrides.yaml ([x, y] | {x, y, dir…} | "none") → у координатах іншої рамки."""
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return [round(float(v[0]) + dx, 1), round(float(v[1]) + dy, 1)]
    if isinstance(v, dict) and "x" in v and "y" in v:
        return {**v, "x": round(float(v["x"]) + dx, 1), "y": round(float(v["y"]) + dy, 1)}
    return v                                                  # "none" / None — координат немає


def point_xy(v):
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return float(v[0]), float(v[1])
    if isinstance(v, dict) and "x" in v and "y" in v:
        return float(v["x"]), float(v["y"])
    return None


class CropFields(FieldGroup):
    name = "crop"
    fields = ("crop", "gain", "boosts")
    variant_only = fields

    @staticmethod
    def _box(v, rec, what):
        try:
            x0, y0, x1, y1 = (int(round(float(t))) for t in v)
        except (TypeError, ValueError):
            raise ConfigError(f"{rec.id}: {what} — [x0, y0, x1, y1], а не {v!r}") from None
        W, H = rec.cell_w, rec.cell_h
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H) or x1 - x0 < 2 or y1 - y0 < 2:
            raise ConfigError(f"{rec.id}: {what} {[x0, y0, x1, y1]} — поза клітинкою {W}×{H} або менше 2 px")
        return [x0, y0, x1, y1]

    def _num(self, v, rng, rec, what):
        try:
            g = round(float(v), 3)
        except (TypeError, ValueError):
            raise ConfigError(f"{rec.id}: {what} — число, а не {v!r}") from None
        lo, hi = rng
        if not (lo <= g <= hi):
            raise ConfigError(f"{rec.id}: {what}={g} — поза межами [{lo}, {hi}] (glyph_edit)")
        return g

    def clean(self, field, value, rec, target_is_key):
        if rec.cell_crop is None:
            raise ConfigError(f"{rec.id}: обрізання лише для гліфів з клітинки шаблону")
        if field == "crop":
            return self._box(value, rec, "crop")
        if field == "gain":
            return self._num(value, self.cfg["gain_range"], rec, "gain")
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{rec.id}: boosts — список [x0, y0, x1, y1, підсилення]")
        out = []
        for b in value:
            if not isinstance(b, (list, tuple)) or len(b) != 5:
                raise ConfigError(f"{rec.id}: boosts — [x0, y0, x1, y1, підсилення], а не {b!r}")
            out.append(self._box(b[:4], rec, "boosts") + [self._num(b[4], self.cfg["boost_range"], rec, "boosts")])
        return out or None                                   # порожній список — прибрати поле

    def describe(self, editor, gid, eff):
        d, b = editor.lib.disk[gid], editor.lib.base[gid]
        if d.cell_crop is None:
            return {"available": False}
        layer = editor.store.load().get(gid) or {}
        return {
            "available": True,
            "cell_w": d.cell_w, "cell_h": d.cell_h,
            "auto": list(d.cell_crop),                       # рамка автоматики (derive.py)
            "crop": list(b.cell_crop),                       # рамка, що діє зараз (збережена)
            "gain": layer.get("gain", 1.0),
            "boosts": layer.get("boosts") or [],
            "raw_baseline_px": round(d.baseline_px + d.cell_crop[1], 2),   # базова лінія в px клітинки
        }


def shift_points(editor, target: str, saved: dict, merged: dict, out: dict) -> None:
    """Нова рамка в пакеті → ручні точки варіанта, записані під стару рамку, переводяться в нову
    (той самий піксель штриха). Точки в самому пакеті разом з новою рамкою — неоднозначно, тому відмова."""
    if "crop" not in out.get(target, {}) or target not in editor.lib.disk:
        return
    if any(out[target].get(f) is not None for f in POINTS):           # прибрати точку (None) разом з рамкою — можна
        raise ConfigError(f"{target}: точки з'єднань і рамка змінені разом — збережіть спершу точки, потім рамку "
                          f"(інакше незрозуміло, під яку рамку записані точки)")
    ox, oy = editor.lib.offset(target, saved)
    nx, ny = editor.lib.offset(target, merged)
    dx, dy = nx - ox, ny - oy                                       # 0, 0 — рамка змінена лише справа/знизу:
                                                                    #   точки не зсуваються, але перевіряються
    rec = editor.lib.cut_rec(target, merged)
    layer = saved.get(target) or {}
    for f in POINTS:
        if f not in layer or f in out[target]:
            continue
        v = shift_point(layer[f], dx, dy)
        xy = point_xy(v)
        if xy and not (-2 <= xy[0] <= rec.w_px + 2 and -2 <= xy[1] <= rec.h_px + 2):
            raise ConfigError(f"{target}: ручна точка {f} опиниться поза новою рамкою ({xy[0]:.1f}, {xy[1]:.1f}; "
                              f"розмір {rec.w_px}×{rec.h_px}) — розширте рамку або поверніть точку до авто")
        if dx or dy:
            out[target][f] = v

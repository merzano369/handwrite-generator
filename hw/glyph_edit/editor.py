"""⑤ Редагування гліфів: API, яким користуються веб-редактор і тести.

Усі ручні правки лежать у glyphs/overrides.yaml поверх автоматики (сирі клітинки, альфи, точки,
профілі не змінюються). Ціль правки — символ («1», «а», «w:Знайти:» — усі варіанти) або варіант
(«u0031_v2» — один гліф; перекриває символ). Поля розбиті на незалежні групи (fields/):
  JoinFields     точки з'єднань              (③)
  BearingFields  місце біля чорнила          (④)
  MetricFields   базова лінія, масштаб, exclude, примітка (①)
Пакет змін {ціль: {поле: значення | None}} перевіряється повністю (тими самими функціями, що й генератор)
і записується атомарно, з резервною копією (store.py). None — прибрати поле (повернути авто/успадковане).
"""
from __future__ import annotations

import os
import random

from ..core import config as C
from ..glyphs.library import VariantPicker
from ..joins import anchors as JA
from ..spacing.classes import Classifier
from .fields.bearings import BearingFields
from .fields.joins import JoinFields
from .fields.metrics import MetricFields
from .store import OverridesStore

DEFAULTS = {
    "port": 8765,
    "backups": 30,                    # скільки резервних копій overrides.yaml тримати (glyphs/backups/)
    "bearing_limit": 0.3,             # |bearing| не більше (кроки)
    "baseline_limit": 0.3,            # |baseline| не більше (кроки)
    "scale_range": [0.6, 1.6],
    "steps": {                        # крок зміни стрілками: [звичайний, з Shift]
        "bearing": [0.005, 0.02],
        "baseline": [0.005, 0.02],
        "scale": [0.01, 0.05],
    },
    "default_scope": "variant",       # variant — правка одного варіанта; key — усіх варіантів символу
    "preview": {
        "width": 1900,
        "step": 105,
        "max_glyphs": 10,             # скільки виділених гліфів показувати в прев'ю (решта — лише в сітці)
        "contexts": {                 # рядки прев'ю за класом символу; {g} — вибраний гліф; розмітка як у solutions/
            "LETTER_CYR": ["н{g}н о{g}а {g}{g} а{g}м"],
            "LETTER": ["${g}+{g}=2{g}$ $({g})$ $x{g}$"],
            "DIGIT": ["$0{g}0={g}$ $({g})$ $1{g},5$"],
            "REL": ["$a{g}b$ $1{g}2$"],
            "BIN": ["$a{g}b$ $1{g}2$"],
            "OPEN": ["${g}a)$ ${g}1)$"],
            "CLOSE": ["$(a{g}$ $(1{g}$"],
            "default": ["$0{g}0$ $x{g}x$ $({g})$"],
            "WORD": ["{g} {g}"],
        },
    },
}


def load_cfg(config_dir: str | None = None) -> dict:
    return C.load("glyph_edit", DEFAULTS, config_dir)


class ForcedPicker(VariantPicker):
    """Для заданих символів — лише вказані варіанти (по черзі); решта — випадково, як звичайно."""

    def __init__(self, lib, forced: dict, rng):
        super().__init__(lib, rng, no_repeat=True)
        self.forced = {k: list(v) for k, v in forced.items()}
        self._i = {k: 0 for k in forced}

    def pick(self, key):
        k = self.lib.resolve(key)
        if k in self.forced and self.forced[k]:
            lst = self.forced[k]
            r = lst[self._i[k] % len(lst)]
            self._i[k] += 1
            return r
        return super().pick(key)


class GlyphEditor:
    def __init__(self, setup, cfg: dict | None = None, store: OverridesStore | None = None):
        """setup — pipeline.Setup (бібліотека з авто-точками, профілі, растеризатор, конфіги)."""
        self.S = setup
        self.lib = setup.lib
        self.cfg = cfg or load_cfg()
        root = C.abspath(setup.cfg["glyphs"]["root"])
        self.store = store or OverridesStore(os.path.join(root, "overrides.yaml"), os.path.join(root, "backups"),
                                             self.cfg["backups"])
        self.letters = setup.cfg["joins"]["letters"]
        if setup.joiner is not None:                       # авто-точки (для показу автоматики поруч з ручною)
            self.lib.attach_anchors(JA.ensure(self.lib, self.letters))
        self.profiles = setup.spacer.profiles
        self.classifier = Classifier(setup.cfg["spacing"]["classes"])
        self.groups = [JoinFields(self.cfg), BearingFields(self.cfg), MetricFields(self.cfg)]
        self.field_group = {f: g for g in self.groups for f in g.fields}
        self.keys = {}
        for gid, b in self.lib.base.items():
            self.keys.setdefault(b.key, []).append(gid)
        self.lib.apply(self.store.load())                  # бібліотека = збережений стан файлу

    # ------------------------------------------------------------- читання ----
    def _cls(self, key: str) -> str:
        c = self.classifier.base(key)
        return "LETTER_CYR" if c == "LETTER" and key in JA.CYR_LOWER else c

    def list(self) -> list[dict]:
        data = self.store.load()
        out = []
        for gid, b in self.lib.base.items():
            man_v = sorted(f for f in (data.get(gid) or {}) if f in self.field_group)
            man_k = sorted(f for f in (data.get(b.key) or {}) if f in self.field_group)
            eff = self.lib.effective(gid, data)
            out.append({"id": gid, "key": b.key, "variant": b.variant, "cls": self._cls(b.key),
                        "manual": man_v, "manual_key": man_k, "excluded": eff is None,
                        "excluded_file": gid in self.lib.excluded_file,
                        "no_exit": eff is not None and len(b.key) == 1 and b.key in JA.CYR_LOWER and eff.exit is None})
        return out

    def card(self, gid: str) -> dict:
        if gid not in self.lib.base:
            raise KeyError(gid)
        data = self.store.load()
        b = self.lib.base[gid]
        eff = self.lib.effective(gid, data)
        managed = lambda d: {k: v for k, v in (d or {}).items() if k in self.field_group}
        card = {"id": gid, "key": b.key, "variant": b.variant, "cls": self._cls(b.key), "w": b.w_px, "h": b.h_px,
                "layers": {"key": managed(data.get(b.key)), "variant": managed(data.get(gid))},
                "siblings": self.keys[b.key]}
        for g in self.groups:
            card[g.name] = g.describe(self, gid, eff)
        return card

    # --------------------------------------------------------------- зміни ----
    def _target_recs(self, target: str):
        if target in self.lib.base:
            return False, [self.lib.base[target]]
        if target in self.keys:
            return True, [self.lib.base[g] for g in self.keys[target]]
        raise C.ConfigError(f"невідома ціль правки «{target}» (id варіанта або символ)")

    def clean(self, changes: dict) -> dict:
        """Перевірити й очистити пакет змін (ConfigError — жодна зміна не приймається)."""
        out = {}
        for target, fields in (changes or {}).items():
            is_key, recs = self._target_recs(target)
            cf = {}
            for f, v in (fields or {}).items():
                g = self.field_group.get(f)
                if g is None:
                    raise C.ConfigError(f"{target}: невідоме поле «{f}» (є: {', '.join(self.field_group)})")
                if v is None:
                    cf[f] = None
                    continue
                if is_key and f in g.variant_only:
                    raise C.ConfigError(f"{target}: «{f}» задається лише для варіанта (координати свої в кожного)")
                vals = [g.clean(f, v, r, is_key) for r in recs]
                cf[f] = vals[0]
            out[target] = cf
        merged = self.store.merged(self.store.load(), out)
        for target in out:                                  # повна перевірка тими самими функціями, що й генератор
            for r in self._target_recs(target)[1]:
                self.lib.effective(r.id, merged)
        return out

    def save(self, changes: dict) -> dict:
        clean = self.clean(changes)
        merged = self.store.merged(self.store.load(), clean)
        self.store.save(merged)
        self.lib.apply(self.store.load())
        return {"saved": len(clean)}

    def reset(self, targets: list[str], fields: list[str] | None = None) -> dict:
        data = self.store.load()
        fs = fields or list(self.field_group)
        changes = {t: {f: None for f in fs if f in (data.get(t) or {})} for t in targets}
        return self.save({t: v for t, v in changes.items() if v})

    # ------------------------------------------------------------- прев'ю ----
    def preview_lines(self, gids: list[str]) -> list[str]:
        ctx = self.cfg["preview"]["contexts"]
        lines, seen = [], set()
        for gid in gids[: self.cfg["preview"]["max_glyphs"]]:
            key = self.lib.base[gid].key
            if key in seen or "@" in key:
                continue
            seen.add(key)
            for t in ctx.get(self._cls(key), ctx["default"]):
                g = key[2:] if key.startswith("w:") else key
                lines.append(t.replace("{g}", g))
        return lines

    def preview(self, changes: dict | None, gids: list[str], text: str | None = None):
        """Прев'ю з НЕзаписаними змінами: вибрані гліфи в рядках-контекстах і у вашому тексті (з'єднання,
        відступи — справжніми модулями). Файл не змінюється; бібліотека повертається до збереженого стану."""
        from ..joins.joiner import Joiner
        from ..pipeline import lines_image
        clean = self.clean(changes or {})
        temp = self.store.merged(self.store.load(), clean)
        try:
            self.lib.apply(temp)
            forced = {}
            for gid in gids:
                r = self.lib.effective(gid, temp)
                if r is not None:
                    forced.setdefault(r.key, []).append(r)
            picker = ForcedPicker(self.lib, forced, random.Random(1))
            jc = dict(self.S.cfg["joins"])
            jc["lift_chance"] = 0.0
            jc["letters"] = {k: {f: v for f, v in rule.items() if f != "lift"} for k, rule in jc["letters"].items()}
            joiner = Joiner(jc, random.Random(1)) if self.S.joiner is not None else None
            lines = self.preview_lines(gids) + [ln for ln in (text or "").split("\n") if ln.strip()]
            if not lines:
                lines = ["—"]
            p = self.cfg["preview"]
            return lines_image(self.S, lines, picker=picker, joiner=joiner, seed_key="editor",
                               width=p["width"], step=p["step"], crop=True, bank=True)
        finally:
            self.lib.apply(self.store.load())


def png_bytes(img) -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()

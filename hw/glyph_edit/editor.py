"""⑤ Редагування гліфів: API, яким користуються веб-редактор і тести.

Усі ручні правки лежать у glyphs/overrides.yaml поверх автоматики (сирі клітинки, альфи, точки,
профілі не змінюються). Ціль правки — символ («1», «а», «w:Знайти:» — усі варіанти) або варіант
(«u0031_v2» — один гліф; перекриває символ). Поля розбиті на незалежні групи (fields/):
  JoinFields     точки з'єднань              (③)
  BearingFields  місце біля чорнила          (④)
  MetricFields   базова лінія, масштаб, exclude, примітка (①)
  TopFields      верхня межа гліфа (пара до базової лінії)
  CropFields     обрізання з сирої клітинки: рамка, підсилення чорнила (glyphs/cutout.py)
Параметри модулів з config/*.yaml (напр. дах кореня) — params.py: прев'ю з незаписаними значеннями, запис.
Пакет змін {ціль: {поле: значення | None}} перевіряється повністю (тими самими функціями, що й генератор)
і записується атомарно, з резервною копією (store.py). None — прибрати поле (повернути авто/успадковане).
"""
from __future__ import annotations

import os
import random
from contextlib import ExitStack

from ..core import config as C
from ..glyphs.library import VariantPicker
from ..joins import anchors as JA
from ..spacing.classes import Classifier
from .fields.bearings import BearingFields
from .fields.crop import CropFields, shift_points
from .fields.joins import JoinFields
from .fields.metrics import MetricFields
from .fields.top import TopFields
from .params import ConfigParams
from .store import OverridesStore

FRAC_PREVIEW = [r"$\frac{1}{2}$ $\frac{x-a}{\sigma}$ $\frac{3}{4}+\frac{5}{6}=\frac{19}{12}$ $D(X)=\frac{4-\pi}{2}a^2$",
                r"$2\varphi\left(\frac{\delta}{5}\right)=0,9973$ $e^{-\frac{x^2}{2}}$ $\sqrt{\frac{c^2}{2}}$",
                r"$=\frac{1}{\pi}\int_{-\frac{\pi}{2}}^{\frac{\pi}{2}}\frac{1-\cos2t}{2}dt$"]

ROOF_PREVIEW = [r"$\sqrt{2}$ $\sqrt{D(X)}$ $\sqrt{a^2-x^2}$ $\sqrt{0,0384}$",
                r"$\sqrt{\frac{c^2}{2}}$ $\sqrt{(x_1-x_2)^2+(y_1-y_2)^2}$"]

DEFAULTS = {
    "port": 8765,
    "backups": 30,                    # скільки резервних копій overrides.yaml тримати (glyphs/backups/)
    "bearing_limit": 0.3,             # |bearing| не більше (кроки)
    "baseline_limit": 0.3,            # |baseline| не більше (кроки)
    "scale_range": [0.6, 1.6],
    "top_range": [0.05, 3.0],         # межі верхньої межі гліфа (кроки над базовою лінією)
    "gain_range": [0.2, 8.0],         # межі підсилення чорнила всього гліфа (обрізання)
    "boost_range": [0.2, 15.0],       # межі підсилення в прямокутнику (обрізання)
    "steps": {                        # крок поля: [звичайний, ++]
        "bearing": [0.005, 0.02],
        "baseline": [0.005, 0.02],
        "scale": [0.01, 0.05],
        "top": [0.005, 0.02],
        "gain": [0.05, 0.5],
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
        "keys": {                     # рядки прев'ю для окремих символів (перед класом): корінь і лінія даху
            "√": ROOF_PREVIEW,
            "|@2": ROOF_PREVIEW,
        },
    },
    "param_tabs": [                   # окремі вкладки параметрів модулів: прев'ю — свої рядки (розмітка як у solutions/)
        {"id": "frac", "title": "Дріб", "step": 150, "preview": FRAC_PREVIEW},
    ],
    "params": [                       # параметри модулів (config/<config>.yaml → section): повзунки з прев'ю;
                                      # glyphs — біля яких гліфів показувати, tab — на якій вкладці (param_tabs)
        {"id": "sqrt_roof", "title": "Дах кореня", "config": "typeset", "section": "sqrt_roof",
         "glyphs": ["√", "|@2"],
         "keys": {
             "overlap": {"label": "заходить у перекладину", "min": 0.0, "max": 0.3, "step": 0.005},
             "start_fade": {"label": "наростання на початку", "min": 0.0, "max": 0.3, "step": 0.005},
             "end_fade": {"label": "згасання в кінці", "min": 0.0, "max": 0.5, "step": 0.005},
             "overhang": {"label": "дах за виразом", "min": -0.1, "max": 0.5, "step": 0.005},
             "overhang_jitter": {"label": "+ випадково", "min": 0.0, "max": 0.3, "step": 0.005},
             "join_gap": {"label": "проміжок між шматками", "min": 0.0, "max": 0.3, "step": 0.005},
             "join_fade": {"label": "плавність стику", "min": 0.0, "max": 0.2, "step": 0.005},
             "min_piece": {"label": "останній шматок не коротший", "min": 0.05, "max": 1.5, "step": 0.01},
             "tilt": {"label": "нахил", "min": -0.1, "max": 0.1, "step": 0.002},
             "tilt_sd": {"label": "випадковий нахил", "min": 0.0, "max": 0.05, "step": 0.001},
             "density": {"label": "чорнило", "min": 0.3, "max": 1.5, "step": 0.01},
         }},
        {"id": "frac_parts", "title": "Чисельник і знаменник", "config": "typeset", "section": "frac", "tab": "frac",
         "keys": {
             "num_scale": {"label": "розмір чисельника", "min": 0.4, "max": 1.2, "step": 0.01},
             "den_scale": {"label": "розмір знаменника", "min": 0.4, "max": 1.2, "step": 0.01},
             "num_gap": {"label": "риска → чисельник", "min": 0.0, "max": 0.3, "step": 0.005},
             "den_gap": {"label": "риска → знаменник", "min": 0.0, "max": 0.3, "step": 0.005},
         }},
        {"id": "frac_bar", "title": "Риска: розмір і місце", "config": "typeset", "section": "frac", "tab": "frac",
         "keys": {
             "bar_width": {"label": "товщина", "min": 0.01, "max": 0.12, "step": 0.002},
             "bar_h": {"label": "висота над лінією рядка", "min": 0.2, "max": 0.7, "step": 0.005},
             "over_l": {"label": "виступ ліворуч", "min": -0.3, "max": 0.3, "step": 0.005},
             "over_r": {"label": "виступ праворуч", "min": -0.3, "max": 0.3, "step": 0.005},
             "min_bar": {"label": "не коротша за", "min": 0.1, "max": 1.0, "step": 0.01},
             "min_bar_ratio": {"label": "не коротша за частку чорнила", "min": 0.3, "max": 1.2, "step": 0.01},
             "tilt": {"label": "нахил", "min": -0.1, "max": 0.15, "step": 0.002},
             "tilt_sd": {"label": "випадковий нахил", "min": 0.0, "max": 0.06, "step": 0.001},
             "bow_sd": {"label": "прогин", "min": 0.0, "max": 0.03, "step": 0.001},
             "density": {"label": "чорнило", "min": 0.2, "max": 1.5, "step": 0.01},
         }},
        {"id": "frac_line", "title": "Риска: характер лінії", "config": "typeset", "section": "strokes.styles.frac",
         "tab": "frac",
         "keys": {
             "wave_amp": {"label": "хвиля: висота", "min": 0.0, "max": 0.03, "step": 0.001},
             "wave_len": {"label": "хвиля: довжина", "min": 0.1, "max": 3.0, "step": 0.05, "pair": True},
             "width_jitter": {"label": "тиск: товщина", "min": 0.0, "max": 0.5, "step": 0.01},
             "density_jitter": {"label": "тиск: чорнило", "min": 0.0, "max": 0.5, "step": 0.01},
             "start_len": {"label": "початок: довжина", "min": 0.0, "max": 0.3, "step": 0.005},
             "start_width": {"label": "початок: товщина", "min": 0.2, "max": 1.5, "step": 0.01},
             "start_density": {"label": "початок: чорнило", "min": 0.2, "max": 1.5, "step": 0.01},
             "end_len": {"label": "кінець: довжина спаду", "min": 0.0, "max": 0.4, "step": 0.005},
             "end_width": {"label": "кінець: товщина", "min": 0.1, "max": 1.5, "step": 0.01},
             "end_density": {"label": "кінець: чорнило", "min": 0.0, "max": 1.5, "step": 0.01},
             "flick_len": {"label": "загин: довжина", "min": 0.0, "max": 0.2, "step": 0.005},
             "flick_deg": {"label": "загин: кут (°)", "min": -45.0, "max": 45.0, "step": 0.5, "pair": True},
         }},
    ],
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
    def __init__(self, setup, cfg: dict | None = None, store: OverridesStore | None = None,
                 config_dir: str | None = None):
        """setup — pipeline.Setup (бібліотека з авто-точками, профілі, растеризатор, конфіги);
        config_dir — куди записувати параметри модулів (типово config/)."""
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
        self.groups = [JoinFields(self.cfg), BearingFields(self.cfg), MetricFields(self.cfg), TopFields(self.cfg),
                       CropFields(self.cfg)]
        self.field_group = {f: g for g in self.groups for f in g.fields}
        self.params = {p["id"]: ConfigParams(p, setup.cfg, config_dir) for p in self.cfg["params"]
                       if ConfigParams.find(setup.cfg, p["config"], p["section"].split(".")) is not None}
        self.tabs = {t["id"]: t for t in self.cfg["param_tabs"]}
        bad = {p.tab for p in self.params.values() if p.tab is not None} - set(self.tabs)
        if bad:
            raise C.ConfigError(f"glyph_edit.params: невідомі вкладки {sorted(bad)} (є: {', '.join(self.tabs)})")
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
        card["params"] = [pid for pid, p in self.params.items() if p.applies_to(b.key)]
        return card

    def point_roles(self, key: str) -> dict | None:
        """Підписи точок для гліфа від провайдерів авто-точок (⑥ корінь: «вихід даху» тощо); None — звичайні."""
        for p in self.lib.anchor_providers:
            roles = p.roles(self.lib, key) if hasattr(p, "roles") else None
            if roles:
                return roles
        return None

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
        saved = self.store.load()
        merged = self.store.merged(saved, out)
        for target in out:                                  # нова рамка → ручні точки під неї (той самий штрих)
            shift_points(self, target, saved, merged, out)
        merged = self.store.merged(saved, out)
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
        ctx, by_key = self.cfg["preview"]["contexts"], self.cfg["preview"]["keys"]
        lines, seen = [], set()
        for gid in gids[: self.cfg["preview"]["max_glyphs"]]:
            key = self.lib.base[gid].key
            if key in seen or ("@" in key and key not in by_key):
                continue
            seen.add(key)
            g = key[2:] if key.startswith("w:") else key
            for t in by_key.get(key) or ctx.get(self._cls(key), ctx["default"]):
                ln = t.replace("{g}", g)
                if ln not in lines:
                    lines.append(ln)
        return lines

    def clean_params(self, params: dict | None) -> dict:
        out = {}
        for pid, vals in (params or {}).items():
            if pid not in self.params:
                raise C.ConfigError(f"невідома група параметрів «{pid}» (є: {', '.join(self.params)})")
            out[pid] = self.params[pid].clean(vals)
        return out

    def save_params(self, params: dict | None) -> dict:
        """Записати параметри модулів у config/*.yaml (усі групи перевіряються до запису)."""
        clean = self.clean_params(params)
        return {pid: self.params[pid].save(vals) for pid, vals in clean.items() if vals}

    def preview(self, changes: dict | None, gids: list[str], text: str | None = None, params: dict | None = None):
        """Прев'ю з НЕзаписаними змінами: вибрані гліфи в рядках-контекстах і у вашому тексті (з'єднання,
        відступи, формули — справжніми модулями); params — незаписані параметри модулів {група: {ключ: число}}.
        Файли не змінюються; бібліотека й конфіги повертаються до збереженого стану."""
        lines = self.preview_lines(gids) + self._text_lines(text)
        return self._render(changes, params, gids, lines, self.cfg["preview"]["step"])

    def tab_info(self) -> list[dict]:
        """Вкладки параметрів для інтерфейсу: назва, групи, рядки прев'ю."""
        return [{"id": t["id"], "title": t["title"], "preview": list(t["preview"]),
                 "groups": [pid for pid, p in self.params.items() if p.tab == t["id"]]} for t in self.tabs.values()]

    def tab_preview(self, tab: str, changes: dict | None = None, params: dict | None = None,
                    text: str | None = None):
        """Прев'ю вкладки параметрів (напр. «Дріб»): її рядки + ваш текст, з НЕзаписаними параметрами й правками
        гліфів. Файли не змінюються."""
        if tab not in self.tabs:
            raise C.ConfigError(f"невідома вкладка «{tab}» (є: {', '.join(self.tabs)})")
        t = self.tabs[tab]
        lines = list(t["preview"]) + self._text_lines(text)
        return self._render(changes, params, [], lines, t.get("step") or self.cfg["preview"]["step"])

    @staticmethod
    def _text_lines(text: str | None) -> list[str]:
        return [ln for ln in (text or "").split("\n") if ln.strip()]

    def _render(self, changes: dict | None, params: dict | None, gids: list[str], lines: list[str], step: float):
        clean = self.clean(changes or {})
        cparams = self.clean_params(params)
        temp = self.store.merged(self.store.load(), clean)
        with ExitStack() as stack:
            for pid, vals in cparams.items():
                stack.enter_context(self.params[pid].temporarily(vals))
            return self._preview(temp, gids, lines, step)

    def _preview(self, temp: dict, gids: list[str], lines: list[str], step: float):
        from ..joins.joiner import Joiner
        from ..pipeline import lines_image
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
            return lines_image(self.S, lines or ["—"], picker=picker, joiner=joiner, seed_key="editor",
                               width=self.cfg["preview"]["width"], step=step, crop=True, bank=True)
        finally:
            self.lib.apply(self.store.load())


def png_bytes(img) -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()

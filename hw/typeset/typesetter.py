"""⑥ Typesetter: формула ($…$) → атоми рядка для верстки.

  * прості символи, слова з банку (M(X), dx, sin …) і прості індекси/степені (x², pᵢ) — як гліфи рядка
    (Piece): відступи, переноси й прев'ю працюють як для тексту;
  * складні конструкції (дріб, корінь, інтеграл з межами, високі дужки, системи) — Compound:
    бокс з гліфами й штрихами, неподільний для переносу, з профілем чорнила для ④ відступів.
Усередині конструкцій ряди символів ставить hlist з тими самими ④ відступами між чорнилом.
Кожна конструкція — окремий клас у builders/ зі своїм розділом config/typeset.yaml.
"""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np

from ..markup.inline import Gap, Piece, _match_math_words, text_items
from ..markup.mathtree import Node, parse_math, protect_text
from ..glyphs.stretch import DEFAULTS as STRETCH_DEFAULTS, StretchedGlyphs
from ..spacing.ink import GlyphInkProfiles
from .attach import InkAttacher
from .box import Box
from .tall import TallGlyphFitter
from .ladder import TallLadder
from .sizing import NaturalSizer
from .span import Entry, InkHeights, OperandSpan
from .builders.base import empty_box, glyph_box
from .handline import STYLE_DEFAULTS
from .builders.bigop import IntBuilder, SubstBuilder, SumBuilder
from .builders.fences import FenceBuilder, autosize
from .builders.frac import FracBuilder
from .builders.scripts import ScriptBuilder
from .builders.sqrt import SqrtBuilder
from .roof import ROOF_DEFAULTS, RoofAnchors, RoofBuilder
from .builders.tables import BoxedBuilder, CasesBuilder
from .ink import extent, profile

# Числа frac — медіани 8 дробів з ваших фото, перевірених вручну (out/stage6/measure, inputs/samples/fraction_labels.yaml)
DEFAULTS = {
    "enabled": True,
    "frac": {
        "style": "stacked",          # stacked — двоповерховий; inline — a/b у рядок
        "bar_h": 0.42,               # висота риски над базовою лінією (кроки) — фото: 0.42 (0.17…0.92)
        "num_gap": 0.105,            # риска → низ чорнила чисельника — фото: 0.105
        "den_gap": 0.045,            # риска → верх чорнила знаменника — фото: 0.044
        "num_scale": 0.85,           # масштаб чисельника/знаменника відносно рядка — фото: висота 0.43/0.36
        "den_scale": 0.8,            #   при ~0.5 у звичайних цифр/літер
        "over_l": -0.065,            # виступ риски за чорнило ліворуч (− — коротша) — фото: −0.065
        "over_r": -0.118,            # праворуч — фото: −0.118 (косі гліфи: риска зсунута ліворуч)
        "min_bar_ratio": 0.75,       # риска не коротша за цю частку ширини чорнила
        "min_bar": 0.35,             # і не коротша за це (кроки) — фото: найкоротша 0.38, медіана 0.44
        "bar_width": 0.04,           # товщина риски (кроки) — фото: 0.035
        "tilt": 0.03,                # нахил риски (вгору праворуч, крок/крок) — фото: 0.048 (−0.03…0.10)
        "tilt_sd": 0.02,             # випадкова зміна нахилу
        "bow_sd": 0.004,             # випадковий прогин посередині (кроки)
        "density": 0.75,             # щільність чорнила риски (ваші штрихи нерівні й блідіші за «повне» чорнило)
        "pad": 0.02,                 # поля боксу ліворуч/праворуч
        "edge_px": None,             # роздільна здатність чисельника/знаменника (ширина краю, px); None — загальна
        "classes": ["SYMBOL", "SYMBOL"],
        "ops_to_bar": True,          # «−»/«+» поруч із дробом — на висоті риски (як на ваших фото: φ(−0,06/σ))
        "ops": "−+±",
    },
    "scripts": {
        "scale": 0.65,               # масштаб степеня/індексу
        "sup_dy": 0.40,              # базова лінія степеня над базовою лінією (кроки × масштаб основи)
        "sub_dy": -0.15,             # індексу
        "gap": 0.01,                 # від чорнила основи (кроки)
        "sup_overlap": 0.03,         # степінь може зайти над основу лівіше за її найправіше чорнило на стільки (кроки)
        "sub_overlap": None,         # індекс під основу; None — без обмеження (може підійти під основу)
        "edge_px": None,            # роздільна здатність дрібних гліфів (ширина краю, px сторінки): більше — м'якше
    },
    "sqrt": {
        "glyph": "√",                # ваш гліф знака кореня
        "bar_clear": 0.03,           # найнижча точка перекладини знака — над чорнилом виразу на стільки
        "roof_over_scripts": True,   # True — дах над усім виразом, разом зі степенями; False — над основними символами
        "script_lift": 0.75,         # степені під коренем нижче (× sup_dy), щоб «²» вмістився без надто високого знака
        "body_anchor": "stroke",     # stroke — вираз впритул до висхідного штриха знака; tip — після точки виходу
        "hook_zone": 0.25,           # верхня частина знака (частка висоти під перекладиною) — гачок, не штрих
        "below": 0.06,               # низ знака під нижнім краєм виразу
        "size": "natural",           # natural — знак як написаний, під високий вираз подовжується лише довгий штрих;
                                     #   fixed — як було (розділ fixed)
        "switch": None,              # natural: пороги драбини «√» → «√@2» (рядки); None — авто (коли «√@2» є в шаблоні)
        "long_stroke": {             # natural: як тягнути довгий штрих (поверх typeset.stretch, glyphs/stretch.py)
            "zones": "single",       #   рядки з одним штрихом (вигнутий штрих «√» — не лише строго прямі ділянки)
            "direction": "along",    #   нові рядки — за напрямком, у якому штрих написаний (не строго вертикально)
            "follow": 0.5,           #   1 — за місцевим вигином (вигин росте разом зі знаком); 0 — за середнім напрямком
            "min_zone": 0.2,         #   коротший довгий штрих (частка висоти чорнила) — варіант не тягнеться
            "end_guard": 0.1,        #   кінці знака (частка висоти) не тягнуться ніколи
            "margin": 0.03,          #   ділянка звужується з кожного боку (частка висоти)
        },
        "texture": {                 # текстура знака «√» (glyph_render.grain.Texture)
            "smooth": None,          #   частка згладжування зерна скану (0 — як є, 1 — повністю; null — авто за збільшенням)
            "noise": 1.6,            #   множник нового дрібного зерна (1.6 → розтягнутий штрих ≈ як літери)
        },
        "fixed": {                   # size: fixed — як було
            "width": 0.85,           #   ширина знака відносно рядка
            "stretch": [0.75, 1.15], #   межі sx/sy знака (зберігати пропорцію вашого «√»)
        },
        "gap": 0.03,                 # знак → вираз
        "pad": 0.03,
        "classes": ["SYMBOL", "SYMBOL"],
    },
    "stretch": dict(STRETCH_DEFAULTS),  # розтягування дужок/∫ лише на прямих ділянках (glyphs/stretch.py)
    "sqrt_roof": dict(ROOF_DEFAULTS),   # дах кореня — окремий елемент (roof/builder.py)
    "ladder": {                      # драбина високих гліфів (ladder.py, sizing.py, span.py) — для size: natural
        "switch_tol": 0.08,          # вищий ступінь — коли потрібно ≥ його природна висота × (1 − switch_tol)
        "stretch_min": 0.04,         # недостача менша за це (кроки) — не тягнути, а поставити по центру
        "stop": "=≈<>≤≥≠+−±,;⇒→",    # де закінчується вираз біля знака (на тому ж рівні формули)
    },
    "int": {
        "size": "natural",           # natural — ваш гліф як написаний, вищий ступінь / розтягування лише за потреби;
                                     #   fixed — як було: висотою fixed.height
        "glyphs": ["∫", "∫@2"],      # ступені драбини, від нижчого до вищого
        "switch": None,              # пороги ступенів (кроки): None — природна висота наступного ступеня
        "grow_with_operand": True,   # True — знак росте під вираз праворуч (дріб у підінтегральному виразі)
        "limits_affect_height": False,   # знак росте, щоб високі межі (дроби) вмістилися одна над одною
        "pad": 0.04,                 # знак виступає за вираз зверху/знизу, коли росте під нього
        "fixed": {"glyphs": ["∫", "∫@2"], "height": 1.05, "width": 0.55},   # лише size: fixed
        "bottom": "glyph",           # низ знака: glyph — за базовою лінією гліфа з редактора (fixed — з поправкою
                                     #   на висоту); число — низ чорнила над базовою лінією рядка (кроки)
        "shift": 0.0,                # зсув знака по висоті (кроки; + — вгору, − — вниз), межі — разом зі знаком
        "limits": "side",            # side — межі праворуч (ваш почерк); over — над/під знаком
        "limit_scale": 0.6,
        "sup_clear": 0.05, "sup_dy": 0.02,   # верхня межа: між чорнилом знака й межі; верх — від верху знака
        "sub_clear": 0.05, "sub_dy": -0.02,  # нижня межа: між чорнилом; низ — від низу знака
        "limit_gap": 0.05,
        "limit_sep": 0.06,           # верхня й нижня межі не ближче (кроки) — розсуваються
        "gap": 0.04,
        "edge_px": None,
        "classes": ["SYMBOL", "SYMBOL"],
        "stretch_mode": "zones",     # zones — тягнути лише прямі ділянки знака; uniform — рівномірно
    },
    "sum": {
        "size": "natural", "glyphs": ["∑"], "switch": None, "grow_with_operand": False, "limits_affect_height": False,
        "pad": 0.04, "fixed": {"glyphs": ["∑"], "height": 0.75, "width": 0.9},
        "bottom": "glyph", "shift": 0.0, "limits": "over", "limit_scale": 0.6,
        "sup_clear": 0.05, "sup_dy": 0.0, "sub_clear": 0.05, "sub_dy": 0.0, "limit_gap": 0.05, "limit_sep": 0.06, "gap": 0.04,
        "edge_px": None, "classes": ["SYMBOL", "SYMBOL"], "stretch_mode": "uniform",
    },
    "subst": {
        "size": "natural", "glyphs": ["|", "|@2"], "switch": None,
        "grow_with_operand": True,   # True — риска росте під вираз ліворуч
        "limits_affect_height": False, "pad": 0.04, "fixed": {"glyphs": ["|@2", "|"], "height": 1.0, "width": 0.25},
        "bottom": "glyph", "shift": 0.0, "limits": "side",
        "limit_scale": 0.6, "sup_clear": 0.05, "sup_dy": 0.0, "sub_clear": 0.05, "sub_dy": 0.0, "limit_gap": 0.05, "limit_sep": 0.06,
        "gap": 0.05, "edge_px": None, "classes": ["CLOSE", "SYMBOL"],
        "stretch_mode": "uniform",   # пряма риска — рівномірно, по всій довжині
    },
    "fences": {
        "size": "natural",           # natural — драбина «(» → «(@2» без стискання; fixed — як було
        "switch": None,              # пороги ступенів (кроки): None — природна висота наступного ступеня
        "shrink": "{}",              # цим дужкам можна зменшуватися (однорядкової «{» у шаблоні немає — лише «{@3»)
        "margin": 0.04,              # дужка виступає за вміст зверху/знизу
        "fixed": {"tall": 0.95, "width": 0.8, "stretch": [0.35, 1.0]},   # лише size: fixed
        "gap": 0.03,
        "stretch_mode": "zones",     # zones — тягнути лише прямі ділянки дужки; uniform — рівномірно
    },
    "cases": {
        "scale": 1.0, "row_step": 0.62, "row_gap": 0.07, "axis": 0.3, "row_center": 0.22, "col_gap": 0.35, "gap": 0.05,
        "edge_px": None,
        "close_bracket": True,       # \bracket і \parts: квадратна дужка з обох боків (як на ваших фото)
    },
    "boxed": {"pad": 0.08, "line_width": 0.035, "density": 0.75},
    "strokes": {                     # штрихи рукою (риска дробу, рамки, стики даху кореня)
        "sources": [{"key": "|@2", "rotate": 90}],   # з яких гліфів брати лінію: лише ваші дворядкові «|»
        "trim": 0.08,
        "blur": 0.3,
        "end_blend": 0.003,          # мінімальне (закінчення робить стиль: end_len/end_width/end_density)
        "styles": {                  # форма лінії за видом (handline.py)
            "frac": dict(STYLE_DEFAULTS),
            "box": dict(STYLE_DEFAULTS, wave_amp=0.005, start_len=0.0, end_len=0.0, flick_len=0.0),
        },
    },
}


class Compound:
    """Складна конструкція як один атом рядка (для ④ відступів і верстки)."""
    math = True
    scale = 1.0
    dy = 0.0

    def __init__(self, box: Box, cls_l: str, cls_r: str, ink_profile, node: Node | None = None):
        self.box, self.cls_l, self.cls_r, self.ink_profile = box, cls_l, cls_r, ink_profile
        self.node = node                 # вузол формули, з якого збудовано (⑥ 6.2c: перенос рве й перебудовує)
        self.key = f"⟨{box.kind}⟩"

    def __repr__(self):
        return f"Compound({self.box.kind}, w={self.box.w:.2f})"


TALL_KINDS = ("frac", "cases", "bracket", "bigop", "sqrt", "subst")


class Typesetter:
    def __init__(self, cfg: dict, lib, picker, spacer, rng: random.Random | None = None, bank: list | None = None):
        self.cfg, self.lib, self.picker, self.spacer = cfg, lib, picker, spacer
        self.rng = rng or random.Random(0)
        self.bank = bank or []
        self.profiles = spacer.profiles or GlyphInkProfiles(lib, spacer.cfg["ink"])
        self.attacher = InkAttacher(spacer.attach_geo, self.profiles)    # межі, степені — за справжнім чорнилом
        self.tall = TallGlyphFitter(lib, StretchedGlyphs(lib, cfg["stretch"]))   # дужки, ∫, | заданої висоти
        self.ladder = TallLadder(lib, cfg["ladder"])                       # ступені «∫» → «∫@2» (size: natural)
        self.sizer = NaturalSizer(self.ladder, self.tall, cfg["ladder"])
        self.spans = OperandSpan(cfg["ladder"])                            # вираз біля знака (його висота)
        self.ink_heights = InkHeights(lib)
        self.classifier = spacer.classifier
        self.missing: set[str] = set()
        roof = RoofBuilder(cfg["sqrt_roof"], RoofAnchors.from_cfg(cfg))
        bs = [FracBuilder(cfg["frac"]), ScriptBuilder(cfg["scripts"]), SqrtBuilder(cfg["sqrt"], roof,
                                                                     StretchedGlyphs(lib, {**cfg["stretch"],
                                                                                           **cfg["sqrt"]["long_stroke"]})),
              IntBuilder(cfg["int"]), SumBuilder(cfg["sum"]), SubstBuilder(cfg["subst"]),
              FenceBuilder(cfg["fences"]), CasesBuilder(cfg["cases"], cfg["fences"]),
              BoxedBuilder(cfg["boxed"])]
        self.builders = {k: b for b in bs for k in b.kinds}
        self._texts: list[str] = []
        self._op_center = self._ink_center(cfg["frac"]["ops"])
        self.sup_dy_factor = 1.0         # множник висоти степенів (корінь тимчасово зменшує)
        self.thickness = None            # ② glyph_render.thickness (компенсація товщини) — задає Setup

    def thick_factor(self, k: float) -> float:
        """Товщина штриха гліфа з масштабом k (відносно рядка) після компенсації ②, частка від нескомпенсованої."""
        t = self.thickness
        if not t or not t["enabled"] or t["strength"] <= 0:
            return 1.0
        k = float(np.clip(k, t["k_min"], t["k_max"]))
        return 1.0 + t["strength"] * (1.0 / k - 1.0)

    def _ink_center(self, keys: str) -> float:
        """Середня висота центру чорнила знаків «−», «+» у бібліотеці (кроки над базовою)."""
        v = []
        for k in keys:
            for r in self.lib.variants(k):
                a = self.lib.alpha(r) > 0.3
                ys = np.nonzero(a.any(1))[0]
                if len(ys):
                    v.append((r.baseline_px - (ys.min() + ys.max()) / 2) / r.step_px)
        return float(np.median(v)) if v else 0.2

    def op_dy(self, scale: float) -> float:
        """Підняти знак до риски дробу: центр його чорнила → висота риски."""
        return (self.cfg["frac"]["bar_h"] - self._op_center) * scale

    def _near_frac(self, seq, i, is_frac) -> bool:
        return (i + 1 < len(seq) and is_frac(seq[i + 1])) or (i > 0 and is_frac(seq[i - 1]))

    # ------------------------------------------------------------- гліфи ----
    def pick(self, key: str, quiet: bool = False):
        r = self.picker.pick(key)
        if r is None and quiet:
            self.picker.missing.discard(key)
        if r is None and not quiet:
            self.missing.add(key)
        return r

    def glyph(self, key: str, scale: float, role: str = "", edge_px=None) -> Box:
        rec = self.pick(key)
        if rec is None:
            return empty_box(self.spacer.cfg["missing_width"] * scale)
        return glyph_box(rec, scale, role, edge_px)

    def wobbly_line(self, x0, x1, y, tilt, tilt_sd, bow_sd, scale, n: int = 9):
        """Пряма рукою: легкий нахил і прогин (кроки, y вгору)."""
        L = x1 - x0
        k = tilt + self.rng.gauss(0.0, tilt_sd)
        bow = self.rng.gauss(0.0, bow_sd) * scale
        t = np.linspace(0.0, 1.0, n)
        ys = y + (t - 0.5) * L * k + bow * (1 - (2 * t - 1) ** 2)
        return tuple(zip((x0 + t * L).tolist(), ys.tolist()))

    # ------------------------------------------------------------- класи ----
    def classes_of(self, node: Node) -> tuple[str, str]:
        if node.kind == "char":
            c = self.classifier.base(node.value)
            return c, c
        if node.kind == "func":
            return "FUNC", "FUNC"
        if node.kind == "group" and node.children:
            return self.classes_of(node.children[0])[0], self.classes_of(node.children[-1])[1]
        b = self.builders.get(node.kind)
        return b.classes(node, self) if b else ("SYMBOL", "SYMBOL")

    # ------------------------------------------------------------ побудова ----
    def build(self, node: Node, scale: float, role: str = "", edge_px=None) -> Box:
        k = node.kind
        if k == "group":
            return self.hlist(node.children, scale, role, edge_px)
        if k == "char":
            return self.glyph(node.value, scale, role, edge_px)
        if k in ("func", "text", "space"):
            return self.hlist([node], scale, role, edge_px)
        b = self.builders.get(k)
        if b is None:
            raise ValueError(f"typeset: невідомий тип вузла {k}")
        return b.build(node, scale, self).tag(role) if role else b.build(node, scale, self)

    def _units(self, nodes, scale, role, edge_px):
        """Вузли ряду → [(Box, клас ліворуч, клас праворуч, ключ, контекст-Piece)]."""
        out = []
        run: list[Piece] = []
        pending: dict = {}

        def flush():
            if not run:
                return
            pieces = _match_math_words(list(run), self.bank)
            keys = [p.key for p in pieces]
            cls = self.classifier.classify(keys)
            for p, c in zip(pieces, cls):
                out.append((self.glyph(p.key, scale * p.scale, role, edge_px), c, c, p.key, p))
            run.clear()
        for nd in autosize(nodes, TALL_KINDS):
            if nd.kind == "char":
                run.append(Piece(nd.value, 1.0, 0.0, True))
            elif nd.kind == "func":
                run.extend(self._func_pieces(nd.value))
            elif nd.kind == "text":
                flush()
                for it in text_items(self._text(nd.value), self.bank):
                    if isinstance(it, Piece):
                        out.append((self.glyph(it.key, scale, role, edge_px), "LETTER", "LETTER", it.key, it))
                    else:
                        out.append((empty_box(self.spacer.cfg["word"] * scale), "SPACE", "SPACE", " ", None))
            elif nd.kind == "space":
                flush()
                out.append((empty_box(float(nd.value) * scale), "SPACE", "SPACE", " ", None))
            else:
                flush()
                cl, cr = self.classes_of(nd)
                side = self._operand_side(nd)
                if side:                                 # знак, що росте під вираз поруч, — у фазі 2
                    pending[len(out)] = (nd, side)
                    out.append((None, cl, cr, f"⟨{nd.kind}⟩", None))
                else:
                    out.append((self.build(nd, scale, role, edge_px), cl, cr, f"⟨{nd.kind}⟩", None))
        flush()
        self._build_signs(out, pending, scale, key_of=lambda u: u[3], extent_of=lambda u: self._box_span(u[0]),
                          build=lambda u, nd: (self.build(nd, scale, role, edge_px), *u[1:]))
        fc = self.cfg["frac"]
        if fc["ops_to_bar"] and fc["style"] == "stacked":
            is_frac = lambda u: u[0].kind == "frac"
            for i, u in enumerate(out):
                if u[3] in fc["ops"] and self._near_frac(out, i, is_frac):
                    lifted = Box(kind="glyph")
                    lifted.add(u[0], 0.0, self.op_dy(scale))
                    out[i] = (lifted, *u[1:])
        return out

    # ------------------------------------------- знаки, що ростуть під вираз ----
    def _operand_side(self, node: Node) -> str | None:
        b = self.builders.get(node.kind)
        return b.operand_side(node, self) if b else None

    def _build_signs(self, items: list, pending: dict, scale: float, key_of, extent_of, build) -> None:
        """Фаза 2 ряду: висота виразу біля кожного знака (span.OperandSpan за вже побудованими сусідами) →
        node.extra["span"] (кроки, масштаб 1: стабільно й при перебудові вузла під час переносу), тоді знак.
        items — ряд (на місці знаків — заглушки); pending — {індекс: (вузол, бік)}."""
        if not pending:
            return
        entries = [Entry(key_of(it), (lambda it=it: extent_of(it)), pending[i][1] if i in pending else None)
                   for i, it in enumerate(items)]
        spans = self.spans.resolve(entries)
        for i, (nd, _) in pending.items():
            sp = spans[i]
            nd.extra["span"] = (sp[0] / scale, sp[1] / scale) if sp is not None else None
            items[i] = build(items[i], nd)

    def _box_span(self, box: Box | None):
        """(низ, верх) справжнього чорнила боксу; порожній — None."""
        if box is None or not box.items:
            return None
        _, _, y0, y1 = self.attacher.extent(box)
        return y0, y1

    @staticmethod
    def _atom_key(a) -> str:
        if isinstance(a, (Piece, Compound)):
            return a.key
        return f"⟨{a.kind}⟩" if isinstance(a, Node) else " "

    def _atom_span(self, a):
        """(низ, верх) атома рядка: Piece — медіана чорнила варіантів (гліф не вибирається), Compound — бокс."""
        if isinstance(a, Compound):
            return self._box_span(a.box)
        if isinstance(a, Piece):
            ih = self.ink_heights.of(a.key)
            return None if ih is None else (ih[0] * a.scale + a.dy, ih[1] * a.scale + a.dy)
        return None

    def _func_pieces(self, name):
        if ("w:" + name) in self.lib.recs or self.lib.resolve("w:" + name):
            return [Piece("w:" + name, 1.0, 0.0, True)]
        return [Piece(ch, 1.0, 0.0, True) for ch in name]

    def _text(self, v):
        if isinstance(v, str) and v.startswith("§") and v.endswith("§"):
            try:
                return self._texts[int(v.strip("§"))]
            except (ValueError, IndexError):
                return v
        return v

    def hlist(self, nodes: list, scale: float, role: str = "", edge_px=None) -> Box:
        """Ряд вузлів по горизонталі; відступи між чорнилом — ④ Spacer (таблиця класів, варіація)."""
        units = self._units(nodes, scale, role, edge_px)
        b = Box(kind="hlist")
        x = 0.0
        prev = None
        for box, cl, cr, key, piece in units:
            if prev is not None and cl != "SPACE" and prev[2] != "SPACE":
                L = profile(prev[0], self.profiles)
                R = profile(box, self.profiles)
                simple = ("glyph", "empty")
                g = self.spacer.gap_profiles(prev[2], cl, prev[3], key, "math", scale, L, R,
                                             compound=prev[0].kind not in simple or box.kind not in simple)
                x = prev_end + g.box
            elif prev is not None:
                x = prev_end
            b.add(box.tag(role) if role else box, x, 0.0)
            prev_end = x + box.w
            prev = (box, cl, cr, key)
        b.w = max(b.w, x + (prev[0].w if prev else 0.0))
        return b

    def inline_frac(self, node, scale) -> Box:
        """frac.style = inline: a/b у рядок (дужки, якщо частина довша за один символ)."""
        wrap = lambda g: ([Node("char", "(")] + g.children + [Node("char", ")")]) if len(g.children) > 1 else g.children
        nodes = wrap(node.children[0]) + [Node("char", "/")] + wrap(node.children[1])
        return self.hlist(nodes, scale)

    # ------------------------------------------------------------ для верстки ----
    def flat_script(self, nd: Node, scale: float, dy: float):
        """Простий індекс/степінь → список Piece (як у рядку), або None, якщо не простий."""
        c = self.cfg["scripts"]
        base = nd.children[0]
        if nd.extra.get("sup") is not None and nd.extra.get("sub") is not None:
            return None                     # степінь і індекс разом — один над одним (ScriptBuilder), а не підряд
        if base.kind == "char":
            out = [Piece(base.value, scale, dy, True)]
        elif base.kind == "func":
            out = [Piece(p.key, scale, dy, True) for p in self._func_pieces(base.value)]
        else:
            return None
        for key, sdy in (("sup", c["sup_dy"]), ("sub", c["sub_dy"])):
            part = nd.extra.get(key)
            if part is None:
                continue
            sub = self._flat(part.children, scale * c["scale"], dy + sdy * scale)
            if sub is None:
                return None
            if sub:                         # до основи — як складний степінь (ScriptBuilder): scripts.gap між чорнилом
                sub[0] = replace(sub[0], attach=c["gap"] * scale,
                                 attach_overlap=self.builders["script"].overlap(key, scale))
            out += sub
        return out

    def _flat(self, nodes, scale, dy):
        out = []
        for nd in nodes:
            if nd.kind == "char":
                out.append(Piece(nd.value, scale, dy, True))
            elif nd.kind == "func":
                out += [Piece(p.key, scale, dy, True) for p in self._func_pieces(nd.value)]
            elif nd.kind == "script":
                s = self.flat_script(nd, scale, dy)
                if s is None:
                    return None
                out += s
            elif nd.kind == "group":
                s = self._flat(nd.children, scale, dy)
                if s is None:
                    return None
                out += s
            else:
                return None
        return out

    def compound(self, nd: Node, box: Box | None = None) -> Compound:
        """Складна конструкція → атом рядка (у рядку формули, а також шматок перенесеної — layout/wrap.py;
        box — уже збудований бокс цього вузла, щоб ширина була рівно та, що виміряна)."""
        box = box if box is not None else self.build(nd, 1.0)
        cl, cr = self.classes_of(nd)
        return Compound(box, cl, cr, profile(box, self.profiles), nd)

    def atoms(self, src: str) -> list:
        """$…$ → атоми рядка: Piece / Gap / Compound."""
        s, self._texts = protect_text(src)
        tree = parse_math(s)
        out: list = []
        run: list = []
        pending: dict = {}

        def flush():
            out.extend(_match_math_words(run, self.bank))
            run.clear()
        edge = self.cfg["scripts"]["edge_px"]
        for nd in autosize(tree.children, TALL_KINDS):
            if nd.kind == "char":
                run.append(Piece(nd.value, 1.0, 0.0, True))
            elif nd.kind == "func":
                run.extend(self._func_pieces(nd.value))
            elif nd.kind == "space":
                flush()
                out.append(Gap(float(nd.value) / max(self.spacer.cfg["word"], 1e-6)))
            elif nd.kind == "text":
                flush()
                out.extend(text_items(self._text(nd.value), self.bank))
            elif nd.kind == "script" and (fl := self.flat_script(nd, 1.0, 0.0)) is not None:
                for p in fl:
                    if p.scale < 1.0 and edge is not None:
                        p.edge_px = edge
                run.extend(fl)
            elif side := self._operand_side(nd):         # знак, що росте під вираз поруч, — у фазі 2
                flush()
                pending[len(out)] = (nd, side)
                out.append(nd)
            else:
                flush()
                out.append(self.compound(nd))
        flush()
        self._build_signs(out, pending, 1.0, key_of=self._atom_key, extent_of=self._atom_span,
                          build=lambda a, nd: self.compound(nd))
        fc = self.cfg["frac"]
        if fc["ops_to_bar"] and fc["style"] == "stacked":
            is_frac = lambda a: isinstance(a, Compound) and a.box.kind == "frac"
            for i, a in enumerate(out):
                if isinstance(a, Piece) and a.key in fc["ops"] and a.dy == 0.0 and self._near_frac(out, i, is_frac):
                    a.dy = self.op_dy(1.0)
        return out

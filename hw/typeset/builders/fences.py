"""⑥ Дужки, що ростуть під вміст: \\left( … \\right) і звичайні ( … ) довкола високого вмісту (дріб тощо).

size (hw/typeset/sizing.py):
  natural — драбина ваших гліфів «(» → «(@2» (так само «[», «|», «{@3»): дужка у своєму розмірі; не накриває
            вміст ± margin — вищий ступінь або розтягування на різницю (stretch_mode zones — лише прямі
            ділянки: засічки «[», закруглення «(» — як написані; uniform — рівномірно). Без стискання (крім shrink).
  fixed   — як було: вміст вищий за fixed.tall — дворядковий гліф, підігнаний під вміст в обидва боки.
"""
from __future__ import annotations

import numpy as np

from ...markup.mathtree import Node
from ..box import Box
from ..ink import extent
from ..sizing import check_size_cfg
from .base import Builder, glyph_box

TALL = {"(": "(@2", ")": ")@2", "[": "[@2", "]": "]@2", "|": "|@2", "{": "{@3", "}": "}@3"}
OPEN, CLOSE = "([{", ")]}"


def autosize(nodes: list, tall_kinds: tuple) -> list:
    """( … ) на одному рівні, всередині яких є висока конструкція → вузол delim (дужки ростуть під вміст)."""
    out, stack = [], []
    for nd in nodes:
        if nd.kind == "char" and nd.value in OPEN:
            stack.append(len(out))
            out.append(nd)
            continue
        if nd.kind == "char" and nd.value in CLOSE and stack:
            i = stack.pop()
            inner = out[i + 1:]
            if any(_has_tall(x, tall_kinds) for x in inner):
                out = out[:i] + [Node("delim", children=[Node("group", children=inner)],
                                      extra=dict(left=out[i].value, right=nd.value, auto=True))]
                continue
        out.append(nd)
    return out


def _has_tall(nd, tall_kinds) -> bool:
    if nd.kind in tall_kinds:
        return True
    if nd.kind in ("group",):
        return any(_has_tall(c, tall_kinds) for c in nd.children)
    return False


class FenceBuilder(Builder):
    kinds = ("delim", "delim_single")
    section = "fences"

    def __init__(self, cfg):
        super().__init__(cfg)
        check_size_cfg(cfg, self.section)
        self.size = cfg.get("size", "natural")

    def fence(self, ch, lo, hi, scale, ts, role):
        """Дужка ch, що накриває висоти [lo, hi] (кроки від базової лінії) → (бокс, dy) або None."""
        if ch in (".", "", None):
            return None
        return self.fence_fixed(ch, lo, hi, scale, ts, role) if self.size == "fixed" else \
            self.fence_natural(ch, lo, hi, scale, ts, role)

    def fence_natural(self, ch, lo, hi, scale, ts, role):
        """natural: ступені «ch», «ch@2», … (лише наявні); дужка у своєму розмірі, вищий ступінь / розтягування —
        лише коли не накриває вміст ± margin. Гліфам з shrink (немає однорядкового, напр. «{» — лише «{@3»)
        дозволено пропорційно зменшитися до вмісту."""
        c = self.cfg
        keys = ts.ladder.family(ch)
        if not keys:                                     # немає жодного ступеня напряму — замінник як у рядку
            rec = ts.pick(ch)
            return (glyph_box(rec, scale, role), 0.0) if rec is not None else None
        fit = ts.sizer.place(ts, keys, scale, (lo, hi), c["margin"] * scale, 0.0, lambda rec: 0.0,
                             c["stretch_mode"], role, c.get("switch"), shrink=ch in c.get("shrink", ""))
        return (fit.box, fit.dy) if fit is not None else None

    def fence_fixed(self, ch, lo, hi, scale, ts, role):
        """fixed (як до драбини): вміст вищий за fixed.tall — дворядковий гліф, підігнаний під вміст ± margin
        (в обидва боки); інакше — звичайна дужка рядка."""
        c, f = self.cfg, self.cfg["fixed"]
        tall = (hi - lo) > f["tall"] * scale
        rec = ts.pick(TALL[ch], quiet=True) if (tall and ch in TALL) else None
        if rec is None:
            rec = ts.pick(ch)
        if rec is None:
            return None
        if not tall:                                     # звичайна дужка — як у рядку
            return glyph_box(rec, scale, role), 0.0
        want_lo, want_hi = lo - c["margin"] * scale, hi + c["margin"] * scale
        sy = ts.tall.natural_sy(rec, want_lo, want_hi)
        sx = float(np.clip(scale * f["width"], sy * f["stretch"][0], sy * f["stretch"][1]))
        return ts.tall.fit(rec, want_lo, want_hi, sx, c["stretch_mode"], role)

    def build(self, node, scale, ts):
        c = self.cfg
        if node.kind == "delim_single":                  # \Big( — звичайна дужка рядка
            rec = ts.pick(node.value) if node.value not in (".", "", None) else None
            return glyph_box(rec, scale, "fence") if rec is not None else Box(kind="empty")
        body = ts.hlist(node.children[0].children, scale, "")
        bx0, bx1, by0, by1 = extent(body, ts.profiles) if body.items else (0.0, body.w, 0.0, 0.5 * scale)
        if self.size == "fixed":                         # fixed: вміст не нижчий за рядок (дужка не дрібніша)
            lo, hi = min(by0, -0.05 * scale), max(by1, 0.55 * scale)
        else:                                            # natural: дрібнішою за свій розмір дужка й так не буде
            lo, hi = by0, by1
        b = Box(kind="delim")
        x = 0.0
        L = self.fence(node.extra.get("left"), lo, hi, scale, ts, "fence")
        if L:
            b.add(L[0], 0.0, L[1])
            lx1 = extent(L[0], ts.profiles)[1]
            x = lx1 + c["gap"] * scale
        b.add(body, x - bx0, 0.0)
        x = x - bx0 + bx1 + c["gap"] * scale
        R = self.fence(node.extra.get("right"), lo, hi, scale, ts, "fence")
        if R:
            rx0 = extent(R[0], ts.profiles)[0]
            b.add(R[0], x - rx0, R[1])
        return b

    def classes(self, node, ts):
        if node.kind == "delim_single":
            return ("OPEN", "OPEN") if node.value in OPEN else ("CLOSE", "CLOSE")
        return ("OPEN" if node.extra.get("left") not in (".", None) else "SYMBOL",
                "CLOSE" if node.extra.get("right") not in (".", None) else "SYMBOL")

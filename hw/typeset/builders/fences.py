"""⑥ Дужки, що ростуть під вміст: \\left( … \\right) і звичайні ( … ) довкола високого вмісту (дріб тощо).

Невисокий вміст — звичайні гліфи рядка. Високий (h + d > tall) — ваші дворядкові гліфи «(@2», «)@2»,
«[@2», «]@2», «|@2», «{@3», розтягнуті по висоті під вміст ± margin (ширина — як написано, у межах stretch).
Немає дворядкового — звичайний гліф, розтягнутий.
"""
from __future__ import annotations

import numpy as np

from ...markup.mathtree import Node
from ..box import Box
from ..ink import extent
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

    def fence(self, ch, lo, hi, scale, ts, role):
        """Дужка ch, що накриває висоти [lo, hi] (кроки від базової лінії)."""
        c = self.cfg
        if ch in (".", "", None):
            return None
        tall = (hi - lo) > c["tall"] * scale
        rec = ts.pick(TALL[ch], quiet=True) if (tall and ch in TALL) else None
        if rec is None:
            rec = ts.pick(ch)
        if rec is None:
            return None
        a = ts.lib.alpha(rec) > 0.3
        rows = np.nonzero(a.any(1))[0]
        st = rec.step_px
        top, bot = (rec.baseline_px - rows.min()) / st, (rec.baseline_px - rows.max() - 1) / st
        want_lo, want_hi = lo - c["margin"] * scale, hi + c["margin"] * scale
        if not tall:                                     # звичайна дужка — як у рядку
            return glyph_box(rec, scale, role), 0.0
        sy = (want_hi - want_lo) / max(top - bot, 1e-3)
        sx = float(np.clip(scale * c["width"], sy * c["stretch"][0], sy * c["stretch"][1]))
        return glyph_box(rec, sx, role, sy=sy), want_lo - bot * sy

    def build(self, node, scale, ts):
        c = self.cfg
        if node.kind == "delim_single":
            g = self.fence(node.value, -0.1 * scale, 0.7 * scale, scale, ts, "fence")
            return g[0] if g else Box(kind="empty")
        body = ts.hlist(node.children[0].children, scale, "")
        bx0, bx1, by0, by1 = extent(body, ts.profiles) if body.items else (0.0, body.w, 0.0, 0.5 * scale)
        lo, hi = min(by0, -0.05 * scale), max(by1, 0.55 * scale)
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

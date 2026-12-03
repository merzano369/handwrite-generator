"""Тести: степінь не стає над основою (scripts.sup_overlap → InkGeometry.box_gap(overlap)).

Причина, яку закриваємо: у «sin²t» єдина спільна по висоті смуга чорнила «sin» і «²» — крапка над «i»,
тож за самим профілем «²» приставлявся до крапки й ставав над «n». Тепер чорнило степеня не заходить лівіше
за найправіше чорнило основи (по всій висоті) більше ніж на sup_overlap.

Проміжки міряються незалежно від коду верстки — прямо з альфи гліфів (pixel_rows з test_attach_stretch).
"""
from __future__ import annotations

import pytest

from hw.markup.mathtree import parse_math
from test_attach_stretch import S, flat_item, layout_line, make_ts, pixel_rows  # noqa: F401 (S — фікстура)

EPS = 0.012                      # похибка пікселізації (кроки), як у test_attach_stretch
SEEDS = range(5)


def rows(S, items):
    return pixel_rows(S, items, S.spacer.cfg["ink"]["threshold"])


def extent_gap(S, base_items, sup_items) -> float:
    """Від найправішого чорнила основи (по всій висоті) до найлівішого чорнила степеня; < 0 — нахлест."""
    return rows(S, sup_items)[:, 2].min() - rows(S, base_items)[:, 3].max()


def script_box(ts, src):
    """Степінь через ScriptBuilder (так, як у дробі чи під коренем)."""
    nd = parse_math(src).children[0]
    assert nd.kind == "script"
    return ts.build(nd, 1.0)


BASES = [r"\sin^2", r"\arcsin^2", r"\lim^2", "i^2", "x^2", "f^2"]


@pytest.mark.parametrize("src", BASES)
def test_box_sup_not_over_base(S, src):
    gap = S.cfg["typeset"]["scripts"]["gap"]
    for seed in SEEDS:
        ts = make_ts(S, seed)
        ov = ts.cfg["scripts"]["sup_overlap"]
        b = script_box(ts, src)
        base = [i for i in b.glyphs() if i.role == ""]
        d = extent_gap(S, base, b.glyphs("sup"))
        assert d >= -ov - EPS, f"{src} seed {seed}: степінь зайшов над основу на {-d:.3f}"
        assert d <= gap + 0.03 + EPS, f"{src} seed {seed}: степінь відсунуто задалеко ({d:.3f})"


def test_box_sup_overlap_is_configurable(S):
    """sup_overlap справді керує: 0 — ні кроку над основу; null — давня поведінка, коли «²» стоїть над «sin»."""
    worst_off, worst_zero = 0.0, 0.0
    for seed in SEEDS:
        for ov, acc in ((None, "off"), (0.0, "zero")):
            ts = make_ts(S, seed, scripts__sup_overlap=ov)
            b = script_box(ts, r"\sin^2")
            d = extent_gap(S, [i for i in b.glyphs() if i.role == ""], b.glyphs("sup"))
            if acc == "off":
                worst_off = min(worst_off, d)
            else:
                worst_zero = min(worst_zero, d)
    assert worst_zero >= -EPS
    assert worst_off < -0.15, "без обмеження «²» мав би стати над «sin» (інакше тест нічого не перевіряє)"


@pytest.mark.parametrize("seed", SEEDS)
def test_flat_sup_not_over_base_and_next_letter_after(S, seed):
    """У рядку (flat_script → Piece.attach_overlap → Spacer): «²» праворуч від «sin», а «t» не підлазить під «sin»."""
    pl, st = layout_line(S, r"$\sin^2t$", seed=seed)
    g = [p for p in pl if p.box.rec is not None]
    assert [p.box.piece.key for p in g] == ["w:sin", "2", "t"]
    ov = S.cfg["typeset"]["scripts"]["sup_overlap"]
    assert g[1].box.piece.attach_overlap == pytest.approx(ov * g[0].box.piece.scale)
    base, sup, nxt = ([flat_item(p, st)] for p in g)
    assert extent_gap(S, base, sup) >= -ov - EPS
    assert extent_gap(S, base, nxt) >= 0.0


def test_sub_still_may_tuck_under_base(S):
    """Індекс без обмеження (sub_overlap: null): поведінка як раніше — рівно та, що без overlap."""
    ts = make_ts(S, 2)
    assert ts.cfg["scripts"]["sub_overlap"] is None
    assert ts.builders["script"].overlap("sub", 1.0) is None

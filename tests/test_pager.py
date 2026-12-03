"""Тести 6.2b: розрив задач між сторінками (layout/pager.py).

Правила перевіряються двічі: на синтетичних слідах (чиста логіка) і на справжній верстці (малі сторінки, де розрив
гарантовано потрапляє в потрібне місце). Кожен випадок має контроль: без правила порушення справді є.
"""
from __future__ import annotations

import copy
import os
import random

import pytest

from hw.background.geom import FlatGeom
from hw.core.config import ROOT
from hw.glyphs.library import VariantPicker
from hw.layout import simple as LS
from hw.layout.audit import audit_page
from hw.layout.collide import InkChecker
from hw.layout.pager import ConditionRule, TaskLine, TaskPager, TaskTrace, WidowRule, mark_condition
from hw.pipeline import Setup, collect


# ------------------------------------------------------------ синтетичні сліди ----
def trace(rows, fresh=False, prefixes=("Знайти", "Дано")):
    """rows: [(текст, [(сторінка, лінія), …])]."""
    t = TaskTrace([TaskLine(i, txt, sp) for i, (txt, sp) in enumerate(rows)], fresh)
    mark_condition(t.lines, prefixes)
    return t


def test_condition_block_marking():
    t = trace([("12. умова", [(1, 0)]), ("@center Знайти: x", [(1, 1)]), ("розв'язок", [(1, 2)]),
               ("Знайти ще раз", [(1, 3)])])
    assert [ln.condition for ln in t.lines] == [True, True, False, False]     # лише одразу після першого


def test_condition_rule():
    r = ConditionRule(2)
    one = trace([("1. у", [(1, 24)]), ("Знайти", [(1, 25)]), ("a", [(1, 26)]), ("b", [(2, 0)]), ("c", [(2, 1)])])
    assert r.violation(one) == 0                                         # під умовою лише 1 рядок → з нової
    two = trace([("1. у", [(1, 23)]), ("a", [(1, 24)]), ("b", [(1, 26)]), ("c", [(2, 0)])])
    assert r.violation(two) is None                                      # 2 рядки під умовою — можна рвати
    split = trace([("1. у", [(1, 26)]), ("Знайти", [(2, 0)]), ("a", [(2, 1)]), ("b", [(2, 2)])])
    assert r.violation(split) == 0                                       # умова сама розірвана
    assert r.violation(trace([("1. у", [(1, 26)]), ("a", [(2, 0)])], fresh=True)) is None   # свіжа сторінка
    assert r.violation(trace([("1. у", [(1, 3)]), ("a", [(1, 4)])])) is None                # одна сторінка
    short = trace([("1. у", [(1, 25)]), ("a", [(1, 26)]), ("b", [(2, 0)])])
    assert r.violation(short) == 0                                       # під умовою 1 рядок, а треба 2 → з нової
    assert ConditionRule(2).violation(trace([("1. у", [(1, 26)]), ("a", [(2, 0)])])) == 0   # єдиний — на іншій


def test_widow_rule():
    r = WidowRule()
    w = trace([("1. у", [(1, 20)]), ("a", [(1, 22)]), ("b", [(1, 26)]), ("відп", [(2, 0)])])
    assert r.violation(w) == 2                                           # розрив перед передостаннім
    assert r.violation(trace([("1. у", [(1, 20)]), ("a", [(1, 26)]), ("b", [(2, 0)]), ("в", [(2, 1)])])) is None
    wrapped = trace([("1. у", [(1, 20)]), ("a", [(1, 24)]), ("довга відп", [(1, 26), (2, 0)])])
    assert r.violation(wrapped) is None                                  # відповідь сама переходить — не вдова
    assert r.violation(trace([("1. у", [(1, 2)]), ("в", [(1, 3)])])) is None


# --------------------------------------------------------------- справжня верстка ----
@pytest.fixture(scope="module")
def S():
    return Setup(11)


# без хвостів і високих літер: між цими рядками налазити нічому (лінія за лінією)
PLAIN = ["мама", "ми нема", "сон", "нема сам", "мене нема", "сам сон", "мами нема", "ось сон", "нема"]


def fresh_layout(S, cfg, g, check=True, wrapper=None):
    """Верстка зі СВОЇМИ генераторами випадковості (варіанти, відступи, з'єднання, формули) — відтворювано:
    дві верстки тих самих задач у тесті кладуть гліфи однаково. wrapper — ⑥ 6.2c перенос формул (test_wrap)."""
    from hw.joins.joiner import Joiner
    from hw.spacing.spacer import Spacer
    picker = VariantPicker(S.lib, random.Random(3))
    spacer = Spacer(S.cfg["spacing"], random.Random(3), profiles=S.spacer.profiles)
    joiner = Joiner(S.cfg["joins"], random.Random(3))
    ts = S.make_typesetter(picker, spacer, "t-pager")
    ch = InkChecker(cfg["collide"], S.lib, S.spacer.profiles, 1.0, S.joins) if check else None
    return LS.Layout(picker, spacer, cfg, {"odd": g, "even": g}, S.lib.bank_words(), joiner, ts, ch, wrapper)


def compose(S, tasks, n=6, pager=True, check=True, **pc):
    g = FlatGeom(2400, 160 + n * 100, 100, 150, n, 60, 2340)
    cfg = copy.deepcopy(S.cfg["layout"])
    cfg.update(header_title="", header_margin="")
    L = fresh_layout(S, cfg, g, check)
    P = TaskPager(dict(cfg["pages"], **pc)) if pager else None
    traces = []
    for k, lines in enumerate(tasks):
        if P is not None:
            traces.append(P.add_task(L, lines, first=(k == 0)))
        else:
            L.add_task(lines, first=(k == 0))
    return L, P, traces


def where(L, word_count=None):
    """[(сторінка, лінія)] усіх зайнятих ліній, по порядку."""
    return sorted({(p.number, pl.line) for p in L.pages for pl in p.placed})


def test_condition_not_orphaned_on_layout(S):
    """Сторінка 6 ліній: задача 1 — 3 рядки (лінії 0–2), порожня лінія, задача 2: умова + «Знайти» на 4–5,
    розв'язок — уже на наступній. Правило: уся задача 2 — з нової сторінки."""
    t1 = PLAIN[:3]
    t2 = ["2. сон нема", "Знайти: мама", "ми нема", "сон", "вона"]
    L0, _, _ = compose(S, [t1, t2], pager=False)
    assert [ln for pg, ln in where(L0) if pg == 1] == [0, 1, 2, 4, 5]          # контроль: умова внизу сама
    L, P, tr = compose(S, [t1, t2], min_lines_after_condition=2)
    assert [ln for pg, ln in where(L) if pg == 1] == [0, 1, 2]
    assert tr[1].lines[0].page == 2 and tr[1].lines[1].page == 2
    assert P.log and P.log[0][1] == "ConditionRule"


def test_condition_min_zero_stays_on_page(S):
    """min_lines_after_condition = 0 (рішення автора 2026-12-01): умова лишається внизу сторінки, хоч під нею й немає
    рядків розв'язку; розв'язок — на наступній. Ціла умова не рветься."""
    t1 = PLAIN[:3]
    t2 = ["2. сон нема", "Знайти: мама", "ми нема", "сон", "вона"]
    L, P, tr = compose(S, [t1, t2], min_lines_after_condition=0)
    assert [ln for pg, ln in where(L) if pg == 1] == [0, 1, 2, 4, 5]          # як без правила: умова внизу
    assert tr[1].lines[2].page == 2 and not P.log
    t3 = ["2. сон нема", "Знайти: мама", "ми нема"]                            # умова з 2 ліній, а місця — 1
    L, P, tr = compose(S, [PLAIN[:4], t3], min_lines_after_condition=0)
    assert tr[1].lines[0].page == tr[1].lines[1].page == 2                     # розірвалась би — уся з нової


def test_condition_with_two_lines_may_split(S):
    """Під умовою вміщуються 2 рядки розв'язку — задача рветься як звичайно (окремого правила коротких задач немає)."""
    t1 = PLAIN[:1]
    t2 = ["2. сон нема", "ми нема", "сон", "вона", "мама", "нема"]               # умова на 2, розв'язок 3–5, далі — 2-а
    L, P, tr = compose(S, [t1, t2])
    assert tr[1].lines[0].page == 1 and sum(1 for ln in tr[1].lines[1:] if ln.page == 1) >= 2
    assert not P.log


def test_widow_answer_not_alone(S):
    """7 рядків на сторінці з 6 ліній: відповідь сама на 2-й сторінці → передостанній рядок переходить разом із нею."""
    task = ["1. мама"] + PLAIN[1:7]
    L0, _, tr0 = compose(S, [task], pager=False)
    assert [ln for pg, ln in where(L0) if pg == 2] == [0]                       # контроль: вдова
    L, P, tr = compose(S, [task])
    assert [ln for pg, ln in where(L) if pg == 2] == [0, 1]
    assert P.log and P.log[0][1] == "WidowRule"
    L2, _, _ = compose(S, [task], no_widow=False)
    assert [ln for pg, ln in where(L2) if pg == 2] == [0]                       # вимкнено — як було


def test_widow_fix_respects_condition_rule(S):
    """Задача з умови й відповіді: відповідь сама на новій сторінці — перенос передостаннього (= умови) робить усю
    задачу новою сторінкою; жодне правило не порушене."""
    t1 = PLAIN[:4]                                                               # лінії 0–3, порожня 4
    t2 = ["2. сон", "мама"]                                                      # умова на 5, відповідь — на 2-й
    L, P, tr = compose(S, [t1, t2])
    assert tr[1].lines[0].page == tr[1].lines[1].page == 2
    for rule in (ConditionRule(2), WidowRule()):
        assert rule.violation(tr[1]) is None


def test_task_longer_than_page_terminates(S):
    """Задача довша за сторінку з самого верху: правила не зациклюються, усі рядки на місці."""
    task = ["1. мама"] + PLAIN * 2
    L, P, tr = compose(S, [task], n=5)
    assert len(tr[0].lines) == len(task)
    assert len(P.log) <= P.cfg["max_retries"]


def test_rollback_keeps_collision_state(S):
    """Після відкату й повтору верстка чиста за незалежною перевіркою (відбитки перевірки зіткнень відкочено)."""
    t1 = ["у у у у у у", "Б Б Б Б Б Б", r"$\frac{1}{2}\frac{1}{2}$"]
    t2 = ["2. у у у у", "Знайти: Б Б Б", r"$\frac{3}{4}$", "сон"]
    L, P, tr = compose(S, [t1, t2], n=7)
    xh = InkChecker(S.cfg["layout"]["collide"], S.lib, S.spacer.profiles, 1.0).x_height
    for page in L.pages:
        r = audit_page(page, S.raster, 1.0, xh, S.joins, S.typeset, band=S.cfg["layout"]["collide"]["min_gap"])
        assert not r.clashes, (page.number, r.clashes)


def test_pager_without_rules_changes_nothing(S):
    """Модуль замінний: TaskPager без правил кладе все рівно так само, як Layout.add_task."""
    tasks = [["1. у у у Б"] + PLAIN[:5], ["2. сон", "Знайти: мама"] + PLAIN[3:8]]

    def placed(L):
        return [(p.number, pl.line, round(pl.x, 3), getattr(pl.box.piece, "key", "")) for p in L.pages for pl in p.placed]
    L0, _, _ = compose(S, tasks, pager=False)
    g = FlatGeom(2400, 760, 100, 150, 6, 60, 2340)
    cfg = copy.deepcopy(S.cfg["layout"])
    cfg.update(header_title="", header_margin="")
    L1 = fresh_layout(S, cfg, g)
    P = TaskPager(cfg["pages"], rules=[])
    for k, t in enumerate(tasks):
        P.add_task(L1, t, first=(k == 0))
    assert placed(L1) == placed(L0)


def test_pages_switch(S):
    assert S.make_pager() is not None
    assert Setup(11, sets=["layout.pages.enabled=false"]).make_pager() is None


# ------------------------------------------------------------ сторінки розв'язків ----
def test_solution_tasks_obey_rules():
    """solutions/: кожна задача — умова разом із ≥ 2 рядками розв'язку (або з нової сторінки), без вдови.
    Контроль: без модуля сторінок хоча б одна задача порушувала правило (умова 17-ї — сама внизу сторінки)."""
    files = collect([os.path.join(ROOT, "solutions")])

    def traces(sets):
        S = Setup(42, sets=sets)
        P = S.make_pager() or TaskPager(S.cfg["layout"]["pages"], rules=[])
        L = LS.Layout(S.picker, S.spacer, S.cfg["layout"], S.geoms(), S.lib.bank_words(), S.joiner, S.typesetter,
                      S.make_checker())
        out = []
        for k, f in enumerate(files):
            with open(f, encoding="utf-8") as fh:
                out.append(P.add_task(L, fh.read().strip("\n").split("\n"), first=(k == 0)))
        return out
    rules = (ConditionRule(2), WidowRule())
    on = traces(["layout.pages.min_lines_after_condition=2"])      # механізм на справжніх задачах — із суворим 2
    assert all(r.violation(t) is None for t in on for r in rules)
    cfg0 = Setup(42).cfg["layout"]["pages"]                          # як у конфігу (автор: 0)
    assert all(r.violation(t) is None for t in traces([])
               for r in (ConditionRule(cfg0["min_lines_after_condition"]), WidowRule()))
    off = traces(["layout.pages.enabled=false"])
    assert any(r.violation(t) is not None for t in off for r in rules)

"""⑥ 6.2b Розрив задач між сторінками (python-модуль замінний: compose(..., pager=None) — як без нього).

Задача (файл розмітки) верстається як звичайно (з перевіркою зіткнень 6.2a), а слід TaskTrace — які сторінки й лінії
зайняв кожен рядок файлу — перевіряють правила (PageRule). Якщо правило порушене, воно каже, ПЕРЕД яким рядком
почати нову сторінку; верстка задачі відкочується (Layout.snapshot / restore) і повторюється з цим розривом.
Повтори обмежені (max_retries); розрив, який уже пробували, вдруге не пропонується — без зациклення.

Правила (рядок = рядок файлу, тобто крок розв'язку; висока формула на кілька ліній — теж один рядок):
  ConditionRule — умова (перший рядок + одразу за ним рядки, що починаються з condition_prefixes: «Знайти», «Дано»)
                  не лишається внизу сторінки сама: під нею на тій самій сторінці має бути щонайменше
                  min_lines_after_condition рядків розв'язку, інакше вся задача — з нової сторінки;
  WidowRule     — на новій сторінці не лишається сам останній рядок задачі (відповідь): разом із ним переноситься
                  й передостанній.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DEFAULTS = {
    "enabled": True,
    "min_lines_after_condition": 2,   # рядків розв'язку під умовою на тій самій сторінці (інакше задача — з нової)
    "condition_prefixes": ["Знайти", "Дано"],   # рядки одразу після першого, що належать до умови
    "no_widow": True,                 # останній рядок задачі не лишається сам на новій сторінці
    "max_retries": 3,                 # скільки разів переверстати задачу з новим розривом
}

_DIRECTIVE = re.compile(r"^(@\w+(\([^)]*\))?\s+)+")


@dataclass
class TaskLine:
    idx: int                          # номер рядка у файлі задачі
    text: str
    spans: list                       # [(сторінка, лінія)] фізичних ліній
    condition: bool = False           # належить до умови

    @property
    def page(self) -> int:
        """Сторінка, де рядок починається."""
        return self.spans[0][0]

    @property
    def pages(self) -> set:
        return {p for p, _ in self.spans}


@dataclass
class TaskTrace:
    lines: list = field(default_factory=list)
    fresh_start: bool = False         # задача почалася на свіжій сторінці — розрив перед нею нічого не дасть

    @property
    def pages(self) -> list:
        return sorted({p for ln in self.lines for p in ln.pages})


def mark_condition(lines: list[TaskLine], prefixes) -> None:
    """Перший рядок і одразу за ним рядки з префіксами (без директив @center тощо) — умова."""
    for k, ln in enumerate(lines):
        bare = _DIRECTIVE.sub("", ln.text.strip())
        ln.condition = k == 0 or (all(p.condition for p in lines[:k]) and bare.startswith(tuple(prefixes)))


class PageRule:
    """Правило розриву: violation(слід) → номер рядка файлу, ПЕРЕД яким почати нову сторінку; None — усе гаразд."""

    def violation(self, trace: TaskTrace) -> int | None:
        raise NotImplementedError


class ConditionRule(PageRule):
    def __init__(self, min_lines: int):
        self.min_lines = int(min_lines)

    def violation(self, trace: TaskTrace) -> int | None:
        if trace.fresh_start or len(trace.pages) < 2 or not trace.lines:
            return None
        first = trace.lines[0]
        cond = [ln for ln in trace.lines if ln.condition]
        sol = [ln for ln in trace.lines if not ln.condition]
        p0 = first.page
        if any(ln.pages != {p0} for ln in cond):              # сама умова розірвана між сторінками
            return first.idx
        on_p0 = sum(1 for ln in sol if ln.page == p0)
        if on_p0 < min(self.min_lines, len(sol)):
            return first.idx
        return None


class WidowRule(PageRule):
    def violation(self, trace: TaskTrace) -> int | None:
        if len(trace.pages) < 2 or len(trace.lines) < 2:
            return None
        last = trace.lines[-1]
        pl = trace.pages[-1]
        on_last = [ln for ln in trace.lines if pl in ln.pages]
        if on_last == [last] and last.pages == {pl}:          # на останній сторінці — лише ціла відповідь
            return trace.lines[-2].idx
        return None


class TaskPager:
    """Верстка задачі з правилами розриву сторінок."""

    def __init__(self, cfg: dict | None = None, rules: list[PageRule] | None = None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        if rules is None:
            rules = [ConditionRule(self.cfg["min_lines_after_condition"])]
            if self.cfg["no_widow"]:
                rules.append(WidowRule())
        self.rules = rules
        self.log: list[tuple] = []    # (перший рядок задачі, правило, перед яким рядком розрив) — для звіту й тестів

    def _lay(self, layout, lines: list[str], breaks: set) -> TaskTrace:
        trace = TaskTrace()
        pages_before = len(layout.pages)
        fresh = layout.page_is_fresh()
        for idx, raw in enumerate(lines):
            if idx in breaks:
                layout.page_break()
            spans = layout.add_task_line(raw)
            if spans:
                if not trace.lines:                    # почалася на свіжій або новій сторінці
                    trace.fresh_start = fresh or idx in breaks or spans[0][0] > pages_before
                trace.lines.append(TaskLine(idx, raw, spans))
        mark_condition(trace.lines, self.cfg["condition_prefixes"])
        return trace

    def add_task(self, layout, lines: list[str], first: bool) -> TaskTrace:
        layout.start_task(first)
        state = layout.snapshot()
        breaks: set = set()
        trace = self._lay(layout, lines, breaks)
        for _ in range(int(self.cfg["max_retries"])):
            hit = next(((r, b) for r in self.rules for b in [r.violation(trace)] if b is not None and b not in breaks),
                       None)
            if hit is None:
                break
            rule, b = hit
            self.log.append((lines[0][:40] if lines else "", type(rule).__name__, b))
            layout.restore(state)
            breaks.add(b)
            trace = self._lay(layout, lines, breaks)
        return trace

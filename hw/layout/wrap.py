"""⑥ 6.2c Перенос довгих формул: де можна рвати рядок і як рвати дріб та дужки, що не влазять.

Правило автора: формула пишеться, доки не впреться в край; тоді — перенос на останньому знаку, що ще влазить
(= ≈ ≠ + − · × ⇒), і цей знак повторюється на початку нової лінії.

  BreakPolicy    — після яких знаків рядка можна переносити (замість зашитого списку у верстці); «+»/«−»,
                   підняті до риски дробу, — теж точки переносу; степені й індекси — ні.
  FracSplitter   — дріб, що не влазить: чисельник і знаменник рвуться кожен на своїх знаках; кожен шматок — частина
                   чисельника над рискою й частина знаменника під нею. Коротка частина (один шматок) — над/під
                   найдовшою рискою, довгі обидві — шматки парами по порядку.
  DelimSplitter  — дужки (\\left( … \\right), а також ( … ) довкола дробу): «(» з початком на першій лінії, «)» (і
                   степінь) — після останнього шматка; висота кожної дужки — за вмістом її лінії.
  FormulaWrapper — усе разом для верстки (Layout.wrapper): breaks / repeat / split.
Корінь та інші конструкції не рвуться. Модуль замінний: Layout(wrapper=None) — як без нього.
"""
from __future__ import annotations

from dataclasses import replace
from ..markup.inline import Piece
from ..markup.mathtree import Node

DEFAULTS = {
    "enabled": True,
    "signs": "=≈≠+−·×⇒",         # після цих знаків можна переносити
    "repeat_sign": True,         # знак переносу — ще раз на початку нової лінії
    "split": {"frac": True, "delim": True},   # які конструкції рвати, коли не влазять
    "min_head": 0.5,             # перший шматок не вужчий за стільки (кроки): інакше конструкція — з нової лінії
    "full_margin": 0.02,         # запас від ширини повної лінії для наступних шматків (частка)
}


class BreakPolicy:
    """Точки переносу: знак із signs у формулі на рівні рядка (масштаб 1); степені/індекси (масштаб < 1) — ні."""

    def __init__(self, cfg: dict):
        self.signs = set(cfg["signs"])
        self.repeat_sign = bool(cfg["repeat_sign"])

    def breaks(self, it) -> bool:
        return isinstance(it, Piece) and it.math and it.key in self.signs and it.scale == 1.0

    def repeat(self, sign: Piece) -> Piece | None:
        """Знак на початку нової лінії — така сама копія (з тим самим підйомом до риски дробу)."""
        return replace(sign, attach=None) if self.repeat_sign else None

    # ---------------------------------------------------------- у вузлах ----
    def node_breaks(self, nd: Node) -> bool:
        return nd.kind == "char" and nd.value in self.signs

    def segments(self, nodes: list) -> list[list]:
        """Ряд вузлів → сегменти, кожен закінчується знаком переносу (останній — як вийде)."""
        out, cur = [], []
        for nd in nodes:
            cur.append(nd)
            if self.node_breaks(nd):
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        return out

    def lead(self, chunk: list) -> list:
        """Початок наступного шматка: повтор знака, яким закінчився цей (або нічого)."""
        if self.repeat_sign and chunk and self.node_breaks(chunk[-1]):
            return [Node("char", chunk[-1].value)]
        return []


class Chunker:
    """Жадібно складає сегменти в шматки: перший — у залишок лінії, наступні — у повну лінію."""

    def __init__(self, policy: BreakPolicy):
        self.policy = policy

    def chunks(self, segs: list, widths, measure) -> list[list] | None:
        """widths(k) — ширина k-ї лінії (кроки), measure(вузли) — ширина шматка. None — у залишок лінії не влазить
        жоден сегмент (тоді конструкція переходить на нову лінію цілою). Сегмент, ширший за повну лінію, лишається
        як є — верстка попередить."""
        out: list[list] = []
        cur: list = []
        for seg in segs:
            k = len(out)
            lead = self.policy.lead(out[-1]) if out else []
            if measure(cur + seg) <= widths(k):
                cur = cur + seg
            elif cur == lead:                      # шматок ще порожній — сегмент не влазить навіть сам
                if k == 0:
                    return None
                cur = cur + seg
            else:
                out.append(cur)
                cur = self.policy.lead(cur) + seg
        if cur:
            out.append(cur)
        return out


class BlockSplitter:
    """Інтерфейс: рве конструкцію на шматки. split → [вузли шматків] або None (не рветься / нема що рвати)."""
    name = ""

    def __init__(self, policy: BreakPolicy):
        self.policy = policy
        self.chunker = Chunker(policy)

    def accepts(self, nd: Node) -> bool:
        raise NotImplementedError

    def split(self, nd: Node, widths, measure_node) -> list[Node] | None:
        raise NotImplementedError


class FracSplitter(BlockSplitter):
    name = "frac"

    def accepts(self, nd):
        return nd.kind == "frac" and len(nd.children) == 2

    @staticmethod
    def frac(num: list, den: list) -> Node:
        return Node("frac", children=[Node("group", children=list(num)), Node("group", children=list(den))])

    def split(self, nd, widths, measure_node):
        num, den = nd.children[0].children, nd.children[1].children
        ns, ds = self.policy.segments(num), self.policy.segments(den)
        if len(ns) < 2 and len(ds) < 2:
            return None
        nch = self.chunker.chunks(ns, widths, lambda v: measure_node(self.frac(v, [])))
        dch = self.chunker.chunks(ds, widths, lambda v: measure_node(self.frac([], v)))
        if nch is None or dch is None or (len(nch) == 1 and len(dch) == 1):
            return None
        if len(dch) == 1 or len(nch) == 1:         # одна частина коротка: шматки довгої міряти разом із нею —
            top = len(dch) == 1                    #   тоді вона влазить під (над) будь-який, і стає під найдовшим
            short = dch[0] if top else nch[0]
            mk = (lambda a, b: self.frac(a, b)) if top else (lambda a, b: self.frac(b, a))
            long = self.chunker.chunks(ns if top else ds, widths,
                                       lambda v: max(measure_node(mk(v, [])), measure_node(mk(v, short))))
            if long is None:
                return None
            pairs = self._under_widest(long, short, widths, measure_node, top)
        else:
            pairs = self._paired(ns, ds, widths, measure_node)
            if pairs is None:
                return None
        return [self.frac(a, b) for a, b in pairs]

    def _paired(self, ns: list, ds: list, widths, measure_node):
        """Довгі обидві частини: на кожну лінію — стільки сегментів чисельника й знаменника, скільки влазить РАЗОМ
        (ширина шматка — за ширшою частиною); кожна частина рветься на своїх знаках."""
        lead = self.policy.lead
        pairs, ni, di = [], 0, 0
        n_cur, d_cur = [], []
        while ni < len(ns) or di < len(ds):
            k = len(pairs)
            grew = False
            for side in (0, 1):                    # по черзі: сегмент чисельника, сегмент знаменника
                segs, i = (ns, ni) if side == 0 else (ds, di)
                if i >= len(segs):
                    continue
                cand = (n_cur + segs[i], d_cur) if side == 0 else (n_cur, d_cur + segs[i])
                if measure_node(self.frac(*cand)) <= widths(k):
                    n_cur, d_cur = cand
                    ni, di = (ni + 1, di) if side == 0 else (ni, di + 1)
                    grew = True
            if grew:
                continue
            fresh = (n_cur == (lead(pairs[-1][0]) if pairs else []) and d_cur == (lead(pairs[-1][1]) if pairs else []))
            if fresh:                              # на лінію не влазить жоден сегмент
                if k == 0:
                    return None
                if ni < len(ns):                   # ширший за лінію — як є (верстка попередить)
                    n_cur, ni = n_cur + ns[ni], ni + 1
                if di < len(ds):
                    d_cur, di = d_cur + ds[di], di + 1
                continue
            pairs.append((n_cur, d_cur))
            n_cur = lead(n_cur) if ni < len(ns) else []
            d_cur = lead(d_cur) if di < len(ds) else []
        if n_cur or d_cur:
            pairs.append((n_cur, d_cur))
        return pairs

    def _under_widest(self, long: list, short: list, widths, measure_node, top: bool):
        """Коротка частина — під (над) найдовшою рискою, де вона влазить у ширину лінії."""
        mk = (lambda a, b: self.frac(a, b)) if top else (lambda a, b: self.frac(b, a))
        w = [measure_node(mk(c, [])) for c in long]
        fit = [i for i in range(len(long)) if measure_node(mk(long[i], short)) <= widths(i)] or [len(long) - 1]
        best = max(fit, key=lambda i: w[i])
        return [(c, short if i == best else []) if top else (short if i == best else [], c)
                for i, c in enumerate(long)]


class DelimSplitter(BlockSplitter):
    """\\left( … \\right) / ( … ) довкола високого — і зі степенем після «)» (script з основою-дужками)."""
    name = "delim"

    def accepts(self, nd):
        return nd.kind == "delim" or (nd.kind == "script" and nd.children and nd.children[0].kind == "delim")

    def split(self, nd, widths, measure_node):
        script = nd if nd.kind == "script" else None
        d = nd.children[0] if script else nd
        segs = self.policy.segments(d.children[0].children)
        if len(segs) < 2:
            return None
        L, R = d.extra.get("left"), d.extra.get("right")

        def make(v, first, last):
            dn = Node("delim", children=[Node("group", children=list(v))],
                      extra=dict(d.extra, left=L if first else ".", right=R if last else "."))
            return Node("script", children=[dn], extra=dict(script.extra)) if (script and last) else dn
        ch = self.chunker.chunks(segs, widths, lambda v: measure_node(make(v, True, False)))
        if ch is None:
            return None
        # останній шматок — із «)» і степенем; не влазить — останній сегмент переходить на нову лінію
        while len(ch) > 0 and measure_node(make(ch[-1], len(ch) == 1, True)) > widths(len(ch) - 1):
            segs_last = self.policy.segments(ch[-1])
            if len(segs_last) < 2:
                break
            moved = segs_last[-1]
            ch[-1] = [x for s in segs_last[:-1] for x in s]
            ch.append(self.policy.lead(ch[-1]) + moved)
        if len(ch) < 2:
            return None
        return [make(v, i == 0, i == len(ch) - 1) for i, v in enumerate(ch)]


def node_key(nd) -> str:
    """Ключ вузла для кешу вимірів (repr вузла не містить extra — дужок і степенів)."""
    if not isinstance(nd, Node):
        return repr(nd)
    extra = ",".join(f"{k}={node_key(v)}" for k, v in sorted(nd.extra.items()))
    return f"{nd.kind}:{nd.value!r}[{extra}](" + ",".join(node_key(c) for c in nd.children) + ")"


SPLITTERS = {"frac": FracSplitter, "delim": DelimSplitter}


class FormulaWrapper:
    """Перенос формул для верстки: точки переносу й розрізання конструкцій, що не влазять."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.policy = BreakPolicy(cfg)
        self.splitters = [cls(self.policy) for name, cls in SPLITTERS.items() if cfg["split"].get(name)]

    def breaks(self, it) -> bool:
        return self.policy.breaks(it)

    def repeat(self, sign: Piece) -> Piece | None:
        return self.policy.repeat(sign)

    def splitter(self, atom):
        nd = getattr(atom, "node", None)
        if nd is None:
            return None
        return next((s for s in self.splitters if s.accepts(nd)), None)

    def split(self, atom, avail: float, full: float, ts) -> list | None:
        """Конструкція atom (Compound) не влазить у avail кроків: → [Compound шматків] (перший — у avail, наступні —
        у full) або None — не рветься (тоді верстка переносить її цілою)."""
        sp = self.splitter(atom)
        if sp is None or avail < self.cfg["min_head"]:
            return None
        full = full * (1.0 - self.cfg["full_margin"])
        cache: dict = {}

        def measure(nd):
            key = node_key(nd)
            if key not in cache:
                cache[key] = ts.build(nd, 1.0)
            return cache[key].w
        nodes = sp.split(atom.node, lambda k: avail if k == 0 else full, measure)
        if not nodes:
            return None
        parts = [ts.compound(nd, cache.get(node_key(nd))) for nd in nodes]   # ті самі бокси, що виміряні
        return parts if parts[0].box.w <= avail else None

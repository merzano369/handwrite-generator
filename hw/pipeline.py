"""Збирання модулів: розмітка → сторінки JPEG (етап 1 — гліфи; ③ — з'єднання прописних літер)."""
from __future__ import annotations

import glob
import os

from PIL import Image

from .background.geom import FlatGeom
from .background.pages import BackgroundSet
from .background.profile import ProfileStore
from .core import config as C
from .core.rng import Rng
from .glyph_render import raw as GR
from .glyphs import library as GL
from .joins import anchors as JA
from .joins import joiner as JN
from .joins.stroke import JoinStroke
from .layout import simple as LS
from .photo import blur as PB
from .render import page as RP
from .spacing import spacer as SP
from .typeset import typesetter as TS

PATHS_DEFAULTS = {
    "backgrounds": BackgroundSet.DEFAULTS,
}


def apply_sets(cfg: dict, sets: list[str]) -> None:
    """Разові перевизначення «розділ.ключ=значення» (значення — YAML: 2, 0.5, true, [1, 2])."""
    import yaml
    for s in sets or []:
        if "=" not in s:
            raise C.ConfigError(f"--set {s}: очікується розділ.ключ=значення")
        path, val = s.split("=", 1)
        keys = path.strip().split(".")
        node = cfg
        for k in keys[:-1]:
            if not isinstance(node, dict) or k not in node:
                raise C.ConfigError(f"--set {s}: немає «{k}» (є: {', '.join(node) if isinstance(node, dict) else '—'})")
            node = node[k]
        if keys[-1] not in node:
            raise C.ConfigError(f"--set {s}: немає параметра «{keys[-1]}» (є: {', '.join(node)})")
        node[keys[-1]] = yaml.safe_load(val)


class Joins:
    """③ Те, що потрібно рендеру для ліній з'єднання."""

    def __init__(self, cfg: dict, stroke, rng: Rng):
        self.cfg, self.stroke, self.rng = cfg, stroke, rng


class TypesetRender:
    """⑥ Те, що потрібно рендеру для штрихів формул (риска дробу, дах кореня, лінії таблиць)."""

    def __init__(self, strokes, rng: Rng):
        self.strokes, self.rng = strokes, rng


class Setup:
    """Усі конфіги й модулі, створені з одного seed."""

    def __init__(self, seed: int = 42, config_dir: str | None = None, sets: list[str] | None = None):
        cd = config_dir
        self.cfg = {
            "paths": C.load("paths", PATHS_DEFAULTS, cd),
            "glyphs": C.load("glyphs", GL.DEFAULTS, cd),
            "glyph_render": C.load("glyph_render", GR.DEFAULTS, cd),
            "spacing": C.load("spacing", SP.DEFAULTS, cd),
            "layout": C.load("layout", LS.DEFAULTS, cd),
            "ink": C.load("ink", RP.DEFAULTS, cd),
            "joins": C.load("joins", JN.DEFAULTS, cd),
            "typeset": C.load("typeset", TS.DEFAULTS, cd),
            "blur": C.load("blur", PB.DEFAULTS, cd),
        }
        apply_sets(self.cfg, sets)
        self.rng = Rng(seed)
        self.lib = GL.GlyphLibrary.load(self.cfg["glyphs"])
        if self.cfg["typeset"]["enabled"]:               # ⑥ авто-точки даху кореня («√» і лінії «|@2»)
            from .typeset.roof import RoofAnchors
            self.lib.add_anchor_provider(RoofAnchors.from_cfg(self.cfg["typeset"]))
        self.picker = GL.VariantPicker(self.lib, self.rng.stream("variants"), self.cfg["glyphs"]["no_repeat"])
        self.spacer = SP.Spacer(self.cfg["spacing"], self.rng.stream("spacing"), self.lib)
        self.raster = GR.GlyphRasterizer(self.lib, self.cfg["glyph_render"])
        self.joiner = None
        self.joins = None
        jc = self.cfg["joins"]
        if jc["enabled"]:
            self.lib.attach_anchors(JA.ensure(self.lib, jc["letters"]))
            self.joiner = JN.Joiner(jc, self.rng.stream("joins"))
            gr = self.cfg["glyph_render"]
            stroke = JoinStroke(jc["stroke"], self.lib, float(gr["density_gamma"]), float(gr["resolution"]["edge_px"]))
            self.joins = Joins(jc, stroke, self.rng)
        self.typeset = None
        if self.cfg["typeset"]["enabled"]:
            from .typeset.render import StrokeRenderer
            gr = self.cfg["glyph_render"]
            self.typeset = TypesetRender(StrokeRenderer(self.cfg["typeset"]["strokes"], self.lib, float(gr["density_gamma"]),
                                                        float(gr["resolution"]["edge_px"])), self.rng)
        self.typesetter = self.make_typesetter(self.picker, self.spacer)
        # профіль кожного фону (будується автоматично): частини приносять модулі, що міряють фото фону
        self.profiles = ProfileStore([p for p in (PB.profile_part(self.cfg["blur"]),) if p is not None])
        self.blur = PB.make(self.cfg["blur"], self.profiles)  # ⑦ розмиття чорнила як у фото фону (None — вимкнено)

    def make_typesetter(self, picker, spacer, key: str = "typeset"):
        """⑥ Typesetter для заданих picker/spacer (None — формули розгортаються в рядок, як на етапі 1)."""
        if not self.cfg["typeset"]["enabled"]:
            return None
        ts = TS.Typesetter(self.cfg["typeset"], self.lib, picker, spacer, self.rng.stream(key), self.lib.bank_words())
        ts.thickness = self.cfg["glyph_render"]["thickness"]
        return ts

    def geoms(self) -> BackgroundSet:
        """Фони сторінок по черзі (розділ backgrounds у config/paths.yaml)."""
        return BackgroundSet.from_cfg(self.cfg["paths"]["backgrounds"])

    def make_checker(self):
        """⑥ 6.2a Перевірка зіткнень чорнила між рядками й меж сторінки (None — вимкнено: layout.collide.enabled)."""
        cc = self.cfg["layout"]["collide"]
        if not cc["enabled"]:
            return None
        from .layout.collide import InkChecker
        return InkChecker(cc, self.lib, self.spacer.profiles, self.cfg["layout"]["text_scale"], self.joins)

    def make_pager(self):
        """⑥ 6.2b Правила розриву задач між сторінками (None — вимкнено: layout.pages.enabled)."""
        pc = self.cfg["layout"]["pages"]
        if not pc["enabled"]:
            return None
        from .layout.pager import TaskPager
        return TaskPager(pc)

    def make_wrapper(self):
        """⑥ 6.2c Перенос довгих формул (None — вимкнено: layout.wrap.enabled; тоді лише після = ≈ + − ⇒)."""
        wc = self.cfg["layout"]["wrap"]
        if not wc["enabled"]:
            return None
        from .layout.wrap import FormulaWrapper
        return FormulaWrapper(wc)

    def compose(self, files: list[str]):
        return LS.compose(files, self.picker, self.spacer, self.cfg["layout"], self.geoms(), self.lib.bank_words(),
                          self.joiner, self.typesetter, self.make_checker(), self.make_pager(), self.make_wrapper())


def collect(src: list[str]) -> list[str]:
    files = []
    for s in src:
        files += sorted(glob.glob(os.path.join(s, "*.txt"))) if os.path.isdir(s) else [s]
    return files


def render(src: list[str], out_dir: str, seed: int = 42, config_dir: str | None = None,
           sets: list[str] | None = None) -> list[str]:
    S = Setup(seed, config_dir, sets)
    files = collect(src)
    if not files:
        raise SystemExit("немає файлів розмітки")
    L = S.compose(files)
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "page_*.jpg")):
        os.remove(old)
    paths = []
    for p in L.pages:
        img = RP.render_page(p, S.raster, S.cfg["layout"]["text_scale"], S.cfg["ink"], S.joins, S.typeset, S.blur)
        path = os.path.join(out_dir, f"page_{p.number:02d}.jpg")
        Image.fromarray(img).save(path, quality=S.cfg["ink"]["jpeg_quality"], subsampling=0)
        paths.append(path)
        nj = sum(1 for pl in p.placed if pl.box.join)
        print(f"  {os.path.basename(path)}: гліфів {len(p.placed)}, з'єднань {nj}")
    S.raster.flush()
    for w in sorted(set(L.warnings)):
        print("  увага:", w)
    if S.picker.missing:
        print("  немає гліфів для:", " ".join(sorted(S.picker.missing)))
    return paths


def check(src: list[str], seed: int = 42, config_dir: str | None = None, sets: list[str] | None = None):
    """⑥ 6.2a Верстка як у render + незалежна перевірка справжнім рендером (layout/audit.py)."""
    from .layout.audit import audit, format_report
    S = Setup(seed, config_dir, sets)
    files = collect(src)
    if not files:
        raise SystemExit("немає файлів розмітки")
    L = S.compose(files)
    reps = audit(L, S)
    print(format_report(reps))
    for w in sorted(set(L.warnings)):
        print("  увага:", w)
    return reps


def lines_image(S: "Setup", lines: list[str], picker=None, joiner=None, seed_key: str = "lines",
                width: int = 2600, step: float = 120.0, crop: bool = False, bank: bool = False):
    """Рядки розмітки (текст і $формули$, як у solutions/) на білому з рівними лініями → RGB-масив
    (у пам'яті, без запису на диск). Довгі рядки переносяться. picker/joiner — свої (редактор: примусовий
    варіант, без випадкових відривів); інакше з Setup. bank — шукати цілі слова з банку."""
    import numpy as np
    from .markup.inline import parse_line
    lay = dict(S.cfg["layout"], header_title="", header_margin="", blank_lines_between_tasks=0)
    n = max(1, len(lines) * 3)
    g = FlatGeom(W=width, H=int(step * (n + 1.2)), step=step, top=step * 1.1, n=n, x0=40, x1=width - 40)
    spacer = SP.Spacer(S.cfg["spacing"], S.rng.stream("spacing", seed_key), profiles=S.spacer.profiles)
    words = S.lib.bank_words() if bank else []
    L = LS.Layout(picker or S.picker, spacer, lay, {"odd": g, "even": g}, words,
                  joiner if joiner is not None else S.joiner, S.make_typesetter(picker or S.picker, spacer, seed_key))
    for ln in lines:
        L.add_line(parse_line(ln, words, L.typesetter is not None))
    page = L.pages[0]
    img = RP.render_page(page, S.raster, lay["text_scale"], S.cfg["ink"], S.joins if L.joiner else None, S.typeset)
    used = max([pl.line for pl in page.placed], default=0) + 1
    for i in range(used):
        y = int(round(g.y(i, 0)))
        img[y:y + 1, :] = np.minimum(img[y:y + 1, :], np.array([170, 190, 220], np.uint8))
    img = img[:int(g.y(used - 1, 0) + 0.75 * step)]
    if crop and page.placed:
        right = max(pl.x + pl.box.w * step for pl in page.placed)
        img = img[:, :min(width, int(right + 40))]
    return img


def preview_lines(lines: list[str], out: str, seed: int = 42, config_dir: str | None = None,
                  sets: list[str] | None = None) -> str:
    """Кілька рядків на білому з рівними лініями (аркуш пар з'єднань) → файл."""
    S = Setup(seed, config_dir, sets)
    img = lines_image(S, lines, picker=S.picker, joiner=S.joiner)
    S.raster.flush()
    Image.fromarray(img).save(out)
    return out


JOIN_SHEET = [
    "ан ап ат ак ам ал ае ар ас ах аш ач ац ай ая аю аж аз аб ав ад аг",
    "он оп от ок ом ол ое ор ос ох ош оч ой оя ож оз об ов од ог оі",
    "вн вп вт вк вм вл ве вр вс вх ва ви ві во вя бо ба би бі бе бу",
    "на па та ка ма ла еа ра са ха ша ча ца жа за да га ія ює ья ьо",
    "ни пи ти ки ми ли ри си хи ши чи ци жи зи ди ги іти ути юти яти",
    "до ро уо фо йо зо ге гі ді рі сі ті ні мі лі кі еі хі ші чі",
    "мама нема тато вона кожна задача дорога відповідь ймовірність",
]


def preview(text: str, out: str, seed: int = 42, config_dir: str | None = None, on_background: bool = False,
            sets: list[str] | None = None) -> str:
    """Один рядок розмітки → смужка (на білому з рівними лініями або на фоні)."""
    S = Setup(seed, config_dir, sets)
    lay = dict(S.cfg["layout"], header_title="", header_margin="")
    if on_background:
        geoms = S.geoms()
    else:
        step = 120.0
        g = FlatGeom(W=3000, H=int(step * 4), step=step, top=step * 1.6, n=2, x0=step * 0.3, x1=3000 - step * 0.3)
        geoms = {"odd": g, "even": g}
    L = LS.Layout(S.picker, S.spacer, lay, geoms, S.lib.bank_words(), S.joiner, S.typesetter)
    L.add_task([text], first=True)
    page = L.pages[0]
    img = RP.render_page(page, S.raster, lay["text_scale"], S.cfg["ink"], S.joins, S.typeset,
                         S.blur if on_background else None)
    if not on_background:
        import numpy as np
        xs = [pl.x for pl in page.placed] or [0]
        right = int(max(pl.x + pl.box.w * page.geom.step(0, 0) for pl in page.placed) + 60) if page.placed else 400
        img = img[:, :min(img.shape[1], right)]
        for i in range(page.geom.n):                       # лінії розлиновки — для орієнтиру
            y = int(round(page.geom.y(i, 0)))
            img[y:y + 1, :] = np.minimum(img[y:y + 1, :], np.array([170, 190, 220], np.uint8))
    S.raster.flush()
    Image.fromarray(img).save(out)
    if S.picker.missing:
        print("  немає гліфів для:", " ".join(sorted(S.picker.missing)))
    return out

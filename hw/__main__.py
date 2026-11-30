"""CLI генератора v2:  python -m hw <команда>

  cut <аркуші> <каталог>          сирі клітинки шаблону (без обробки) → glyphs/scan, glyphs/photo
  derive [--source scan]           альфа чорнила з сирих клітинок → glyphs/derived/<source>
  render solutions/ --out out/     сторінки зошита (етап 1: сирі гліфи без з'єднань)
  preview "рядок розмітки"         один рядок → out/preview.png
  edit [--port 8765]               графічний редактор гліфів: точки, відступи, метрики → glyphs/overrides.yaml
  spacing measure                  ④ виміряти проміжки на фото inputs/samples → out/stage4/measure/
  spacing fit                      ④ таблиця з вимірів → out/stage4/spacing_fit.yaml
  spacing preview                  ④ підписані проміжки + порівняння з фото → out/stage4/spacing_preview.png
  typeset measure                  ⑥ геометрія дробів з фото → out/stage6/measure/
  typeset preview                  ⑥ формули + порівняння з фото → out/stage6/typeset_preview.png
  typeset stretch                  ⑥ прямі ділянки дужок/інтеграла й розтягування → out/stage6/stretch_sheet.png
  joins                            аркуш пар літер із з'єднаннями → out/stage3/joins_pairs.png
  anchors                          точки входу/виходу малих літер → glyphs/derived/<source>/anchors.json
                                   + контрольний аркуш out/anchors_sheet.png

  render і preview приймають --set розділ.ключ=значення (кілька разів) — разово, без правки config/:
    python -m hw preview "Знайти:" --set glyph_render.density_gamma=2 --set spacing.word_gap=0.4
"""
from __future__ import annotations

import argparse
import os
import sys

from .core.config import ROOT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hw")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cut")
    p.add_argument("sheets")
    p.add_argument("out")
    p = sub.add_parser("derive")
    p.add_argument("--source", default="scan")
    p = sub.add_parser("anchors")
    p.add_argument("--sheet", default=os.path.join(ROOT, "out", "anchors_sheet.png"))
    p = sub.add_parser("edit")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--no-browser", action="store_true")
    p = sub.add_parser("spacing")
    p.add_argument("action", choices=["measure", "fit", "preview"])
    p.add_argument("--samples", default=os.path.join(ROOT, "inputs", "samples"))
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--set", action="append", default=[], metavar="розділ.ключ=значення")
    p = sub.add_parser("typeset")
    p.add_argument("action", choices=["measure", "preview", "stretch"])
    p.add_argument("--samples", default=os.path.join(ROOT, "inputs", "samples"))
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--set", action="append", default=[], metavar="розділ.ключ=значення")
    p = sub.add_parser("joins")
    p.add_argument("--out", default=os.path.join(ROOT, "out", "stage3", "joins_pairs.png"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--set", action="append", default=[], metavar="розділ.ключ=значення")
    p = sub.add_parser("render")
    p.add_argument("src", nargs="+")
    p.add_argument("--out", default=os.path.join(ROOT, "out"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--set", action="append", default=[], metavar="розділ.ключ=значення")
    p = sub.add_parser("preview")
    p.add_argument("text")
    p.add_argument("--out", default=os.path.join(ROOT, "out", "preview.png"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bg", action="store_true", help="на фоні зошита замість білої смужки")
    p.add_argument("--set", action="append", default=[], metavar="розділ.ключ=значення")
    a = ap.parse_args(argv)

    if a.cmd == "cut":
        from .glyphs.cut import main as cut
        cut(a.sheets, a.out)
    elif a.cmd == "derive":
        from .glyphs.derive import derive
        o = derive(os.path.join(ROOT, "glyphs", a.source), os.path.join(ROOT, "glyphs", "derived", a.source))
        n = sum(len(v) for v in o["glyphs"].values())
        print(f"derive: {n} гліфів, ядро синяви {o['core_blueness']}; порожні клітинки: {' '.join(o['empty']) or '—'}")
    elif a.cmd == "anchors":
        import collections
        from .core import config as C
        from .glyphs.library import GlyphLibrary
        from .joins.anchors import build
        from .joins.joiner import DEFAULTS as JD
        from .joins.sheet import anchor_sheet
        lib = GlyphLibrary.load()
        o = build(lib, C.load("joins", JD)["letters"])
        stat = collections.Counter(v["why"] for v in o["glyphs"].values())
        print("anchors:", ", ".join(f"{k}: {n}" for k, n in stat.items()))
        os.makedirs(os.path.dirname(a.sheet), exist_ok=True)
        print(anchor_sheet(lib, o, a.sheet))
    elif a.cmd == "edit":
        from .glyph_edit.server import serve
        serve(a.port, open_browser=not a.no_browser)
    elif a.cmd == "spacing":
        st4 = os.path.join(ROOT, "out", "stage4")
        os.makedirs(st4, exist_ok=True)
        if a.action == "measure":
            from .core import config as C
            from .glyphs.library import GlyphLibrary
            from .spacing.classes import Classifier
            from .spacing.measure import measure_all
            from .spacing.recognize import SymbolMatcher
            from .spacing.spacer import DEFAULTS as SD
            sc = C.load("spacing", SD)
            lib = GlyphLibrary.load()
            clf = Classifier(sc["classes"])
            print(measure_all(a.samples, a.out or os.path.join(st4, "measure"), ink_cfg=sc["ink"],
                              matcher=SymbolMatcher(lib, clf), classifier=clf))
        elif a.action == "fit":
            from .spacing.fit import fit, write
            from .core import config as C
            from .spacing.spacer import DEFAULTS as SD
            r = fit(os.path.join(st4, "measure", "gaps.json"), box_classes=C.load("spacing", SD)["ink"]["box_classes"])
            print(write(r, a.out or os.path.join(st4, "spacing_fit.yaml")))
            print(f"  виміряно {r['measured_gaps']}, загальне {r['default']}, пробіл {r['word']} (n={r['word_n']})")
        else:
            from .pipeline import Setup
            from .spacing.preview import spacing_preview
            S = Setup(a.seed, sets=a.set)
            print(spacing_preview(S, a.out or os.path.join(st4, "spacing_preview.png"), samples_dir=a.samples))
    elif a.cmd == "typeset":
        st6 = os.path.join(ROOT, "out", "stage6")
        os.makedirs(st6, exist_ok=True)
        if a.action == "measure":
            from .typeset.measure import fit, measure_all, write_fit
            d = a.out or os.path.join(st6, "measure")
            pth = measure_all(a.samples, d)
            res = fit(pth, os.path.join(a.samples, "fraction_labels.yaml"))
            print(write_fit(res, os.path.join(d, "fractions_fit.yaml")))
            print(f"  перевірених дробів: {res['n']}; риска над базовою: {res.get('bar_h', {}).get('median')}")
        elif a.action == "stretch":
            from .glyphs.stretch import stretch_sheet
            from .pipeline import Setup
            S = Setup(a.seed, sets=a.set)
            print(stretch_sheet(S.lib, a.out or os.path.join(st6, "stretch_sheet.png"), S.cfg["typeset"]["stretch"]))
        else:
            from .pipeline import Setup
            from .typeset.preview import typeset_preview
            S = Setup(a.seed, sets=a.set)
            print(typeset_preview(S, a.out or os.path.join(st6, "typeset_preview.png"), a.samples))
    elif a.cmd == "joins":
        from .pipeline import JOIN_SHEET, preview_lines
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        print(preview_lines(JOIN_SHEET, a.out, a.seed, sets=a.set))
    elif a.cmd == "render":
        from .pipeline import render
        paths = render(a.src, a.out, a.seed, sets=a.set)
        print(f"render: {len(paths)} стор. → {a.out}")
    elif a.cmd == "preview":
        from .pipeline import preview
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        print(preview(a.text, a.out, a.seed, on_background=a.bg, sets=a.set))
    return 0


if __name__ == "__main__":
    sys.exit(main())

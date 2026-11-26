"""CLI: python -m hwgen <команда>

  template                       → template.pdf (аркуш-шаблон гліфів)
  backgrounds                    → аналіз фонів inputs/backgrounds/*.jpg → JSON + debug
  extract                        → гліфи з inputs/glyph_sheets/ + контрольний аркуш
  render solutions/ --out out/   → сторінки зошита
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hwgen")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("template", help="згенерувати template.pdf")
    p.add_argument("--out", default=None)
    p.add_argument("--mono", action="store_true", help="сіра розмітка для ч/б принтера")

    p = sub.add_parser("backgrounds", help="аналіз фонів (лінії, поле, робоча зона)")
    p.add_argument("--dir", default=os.path.join(ROOT, "inputs", "backgrounds"))

    p = sub.add_parser("extract", help="вирізати гліфи з inputs/glyph_sheets/")
    p.add_argument("--sheets", default=os.path.join(ROOT, "inputs", "glyph_sheets"))
    p.add_argument("--out", default=os.path.join(ROOT, "glyphs"))

    p = sub.add_parser("contact", help="перегенерувати контрольний аркуш (після правки exclude.txt)")
    p.add_argument("--glyphs", default=os.path.join(ROOT, "glyphs"))

    p = sub.add_parser("render", help="розмітка → сторінки зошита")
    p.add_argument("src", nargs="+", help="каталог solutions/ або файли .txt (у порядку задач)")
    p.add_argument("--out", default=os.path.join(ROOT, "out"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    p.add_argument("--glyphs", default=None, help="каталог гліфів (типово з config.yaml)")
    p.add_argument("--debug-words", action="store_true", help="рамки слів: зелена — з банку, червона — з літер")

    p = sub.add_parser("check", help="перевірити розмітку: синтаксис, відсутні гліфи, к-сть сторінок")
    p.add_argument("src", nargs="+")
    p.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    p.add_argument("--glyphs", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "template":
        from .template import build
        pal = "mono" if args.mono else "red"
        out = args.out or os.path.join(ROOT, "template_mono.pdf" if args.mono else "template.pdf")
        build(out, pal)
    elif args.cmd == "backgrounds":
        from .background import analyze_dir
        analyze_dir(args.dir)
    elif args.cmd == "extract":
        from .extract import extract
        extract(args.sheets, args.out)
    elif args.cmd == "render":
        from .pipeline import render_cmd
        render_cmd(args.src, args.out, args.seed, args.config, args.glyphs, args.debug_words)
    elif args.cmd == "check":
        from .pipeline import check_cmd
        return check_cmd(args.src, args.config, args.glyphs)
    elif args.cmd == "contact":
        from .extract import contact_sheet
        contact_sheet(args.glyphs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Регресійний тест варіантів гліфів: рядок «0123456789 ,.·=φσδ», відрендерений КОЖНИМ варіантом.

  python tools/variant_test.py [--glyphs glyphs] [--out debug/variants.jpg]

Рядок k = усі символи у варіанті k (за модулем кількості варіантів символу). Підпис ліворуч — номер варіанта.
Видно, який саме варіант «9» схожий на «0», «=» на «z» тощо.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hwgen.boxes import Typesetter  # noqa: E402
from hwgen.compose import Composer, PageGeom  # noqa: E402
from hwgen.glyphs import GlyphSet  # noqa: E402
from hwgen.render import Renderer  # noqa: E402

TEST = r"0123456789\;,.\cdot=\varphi\sigma\delta"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glyphs", default=os.path.join(ROOT, "glyphs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "debug", "variants.jpg"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    cfg["page"]["header_title"] = "варіанти"
    G = GlyphSet(a.glyphs, seed=1)
    nmax = max(len(G.vars.get(k, [])) for k in "0123456789,.·=φσδ")
    ts = Typesetter(G, cfg, random.Random(1))
    geoms = {k: PageGeom(os.path.join(ROOT, v)) for k, v in cfg["paths"]["backgrounds"].items()}
    geoms["odd"] = geoms["even"]          # без шапки/поля — однаковий фон
    c = Composer(ts, cfg, geoms)
    c.new_page()
    c.pages[0].placed.clear()
    c.cursor = 0
    for v in range(nmax):
        G.force_variant = v
        c.add_line(f"v{v + 1}: ${TEST}$")
        c.blank()
    G.force_variant = None
    img = Renderer(G, cfg, 1).render_page(c.pages[0])
    im = Image.fromarray(img)
    g = c.pages[0].geom
    xs = [p.x for p in c.pages[0].placed]
    lines = [p.line for p in c.pages[0].placed]
    y0 = int(g.lines[min(lines)]["y_mid"] - 1.4 * g.lines[0]["step_mid"])
    y1 = int(g.lines[max(lines)]["y_mid"] + 0.6 * g.lines[0]["step_mid"])
    x0 = int(min(xs) - 40)
    im = im.crop((x0, y0, min(im.width, x0 + 1500), y1))
    im.save(a.out, quality=92)
    print(a.out)


if __name__ == "__main__":
    main()

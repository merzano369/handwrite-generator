"""Повний цикл: розмітка → верстка → сторінки → JPEG."""
from __future__ import annotations

import glob
import os
import random
import time

import yaml
from PIL import Image

from .boxes import Typesetter
from .compose import PageGeom, compose
from .glyphs import GlyphSet
from .render import Renderer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def collect_sources(src: list[str]) -> list[str]:
    files = []
    for s in src:
        if os.path.isdir(s):
            files += sorted(glob.glob(os.path.join(s, "*.txt")))
        else:
            files.append(s)
    return files


def render_cmd(src, out_dir, seed, config_path, glyph_dir=None, debug_words=False):
    t0 = time.time()
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    glyph_dir = _abs(glyph_dir or cfg["paths"]["glyphs"])
    if not os.path.exists(os.path.join(glyph_dir, "index.json")):
        raise SystemExit(f"Немає гліфів у {glyph_dir} — спершу python -m hwgen extract")
    files = collect_sources(src)
    if not files:
        raise SystemExit("Немає файлів розмітки")
    G = GlyphSet(glyph_dir, seed=seed)
    xh = G.x_height()
    if xh:
        eff = xh * cfg["hand"]["text_scale"]
        print(f"  висота малих літер: {eff:.2f} кроку (у зразках ≈ 0,45); товщина штриха {G.stroke_w:.3f} кроку (≈ 0,048)")
        if abs(eff - 0.45) > 0.08:
            print(f"  порада: hand.text_scale ≈ {0.45 / xh:.2f}, щоб розмір збігся зі зразками")
    ts = Typesetter(G, cfg, random.Random(seed))
    geoms = {k: PageGeom(_abs(v)) for k, v in cfg["paths"]["backgrounds"].items()}
    comp = compose(files, ts, cfg, geoms)
    R = Renderer(G, cfg, seed, debug_words=debug_words)
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "page_*.jpg")):
        os.remove(old)
    paths = []
    for page in comp.pages:
        img = R.render_page(page)
        p = os.path.join(out_dir, f"page_{page.number:02d}.jpg")
        Image.fromarray(img).save(p, quality=cfg["page"]["jpeg_quality"], subsampling=0)
        paths.append(p)
        print(f"  {os.path.basename(p)} ({'odd' if page.number % 2 else 'even'}), елементів: {len(page.placed)}")
    for w in sorted(set(comp.warnings)):
        print("  увага:", w)
    if G.missing:
        print("  немає гліфів для:", " ".join(sorted(G.missing)))
    print(f"render: {len(paths)} стор. → {out_dir} за {time.time() - t0:.1f} с")
    return paths


def check_cmd(src, config_path, glyph_dir=None) -> int:
    """Розбирає кожен рядок розмітки окремо (точне місце помилки) і верстає все без рендеру."""
    from .compose import parse_markup_line
    from .mathparse import ParseError
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    glyph_dir = _abs(glyph_dir or cfg["paths"]["glyphs"])
    G = GlyphSet(glyph_dir, seed=0)
    ts = Typesetter(G, cfg, random.Random(0))
    errors = 0
    files = collect_sources(src)
    for f in files:
        for n, line in enumerate(open(f, encoding="utf-8"), 1):
            line = line.rstrip("\n")
            if not line.strip() or line.strip().startswith("%"):
                continue
            try:
                for mode, arg, chunks in parse_markup_line(line):
                    for kind, txt in chunks:
                        (ts.math_atoms if kind == "math" else ts.text_atoms)(txt)
            except (ParseError, ValueError, KeyError, IndexError) as e:
                errors += 1
                print(f"  {os.path.basename(f)}:{n}: {e}")
    geoms = {k: PageGeom(_abs(v)) for k, v in cfg["paths"]["backgrounds"].items()}
    if not errors:
        comp = compose(files, ts, cfg, geoms)
        print(f"check: {len(files)} файлів → {len(comp.pages)} стор.")
        for w in sorted(set(comp.warnings)):
            print("  увага:", w)
    if G.missing:
        print("  немає гліфів для:", " ".join(sorted(G.missing)))
    print("check: OK" if not errors else f"check: помилок {errors}")
    return 1 if errors else 0

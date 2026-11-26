"""Рядок тексту, відрендерений гліфами, поруч із фрагментом справжнього зразка (той самий масштаб).

  python tools/word_compare.py "Знайти: якщо ймов. того, що" [--seed 7] [--out debug/words_compare.jpg]
"""
import argparse, json, os, random, sys
import cv2, numpy as np, yaml
from PIL import Image, ImageOps, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import hwgen.compose as C
from hwgen.background import estimate_period, ruling_response
from hwgen.boxes import Typesetter
from hwgen.glyphs import GlyphSet
from hwgen.render import Renderer


def load(p):
    return np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sample", default=os.path.join(ROOT, "inputs", "samples", "IMG_0426.JPG"))
    ap.add_argument("--rows", default="400,1480", help="верх фрагментів зразка (px), через кому")
    ap.add_argument("--out", default=os.path.join(ROOT, "debug", "words_compare.jpg"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    G = GlyphSet(os.path.join(ROOT, cfg["paths"]["glyphs"]), a.seed)
    ts = Typesetter(G, cfg, random.Random(a.seed))
    geoms = {k: C.PageGeom(os.path.join(ROOT, v)) for k, v in cfg["paths"]["backgrounds"].items()}
    geoms["odd"] = geoms["even"]
    c = C.Composer(ts, cfg, geoms)
    c.new_page(); c.pages[0].placed.clear(); c.pages[0].occ = None; c.cursor = 3
    c.add_line(a.text)
    pg = c.pages[0]
    img = Renderer(G, cfg, a.seed).render_page(pg)
    line = pg.placed[0].line
    L = pg.geom.lines[line]; st = L["step_mid"]; y = int(L["y_mid"])
    x0 = int(min(p.x for p in pg.placed)) - 40
    gcrop = img[int(y - 1.4 * st):int(y + 0.7 * st), x0:x0 + int(19 * st)]
    ref = load(a.sample); H, W = ref.shape[:2]
    per = estimate_period(ruling_response(ref), int(W * .4), int(W * .6))
    norm = lambda im, s: cv2.resize(im, None, fx=120 / s, fy=120 / s, interpolation=cv2.INTER_AREA)
    tiles = [norm(gcrop, st)] + [norm(ref[int(r):int(r) + int(2.1 * per), 430:2900], per) for r in a.rows.split(",")]
    wmax = max(t.shape[1] for t in tiles)
    pad = lambda im: np.pad(im, ((0, 12), (0, wmax - im.shape[1]), (0, 0)), constant_values=255)
    im = Image.fromarray(np.vstack([pad(t) for t in tiles]))
    d = ImageDraw.Draw(im); d.text((5, 5), "GENERATED", fill=(200, 0, 0)); d.text((5, tiles[0].shape[0] + 16), "SAMPLE", fill=(200, 0, 0))
    im.save(a.out, quality=92); print(a.out)


if __name__ == "__main__":
    main()

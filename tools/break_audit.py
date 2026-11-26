"""Аудит розривів штриха: скільки зайвих шматків з'являється в контурі гліфа (SDF, як на сторінці)
порівняно з чорнилом на скані (низький поріг). >0 — штрих розірвано обробкою.

  python tools/break_audit.py [--show N]   → список + debug/breaks.png (найгірші: скан | рендер)
"""
import argparse, os, sys
import cv2, numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hwgen.glyphs import GlyphSet


def ncomp(m, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return int((st[1:, cv2.CC_STAT_AREA] >= min_area).sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--show", type=int, default=24); a = ap.parse_args()
    G = GlyphSet(os.path.join(ROOT, "glyphs"), 0)
    rows = []
    for key, lst in G.vars.items():
        for g in lst:
            raw = G._raw(g)
            ref = ncomp(cv2.GaussianBlur(raw, (0, 0), 0.8) > 0.06, 6)
            d, _ = G.sdf(g, 0.5)
            out = ncomp(d < 0, 6)
            rows.append((out - ref, key, g.file, ref, out))
    rows.sort(key=lambda r: -r[0])
    bad = [r for r in rows if r[0] > 0]
    print(f"гліфів з розривами: {len(bad)} з {len(rows)}")
    for r in bad[:40]:
        print(f"  +{r[0]}  {r[1]:<12} {r[2]}  (скан {r[3]} шм., рендер {r[4]})")
    tiles = []
    for r in bad[:a.show]:
        g = next(v for v in G.vars[r[1]] if v.file == r[2])
        raw = G._raw(g); d, _ = G.sdf(g, 0.5); al = np.clip(0.5 - d, 0, 1)
        t = np.hstack([255 - raw * 255, np.full((raw.shape[0], 6), 128), 255 - al * 255]).astype(np.uint8)
        s = min(1.0, 150 / t.shape[0], 560 / t.shape[1]); t = cv2.resize(t, (int(t.shape[1] * s), int(t.shape[0] * s)))
        c = np.full((160, 570), 255, np.uint8); c[:t.shape[0], :t.shape[1]] = t
        cv2.putText(c, f"{r[2][:24]} +{r[0]}", (2, 157), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1); tiles.append(c)
    if tiles:
        while len(tiles) % 3: tiles.append(np.full((160, 570), 255, np.uint8))
        Image.fromarray(np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])).save(os.path.join(ROOT, "debug", "breaks.png"))


if __name__ == "__main__":
    main()

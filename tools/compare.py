"""Візуальна перевірка: фрагмент згенерованої сторінки поруч із фрагментом справжньої.

  python tools/compare.py out/page_01.jpg inputs/samples/IMG_0430.JPG [--out debug/compare.jpg]

Обидва фрагменти беруться в однаковому масштабі за кроком ліній (нормалізуються до 120 px/крок),
з ділянки, де найбільше чорнила. Внизу — гістограми кольору чорнила обох зображень.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
from measure_samples import line_period, masks  # noqa: E402


def load(p):
    return np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))


def best_crop(rgb, ink, size):
    h, w = size
    integ = cv2.integral(ink.astype(np.uint8))
    best, by, bx = -1, 0, 0
    H, W = ink.shape
    for y in range(0, H - h, h // 4):
        for x in range(0, W - w, w // 4):
            v = integ[y + h, x + w] - integ[y, x + w] - integ[y + h, x] + integ[y, x]
            if v > best:
                best, by, bx = v, y, x
    return rgb[by:by + h, bx:bx + w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("ref")
    ap.add_argument("--out", default=os.path.join(ROOT, "debug", "compare.jpg"))
    ap.add_argument("--step", type=int, default=120)
    a = ap.parse_args()
    tiles = []
    stats = []
    pers = []
    for p in (a.gen, a.ref):
        rgb = load(p)
        ink, ruling, rel = masks(rgb)
        from hwgen.background import estimate_period, ruling_response
        H_, W_ = rgb.shape[:2]
        per = estimate_period(ruling_response(rgb), int(W_ * 0.4), int(W_ * 0.6))
        if per > 190:          # друга гармоніка на блідих лініях
            per /= 2
        k = a.step / per
        rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ink = cv2.resize(ink.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST).astype(bool)
        tiles.append(best_crop(rgb, ink, (a.step * 5, a.step * 9)))
        stats.append((np.median(rgb[ink], 0).astype(int) if ink.any() else None, per))
        pers.append(per)
    th, tw = a.step * 5, a.step * 9
    canvas = np.full((th + 40, tw * 2 + 20, 3), 255, np.uint8)
    canvas[40:40 + tiles[0].shape[0], :tiles[0].shape[1]] = tiles[0]
    canvas[40:40 + tiles[1].shape[0], tw + 20:tw + 20 + tiles[1].shape[1]] = tiles[1]
    im = Image.fromarray(canvas)
    d = ImageDraw.Draw(im)
    d.text((10, 10), f"ЗГЕНЕРОВАНО  ink≈{stats[0][0]}  крок {stats[0][1]:.0f}px", fill=(0, 0, 0))
    d.text((tw + 30, 10), f"СПРАВЖНЄ  ink≈{stats[1][0]}  крок {stats[1][1]:.0f}px", fill=(0, 0, 0))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    im.save(a.out, quality=92)
    print(a.out, "ink gen/ref:", stats[0][0], stats[1][0])


def rel_resized(rel, shape):
    return cv2.resize(rel, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    main()

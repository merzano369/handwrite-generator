"""Етап 0: вимірювання параметрів почерку зі зразків inputs/samples/.

Вимірює для кожного фото:
  * крок ліній розлиновки (px) — автокореляція профілю «світло-синього» по рядках;
  * медіанний колір чорнила (RGB) — ядро штрихів (найтемніші пікселі маски чорнила);
  * товщину штриха (px) — 2 × медіана distance transform на скелеті;
  * нахил почерку (°) — зсув (shear), що мінімізує ентропію вертикальної проєкції;
  * висоту «основного тіла» рядка (≈ x-height) / крок — за профілем густини чорнила в смузі рядка.

Результат: debug/style_measurements.json + debug-зображення масок.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path: str) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(im)


def masks(rgb: np.ndarray):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    # локальна яскравість паперу (для нормалізації освітлення)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    paper = cv2.dilate(gray, np.ones((25, 25), np.uint8))
    paper = cv2.GaussianBlur(paper, (0, 0), 15)
    rel = gray / np.maximum(paper, 1)
    blue = (b - r)
    # чорнило: фіолетово-синій відтінок (~235°), насичене; лінії розлиновки: ~214°, менш насичені
    ink = (rel < 0.78) & (s > 0.25) & (h > 224) & (h < 265) & (blue > 15)
    ruling = (rel < 0.97) & (blue > 8) & (h > 190) & (h < 224) & ~ink
    return ink, ruling, rel


def line_period(ruling: np.ndarray, x0: float, x1: float) -> float:
    H, W = ruling.shape
    strip = ruling[:, int(W * x0):int(W * x1)].mean(axis=1)
    strip = strip - strip.mean()
    ac = np.correlate(strip, strip, mode="full")[len(strip) - 1:]
    lo, hi = 40, 400
    k = lo + int(np.argmax(ac[lo:hi]))
    # параболічне уточнення
    if 1 <= k < len(ac) - 1:
        a, b_, c = ac[k - 1], ac[k], ac[k + 1]
        k = k + 0.5 * (a - c) / (a - 2 * b_ + c + 1e-9)
    return float(k)


def stroke_width(ink: np.ndarray) -> float:
    m = (ink * 255).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    sk = cv2.ximgproc.thinning(m)
    vals = dt[sk > 0]
    vals = vals[vals > 0.5]
    return float(2 * np.median(vals)) if len(vals) else float("nan")


def slant(ink: np.ndarray) -> float:
    """Повертає кут нахилу (°, + = вправо), оцінений за shear-проєкціями."""
    m = ink.astype(np.float32)
    m = cv2.resize(m, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    H, W = m.shape
    best, best_a = -1, 0
    for a in np.arange(-30, 30.5, 1.0):
        t = np.tan(np.radians(a))
        M = np.float32([[1, t, -t * H / 2], [0, 1, 0]])
        sh = cv2.warpAffine(m, M, (W, H))
        p = sh.sum(axis=0)
        score = float((p ** 2).sum())  # більш «гострі» піки → вертикальні штрихи
        if score > best:
            best, best_a = score, a
    return float(best_a)


def baseline_profile(ink: np.ndarray, ruling: np.ndarray, period: float):
    """Профіль густини чорнила як функція t = (y_лінії − y)/крок для смуг шириною 160 px.
    t=0 — лінія розлиновки (базова), t=1 — наступна лінія вгору."""
    H, W = ink.shape
    bins = np.linspace(-0.6, 1.6, 89)
    acc = np.zeros(len(bins) - 1)
    from scipy.signal import find_peaks
    for x0 in range(int(W * 0.15), int(W * 0.85), 160):
        rp = ruling[:, x0:x0 + 160].mean(axis=1)
        rp = np.convolve(rp, np.ones(5) / 5, mode="same")
        pk, _ = find_peaks(rp, distance=period * 0.7, height=0.15)
        ip = ink[:, x0:x0 + 160].mean(axis=1)
        for yb in pk:
            ys = np.arange(int(yb - 1.6 * period), int(yb + 0.6 * period))
            ys = ys[(ys >= 0) & (ys < H)]
            t = (yb - ys) / period
            acc += np.histogram(t, bins=bins, weights=ip[ys])[0]
    c = (bins[:-1] + bins[1:]) / 2
    return c, acc


def body_height(c, acc) -> dict:
    a = acc / acc.max()
    # x-height ≈ висота, де густина падає нижче 50% від піку (над базовою лінією)
    i0 = int(np.argmax(a))
    j = i0
    while j < len(a) - 1 and a[j] > 0.5:
        j += 1
    k = i0
    while k > 0 and a[k] > 0.5:
        k -= 1
    return dict(peak_t=round(float(c[i0]), 3), half_top_t=round(float(c[j]), 3), half_bottom_t=round(float(c[k]), 3))


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "inputs", "samples", "*.*")))
    out = {}
    os.makedirs(os.path.join(ROOT, "debug"), exist_ok=True)
    for f in files:
        rgb = load(f)
        ink, ruling, rel = masks(rgb)
        per = line_period(ruling, 0.3, 0.7)
        core = ink & (rel < np.percentile(rel[ink], 50))
        col = np.median(rgb[core], axis=0)
        col_all = np.median(rgb[ink], axis=0)
        sw = stroke_width(ink)
        sl = slant(ink)
        cc, acc = baseline_profile(ink, ruling, per)
        bh = body_height(cc, acc)
        name = os.path.basename(f)
        out[name] = dict(size=list(rgb.shape[1::-1]), line_step_px=round(per, 1),
                         ink_core_rgb=[int(c) for c in col], ink_all_rgb=[int(c) for c in col_all],
                         stroke_px=round(sw, 2), slant_deg=sl, body=bh,
                         ink_fraction=round(float(ink.mean()), 4))
        print(name, out[name])
        dbg = rgb.copy()
        dbg[ink] = (255, 0, 0)
        dbg[ruling & ~ink] = (0, 200, 0)
        Image.fromarray(dbg).resize((rgb.shape[1] // 3, rgb.shape[0] // 3)).save(
            os.path.join(ROOT, "debug", f"mask_{name.rsplit('.', 1)[0]}.jpg"), quality=85)
    keys = ["line_step_px", "stroke_px", "slant_deg"]
    summary = {k: round(float(np.median([v[k] for v in out.values()])), 3) for k in keys}
    summary["ink_core_rgb"] = [int(np.median([v["ink_core_rgb"][i] for v in out.values()])) for i in range(3)]
    summary["ink_all_rgb"] = [int(np.median([v["ink_all_rgb"][i] for v in out.values()])) for i in range(3)]
    for k in ["peak_t", "half_top_t", "half_bottom_t"]:
        summary[k] = round(float(np.median([v["body"][k] for v in out.values()])), 3)
    out["_summary"] = summary
    print("SUMMARY", summary)
    with open(os.path.join(ROOT, "debug", "style_measurements.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    sys.exit(main())

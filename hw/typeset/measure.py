"""⑥ Геометрія дробів з ВАШИХ фото (inputs/samples/IMG_*.JPG).

  python -m hw typeset measure   → out/stage6/measure/ (підписані дроби + fractions.json + fractions_fit.yaml)

Риска дробу — довга тонка горизонталь (не лінія зошита), над якою є чисельник, а під нею — знаменник.
Для кожного дробу (у кроках лінії):
  bar_h        висота риски над лінією зошита під нею (базовою лінією рядка)
  num_h/den_h  висота чорнила чисельника / знаменника
  num_gap/den_gap  проміжок риска–чисельник / риска–знаменник
  over_l/over_r    на скільки риска виступає за ширший з чисельника й знаменника (зліва/справа)
  thick        товщина риски; tilt — нахил (крок/крок, + — вгору праворуч); bow — прогин посередині
  den_base     низ знаменника відносно базової лінії (0 — стоїть на лінії)
"""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np
import yaml
from PIL import Image

from ..spacing.measure import load_page

DEFAULTS = {
    "bar_max_h": 0.09,          # риска не товща (кроки)
    "bar_min_w": 0.32,          # і не коротша
    "bar_min_aspect": 5.0,      # ширина / висота
    "search": 0.75,             # де шукати чисельник/знаменник над/під рискою (кроки)
    "min_area": 0.004,          # компоненти, менші за це (частка кроку²), — шум
    "min_cover": 0.15,          # чисельник/знаменник мають накривати ≥ цієї частки ширини риски
    "paper_min": 140,           # навколо риски — світлий папір (не край сторінки, не спіраль), яскравість 0–255
    "part_h": [0.15, 0.95],     # висота чисельника/знаменника (кроки) — інакше це не дріб
    "center_tol": 0.45,         # центр чисельника/знаменника — не далі від центру риски (частка ширини риски)
}


def _bar_line(m: np.ndarray):
    """Пікселі риски → нахил, прогин, товщина (у px)."""
    ys, xs = np.nonzero(m)
    if len(xs) < 5:
        return 0.0, 0.0, 0.0
    cols = np.unique(xs)
    yc = np.array([ys[xs == c].mean() for c in cols])
    th = float(np.median([np.ptp(ys[xs == c]) + 1 for c in cols]))
    k = np.polyfit(cols, yc, 2) if len(cols) > 5 else [0.0, *np.polyfit(cols, yc, 1)]
    x0, x1 = cols.min(), cols.max()
    line = np.polyval(np.polyfit(cols, yc, 1), cols)
    mid = (x0 + x1) / 2
    bow = float(np.polyval(k, mid) - np.interp(mid, cols, line))      # + — прогин униз (y вниз)
    slope = float(-np.polyfit(cols, yc, 1)[0])                         # + — вгору праворуч
    return slope, bow, th


def measure_photo(path: str, out_dir: str | None, cfg: dict) -> list[dict]:
    P = load_page(path)
    ink, st = P.ink, P.step
    n, lab, stats, cen = cv2.connectedComponentsWithStats(ink, 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= cfg["min_area"] * st * st
    name = os.path.splitext(os.path.basename(path))[0]
    out = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if not (h <= cfg["bar_max_h"] * st and w >= cfg["bar_min_w"] * st and w >= cfg["bar_min_aspect"] * h):
            continue
        below = P.rows[P.rows > y + h / 2]
        if not len(below):
            continue
        base = float(below.min())
        bar_y = y + h / 2
        if (base - bar_y) > 1.6 * st:                  # далеко від лінії — не дріб у рядку
            continue
        num, den = [], []
        for j in range(1, n):
            if j == k or not keep[j]:
                continue
            xj, yj, wj, hj, _ = stats[j]
            cx = xj + wj / 2
            if not (x - 0.1 * st <= cx <= x + w + 0.1 * st):
                continue
            if yj + hj <= y + 2 and y - (yj + hj) < cfg["search"] * st:
                num.append(j)
            elif yj >= y + h - 2 and yj - (y + h) < cfg["search"] * st:
                den.append(j)
        if not num or not den:
            continue
        box = lambda js: (min(stats[j][0] for j in js), min(stats[j][1] for j in js),
                          max(stats[j][0] + stats[j][2] for j in js), max(stats[j][1] + stats[j][3] for j in js))
        nx0, ny0, nx1, ny1 = box(num)
        dx0, dy0, dx1, dy1 = box(den)
        if (nx1 - nx0) < cfg["min_cover"] * w or (dx1 - dx0) < cfg["min_cover"] * w:
            continue
        # фільтри: папір навколо, розумні розміри, центровано
        pad = int(0.15 * st)
        reg = P.rgb[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad].astype(float).mean(2)
        regm = ink[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] == 0
        if not regm.any() or float(np.median(reg[regm])) < cfg["paper_min"]:
            continue
        lo, hi = cfg["part_h"]
        if not (lo * st <= ny1 - ny0 <= hi * st and lo * st <= dy1 - dy0 <= hi * st):
            continue
        bc = x + w / 2
        if abs((nx0 + nx1) / 2 - bc) > cfg["center_tol"] * w or abs((dx0 + dx1) / 2 - bc) > cfg["center_tol"] * w:
            continue
        slope, bow, th = _bar_line(lab[y:y + h, x:x + w] == k)
        wide0, wide1 = min(nx0, dx0), max(nx1, dx1)
        f = {
            "id": f"{name}:{k}", "photo": name, "step_px": st,
            "bar_h": (base - bar_y) / st,
            "num_h": (ny1 - ny0) / st, "den_h": (dy1 - dy0) / st,
            "num_gap": (y - ny1) / st, "den_gap": (dy0 - (y + h)) / st,
            "over_l": (wide0 - x) / st * -1, "over_r": (x + w - wide1) / st,
            "thick": th / st, "tilt": slope, "bow": bow / st,
            "den_base": (base - dy1) / st,
            "bar_w": w / st, "box": [int(x), int(y), int(w), int(h)],
        }
        f = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in f.items()}
        out.append(f)
        if out_dir:
            pad = int(0.3 * st)
            Y0, Y1 = max(0, int(min(ny0, y) - pad)), min(ink.shape[0], int(max(dy1, base) + pad))
            X0, X1 = max(0, int(wide0 - pad)), min(ink.shape[1], int(wide1 + pad))
            crop = P.rgb[Y0:Y1, X0:X1].copy()
            cv2.rectangle(crop, (x - X0, y - Y0), (x + w - X0, y + h - Y0), (230, 0, 0), 1)
            cv2.rectangle(crop, (nx0 - X0, ny0 - Y0), (nx1 - X0, ny1 - Y0), (0, 150, 0), 1)
            cv2.rectangle(crop, (dx0 - X0, dy0 - Y0), (dx1 - X0, dy1 - Y0), (0, 0, 220), 1)
            cv2.line(crop, (0, int(base - Y0)), (crop.shape[1], int(base - Y0)), (255, 150, 0), 1)
            Image.fromarray(crop).save(os.path.join(out_dir, f"{name}_{k}.png"))
    return out


def measure_all(src: str, out_dir: str, cfg: dict | None = None) -> str:
    cfg = cfg or DEFAULTS
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "*.png")):
        os.remove(old)
    allf = []
    for p in sorted(glob.glob(os.path.join(src, "IMG_*.JPG"))):
        fs = measure_photo(p, out_dir, cfg)
        allf += fs
        print(f"  {os.path.basename(p)}: дробів {len(fs)}")
    path = os.path.join(out_dir, "fractions.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"params": cfg, "fractions": allf}, fh, ensure_ascii=False, indent=0)
    return path


FIELDS = ("bar_h", "num_h", "den_h", "num_gap", "den_gap", "over_l", "over_r", "thick", "tilt", "bow", "den_base")


def fit(path: str, labels: str | None = None) -> dict:
    """Медіани й розкид кожної величини. labels — yaml зі списком accept (перевірені вручну дроби);
    без нього — усі знайдені (з хибними)."""
    with open(path, encoding="utf-8") as fh:
        fr = json.load(fh)["fractions"]
    if labels and os.path.exists(labels):
        with open(labels, encoding="utf-8") as fh:
            ok = set((yaml.safe_load(fh) or {}).get("accept") or [])
        fr = [f for f in fr if f["id"] in ok]
    res = {"n": len(fr), "ids": [f["id"] for f in fr]}
    for f in FIELDS:
        v = np.array([x[f] for x in fr], float)
        if not len(v):
            continue
        res[f] = {"median": round(float(np.median(v)), 4), "q25": round(float(np.percentile(v, 25)), 4),
                  "q75": round(float(np.percentile(v, 75)), 4), "sd_robust": round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4)}
    return res


def write_fit(res: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Геометрія дробів, виміряна на ваших фото (python -m hw typeset measure). Кроки лінії.\n")
        yaml.safe_dump(res, fh, allow_unicode=True, sort_keys=False)
    return path

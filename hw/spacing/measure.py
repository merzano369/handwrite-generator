"""④ Виміри проміжків на ВАШИХ фото-зразках (inputs/samples/IMG_*.JPG).

  python -m hw spacing measure            → out/stage4/measure/<фото>_lineNN.png + gaps.json

Кроки:
  1. чорнило (синява й темність відносно місцевого паперу); лінії зошита (довгі тонкі горизонталі)
     прибираються й дають нахил сторінки, крок лінії (px) і базові лінії;
  2. символи рядка = компоненти чорнила, що перекриваються по горизонталі, злиті (= , i, дріб);
  3. проміжок між сусідніми символами — тією ж мірою, що й у генераторі (ink.InkGeometry), у кроках.
Картинки підписані номерами проміжків; підписані номери класифікуються в inputs/samples/spacing_labels.yaml,
з якого береться таблиця config/spacing.yaml (python -m hw spacing fit).
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from .ink import DEFAULTS as INK_DEFAULTS, InkGeometry, profile_from_mask
from .recognize import CHUNK

DEFAULTS = {
    "blue_min": 0.10,           # синява (OD) — з якої піксель чорнило
    "dark_min": 0.12,           # темність (OD) — і не світліший за це
    "rule_len": 201,            # лінія зошита: горизонтальний штрих не коротший (px)
    "rule_blue": 0.03,          # поріг синяви для пошуку ліній зошита (світліші за чорнило)
    "rule_cut_len": 61,         # для вирізання ліній: горизонтальні відрізки не коротші (px)
    "rule_thick": 0.14,         # лінія зошита тонша за це (кроки); товстіші горизонталі — чорнило
    "merge_overlap": 0.45,      # компоненти з горизонтальним перекриттям ≥ цієї частки — один символ
    "min_area": 0.006,          # дрібніші компоненти — шум (частка кроку², напр. 0,006·125² ≈ 94 px)
    "max_gap": 1.2,             # проміжки більші (кроки) — не міряються (кінець фрагмента)
    "max_height": 1.6,          # вищі компоненти — поле, спіраль (кроки)
    "rule_rest_h": 0.06,        # залишки ліній зошита: не вищі за це …
    "rule_rest_w": 0.7,         # … і не коротші за це (кроки)
}


@dataclass
class Sym:
    x0: int
    x1: int
    y0: int
    y1: int
    labels: list = field(default_factory=list)


def ink_mask(rgb: np.ndarray, cfg: dict) -> np.ndarray:
    im = rgb.astype(np.float32)
    H, W, _ = im.shape
    small = cv2.resize(im, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    paper = np.stack([cv2.resize(cv2.dilate(small[..., c], np.ones((9, 9))), (W, H)) for c in range(3)], 2)
    paper = cv2.GaussianBlur(paper, (0, 0), 20)
    od = np.clip(-np.log(np.clip(im, 1, None) / np.maximum(paper, 1)), 0, None)
    blue = 0.5 * (od[..., 0] + od[..., 1]) - od[..., 2]
    m = ((blue > cfg["blue_min"]) & (od.mean(2) > cfg["dark_min"])).astype(np.uint8)
    light = (blue > cfg["rule_blue"]).astype(np.uint8)          # лінії зошита світліші за чорнило
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), light


def rules(m: np.ndarray, cfg: dict) -> np.ndarray:
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, cfg["rule_len"]), np.uint8))


def deskew_angle(rl: np.ndarray) -> float:
    ys, xs = np.nonzero(rl[:, ::4])
    if len(ys) < 100:
        return 0.0
    best, ba = -1, 0.0
    for a in np.linspace(-3, 3, 61):                    # кут, за якого лінії найчіткіше по рядках
        t = math.tan(math.radians(a))
        y = (ys - xs * 4 * t).astype(int)
        y = y[(y >= 0) & (y < rl.shape[0])]
        h = np.bincount(y, minlength=rl.shape[0])
        s = float((h.astype(float) ** 2).sum())
        if s > best:
            best, ba = s, a
    return ba


def rule_rows(rl: np.ndarray) -> tuple[np.ndarray, float]:
    """Лінії зошита: піки рядкового профілю довгих горизонталей, що йдуть РІВНОМІРНИМ кроком
    (довгі риски дробів, подвійні краї товстої лінії — не лінії зошита)."""
    prof = rl.sum(1).astype(float)
    prof = np.convolve(prof, np.ones(5) / 5, "same")
    thr = 0.25 * prof.max()
    peaks = [y for y in range(2, len(prof) - 2) if prof[y] > thr and prof[y] == prof[y - 2:y + 3].max()]
    if len(peaks) < 3:
        return np.array(peaks), 130.0
    d = np.diff(peaks)
    big = d[d > 60]
    step = float(np.median(big)) if len(big) else 130.0
    # уточнення кроку: медіана відстаней, близьких до оцінки
    near = d[(d > 0.8 * step) & (d < 1.2 * step)]
    if len(near):
        step = float(np.median(near))
    rows = []
    for y in peaks:                                  # з близьких (< 0,75 кроку) лишається сильніший
        if rows and y - rows[-1] < 0.75 * step:
            if prof[y] > prof[rows[-1]]:
                rows[-1] = y
            continue
        rows.append(y)
    return np.array(rows), step


def symbols(ink: np.ndarray, base: int, step: float, cfg: dict) -> list[Sym]:
    """Символи рядка над базовою base: компоненти з центром у (base − step, base + 0,15·step]."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    comps = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < cfg["min_area"] * step * step or h > cfg["max_height"] * step:
            continue
        if h <= cfg["rule_rest_h"] * step and w >= cfg["rule_rest_w"] * step:
            continue
        cy = cen[k][1]
        if base - step < cy <= base + 0.15 * step:
            comps.append(Sym(x, x + w, y, y + h, [k]))
    comps.sort(key=lambda s: s.x0)
    out: list[Sym] = []
    for c in comps:                                    # злиття перекритих по горизонталі
        if out:
            p = out[-1]
            ov = min(p.x1, c.x1) - max(p.x0, c.x0)
            if ov >= cfg["merge_overlap"] * min(p.x1 - p.x0, c.x1 - c.x0):
                p.x0, p.x1, p.y0, p.y1 = min(p.x0, c.x0), max(p.x1, c.x1), min(p.y0, c.y0), max(p.y1, c.y1)
                p.labels += c.labels
                continue
        out.append(c)
    return out, lab


@dataclass
class Page:
    """Фото-сторінка, вирівняна за лініями зошита."""
    rgb: np.ndarray            # вирівняне фото
    ink: np.ndarray            # маска чорнила без ліній зошита
    rows: np.ndarray           # y ліній зошита (базові лінії), px
    step: float                # крок ліній, px
    angle: float


def load_page(path: str, cfg: dict | None = None) -> Page:
    cfg = cfg or DEFAULTS
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))   # фото телефона: поворот з EXIF
    m, light = ink_mask(rgb, cfg)
    ang = deskew_angle(rules(light, cfg))
    H, W = m.shape
    R = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    m = cv2.warpAffine(m, R, (W, H), flags=cv2.INTER_NEAREST)
    light = cv2.warpAffine(light, R, (W, H), flags=cv2.INTER_NEAREST)
    rgb = cv2.warpAffine(rgb, R, (W, H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    rows, step = rule_rows(rules(light, cfg))
    # вирізати лінії зошита: довгі тонкі горизонталі (тонше за rule_thick); штрихи, що перетинають
    # лінію, з'єднуються назад вертикальним закриттям
    hor = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((1, cfg["rule_cut_len"]), np.uint8))
    thick = cv2.morphologyEx(hor, cv2.MORPH_OPEN, np.ones((max(3, int(cfg["rule_thick"] * step)), 1), np.uint8))
    rule_px = hor & (1 - thick)
    ink = (m & (1 - cv2.dilate(rule_px, np.ones((3, 1), np.uint8)))).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((max(3, int(0.05 * step)), 1), np.uint8))
    return Page(rgb, ink, rows, step, float(ang))


def measure_photo(path: str, out_dir: str, cfg: dict, ink_cfg: dict, matcher=None, classifier=None) -> list[dict]:
    P = load_page(path, cfg)
    rgb, ink, rows, step, ang = P.rgb, P.ink, P.rows, P.step, P.angle
    H, W = ink.shape
    geo = InkGeometry(ink_cfg)
    name = os.path.splitext(os.path.basename(path))[0]
    res = []
    for li, base in enumerate(rows):
        syms, lab = symbols(ink, int(base), step, cfg)
        if len(syms) < 2:
            continue
        profs, keys, cls = [], [], []
        for s in syms:
            sub = np.isin(lab[s.y0:s.y1, s.x0:s.x1], s.labels)
            profs.append(profile_from_mask(sub, base - s.y0, step, ink_cfg["row_bin"], 1))
            k, c, _ = matcher.match(sub, base - s.y0, step) if matcher else ("?", CHUNK, 0.0)
            keys.append(k)
            cls.append(c)
        if classifier is not None:
            cls = classifier.contextual(keys, cls)
        gaps = []
        for i in range(len(syms) - 1):
            a, b = syms[i], syms[i + 1]
            box = (b.x0 - a.x1) / step
            if box > cfg["max_gap"]:
                continue
            d = box + geo.touch(profs[i], 1.0, 0.0, profs[i + 1], 1.0, 0.0)
            db = box + geo.touch(profs[i], 1.0, 0.0, profs[i + 1], 1.0, 0.0, 0.0)   # між рамками чорнила
            gaps.append({"id": f"{name}:{li:02d}:{i:02d}", "line": li, "i": i, "ink": round(float(d), 4), "ink_box": round(float(db), 4),
                         "lk": keys[i], "rk": keys[i + 1], "lc": cls[i], "rc": cls[i + 1],
                         "box": round(float(box), 4), "left": [int(a.x0), int(a.y0), int(a.x1), int(a.y1)],
                         "right": [int(b.x0), int(b.y0), int(b.x1), int(b.y1)]})
        if not gaps:
            continue
        res += gaps
        # підписана картинка рядка
        y0 = int(max(0, base - 1.3 * step)); y1 = int(min(H, base + 0.6 * step))
        x0 = max(0, min(s.x0 for s in syms) - 20); x1 = min(W, max(s.x1 for s in syms) + 20)
        crop = rgb[y0:y1, x0:x1].copy()
        crop = cv2.copyMakeBorder(crop, 60, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for s, k, c in zip(syms, keys, cls):
            cv2.rectangle(crop, (s.x0 - x0, s.y0 - y0 + 60), (s.x1 - x0, s.y1 - y0 + 60), (180, 180, 180), 1)
            tag = (c[:3] if c != CHUNK else "~") + ("" if k == "?" or not k.isascii() else ":" + k)
            cv2.putText(crop, tag, (s.x0 - x0, y1 - y0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 0, 140), 1)
        for g in gaps:
            xa, xb = g["left"][2] - x0, g["right"][0] - x0
            xm = (xa + xb) // 2
            cv2.line(crop, (xm, 60), (xm, y1 - y0 + 60), (230, 60, 60), 1)
            cv2.putText(crop, f"{g['i']}", (xm - 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2)
            cv2.putText(crop, f"{g['ink'] * 100:.0f}", (xm - 12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 90, 0), 2)
        Image.fromarray(crop).save(os.path.join(out_dir, f"{name}_line{li:02d}.png"))
    return res, {"angle": float(ang), "step_px": float(step), "rows": [int(r) for r in rows]}


def measure_all(src: str, out_dir: str, cfg: dict | None = None, ink_cfg: dict | None = None,
                matcher=None, classifier=None) -> str:
    cfg = cfg or DEFAULTS
    ink_cfg = ink_cfg or INK_DEFAULTS
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "*.png")):
        os.remove(old)
    allg, info = [], {}
    for p in sorted(glob.glob(os.path.join(src, "IMG_*.JPG"))):
        g, inf = measure_photo(p, out_dir, cfg, ink_cfg, matcher, classifier)
        allg += g
        info[os.path.basename(p)] = inf
        print(f"  {os.path.basename(p)}: крок {inf['step_px']:.1f} px, нахил {inf['angle']:.2f}°, проміжків {len(g)}")
    path = os.path.join(out_dir, "gaps.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"params": {"measure": cfg, "ink": ink_cfg}, "photos": info, "gaps": allg}, fh, ensure_ascii=False, indent=0)
    return path

"""Сира клітинка (RGB) → альфа чорнила. Форма штриха НЕ змінюється.

Як: оптична густина OD = −ln(I / папір) по каналах. Синє чорнило поглинає червоне й зелене
світло й пропускає синє, тому «синява» = mean(OD_R, OD_G) − OD_B > 0. Сіра друкована розмітка
(пунктир, підпис, кружечки) поглинає всі канали однаково → синява ≈ 0, тож вона відпадає сама,
а там, де штрих перетинає пунктир, чорнило не губиться (сірий додає однаково до всіх каналів).

Альфа = синява / синява ядра штриха (перцентиль по всьому набору), обрізана до 0..1.
Бліді ділянки лишаються блідими — нічого не домальовується й не прибирається,
крім шумового порогу (alpha < noise_floor → 0).

Результат: glyphs/derived/<source>/<file>.png (L, альфа, кроп за чорнилом) + index.json.
Сирі клітинки не змінюються.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from ..core import config as C

DEFAULTS = {
    "paper_percentile": 90,      # папір клітинки = цей перцентиль яскравості по кожному каналу
    "core_percentile": 92,       # «повне» чорнило = цей перцентиль синяви серед пікселів штриха
    "stroke_min": 0.12,          # з якої синяви піксель вважається штрихом (лише для оцінки ядра)
    "noise_floor": 0.06,         # альфа нижче — шум сканера/JPEG → 0
    "bbox_alpha": 0.2,           # межі гліфа = рамка пікселів з альфою вище цього
    "bbox_min_area": 6,          # окремі цятки, менші за це (px), не розширюють рамку (але лишаються в альфі)
    "pad_px": 2,                 # запас навколо рамки
}


def blueness(rgb: np.ndarray, paper_pct: float) -> np.ndarray:
    x = rgb.astype(np.float32)
    paper = np.percentile(x.reshape(-1, 3), paper_pct, axis=0)
    paper = np.maximum(paper, 1.0)
    od = -np.log(np.clip(x, 1.0, None) / paper[None, None, :])
    od = np.clip(od, 0.0, None)
    return (0.5 * (od[..., 0] + od[..., 1]) - od[..., 2]).astype(np.float32)


def ink_bbox(alpha: np.ndarray, thr: float, min_area: int):
    import cv2
    m = (alpha > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area]
    if not keep:
        return None
    x0 = min(st[k, 0] for k in keep)
    y0 = min(st[k, 1] for k in keep)
    x1 = max(st[k, 0] + st[k, 2] for k in keep)
    y1 = max(st[k, 1] + st[k, 3] for k in keep)
    return int(x0), int(y0), int(x1), int(y1)


def derive(raw_dir: str, out_dir: str, cfg: dict | None = None) -> dict:
    cfg = cfg or C.load("derive", DEFAULTS)
    with open(os.path.join(raw_dir, "index.json"), encoding="utf-8") as fh:
        raw = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    cells = [m for lst in raw["glyphs"].values() for m in lst]
    blue = {}
    samples = []
    for m in cells:
        rgb = np.asarray(Image.open(os.path.join(raw_dir, m["file"])).convert("RGB"))
        b = blueness(rgb, cfg["paper_percentile"])
        blue[m["file"]] = b
        v = b[b > cfg["stroke_min"]]
        if v.size:
            samples.append(v)
    core = float(np.percentile(np.concatenate(samples), cfg["core_percentile"])) if samples else 1.0
    out = {"source": raw_dir.replace("\\", "/"), "core_blueness": round(core, 4), "params": cfg, "glyphs": {}}
    empty = []
    for key, lst in raw["glyphs"].items():
        res = []
        for m in lst:
            a = np.clip(blue[m["file"]] / core, 0.0, 1.0)
            a[a < cfg["noise_floor"]] = 0.0
            bb = ink_bbox(a, cfg["bbox_alpha"], cfg["bbox_min_area"])
            if bb is None:
                empty.append(m["file"])
                continue
            p = cfg["pad_px"]
            H, W = a.shape
            x0, y0 = max(0, bb[0] - p), max(0, bb[1] - p)
            x1, y1 = min(W, bb[2] + p), min(H, bb[3] + p)
            crop = a[y0:y1, x0:x1]
            Image.fromarray(np.round(crop * 255).astype(np.uint8), "L").save(os.path.join(out_dir, m["file"]))
            res.append({**m, "crop": [x0, y0, x1, y1], "w": x1 - x0, "h": y1 - y0,
                        "baseline": round(m["baseline_px"] - y0, 2), "pad": p})
        if res:
            out["glyphs"][key] = res
    out["empty"] = empty
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    return out

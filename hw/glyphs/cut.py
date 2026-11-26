"""Сире вирізання клітинок шаблону гліфів — БЕЗ жодної обробки чорнила.

Єдина геометрична операція — вирівнювання аркуша за ArUco-маркерами (інакше клітинку не знайти).
Масштаб вирівнювання = рідна роздільність зображення (без збільшення), інтерполяція Lanczos.
Кожна клітинка зберігається як RGB PNG (без стиснення з втратами): папір, пунктир, підпис — усе як на фото.

  python -m hw cut inputs/samples/scan glyphs/scan
  python -m hw cut inputs/samples/template glyphs/photo
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYOUT = os.path.join(ROOT, "hw", "data", "template_layout.json")


def detect(gray):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        s = 0.5
        corners, ids, _ = det.detectMarkers(cv2.resize(gray, None, fx=s, fy=s))
        if ids is None:
            return []
        corners = [c / s for c in corners]
    return [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]


def rectify(rgb, layout):
    marks = detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if not marks:
        raise RuntimeError("маркери не знайдено")
    by_page = defaultdict(list)
    for i, c in marks:
        by_page[i // 4 + 1].append((i, c))
    page = max(by_page, key=lambda p: len(by_page[p]))
    pg = layout["pages"][page - 1]
    mm = {m["id"]: np.array(m["corners"], np.float32) for m in pg["markers"]}
    pairs = [(c, mm[i]) for i, c in by_page[page] if i in mm]
    src = np.concatenate([p[0] for p in pairs]).astype(np.float32)
    dst_mm = np.concatenate([p[1] for p in pairs]).astype(np.float32)
    # рідна роздільність: середня довжина сторони маркера в px / його розмір у мм
    side_px = np.mean([np.linalg.norm(c - np.roll(c, 1, 0), axis=1).mean() for c, _ in pairs])
    R = float(side_px / layout["marker_mm"])
    Hm, _ = cv2.findHomography(src, dst_mm * R, cv2.RANSAC if len(src) >= 8 else 0, 3.0)
    W, H = int(round(layout["page_size"][0] * R)), int(round(layout["page_size"][1] * R))
    warped = cv2.warpPerspective(rgb, Hm, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return page, warped, R, len(pairs)


def main(src_dir, out_dir):
    layout = json.load(open(LAYOUT, encoding="utf-8"))
    os.makedirs(out_dir, exist_ok=True)
    index = {"source_dir": os.path.relpath(src_dir, ROOT).replace("\\", "/"), "step_mm": layout["step_mm"],
             "processing": "лише вирівнювання за ArUco (Lanczos, рідний масштаб) + кроп клітинки; чорнило не змінене",
             "glyphs": defaultdict(list)}
    files = sorted(f for f in glob.glob(os.path.join(src_dir, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))
    seen_pages = {}
    for f in files:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB"))
        page, warped, R, nm = rectify(rgb, layout)
        if page in seen_pages:
            print(f"  {os.path.basename(f)}: сторінка {page} вже була ({seen_pages[page]}) — пропуск")
            continue
        seen_pages[page] = os.path.basename(f)
        n = 0
        for c in layout["pages"][page - 1]["cells"]:
            x0, y0 = int(round(c["x"] * R)), int(round(c["y"] * R))
            x1, y1 = int(round((c["x"] + c["w"]) * R)), int(round((c["y"] + c["h"]) * R))
            crop = warped[y0:y1, x0:x1]
            name = f"{c['safe_id']}_v{c['variant']}.png"
            Image.fromarray(crop).save(os.path.join(out_dir, name), compress_level=6)
            index["glyphs"][c["key"]].append({
                "file": name, "key": c["key"], "variant": c["variant"], "kind": c["kind"], "lines": c["lines"],
                "label": c["label"], "w_px": crop.shape[1], "h_px": crop.shape[0],
                "px_per_mm": round(R, 4), "step_px": round(layout["step_mm"] * R, 2),
                "baseline_px": round((c["baseline"] - c["y"]) * R, 2),
                "guides_px": [round((g - c["y"]) * R, 2) for g in c.get("guides", [])],
                "page": page, "source": os.path.basename(f)})
            n += 1
        print(f"  {os.path.basename(f)}: сторінка {page}, маркерів {nm}/4, {R:.2f} px/мм, клітинок {n}")
    missing = sorted(set(range(1, len(layout["pages"]) + 1)) - set(seen_pages))
    if missing:
        print("  УВАГА: немає сторінок", missing)
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=1)
    print(f"→ {out_dir}: {sum(len(v) for v in index['glyphs'].values())} клітинок")


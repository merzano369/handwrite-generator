"""Контрольний аркуш точок входу (зелений), виходу (червоний), входу після верхнього виходу (блакитний) для всіх малих українських літер.
Синім — вісь штриха, помаранчевим — кінці штриха, пунктир — базова лінія. Стрілка — напрямок хвостика."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .anchors import CYR_LOWER, DEFAULTS, axis, body_mask, endpoints


def anchor_sheet(lib, anchors: dict, out_path: str, scale: int = 3, width: int = 2000, only: str | None = None) -> str:
    tiles = []
    for key, recs in lib.recs.items():
        if len(key) != 1 or key not in CYR_LOWER or (only and key not in only):
            continue
        for r in recs:
            v = anchors["glyphs"].get(r.id)
            if v is None:
                continue
            a = lib.alpha(r)
            g = 255 - (1 - (1 - a) ** 2) * 200
            t = np.stack([g] * 3, 2).astype(np.uint8)
            sk = axis(a, DEFAULTS["axis_threshold"], max(2, int(DEFAULTS["spur_len"] * r.step_px)))
            sk &= body_mask(a, DEFAULTS["axis_threshold"])
            t[sk] = [150, 150, 255]
            b = int(round(r.baseline_px))
            if b < t.shape[0]:
                t[b, ::2] = [0, 160, 0]
            t = cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            for nm, col in (("entry", (0, 170, 0)), ("exit", (220, 0, 0)), ("entry_top", (0, 170, 200))):
                p = v.get(nm)
                if p:
                    c = (int(p["x"] * scale), int(p["y"] * scale))
                    cv2.circle(t, c, 3 * scale, col, 3)
                    if p["dir"]:
                        e = (int(c[0] + p["dir"][0] * 13 * scale), int(c[1] + p["dir"][1] * 13 * scale))
                        cv2.arrowedLine(t, c, e, col, 2, tipLength=0.3)
            t = np.pad(t, ((22, 0), (0, 0), (0, 0)), constant_values=255)
            cv2.putText(t, f"{r.id[-2:]}", (2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            tiles.append(t)
    H = max(t.shape[0] for t in tiles)
    rows, row, w = [], [], 0
    for t in tiles:
        t = np.pad(t, ((0, H - t.shape[0]), (0, 8), (0, 0)), constant_values=225)
        if w + t.shape[1] > width:
            rows.append(np.concatenate(row, 1)); row, w = [], 0
        row.append(t); w += t.shape[1]
    rows.append(np.concatenate(row, 1))
    W = max(r.shape[1] for r in rows)
    img = np.concatenate([np.pad(r, ((0, 8), (0, W - r.shape[1]), (0, 0)), constant_values=225) for r in rows], 0)
    Image.fromarray(img).save(out_path)
    return out_path

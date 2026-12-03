"""Прев'ю розмиття: карта поля на фоні, було/стало на сторінці (out/stage6/blur/)."""
from __future__ import annotations

import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_SRC_COLORS = {"edges": (230, 60, 30), "lines:ruled": (30, 120, 230), "lines:margin": (200, 30, 200)}


def _font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def field_map(geom, field, samples, out: str, width: int = 1100, ellipse_k: float = 28.0) -> str:
    """Фон зменшено; точки вимірів (колір — джерело); у центрі кожної зони — еліпс розмиття (×ellipse_k)."""
    img = Image.fromarray(geom.image())
    k = width / geom.W
    img = img.resize((width, int(geom.H * k)), Image.LANCZOS)
    dr = ImageDraw.Draw(img)
    if samples is not None:
        for x, y, src in zip(samples.x, samples.y, samples.src):
            c = _SRC_COLORS.get(src, (0, 0, 0))
            dr.ellipse([x * k - 2, y * k - 2, x * k + 2, y * k + 2], fill=c)
    gx, gy = field.grid
    f = _font(18)
    for j in range(gy):
        for i in range(gx):
            cx, cy = (i + 0.5) * geom.W / gx, (j + 0.5) * geom.H / gy
            C = field.cov(cx, cy)
            ev, V = np.linalg.eigh(C)
            ang = math.degrees(math.atan2(V[1, 1], V[0, 1]))
            ax = [math.sqrt(max(e, 0)) * ellipse_k for e in ev[::-1]]
            pts = cv2.ellipse2Poly((int(cx * k), int(cy * k)), (int(ax[0]), int(ax[1])), int(round(ang)), 0, 360, 10)
            dr.polygon([tuple(p) for p in pts], outline=(20, 140, 40), width=3)
            sx = math.sqrt(max(C[0, 0], 0))
            sy = math.sqrt(max(C[1, 1], 0))
            dr.text((cx * k - 45, cy * k + ax[0] + 4), f"σx {sx:.2f}  σy {sy:.2f}", fill=(20, 100, 30), font=f)
    legend = ["точки: червоні — краї аркуша/дірок, сині — лінії розлиновки, фіолетові — лінія поля",
              f"еліпс — розмиття ×{ellipse_k:g}; змаз: m = {field.m:.3f} px², напрямок {field.angle_deg:.0f}°"]
    for n, t in enumerate(legend):
        dr.rectangle([6, 6 + n * 26, 12 + dr.textlength(t, font=f), 30 + n * 26], fill=(255, 255, 255))
        dr.text((10, 8 + n * 26), t, fill=(0, 0, 0), font=f)
    img.save(out)
    return out


def before_after(bg: np.ndarray, A0: np.ndarray, A1: np.ndarray, T, centers, out: str, half: int = 70,
                 zoom: int = 4, titles=("було", "стало")) -> str:
    """Шматки сторінки (центри centers) до/після розмиття, збільшені ×zoom (без згладжування), поруч."""
    T = np.asarray(T, np.float32)

    def comp(A):
        return np.clip(bg * (1.0 - A[..., None] * (1.0 - T[None, None, :])) + 0.5, 0, 255).astype(np.uint8)

    I0, I1 = comp(A0), comp(A1)
    tiles = []
    f = _font(22)
    for (cx, cy) in centers:
        y0, x0 = int(max(0, cy - half)), int(max(0, cx - half))
        row = []
        for I, title in ((I0, titles[0]), (I1, titles[1])):
            c = Image.fromarray(I[y0:y0 + 2 * half, x0:x0 + 2 * half]).resize((2 * half * zoom, 2 * half * zoom),
                                                                                Image.NEAREST)
            ImageDraw.Draw(c).text((8, 6), title, fill=(200, 0, 0), font=f)
            row.append(np.asarray(c))
        tiles.append(np.hstack([row[0], np.full((row[0].shape[0], 8, 3), 255, np.uint8), row[1]]))
    sheet = np.vstack([np.vstack([t, np.full((8, t.shape[1], 3), 255, np.uint8)]) for t in tiles])
    Image.fromarray(sheet).save(out)
    return out


def ink_centers(A: np.ndarray, geom, n: int = 3, half: int = 70) -> list[tuple[int, int]]:
    """n точок із чорнилом біля лінії розлиновки (верх, середина, низ сторінки) — для шматків було/стало."""
    ys, xs = np.nonzero(A > 0.5)
    if len(ys) == 0:
        return []
    out = []
    for q in np.linspace(0.15, 0.85, n):
        yq = np.quantile(ys, q)
        sel = np.abs(ys - yq) < 40
        xq = np.median(xs[sel])
        out.append((int(np.clip(xq, half, geom.W - half)), int(np.clip(yq, half, geom.H - half))))
    return out


def blur_sheets(S, src: list[str], out_dir: str, pages: int = 2) -> list[str]:
    """Карти поля обох фонів + було/стало на перших сторінках розмітки src."""
    from ...pipeline import collect
    from ...render import page as RP
    os.makedirs(out_dir, exist_ok=True)
    blur = S.blur
    if blur is None:
        raise SystemExit("blur.enabled: false — увімкніть config/blur.yaml")
    paths = []
    if blur.fields is not None:
        for key, g in S.geoms().items():
            f = blur.fields.field(g)
            smp = blur.fields.estimator.samples(g)
            paths.append(field_map(g, f, smp, os.path.join(out_dir, f"field_{key}.png")))
    L = S.compose(collect(src))
    T = S.cfg["ink"]["transmittance"]
    for p in L.pages[:pages]:
        A0 = RP.ink_layer(p, S.raster, S.cfg["layout"]["text_scale"], (p.geom.H, p.geom.W), S.joins, S.typeset)
        A1 = blur.apply(A0, p.geom)
        bg = p.geom.image().astype(np.float32)
        paths.append(before_after(bg, A0, A1, T, ink_centers(A0, p.geom),
                                  os.path.join(out_dir, f"before_after_page{p.number:02d}.png")))
    S.raster.flush()
    return paths

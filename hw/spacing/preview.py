"""④ Прев'ю відступів:  python -m hw spacing preview  → out/stage4/spacing_preview.png

Кожен рядок — згенерований текст, над кожним проміжком: значення (×100, кроки між чорнилом)
і правило таблиці, з якого воно взялося (DIG|REL, REL|*, word …). Під згенерованим рядком —
той самий (або схожий) рядок з вашого фото в тому ж масштабі, щоб порівняти на око.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# (розмітка, фото, № лінії на фото після вирівнювання — як у out/stage4/measure/<фото>_lineNN.png)
SAMPLES = [
    (r"$a=M(X)=1,06$ кг; $P(X<1)=0,05$", "IMG_0425.JPG", 3),
    (r"$P(|X-a|<\delta)=2\varphi(\frac{\delta}{\sigma})$", "IMG_0426.JPG", 3),
    (r"$q=1-p=1-0,1586=0,8414$ – ймов. протилежної події", "IMG_0426.JPG", 6),
    (r"$P(X<1)=\varphi(\frac{1-1,06}{\sigma})-\varphi(-\infty)=\varphi(-\frac{0,06}{\sigma})+0,5$", "IMG_0425.JPG", 9),
]

ABBR = {"LETTER": "LET", "DIGIT": "DIG", "WORD": "WRD", "FUNC": "FUN", "REL": "REL", "BIN": "BIN", "SLASH": "SLS",
        "PUNCT": "PUN", "DECIMAL": "DEC", "UNARY": "UNA", "OPEN": "OPN", "CLOSE": "CLS", "BAR": "BAR", "SYMBOL": "SYM"}


def _abbr(src: str) -> str:
    for k, v in ABBR.items():
        src = src.replace(k, v)
    return src


def annotate(img: np.ndarray, page, step: float, text_scale: float = 1.0) -> np.ndarray:
    """Підписати проміжки над рядком (img — RGB рендер сторінки з рівними лініями)."""
    out = img.copy()
    prev = None
    k = 0
    for pl in page.placed:
        b = pl.box
        if prev is not None and prev.line == pl.line and b.src:
            st = page.geom.step(pl.line, pl.x) * text_scale
            x_prev_end = prev.x + prev.box.w * st
            xm = int(round((x_prev_end + pl.x) / 2))
            y = int(round(page.geom.y(pl.line, pl.x) - 1.05 * step))
            row = k % 2
            col = (0, 110, 0) if b.src != "word" else (0, 70, 200)
            cv2.line(out, (xm, y + 8), (xm, int(page.geom.y(pl.line, pl.x) + 0.15 * step)), (235, 150, 150), 1)
            cv2.putText(out, f"{b.ink_gap * 100:.0f}", (xm - 9, y - 18 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                        cv2.LINE_AA)
            cv2.putText(out, _abbr(b.src), (xm - 18, y - 36 - 18 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                        (110, 110, 110), 1, cv2.LINE_AA)
            k += 1
        prev = pl
    return out


def photo_line(path: str, line: int, step_out: float) -> np.ndarray | None:
    from .measure import load_page
    P = load_page(path)
    if line >= len(P.rows):
        return None
    base = int(P.rows[line])
    y0, y1 = int(base - 1.25 * P.step), int(base + 0.55 * P.step)
    band = P.ink[max(0, y0):y1]
    cols = np.nonzero(band.sum(0) > 0)[0]
    if not len(cols):
        return None
    x0, x1 = max(0, cols.min() - 20), min(P.rgb.shape[1], cols.max() + 20)
    crop = P.rgb[max(0, y0):y1, x0:x1]
    k = step_out / P.step
    return cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def spacing_preview(S, out: str, samples=None, compare: bool = True, samples_dir: str | None = None) -> str:
    """S — pipeline.Setup. Рядки рендеряться тим самим конвеєром, що й сторінки."""
    from PIL import Image

    from ..background.geom import FlatGeom
    from ..layout import simple as LS
    from ..render import page as RP
    from .spacer import Spacer

    samples = samples or SAMPLES
    step = 120.0
    width = 2900
    lay = dict(S.cfg["layout"], header_title="", header_margin="")
    blocks = []
    for i, (text, photo, line) in enumerate(samples):
        g = FlatGeom(W=width, H=int(step * 2.2), step=step, top=step * 1.6, n=1, x0=40, x1=width - 40)
        spacer = Spacer(S.cfg["spacing"], S.rng.stream("spacing", "preview", i), profiles=S.spacer.profiles)
        L = LS.Layout(S.picker, spacer, lay, {"odd": g, "even": g}, S.lib.bank_words(), S.joiner,
                      S.make_typesetter(S.picker, spacer, f"spacing-preview-{i}"))
        L.add_task([text], first=True)
        pg = L.pages[0]
        img = RP.render_page(pg, S.raster, lay["text_scale"], S.cfg["ink"], S.joins, S.typeset)
        y = int(round(g.y(0, 0)))
        img[y:y + 1] = np.minimum(img[y:y + 1], np.array([170, 190, 220], np.uint8))
        img = annotate(img, pg, step, lay["text_scale"])
        right = int(max(p.x + p.box.w * step for p in pg.placed) + 40) if pg.placed else width
        img = img[:, :min(width, right)]
        cv2.putText(img, "generated", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
        parts = [img]
        if compare and photo:
            ph = photo_line(os.path.join(samples_dir, photo), line, step) if samples_dir else None
            if ph is not None:
                ph = ph.copy()
                cv2.putText(ph, f"photo {photo} line {line}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 0), 1)
                parts.append(ph)
        blocks += parts + [np.full((14, 10, 3), 255, np.uint8)]
    W = max(b.shape[1] for b in blocks)
    sheet = np.concatenate([np.pad(b, ((0, 0), (0, W - b.shape[1]), (0, 0)), constant_values=255) for b in blocks], 0)
    S.raster.flush()
    Image.fromarray(sheet).save(out)
    return out

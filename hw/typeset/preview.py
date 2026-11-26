"""⑥ Прев'ю формул:  python -m hw typeset preview  → out/stage6/typeset_preview.png

Кожен блок — формула з ваших розв'язків, складена генератором (зверху), і схожий рядок з вашого фото
в тому ж масштабі (знизу). Над кожною формулою — місце на рядок угору й униз, щоб високі конструкції
(дроби, інтеграли, системи) не обрізались (розстановку високих рядків на сторінці робить етап 6.2).
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# (розмітка, фото, № лінії на фото після вирівнювання, скільки ліній захопити вгору/вниз)
SAMPLES = [
    (r"$P(|X-a|<\delta)=2\varphi(\frac{\delta}{\sigma})$", "IMG_0428.JPG", 3, (1.3, 0.6)),
    (r"$P(|X|<10)=2\varphi(\frac{10}{20})=2\varphi(0,5)=2\cdot0,1915=0,383$", "IMG_0428.JPG", 4, (1.3, 0.6)),
    (r"$f(x)=\begin{cases}e^x, & x\le0\\ 0, & x>0\end{cases}$", "IMG_0428.JPG", 7, (1.4, 0.7)),
    (r"$F(x)=\int_{-\infty}^{x}f(t)dt$", "IMG_0428.JPG", 10, (1.4, 0.7)),
    (r"$F(x)=\int_{-\infty}^{x}e^tdt=e^t\Big|_{-\infty}^{x}=e^x-0=e^x$", "IMG_0428.JPG", 12, (1.4, 0.7)),
    (r"$M(X)=\frac{1}{\pi}\int_{-c}^{c}\frac{x\,dx}{\sqrt{c^2-x^2}}=-\frac{1}{\pi}\sqrt{c^2-x^2}\Big|_{-c}^{c}=-\frac{1}{\pi}(0-0)=0$",
     "IMG_0431.JPG", 6, (1.4, 0.8)),
    (r"$M(X^2)=\frac{1}{\pi}\int_{-c}^{c}\frac{x^2dx}{\sqrt{c^2-x^2}}=\bracket{x=c\sin t, & dx=c\cos t\,dt\\ \sqrt{c^2-x^2}=c\cos t\\ x=-c\Rightarrow t=-\frac{\pi}{2}, & x=c\Rightarrow t=\frac{\pi}{2}}=$",
     "IMG_0431.JPG", 8, (1.4, 1.6)),
    (r"$=\frac{c^2}{\pi}(\frac{t}{2}-\frac{\sin2t}{4})\Big|_{-\frac{\pi}{2}}^{\frac{\pi}{2}}=\frac{c^2}{\pi}(\frac{\pi}{4}+\frac{\pi}{4})=\frac{c^2}{2}$",
     "IMG_0431.JPG", 12, (1.4, 0.8)),
    (r"$\sigma(X)=\sqrt{\frac{c^2}{2}}=\frac{c}{\sqrt2}\approx0,707c$", "IMG_0431.JPG", 14, (1.3, 0.7)),
    (r"$F(x)=\begin{cases}0, & x\le-1\\ \frac{x+1}{2}, & -1<x\le1\\ 1, & x>1\end{cases}$", "IMG_0431.JPG", 17, (1.8, 1.4)),
    (r"$D(X)=M(X^2)-(M(X))^2=2-(-1)^2=1$", "IMG_0428.JPG", 24, (1.2, 0.6)),
]


def render_formula(S, text: str, step: float = 120.0, width: int = 3000, seed_key: str = "preview"):
    """Одна формула на білому з лініями: місце на 2 лінії вгору й 2 вниз. → (RGB, Layout)."""
    from ..background.geom import FlatGeom
    from ..layout import simple as LS
    from ..markup.inline import parse_line
    from ..render import page as RP
    from ..spacing.spacer import Spacer
    g = FlatGeom(W=width, H=int(step * 5), step=step, top=step * 2.6, n=2, x0=40, x1=width - 40)
    lay = dict(S.cfg["layout"], header_title="", header_margin="", blank_lines_between_tasks=0)
    spacer = Spacer(S.cfg["spacing"], S.rng.stream("spacing", seed_key), profiles=S.spacer.profiles)
    ts = S.make_typesetter(S.picker, spacer, seed_key)
    L = LS.Layout(S.picker, spacer, lay, {"odd": g, "even": g}, S.lib.bank_words(), S.joiner, ts)
    L.add_line(parse_line(text, S.lib.bank_words(), ts is not None))
    pg = L.pages[0]
    img = RP.render_page(pg, S.raster, lay["text_scale"], S.cfg["ink"], S.joins, S.typeset)
    for i in range(g.n):
        y = int(round(g.y(i, 0)))
        img[y:y + 1] = np.minimum(img[y:y + 1], np.array([170, 190, 220], np.uint8))
    right = int(max((p.x + p.box.w * step for p in pg.placed), default=400) + 40)
    return img[:, :min(width, right)], L, ts


def photo_crop(path: str, line: int, up_down, step_out: float):
    from ..spacing.measure import load_page
    P = load_page(path)
    if line >= len(P.rows):
        return None
    base = int(P.rows[line])
    y0, y1 = int(base - up_down[0] * P.step), int(base + up_down[1] * P.step)
    band = P.ink[max(0, y0):y1]
    cols = np.nonzero(band.sum(0) > 2)[0]
    if not len(cols):
        return None
    x0, x1 = max(0, cols.min() - 20), min(P.rgb.shape[1], cols.max() + 20)
    crop = P.rgb[max(0, y0):y1, x0:x1]
    k = step_out / P.step
    return cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def typeset_preview(S, out: str, samples_dir: str, samples=None, step: float = 120.0) -> str:
    from PIL import Image
    blocks, missing = [], set()
    for i, (text, photo, line, ud) in enumerate(samples or SAMPLES):
        img, L, ts = render_formula(S, text, step, seed_key=f"typeset-preview-{i}")
        if ts is not None:
            missing |= ts.missing
        cv2.putText(img, f"{i + 1}. generated", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
        blocks.append(img)
        ph = photo_crop(os.path.join(samples_dir, photo), line, ud, step) if photo else None
        if ph is not None:
            ph = ph.copy()
            cv2.putText(ph, f"photo {photo} line {line}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2)
            blocks.append(ph)
        blocks.append(np.full((24, 10, 3), 255, np.uint8))
    W = max(b.shape[1] for b in blocks)
    sheet = np.concatenate([np.pad(b, ((0, 0), (0, W - b.shape[1]), (0, 0)), constant_values=255) for b in blocks], 0)
    S.raster.flush()
    Image.fromarray(sheet).save(out)
    if missing:
        print("  немає гліфів для:", " ".join(sorted(missing)))
    return out

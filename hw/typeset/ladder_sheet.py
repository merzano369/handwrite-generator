"""⑥ Аркуш перевірки драбини високих знаків:  python -m hw typeset ladder → out/stage6/ladder/ladder_sheet.png

Кожна формула — двічі: «як було» (size: fixed — знак під фіксовану висоту) і «як стало» (size: natural — ваш
гліф як написаний, вищий ступінь / розтягування лише під високий вираз). Під кожним рядком — що взято для
кожного знака: ступінь (∫ / ∫@2 …), розтягнуто чи ні, висота чорнила (кроки).
"""
from __future__ import annotations

import os

import numpy as np

from .box import GlyphItem
from .tall import ink_rows

FORMULAS = [
    r"$\int x\,dx$",
    r"$\int_{0}^{1}x\,dx=\frac{1}{2}$",
    r"$\int_{-\infty}^{x}f(t)dt$",
    r"$\int\frac{a}{b}dx$",
    r"$\int_{-a}^{a}\frac{x\,dx}{\sqrt{a^2-x^2}}$",
    r"$\int\frac{\frac{a}{b}}{\frac{c}{d}}dx$",
    r"$\int\frac{\frac{\frac{a}{b}}{c}}{\frac{c}{\frac{d}{e}}}dx$",
    r"$\int_{-\frac{\pi}{2}}^{\frac{\pi}{2}}\frac{1-\cos2t}{2}dt$",
    r"$e^t\Big|_{-\infty}^{x}=e^x$",
    r"$\frac{(t+1)^2}{2}\Big|_{-1}^{x}$",
    r"$\left(t-\frac{t^2}{2}\right)\Big|_{0}^{1}$",
    r"$\left(\frac{\frac{a}{b}}{\frac{c}{d}}\right)\Big|_{0}^{1}$",
    r"$\sum x_ip_i$",
    r"$\varphi(\frac{1-1,06}{\sigma})$",
    r"$\left[\frac{\frac{a}{b}}{\frac{c}{d}}\right]$",
]
ROLES = ("int", "subst", "sum", "fence")
OLD = ["typeset.int.size=fixed", "typeset.subst.size=fixed", "typeset.sum.size=fixed", "typeset.fences.size=fixed"]


def describe(lib, layout) -> str:
    """Підпис знаків рядка: ступінь, розтягнуто, висота чорнила."""
    out = []
    for pl in layout.pages[0].placed:
        box = getattr(getattr(pl.box, "piece", None), "box", None)
        if box is None:
            continue
        for it in box.items:
            if isinstance(it, GlyphItem) and it.role in ROLES:
                top, bot = ink_rows(lib, it.rec)
                st = "розтягн." if ("~vs" in it.rec.id or abs(it.sy - it.sx) > 1e-6) else "як написано"
                k = "" if abs(it.sx - 1.0) < 1e-6 else f" ×{it.sx:.2f}"
                out.append(f"{it.rec.key} {st}{k} h={(top - bot) * it.sy:.2f}")
    return "; ".join(out)


def ladder_sheet(out_dir: str, seed: int = 42, sets: list | None = None) -> str:
    from PIL import Image, ImageDraw, ImageFont

    from ..pipeline import Setup
    from .preview import render_formula
    os.makedirs(out_dir, exist_ok=True)
    new = Setup(seed, sets=list(sets or []))
    old = Setup(seed, sets=list(sets or []) + OLD)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    rows = []
    for src in FORMULAS:
        for label, S in (("як було (fixed)", old), ("як стало (natural)", new)):
            img, L, _ = render_formula(S, src, seed_key="ladder")
            text = f"{label}:  {describe(S.lib, L)}"
            w = max(img.shape[1], int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(text, font=font)) + 20)
            cap = Image.new("RGB", (w, 40), "white")
            ImageDraw.Draw(cap).text((10, 6), text, fill=(30, 30, 120), font=font)
            img = np.pad(img, ((0, 0), (0, w - img.shape[1]), (0, 0)), constant_values=255)
            rows.append(np.vstack([np.asarray(cap), img]))
        rows.append(np.full((14, 10, 3), 255, np.uint8))
    W = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows])
    path = os.path.join(out_dir, "ladder_sheet.png")
    Image.fromarray(sheet).save(path)
    return path

"""Етап 1: аркуш-шаблон для гліфів → template.pdf + hwgen/data/template_layout.json.

* A4, друк у масштабі 100 %.
* Клітинки, лінії й підписи — світло-червоним (dropout-колір), маркери ArUco — чорним.
* Відстань від базової лінії до «лінії вище» в клітинці = крок зошита (7,1 мм), тож
  пишеться тим самим розміром, що й у зошиті.
* На кожній сторінці 4 маркери ArUco (DICT_4X4_250); id = 4·(сторінка−1) + кут
  (0 — лівий верхній, 1 — правий верхній, 2 — правий нижній, 3 — лівий нижній).
"""
from __future__ import annotations

import json
import os

import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from .charset import KIND_TITLES, inventory

PAGE_W, PAGE_H = 210.0, 297.0
STEP = 7.1            # крок ліній розлиновки зошита, мм
BELOW = 4.0           # від низу клітинки до базової лінії, мм (місце для підрядкових)
ABOVE = 1.9           # від верхньої напрямної до верху клітинки, мм
GAP = 1.6             # проміжок між клітинками
HEADER_H = 4.6        # висота підпису розділу
MARKER = 14.0         # сторона маркера, мм
MARKER_INSET = 8.0    # відступ маркера від краю аркуша
GRID_X0, GRID_X1 = 12.0, 198.0
GRID_Y0, GRID_Y1 = 25.5, 273.0
ARUCO_DICT = cv2.aruco.DICT_4X4_250

RED_BORDER = (1.0, 0.62, 0.62)
RED_BASE = (0.95, 0.45, 0.45)
RED_GUIDE = (0.98, 0.62, 0.62)
RED_TEXT = (0.88, 0.32, 0.32)

# палітри розмітки: "red" — dropout-червоний; "mono" — світло-сірий для ч/б принтера
# (чорнило відділяється за насиченістю: синя ручка кольорова, сірий друк — ні)
PALETTES = {
    "red": dict(border=RED_BORDER, base=RED_BASE, guide=RED_GUIDE, text=RED_TEXT),
    "mono": dict(border=(0.70, 0.70, 0.70), base=(0.58, 0.58, 0.58),
                 guide=(0.72, 0.72, 0.72), text=(0.45, 0.45, 0.45)),
}

HERE = os.path.dirname(os.path.abspath(__file__))
LAYOUT_PATH = os.path.join(HERE, "data", "template_layout.json")
FONT_CANDIDATES = [r"C:\Windows\Fonts\DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def cell_h(lines: int) -> float:
    return BELOW + STEP * lines + ABOVE


def marker_corners(page: int) -> list[dict]:
    """Позиції 4 маркерів сторінки: id і кути (TL, TR, BR, BL) в мм від лівого верхнього кута."""
    xs = [MARKER_INSET, PAGE_W - MARKER_INSET - MARKER]
    ys = [MARKER_INSET, PAGE_H - MARKER_INSET - MARKER]
    pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])]
    out = []
    for k, (x, y) in enumerate(pos):
        out.append(dict(id=4 * (page - 1) + k,
                        corners=[[x, y], [x + MARKER, y], [x + MARKER, y + MARKER], [x, y + MARKER]]))
    return out


def plan_layout() -> dict:
    """Розкладка клітинок по сторінках (усе в мм, y — від верху аркуша)."""
    pages: list[list[dict]] = [[]]
    headers: list[list[dict]] = [[]]
    x, y, row_h = GRID_X0, GRID_Y0, 0.0
    cur_kind = None

    def new_row(h_needed: float):
        nonlocal x, y, row_h
        y += row_h + (GAP if row_h else 0)
        x, row_h = GRID_X0, 0.0
        if y + h_needed > GRID_Y1:
            pages.append([])
            headers.append([])
            y = GRID_Y0

    for spec in inventory():
        h = cell_h(spec.lines)
        if spec.kind != cur_kind:
            # новий розділ — з нового рядка, з підписом
            if row_h or x > GRID_X0:
                new_row(HEADER_H + h)
            elif y + HEADER_H + h > GRID_Y1:
                new_row(HEADER_H + h)
            headers[-1].append(dict(x=GRID_X0, y=y + HEADER_H - 1.2, text=KIND_TITLES[spec.kind]))
            y += HEADER_H
            cur_kind = spec.kind
        block_w = spec.n * spec.width_mm + (spec.n - 1) * GAP
        if x + block_w > GRID_X1 + 1e-6:
            new_row(h)
        if y + h > GRID_Y1:
            new_row(h)
        for v in range(spec.n):
            base = y + h - BELOW
            pages[-1].append(dict(
                key=spec.key, variant=v + 1, kind=spec.kind, lines=spec.lines,
                label=spec.label, hint=spec.hint, safe_id=spec.safe_id,
                x=round(x, 3), y=round(y, 3), w=spec.width_mm, h=round(h, 3),
                baseline=round(base, 3),
                guides=[round(base - STEP * i, 3) for i in range(spec.lines + 1)],
            ))
            x += spec.width_mm + GAP
        row_h = max(row_h, h)
    n_pages = len(pages)
    return dict(
        units="mm", page_size=[PAGE_W, PAGE_H], step_mm=STEP, below_mm=BELOW, above_mm=ABOVE,
        aruco_dict="DICT_4X4_250", marker_mm=MARKER,
        pages=[dict(page=i + 1, markers=marker_corners(i + 1), cells=pages[i], headers=headers[i])
               for i in range(n_pages)],
    )


def _font() -> str:
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            pdfmetrics.registerFont(TTFont("DejaVu", p))
            return "DejaVu"
    raise SystemExit("Не знайдено DejaVuSans.ttf — потрібен шрифт з кирилицею й мат. символами")


def _draw_marker(c: canvas.Canvas, marker_id: int, x_mm: float, y_mm: float):
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    img = cv2.aruco.generateImageMarker(d, marker_id, 6, borderBits=1)  # 6×6 клітинок
    cs = MARKER / 6.0
    c.setFillColorRGB(0, 0, 0)
    for r in range(6):
        for col in range(6):
            if img[r, col] < 128:
                c.rect((x_mm + col * cs) * mm, (PAGE_H - y_mm - (r + 1) * cs) * mm,
                       cs * mm + 0.05, cs * mm + 0.05, stroke=0, fill=1)


def _Y(y_mm: float) -> float:
    return (PAGE_H - y_mm) * mm


def render_pdf(out_path: str, layout: dict, palette: str = "red"):
    global RED_BORDER, RED_BASE, RED_GUIDE, RED_TEXT
    pal = PALETTES[palette]
    RED_BORDER, RED_BASE, RED_GUIDE, RED_TEXT = pal["border"], pal["base"], pal["guide"], pal["text"]
    font = _font()
    c = canvas.Canvas(out_path, pagesize=A4)
    c.setTitle("hwgen — аркуш-шаблон гліфів")
    n_pages = len(layout["pages"])
    for pg in layout["pages"]:
        p = pg["page"]
        for m in pg["markers"]:
            x, y = m["corners"][0]
            _draw_marker(c, m["id"], x, y)
        # шапка
        c.setFillColorRGB(*RED_TEXT)
        c.setFont(font, 8)
        c.drawCentredString(PAGE_W / 2 * mm, _Y(13.5),
                            f"hwgen · аркуш-шаблон гліфів · сторінка {p} з {n_pages}")
        c.setFont(font, 6)
        c.drawCentredString(PAGE_W / 2 * mm, _Y(17.5),
                            "синя кулькова ручка · природний почерк · літера стоїть на пунктирі, "
                            "верхня лінія = лінія вище в зошиті")
        if p == 1:
            # контроль масштабу друку
            c.setStrokeColorRGB(*RED_BASE)
            c.setLineWidth(0.6)
            x0 = 30.0
            c.line(x0 * mm, _Y(21.5), (x0 + 50) * mm, _Y(21.5))
            for t in (0, 10, 20, 30, 40, 50):
                c.line((x0 + t) * mm, _Y(21.5), (x0 + t) * mm, _Y(20.5 if t % 50 else 19.8))
            c.setFont(font, 5.5)
            c.drawString((x0 + 52) * mm, _Y(21.9), "← має бути рівно 50 мм (масштаб 100 %)")
        for hd in pg["headers"]:
            c.setFillColorRGB(*RED_TEXT)
            c.setFont(font, 6.5)
            c.drawString(hd["x"] * mm, _Y(hd["y"]), hd["text"])
        for cell in pg["cells"]:
            x, y, w, h = cell["x"], cell["y"], cell["w"], cell["h"]
            c.setStrokeColorRGB(*RED_BORDER)
            c.setLineWidth(0.35)
            c.setDash()
            c.rect(x * mm, _Y(y + h), w * mm, h * mm, stroke=1, fill=0)
            # базова лінія (пунктир) і напрямні ліній вище
            for i, gy in enumerate(cell["guides"]):
                if i == 0:
                    c.setStrokeColorRGB(*RED_BASE)
                    c.setLineWidth(0.5)
                    c.setDash(1.6, 1.2)
                elif i < len(cell["guides"]) - 1:
                    c.setStrokeColorRGB(*RED_BASE)
                    c.setLineWidth(0.4)
                    c.setDash(1.6, 1.2)
                else:
                    c.setStrokeColorRGB(*RED_GUIDE)
                    c.setLineWidth(0.35)
                    c.setDash(0.8, 1.1)
                c.line((x + 0.4) * mm, _Y(gy), (x + w - 0.4) * mm, _Y(gy))
            c.setDash()
            if cell["kind"] == "cyr_lower":
                # точки-підказки: тут починається хвостик входу і закінчується хвостик виходу
                c.setFillColorRGB(*RED_BASE)
                for px in (x + 1.3, x + w - 1.3):
                    c.circle(px * mm, _Y(cell["baseline"] - 0.9), 0.28 * mm, stroke=0, fill=1)
            # підпис
            c.setFillColorRGB(*RED_TEXT)
            lab = cell["label"]
            fs = 5.6 if cell["kind"] != "word" else 5.2
            c.setFont(font, fs)
            c.drawString((x + 0.7) * mm, _Y(y + 1.75), lab)
            if cell["hint"]:
                lw = pdfmetrics.stringWidth(lab, font, fs)
                c.setFont(font, 3.8)
                c.drawString((x + 0.7) * mm + lw + 1.2, _Y(y + 1.75), cell["hint"])
            c.setFont(font, 3.6)
            c.drawRightString((x + w - 0.6) * mm, _Y(y + 1.65), str(cell["variant"]))
        c.showPage()
    c.save()


def build(out_path: str = "template.pdf", palette: str = "red") -> dict:
    layout = plan_layout()
    layout["palette"] = palette
    os.makedirs(os.path.dirname(LAYOUT_PATH), exist_ok=True)
    with open(LAYOUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(layout, fh, ensure_ascii=False, indent=1)
    render_pdf(out_path, layout, palette)
    n_cells = sum(len(p["cells"]) for p in layout["pages"])
    print(f"template ({palette}): {out_path} — {len(layout['pages'])} стор., {n_cells} клітинок; розкладка → {LAYOUT_PATH}")
    return layout

"""Аналізатор фонів (перенесено з hwgen/background.py): лінії розлиновки, поле, дірки, пружина, робоча зона.

  python -m hw backgrounds analyze [--force]
Для кожного фото inputs/backgrounds/<name>.jpg пише поруч <name>.json (геометрія, яку читає PageGeom)
і маску робочої зони <name>_zone.png; контрольна картинка — debug/backgrounds/bg_<name>.jpg.
Налаштування — config/background_analyze.yaml (BackgroundAnalyzer.DEFAULTS).

Модель:
  * лінія розлиновки i:  y = P_i(xn),   xn = (x − W/2)/W,  P_i — поліном 2-го степеня;
    коефіцієнти при xn² і xn згладжено між лініями (перспектива змінюється плавно);
  * червоне поле:         x = Q(yn),    yn = (y − H/2)/H;
  * дірки:                кола (x, y, r);
  * пружина:              x = S(yn) — внутрішня межа зони пружини;
  * робоча зона:          праворуч від поля, без дірок, пружини й країв аркуша.
"""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.signal import find_peaks

POLY_DEG = 2


def load_upright(path: str) -> np.ndarray:
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


# ---------------------------------------------------------------- маски ----

def paper_mask(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    # папір: світлий і малонасичений (стіл — темне дерево)
    score = v.astype(np.float32) - 0.6 * s.astype(np.float32)
    # clip: від'ємні значення (насичене дерево) інакше переповнюються в uint8 і стають «світлими»
    thr, _ = cv2.threshold(np.clip(score, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (score > thr).astype(np.uint8)
    # спершу «зашити» лінії розлиновки (тонкі горизонтальні розриви), інакше аркуш розпадається на смуги
    # і найбільша компонента — лише частина аркуша
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    # заповнити дірки всередині (дірки перфорації, лінії) — вони теж «аркуш»
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros_like(m)
    cv2.drawContours(m, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    return cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def local_paper(ch: np.ndarray, k: int = 31) -> np.ndarray:
    bg = cv2.dilate(ch, np.ones((k, k), np.uint8))
    return cv2.GaussianBlur(bg.astype(np.float32), (0, 0), k / 2)


def ruling_response(rgb: np.ndarray) -> np.ndarray:
    """Відгук на тонкі горизонтальні сині лінії: blackhat по червоному каналу × «синість»."""
    r = rgb[..., 0]
    bh = cv2.morphologyEx(r, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 21)))
    f = rgb.astype(np.float32)
    blue = f[..., 2] - f[..., 0]
    paper_blue = cv2.GaussianBlur(blue, (0, 0), 25)
    gate = np.clip((blue - paper_blue) / 12.0, 0, 1)
    return bh.astype(np.float32) * gate


def margin_response(rgb: np.ndarray) -> np.ndarray:
    """Відгук на тонку вертикальну червону лінію: blackhat по зеленому каналу × «червоність»."""
    g = rgb[..., 1]
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 1)))
    f = rgb.astype(np.float32)
    red = f[..., 0] - f[..., 2]
    paper_red = cv2.GaussianBlur(red, (0, 0), 25)
    gate = np.clip((red - paper_red) / 10.0, 0, 1)
    return bh.astype(np.float32) * gate


# ------------------------------------------------------- лінії розлиновки ----

def estimate_period(resp: np.ndarray, x0: int, x1: int) -> float:
    prof = resp[:, x0:x1].mean(axis=1)
    prof = prof - prof.mean()
    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1:]
    lo, hi = 50, 400
    k = lo + int(np.argmax(ac[lo:hi]))
    if 1 <= k < len(ac) - 1:
        a, b, c = ac[k - 1], ac[k], ac[k + 1]
        k = k + 0.5 * (a - c) / (a - 2 * b + c + 1e-9)
    return float(k)


def strip_peaks(resp: np.ndarray, x0: int, x1: int, period: float, ylo: int, yhi: int):
    prof = resp[:, x0:x1].mean(axis=1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 0), 2).ravel()
    prom = max(0.25 * np.percentile(prof[ylo:yhi], 99.5), 0.3)
    pk, props = find_peaks(prof, distance=period * 0.6, prominence=prom)
    pk = pk[(pk > ylo) & (pk < yhi)]
    # субпіксельне уточнення
    out = []
    for p in pk:
        if 1 <= p < len(prof) - 1:
            a, b, c = prof[p - 1], prof[p], prof[p + 1]
            out.append(p + 0.5 * (a - c) / (a - 2 * b + c + 1e-9))
        else:
            out.append(float(p))
    return np.array(out)


def track_lines(resp, paper, period, x_lo, x_hi, W):
    ys_paper = np.where(paper[:, (x_lo + x_hi) // 2])[0]
    ylo, yhi = int(ys_paper.min() + 0.3 * period), int(ys_paper.max() - 0.3 * period)
    sw = 48
    xs = np.arange(x_lo, x_hi - sw, sw)
    peaks = [strip_peaks(resp, x, x + sw, period, ylo, yhi) for x in xs]
    xc = xs + sw / 2
    ic = len(xs) // 2
    # насіння — смуга з найбільшою кількістю піків біля центру
    cand = range(max(0, ic - 5), min(len(xs), ic + 6))
    ic = max(cand, key=lambda i: len(peaks[i]))
    lines = []
    for y0 in peaks[ic]:
        pts = {ic: y0}
        for direction in (+1, -1):
            i, y, slope, miss = ic, y0, 0.0, 0
            hist = [(xc[ic], y0)]
            while 0 <= i + direction < len(xs):
                i += direction
                pred = y + slope * (xc[i] - xc[i - direction])
                pk = peaks[i]
                if len(pk):
                    j = int(np.argmin(np.abs(pk - pred)))
                    if abs(pk[j] - pred) < 0.18 * period:
                        y = pk[j]
                        pts[i] = y
                        hist.append((xc[i], y))
                        miss = 0
                        if len(hist) >= 4:
                            hx, hy = np.array(hist[-6:]).T
                            slope = np.polyfit(hx, hy, 1)[0]
                        continue
                y = pred
                miss += 1
                if miss > 6:
                    break
        if len(pts) < 0.35 * len(xs):
            continue
        idx = sorted(pts)
        lines.append((xc[idx], np.array([pts[k] for k in idx])))
    return lines


def fit_lines(lines, W, H):
    fits = []
    for x, y in lines:
        xn = (x - W / 2) / W
        keep = np.ones(len(x), bool)
        for _ in range(4):
            c = np.polyfit(xn[keep], y[keep], POLY_DEG)
            res = y - np.polyval(c, xn)
            s = max(1.0, 2.5 * np.median(np.abs(res[keep])) * 1.4826)
            keep = np.abs(res) < s
        fits.append(dict(coef=c, xmin=float(x.min()), xmax=float(x.max()),
                         rms=float(np.sqrt(np.mean(res[keep] ** 2))), n=int(keep.sum()), x=x, y=y, keep=keep))
    fits.sort(key=lambda f: np.polyval(f["coef"], 0))
    # прибрати дублікати (дві гілки на одну лінію)
    out = []
    for f in fits:
        if out and abs(np.polyval(f["coef"], 0) - np.polyval(out[-1]["coef"], 0)) < 20:
            if f["n"] > out[-1]["n"]:
                out[-1] = f
            continue
        out.append(f)
    return out


def regularize(fits, W, H):
    """Згладити кривизну/нахил між лініями: перспектива й вигин змінюються плавно."""
    if len(fits) < 5:
        return fits
    c0 = np.array([np.polyval(f["coef"], 0) for f in fits])
    yn = (c0 - H / 2) / H
    for d in range(POLY_DEG):  # коефіцієнти при xn^2, xn^1
        vals = np.array([f["coef"][d] for f in fits])
        w = np.array([f["n"] for f in fits], float)
        p = np.polyfit(yn, vals, 2, w=w)
        sm = np.polyval(p, yn)
        for f, v in zip(fits, sm):
            f["coef"][d] = v
    for f in fits:
        xn = (f["x"] - W / 2) / W
        k = f["keep"]
        rest = np.polyval(np.append(f["coef"][:-1], 0.0), xn)
        f["coef"][-1] = float(np.median(f["y"][k] - rest[k]))
        f["rms"] = float(np.sqrt(np.mean((f["y"][k] - np.polyval(f["coef"], xn[k])) ** 2)))
    return fits


def fill_missing_lines(fits, W, H, period):
    """Якщо трекінг пропустив лінію (великий проміжок), інтерполювати її між сусідами."""
    out = [fits[0]]
    for f in fits[1:]:
        prev = out[-1]
        gap = np.polyval(f["coef"], 0) - np.polyval(prev["coef"], 0)
        k = int(round(gap / period))
        for j in range(1, k):
            t = j / k
            out.append(dict(coef=(1 - t) * np.asarray(prev["coef"]) + t * np.asarray(f["coef"]),
                            xmin=max(prev["xmin"], f["xmin"]), xmax=min(prev["xmax"], f["xmax"]),
                            rms=float("nan"), n=0, interpolated=True))
        out.append(f)
    return out


# ------------------------------------------------------------- поле ----

def fit_margin(rgb, paper, W, H):
    resp = margin_response(rgb)
    resp[~paper] = 0
    # шукаємо в лівій половині аркуша
    col = resp[int(H * 0.15):int(H * 0.85), : W // 2].mean(axis=0)
    x0 = int(np.argmax(col))
    ys, xs = [], []
    for y in range(int(H * 0.05), int(H * 0.95), 40):
        band = resp[y:y + 40, max(0, x0 - 60):x0 + 60].mean(axis=0)
        if band.max() < 0.5 * col.max():
            continue
        k = int(np.argmax(band))
        ys.append(y + 20)
        xs.append(max(0, x0 - 60) + k)
    ys, xs = np.array(ys, float), np.array(xs, float)
    yn = (ys - H / 2) / H
    keep = np.ones(len(ys), bool)
    for _ in range(4):
        c = np.polyfit(yn[keep], xs[keep], 2)
        res = xs - np.polyval(c, yn)
        keep = np.abs(res) < max(2.0, 3 * np.median(np.abs(res[keep])))
    return c, float(ys.min()), float(ys.max())


# --------------------------------------------------------- дірки, пружина ----

def _edge_distance(paper: np.ndarray) -> np.ndarray:
    pad = np.pad(paper.astype(np.uint8), 1)  # край кадру = край аркуша
    return cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]


def find_holes(rgb, paper, W, H, step, inside=None):
    """Три дірки перфорації: кандидати з Хафа (кола) + кольорові плями (жовта підкладка, тінь),
    далі — найкраща трійка, що стоїть в один «стовпчик» усередині аркуша.
    inside(x, y) → bool — додатковий фільтр кандидатів (напр., не на витках пружини)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ed = _edge_distance(paper)
    cands = []
    # 1) Хаф
    s = 0.5
    gs = cv2.GaussianBlur(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 2)
    c = cv2.HoughCircles(gs, cv2.HOUGH_GRADIENT, dp=1, minDist=step * s, param1=60, param2=22,
                         minRadius=int(0.3 * step * s), maxRadius=int(0.75 * step * s))
    if c is not None:
        for x, y, r in c[0]:
            cands.append([x / s, y / s, r / s, "hough"])
    # 2) плями: жовте / помітно темніше за папір
    rel = gray.astype(np.float32) / np.maximum(local_paper(gray, 61), 1)
    yellow = (hsv[..., 0] > 15) & (hsv[..., 0] < 40) & (hsv[..., 1] > 90)
    m = ((yellow | (rel < 0.86)) & paper).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        r_eq = np.sqrt(a / np.pi)
        if 0.25 * step < r_eq < 0.8 * step and 0.6 < w / max(h, 1) < 1.6 and a / (w * h) > 0.55:
            cands.append([x + w / 2, y + h / 2, max(w, h) / 2, "blob"])
    # усередині аркуша (прорізи пружини й витки — біля самого краю)
    cands = [c for c in cands if ed[int(min(c[1], H - 1)), int(min(c[0], W - 1))] > 0.9 * step]
    if inside is not None:
        cands = [c for c in cands if inside(c[0], c[1])]
    # злити дублікати
    merged = []
    for c in sorted(cands, key=lambda c: -c[2]):
        if all(np.hypot(c[0] - m_[0], c[1] - m_[1]) > 0.6 * step for m_ in merged):
            merged.append(c)
    if len(merged) < 2:
        return [dict(x=float(c[0]), y=float(c[1]), r=float(c[2]), src=c[3]) for c in merged]
    # найкраща колінеарна (по вертикалі) група
    best, best_key = None, None
    for i in range(len(merged)):
        for j in range(len(merged)):
            if i == j or merged[j][1] - merged[i][1] < 5 * step:
                continue
            (x1, y1), (x2, y2) = merged[i][:2], merged[j][:2]
            k = (x2 - x1) / (y2 - y1)
            inl = [c for c in merged if abs(c[0] - (x1 + k * (c[1] - y1))) < 0.4 * step]
            ys = [c[1] for c in inl]
            key = (min(len(inl), 3), max(ys) - min(ys), -abs(k))
            if best_key is None or key > best_key:
                best, best_key = inl, key
    best = sorted(best, key=lambda c: -c[2])[:3]
    return sorted([dict(x=float(c[0]), y=float(c[1]), r=float(c[2]), src=c[3]) for c in best],
                  key=lambda h: h["y"])


def find_spiral(rgb, paper, W, H, side, holes, step, margin_c=None):
    """Внутрішня межа зони пружини (прорізи + витки дроту) як x = S(yn).
    margin_c — поле: для пружини ліворуч шукаємо лише лівіше поля (інакше червона лінія поля сама
    «темна» і межа пружини лягає на неї — для позначки на полі не лишається місця)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rel = gray.astype(np.float32) / np.maximum(local_paper(gray, 61), 1)
    dark = (rel < 0.8).astype(np.uint8)
    # прибрати лінії розлиновки (тонкі горизонтальні): лишаються тільки «високі» плями
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((int(0.12 * step) | 1, 5), np.uint8))
    for h in holes:  # великі дірки — не пружина
        cv2.circle(dark, (int(h["x"]), int(h["y"])), int(h["r"] * 1.3), 0, -1)
    ys, xs = [], []
    band_h = int(step * 2)
    for y in range(int(H * 0.06), int(H * 0.94), band_h):
        rows = slice(y, y + band_h)
        prow = paper[rows].any(axis=0)
        if not prow.any():
            continue
        pcols = np.where(prow)[0]
        if side == "right":
            edge = pcols.max()
            zone = dark[rows, int(edge - 0.16 * W):edge + 1]
            cols = np.where(zone.mean(axis=0) > 0.06)[0]
            if len(cols):
                xs.append(edge - 0.16 * W + cols.min())
                ys.append(y + band_h / 2)
        else:
            edge = pcols.min()
            right = int(edge + 0.16 * W)
            if margin_c is not None:
                right = min(right, int(np.polyval(margin_c, (y + band_h / 2 - H / 2) / H) - 0.3 * step))
            if right <= edge:
                continue
            zone = dark[rows, edge:right]
            cols = np.where(zone.mean(axis=0) > 0.06)[0]
            if len(cols):
                xs.append(edge + cols.max())
                ys.append(y + band_h / 2)
    ys, xs = np.array(ys), np.array(xs)
    yn = (ys - H / 2) / H
    # внутрішня межа: робастна лінійна апроксимація з ухилом «всередину»
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        c = np.polyfit(yn[keep], xs[keep], 1)
        res = xs - np.polyval(c, yn)
        keep = np.abs(res) < max(15, 2.5 * np.median(np.abs(res[keep])) * 1.4826)
    res = xs[keep] - np.polyval(c, yn[keep])
    q = np.percentile(res, 10 if side == "right" else 90)
    c[-1] += q
    return c


# ---------------------------------------------------------------- головне ----

def analyze(path: str, debug_dir: str | None = None) -> dict:
    rgb = load_upright(path)
    H, W = rgb.shape[:2]
    paper = paper_mask(rgb)
    resp = ruling_response(rgb)
    resp[~cv2.erode(paper.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)] = 0

    margin_c, my0, my1 = fit_margin(rgb, paper, W, H)
    xm_mid = float(np.polyval(margin_c, 0))
    period = estimate_period(resp, int(W * 0.4), int(W * 0.6))

    # сторона пружини: де дірки (шукаємо по всьому аркушу)
    holes = find_holes(rgb, paper, W, H, period)
    side = "left" if holes and np.mean([h["x"] for h in holes]) < W / 2 else "right"
    spiral_c = find_spiral(rgb, paper, W, H, side, holes, period, margin_c)
    if side == "right":
        # на фото розвороту витки пружини схожі на дірки, і справжні дірки випадають з трійки: шукаємо дірки
        # ще раз лише всередині від пружини й об'єднуємо (зайве коло біля краю лише трохи зменшує зону,
        # пропущена дірка — пустила б текст на дірку). Для пружини ліворуч дірки лівіше поля — поза зоною.
        inner = find_holes(rgb, paper, W, H, period,
                           inside=lambda x, y: x < np.polyval(spiral_c, (y - H / 2) / H) - 0.2 * period)
        holes = sorted(holes + [h for h in inner if all(np.hypot(h["x"] - o["x"], h["y"] - o["y"]) > 0.6 * period
                                                         for o in holes)], key=lambda h: h["y"])

    pcols = np.where(paper[H // 2])[0]
    x_lo = int(xm_mid + 0.3 * period)
    x_hi = int(pcols.max())
    lines = track_lines(resp, paper, period, x_lo, x_hi, W)
    fits = fit_lines(lines, W, H)
    fits = regularize(fits, W, H)
    fits = fill_missing_lines(fits, W, H, period)

    # ---- маска робочої зони
    yy, xx = np.mgrid[0:H, 0:W]
    yn_grid = (yy - H / 2) / H
    pad = 0.25 * period
    zone = cv2.erode(paper.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(pad * 2) | 1,) * 2)).astype(bool)
    zone &= xx > np.polyval(margin_c, yn_grid) + 0.2 * period
    if side == "right":
        zone &= xx < np.polyval(spiral_c, yn_grid) - pad
    else:
        # зону письма й так обмежує поле праворуч від пружини; межа пружини правіше поля — хибна (тінь),
        # тому вона діє лише там, де лежить лівіше поля
        zone &= xx > np.minimum(np.polyval(spiral_c, yn_grid), np.polyval(margin_c, yn_grid)) + pad
    paper_er = cv2.erode(paper.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(pad * 2) | 1,) * 2)).astype(bool)
    # поле (ліворуч від червоної лінії) — для «Дз 10» на першій сторінці
    mzone = paper_er & (xx < np.polyval(margin_c, yn_grid) - 0.12 * period)
    if side == "left":
        mzone &= xx > np.polyval(spiral_c, yn_grid) + pad
    for h in holes:
        hole = (xx - h["x"]) ** 2 + (yy - h["y"]) ** 2 <= (h["r"] + pad) ** 2
        zone &= ~hole
        mzone &= ~hole
    del yy, xx, yn_grid

    # ---- рядки: базова лінія, локальний крок, межі письма вздовж лінії
    line_list = []
    xs_s = np.arange(0, W, 8)
    xns = (xs_s - W / 2) / W
    for i, f in enumerate(fits):
        ys = np.polyval(f["coef"], xns)
        prev_c = fits[i - 1]["coef"] if i > 0 else None
        next_c = fits[i + 1]["coef"] if i + 1 < len(fits) else None
        if prev_c is not None and next_c is not None:
            step_curve = (np.polyval(next_c, xns) - np.polyval(prev_c, xns)) / 2
        elif prev_c is not None:
            step_curve = ys - np.polyval(prev_c, xns)
        else:
            step_curve = np.polyval(next_c, xns) - ys
        # в смузі рядка (від лінії вгору на 0,85 кроку) — де можна писати
        ok = np.zeros(len(xs_s), bool)
        for j, (x, y, st) in enumerate(zip(xs_s, ys, step_curve)):
            y_top, y_bot = int(y - 0.85 * st), int(y + 0.2 * st)
            if y_top < 0 or y_bot >= H:
                continue
            ok[j] = zone[y_top:y_bot:6, x].all()
        ok &= (xs_s > f["xmin"] - 0.5 * period) & (xs_s < f["xmax"] - 0.3 * period)
        segs = _segments(xs_s, ok)
        okm = np.zeros(len(xs_s), bool)
        for j, (x, y, st) in enumerate(zip(xs_s, ys, step_curve)):
            y_top, y_bot = int(y - 0.85 * st), int(y + 0.2 * st)
            if 0 <= y_top and y_bot < H:
                okm[j] = mzone[y_top:y_bot:6, x].all()
        msegs = _segments(xs_s, okm)
        line_list.append(dict(
            index=i, coef=[float(c) for c in f["coef"]],
            y_mid=float(np.polyval(f["coef"], 0)),
            step_coef=[float(c) for c in np.polyfit(xns, step_curve, 2)],
            step_mid=float(np.interp(W / 2, xs_s, step_curve)),
            x_from=float(f["xmin"]), x_to=float(f["xmax"]),
            fit_rms_px=None if not np.isfinite(f["rms"]) else round(f["rms"], 2),
            interpolated=bool(f.get("interpolated", False)),
            write_segments=[[float(a), float(b)] for a, b in segs],
            margin_segments=[[float(a), float(b)] for a, b in msegs],
        ))

    info = dict(
        file=os.path.basename(path), size=[W, H], spiral_side=side,
        x_norm="xn = (x - W/2)/W", y_norm="yn = (y - H/2)/H",
        line_poly="y = polyval(coef, xn)", margin_poly="x = polyval(margin, yn)",
        period_px=round(period, 2),
        margin=[float(c) for c in margin_c], margin_y_range=[my0, my1],
        spiral=[float(c) for c in spiral_c],
        holes=holes, lines=line_list,
        zone_png=os.path.basename(path).rsplit(".", 1)[0] + "_zone.png",
    )
    base = path.rsplit(".", 1)[0]
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    Image.fromarray((zone * 255).astype(np.uint8)).save(base + "_zone.png", optimize=True)

    if debug_dir:
        _debug_image(rgb, zone, info, os.path.join(debug_dir, "bg_" + os.path.basename(base) + ".jpg"))
    steps = [l["step_mid"] for l in line_list]
    rms = [l["fit_rms_px"] for l in line_list if l["fit_rms_px"] is not None]
    print(f"{info['file']}: {len(line_list)} ліній, крок {min(steps):.1f}–{max(steps):.1f} px "
          f"(медіана {np.median(steps):.1f}), RMS апроксимації {np.median(rms):.2f} px, "
          f"пружина {side}, дірок {len(holes)}")
    return info


def _segments(xs, ok):
    segs, start = [], None
    for x, o in zip(xs, ok):
        if o and start is None:
            start = x
        if not o and start is not None:
            segs.append((start, x - 8))
            start = None
    if start is not None:
        segs.append((start, xs[-1]))
    return [(a, b) for a, b in segs if b - a > 40]


def _debug_image(rgb, zone, info, out_path):
    W, H = info["size"]
    img = rgb.copy()
    tint = img[zone].astype(np.float32)
    img[zone] = (tint * 0.8 + np.array([0, 255, 0]) * 0.2).astype(np.uint8)
    xs = np.arange(0, W, 4)
    xns = (xs - W / 2) / W
    for l in info["lines"]:
        ys = np.polyval(l["coef"], xns)
        col = (255, 140, 0) if l["interpolated"] else (230, 0, 0)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, col, 3)
        for a, b in l["write_segments"]:
            ya = np.polyval(l["coef"], (a - W / 2) / W)
            yb = np.polyval(l["coef"], (b - W / 2) / W)
            cv2.circle(img, (int(a), int(ya)), 9, (0, 0, 255), -1)
            cv2.circle(img, (int(b), int(yb)), 9, (255, 0, 255), -1)
        cv2.putText(img, f"{l['index']} {l['step_mid']:.0f}", (int(W * 0.5), int(l["y_mid"] - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (120, 0, 120), 3)
    ys = np.arange(0, H, 4)
    xm = np.polyval(info["margin"], (ys - H / 2) / H)
    cv2.polylines(img, [np.stack([xm, ys], 1).astype(np.int32)], False, (255, 0, 200), 4)
    xsp = np.polyval(info["spiral"], (ys - H / 2) / H)
    cv2.polylines(img, [np.stack([xsp, ys], 1).astype(np.int32)], False, (0, 160, 255), 4)
    for h in info["holes"]:
        cv2.circle(img, (int(h["x"]), int(h["y"])), int(h["r"]), (255, 255, 0), 5)
    Image.fromarray(img).resize((W // 2, H // 2), Image.LANCZOS).save(out_path, quality=88)


PHOTO_EXT = (".jpg", ".jpeg", ".png")


class BackgroundAnalyzer:
    """Аналіз каталогу фонів: для кожного фото без готового <name>.json (або всіх — force) будує геометрію й маску."""

    DEFAULTS = {
        "dir": "inputs/backgrounds",          # де фото фонів
        "debug_dir": "debug/backgrounds",     # контрольні картинки (лінії, поле, дірки, пружина, зона)
    }

    def __init__(self, cfg: dict | None = None):
        from ..core import config as C
        self.cfg = dict(self.DEFAULTS, **(cfg or {}))
        self.dir = C.abspath(self.cfg["dir"])
        self.debug_dir = C.abspath(self.cfg["debug_dir"]) if self.cfg["debug_dir"] else None

    @staticmethod
    def is_photo(path: str) -> bool:
        low = path.lower()
        return low.endswith(PHOTO_EXT) and not low.endswith("_zone.png")

    def photos(self) -> list[str]:
        return [f for f in sorted(glob.glob(os.path.join(self.dir, "*"))) if self.is_photo(f)]

    @staticmethod
    def done(path: str) -> bool:
        return os.path.exists(path.rsplit(".", 1)[0] + ".json")

    def run(self, force: bool = False) -> list[dict]:
        if self.debug_dir:
            os.makedirs(self.debug_dir, exist_ok=True)
        out = []
        for f in self.photos():
            if not force and self.done(f):
                print(f"{os.path.basename(f)}: вже є .json — пропущено (--force — перерахувати)")
                continue
            out.append(analyze(f, self.debug_dir))
        return out

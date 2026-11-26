"""Етап 3: вирізання гліфів з фото/сканів заповненого шаблону.

1. ArUco → номер сторінки + гомографія (мм → px) → канонічне зображення R px/мм.
2. Відділення чорнила: спектральне розмітання в оптичній густині (OD = −ln(I/папір)).
   Кожен піксель = a_ink·OD_ink + a_mark·OD_mark + a_gray·OD_gray. Альфа = a_ink —
   м'яка, з інтенсивності; червона/сіра розмітка й тіні йдуть в інші компоненти,
   а на перетинах штриха з лініями шаблону чорнило не губиться.
3. Кожна клітинка → PNG з альфою + метадані (базова лінія, ширина, вхід/вихід штриха).
4. Контрольний аркуш glyphs/contact_sheet_XX.png.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .template import LAYOUT_PATH, FONT_CANDIDATES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = 20.0  # px/мм канонічного зображення (крок 7,1 мм → 142 px, не менше, ніж на фото зошита)
INK_RGB_FALLBACK = (72, 80, 126)


def load_upright(path: str) -> np.ndarray:
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


# ------------------------------------------------------------ вирівнювання ----

def rectify(rgb: np.ndarray, layout: dict):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250),
                                  cv2.aruco.DetectorParameters())
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        # спроба на зменшеному зображенні (дуже великі фото)
        s = 0.5
        corners, ids, _ = det.detectMarkers(cv2.resize(gray, None, fx=s, fy=s))
        if ids is None:
            return None, None, "маркери не знайдено"
        corners = [c / s for c in corners]
    ids = ids.ravel().tolist()
    pages = defaultdict(list)
    for c, i in zip(corners, ids):
        pages[i // 4 + 1].append((i, c.reshape(4, 2)))
    page = max(pages, key=lambda p: len(pages[p]))
    if page > len(layout["pages"]):
        return None, None, f"сторінка {page} не існує в розкладці"
    pg = layout["pages"][page - 1]
    mm_by_id = {m["id"]: np.array(m["corners"], np.float32) for m in pg["markers"]}
    src, dst = [], []
    for i, c in pages[page]:
        if i in mm_by_id:
            src.append(c)
            dst.append(mm_by_id[i] * R)
    if not src:
        return None, None, "немає відповідностей маркерів"
    src, dst = np.concatenate(src).astype(np.float32), np.concatenate(dst).astype(np.float32)
    if len(src) >= 8:
        Hm, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    else:
        Hm, _ = cv2.findHomography(src, dst)
    W, Hh = int(layout["page_size"][0] * R), int(layout["page_size"][1] * R)
    warped = cv2.warpPerspective(rgb, Hm, (W, Hh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return page, warped, f"маркерів: {len(pages[page])}/4"


# ------------------------------------------------------- розмітання чорнила ----

def optical_density(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = rgb.astype(np.float32) + 1.0
    k = int(2.5 * R) | 1
    paper = np.stack([cv2.GaussianBlur(cv2.dilate(f[..., c], np.ones((k, k), np.uint8)), (0, 0), k / 3)
                      for c in range(3)], -1)
    T = np.clip(f / np.maximum(paper, 1), 0.02, 1.0)
    return -np.log(T), paper


def estimate_bases(od: np.ndarray, palette: str, valid: np.ndarray | None = None):
    flat = od.reshape(-1, 3)
    s = flat.sum(1)
    if valid is not None:            # маркери, шапка — не чорнило
        s = np.where(valid.ravel(), s, 0.0)
    norm = flat / np.maximum(s[:, None], 1e-6)
    blueish = (norm[:, 0] - norm[:, 2]) > 0.06
    # синє чорнило поглинає червоне сильніше за синє. Два кроки:
    # 1) грубий напрямок за темними синюватими пікселями; 2) уточнення — пікселі в межах кута від нього
    ink_sel = (s > 1.0) & ((norm[:, 0] - norm[:, 2]) > 0.08)
    if ink_sel.sum() < 200:
        ink_sel = (s > 0.5) & ((norm[:, 0] - norm[:, 2]) > 0.06)
    if ink_sel.sum() > 200:
        d0 = np.median(norm[ink_sel], axis=0)
        d0 /= np.linalg.norm(d0)
        cosang = (flat @ d0) / np.maximum(np.linalg.norm(flat, axis=1), 1e-6)
        ref = (s > 0.8) & (cosang > 0.985) & blueish
        if ref.sum() < 200:
            ref = ink_sel
        proj = flat[ref] @ d0
        core = ref.copy()
        core[ref] = proj > np.percentile(proj, 50)   # ядро штриха — для кольору
        ink = np.median(flat[core], axis=0)
        ink_mag = np.percentile(flat[ref] @ (ink / np.linalg.norm(ink)), 85)
    else:
        ink = -np.log(np.array(INK_RGB_FALLBACK) / 215.0)
        ink_mag = np.linalg.norm(ink)
    ink_dir = ink / np.linalg.norm(ink)
    bases = [ink_dir]
    if palette == "red":
        red_sel = (s > 0.15) & (((norm[:, 1] + norm[:, 2]) / 2 - norm[:, 0]) > 0.15)
        red = np.median(flat[red_sel], axis=0) if red_sel.sum() > 200 else np.array([0.05, 0.45, 0.45])
        bases.append(red / np.linalg.norm(red))
    bases.append(np.ones(3) / np.sqrt(3))  # нейтральне: тіні, сірий друк
    M = np.stack(bases, 1)  # 3×k
    return M, float(ink_mag), np.exp(-ink)  # пропускання чорнила (колір на білому)


def unmix_alpha(od: np.ndarray, M: np.ndarray, ink_mag: float):
    """→ (альфа чорнила 0..1, густина розмітки шаблону) — друга компонента: червона або нейтральна."""
    pinv = np.linalg.pinv(M)
    coef = od.reshape(-1, 3) @ pinv.T
    a = coef[:, 0].reshape(od.shape[:2]) / ink_mag
    t0 = 0.07
    alpha = np.clip((a - t0) / (1.0 - t0), 0, 1)
    mark = np.clip(coef[:, 1].reshape(od.shape[:2]), 0, None)
    return alpha.astype(np.float32), mark.astype(np.float32), a.astype(np.float32)


def find_faint_dots(raw: np.ndarray, alpha: np.ndarray, near: float = 0.45 * 7.1 * R,
                    base_row: float | None = None, above_only: bool = False) -> np.ndarray:
    """Дуже бліді крапки (над і/ї, у ; : ! ?) нижче порогу чорнила: шукаються на сирому розкладі
    з порогом за рівнем шуму (6σ), лише поруч зі штрихом і не на межі клітинки.
    Повертає альфу знайдених крапок (нормовану до 1 у піку)."""
    sm = cv2.GaussianBlur(raw, (0, 0), 1.2)
    bgv = sm[sm < 0.05]
    noise = 1.4826 * float(np.median(np.abs(bgv - np.median(bgv)))) if bgv.size > 50 else 0.01
    thr = max(0.045, 6 * noise)
    main = alpha > 0.15
    if not main.any():
        return np.zeros_like(alpha)
    dist = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 5)
    have = cv2.dilate((alpha > 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats((sm > thr).astype(np.uint8))
    out = np.zeros_like(alpha)
    H, W = alpha.shape
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if area < 6 or area > 0.02 * H * W or x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        comp = lab == k
        if (comp & have).sum() > 0.3 * area:      # уже є в альфі
            continue
        if dist[comp].min() > near:               # далеко від штриха — шум
            continue
        if max(w, h) > 2.5 * max(1, min(w, h)):   # крапка кругла; видовжене — залишок пунктиру шаблону
            continue
        if above_only and base_row is not None and (y + h / 2) > base_row - 0.15 * 7.1 * R:
            continue                              # діакритики літер — лише над базовою лінією
        pk = float(sm[comp].max())
        reg = cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        out[reg] = np.maximum(out[reg], np.clip((sm[reg] - 0.3 * pk) / (0.7 * pk), 0, 1))
    return out


def detect_baseline(mark: np.ndarray, alpha: np.ndarray, cell: dict) -> float | None:
    """Надрукована пунктирна базова лінія клітинки (px канонічного зображення) або None.
    Потрібна, бо аркуш на фото не ідеально пласкі: 4 кутові маркери не враховують вигину паперу,
    і теоретична позиція лінії може відрізнятися на 1–2 мм."""
    exp = cell["baseline"] * R
    win = int(0.45 * 7.1 * R)
    x0, x1 = int((cell["x"] + 1.0) * R), int((cell["x"] + cell["w"] - 1.0) * R)
    y0, y1 = int(exp - win), int(exp + win)
    if y0 < 0 or y1 > mark.shape[0]:
        return None
    m = mark[y0:y1, x0:x1].copy()
    m[alpha[y0:y1, x0:x1] > 0.25] = 0
    thr = max(0.05, 0.3 * np.percentile(m, 99.5))
    on = m > thr
    # пунктир: багато чергувань «штрих/проміжок» (суцільна межа клітинки — ні)
    on3 = on[:-2] | on[1:-1] | on[2:]          # ±1 рядок — на випадок нахилу
    on3 = np.vstack([on[:1], on3, on[-1:]])
    trans = np.abs(np.diff(on3.astype(np.int8), axis=1)).sum(axis=1)
    fill = on3.mean(axis=1)
    min_trans = max(4, int(0.6 * (x1 - x0) / (2.8 * R)))
    score = np.where((trans >= min_trans) & (fill > 0.25) & (fill < 0.85), fill, 0.0)
    score = np.convolve(score, np.ones(3) / 3, mode="same")
    k = int(np.argmax(score))
    if score[k] <= 0.15:
        return None
    return float(y0 + k)


def smooth_baselines(cells: list[dict], det: list) -> list:
    """Робастна гладка модель зсуву dy(x, y) = поліном 2-го степеня (вигин паперу плавний).
    Повертає уточнену базову лінію (px) для кожної клітинки: виявлену, якщо вона узгоджена
    з моделлю (|різниця| < 0,5 мм), інакше — модельну."""
    pts = [(c["x"] + c["w"] / 2, c["baseline"], d - c["baseline"] * R) for c, d in zip(cells, det) if d is not None]
    if len(pts) < 12:
        return det
    P = np.array(pts)
    xn, yn, dy = P[:, 0] / 210.0, P[:, 1] / 297.0, P[:, 2]
    A = np.stack([np.ones_like(xn), xn, yn, xn * yn, xn ** 2, yn ** 2], 1)
    w = np.ones(len(dy))
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(A * w[:, None], dy * w, rcond=None)
        res = dy - A @ coef
        sig = max(1.4826 * np.median(np.abs(res)), 0.15 * R)
        w = (np.abs(res) < 2.5 * sig).astype(float)
    out = []
    for c, d in zip(cells, det):
        x_, y_ = (c["x"] + c["w"] / 2) / 210.0, c["baseline"] / 297.0
        fit = c["baseline"] * R + float(np.array([1, x_, y_, x_ * y_, x_ ** 2, y_ ** 2]) @ coef)
        out.append(d if (d is not None and abs(d - fit) < 0.5 * R) else fit)
    return out


def clean_alpha(alpha: np.ndarray, min_area: int = 45, near: float = 0.4 * 7.1 * R,
                dot_area: int = 8, dot_near: float = 0.45 * 7.1 * R, dot_peak: float = 0.22,
                allow_dots: bool = True) -> np.ndarray:
    """Прибирає шум: дрібні плями й невеликі компоненти, далекі від основного штриха
    (залишки підписів, цятки). Компоненти зберігаються «ланцюжком близькості» від найбільшої:
      * звичайні (площа ≥ min_area) — якщо поруч із уже прийнятими (≤ near);
      * дрібні (≥ dot_area, пік альфи ≥ dot_peak) — крапки над і/ї, крапки ; : ! ?, бліді діакритики —
        якщо поруч зі штрихом (≤ dot_near). Шукаються на нижчому порозі, бо бліда крапка може бути слабкою."""
    m = (alpha > 0.08).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return alpha * 0
    areas = stats[:, cv2.CC_STAT_AREA].astype(float)
    peak = np.zeros(n)
    np.maximum.at(peak, lab.ravel(), alpha.ravel())
    strong_area = np.zeros(n)
    np.add.at(strong_area, lab.ravel(), (alpha > 0.15).ravel().astype(float))
    big_ok = (strong_area >= min_area)
    dot_ok = (strong_area >= 1) & (areas >= dot_area) & (peak >= dot_peak) & allow_dots
    big_ok[0] = dot_ok[0] = False
    keep = np.zeros(n, bool)
    if big_ok.any():
        big = int(np.argmax(np.where(big_ok, strong_area, -1)))
        accepted = {big}
        cand = [k for k in range(1, n) if (big_ok[k] or dot_ok[k]) and k != big]
        changed = True
        while changed:
            changed = False
            for k in cand:
                if k in accepted:
                    continue
                x, y, w, h = stats[k, :4]
                lim = near if big_ok[k] else dot_near
                for j in list(accepted):
                    if not big_ok[j]:
                        continue            # крапка не «тягне» за собою інші дрібниці
                    bx, by, bw, bh = stats[j, :4]
                    dx = max(bx - (x + w), x - (bx + bw), 0)
                    dy = max(by - (y + h), y - (by + bh), 0)
                    if np.hypot(dx, dy) <= lim or (big_ok[k] and strong_area[k] >= 0.25 * strong_area[big]):
                        accepted.add(k)
                        changed = True
                        break
        keep[list(accepted)] = True
    km = keep[lab]
    # м'які краї навколо збережених компонент
    km = cv2.dilate(km.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return alpha * km


# ---------------------------------------------------------------- клітинки ----

def entry_exit(alpha: np.ndarray):
    m = alpha > 0.3
    cols = np.where(m.any(0))[0]
    if len(cols) == 0:
        return None, None
    def pt(c0, c1):
        ys, xs = np.nonzero(m[:, c0:c1 + 1])
        return [float(c0 + xs.mean()), float(ys.mean())]
    return pt(cols[0], min(cols[0] + 3, cols[-1])), pt(max(cols[-1] - 3, cols[0]), cols[-1])


EXTRACT_CFG = dict(mode="solid", stroke_repair=True, gain_max=2.5, ref_percentile=80, curve=1.6,
                   skeleton_threshold=0.05, core_alpha=0.95, core_width_px=3)


def load_extract_cfg():
    try:
        import yaml
        with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as fh:
            EXTRACT_CFG.update((yaml.safe_load(fh) or {}).get("extract", {}) or {})
    except FileNotFoundError:
        pass


def repair_strokes(a: np.ndarray, core: bool = True) -> np.ndarray:
    """Відновлення блідих ділянок штриха (ручка погано писала):
    1) нормалізація — типовий штрих гліфа стає непрозорим (підсилення ≤ gain_max);
    2) крива контрасту 1−(1−a)^curve — піднімає середні значення, краї лишаються м'якими;
    3) непрозоре «ядро» вздовж скелета штриха (скелет проходить і крізь бліді ділянки) —
       заповнює пропуски; ширину штриха й далі задає оригінальне чорнило."""
    C = EXTRACT_CFG
    if not C["stroke_repair"] or a.max() <= 0:
        return a
    stroke = a > 0.1
    if stroke.sum() < 10:
        return a
    ref = float(np.percentile(a[stroke], C["ref_percentile"]))
    gain = min(C["gain_max"], 1.0 / max(ref, 1e-3))
    an = np.clip(a * max(gain, 1.0), 0, 1)
    # окремі дрібні компоненти (крапки, діакритики) — власне підсилення до повного чорнила
    nl, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.06).astype(np.uint8))
    for k in range(1, nl):
        if st[k, cv2.CC_STAT_AREA] > 0.15 * stroke.sum():
            continue
        comp = lab == k
        pk = float(np.percentile(a[comp], 90))
        if pk > 1e-3:
            an[comp] = np.maximum(an[comp], np.clip(a[comp] * min(4.0, 0.95 / pk), 0, 1))
    an = 1 - (1 - an) ** C["curve"]
    if not core:                       # слова: лише нормалізація яскравості
        return an.astype(np.float32)
    m = (cv2.GaussianBlur(an, (0, 0), 0.8) > C["skeleton_threshold"] * 2).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    sk = cv2.ximgproc.thinning(m * 255) > 0
    k = int(C["core_width_px"]) | 1
    core = cv2.dilate(sk.astype(np.uint8), np.ones((k, k), np.uint8)).astype(np.float32)
    core = cv2.GaussianBlur(core, (0, 0), 0.6) * C["core_alpha"]
    return np.maximum(an, np.minimum(core, 1.0)).astype(np.float32)


def page_pen_radius(alpha: np.ndarray, valid: np.ndarray) -> float | None:
    """Природна півширина лінії ручки на сторінці (px): контур на половині рівня типового штриха."""
    from .solid import stroke_radius
    v = alpha[valid & (alpha > 0.1)]
    if v.size < 500:
        return None
    ref = float(np.percentile(v, 85))
    sm = cv2.GaussianBlur(np.clip(alpha / max(ref, 1e-3), 0, 1), (0, 0), 1.0)
    m = (sm > 0.5) & valid
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 60       # без цяток і залишків друку
    return stroke_radius(keep[lab])


def process_cell(alpha_page: np.ndarray, cell: dict, base_y: float | None = None, raw_page: np.ndarray | None = None,
                 pen_r: float | None = None):
    inset = 0.45 * R
    x0, y0 = int(cell["x"] * R + inset), int(cell["y"] * R + inset)
    x1, y1 = int((cell["x"] + cell["w"]) * R - inset), int((cell["y"] + cell["h"]) * R - inset)
    a = alpha_page[y0:y1, x0:x1].copy()
    small = cell["kind"] == "symbol" and cell["key"] in ".,·:;'!?"
    DOTTED = set("іїijё;:!?")
    label = cell["key"][2:] if cell["key"].startswith("w:") else cell["key"].split("@")[0]
    dotted = any(ch in (set("іїij") if cell["kind"] == "word" else DOTTED) for ch in label)
    # зона підпису клітинки (вище верхньої напрямної): компоненти цілком там — надрукований підпис, не ручка
    shift = (base_y - cell["baseline"] * R) if base_y is not None else 0.0
    top_guide = cell["guides"][-1] * R + shift - y0
    nl0, lab0, st0, _ = cv2.connectedComponentsWithStats((a > 0.08).astype(np.uint8))
    stp = 7.1 * R
    guide_rows = [gy * R + shift - y0 for gy in cell["guides"]]
    for k in range(1, nl0):
        x_, y_, w_, h_, ar_ = st0[k]
        if y_ + h_ <= top_guide + 0.02 * stp:
            a[lab0 == k] = 0
            continue
        # дрібні пласкі залишки пунктиру/точкової напрямної, що лежать на лініях шаблону
        if not small and h_ <= 0.06 * stp and ar_ < 80 and any(abs(y_ + h_ / 2 - gr) < 0.06 * stp for gr in guide_rows):
            a[lab0 == k] = 0
    if cell["kind"] == "word":
        # слова: сині компоненти не видаляємо (лише цятки < 4 px); альфа — з інтенсивності, без dilation
        # бліді компоненти (пік < 0,3) — залишки надрукованого підпису/пунктиру, а не ручка
        nl, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.08).astype(np.uint8))
        for k in range(1, nl):
            comp = lab == k
            ar_k = st[k, cv2.CC_STAT_AREA]
            if ar_k < 4 or a[comp].max() < 0.3 or (ar_k < 12 and a[comp].max() < 0.35):
                a[comp] = 0
    else:
        # дрібні компоненти-крапки приймаються лише там, де крапки мають бути
        a = clean_alpha(a, min_area=12 if small else 45, allow_dots=dotted or small)
    if small:
        # залишки пунктиру шаблону: тонкі горизонтальні риски на базовій лінії
        brow0 = (base_y if base_y is not None else cell["baseline"] * R) - y0
        nl, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.1).astype(np.uint8))
        for k in range(1, nl):
            x_, y_, w_, h_, ar_ = st[k]
            if h_ <= 0.06 * 7.1 * R and w_ > 2.5 * h_ and abs(y_ + h_ / 2 - brow0) < 0.1 * 7.1 * R:
                a[lab == k] = 0
    if raw_page is not None and dotted:
        brow = (base_y if base_y is not None else cell["baseline"] * R) - y0
        letters = cell["kind"] in ("cyr_lower", "cyr_upper", "lat_lower", "lat_upper", "greek", "word")
        a = np.maximum(a, find_faint_dots(raw_page[y0:y1, x0:x1], a, base_row=brow, above_only=letters))
    total = float(a.sum())
    if total < (0.03 if small else 0.125) * R * R:   # майже немає чорнила — порожня
        return None, "порожня"
    solid_info = None
    src = None
    if EXTRACT_CFG.get("mode", "solid") == "solid":
        # суцільні штрихи: без напівпрозорих ділянок і пропусків (hwgen/solid.py)
        from .solid import normalize, solidify
        src = normalize(a)
        a, solid_info = solidify(a, is_word=(cell["kind"] == "word"), allow_dots=dotted or small, pen_r=pen_r)
    ys, xs = np.nonzero(a > 0.12)       # рамка — за чорнилом
    pad = 4
    cy0, cy1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, a.shape[0])
    cx0, cx1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, a.shape[1])
    crop = a[cy0:cy1, cx0:cx1]
    if solid_info is None:
        crop = repair_strokes(crop, core=(cell["kind"] != "word"))
    else:
        src = src[cy0:cy1, cx0:cx1]
    base_px = (base_y if base_y is not None else cell["baseline"] * R) - (y0 + cy0)
    flags = []
    iw, ih = a.shape[1], a.shape[0]
    if cell["kind"] not in ("word", "tall") and (cx1 - cx0) > 0.92 * iw and (cy1 - cy0) > 0.85 * ih:
        flags.append("закреслено?")
    ent, ext = entry_exit(crop)
    meta = dict(key=cell["key"], variant=cell["variant"], kind=cell["kind"], lines=cell["lines"],
                w=int(crop.shape[1]), h=int(crop.shape[0]), baseline=round(float(base_px), 2),
                step_px=round(7.1 * R, 2) if "step_mm" not in cell else cell["step_mm"] * R,
                entry=ent, exit=ext, ink=round(total / (R * R), 3), flags=flags)
    if solid_info is not None:
        meta["solid"] = dict(r=solid_info["r"], filled_holes=solid_info["filled_holes"],
                             bridges=[[list(p), list(q), L] for p, q, L in solid_info["bridges"]],
                             removed_specks=[[int(x - cx0), int(y - cy0), int(w), int(h)] for x, y, w, h in solid_info.get("removed_specks", [])])
        meta["_src"] = src
    return (crop, meta), None


def save_glyph(path: str, alpha: np.ndarray, ink_rgb):
    h, w = alpha.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = np.array(ink_rgb, np.uint8)
    rgba[..., 3] = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


# ---------------------------------------------------------------- головне ----

def extract(sheets_dir: str, out_dir: str, debug: bool = True) -> dict:
    with open(LAYOUT_PATH, encoding="utf-8") as fh:
        layout = json.load(fh)
    load_extract_cfg()
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in glob.glob(os.path.join(sheets_dir, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic")))
    if not files:
        raise SystemExit(f"У {sheets_dir} немає зображень")
    by_page = {}
    for f in files:
        rgb = load_upright(f)
        page, warped, msg = rectify(rgb, layout)
        print(f"  {os.path.basename(f)}: сторінка {page} ({msg})")
        if page is None:
            continue
        if page in by_page:
            print(f"    увага: сторінка {page} вже була — беру останній файл")
        by_page[page] = (f, warped)
    index: dict[str, list] = defaultdict(list)
    report = []
    ink_colors = []
    for page, (f, warped) in sorted(by_page.items()):
        od, paper = optical_density(warped)
        palette = _guess_palette(warped)
        valid = np.zeros(od.shape[:2], bool)
        for cell in layout["pages"][page - 1]["cells"]:   # чорнило шукаємо лише в клітинках
            valid[int(cell["y"] * R):int((cell["y"] + cell["h"]) * R), int(cell["x"] * R):int((cell["x"] + cell["w"]) * R)] = True
        M, ink_mag, ink_T = estimate_bases(od, palette, valid)
        ink_rgb = tuple(int(c) for c in np.clip(ink_T * 235, 0, 255))
        ink_colors.append(ink_rgb)
        alpha, mark, raw = unmix_alpha(od, M, ink_mag)
        if debug:
            dbg = os.path.join(ROOT, "debug")
            os.makedirs(dbg, exist_ok=True)
            Image.fromarray((255 - alpha * 255).astype(np.uint8)).resize(
                (warped.shape[1] // 3, warped.shape[0] // 3)).save(os.path.join(dbg, f"extract_alpha_p{page}.jpg"))
        n_ok = 0
        cells = layout["pages"][page - 1]["cells"]
        det = [detect_baseline(mark, alpha, c) for c in cells]
        n_det = sum(d is not None for d in det)
        bases = smooth_baselines(cells, det)
        shifts = [b - c["baseline"] * R for b, c in zip(bases, cells)]
        pen_r = page_pen_radius(alpha, valid) if EXTRACT_CFG.get("mode", "solid") == "solid" else None
        if pen_r:
            print(f"  сторінка {page}: півширина штриха ручки {pen_r:.2f} px ({2 * pen_r / R:.2f} мм)")
        for cell, by in zip(cells, bases):
            res, why = process_cell(alpha, cell, by, raw, pen_r)
            if res is None:
                report.append(f"{cell['key']} v{cell['variant']}: {why}")
                continue
            crop, meta = res
            fname = f"{cell['safe_id']}_v{cell['variant']}.png"
            save_glyph(os.path.join(out_dir, fname), crop, ink_rgb)
            src = meta.pop("_src", None)
            if src is not None:          # еталон для tests/test_glyphs.py: нормалізоване сире чорнило
                os.makedirs(os.path.join(out_dir, "src"), exist_ok=True)
                Image.fromarray(np.clip(src * 255 + 0.5, 0, 255).astype(np.uint8), "L").save(
                    os.path.join(out_dir, "src", fname), optimize=True)
            meta["file"] = fname
            meta["page"] = page
            index[cell["key"]].append(meta)
            if meta["flags"]:
                report.append(f"{cell['key']} v{cell['variant']}: {', '.join(meta['flags'])} ({fname})")
            n_ok += 1
        sh = np.array(shifts) / R if shifts else np.zeros(1)
        print(f"  сторінка {page}: палітра {palette}, колір чорнила {ink_rgb}, гліфів {n_ok}; "
              f"пунктир знайдено в {n_det}/{len(cells)} клітинках, зсув від розкладки {np.median(sh):+.2f} мм "
              f"(від {sh.min():+.2f} до {sh.max():+.2f})")
    # викиди: варіант, чия висота/глибина сильно відрізняється від інших варіантів того ж символу
    for key, lst in index.items():
        if len(lst) < 3 or key.startswith("w:"):   # слова природно різні за висотою (крапки, виносні)
            continue
        asc = np.array([m["baseline"] for m in lst], float)
        des = np.array([m["h"] - m["baseline"] for m in lst], float)
        ma, md = np.median(asc), np.median(des)
        for m, a_, d_ in zip(lst, asc, des):
            if abs(a_ - ma) > 0.35 * max(ma, 20) + 6 or abs(d_ - md) > 0.35 * 7.1 * R:
                m["flags"].append("висота не як у інших варіантів")
                report.append(f"{key} v{m['variant']}: висота/глибина відрізняється від інших варіантів ({m['file']})")
    idx = dict(px_per_mm=R, step_px=7.1 * R, ink_rgb=list(np.median(np.array(ink_colors), 0).astype(int).tolist())
               if ink_colors else list(INK_RGB_FALLBACK), glyphs=index)
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(idx, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "extract_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    missing = [p for p in range(1, len(layout["pages"]) + 1) if p not in by_page]
    if missing:
        print(f"  немає сторінок шаблону: {missing}")
    excl = os.path.join(out_dir, "exclude.txt")
    if not os.path.exists(excl):
        with open(excl, "w", encoding="utf-8") as fh:
            fh.write("# Погані гліфи — по одному на рядок: ім'я з контрольного аркуша (напр. u0430_v2),\n"
                     "# або «символ варіант» (напр. «а 2»), або просто символ — виключити всі варіанти.\n")
    crossed = [m["file"][:-4] for v in index.values() for m in v if "закреслено?" in m["flags"]]
    if crossed:
        have = open(excl, encoding="utf-8").read()
        with open(excl, "a", encoding="utf-8") as fh:
            for c in crossed:
                if c not in have:
                    fh.write(f"{c}   # авто: схоже на закреслену клітинку\n")
    from .quality import quarantine
    quarantine(out_dir, margin=0.7, verbose=False)
    contact_sheet(out_dir)
    n = sum(len(v) for v in index.values())
    print(f"extract: {n} гліфів, {len(index)} символів → {out_dir}; проблеми: {len(report)} (extract_report.txt)")
    return idx


def _guess_palette(rgb: np.ndarray) -> str:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = ((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 50) & (hsv[..., 2] > 120)
    return "red" if red.mean() > 0.002 else "mono"


# ---------------------------------------------------------- контрольний аркуш ----

def load_exclude(out_dir: str) -> set:
    """Повертає множину файлів (без .png), які треба виключити."""
    path = os.path.join(out_dir, "exclude.txt")
    with open(os.path.join(out_dir, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)["glyphs"]
    res = set()
    qpath = os.path.join(out_dir, "quarantine.txt")
    kpath = os.path.join(out_dir, "keep.txt")
    keep = set()
    if os.path.exists(kpath):
        keep = {l.split("#", 1)[0].strip() for l in open(kpath, encoding="utf-8")} - {""}
    if os.path.exists(qpath):
        for l in open(qpath, encoding="utf-8"):
            f = l.split("#", 1)[0].strip()
            if f and f not in keep:
                res.add(f)
    if not os.path.exists(path):
        return res
    for raw in open(path, encoding="utf-8"):
        line = raw.split("#", 1)[0].strip() if not raw.strip().startswith("#") else ""
        if not line:
            continue
        files = {m["file"][:-4]: (k, m["variant"]) for k, v in idx.items() for m in v}
        if line in files or line.replace(".png", "") in files:
            res.add(line.replace(".png", ""))
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].isdigit() and parts[0] in idx:
            res |= {m["file"][:-4] for m in idx[parts[0]] if m["variant"] == int(parts[1])}
        elif line in idx:
            res |= {m["file"][:-4] for m in idx[line]}
        elif ("w:" + line) in idx:
            res |= {m["file"][:-4] for m in idx["w:" + line]}
        else:
            print(f"  exclude.txt: не зрозумів рядок «{line}»")
    return res


def contact_sheet(out_dir: str, cols: int = 10, tile_step: int = 70):
    with open(os.path.join(out_dir, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    excl = load_exclude(out_dir)
    font_path = next(p for p in FONT_CANDIDATES if os.path.exists(p))
    font = ImageFont.truetype(font_path, 13)
    small = ImageFont.truetype(font_path, 10)
    items = [(k, m) for k, v in idx["glyphs"].items() for m in v]
    tw = 230
    per_page = cols * 10
    sheets = []
    for s in range(0, len(items), per_page):
        chunk = items[s:s + per_page]
        rows = (len(chunk) + cols - 1) // cols
        max_lines = max(m["lines"] for _, m in chunk)
        th = int(18 + tile_step * (max_lines + 0.1) + 0.55 * tile_step + 16)
        img = Image.new("RGB", (cols * tw, rows * th), "white")
        d = ImageDraw.Draw(img)
        for i, (k, m) in enumerate(chunk):
            ox, oy = (i % cols) * tw, (i // cols) * th
            sc = tile_step / m["step_px"]
            g = Image.open(os.path.join(out_dir, m["file"]))
            gw, gh = max(1, int(g.width * sc)), max(1, int(g.height * sc))
            if gw > tw - 10:
                f2 = (tw - 10) / gw
                gw, gh, sc = int(gw * f2), int(gh * f2), sc * f2
            g = g.resize((gw, gh), Image.LANCZOS)
            base_y = oy + 18 + int(tile_step * (max_lines + 0.1))
            base_y = min(base_y, oy + th - 14 - int((m["h"] - m["baseline"]) * sc))
            gx, gy = ox + 6, int(base_y - m["baseline"] * sc)
            d.line([(ox + 2, base_y), (ox + tw - 4, base_y)], fill=(170, 200, 230), width=1)
            d.line([(ox + 2, base_y - tile_step * m["lines"]), (ox + tw - 4, base_y - tile_step * m["lines"])],
                   fill=(225, 235, 245), width=1)
            img.paste(g, (gx, gy), g)
            if m.get("entry") and m["kind"] == "cyr_lower":
                for pt, col in ((m["entry"], (0, 170, 0)), (m["exit"], (220, 0, 0))):
                    px, py = gx + pt[0] * sc, gy + pt[1] * sc
                    d.ellipse([px - 3, py - 3, px + 3, py + 3], outline=col, width=2)
            lab = k[2:] if k.startswith("w:") else k
            d.text((ox + 4, oy + 2), f"{lab}  v{m['variant']}", fill=(0, 0, 0), font=font)
            d.text((ox + 4, oy + th - 14), m["file"][:-4], fill=(110, 110, 110), font=small)
            bad = m["file"][:-4] in excl
            if bad or m["flags"]:
                d.rectangle([ox + 1, oy + 1, ox + tw - 2, oy + th - 2], outline=(230, 0, 0) if bad else (240, 150, 0), width=3)
                if bad:
                    d.line([(ox + 1, oy + 1), (ox + tw - 2, oy + th - 2)], fill=(230, 0, 0), width=2)
            d.rectangle([ox, oy, ox + tw - 1, oy + th - 1], outline=(220, 220, 220))
        p = os.path.join(out_dir, f"contact_sheet_{len(sheets) + 1:02d}.png")
        img.save(p, optimize=True)
        sheets.append(p)
    print(f"  контрольні аркуші: {len(sheets)} шт. ({os.path.basename(sheets[0])} …)" if sheets else "  немає гліфів")
    return sheets

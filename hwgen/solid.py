"""Суцільні штрихи гліфа: без напівпрозорих ділянок і без пропусків ручки.

Кулькова ручка на скані дає «смугасте» чорнило: білі смуги всередині штриха, бліді ділянки
(ручка ледве писала) і місцями повні пропуски. Гліф перебудовується як суцільна форма:

1. нормалізація яскравості — типовий штрих → 1 (окремі дрібні компоненти, як-от крапки, — власне підсилення);
2. контур штриха — на половині рівня після легкого розмиття (природна ширина лінії);
3. бліді ділянки — вісь штриха, знайдена на низькому порозі, обводиться «трубкою» типової
   ширини штриха, тож бліде місце стає таким самим, як решта лінії (не тоншим і не товщим);
4. білі смуги всередині штриха (дрібні дірки) заливаються; справжні петлі (а, е, о, в …) лишаються —
   розрізнення за радіусом найбільшого вписаного кола;
5. пропуски без чорнила — кінці штрихів, які продовжують один одного (близько й у тому ж напрямку),
   з'єднуються гладкою кривою Ерміта тієї ж ширини;
6. згладжений контур → альфа: усередині рівно 1, перехід на краю ≈ 1,5 px.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

PAPER = 0.2      # середня густина в просвіті, нижче якої це папір (петля), а не бліде чорнило
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ------------------------------------------------------------- допоміжне ----

def disk(r: float) -> np.ndarray:
    k = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def skeleton(m: np.ndarray) -> np.ndarray:
    if not m.any():
        return np.zeros(m.shape, bool)
    return cv2.ximgproc.thinning(m.astype(np.uint8) * 255, thinningType=cv2.ximgproc.THINNING_GUOHALL) > 0


def neighbours(sk: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    return cv2.filter2D(sk.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT).astype(np.int32) * sk


def endpoints(sk: np.ndarray) -> list[tuple[int, int]]:
    ys, xs = np.nonzero(neighbours(sk) == 1)
    return list(zip(ys.tolist(), xs.tolist()))


def prune_spurs(sk: np.ndarray, n: int) -> np.ndarray:
    """Прибирає короткі відростки скелета (≤ n px), не вкорочуючи справжні кінці штрихів:
    1) n разів знімаються всі вільні кінці — відростки біля розгалужень зникають повністю;
    2) кінці, що лишилися, знову доростають уздовж початкового скелета (на n + 1 px)."""
    orig = sk.copy()
    sk = sk.copy()
    for _ in range(max(0, n)):
        nb = neighbours(sk)
        ends = (nb == 1) | (nb == 0) & sk
        if not ends.any():
            break
        sk &= ~ends
    nb = neighbours(sk)
    grow = ((nb == 1) | (nb == 0)) & sk
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(max(0, n) + 1):
        grow = (cv2.dilate(grow.astype(np.uint8), k3).astype(bool) & orig) | grow
    return sk | grow


def trace_dir(sk: np.ndarray, p: tuple[int, int], n: int):
    """Напрямок «назовні» з кінця скелета p: від точки за n кроків уздовж скелета до p (одиничний (x, y))."""
    H, W = sk.shape
    path = [p]
    seen = {p}
    cur = p
    for step in range(n):
        if step > 0:                      # розгалуження — далі вже інша гілка
            deg = sum(1 for dy, dx in NB8 if 0 <= cur[0] + dy < H and 0 <= cur[1] + dx < W and sk[cur[0] + dy, cur[1] + dx])
            if deg >= 3:
                break
        nxt = None
        for dy, dx in NB8:
            q = (cur[0] + dy, cur[1] + dx)
            if 0 <= q[0] < H and 0 <= q[1] < W and sk[q] and q not in seen:
                nxt = q
                if dy == 0 or dx == 0:
                    break
        if nxt is None:
            break
        seen.add(nxt)
        path.append(nxt)
        cur = nxt
    if len(path) < 3:
        return None, len(path)
    d = np.array([p[1] - cur[1], p[0] - cur[0]], float)
    nd = np.linalg.norm(d)
    return (d / nd if nd > 0 else None), len(path)


def stroke_radius(m: np.ndarray, default: float = 3.5) -> float:
    """Типова півширина штриха: медіана відстані до краю на скелеті."""
    sk = skeleton(m)
    if not sk.any():
        return default
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    v = dt[sk]
    v = v[v > 0.5]
    return float(np.median(v)) if v.size else default


def hermite(p0, t0, p1, t1, n):
    t = np.linspace(0, 1, n)[:, None]
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return h00 * p0 + h10 * t0 + h01 * p1 + h11 * t1


def holes(m: np.ndarray):
    """Дірки маски (фонові компоненти, що не торкаються краю): (мітки, статистика, радіус вписаного кола)."""
    inv = (~m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    H, W = m.shape
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    out = []
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        out.append((k, int(area), float(dt[lab == k].max())))
    return lab, out


# ----------------------------------------------------------------- кроки ----

def normalize(a: np.ndarray) -> np.ndarray:
    """Типовий штрих → 1; окремі дрібні компоненти (крапки, діакритики) — власне підсилення."""
    stroke = a > 0.1
    if stroke.sum() < 5:
        return a.copy()
    ref = float(np.percentile(a[stroke], 85))
    an = np.clip(a / max(ref, 1e-3), 0, 1)
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.06).astype(np.uint8))
    total = stroke.sum()
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] > 0.15 * total:
            continue
        comp = lab == k
        pk = float(np.percentile(a[comp], 90))
        if pk > 1e-3:
            an[comp] = np.maximum(an[comp], np.clip(a[comp] * min(4.0, 0.95 / pk), 0, 1))
    return an.astype(np.float32)


def bridge_gaps(m: np.ndarray, r: float, max_gap: float, max_angle: float = 40.0, min_len: float | None = None):
    """З'єднує кінці штрихів через пропуски ручки. Повертає (нова маска, список містків)."""
    m = m.copy()
    bridges = []
    min_len = min_len if min_len is not None else 3.0 * r
    for _ in range(8):
        sk = skeleton(m)
        n_c, lab = cv2.connectedComponents(m.astype(np.uint8))
        sk_len = np.bincount(lab[sk], minlength=n_c)
        eps = []
        for p in endpoints(sk):
            c = lab[p]
            if sk_len[c] < min_len:          # крапка/коротка риска — без напрямку, не з'єднуємо
                continue
            d, ln = trace_dir(sk, p, int(round(3 * r)) + 2)
            if d is None or ln < 4:          # напрямок — з відрізка до розгалуження (≥ 4 px)
                continue
            eps.append((p, d, c))
        best = None
        for i in range(len(eps)):
            for j in range(i + 1, len(eps)):
                (pi, di, ci), (pj, dj, cj) = eps[i], eps[j]
                v = np.array([pj[1] - pi[1], pj[0] - pi[0]], float)
                L = float(np.linalg.norm(v))
                if L < 1.0 or L > max_gap:
                    continue
                u = v / L
                a1 = math.degrees(math.acos(float(np.clip(di @ u, -1, 1))))
                a2 = math.degrees(math.acos(float(np.clip(-dj @ u, -1, 1))))
                if a1 > max_angle or a2 > max_angle:
                    continue
                # уже з'єднані поруч (той самий штрих, що загинається) — не чіпаємо
                if ci == cj:
                    line = np.zeros(m.shape, np.uint8)
                    cv2.line(line, (pi[1], pi[0]), (pj[1], pj[0]), 1, 1)
                    if (m[line > 0]).mean() > 0.6:
                        continue
                score = L * (1 + (a1 + a2) / 90.0)
                if best is None or score < best[0]:
                    best = (score, pi, di, pj, dj, L)
        if best is None:
            break
        _, pi, di, pj, dj, L = best
        p0, p1 = np.array([pi[1], pi[0]], float), np.array([pj[1], pj[0]], float)
        curve = hermite(p0, di * L, p1, -dj * L, max(4, int(L) + 2))
        rr = max(1, int(round(r)))
        tube = np.zeros(m.shape, np.uint8)
        pts = np.round(curve).astype(np.int32)
        for q0, q1 in zip(pts[:-1], pts[1:]):
            cv2.line(tube, tuple(q0), tuple(q1), 1, 2 * rr + 1)
        m |= tube.astype(bool)
        bridges.append((tuple(pi), tuple(pj), round(L, 1)))
    return m, bridges


def thicken_necks(m: np.ndarray, r: float, ratio: float = 0.6) -> int:
    """Точки скелета, де штрих тонший за ratio від типової ширини (не біля кінців і не в крапках),
    отримують диск радіуса r — бліде/тонке місце стає звичайним штрихом. Повертає к-сть точок."""
    sk = skeleton(m)
    if not sk.any():
        return 0
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    n_c, lab = cv2.connectedComponents(m.astype(np.uint8))
    sk_len = np.bincount(lab[sk], minlength=n_c)
    big = sk_len[lab] >= 4 * r
    near_end = np.zeros(m.shape, np.uint8)
    for (y, x) in endpoints(sk):
        cv2.circle(near_end, (x, y), int(round(2.5 * r)), 1, -1)
    w = 2 * dt
    if not (sk & big).any():
        return 0
    wmed = float(np.median(w[sk & big]))
    pts = sk & big & (near_end == 0) & (w < ratio * wmed)
    ys, xs = np.nonzero(pts)
    rr = max(1, int(round(r)))
    for y, x in zip(ys, xs):
        cv2.circle(m.view(np.uint8), (int(x), int(y)), rr, 1, -1)
    return len(ys)


def solidify(a: np.ndarray, is_word: bool = False, allow_dots: bool = True, pen_r: float | None = None,
             debug: dict | None = None):
    """a — альфа чорнила (0..1) клітинки → (суцільна альфа, діагностика dict)."""
    info = {"bridges": [], "filled_holes": 0, "r": None}
    if a.max() <= 0.02:
        return a.copy(), info
    an = normalize(a)
    sm = cv2.GaussianBlur(an, (0, 0), 1.0)
    core = sm > 0.5                      # природна ширина лінії — на половині рівня
    if core.sum() < 6:
        core = sm > 0.5 * float(sm.max())
    r_own = stroke_radius(core)
    # одна ручка: півширина близька до загальної (±15 %), щоб гліфи не відрізнялись товщиною
    r = float(np.clip(r_own, 0.85 * pen_r, 1.15 * pen_r)) if pen_r else r_own
    r = float(np.clip(r, 2.0, 8.0))
    info["r"] = round(r, 2)
    info["removed_specks"] = []

    # справжні петлі (а, е, о, в, 9 …): замкнені просвіти, де в оригіналі папір, — їх не заливаємо
    # і не даємо заростати при вирівнюванні товщини; білі смуги в штриху (там бліде чорнило) — заливаються
    counters = np.zeros(core.shape, bool)
    lab_c, hl_c = holes(core)
    for k, area, rin in hl_c:
        reg = lab_c == k
        if area > 6 and rin > 0.45 * r and float(sm[reg].mean()) < PAPER:   # мікропетлі ручка заливає
            counters |= reg

    def fill_streaks(mask):
        lab_h, hl = holes(mask)
        n_f = 0
        for k, area, rin in hl:
            reg = lab_h == k
            inked = float(sm[reg].mean()) >= PAPER       # біла смуга в штриху: в оригіналі тут бліде чорнило
            narrow = rin <= 0.45 * r or area <= 6         # такий вузький просвіт не буває петлею
            if (inked or narrow) and not (reg & counters).any():
                mask[reg] = True
                n_f += 1
        return n_f

    # бліді ділянки: компоненти низького порогу, що містять справжнє чорнило
    lo = sm > 0.10
    n, lab, st, _ = cv2.connectedComponentsWithStats(lo.astype(np.uint8))
    has_core = np.zeros(n, bool)
    has_core[np.unique(lab[core])] = True
    has_core[0] = False
    # компоненти без «впевненого» ядра — ручка ледь торкалася паперу:
    #  * видовжені (блідий штрих) — стають штрихом повної ширини (трубка по осі нижче);
    #  * компактні (бліда крапка над і/ї, у ; : ! ?) — повноцінна крапка там, де крапки бувають
    for k in range(1, n):
        if has_core[k]:
            continue
        x, y, w, h, area = st[k]
        reg = lab == k
        if float(sm[reg].max()) < 0.18:
            continue
        compact = max(w, h) <= 3.5 * max(1, min(w, h)) and max(w, h) < 4 * r
        if not compact and area >= 15:
            has_core[k] = True
        elif compact and area >= 8 and (allow_dots or is_word):
            has_core[k] = True
            cy, cx = (float(v.mean()) for v in np.nonzero(reg))
            cv2.circle(core.view(np.uint8), (int(round(cx)), int(round(cy))), max(1, int(round(0.9 * r))), 1, -1)
        elif compact and area >= 8 and core.any():
            # блідий фрагмент поруч зі штрихом там, де крапок не буває, — початок/кінець штриха за пропуском ручки:
            # приєднати штрихом повної ширини до найближчої точки лінії; далекий — цятка, прибирається
            ys_c, xs_c = np.nonzero(core)
            cy, cx = (float(v.mean()) for v in np.nonzero(reg))
            d2 = (ys_c - cy) ** 2 + (xs_c - cx) ** 2
            j = int(np.argmin(d2))
            L = float(np.sqrt(d2[j]))
            if L <= 5.0 * r:
                has_core[k] = True
                rr = max(1, int(round(r)))
                p0, p1 = (int(round(cx)), int(round(cy))), (int(xs_c[j]), int(ys_c[j]))
                cv2.line(core.view(np.uint8), p0, p1, 1, 2 * rr + 1)
                cv2.circle(core.view(np.uint8), p0, rr, 1, -1)
                info["bridges"].append(((int(round(cy)), int(round(cx))), (int(ys_c[j]), int(xs_c[j])), round(L, 1)))
            else:
                info["removed_specks"].append([int(x), int(y), int(w), int(h)])
        elif compact:                     # бліда крихта там, де крапок не буває, — цятка, прибирається
            info["removed_specks"].append([int(x), int(y), int(w), int(h)])
    lo = has_core[lab]
    lo = cv2.morphologyEx(lo.astype(np.uint8), cv2.MORPH_CLOSE, disk(1)).astype(bool)
    sk_lo = prune_spurs(skeleton(lo), int(round(r)))
    tube = cv2.dilate(sk_lo.astype(np.uint8), disk(r)).astype(bool)      # повна ширина й круглий кінець, як у кулькової ручки
    m = core | tube
    if debug is not None:
        debug.update(sm=sm, core=core, lo=lo, sk_lo=sk_lo, tube=tube, m0=m.copy())

    # білі смуги біля краю (вирізи) — легке закриття; потім дрібні дірки всередині
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, disk(1)).astype(bool)
    info["filled_holes"] = fill_streaks(m)

    # пропуски без чорнила
    if is_word:
        m, br = bridge_gaps(m, r, max_gap=2.6 * r, max_angle=30)
    else:
        m, br = bridge_gaps(m, r, max_gap=5.5 * r, max_angle=40)
    info["bridges"] += br
    if debug is not None:
        debug["m_bridged"] = m.copy()

    # товщина → цільова: зсув контуру за полем відстаней (дірки, залиті вище, лишаються залитими)
    r_now = stroke_radius(m, default=r)
    delta = r_now - r
    if abs(delta) > 0.3:
        din = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        dout = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        sd = np.where(m, -din, dout)
        m = sd < -delta if delta > 0 else sd <= -delta
    # мінімальна ширина вздовж усього штриха: без перетяжок (тонкий початок, що зливається з іншим штрихом)
    sk = prune_spurs(skeleton(m), int(round(r)))
    m |= cv2.dilate(sk.astype(np.uint8), disk(r)).astype(bool)

    # відірвані цятки там, де крапок не буває
    if not allow_dots and not is_word:
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n2 > 2:
            tot = st2[1:, cv2.CC_STAT_AREA].sum()
            for k in range(1, n2):
                if st2[k, cv2.CC_STAT_AREA] < max(30, 0.025 * tot):
                    m[lab2 == k] = False
                    x, y, w, h = (int(v) for v in st2[k, :4])
                    info["removed_specks"].append([x, y, w, h])
    # другий прохід містків — по остаточній формі (після вирівнювання товщини кінці зсуваються)
    if is_word:
        m, br2 = bridge_gaps(m, r, max_gap=2.6 * r, max_angle=30)
    else:
        m, br2 = bridge_gaps(m, r, max_gap=5.5 * r, max_angle=40)
    info["bridges"] += br2
    m &= ~counters

    # згладжений контур → альфа (усередині 1, м'який край)
    mb = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.1)
    m2 = mb > 0.5
    # згладжування не має відкривати залиті дірки
    fill_streaks(m2)
    # мінімальна ширина ще раз — по остаточному (згладженому) скелету, двічі: скелет зсувається після доповнення
    for _ in range(2):
        sk2 = prune_spurs(skeleton(m2), int(round(r)))
        m2 |= cv2.dilate(sk2.astype(np.uint8), disk(r)).astype(bool)
    # тонкі місця (перетяжки, шви між частинами, що торкаються): дорисувати штрих повної ширини саме там
    for _ in range(3):
        n_fix = thicken_necks(m2, r)
        if not n_fix:
            break
    fill_streaks(m2)
    m2 &= ~counters
    din = cv2.distanceTransform(m2.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~m2).astype(np.uint8), cv2.DIST_L2, 5)
    sd = np.where(m2, -(din - 0.5), dout - 0.5)          # < 0 усередині
    sd = cv2.GaussianBlur(sd.astype(np.float32), (0, 0), 0.7)
    alpha = np.clip(0.5 - sd / 1.5, 0, 1).astype(np.float32)
    return alpha, info

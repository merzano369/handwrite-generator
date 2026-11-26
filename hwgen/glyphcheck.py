"""Перевірка якості гліфа: суцільність чорнила, відсутність пропусків, вірність оригіналу.

Перевіряється готовий PNG (альфа) — незалежно від того, як його отримано:
  * semi     — напівпрозорі ділянки: усередині штриха (далі 2 px від краю) альфа < 0,97
               або «туман» 0,05…0,95 далі 2 px від контуру;
  * hole     — дірки-смуги: замкнені просвіти там, де в оригіналі було (бліде) чорнило, або «шпилькові» (≤ 3 px, вписаний радіус < 0,4 півширини);
               без оригіналу — просвіти, вужчі за половину ширини штриха (справжні петлі літер дозволені);
  * neck     — перетяжки: штрих місцями тонший за 45 % своєї типової ширини (не на кінцях);
  * gap      — пропуски: два кінці штриха поруч (≤ 4 півширини) і продовжують один одного;
  * lost     — втрачене чорнило: > 1 % впевненого чорнила оригіналу далі 1,5 px від гліфа,
               або блідий компонент оригіналу (крапка, тонкий штрих) зник повністю;
  * extra    — домальоване: > 4 % площі гліфа далеко від будь-якого чорнила оригіналу (крім містків);
  * specks   — відірвані цятки, яких не має бути (крапки дозволені лише в і ї й ; : ! ? . , тощо).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .solid import endpoints, holes, skeleton, trace_dir

DOT_CHARS = set("іїйijё;:!?.,·%…'\"«»ʼ’÷")


def _label(key: str) -> str:
    return key[2:] if key.startswith("w:") else key.split("@")[0]


def width_profile(m: np.ndarray):
    """(скелет, ширина на скелеті 2·dt, типова півширина r)."""
    sk = skeleton(m)
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    w = 2 * dt
    v = dt[sk]
    v = v[v > 0.5]
    r = float(np.median(v)) if v.size else 0.0
    return sk, w, r


def find_gaps(m: np.ndarray, r: float, max_gap: float, max_angle: float, min_len: float):
    sk = skeleton(m)
    n_c, lab = cv2.connectedComponents(m.astype(np.uint8))
    sk_len = np.bincount(lab[sk], minlength=n_c)
    eps = []
    for p in endpoints(sk):
        c = lab[p]
        if sk_len[c] < min_len:
            continue
        d, ln = trace_dir(sk, p, int(round(3 * r)) + 2)
        if d is None or ln < 4:
            continue
        eps.append((p, d, c))
    out = []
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
            if ci == cj:
                line = np.zeros(m.shape, np.uint8)
                cv2.line(line, (pi[1], pi[0]), (pj[1], pj[0]), 1, 1)
                if m[line > 0].mean() > 0.6:
                    continue
            out.append((pi, pj, round(L, 1)))
    return out


def check_glyph(alpha: np.ndarray, key: str, kind: str, src: np.ndarray | None = None,
                bridges: list | None = None, removed: list | None = None) -> dict:
    """→ {назва перевірки: опис проблеми}; порожній словник — гліф ідеальний."""
    P = {}
    label = _label(key)
    is_word = key.startswith("w:")
    m = alpha >= 0.5
    if m.sum() < 4:
        return {"empty": "немає чорнила"}
    din = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)

    # semi: напівпрозорість усередині й «туман» навколо
    inner = din > 2.0
    bad_in = int((inner & (alpha < 0.97)).sum())
    haze = (alpha > 0.05) & (alpha < 0.95) & (np.maximum(din, dout) > 2.0)
    bad_haze = int(haze.sum())
    if bad_in or bad_haze > 3:
        P["semi"] = f"напівпрозорих px усередині {bad_in}, туману {bad_haze}"

    sk, w, r = width_profile(m)
    r = max(r, 1.5)

    # hole: вузькі замкнені просвіти
    lab_h, hl = holes(m)
    sb = cv2.GaussianBlur(src.astype(np.float32), (0, 0), 1.0) if (src is not None and src.shape == alpha.shape) else None
    slits = []
    for k, a_, rin in hl:
        if sb is not None:
            # дефект — просвіт там, де в оригіналі було чорнило (біла смуга кулькової ручки), або «шпилькова» дірка;
            # просвіт, де в оригіналі папір, — справжня петля літери
            if a_ <= 3 or rin < 0.4 * r or float(sb[lab_h == k].mean()) >= 0.2:
                slits.append((a_, round(rin, 1)))
        elif rin < max(1.2, 0.5 * r):
            slits.append((a_, round(rin, 1)))
    if slits:
        P["hole"] = f"дірки-смуги {len(slits)} (площа, вписаний радіус): {slits[:4]}"

    # neck: перетяжки (не біля кінців штриха і не в дрібних компонентах)
    n_c, lab = cv2.connectedComponents(m.astype(np.uint8))
    sk_len = np.bincount(lab[sk], minlength=n_c)
    ends = endpoints(sk)
    near_end = np.zeros(m.shape, np.uint8)
    for (y, x) in ends:
        cv2.circle(near_end, (x, y), int(round(2.5 * r)), 1, -1)
    big = sk_len[lab] >= 4 * r
    pts = sk & big & (near_end == 0)
    if pts.any():
        wmed = float(np.median(w[sk & big])) if (sk & big).any() else 2 * r
        thin = pts & (w < 0.45 * wmed)
        if thin.sum() >= 2:
            ys, xs = np.nonzero(thin)
            P["neck"] = f"перетяжки: {int(thin.sum())} px (мін. ширина {w[thin].min():.1f} при типовій {wmed:.1f}), напр. ({xs[0]},{ys[0]})"

    # gap: кінці, що продовжують один одного
    if is_word:
        gaps = find_gaps(m, r, max_gap=2.0 * r, max_angle=28, min_len=3 * r)
    else:
        gaps = find_gaps(m, r, max_gap=4.0 * r, max_angle=35, min_len=3 * r)
    if gaps:
        P["gap"] = f"пропуски {len(gaps)}: {gaps[:3]}"

    # specks: дрібні відірвані компоненти
    if not any(ch in DOT_CHARS for ch in label) and kind not in ("word",):
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n2 > 2:
            areas = st2[1:, cv2.CC_STAT_AREA]
            tiny = [int(a) for a in areas if a < max(25, 0.02 * areas.sum())]
            if tiny:
                P["specks"] = f"відірвані цятки: площі {tiny[:5]}"

    # вірність оригіналу
    if src is not None and src.shape == alpha.shape:
        s = cv2.GaussianBlur(src.astype(np.float32), (0, 0), 1.0)
        sure = s > 0.55
        if sure.sum() > 10:
            # втрачене = впевнене чорнило далі 1,5 px від гліфа (відсутня частина штриха);
            # вирівнювання товщини до однієї ручки зсуває край на 1–1,5 px — це не втрата
            lost = sure & (dout > 1.5)
            # відірвані цятки, які hwgen/solid.py прибрав навмисно (там, де крапок не буває), — не втрата
            for x, y, w, h in removed or []:
                lost[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = False
            frac = float(lost.sum()) / float(sure.sum())
            if frac > 0.01:
                ys, xs = np.nonzero(lost)
                P["lost"] = f"втрачено {frac * 100:.1f} % чорнила оригіналу, напр. ({xs[0]},{ys[0]})"
        # зниклі частини: блідий компонент оригіналу (крапка, тонкий штрих), від якого в гліфі нічого не лишилось
        faint = (s > 0.15).astype(np.uint8)
        nf, labf, stf, _ = cv2.connectedComponentsWithStats(faint)
        cover = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        removed_mask = np.zeros(m.shape, bool)
        for x, y, w, h in removed or []:
            removed_mask[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = True
        gone = []
        for k in range(1, nf):
            reg = labf == k
            if stf[k, cv2.CC_STAT_AREA] >= 8 and float(s[reg].max()) >= 0.18 and not (reg & cover).any()                     and not (reg & removed_mask).any():
                gone.append((int(stf[k, 0]), int(stf[k, 1]), int(stf[k, cv2.CC_STAT_AREA])))
        if gone:
            P["lost"] = (P.get("lost", "") + "; " if "lost" in P else "") + f"зникли бліді частини (x, y, площа): {gone[:4]}"
        near_src = cv2.dilate((s > 0.06).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
        far = m & ~near_src
        allow = 0.0
        for b in bridges or []:
            allow += (b[2] + 2 * r) * 2 * r
        extra = float(far.sum()) - allow
        if extra > 0.04 * m.sum():
            P["extra"] = f"домальовано {extra / m.sum() * 100:.1f} % площі поза чорнилом оригіналу"
    return P

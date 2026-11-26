"""Контроль якості гліфів: автоматичний карантин варіантів, які легко сплутати з іншим символом.

Для кожного варіанта v символу k:
  d_own   — медіанна відстань до інших варіантів того самого символу;
  d_other — мінімальна відстань до варіантів інших символів (крім законних двійників 0/о/O, x/х …).
Якщо d_other < margin · d_own — варіант іде в карантин (glyphs/quarantine.txt).
Також у карантин — варіанти з майже порожньою альфою (кома, крапка, яких «немає»).

Відстань: 1 − кореляція нормованих зображень 28×28 (форма) + штраф за різницю пропорцій і висоти над лінією.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
from PIL import Image

# законні двійники — їх між собою не порівнюємо
TWINS = [set("0oоOО"), set("1l|I"), set("xхXХ"), set("aа"), set("eе"), set("pр"), set("cсCС"), set("yу"),
         set("3зЗ"), set("kк"), set("BВ"), set("HН"), set("MМ"), set("PР"), set("TТ"), set("AА"), set("EЕ"),
         set("Φф"), set("−–-"), set("·."), set("'’,"), set("nп"), set("uи"), set("ΩΩ"), set("ρр"), set("πп")]
KINDS = ("digit", "lat_lower", "lat_upper", "greek", "symbol", "cyr_lower", "cyr_upper")
# перевіряємо те, що змінює ЗМІСТ розв'язку: цифри, знаки, грецькі в формулах
CRITICAL = set("0123456789=+−<>,.·φσδπ")
# з чим порівнюємо (крім самих CRITICAL) — літери, з якими їх реально плутають
SUSPECTS = set("zsogquбlіI")


def _twins(a: str, b: str) -> bool:
    return any(a in t and b in t for t in TWINS)


def _feature(alpha: np.ndarray, baseline: float, step: float):
    m = alpha > 0.3
    ys, xs = np.nonzero(m)
    if len(xs) < 5:
        return None
    crop = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.float32)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    f = cv2.GaussianBlur(cv2.resize(sq, (28, 28), interpolation=cv2.INTER_AREA), (0, 0), 1.0).ravel()
    f = (f - f.mean()) / (f.std() + 1e-6)
    top = (baseline - ys.min()) / step
    bot = (baseline - ys.max()) / step
    return f, np.log(w / max(h, 1)), top, bot, float(alpha.sum())


def _dist(A, B):
    fa, ra, ta, ba, _ = A
    fb, rb, tb, bb, _ = B
    corr = float(fa @ fb) / len(fa)
    return (1 - corr) + 0.35 * abs(ra - rb) + 0.6 * (abs(ta - tb) + abs(ba - bb))


def quarantine(glyph_dir: str, margin: float = 0.9, verbose: bool = True) -> list[str]:
    with open(os.path.join(glyph_dir, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)["glyphs"]
    feats = {}
    for key, lst in idx.items():
        if key.startswith("w:") or "@" in key:
            continue
        for m in lst:
            if m["kind"] not in KINDS:
                continue
            a = np.asarray(Image.open(os.path.join(glyph_dir, m["file"])).getchannel("A"), np.float32) / 255
            f = _feature(a, m["baseline"], m["step_px"])
            if f is not None:
                feats[(key, m["file"])] = f
    out, report = [], []
    by_key = {}
    for (k, f), v in feats.items():
        by_key.setdefault(k, []).append((f, v))
    centroid = {}
    for k, lst in by_key.items():
        centroid[k] = lst
    for k, lst in by_key.items():
        if k not in CRITICAL:
            continue
        inks = np.array([v[4] for _, v in lst])
        flagged = []
        for f, v in lst:
            # майже порожня альфа (кома/крапка «зникла»)
            if len(lst) >= 2 and v[4] < 0.35 * np.median(inks):
                flagged.append((0.0, f, f"{k} {f}: майже порожня альфа"))
                continue
            own = [_dist(v, w) for g, w in lst if g != f]
            if not own:
                continue
            d_own = float(np.median(own))
            best, best_k = 9e9, None
            for k2, lst2 in by_key.items():
                if k2 == k or _twins(k, k2) or not (k2 in CRITICAL or k2 in SUSPECTS):
                    continue
                for g, w in lst2:
                    d = _dist(v, w)
                    if d < best:
                        best, best_k = d, k2
            if best < margin * d_own:
                flagged.append((best / d_own, f, f"{k} {f}: схожий на «{best_k}» (до свого {d_own:.2f}, до «{best_k}» {best:.2f})"))
        # запобіжник: лишити щонайменше половину варіантів (найбільш «своїх»)
        flagged.sort()
        max_q = len(lst) - (len(lst) + 1) // 2
        for _, f, r in flagged[:max_q]:
            out.append(f[:-4])
            report.append(r)
    with open(os.path.join(glyph_dir, "quarantine.txt"), "w", encoding="utf-8") as fh:
        fh.write("# Автоматичний карантин (python -m hwgen extract / quality): варіанти, схожі на інший символ.\n"
                 "# Щоб повернути варіант — додайте його ім'я в glyphs/keep.txt.\n")
        for f, r in zip(out, report):
            fh.write(f"{f}   # {r}\n")
    if verbose:
        print(f"  карантин: {len(out)} варіантів")
        for r in report:
            print("   ", r)
    return out

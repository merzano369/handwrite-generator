"""③ Точки входу й виходу малих українських літер — автоматично, за чорнилом гліфа.

У кожного гліфа рівно дві точки (або жодної, якщо з'єднання неможливе):
  exit  — вихід: кінець хвостика праворуч (bottom — знизу; top — зверху, як у о, в, б, ю);
  entry — вхід: tail — кінець хвостика ліворуч знизу; top — точка вгорі, з якої починається літера
          (а, о, д, с, є: лінія веде вгору до неї).
Тип задається таблицею config/joins.yaml (letters), auto — за чорнилом.

Для кожної точки також: напрямок хвостика (куди він дивиться, назовні від літери), товщина штриха
і щільність чорнила біля кінця — щоб лінія з'єднання продовжувала хвостик без зламу й плями.

Вісь штриха шукається на низькому порозі (бліді ділянки ручки теж штрих) з короткими гілками
обрізаними — інакше бліді місця дають хибні «кінці». Сирі гліфи не змінюються:
результат — glyphs/derived/<source>/anchors.json. Ручні правки — glyphs/overrides.yaml (entry/exit).
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

DEFAULTS = {
    "axis_threshold": 0.12,     # з якої альфи піксель — штрих (для осі)
    "spur_len": 0.05,           # гілки осі, коротші за це (кроки), — шум, обрізаються
    "trace_len": 0.10,          # довжина ділянки хвостика для напрямку/товщини (кроки)
    "bottom_max": 0.28,         # вихід/вхід «знизу» — не вище цього (кроки над базовою лінією)
    "below_min": -0.12,         # і не нижче (нижче — підрядковий хвіст, не з'єднується праворуч)
    "top_max": 0.95,            # верхня точка — не вище
    "right_part": 0.5,          # вихід шукається в правій частині ширини, вхід — у лівій
    "top_left": 0.8,
    "top_exit_max": 0.75,       # верхній вихід — не вище (вище — верх петлі «в», лінія давала б «горб»)
    "top_exit_height": 0.45,    # замкнена форма без кінця штриха: верхній вихід — праворуч на цій висоті           # верхній вхід: наскільки перевага лівішої точки над вищою (на крок ширини)
}

_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


_RING = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]   # по колу


def _neighbours(sk: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.uint8)
    return cv2.filter2D(sk.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT) - sk.astype(np.uint8)


def _crossings(sk: np.ndarray) -> np.ndarray:
    """Кількість окремих груп сусідів навколо пікселя (1 — кінець, 2 — лінія, ≥3 — розгалуження).
    Стійко до «сходинок» осі: два діагонально суміжні сусіди — одна група."""
    p = np.pad(sk.astype(np.uint8), 1)
    H, W = sk.shape
    ring = [p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in _RING]
    trans = sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
    return np.where(sk, trans, 0)


def _trace(sk: np.ndarray, start, maxlen: int):
    """Шлях по осі від кінця start, доки не розгалуження або maxlen пікселів."""
    cr = _crossings(sk)
    path = [start]
    seen = {start}
    cur = start
    H, W = sk.shape
    for _ in range(maxlen):
        nxt = [(cur[0] + dy, cur[1] + dx) for dy, dx in _N8
               if 0 <= cur[0] + dy < H and 0 <= cur[1] + dx < W and sk[cur[0] + dy, cur[1] + dx]
               and (cur[0] + dy, cur[1] + dx) not in seen]
        if not nxt:
            break
        # сходинка: з кількох сусідніх беремо 4-сусіда (ближчого), решту позначаємо пройденими
        nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
        seen.update(nxt)
        cur = nxt[0]
        path.append(cur)
        if cr[cur] >= 3:
            break
    return path


def axis(a: np.ndarray, thr: float, spur_px: int) -> np.ndarray:
    m = (a > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 15:
            m[lab == k] = 0
    m = cv2.copyMakeBorder(m, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)   # вісь не впирається в край
    sk = (cv2.ximgproc.thinning(m * 255) > 0)[2:-2, 2:-2].copy()
    for _ in range(4):                                   # обрізати короткі гілки до розгалуження (шум)
        cr = _crossings(sk)
        changed = False
        for e in zip(*np.nonzero(cr == 1)):
            path = _trace(sk, e, spur_px + 1)
            if len(path) <= spur_px and _crossings(sk)[path[-1]] >= 3:
                for q in path[:-1]:
                    sk[q] = False
                changed = True
        if not changed:
            break
    return sk


def endpoints(sk: np.ndarray):
    return [tuple(int(v) for v in p) for p in zip(*np.nonzero(_crossings(sk) == 1))]


def _describe(a, sk, pt, step, trace_px, kind, outward=None):
    """Точка з напрямком хвостика (назовні), товщиною й щільністю біля кінця."""
    y, x = pt
    path = _trace(sk, pt, trace_px) if sk[pt] else [pt]
    if outward is None and len(path) >= 3:
        far = np.array(path[-1], float)
        d = np.array([x - far[1], y - far[0]])           # (dx, dy) у px, y вниз
        n = np.linalg.norm(d)
        outward = (d / n).tolist() if n > 0 else None
    m = (a > 0.3).astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ws = [2 * dt[p] for p in path if dt[p] > 0]
    near = path[:max(2, len(path) // 2)]
    dens = [float(a[max(0, p[0] - 1):p[0] + 2, max(0, p[1] - 1):p[1] + 2].max()) for p in near]
    return {"x": float(x), "y": float(y), "kind": kind, "dir": outward,
            "width": float(np.median(ws)) if ws else 0.05 * step, "density": float(np.median(dens)) if dens else 0.5}


def body_mask(a: np.ndarray, thr: float) -> np.ndarray:
    """Тіло літери: частини чорнила не менші за 25 % найбільшої (без крапок «і», «ї», дужечки «й»)."""
    m = cv2.morphologyEx((a > thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.25 * big]
    return np.isin(lab, keep)


def find_anchors(a: np.ndarray, baseline: float, step: float, entry_mode: str, exit_mode: str, cfg: dict):
    """→ (entry | None, exit | None, причина). Координати — px кропу гліфа.

    exit_mode: auto|bottom — вихід знизу; top — зверху (о, в, б, ю); none — без виходу.
    entry_mode: auto — хвостиком знизу, якщо він є, інакше зверху; tail; top.
    Якщо кінця штриха немає (замкнена форма — «о», «ь»), береться крайня точка осі в потрібній смузі,
    а напрямок підходу лінії задає модуль з'єднань (dir = None)."""
    sk = axis(a, cfg["axis_threshold"], max(2, int(cfg["spur_len"] * step)))
    sk &= body_mask(a, cfg["axis_threshold"])
    if not sk.any():
        return None, None, "немає штриха"
    H, W = a.shape
    up = lambda p: (baseline - p[0]) / step               # висота над базовою лінією, кроки
    eps = endpoints(sk)
    ys, xs = np.nonzero(sk)
    hs = (baseline - ys) / step
    tr = max(3, int(cfg["trace_len"] * step))
    bmax, bmin, tmax, rp = cfg["bottom_max"], cfg["below_min"], cfg["top_max"], cfg["right_part"]
    top_left = cfg["top_left"]

    def extreme(sel, score):
        if not sel.any():
            return None
        k = int(np.argmax(np.where(sel, score, -1e9)))
        return int(ys[k]), int(xs[k])

    # ---------- вихід
    ex = None
    if exit_mode != "none":
        kind = "top" if exit_mode == "top" else "bottom"
        lo, hi = (bmax, cfg["top_exit_max"]) if kind == "top" else (bmin, bmax)
        right = [p for p in eps if p[1] > rp * W and lo < up(p) <= hi]
        if right:
            ex = _describe(a, sk, max(right, key=lambda q: q[1]), step, tr, kind)
        else:                                             # замкнена форма: крайня права точка осі в смузі
            sel = (xs > rp * W) & (hs > lo) & (hs <= (0.75 if kind == "top" else hi))
            score = xs / step - (1.5 * np.abs(hs - cfg["top_exit_height"]) if kind == "top" else 0.3 * np.abs(hs))
            p = extreme(sel, score)
            if p:
                ex = _describe(a, sk, p, step, tr, kind)
                ex["dir"] = None

    # ---------- вхід
    en = None
    tails = [p for p in eps if p[1] < (1 - rp) * W and bmin <= up(p) <= bmax + 0.02]
    mode = entry_mode if entry_mode != "auto" else ("tail" if tails else "top")
    if mode == "tail":
        if tails:
            en = _describe(a, sk, min(tails, key=lambda q: q[1]), step, tr, "tail")
        else:                                             # хвостика немає: найлівіша нижня точка осі
            p = extreme((xs < (1 - rp) * W) & (hs >= bmin) & (hs <= bmax), -xs / step)
            if p:
                en = _describe(a, sk, p, step, tr, "tail")
                en["dir"] = None
    elif mode == "top":
        # верхівка дуги/овалу (а, о, д, с, є, р): лінія підходить зліва знизу й лягає на верх літери,
        # не перетинаючи її (кінець штриха праворуч угорі у с/є для входу не годиться — лінія йшла б крізь літеру)
        p = extreme((xs > 0.15 * W) & (xs < 0.85 * W) & (hs <= 0.75), hs - top_left * xs / step)
        if p:
            en = _describe(a, sk, p, step, tr, "top")
        if en:
            en["dir"] = None                              # напрямок підходу задає joins.top_entry_angle
    # другий вхід для пар після ВЕРХНЬОГО виходу (в|и, о|н): верх першого штриха ліворуч —
    # туди лінія йде майже горизонтально, а не спускається до хвостика внизу
    en_top = None
    if en is not None and en["kind"] == "tail" and hs.max() <= 0.75:   # лише літери висоти «и» (не б, в)
        p = extreme((xs < 0.45 * W) & (hs > 0.3) & (hs <= tmax), hs - 0.5 * xs / step)
        if p:
            en_top = _describe(a, sk, p, step, tr, "top")
            en_top["dir"] = None
    find_anchors.entry_top = en_top
    why = "ok" if (en and ex) else ("немає виходу" if en else ("немає входу" if ex else "немає точок"))
    return en, ex, why


def _signature(lib, letters: dict, cfg: dict) -> dict:
    rules = {k: {f: v[f] for f in ("entry", "exit") if f in v} for k, v in sorted(letters.items()) if v}
    ids = sorted(r.id for k, recs in lib.recs.items() if len(k) == 1 and k in CYR_LOWER for r in recs)
    return {"params": cfg, "rules": {k: v for k, v in rules.items() if v}, "ids": ids, "version": 2}


def _path(lib) -> str:
    first = next(iter(lib.disk.values()))
    return os.path.join(os.path.dirname(first.file), "anchors.json")


def ensure(lib, letters: dict, cfg: dict | None = None) -> dict:
    """anchors.json, перерахований, якщо змінилися таблиця літер (entry/exit), параметри чи набір гліфів."""
    cfg = cfg or DEFAULTS
    path = _path(lib)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("signature") == _signature(lib, letters, cfg):
            return data
    return build(lib, letters, cfg)


def build(lib, letters: dict, cfg: dict | None = None) -> dict:
    """Точки для всіх варіантів малих українських літер → dict (і файл anchors.json поруч з альфами)."""
    cfg = cfg or DEFAULTS
    out = {"signature": _signature(lib, letters, cfg), "glyphs": {}}
    for key, recs in lib.recs.items():
        if not (len(key) == 1 and key in CYR_LOWER):
            continue
        rule = letters.get(key, {})
        for r in recs:
            # точки — у координатах гліфа з диска (ручна рамка, cutout.py, зсуває їх сама): зображення з диска,
            # базова лінія гліфа з правками — переведена в ті самі координати
            d = lib.disk.get(r.id, r)
            dy = lib.offset(r.id)[1] if r.id in lib.disk else 0.0
            en, ex, why = find_anchors(lib.alpha(d), r.baseline_px - dy, r.step_px,
                                       rule.get("entry", "auto"), rule.get("exit", "auto"), cfg)
            out["glyphs"][r.id] = {"key": key, "entry": en, "exit": ex, "entry_top": find_anchors.entry_top,
                                   "why": why}
    path = _path(lib)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    return out


CYR_LOWER = set("абвгґдеєжзиіїйклмнопрстуфхцчшщьюя")

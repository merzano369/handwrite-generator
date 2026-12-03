"""④ Таблиця проміжків з вимірів ваших фото (out/stage4/measure/gaps.json).

  python -m hw spacing fit     → out/stage4/spacing_fit.yaml (звіт + запропонована таблиця)

Для кожної пари «клас лівого | клас правого» — медіана виміряних проміжків між чорнилом. Пари з малою
кількістю вимірів підтягуються до загальнішого значення (рядок «клас|*», стовпчик «*|клас», загальне),
щоб випадкові помилки розпізнавання не давали дивних чисел (n_prior — «вага» загального значення).
Розпізнані з сумнівом (SYMBOL?) і шматки (злиті слова, дроби) у таблицю класів не йдуть; проміжки між
словами беруться окремо — з рядків тексту (шматок|шматок).
"""
from __future__ import annotations

import collections
import json
import os

import numpy as np
import yaml

from .classes import ALL
from .recognize import CHUNK

DEFAULTS = {
    "n_prior": 12,          # вага загальнішого значення для пар з малою кількістю вимірів
    "min_n": 6,             # пари з меншою кількістю вимірів — лише загальне значення (у таблицю не пишуться)
    "min_gap": -0.05,       # від'ємні (злиті) проміжки — помилка сегментації, відкидаються
    "word_split": 0.22,     # проміжок біля прописного слова більший за це — між словами, менший — усередині слова
    "word_max": 1.0,        # більші — кінець фрагмента, не пробіл
    "round": 3,
    "skip": ["SYMBOL?", "PUNCT|PUNCT"],   # не враховувати (шум: цятки розпізнаються як коми)
}


def _med(v):
    return float(np.median(v)) if len(v) else float("nan")


def fit(gaps_path: str, cfg: dict | None = None, box_classes=("DECIMAL", "PUNCT")) -> dict:
    """box_classes — для пар з цими класами береться проміжок між рамками чорнила (як і в генераторі: spacing.ink.box_classes)."""
    cfg = cfg or DEFAULTS
    with open(gaps_path, encoding="utf-8") as fh:
        gaps = json.load(fh)["gaps"]
    skip = set(cfg["skip"])
    pairs = collections.defaultdict(list)
    words = []
    for g in gaps:
        v = g["ink_box"] if (g["lc"] in box_classes or g["rc"] in box_classes) else g["ink"]
        if v < cfg["min_gap"]:
            continue
        l, r = g["lc"], g["rc"]
        if CHUNK in (l, r) and v < cfg["word_max"]:      # біля прописного слова: усередині слова або між словами
            words.append(v)
            continue
        if l in skip or r in skip or f"{l}|{r}" in skip or CHUNK in (l, r):
            continue
        pairs[(l, r)].append(v)
    allv = [v for vs in pairs.values() for v in vs]
    base = _med(allv)
    left = collections.defaultdict(list)
    right = collections.defaultdict(list)
    for (l, r), vs in pairs.items():
        left[l] += vs
        right[r] += vs
    k = cfg["n_prior"]

    def shrink(vs, prior):
        n = len(vs)
        return (n * _med(vs) + k * prior) / (n + k) if n else prior

    rnd = lambda x: round(float(x), cfg["round"])
    row = {c: rnd(shrink(left[c], base)) for c in ALL if len(left[c]) >= cfg["min_n"]}
    col = {c: rnd(shrink(right[c], base)) for c in ALL if len(right[c]) >= cfg["min_n"]}
    table, report = {}, {}
    for (l, r), vs in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
        report[f"{l}|{r}"] = {"n": len(vs), "median": rnd(_med(vs)),
                              "q25": rnd(np.percentile(vs, 25)), "q75": rnd(np.percentile(vs, 75))}
        if len(vs) >= cfg["min_n"]:
            prior = 0.5 * (row.get(l, base) + col.get(r, base))
            table[f"{l}|{r}"] = rnd(shrink(vs, prior))
    w = np.array(words)
    inner, between = w[w <= cfg["word_split"]], w[w > cfg["word_split"]]
    return {
        "measured_gaps": len(allv),
        "default": rnd(base),
        "left": row, "right": col, "pairs": table,
        "word": rnd(_med(between)) if len(between) else None,
        "word_n": int(len(between)),
        "unjoined_in_word": rnd(_med(inner)) if len(inner) else None,
        "report": report,
    }


def write(result: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Виміряно на ваших фото (python -m hw spacing fit). Одиниці — кроки лінії, проміжок між чорнилом.\n")
        yaml.safe_dump(result, fh, allow_unicode=True, sort_keys=False, width=120)
    return path


def table_from_fit(result: dict, old: dict | None = None) -> dict:
    """Таблиця spacing.table з вимірів: «КЛАС|*» (після класу), «*|КЛАС» (перед класом), точні пари.
    Правила старої таблиці, яких виміри не дали (напр. оцінки для рідкісних класів), лишаються."""
    table = dict(old or {})
    table.update({f"{c}|*": v for c, v in result["left"].items()})
    table.update({f"*|{c}": v for c, v in result["right"].items()})
    table.update(result["pairs"])
    return table


def apply(fit_path: str, config_dir: str | None = None) -> dict:
    """Записати виміряне (spacing fit) у config/spacing.yaml: default, word, table. Коментарі решти файлу
    лишаються; стара версія — у config/backups/. → записані значення."""
    from ..core import config as C
    from .spacer import DEFAULTS as SD
    with open(fit_path, encoding="utf-8") as fh:
        res = yaml.safe_load(fh)
    d = config_dir or C.CONFIG_DIR
    cur = C.load("spacing", SD, d)
    vals = {"default": res["default"], "table": table_from_fit(res, cur["table"])}
    if res.get("word") is not None:
        vals["word"] = res["word"]
    C.update_section("spacing", "", vals, d, os.path.join(d, "backups"))
    return vals


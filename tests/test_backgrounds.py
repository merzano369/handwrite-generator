"""Тести 6.4: багато фонів — аналізатор фото (hw/background/analyzer.py) і вибір фону сторінки (pages.py)."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from hw.background.analyzer import BackgroundAnalyzer, analyze, load_upright, paper_mask
from hw.background.geom import FlatGeom, PageGeom
from hw.background.pages import BackgroundSet, as_background_set
from hw.core.config import ROOT
from hw.layout import simple as LS
from hw.pipeline import Setup

BG = os.path.join(ROOT, "inputs", "backgrounds")
LEFT = ["IMG_0671", "IMG_0674", "IMG_0676", "IMG_0678", "IMG_0680", "IMG_0681", "IMG_0683", "IMG_0686", "page_odd"]
RIGHT = ["IMG_0672", "IMG_0673", "IMG_0675", "IMG_0677", "IMG_0679", "IMG_0682", "IMG_0684", "IMG_0685", "page_even"]


def name(g) -> str:
    return os.path.splitext(os.path.basename(g.image_path))[0]


# ------------------------------------------------------------ маска паперу ----
def _old_paper_mask(rgb):
    """Маска паперу як у hwgen (без clip і без «зашивання» ліній) — контроль: на фото 0673 вона розпадалась."""
    import cv2
    small = cv2.resize(rgb, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    score = hsv[..., 2].astype(np.float32) - 0.6 * hsv[..., 1].astype(np.float32)
    thr, _ = cv2.threshold(score.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx((score > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    return (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).mean()


@pytest.mark.parametrize("bg", ["IMG_0671", "IMG_0673"])
def test_paper_mask_whole_sheet(bg):
    """Маска паперу — весь аркуш (≥ 85 % кадру на цих фото). Контроль: старий спосіб брав лише смугу між
    лініями розлиновки (0673 — ~11 % кадру, 0671 — без нижньої третини)."""
    rgb = load_upright(os.path.join(BG, f"{bg}.JPG"))
    assert paper_mask(rgb).mean() > 0.85
    assert _old_paper_mask(rgb) < 0.75


# ------------------------------------------------------------ аналізатор ----
@pytest.fixture(scope="module")
def reanalyzed(tmp_path_factory):
    """page_odd.JPG, проаналізоване заново у тимчасовому каталозі (готовий page_odd.json не чіпаємо)."""
    d = tmp_path_factory.mktemp("bg")
    src = os.path.join(BG, "page_odd.JPG")
    dst = os.path.join(d, "page_odd.JPG")
    shutil.copy(src, dst)
    info = analyze(dst, None)
    return d, info


def test_analyzer_reproduces_existing_geometry(reanalyzed):
    """Перенесений аналізатор на старому фоні дає ті самі лінії, що й наявний page_odd.json (±3 px)."""
    _, info = reanalyzed
    with open(os.path.join(BG, "page_odd.json"), encoding="utf-8") as fh:
        ref = json.load(fh)
    assert info["spiral_side"] == ref["spiral_side"] == "left"
    assert len(info["lines"]) == len(ref["lines"])
    dy = [abs(a["y_mid"] - b["y_mid"]) for a, b in zip(info["lines"], ref["lines"])]
    assert max(dy) < 3.0
    assert abs(info["period_px"] - ref["period_px"]) < 1.0


def test_analyzer_writes_json_and_zone(reanalyzed):
    d, info = reanalyzed
    assert os.path.exists(os.path.join(d, "page_odd.json"))
    g = PageGeom(os.path.join(d, "page_odd.json"))
    z = g.zone()
    assert z is not None and z.shape == (g.H, g.W)
    for h in info["holes"]:                                # на дірках писати не можна
        assert not z[int(h["y"]), int(h["x"])]
    xm = np.polyval(info["margin"], 0)                     # ліворуч від поля — не зона письма
    assert not z[g.H // 2, int(xm - 0.3 * info["period_px"])]
    assert z[g.H // 2, g.W // 2]


def test_analyzer_skips_done(tmp_path, capsys):
    """Фото з готовим .json не перераховується без force; is_photo не бере маски."""
    shutil.copy(os.path.join(BG, "page_odd.JPG"), tmp_path / "a.JPG")
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "a_zone.png").write_bytes(b"")
    an = BackgroundAnalyzer({"dir": str(tmp_path), "debug_dir": ""})
    assert [os.path.basename(p) for p in an.photos()] == ["a.JPG"]
    assert an.run() == []
    assert "пропущено" in capsys.readouterr().out


@pytest.mark.parametrize("bg", LEFT + RIGHT)
def test_real_backgrounds_analyzed(bg):
    """Кожен фон каталогу: бік пружини як на фото, 27 ліній, 3 дірки (на розвороті — і більше: зайве коло біля
    пружини лише зменшує зону), маска розміру фото."""
    g = PageGeom(os.path.join(BG, f"{bg}.json"))
    assert g.info["spiral_side"] == ("left" if bg in LEFT else "right")
    assert g.n == 27
    assert len(g.info["holes"]) >= 3
    assert g.zone().shape == (g.H, g.W)
    assert all(g.segments(i) for i in range(g.n))           # на кожній лінії є де писати


# ------------------------------------------------------------ вибір фону ----
class Fake:
    def __init__(self, n):
        self.n = n


def test_pages_alternate_and_go_in_order():
    L, R = [Fake(f"L{i}") for i in range(3)], [Fake(f"R{i}") for i in range(2)]
    bs = BackgroundSet(L, R)
    got = [bs.for_page(n).n for n in range(1, 11)]
    assert got == ["L0", "R0", "L1", "R1", "L2", "R0", "L0", "R1", "L1", "R0"]


def test_start_shifts_both_stacks():
    bs = BackgroundSet([Fake("L0"), Fake("L1")], [Fake("R0"), Fake("R1"), Fake("R2")], start=1)
    assert [bs.for_page(n).n for n in range(1, 5)] == ["L1", "R1", "L0", "R2"]


def test_needs_both_sides():
    with pytest.raises(ValueError):
        BackgroundSet([Fake("L")], [])


def test_pair_dict_still_works():
    g1, g2 = Fake("o"), Fake("e")
    bs = as_background_set({"odd": g1, "even": g2})
    assert [bs.for_page(n).n for n in (1, 2, 3, 4)] == ["o", "e", "o", "e"]
    with pytest.raises(TypeError):
        as_background_set({"x": g1})


def test_from_cfg_auto_order():
    """auto: усі фони каталогу; непарні — пружина ліворуч, парні — праворуч, за номером фото."""
    bs = BackgroundSet.from_cfg({"dir": BG})
    assert [name(g) for g in bs.stacks["left"]] == LEFT
    assert [name(g) for g in bs.stacks["right"]] == RIGHT
    assert [name(bs.for_page(n)) for n in range(1, 5)] == ["IMG_0671", "IMG_0672", "IMG_0674", "IMG_0673"]
    assert name(bs.for_page(19)) == "IMG_0671"              # 18 різних сторінок, далі по колу
    assert len({name(bs.for_page(n)) for n in range(1, 19)}) == 18


def test_from_cfg_explicit_list_skips_non_backgrounds(tmp_path):
    bs = BackgroundSet.from_cfg({"dir": BG, "files": ["page_even", "IMG_0686", "page_odd"]})
    assert [name(g) for g in bs.stacks["left"]] == ["IMG_0686", "page_odd"]
    (tmp_path / "x.json").write_text('{"a": 1}', encoding="utf-8")
    assert BackgroundSet.side_of(str(tmp_path / "x.json")) is None


def test_layout_uses_background_per_page():
    """Розкладка бере для кожної сторінки свій фон: сторінки 1–4 — чотири різні фото в порядку набору."""
    S = Setup(42)
    bs = S.geoms()
    L = LS.Layout(S.picker, S.spacer, S.cfg["layout"], bs, S.lib.bank_words())
    for _ in range(4):
        L.new_page()
    assert [p.geom for p in L.pages] == [bs.for_page(n) for n in range(1, 5)]
    assert len({id(p.geom) for p in L.pages}) == 4


def test_flat_pair_for_previews():
    g = FlatGeom(W=1000, H=500, step=100.0, top=110.0, n=3, x0=40, x1=960)
    bs = as_background_set({"odd": g, "even": g})
    assert bs.for_page(1) is g and bs.for_page(2) is g

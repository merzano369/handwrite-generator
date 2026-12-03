"""⑥ RoofBuilder — дах кореня ланцюжком шматків ваших ліній.

  1. Напрямок даху — горизонталь (+ нахил tilt ± tilt_sd).
  2. Перший шматок починається на overlap ДО точки виходу знака «√» — заходить у перекладину й продовжує її
     (стику немає: лінія лягає поверх кінця перекладини), початок плавно наростає (start_fade).
  3. Якщо шматка не вистачає до кінця виразу (+ overhang), іде наступний шматок (інший варіант — VariantPicker
     без повторів підряд). Стик (joins):
       overlap — наступний шматок заходить на попередній на join_overlap; там один плавно гасне, інший наростає
                 (рівнопотужно: sin/cos — темність не провалюється), середня лінія наступного — на висоті
                 попереднього в середині перекриття (без уступу). Окремої лінії стику немає;
       bridge  — як було: проміжок join_gap закриває стик (JoinItem) — крива joins.joiner.bezier і штрих
                 JoinStroke, як лінія з'єднання літер ③.
  4. Останній шматок обрізається до потрібної довжини й плавно згасає (end_fade); якщо він коротший за
     min_piece, частина довжини береться з попереднього.
Шматки не розтягуються: масштаб — як у гліфів рядка (scale), довжина — лише обрізкою.
Текстура шматків (texture: smooth, noise — glyph_render.grain.Texture): скан ваших ліній щільний і темний, його
зерно помітніше, ніж у знака «√», — частка згладжування зерна + нове дрібне зерно.
Немає жодної лінії з точками в бібліотеці — проста лінія рукою (StrokeItem, fallback_width).
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.config import ConfigError
from ...glyph_render.grain import Texture
from ...joins.joiner import bezier
from ..box import Box, JoinItem, SegmentItem, StrokeItem
from .anchors import RoofAnchors
from .piece import LinePiece

ROOF_DEFAULTS = {
    "piece": "|@2",              # гліф-лінія, з якої складається дах (ваші дворядкові «|»)
    "piece_trim": 0.03,          # авто-точки шматка: всередину від кінців штриха (частка довжини)
    "overlap": 0.04,             # дах заходить у перекладину знака на стільки до її точки виходу (кроки)
    "start_fade": 0.05,          # плавне наростання першого шматка (кроки) — злиття з перекладиною
    "end_fade": 0.12,            # плавне згасання в кінці даху (кроки)
    "joins": "overlap",          # стик шматків: overlap — внахлест із плавним переходом; bridge — проміжок + лінія стику
    "join_overlap": 0.1,         # overlap: на скільки наступний шматок заходить на попередній (кроки)
    "texture": {                 # текстура шматків (glyph_render.grain.Texture)
        "smooth": 0.5,           #   частка згладжування зерна скану (0 — як є, 1 — повністю; null — як є)
        "noise": 1.0,            #   множник нового дрібного зерна (діє, коли smooth > 0)
    },
    "join_gap": 0.02,            # bridge: проміжок між шматками, який закриває стик (кроки)
    "join_fade": 0.02,           # плавні кінці шматків біля стику (кроки)
    "join_tension": 0.35,        # плавність кривої стику
    "min_piece": 0.25,           # останній шматок не коротший (кроки)
    "overhang": 0.07,            # дах за чорнилом виразу (кроки)
    "overhang_jitter": 0.05,     # + випадково до цього
    "tilt": 0.0,                 # нахил даху (крок/крок, + — вгору праворуч)
    "tilt_sd": 0.01,             # випадкова зміна нахилу
    "density": 1.0,              # множник чорнила шматків (1 — як написано)
    "fallback_width": 0.04,      # товщина простої лінії, якщо ліній з точками немає (кроки)
}


class RoofBuilder:
    section = "sqrt_roof"

    def __init__(self, cfg: dict, anchors: RoofAnchors):
        self.cfg = cfg
        self.anchors = anchors
        if cfg["joins"] not in ("overlap", "bridge"):
            raise ConfigError(f"typeset.sqrt_roof.joins={cfg['joins']!r} (є: overlap, bridge)")
        if cfg["joins"] == "overlap" and not 0.0 < cfg["join_overlap"] < cfg["min_piece"]:
            raise ConfigError("typeset.sqrt_roof.join_overlap — більше 0 і менше min_piece")
        self.texture = Texture.from_cfg(cfg["texture"], "typeset.sqrt_roof.texture")
        self.overlap = cfg["joins"] == "overlap"

    # ------------------------------------------------------------- шматки ----
    def next_piece(self, ts) -> LinePiece | None:
        """Наступний варіант лінії (через picker: без повторів підряд; у редакторі — вибрані варіанти)."""
        rec = ts.pick(self.cfg["piece"], quiet=True)
        if rec is None:
            return None
        if rec.entry is None or rec.exit is None:         # бібліотека без провайдера точок — авто-точки тут
            got = self.anchors.anchors(ts.lib, rec) or {}
            rec = replace(rec, entry=rec.entry or got.get("entry"), exit=rec.exit or got.get("exit"))
        return LinePiece.from_rec(rec)

    def plan(self, total: float, scale: float, ts) -> list[tuple[LinePiece, float, float]]:
        """[(шматок, початок уздовж даху, довжина видимої частини)] у кроках; [] — ліній немає."""
        c, s = self.cfg, scale
        out: list[list] = []
        pos = 0.0
        for _ in range(64):
            if pos >= total - 1e-6:
                break
            pc = self.next_piece(ts)
            if pc is None:
                return []
            step_in = -c["join_overlap"] * s if self.overlap else c["join_gap"] * s
            start = pos + (step_in if out else 0.0)
            take = min(pc.length(s), total - start)
            if take <= 1e-6:
                break
            out.append([pc, start, take])
            pos = start + take
        if len(out) > 1:                                   # останній не коротший за min_piece
            need = c["min_piece"] * s - out[-1][2]
            prev, last = out[-2], out[-1]
            give = min(need, prev[2] - c["min_piece"] * s, last[0].length(s) - last[2])
            if give > 0:
                prev[2] -= give
                last[1] -= give
                last[2] += give
        return [tuple(x) for x in out]

    # ------------------------------------------------------------ побудова ----
    def build(self, start: tuple, body_right: float, scale: float, ts) -> Box:
        """start — точка виходу знака (кроки боксу, y вгору); body_right — правий край чорнила виразу."""
        c, s = self.cfg, scale
        phi = math.atan(c["tilt"] + ts.rng.gauss(0.0, c["tilt_sd"]))
        d = np.array([math.cos(phi), math.sin(phi)])
        nb = np.array([math.sin(phi), -math.cos(phi)])     # «униз» осі гліфа (v > 0) у координатах боксу
        p0 = np.asarray(start, float) - c["overlap"] * s * d
        x_end = body_right + (c["overhang"] + ts.rng.uniform(0.0, c["overhang_jitter"])) * s
        total = max((x_end - p0[0]) / d[0], c["min_piece"] * s)
        plan = self.plan(total, s, ts)
        if not plan:
            p1 = p0 + total * d
            return self._box([StrokeItem((tuple(p0), tuple(p1)), c["fallback_width"] * s, 0.9, "sqrt")])
        items: list = []
        segs: list[tuple[LinePiece, SegmentItem, np.ndarray]] = []
        jf = (c["join_overlap"] if self.overlap else c["join_fade"])        # згасання біля стику (кроки)
        jcurve = "power" if self.overlap else "smooth"
        prev_v = None                                       # overlap: висота середньої лінії попереднього шматка
        for i, (pc, pos, take) in enumerate(plan):
            k = pc.px_per_step(s)
            u1 = take * k
            fin = (c["start_fade"] if i == 0 else jf) * k
            fout = (c["end_fade"] if i == len(plan) - 1 else jf) * k
            curves = (jcurve, "smooth" if i == len(plan) - 1 else jcurve)   # початок першого — внахлест на перекладину
            alpha = ts.lib.alpha(pc.rec)
            o = p0 + pos * d
            if self.overlap and prev_v is not None:          # без уступу: середні лінії збігаються в середині стику
                v_here = float(pc.centerline(alpha, fin / 2, fin / 2, 2)[0][1]) / k
                o = o + (prev_v - v_here) * nb
            to_box = lambda uv, o=o, k=k: tuple((o + (uv[0] * d + uv[1] * nb) / k).tolist())
            pts = tuple(to_box(uv) for uv in pc.centerline(alpha, 0.0, u1))
            seg = SegmentItem(pc.rec, pc.entry, pc.axis, float(o[0]), float(o[1]), phi, s, 0.0, u1, fin, fout,
                              pts, (pc.w_in + pc.w_out) / 2 / k, c["density"], texture=self.texture, curves=curves)
            if self.overlap:                                 # висота середини наступного стику в осях даху
                vm = float(pc.centerline(alpha, u1 - fout / 2, u1 - fout / 2, 2)[0][1]) / k
                prev_v = float(np.dot(o - (p0 + pos * d), nb)) + vm
            # кінці стиків: там, де шматок починає згасати (стик перекриває згасання назустріч)
            ends = (to_box(pc.centerline(alpha, fin, fin, 2)[0]), to_box(pc.centerline(alpha, u1 - fout, u1 - fout, 2)[0]))
            segs.append((pc, seg, ends))
            items.append(seg)
        if self.overlap:
            return self._box(items)
        jf = c["join_fade"] * s
        for (pa, _, ea), (pb, _, eb) in zip(segs, segs[1:]):
            curve = bezier(ea[1], d, eb[0], d, c["join_tension"], n=10)
            items.append(JoinItem(tuple(map(tuple, curve.tolist())), pa.w_out / pa.px_per_step(s),
                                  pb.w_in / pb.px_per_step(s), pa.d_out, pb.d_in, jf, jf))
        return self._box(items)

    @staticmethod
    def _box(items: list) -> Box:
        P = np.array([p for it in items for p in it.pts])
        hw = max(it.width for it in items) / 2
        return Box(w=float(P[:, 0].max() + hw), h=float(P[:, 1].max() + hw), d=float(max(0.0, -(P[:, 1].min() - hw))),
                   items=items, kind="roof")

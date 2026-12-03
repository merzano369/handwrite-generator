"""⑦ Розмиття чорнила як у фото фону (config/blur.yaml).

Модуль окремий і замінний: render_page(..., blur=None) — як без нього (біт у біт).
  probes.py    — джерела вимірів (краї аркуша/дірок, лінії розлиновки й поля, край чорнила)
  fit.py       — підгонка профілів (сходинка, тонка лінія) пачкою
  field.py     — поле розмиття кадру (розфокус по зонах + спільне видовження/змаз)
  estimator.py — вимір фону; частина профілю фону «blur» (inputs/backgrounds/<фон>_profile.yaml)
  apply.py     — розмиття альфи чорнила на різницю «фон − власна м'якість чорнила»
  sheet.py     — прев'ю: карта розмиття, було/стало
"""
from __future__ import annotations

FIELD_DEFAULTS = {
    "grid": [3, 4],             # зон по x, по y (розфокус змінюється по кадру)
    "smooth": 0.02,             # схожість сусідніх зон
    "pull": 0.002,              # зона без вимірів → загальний рівень
    "huber": 2.0,               # викиди (у масштабах MAD)
    "iterations": 8,
    "min_var": 0.05,            # найменше σ² розфокусу, px²
    "aniso": {                  # видовження (змаз від руху камери) — обережно
        "enabled": True,
        "min_share": 0.08,      # частка ваги вимірів у кошику (кошики по 45°); складова — лише якщо обидва її
        "min_count": 8,         #   кошики мають досить ваги й вимірів
        "ridge": 0.01,          # стягування до нуля
        "max_px2": 1.0,         # межа m = (σ²вздовж − σ²упоперек)/2, px²
    },
}

DEFAULTS = {
    "enabled": False,
    "source": "measured",       # measured — з фото фону; manual — числа нижче
    "strength": 1.0,            # 0 — без розмиття, 1 — як на фото (множник доданої дисперсії)
    "manual": {"sigma": 1.4, "motion_px": 0.0, "motion_angle": 0.0},
    "levels": 6,                # рівнів розфокусу для плавної зміни по кадру
    "min_var": 0.02,            # менша додана дисперсія (px²) — не розмивати
    "measure": {
        "edges": {
            "enabled": True,
            "weight": 1.0,
            "min_gradient": 25.0,       # сила краю (рівні/px)
            "max_points": 40000,
            "seed": 7,
            "border_px": 12,
            "half_window": 9.0,         # профіль ±, px
            "step": 0.25,
            "min_contrast": 40.0,       # різниця рівнів по обидва боки
            "max_center_offset": 1.5,
            "max_rel_rms": 0.035,       # похибка підгонки / контраст
            "sigma_range": [0.3, 5.0],
            "paper_frac": 0.75,         # світла сторона ≥ це × рівень паперу (інакше — не папір: стіл)
            "line_band_px": 9,          # не міряти біля ліній розлиновки й поля
            "spiral_band": 0.9,         # не міряти біля спіралі (± кроків ліній)
        },
        "lines": {
            "enabled": True,
            "weight": 1.0,
            "margin": True,             # лінія поля (розмиття по горизонталі всередині сторінки)
            "margin_weight": 0.5,
            "margin_segments": 16,      # сегментів уздовж лінії поля
            "segments": 4,              # сегментів на лінію (зміна розфокусу вздовж)
            "column_step": 3.0,
            "end_pad": 20.0,
            "half_window": 8.0,
            "step": 0.25,
            "center_window": 6.0,
            "min_mass": 1.0,
            "min_columns": 20,
            "min_segments": 6,
            "width_grid": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0, 10.0],
            "width_refine": 0.1,        # крок уточнення ширини навколо найкращої з сітки, px (0 — без)
            "max_rel_rms": 0.12,
            "sigma_range": [0.3, 5.0],
            "max_spread": 0.6,          # (q75 − q25)/медіана σ; більше — лінії надруковані нечітко, не міряти
        },
        "field": FIELD_DEFAULTS,
    },
    "ink": {
        "sigma": None,                  # власна м'якість чорнила, px; None — калібрувати на сторінці
        "fallback_sigma": 0.85,         # якщо країв замало
        "min_samples": 200,
        "calib_sigmas": [0.0, 0.4, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5],   # відомі гауси для таблиці, px
        "calib_crop_px": 1200,          # шматок альфи з найбільшою кількістю чорнила
        "probe": {
            "core_alpha": 0.85,
            "outside_alpha": 0.05,
            "mid_band": 0.08,
            "min_gradient": 0.12,
            "max_points": 3000,
            "seed": 3,
            "half_window": 6.0,
            "step": 0.25,
            "max_rms": 0.04,
        },
    },
}


def profile_part(cfg: dict):
    """Частина профілю фону «blur» (None — вимір не потрібен: вимкнено або source: manual)."""
    if not cfg["enabled"] or cfg["source"] != "measured":
        return None
    from .estimator import BlurPart
    return BlurPart(cfg["measure"])


def make(cfg: dict, profiles=None):
    """InkBlur за конфігом (None — вимкнено). profiles — ProfileStore з частиною «blur» (для source: measured)."""
    if not cfg["enabled"]:
        return None
    from .apply import InkBlur
    from .estimator import ProfileFields
    if cfg["source"] == "measured":
        if profiles is None or "blur" not in profiles.parts:
            raise ValueError("blur.source=measured: потрібен профіль фону з частиною blur")
        return InkBlur(cfg, ProfileFields(profiles))
    return InkBlur(cfg)

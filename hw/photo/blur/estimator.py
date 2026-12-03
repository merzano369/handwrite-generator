"""Вимір поля розмиття фото фону (EdgeProbe + LineProbe → BlurField) і частина профілю фону «blur».

Зберігання — у профілі фону (hw/background/profile.py): inputs/backgrounds/<фон>_profile.yaml, ручні правки —
<фон>_manual.yaml (розділ blur).
"""
from __future__ import annotations

from ...background.profile import ProfilePart
from .field import BlurField, fit_field
from .probes import EdgeProbe, LineProbe, Samples

VERSION = 2          # змінювати, коли змінюється спосіб виміру (профіль перебудується)

MANUAL_KEYS = ("scale", "sigma", "motion_px", "motion_angle")


class BlurEstimator:
    def __init__(self, cfg: dict):
        """cfg — розділ blur.measure (edges, lines, field)."""
        self.cfg = cfg
        self.probes = []
        if cfg["edges"]["enabled"]:
            self.probes.append(("edges", EdgeProbe(cfg["edges"])))
        if cfg["lines"]["enabled"]:
            self.probes.append(("lines", LineProbe(cfg["lines"])))
        if not self.probes:
            raise ValueError("blur.measure: усі джерела вимірів вимкнено")

    def samples(self, geom) -> Samples:
        rgb = geom.image()
        out = Samples()
        for _, p in self.probes:
            out = out + p.samples(rgb, geom)
        return out

    def measure(self, geom) -> BlurField:
        s = self.samples(geom)
        f = fit_field(s, geom.W, geom.H, self.cfg["field"])
        for name, p in self.probes:
            if getattr(p, "report", None):
                f.report[name] = p.report
        return f


def apply_manual(f: BlurField, manual: dict) -> BlurField:
    """Ручні правки фону: sigma — замість виміряного однакове σ (px); scale — множник σ; motion_px/motion_angle —
    замість виміряного змазу (довжина px, напрямок °; розфокус лишається виміряним)."""
    unknown = set(manual) - set(MANUAL_KEYS)
    if unknown:
        raise ValueError(f"blur (ручні правки): невідомі ключі {sorted(unknown)} (є: {', '.join(MANUAL_KEYS)})")
    if manual.get("sigma") is not None:
        f = BlurField.constant(f.W, f.H, float(manual["sigma"]))
    if manual.get("motion_px") is not None:
        m = BlurField.constant(f.W, f.H, 0.0, float(manual["motion_px"]), float(manual.get("motion_angle") or 0.0))
        f = BlurField(f.W, f.H, f.d, m.a, m.b, dict(f.report))
    if manual.get("scale") is not None:
        k = float(manual["scale"]) ** 2
        f = BlurField(f.W, f.H, f.d * k, f.a * k, f.b * k, dict(f.report))
    return f


class BlurPart(ProfilePart):
    """Частина профілю фону: поле розмиття."""

    name = "blur"

    def __init__(self, measure_cfg: dict):
        self.estimator = BlurEstimator(measure_cfg)

    def signature_data(self) -> dict:
        return {"cfg": self.estimator.cfg, "version": VERSION}

    def build(self, geom) -> dict:
        return self.estimator.measure(geom).to_dict()

    def load(self, data: dict, manual: dict) -> BlurField:
        return apply_manual(BlurField.from_dict(data), manual)

    def manual_template(self) -> list[str]:
        return ["#  scale: 1.0          # множник розмиття (σ) цього фону: 0.8 — різкіше, 1.2 — м'якше",
                "#  sigma: 1.5          # замість виміряного — однакове σ по всьому кадру, px",
                "#  motion_px: 0.0      # замість виміряного змазу — довжина змазу, px",
                "#  motion_angle: 0.0   # напрямок змазу, градуси (0 — горизонталь, 90 — вертикаль)"]


class ProfileFields:
    """Поле розмиття фону з профілю (для InkBlur)."""

    def __init__(self, store, name: str = "blur"):
        self.store, self.name = store, name

    @property
    def estimator(self) -> BlurEstimator:
        return self.store.parts[self.name].estimator

    def field(self, geom) -> BlurField | None:
        return self.store.get(geom, self.name)

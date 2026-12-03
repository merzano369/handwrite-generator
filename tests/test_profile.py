"""Профіль фону (hw/background/profile.py): будується автоматично, перебудовується лише потрібне,
ручні правки — окремим файлом, який генератор не перезаписує."""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from hw.background.geom import FlatGeom
from hw.background.profile import ProfilePart, ProfileStore
from hw.photo.blur.estimator import BlurPart, apply_manual
from hw.photo.blur.field import BlurField


class Geom:
    def __init__(self, path):
        self.image_path = str(path)
        self.W, self.H = 100, 80


class Counting(ProfilePart):
    """Частина, що рахує, скільки разів її міряли."""

    def __init__(self, name, version=1):
        self.name, self.version, self.builds = name, version, 0

    def signature_data(self):
        return {"v": self.version}

    def build(self, geom):
        self.builds += 1
        return {"value": self.builds}

    def load(self, data, manual):
        return dict(data, **manual)

    def manual_template(self):
        return ["#  value: 0"]


@pytest.fixture
def geom(tmp_path):
    p = tmp_path / "bg.png"
    p.write_bytes(b"photo-1")
    return Geom(p)


def test_built_once_then_read(geom):
    a = Counting("a")
    assert ProfileStore([a]).get(geom, "a") == {"value": 1}
    a2 = Counting("a")
    assert ProfileStore([a2]).get(geom, "a") == {"value": 1}     # з файлу, без нового виміру
    assert a2.builds == 0
    data = yaml.safe_load(open(ProfileStore.profile_path(geom), encoding="utf-8"))
    assert set(data["parts"]) == {"a"}


def test_only_changed_part_rebuilt(geom):
    a, b = Counting("a"), Counting("b")
    st = ProfileStore([a, b])
    st.get(geom, "a"), st.get(geom, "b")
    a2, b2 = Counting("a"), Counting("b", version=2)              # змінились налаштування лише b
    st2 = ProfileStore([a2, b2])
    st2.get(geom, "a"), st2.get(geom, "b")
    assert a2.builds == 0 and b2.builds == 1


def test_new_photo_rebuilds_everything(geom):
    ProfileStore([Counting("a")]).get(geom, "a")
    open(geom.image_path, "wb").write(b"photo-2")
    a = Counting("a")
    ProfileStore([a]).get(geom, "a")
    assert a.builds == 1


def test_manual_template_and_overrides(geom):
    st = ProfileStore([Counting("a")])
    st.prepare(geom)
    mp = ProfileStore.manual_path(geom)
    assert "#  value: 0" in open(mp, encoding="utf-8").read()
    assert ProfileStore([Counting("a")]).get(geom, "a") == {"value": 1}   # шаблон закоментований — правок немає
    open(mp, "w", encoding="utf-8").write("a:\n  value: 42\n")
    ProfileStore([Counting("a")]).prepare(geom, force=True)               # перебудова не чіпає ручні правки
    assert open(mp, encoding="utf-8").read() == "a:\n  value: 42\n"
    assert ProfileStore([Counting("a")]).get(geom, "a") == {"value": 42}


def test_manual_unknown_section_rejected(geom):
    open(ProfileStore.manual_path(geom), "w", encoding="utf-8").write("bluur:\n  scale: 2\n")
    with pytest.raises(ValueError, match="bluur"):
        ProfileStore([Counting("a")]).get(geom, "a")


def test_no_photo_no_profile():
    assert ProfileStore([Counting("a")]).get(FlatGeom(100, 80, 20, 20, 2), "a") is None


def test_duplicate_part_names_rejected():
    with pytest.raises(ValueError):
        ProfileStore([Counting("a"), Counting("a")])


# --------------------------------------------------------- ручні правки розмиття ----
F = BlurField(300, 400, np.array([[2.0, 3.0]]), 0.4, 0.0)


def test_blur_manual_sigma():
    f = apply_manual(F, {"sigma": 1.5})
    assert np.allclose(f.d, 2.25) and f.a == 0 and f.b == 0


def test_blur_manual_scale():
    f = apply_manual(F, {"scale": 1.2})
    assert np.allclose(f.d, F.d * 1.44) and abs(f.a - 0.4 * 1.44) < 1e-9


def test_blur_manual_motion():
    f = apply_manual(F, {"motion_px": 6.0, "motion_angle": 90.0})
    assert np.allclose(f.d, F.d)                                  # розфокус лишається виміряним
    assert abs(f.angle_deg - 90.0) < 1e-6 and abs(f.m - 36 / 24) < 1e-9


def test_blur_manual_unknown_key():
    with pytest.raises(ValueError, match="sigmaa"):
        apply_manual(F, {"sigmaa": 1.0})


def test_blur_template_keys_are_known():
    """Ключі в шаблоні ручних правок розмиття — саме ті, що розуміє apply_manual."""
    lines = BlurPart.manual_template(None)
    keys = {ln.lstrip("# ").split(":")[0] for ln in lines}
    apply_manual(F, {k: 1.0 for k in keys})

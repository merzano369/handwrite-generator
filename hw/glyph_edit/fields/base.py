"""⑤ Група полів ручних правок: спільний інтерфейс.

Кожна група (точки з'єднань, відступи, метрики) — окремий клас: які поля, на якому рівні їх можна
задавати (символ — усі варіанти; варіант — один гліф), як очистити/перевірити значення, що показати
в інтерфейсі. GlyphEditor лише збирає групи — нова група не зачіпає інших.
"""
from __future__ import annotations

from ...core.config import ConfigError  # noqa: F401  (реекспорт для груп)


class FieldGroup:
    name: str = ""
    fields: tuple = ()
    variant_only: tuple = ()          # поля, які можна задавати лише для варіанта (не для всього символу)

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def clean(self, field: str, value, rec, target_is_key: bool):
        """Значення з інтерфейсу → значення для overrides.yaml (або ConfigError). rec — сирий гліф (для меж)."""
        raise NotImplementedError

    def describe(self, editor, gid: str, eff) -> dict:
        """Що показати в картці гліфа (eff — гліф з правками, може бути None, якщо виключений)."""
        return {}

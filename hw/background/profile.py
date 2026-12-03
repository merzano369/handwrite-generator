"""Профіль фону: усе, що модулі вимірюють на фото фону автоматично, — в одному файлі на фон.

  inputs/backgrounds/<фон>_profile.yaml   авто: будується сам при першому використанні фону (або
                                          `python -m hw backgrounds prepare`), перезаписується при зміні фото
                                          чи налаштувань виміру. Руками не правити.
  inputs/backgrounds/<фон>_manual.yaml    ручні правки цього фону: не перезаписується ніколи (створюється
                                          шаблоном із закоментованими ключами).

Профіль складається з частин (ProfilePart): кожен модуль приносить свою (blur — розмиття; далі — інші).
Частина знає свій підпис (налаштування + версія способу виміру): змінився підпис або фото — частина
перебудовується, інші лишаються. Ручні правки частина застосовує сама (load), невідомий ключ — помилка.
"""
from __future__ import annotations

import hashlib
import os

import yaml


class ProfilePart:
    """Частина профілю. Підклас задає name, signature_data(), build(geom) → dict, load(data, manual) → об'єкт,
    manual_template() → рядки YAML (закоментовані ключі з поясненнями)."""

    name = ""

    def signature_data(self) -> dict:
        raise NotImplementedError

    def build(self, geom) -> dict:
        raise NotImplementedError

    def load(self, data: dict, manual: dict):
        raise NotImplementedError

    def manual_template(self) -> list[str]:
        return []

    def signature(self) -> str:
        return hashlib.sha1(yaml.safe_dump(self.signature_data(), sort_keys=True).encode()).hexdigest()[:16]


class ProfileStore:
    def __init__(self, parts: list[ProfilePart], cache: bool = True):
        names = [p.name for p in parts]
        if len(set(names)) != len(names):
            raise ValueError(f"частини профілю з однаковими назвами: {names}")
        self.parts = {p.name: p for p in parts}
        self.cache = cache
        self._mem: dict[tuple[str, str], object] = {}

    # ---------------------------------------------------------------- шляхи ----
    @staticmethod
    def has_photo(geom) -> bool:
        p = getattr(geom, "image_path", None)
        return bool(p) and os.path.exists(p)

    @staticmethod
    def profile_path(geom) -> str:
        return os.path.splitext(geom.image_path)[0] + "_profile.yaml"

    @staticmethod
    def manual_path(geom) -> str:
        return os.path.splitext(geom.image_path)[0] + "_manual.yaml"

    @staticmethod
    def image_hash(geom) -> str:
        h = hashlib.sha1()
        with open(geom.image_path, "rb") as fh:
            h.update(fh.read())
        return h.hexdigest()[:20]

    # ---------------------------------------------------------- читання/запис ----
    def _read(self, geom) -> dict:
        p = self.profile_path(geom)
        if not (self.cache and os.path.exists(p)):
            return {}
        with open(p, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def _write(self, geom, data: dict) -> None:
        if not self.cache:
            return
        head = (f"# Профіль фону {os.path.basename(geom.image_path)} — будується автоматично, руками не правити.\n"
                f"# Ручні правки — у {os.path.basename(self.manual_path(geom))}.\n")
        tmp = self.profile_path(geom) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(head)
            yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False, default_flow_style=None, width=120)
        os.replace(tmp, self.profile_path(geom))

    def manual(self, geom) -> dict:
        """Ручні правки фону {частина: {ключ: значення}}; невідома частина — помилка."""
        p = self.manual_path(geom)
        if not os.path.exists(p):
            return {}
        with open(p, encoding="utf-8") as fh:
            m = yaml.safe_load(fh) or {}
        unknown = set(m) - set(self.parts)
        if unknown:
            raise ValueError(f"{p}: невідомі розділи {sorted(unknown)} (є: {sorted(self.parts)})")
        return {k: (v or {}) for k, v in m.items()}

    def write_manual_template(self, geom) -> str | None:
        """Створити шаблон ручних правок, якщо його ще немає. → шлях або None."""
        p = self.manual_path(geom)
        if os.path.exists(p):
            return None
        lines = [f"# Ручні правки фону {os.path.basename(geom.image_path)}. Цей файл генератор не перезаписує.",
                 "# Розкоментуйте потрібне (прибрати «#» на початку рядка ключа)."]
        for part in self.parts.values():
            lines.append(f"{part.name}:")
            lines += part.manual_template()
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return p

    # ------------------------------------------------------------- головне ----
    def build(self, geom, name: str, force: bool = False) -> dict:
        """Дані частини (з профілю, якщо дійсні; інакше — виміряти й записати)."""
        part = self.parts[name]
        data = self._read(geom)
        img = self.image_hash(geom)
        if data.get("image_sha1") != img:
            data = {"image_sha1": img, "parts": {}}
        parts = data.setdefault("parts", {})
        cur = parts.get(name)
        if force or not cur or cur.get("signature") != part.signature():
            parts[name] = {"signature": part.signature(), "data": part.build(geom)}
            self._write(geom, data)
        return parts[name]["data"]

    def get(self, geom, name: str):
        """Об'єкт частини для фону (з ручними правками). None — фон без фото (прев'ю на білому)."""
        if name not in self.parts:
            raise KeyError(f"немає частини профілю «{name}» (є: {sorted(self.parts)})")
        if not self.has_photo(geom):
            return None
        key = (geom.image_path, name)
        if key not in self._mem:
            self._mem[key] = self.parts[name].load(self.build(geom, name), self.manual(geom).get(name, {}))
        return self._mem[key]

    def prepare(self, geom, force: bool = False) -> dict:
        """Збудувати всі частини профілю фону (+ шаблон ручних правок). → {частина: об'єкт}."""
        for name in self.parts:
            self.build(geom, name, force)
        self.write_manual_template(geom)
        self._mem = {k: v for k, v in self._mem.items() if k[0] != geom.image_path}
        return {name: self.get(geom, name) for name in self.parts}

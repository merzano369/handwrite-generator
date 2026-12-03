"""⑧ Файли студії: приймання завантажених файлів, список, читання, мініатюри — лише в дозволених місцях.

Дозволене місце (FileSlot) — каталог проєкту і типи файлів. Ім'я файлу очищується (лише ім'я, без «..» і
каталогів); файл поза дозволеними місцями не читається й не записується.
"""
from __future__ import annotations

import fnmatch
import glob
import io
import os
import re

from ..core import config as C


class FileSlot:
    def __init__(self, spec: dict, ctx):
        """spec — {id, title, dir, types: [jpg, png …], hint?, edit?: true (текстові файли правляться в студії),
        hide?: [шаблони імен] — службові файли того ж типу, яких не показувати й не чіпати (напр. *_zone.png)}."""
        self.id, self.title, self.dir = spec["id"], spec["title"], spec["dir"]
        self.types = [t.lower().lstrip(".") for t in spec.get("types") or []]
        self.hint = spec.get("hint", "")
        self.edit = bool(spec.get("edit"))
        self.hide = [h.lower() for h in spec.get("hide") or []]
        self.ctx = ctx
        if not self.types:
            raise C.ConfigError(f"studio: місце «{self.id}» — немає types")

    @property
    def abs_dir(self) -> str:
        return self.ctx.path(self.dir)

    def accepts(self, name: str) -> bool:
        n = name.lower()
        return os.path.splitext(n)[1].lstrip(".") in self.types and not any(fnmatch.fnmatch(n, h) for h in self.hide)

    def clean_name(self, name: str) -> str:
        base = (name or "").strip()
        if base in ("", ".", "..") or "/" in base or "\\" in base or re.search(r'[<>:"|?*\x00-\x1f]', base):
            raise C.ConfigError(f"недозволене ім'я файлу «{name}»")
        if not self.accepts(base):
            raise C.ConfigError(f"«{base}»: сюди можна лише {', '.join(self.types)}")
        return base

    def files(self) -> list[dict]:
        d = self.abs_dir
        if not os.path.isdir(d):
            return []
        out = []
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if os.path.isfile(p) and self.accepts(f):
                st = os.stat(p)
                out.append({"name": f, "path": self.ctx.rel(p), "size": st.st_size, "mtime": st.st_mtime})
        return out

    def save(self, name: str, data: bytes) -> str:
        base = self.clean_name(name)
        os.makedirs(self.abs_dir, exist_ok=True)
        p = os.path.join(self.abs_dir, base)
        if not self.ctx.inside(p):
            raise C.ConfigError(f"«{name}»: поза проєктом")
        tmp = p + ".part"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, p)
        return self.ctx.rel(p)

    def delete(self, name: str) -> None:
        p = os.path.join(self.abs_dir, self.clean_name(name))
        if not os.path.isfile(p):
            raise C.ConfigError(f"немає файлу «{name}»")
        os.remove(p)

    def read_text(self, name: str) -> str:
        p = os.path.join(self.abs_dir, self.clean_name(name))
        return open(p, encoding="utf-8").read() if os.path.exists(p) else ""

    def write_text(self, name: str, text: str) -> str:
        if not self.edit:
            raise C.ConfigError(f"«{self.title}»: файли тут не правляться")
        return self.save(name, text.replace("\r\n", "\n").encode("utf-8"))


class FileAccess:
    """Які файли розділ може віддати на читання: файли місць (FileSlot) і шаблони шляхів (галереї, завантаження)."""

    def __init__(self, ctx, slots: list[FileSlot], patterns: list[str]):
        self.ctx, self.slots, self.patterns = ctx, slots, [p.replace("\\", "/") for p in patterns]

    def allowed(self, rel: str) -> str:
        rel = (rel or "").replace("\\", "/")
        p = self.ctx.path(rel)
        if not rel or os.path.isabs(rel) or ".." in rel.split("/") or not self.ctx.inside(p):
            raise C.ConfigError(f"недозволений шлях «{rel}»")
        ok = any(fnmatch.fnmatch(rel.lower(), pat.lower()) for pat in self.patterns) or \
            any(os.path.dirname(rel).lower() == s.dir.replace("\\", "/").rstrip("/").lower() and s.accepts(rel)
                for s in self.slots)
        if not ok or not os.path.isfile(p):
            raise C.ConfigError(f"файл недоступний: «{rel}»")
        return p

    def matches(self, pattern: str, limit: int = 500) -> list[dict]:
        out = []
        for p in sorted(glob.glob(self.ctx.path(pattern)))[:limit]:
            if os.path.isfile(p):
                out.append({"name": os.path.basename(p), "path": self.ctx.rel(p), "mtime": os.stat(p).st_mtime})
        return out


def thumbnail(path: str, size: int) -> bytes:
    """Зменшена копія зображення (JPEG) для галереї: фото фону 4032 px не вантажиться повністю."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()

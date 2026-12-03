"""⑧ Запит, відповідь і базовий клас розділу студії (без залежності від HTTP-сервера — зручно тестувати)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from ..core import config as C


@dataclass
class Request:
    method: str
    path: str                      # шлях усередині розділу: "/state", "/file" …
    query: dict = field(default_factory=dict)       # {ключ: значення} (перше значення)
    body: bytes = b""

    def json(self) -> dict:
        return json.loads(self.body or b"{}") if self.body else {}

    def arg(self, name: str, default: str | None = None) -> str | None:
        return self.query.get(name, default)


@dataclass
class Response:
    code: int
    body: bytes
    ctype: str

    @classmethod
    def json(cls, obj, code: int = 200) -> "Response":
        return cls(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    @classmethod
    def error(cls, msg: str, code: int = 400) -> "Response":
        return cls.json({"error": msg}, code)


TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8", ".yaml": "text/plain; charset=utf-8",
         ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml"}


def ctype_of(path: str) -> str:
    return TYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")


class StudioContext:
    """Спільне для всіх розділів: корінь проєкту, каталог конфігів, seed, виконавець команд."""

    def __init__(self, root: str, config_dir: str, seed: int, jobs):
        self.root, self.config_dir, self.seed, self.jobs = root, config_dir, seed, jobs
        self.sections: dict = {}

    def path(self, rel: str) -> str:
        """Шлях відносно кореня проєкту (абсолютний — як є)."""
        return rel if os.path.isabs(rel) else os.path.join(self.root, rel)

    def rel(self, path: str) -> str:
        return os.path.relpath(path, self.root).replace("\\", "/")

    def inside(self, path: str) -> bool:
        """Шлях не виходить за корінь проєкту (захист від «../»)."""
        root = os.path.realpath(self.root)
        p = os.path.realpath(path)
        return p == root or p.startswith(root + os.sep)


class Section:
    """Розділ студії: свої API-маршрути (/studio/api/<id>/…), свій JS у web/, свій розділ config/studio.yaml.
    Підклас задає kind, script і handle(); describe() — що бачить оболонка (назва, значок, параметри)."""

    kind = ""
    script = ""                     # файл web/<script>, що малює розділ (оболонка підвантажує його сама)

    def __init__(self, sid: str, cfg: dict, ctx: StudioContext):
        self.id, self.cfg, self.ctx = sid, cfg, ctx
        if not cfg.get("title"):
            raise C.ConfigError(f"studio.sections.{sid}: немає title")

    def describe(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.cfg["title"], "icon": self.cfg.get("icon", ""),
                "script": self.script, "hint": self.cfg.get("hint", "")}

    def handle(self, req: Request) -> Response | None:
        return None

    def on_job_done(self, job) -> None:
        """Команда завершилась (напр. вирізали гліфи — редактор перечитує бібліотеку)."""

    def on_config_saved(self, names: list[str]) -> None:
        """У студії записано config/<names>.yaml (розділи, що тримають живі конфіги, перечитують їх)."""

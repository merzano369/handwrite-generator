"""⑧ Майстер: кроки налаштування зі станом, який визначається за файлами (нічого не треба відмічати вручну).

Крок (config/studio.yaml → sections.wizard.steps): {id, title, hint, section, job?, done: [шаблони], after?: [шаблони],
check?: files | yaml_nonempty | info, optional?: true}.
  done      — є хоч один файл за шаблонами done (yaml_nonempty — і файл містить дані);
  stale     — зроблено, але файли after новіші за результат (напр. завантажили нові скани — виріжте знову);
  todo      — ще не зроблено; info — порада без перевірки.
Перший незроблений крок позначається як наступний.
"""
from __future__ import annotations

import glob
import os

import yaml

from ...core import config as C
from ..http import Request, Response, Section


class Step:
    CHECKS = ("files", "yaml_nonempty", "info")

    def __init__(self, spec: dict, ctx):
        self.spec = spec
        self.id, self.title = spec["id"], spec["title"]
        self.done = list(spec.get("done") or [])
        self.after = list(spec.get("after") or [])
        self.check = spec.get("check", "files")
        self.ctx = ctx
        if self.check not in self.CHECKS:
            raise C.ConfigError(f"studio.wizard.{self.id}: check — один з {self.CHECKS}")
        if self.check != "info" and not self.done:
            raise C.ConfigError(f"studio.wizard.{self.id}: немає done")

    def _files(self, patterns: list[str]) -> list[str]:
        out = set()
        for p in patterns:
            out.update(f for f in glob.glob(self.ctx.path(p)) if os.path.isfile(f))
        return sorted(out)

    @staticmethod
    def _nonempty(path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as fh:
                return bool(yaml.safe_load(fh))
        except (OSError, yaml.YAMLError):
            return False

    def state(self) -> dict:
        if self.check == "info":
            return {"status": "info", "files": 0}
        got = self._files(self.done)
        if self.check == "yaml_nonempty":
            got = [f for f in got if self._nonempty(f)]
        if not got:
            return {"status": "todo", "files": 0}
        newest = max(os.path.getmtime(f) for f in got)
        newer = [f for f in self._files(self.after) if os.path.getmtime(f) > newest + 1e-3 and f not in got]
        if newer:
            return {"status": "stale", "files": len(got), "newer": [self.ctx.rel(f) for f in newer[:5]]}
        return {"status": "done", "files": len(got)}

    def describe(self) -> dict:
        d = {k: self.spec.get(k) for k in ("id", "title", "hint", "section", "job", "optional")}
        d.update(self.state())
        return d


class WizardSection(Section):
    kind = "wizard"
    script = "wizard.js"

    def __init__(self, sid, cfg, ctx):
        super().__init__(sid, cfg, ctx)
        self.steps = [Step(s, ctx) for s in cfg["steps"]]
        ids = [s.id for s in self.steps]
        if len(set(ids)) != len(ids):
            raise C.ConfigError(f"studio.wizard: повторюються id кроків {ids}")

    def state(self) -> list[dict]:
        out = [s.describe() for s in self.steps]
        nxt = next((s for s in out if s["status"] in ("todo", "stale") and not s.get("optional")), None)
        for s in out:
            s["next"] = s is nxt
        return out

    def handle(self, req: Request) -> Response | None:
        if req.method == "GET" and req.path == "/state":
            steps = self.state()
            done = sum(s["status"] == "done" for s in steps)
            total = sum(s["status"] != "info" for s in steps)
            return Response.json({"steps": steps, "done": done, "total": total})
        return None

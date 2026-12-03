"""⑧ Загальний розділ «файли + команди» (шаблон, фото зошита, фони, розв'язки): лише опис у config/studio.yaml.

Опис: intro (що робити), downloads [{title, path}] — файли для завантаження, slots — куди приймати файли
(files.FileSlot; edit: true — текстові файли правляться тут же), jobs [{id, title, args, tags?}] — команди
`python -m hw …`, galleries [{title, glob}] — картинки-результати, reports [{title, path}] — текстові звіти.
"""
from __future__ import annotations

import os

from ...core import config as C
from ..files import FileAccess, FileSlot, thumbnail
from ..http import Request, Response, Section, ctype_of


class WorkspaceSection(Section):
    kind = "workspace"
    script = "workspace.js"

    def __init__(self, sid, cfg, ctx):
        super().__init__(sid, cfg, ctx)
        self.slots = {s["id"]: FileSlot(s, ctx) for s in cfg.get("slots") or []}
        self.jobs = {j["id"]: j for j in cfg.get("jobs") or []}
        for j in self.jobs.values():
            if not j.get("title") or not isinstance(j.get("args"), list) or not j["args"]:
                raise C.ConfigError(f"studio.sections.{sid}.jobs.{j.get('id')}: потрібні title і args")
        self.galleries = list(cfg.get("galleries") or [])
        self.downloads = list(cfg.get("downloads") or [])
        self.reports = list(cfg.get("reports") or [])
        self.access = FileAccess(ctx, list(self.slots.values()),
                                 [g["glob"] for g in self.galleries] + [d["path"] for d in self.downloads]
                                 + [r["path"] for r in self.reports])

    def job_id(self, jid: str) -> str:
        return f"{self.id}.{jid}"

    def state(self) -> dict:
        def exists(p):
            return os.path.isfile(self.ctx.path(p))
        jobs = []
        for j in self.jobs.values():
            last = self.ctx.jobs.get(self.job_id(j["id"]))
            jobs.append({"id": j["id"], "title": j["title"], "cmd": "python -m hw " + " ".join(j["args"]),
                         "last": last.info(tail=0) if last else None})
        return {
            "intro": self.cfg.get("intro", ""),
            "downloads": [dict(d, exists=exists(d["path"])) for d in self.downloads],
            "slots": [{"id": s.id, "title": s.title, "dir": s.dir, "types": s.types, "hint": s.hint, "edit": s.edit,
                       "files": s.files()} for s in self.slots.values()],
            "jobs": jobs,
            "galleries": [{"title": g["title"], "glob": g["glob"], "files": self.access.matches(g["glob"])}
                          for g in self.galleries],
            "reports": [dict(r, exists=exists(r["path"])) for r in self.reports],
        }

    def slot(self, sid: str | None) -> FileSlot:
        if sid not in self.slots:
            raise C.ConfigError(f"«{self.cfg['title']}»: немає місця «{sid}» (є: {', '.join(self.slots)})")
        return self.slots[sid]

    def start_job(self, jid: str):
        if jid not in self.jobs:
            raise C.ConfigError(f"«{self.cfg['title']}»: немає команди «{jid}» (є: {', '.join(self.jobs)})")
        j = self.jobs[jid]
        return self.ctx.jobs.start(self.job_id(jid), j["title"], j["args"], j.get("tags"))

    def handle(self, req: Request) -> Response | None:
        m, p = req.method, req.path
        if m == "GET" and p == "/state":
            return Response.json(self.state())
        if m == "GET" and p == "/file":
            path = self.access.allowed(req.arg("path"))
            size = req.arg("thumb")
            if size and ctype_of(path).startswith("image/"):
                return Response(200, thumbnail(path, max(64, min(2000, int(size)))), "image/jpeg")
            with open(path, "rb") as fh:
                return Response(200, fh.read(), ctype_of(path))
        if m == "GET" and p == "/text":
            s = self.slot(req.arg("slot"))
            return Response.json({"name": req.arg("name"), "text": s.read_text(req.arg("name"))})
        if m == "POST" and p == "/upload":
            return Response.json({"saved": self.slot(req.arg("slot")).save(req.arg("name"), req.body)})
        if m == "POST" and p == "/text":
            b = req.json()
            return Response.json({"saved": self.slot(b.get("slot")).write_text(b.get("name"), b.get("text") or "")})
        if m == "POST" and p == "/delete":
            b = req.json()
            self.slot(b.get("slot")).delete(b.get("name"))
            return Response.json({"deleted": b.get("name")})
        if m == "POST" and p == "/job":
            return Response.json(self.start_job(req.json().get("id")).info())
        return None

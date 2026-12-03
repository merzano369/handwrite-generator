"""⑧ HTTP-сервер студії (стандартна бібліотека): оболонка, розділи, фонові команди.

Маршрути:
  GET  /                         оболонка студії (web/index.html)
  GET  /studio/<файл>            файли оболонки й розділів (web/)
  GET  /studio/api/sections      розділи (назва, значок, скрипт) у порядку config/studio.yaml → enabled
  GET  /studio/api/jobs          поточна й останні команди (з журналом); POST /studio/api/jobs/stop — зупинити
  *    /studio/api/<розділ>/…    API розділу (Section.handle)
  GET  /glyphs/, /api/…          сторінка й API редактора гліфів (розділ kind: glyphs)
"""
from __future__ import annotations

import os
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from ..core import config as C
from .config import load_cfg
from .http import Request, Response, StudioContext, ctype_of
from .jobs import JobRunner
from .sections import KINDS

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


class Studio:
    """Розділи й команди без HTTP (тести викликають route() напряму)."""

    def __init__(self, cfg: dict | None = None, root: str | None = None, config_dir: str | None = None,
                 jobs: JobRunner | None = None):
        self.cfg = cfg or load_cfg(config_dir)
        root = root or C.ROOT
        self.jobs = jobs or JobRunner(root)
        self.jobs.on_done = self._job_done
        self.ctx = StudioContext(root, config_dir or C.CONFIG_DIR, int(self.cfg["seed"]), self.jobs)
        for sid in self.cfg["enabled"]:
            spec = self.cfg["sections"][sid]
            kind = spec.get("kind")
            if kind not in KINDS:
                raise C.ConfigError(f"studio.sections.{sid}: невідомий kind «{kind}» (є: {', '.join(KINDS)})")
            self.ctx.sections[sid] = KINDS[kind](sid, spec, self.ctx)

    @property
    def sections(self) -> dict:
        return self.ctx.sections

    def glyphs(self):
        return next((s for s in self.sections.values() if s.kind == "glyphs"), None)

    def _job_done(self, job) -> None:
        for s in self.sections.values():
            s.on_job_done(job)

    @staticmethod
    def static(name: str) -> Response | None:
        name = name.lstrip("/")
        p = os.path.join(WEB, name)
        if not name or "/" in name or "\\" in name or not os.path.isfile(p):
            return None
        with open(p, "rb") as fh:
            return Response(200, fh.read(), ctype_of(p))

    def route(self, method: str, path: str, query: dict, body: bytes = b"") -> Response:
        try:
            if method == "GET" and path in ("/", "/index.html"):
                return self.static("index.html")
            if method == "GET" and path == "/studio/guide":
                from .guide import page
                return Response(200, page(self.ctx.path(self.cfg["guide"])), "text/html; charset=utf-8")
            if method == "GET" and path.startswith("/studio/") and not path.startswith("/studio/api/"):
                return self.static(path.removeprefix("/studio/")) or Response.error(f"немає {path}", 404)
            if path == "/studio/api/sections":
                return Response.json([s.describe() for s in self.sections.values()])
            if path == "/studio/api/jobs":
                return Response.json({"current": self.jobs.current.info() if self.jobs.current else None,
                                      "history": [j.info(tail=60) for j in reversed(self.jobs.history)]})
            if path == "/studio/api/jobs/stop" and method == "POST":
                return Response.json({"stopped": self.jobs.stop()})
            if path.startswith("/studio/api/"):
                sid, _, sub = path.removeprefix("/studio/api/").partition("/")
                if sid not in self.sections:
                    return Response.error(f"немає розділу «{sid}»", 404)
                q = {k: v[0] for k, v in query.items()}
                r = self.sections[sid].handle(Request(method, "/" + sub, q, body))
                return r or Response.error(f"немає {method} {path}", 404)
            g = self.glyphs()
            if g is not None and (path.startswith("/api/") or path.startswith("/glyphs")
                                  or (method == "GET" and path.lstrip("/") in _glyph_static())):
                if path == "/glyphs":
                    return Response(301, b"", "text/plain")
                r = g.glyph_request(method, path, query, body)
                if r is not None:
                    return Response(*r)
            return Response.error(f"немає {method} {path}", 404)
        except (C.ConfigError, ValueError, KeyError) as e:
            return Response.error(str(e), 400)
        except Exception as e:  # noqa: BLE001 — показати помилку в інтерфейсі, а не обірвати сервер
            traceback.print_exc()
            return Response.error(f"{type(e).__name__}: {e}", 500)


def _glyph_static() -> tuple:
    from ..glyph_edit.server import STATIC
    return STATIC


def make_handler(studio: Studio):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _route(self, method):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            r = studio.route(method, unquote(u.path), parse_qs(u.query), body)
            self.send_response(r.code)
            if r.code == 301:
                self.send_header("Location", "/glyphs/")
            self.send_header("Content-Type", r.ctype)
            self.send_header("Content-Length", str(len(r.body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(r.body)

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    return H


def make_server(studio: Studio, port: int = 8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(studio))
    srv.daemon_threads = True
    return srv


def serve(port: int | None = None, open_browser: bool | None = None, start: str = "") -> None:
    studio = Studio()
    port = port or studio.cfg["port"]
    srv = make_server(studio, port)
    url = f"http://localhost:{port}/" + (f"#{start}" if start else "")
    print(f"студія почерку: {url}   (Ctrl+C — зупинити)")
    if studio.cfg["open_browser"] if open_browser is None else open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        g = studio.glyphs()
        if g is not None:
            g.reload()
        srv.server_close()

"""⑤ Локальний веб-редактор: HTTP-сервер на стандартній бібліотеці + JSON API над GlyphEditor.

  python -m hw edit            → http://localhost:8765 (браузер відкривається сам)

API (зміни — пакет {ціль: {поле: значення | null}}, ціль — id варіанта або символ):
  GET  /api/config                     кроки, межі, типова область правки
  GET  /api/glyphs                     усі гліфи (клас, позначки правок/виключення)
  GET  /api/glyph/<id>                 картка: шари правок, точки, контур чорнила, метрики, верхня межа
  GET  /api/img/<id>.png[?axis=0]      гліф (сірим), вісь штриха, базова лінія
  GET  /api/params                     групи параметрів модулів (напр. дах кореня): межі, поточні значення
  GET  /api/tabs                       вкладки параметрів (напр. «Дріб»): назва, групи, рядки прев'ю
  POST /api/preview  {changes, gids, text, params}   прев'ю з НЕзаписаними змінами (і параметрами) → PNG
  POST /api/save     {changes}               записати (атомарно, з резервною копією)
  POST /api/params/save {params}             записати параметри модулів у config/*.yaml (коментарі зберігаються)
  POST /api/tab_preview {tab, changes, params, text}   прев'ю вкладки параметрів з НЕзаписаними значеннями → PNG
  POST /api/reset    {targets, fields}       повернути автоматичні/успадковані значення
"""
from __future__ import annotations

import json
import os
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from ..core import config as C
from ..joins.anchors import DEFAULTS as AD, axis, body_mask
from .editor import GlyphEditor, png_bytes

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
STATIC = ("index.html", "app.js", "style.css", "points.js", "metrics.js", "params.js", "paramtab.js")


def glyph_image(editor: GlyphEditor, gid: str, with_axis: bool = True) -> np.ndarray:
    r = editor.lib.base[gid]
    a = editor.lib.alpha(r)
    g = 255 - (1 - (1 - a) ** 2) * 190
    img = np.stack([g] * 3, 2).astype(np.uint8)
    if with_axis:
        sk = axis(a, AD["axis_threshold"], max(2, int(AD["spur_len"] * r.step_px))) & body_mask(a, AD["axis_threshold"])
        img[sk] = [120, 170, 255]
        b = int(round(r.baseline_px))
        if 0 <= b < img.shape[0]:
            img[b, ::2] = [0, 150, 0]
    return img


def make_handler(editor: GlyphEditor):
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _route(self, method):
            u = urlparse(self.path)
            path, q = unquote(u.path), parse_qs(u.query)
            try:
                with lock:
                    if method == "GET":
                        f = "index.html" if path == "/" else path[1:]
                        if f in STATIC:
                            with open(os.path.join(WEB, f), "rb") as fh:
                                return self._send(200, fh.read(), TYPES[os.path.splitext(f)[1]])
                        if path == "/api/config":
                            c = editor.cfg
                            return self._json({k: c[k] for k in ("steps", "bearing_limit", "baseline_limit",
                                                                  "scale_range", "top_range", "default_scope")})
                        if path == "/api/glyphs":
                            return self._json(editor.list())
                        if path == "/api/params":
                            return self._json([p.describe() for p in editor.params.values()])
                        if path == "/api/tabs":
                            return self._json(editor.tab_info())
                        if path.startswith("/api/glyph/"):
                            return self._json(editor.card(path.split("/api/glyph/", 1)[1]))
                        if path.startswith("/api/img/"):
                            gid = path.split("/api/img/", 1)[1].removesuffix(".png")
                            if gid not in editor.lib.base:
                                raise KeyError(gid)
                            img = glyph_image(editor, gid, q.get("axis", ["1"])[0] != "0")
                            return self._send(200, png_bytes(img), "image/png")
                    if method == "POST":
                        b = self._body()
                        if path == "/api/preview":
                            img = editor.preview(b.get("changes") or {}, b.get("gids") or [], b.get("text"),
                                                 b.get("params") or {})
                            return self._send(200, png_bytes(img), "image/png")
                        if path == "/api/tab_preview":
                            img = editor.tab_preview(b.get("tab") or "", b.get("changes") or {}, b.get("params") or {},
                                                     b.get("text"))
                            return self._send(200, png_bytes(img), "image/png")
                        if path == "/api/save":
                            return self._json(editor.save(b.get("changes") or {}))
                        if path == "/api/params/save":
                            return self._json({"saved": editor.save_params(b.get("params") or {})})
                        if path == "/api/reset":
                            return self._json(editor.reset(b.get("targets") or [], b.get("fields")))
                return self._json({"error": f"немає {method} {path}"}, 404)
            except KeyError as e:
                return self._json({"error": f"немає гліфа {e}"}, 404)
            except (C.ConfigError, ValueError) as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001 — показати помилку в інтерфейсі, а не обірвати сервер
                traceback.print_exc()
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    return H


def make_server(editor: GlyphEditor, port: int = 8765) -> HTTPServer:
    return HTTPServer(("127.0.0.1", port), make_handler(editor))


def serve(port: int | None = None, open_browser: bool = True, seed: int = 42):
    from ..pipeline import Setup
    from .editor import load_cfg
    cfg = load_cfg()
    port = port or cfg["port"]
    S = Setup(seed)
    srv = make_server(GlyphEditor(S, cfg), port)
    url = f"http://localhost:{port}"
    print(f"редактор гліфів: {url}   (Ctrl+C — зупинити)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        S.raster.flush()
        srv.server_close()

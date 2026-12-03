"""⑤ Локальний веб-редактор: HTTP-сервер на стандартній бібліотеці + JSON API над GlyphEditor.

  python -m hw edit            → http://localhost:8765 (браузер відкривається сам)

API (зміни — пакет {ціль: {поле: значення | null}}, ціль — id варіанта або символ):
  GET  /api/config                     кроки, межі, типова область правки
  GET  /api/glyphs                     усі гліфи (клас, позначки правок/виключення)
  GET  /api/glyph/<id>                 картка: шари правок, точки, контур чорнила, метрики, верхня межа
  GET  /api/img/<id>.png[?axis=0]      гліф (сірим), вісь штриха, базова лінія
  GET  /api/cell/<id>.png?view=scan|ink&gain=1&boosts=[…]   уся сира клітинка: скан або чорнило з підсиленням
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
STATIC = ("index.html", "app.js", "style.css", "points.js", "metrics.js", "params.js", "paramtab.js", "crop.js")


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


def cell_image(editor: GlyphEditor, gid: str, view: str = "scan", gain: float = 1.0, boosts=()) -> np.ndarray:
    """Уся сира клітинка (обрізання): scan — як на скані; ink — чорнило з підсиленням (як піде в гліф)."""
    from PIL import Image
    d = editor.lib.disk[gid]
    cut = editor.lib.cut
    if cut is None or d.cell_crop is None:
        raise C.ConfigError(f"{gid}: обрізання недоступне")
    if view == "scan":
        return np.asarray(Image.open(os.path.join(cut.raw_dir, gid + ".png")).convert("RGB"))
    rec = editor.lib.base[gid]
    _, g, bs = cut.parse(rec, {"gain": gain, "boosts": list(boosts)})
    a = cut.cell_alpha(d, g, bs)
    v = (255 - (1 - (1 - a) ** 2) * 230).astype(np.uint8)
    return np.stack([v] * 3, 2)


class GlyphApi:
    """JSON API редактора гліфів без прив'язки до HTTP-сервера: його вмикають і окремий `hw edit`, і студія (⑧).
    handle(...) → (код, тіло, тип) або None (не наш шлях)."""

    def __init__(self, editor: GlyphEditor):
        self.editor = editor
        self.lock = threading.Lock()

    @staticmethod
    def static(name: str) -> tuple[int, bytes, str] | None:
        """Файли сторінки редактора (index.html, app.js …) — None, якщо такого немає."""
        f = "index.html" if name in ("", "/") else name.lstrip("/")
        if f not in STATIC:
            return None
        with open(os.path.join(WEB, f), "rb") as fh:
            return 200, fh.read(), TYPES[os.path.splitext(f)[1]]

    def handle(self, method: str, path: str, q: dict, body: bytes) -> tuple[int, bytes, str] | None:
        editor = self.editor

        def js(obj, code=200):
            return code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8"

        def png(img):
            return 200, png_bytes(img), "image/png"

        try:
            with self.lock:
                if method == "GET":
                    if path == "/api/config":
                        c = editor.cfg
                        return js({k: c[k] for k in ("steps", "bearing_limit", "baseline_limit", "scale_range",
                                                     "top_range", "gain_range", "boost_range", "default_scope")})
                    if path == "/api/glyphs":
                        return js(editor.list())
                    if path == "/api/params":
                        return js([p.describe() for p in editor.params.values()])
                    if path == "/api/tabs":
                        return js(editor.tab_info())
                    if path.startswith("/api/glyph/"):
                        return js(editor.card(path.split("/api/glyph/", 1)[1]))
                    if path.startswith("/api/img/"):
                        gid = path.split("/api/img/", 1)[1].removesuffix(".png")
                        if gid not in editor.lib.base:
                            raise KeyError(gid)
                        return png(glyph_image(editor, gid, q.get("axis", ["1"])[0] != "0"))
                    if path.startswith("/api/cell/"):
                        gid = path.split("/api/cell/", 1)[1].removesuffix(".png")
                        if gid not in editor.lib.disk:
                            raise KeyError(gid)
                        return png(cell_image(editor, gid, q.get("view", ["scan"])[0], float(q.get("gain", ["1"])[0]),
                                              json.loads(q.get("boosts", ["[]"])[0])))
                if method == "POST":
                    b = json.loads(body or b"{}") if body else {}
                    if path == "/api/preview":
                        return png(editor.preview(b.get("changes") or {}, b.get("gids") or [], b.get("text"),
                                                  b.get("params") or {}))
                    if path == "/api/tab_preview":
                        return png(editor.tab_preview(b.get("tab") or "", b.get("changes") or {},
                                                      b.get("params") or {}, b.get("text")))
                    if path == "/api/save":
                        return js(editor.save(b.get("changes") or {}))
                    if path == "/api/params/save":
                        return js({"saved": editor.save_params(b.get("params") or {})})
                    if path == "/api/reset":
                        return js(editor.reset(b.get("targets") or [], b.get("fields")))
            return None
        except KeyError as e:
            return js({"error": f"немає гліфа {e}"}, 404)
        except (C.ConfigError, ValueError) as e:
            return js({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001 — показати помилку в інтерфейсі, а не обірвати сервер
            traceback.print_exc()
            return js({"error": f"{type(e).__name__}: {e}"}, 500)


def make_handler(editor: GlyphEditor):
    api = GlyphApi(editor)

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

        def _route(self, method):
            u = urlparse(self.path)
            path, q = unquote(u.path), parse_qs(u.query)
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            r = (api.static(path) if method == "GET" and not path.startswith("/api/") else None)                 or api.handle(method, path, q, body)
            if r is None:
                r = (404, json.dumps({"error": f"немає {method} {path}"}, ensure_ascii=False).encode("utf-8"),
                     "application/json; charset=utf-8")
            self._send(*r)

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

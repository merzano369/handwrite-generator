"""⑧ Редактор гліфів у студії: та сама сторінка й той самий API, що й `hw edit` (hw/glyph_edit), без копіювання.

Сторінка редактора відкривається у вікні розділу (/glyphs/), її API — /api/… (GlyphApi). Редактор створюється
при першому зверненні: у нової людини гліфів ще немає — тоді розділ пояснює, що зробити спершу. Після команд
з міткою «glyphs» (вирізати, обробити) і після запису конфігів редактор перечитує бібліотеку й конфіги.
"""
from __future__ import annotations

import threading
import traceback

from ..http import Request, Response, Section


class GlyphsSection(Section):
    kind = "glyphs"
    script = "glyphs.js"

    def __init__(self, sid, cfg, ctx):
        super().__init__(sid, cfg, ctx)
        self._api = None
        self._error = ""
        self._lock = threading.Lock()

    def api(self):
        """GlyphApi (створюється при першому зверненні); None — гліфів ще немає (причина — self._error)."""
        with self._lock:
            if self._api is None:
                try:
                    from ...glyph_edit.editor import GlyphEditor, load_cfg
                    from ...glyph_edit.server import GlyphApi
                    from ...pipeline import Setup
                    S = Setup(self.ctx.seed, self.ctx.config_dir)
                    self._api = GlyphApi(GlyphEditor(S, load_cfg(self.ctx.config_dir), config_dir=self.ctx.config_dir))
                    self._error = ""
                except Exception as e:  # noqa: BLE001 — немає гліфів чи зламаний конфіг: показати причину
                    traceback.print_exc()
                    self._error = f"{type(e).__name__}: {e}"
            return self._api

    def reload(self) -> None:
        with self._lock:
            if self._api is not None:
                self._api.editor.S.raster.flush()
            self._api = None

    def on_job_done(self, job) -> None:
        if "glyphs" in job.tags or "config" in job.tags:
            self.reload()

    def on_config_saved(self, names) -> None:
        self.reload()

    def glyph_request(self, method: str, path: str, query: dict, body: bytes):
        """Запит до API редактора (/api/…) або до файлів його сторінки; None — не наш."""
        from ...glyph_edit.server import GlyphApi
        if method == "GET" and not path.startswith("/api/"):
            name = path.removeprefix("/glyphs")
            return GlyphApi.static(name if name not in ("", "/") else "index.html")
        api = self.api()
        if api is None:
            return 503, ('{"error": "редактор недоступний: %s"}' % self._error.replace('"', "'")).encode("utf-8"), \
                "application/json; charset=utf-8"
        return api.handle(method, path, query, body)

    def handle(self, req: Request) -> Response | None:
        if req.method == "GET" and req.path == "/status":
            api = self.api()
            n = len(api.editor.lib.base) if api else 0
            return Response.json({"ready": api is not None, "glyphs": n, "error": self._error})
        if req.method == "POST" and req.path == "/reload":
            self.reload()
            return Response.json({"ok": True})
        return None

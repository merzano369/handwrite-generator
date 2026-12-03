"""⑧ Налаштування: усі параметри config/*.yaml формами (опис — schema.ConfigSchema), прев'ю з незаписаними
значеннями (справжній генератор, Setup з разовими перевизначеннями), запис без втрати коментарів.

Чернетка браузера: {файл: [[шлях, значення], …]}. Прев'ю бере лише файли з preview_configs (ті, що читає генератор
рядка); решта (напр. обробка чорнила гліфів) впливає на команди, а не на прев'ю.
"""
from __future__ import annotations

from ...core import config as C
from ..http import Request, Response, Section
from ..schema import ConfigSchema


class SettingsSection(Section):
    kind = "settings"
    script = "settings.js"

    def __init__(self, sid, cfg, ctx):
        super().__init__(sid, cfg, ctx)
        self.schema = ConfigSchema(cfg, ctx.config_dir)
        self.preview_configs = set(cfg["preview_configs"])

    def describe(self) -> dict:
        d = super().describe()
        d["preview_text"] = self.cfg["preview_text"]
        d["preview_configs"] = sorted(self.preview_configs)
        return d

    def preview(self, drafts: dict, text: str | None):
        from ...pipeline import Setup, lines_image
        use = {n: v for n, v in (drafts or {}).items() if n in self.preview_configs}
        for n, v in (drafts or {}).items():                 # решту теж перевірити: помилка видна одразу
            if n not in use:
                self.schema.clean(n, v)
        S = Setup(self.ctx.seed, self.ctx.config_dir, self.schema.sets(use))
        lines = [ln for ln in (text or self.cfg["preview_text"]).split("\n") if ln.strip()] or ["—"]
        try:
            return lines_image(S, lines, seed_key="studio", width=int(self.cfg["preview_width"]),
                               step=float(self.cfg["preview_step"]), crop=True, bank=True)
        finally:
            S.raster.flush()

    def save(self, drafts: dict) -> dict:
        for n, v in (drafts or {}).items():                 # усе перевірити до першого запису
            self.schema.clean(n, v)
        saved = {n: self.schema.save(n, v) for n, v in (drafts or {}).items() if v}
        for s in self.ctx.sections.values():
            if s is not self:
                s.on_config_saved(list(saved))
        return saved

    def handle(self, req: Request) -> Response | None:
        from ...glyph_edit.editor import png_bytes
        m, p = req.method, req.path
        if m == "GET" and p == "/index":
            return Response.json(self.schema.index())
        if m == "GET" and p == "/config":
            return Response.json(self.schema.describe(req.arg("name")))
        if m == "POST" and p == "/preview":
            b = req.json()
            return Response(200, png_bytes(self.preview(b.get("drafts") or {}, b.get("text"))), "image/png")
        if m == "POST" and p == "/check":
            b = req.json()
            errors = {}
            for n, v in (b.get("drafts") or {}).items():
                try:
                    self.schema.clean(n, v)
                except C.ConfigError as e:
                    errors[n] = str(e)
            return Response.json({"errors": errors})
        if m == "POST" and p == "/save":
            return Response.json({"saved": self.save(req.json().get("drafts") or {})})
        return None

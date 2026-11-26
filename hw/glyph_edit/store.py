"""⑤ Сховище ручних правок glyphs/overrides.yaml.

* читання тим самим кодом, що й генератор (library.load_overrides — перевіряє назви полів);
* запис атомарний (тимчасовий файл → перевірка → заміна), довідка-коментарі вгорі файлу зберігаються;
* перед кожним записом — резервна копія в glyphs/backups/overrides_<час>.yaml (останні keep);
* пакет змін {ціль: {поле: значення | None}} застосовується весь або ніякий: None — прибрати поле
  (повернути автоматичне/успадковане значення). Поля, яких пакет не стосується, не змінюються.
"""
from __future__ import annotations

import glob
import os
import shutil
import time

import yaml

from ..glyphs.library import load_overrides


class OverridesStore:
    def __init__(self, path: str, backups_dir: str | None = None, keep: int = 30):
        self.path = path
        self.backups_dir = backups_dir
        self.keep = keep

    # ------------------------------------------------------------- читання ----
    def load(self) -> dict:
        return {k: dict(v or {}) for k, v in load_overrides(self.path).items()}

    def header(self) -> str:
        if not os.path.exists(self.path):
            return ""
        out = []
        for line in open(self.path, encoding="utf-8"):
            if line.strip() == "" or line.lstrip().startswith("#"):
                out.append(line)
            else:
                break
        return "".join(out)

    # --------------------------------------------------------------- зміни ----
    @staticmethod
    def merged(data: dict, changes: dict) -> dict:
        """data ⊕ пакет змін (нова копія; порожні цілі прибираються)."""
        out = {k: dict(v) for k, v in data.items()}
        for target, fields in changes.items():
            cur = out.setdefault(target, {})
            for f, v in fields.items():
                if v is None:
                    cur.pop(f, None)
                else:
                    cur[f] = v
            if not cur:
                out.pop(target, None)
        return out

    def backup(self) -> str | None:
        if not self.backups_dir or not os.path.exists(self.path):
            return None
        os.makedirs(self.backups_dir, exist_ok=True)
        dst = os.path.join(self.backups_dir, time.strftime("overrides_%Y%m%d_%H%M%S") + f"_{time.time_ns() % 10**6:06d}.yaml")
        shutil.copy2(self.path, dst)
        old = sorted(glob.glob(os.path.join(self.backups_dir, "overrides_*.yaml")))
        for f in old[:-self.keep] if self.keep > 0 else []:
            os.remove(f)
        return dst

    def save(self, data: dict) -> None:
        data = {k: v for k, v in data.items() if v}
        body = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=None, width=120) if data else ""
        head = self.header()
        if head and not head.endswith("\n\n"):
            head = head.rstrip("\n") + "\n\n"
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(head + body)
        try:
            load_overrides(tmp)                     # записане читається тим самим кодом, що й генератор
        except Exception:
            os.remove(tmp)
            raise
        self.backup()
        os.replace(tmp, self.path)

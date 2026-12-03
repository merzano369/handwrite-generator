"""⑧ Фонові команди студії: `python -m hw <аргументи>` у окремому процесі, по одній, з журналом.

Логіка команд не дублюється — студія запускає ті самі команди, що й консоль. Друга команда не стартує,
поки працює перша (команди пишуть ті самі файли). Після завершення — колбек (розділи оновлюють свій стан).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

from ..core import config as C


class Job:
    def __init__(self, jid: str, title: str, args: list[str], tags: list[str] | None = None):
        self.id, self.title, self.args = jid, title, list(args)
        self.tags = list(tags or [])
        self.log: list[str] = []
        self.code: int | None = None
        self.started = time.time()
        self.finished: float | None = None
        self.proc: subprocess.Popen | None = None

    @property
    def running(self) -> bool:
        return self.code is None

    def info(self, tail: int = 400) -> dict:
        return {"id": self.id, "title": self.title, "args": self.args, "running": self.running, "code": self.code,
                "ok": self.code == 0, "log": self.log[-tail:], "started": self.started, "finished": self.finished}


class JobRunner:
    def __init__(self, root: str, base: list[str] | None = None, on_done=None, keep: int = 30):
        """base — початок команди (типово [python, -m, hw]); on_done(job) — після завершення."""
        self.root = root
        self.base = list(base) if base else [sys.executable, "-m", "hw"]
        self.on_done = on_done
        self.keep = keep
        self.history: list[Job] = []
        self._lock = threading.Lock()

    @property
    def current(self) -> Job | None:
        return next((j for j in self.history if j.running), None)

    def start(self, jid: str, title: str, args: list[str], tags: list[str] | None = None) -> Job:
        with self._lock:
            cur = self.current
            if cur is not None:
                raise C.ConfigError(f"уже виконується «{cur.title}» — дочекайтесь завершення")
            job = Job(jid, title, args, tags)
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            env["PYTHONPATH"] = os.pathsep.join(p for p in (C.ROOT, env.get("PYTHONPATH")) if p)
            job.log.append("$ hw " + " ".join(args))
            job.proc = subprocess.Popen(self.base + list(args), cwd=self.root, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self.history.append(job)
            del self.history[:-self.keep]
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()
        return job

    def _pump(self, job: Job) -> None:
        for raw in job.proc.stdout:
            job.log.append(raw.decode("utf-8", "replace").rstrip("\r\n"))
        job.code = job.proc.wait()
        job.finished = time.time()
        job.log.append(f"— завершено: {'готово' if job.code == 0 else f'помилка (код {job.code})'}, "
                       f"{job.finished - job.started:.1f} с")
        if self.on_done:
            try:
                self.on_done(job)
            except Exception as e:  # noqa: BLE001 — помилка колбека не має «вбити» потік журналу
                job.log.append(f"після завершення: {type(e).__name__}: {e}")

    def get(self, jid: str) -> Job | None:
        return next((j for j in reversed(self.history) if j.id == jid), None)

    def wait(self, job: Job, timeout: float = 600) -> Job:
        t = time.time() + timeout
        while job.running and time.time() < t:
            time.sleep(0.05)
        return job

    def stop(self) -> bool:
        cur = self.current
        if cur is None or cur.proc is None:
            return False
        cur.proc.terminate()
        return True

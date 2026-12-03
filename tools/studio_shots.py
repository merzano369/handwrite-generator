"""Знімки студії в кількох ширинах екрана + помилки JavaScript (для перегляду й перевірки адаптивної верстки).

  python -m hw studio --no-browser --port 8799        (в іншому вікні)
  python tools/studio_shots.py --url http://localhost:8799 --out out/stage7/screens

Потрібні Chrome (або Edge) і пакет websockets. Керування браузером — DevTools Protocol, без вікна.
Код виходу 1 — якщо в якомусь розділі була помилка JavaScript.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", "google-chrome", "chromium", "msedge"]
SIZES = {"desktop": (1920, 1080), "laptop": (1280, 800), "phone": (390, 844)}
SECTIONS = ["wizard", "template", "glyphs", "samples", "backgrounds", "settings", "solutions"]


def browser() -> str:
    for b in BROWSERS:
        if os.path.isfile(b) or shutil.which(b):
            return b
    sys.exit("не знайдено Chrome/Edge")


async def run(url: str, out: str, sections: list[str], sizes: dict, wait: float) -> int:
    import websockets
    port = 9333
    prof = tempfile.mkdtemp(prefix="studio_shots_")
    proc = subprocess.Popen([browser(), "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}",
                             "--no-first-run", "--hide-scrollbars", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001 — браузер ще стартує
                time.sleep(0.1)
        else:
            sys.exit("браузер не відповів")
        errors: list[str] = []
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2 ** 27) as ws:
            seq = 0

            async def cmd(method, **params):
                nonlocal seq
                seq += 1
                my = seq
                await ws.send(json.dumps({"id": my, "method": method, "params": params}))
                while True:
                    m = json.loads(await ws.recv())
                    if m.get("method") == "Runtime.exceptionThrown":
                        d = m["params"]["exceptionDetails"]
                        errors.append(f"{cur}: {d.get('exception', {}).get('description') or d.get('text')}")
                    elif m.get("method") == "Runtime.consoleAPICalled" and m["params"]["type"] == "error":
                        errors.append(f"{cur}: console.error " + " ".join(str(a.get("value", a.get("description")))
                                                                         for a in m["params"]["args"]))
                    if m.get("id") == my:
                        if "error" in m:
                            raise RuntimeError(m["error"])
                        return m.get("result", {})

            cur = "start"
            await cmd("Runtime.enable")
            await cmd("Page.enable")
            os.makedirs(out, exist_ok=True)
            for size, (w, h) in sizes.items():
                await cmd("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1,
                          mobile=size == "phone")
                for sec in sections:
                    cur = f"{size}/{sec}"
                    await cmd("Page.navigate", url=f"{url}/#{sec}")
                    t = time.time() + wait
                    while time.time() < t:                    # події консолі збираються під час очікування
                        await cmd("Runtime.evaluate", expression="1")
                        await asyncio.sleep(0.25)
                    shot = await cmd("Page.captureScreenshot", format="png")
                    p = os.path.join(out, f"{sec}_{size}.png")
                    with open(p, "wb") as fh:
                        fh.write(base64.b64decode(shot["data"]))
                    r = await cmd("Runtime.evaluate", expression="document.querySelector('#view') ? "
                                  "document.querySelector('#view').innerText.slice(0, 300) : ''", returnByValue=True)
                    txt = r.get("result", {}).get("value", "")
                    if "Помилка" in txt or "помилка:" in txt:
                        errors.append(f"{cur}: у розділі показано помилку: {txt[:200]!r}")
                    print(p)
        for e in errors:
            print("ПОМИЛКА", e)
        return 1 if errors else 0
    finally:
        proc.terminate()
        shutil.rmtree(prof, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8799")
    ap.add_argument("--out", default=os.path.join("out", "stage7", "screens"))
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--wait", type=float, default=4.0)
    a = ap.parse_args()
    return asyncio.run(run(a.url.rstrip("/"), a.out, a.sections.split(","),
                           {k: SIZES[k] for k in a.sizes.split(",")}, a.wait))


if __name__ == "__main__":
    sys.exit(main())

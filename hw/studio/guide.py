"""⑧ Інструкція docs/GUIDE.md як сторінка студії (/studio/guide): найпростіший Markdown → HTML
(заголовки, списки, таблиці, абзаци, **жирний**, `код`, [посилання](адреса)) — без сторонніх бібліотек."""
from __future__ import annotations

import html
import os
import re

PAGE = """<!doctype html><html lang="uk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Інструкція — Студія почерку</title>
<link rel="stylesheet" href="/studio/theme.css"><style>
main {{ max-width: 860px; margin: 0 auto; padding: 20px 18px 60px; }} li {{ margin: 3px 0; }}
h1 {{ margin-top: 6px; }} table {{ border-collapse: collapse; width: 100%; margin: 8px 0; }}
td, th {{ border: 1px solid var(--line); padding: 5px 8px; text-align: left; vertical-align: top; }} th {{ background: var(--bg); }} h2 {{ margin-top: 26px; padding-top: 10px; border-top: 1px solid var(--line); }}
</style></head><body><main>{body}</main></body></html>"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', s)
    return s


def render(md: str) -> str:
    out, para, lst, table = [], [], None, []

    def flush():
        nonlocal para, lst, table
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para = []
        if lst:
            out.append(f"</{lst}>")
            lst = None
        if table:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in table
                    if not re.match(r"^\|?[\s:|-]+\|?$", r.strip())]
            html_rows = [("<tr>" + "".join(f"<{t}>{inline(c)}</{t}>" for c in r) + "</tr>")
                         for t, r in zip(["th"] + ["td"] * len(rows), rows)]
            out.append("<table>" + "".join(html_rows) + "</table>")
            table = []

    for line in md.splitlines():
        s = line.strip()
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        li = re.match(r"^(?:[-*]|(\d+)[.)])\s+(.*)$", s)
        if s.startswith("|"):
            if not table:
                flush()
            table.append(s)
            continue
        if table:
            flush()
        if not s:
            flush()
        elif m:
            flush()
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
        elif li:
            kind = "ol" if li.group(1) else "ul"
            if para:
                out.append("<p>" + inline(" ".join(para)) + "</p>")
                para = []
            if lst != kind:
                if lst:
                    out.append(f"</{lst}>")
                start = f' start="{li.group(1)}"' if kind == "ol" and li.group(1) != "1" else ""
                out.append(f"<{kind}{start}>")
                lst = kind
            out.append("<li>" + inline(li.group(2)) + "</li>")
        elif lst and line.startswith((" ", "\t")):
            out[-1] = out[-1][:-5] + " " + inline(s) + "</li>"
        else:
            if lst:
                out.append(f"</{lst}>")
                lst = None
            para.append(s)
    flush()
    return "\n".join(out)


def page(path: str) -> bytes:
    md = open(path, encoding="utf-8").read() if os.path.exists(path) else "# Інструкції ще немає"
    return PAGE.format(body=render(md)).encode("utf-8")

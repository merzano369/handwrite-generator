// ⑤ Вкладка «Точки з'єднань» (③): вхід, вихід, вхід після верхнього виходу — для гліфа у фокусі.
// Точки задаються лише для варіанта (координати свої в кожного); тип входу й прапорці — за областю правки.
// Для гліфів з ролями точок (⑥ корінь «√» — вихід даху; лінія «|@2» — початок і кінець шматка даху) показуються
// лише ці точки з підписами з сервера (card.joins.roles); літерні налаштування (тип входу, прапорці) — ні.
"use strict";

(() => {
  const POINTS = [
    { f: "entry", name: "Вхід", color: "#1a9a3a" },
    { f: "exit", name: "Вихід", color: "#d32f2f" },
    { f: "entry_top", name: "Вхід зверху", color: "#0aa3c2" },
  ];
  const cv = $("pcv"), ctx = cv.getContext("2d");
  const imgs = {};
  let active = "exit", drag = null, scale = 1, ox = 0, oy = 0;

  const card = () => (Ed.focus ? Ed.cards[Ed.focus] : null);
  const roles = () => { const c = card(); return c && c.joins.roles ? c.joins.roles : null; };
  const points = () => { const r = roles(); return r ? POINTS.filter((Pt) => Pt.f in r) : POINTS; };
  const label = (Pt) => { const r = roles(); return r ? r[Pt.f].split(":")[0].split("(")[0].trim() : Pt.name; };
  function img(gid) {
    const k = gid + "@" + Ed.imgVer;
    if (!imgs[k]) { imgs[k] = new Image(); imgs[k].onload = () => P.render(); imgs[k].src = `/api/img/${gid}.png?v=${Ed.imgVer}`; }
    return imgs[k];
  }
  // точка з урахуванням чернетки: undefined у шарі — авто; "none" — немає; [x,y] або {x,y,dir}
  function point(f) {
    const c = card(); if (!c) return null;
    const v = Ed.get(c.id, f);
    if (v === undefined) return c.joins.auto[f] ? { ...c.joins.auto[f], src: "auto" } : null;
    if (v === "none") return null;
    if (Array.isArray(v)) return { x: v[0], y: v[1], dir: null, src: "manual" };
    return { x: v.x, y: v.y, dir: v.dir || null, src: "manual" };
  }
  function setPoint(f, x, y, dir) {
    const v = { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 };
    if (dir) v.dir = dir.map((t) => Math.round(t * 1000) / 1000);
    Ed.set(card().id, f, v);
  }
  const toC = (x, y) => [ox + x * scale, oy + y * scale];
  const toG = (cx, cy) => [(cx - ox) / scale, (cy - oy) / scale];
  const tip = (p) => { const [x, y] = toC(p.x, p.y); return [x + p.dir[0] * 42, y + p.dir[1] * 42]; };

  function draw() {
    ctx.clearRect(0, 0, cv.width, cv.height);
    const c = card(); if (!c) return;
    scale = Math.min((cv.width - 40) / c.w, (cv.height - 40) / c.h, 9);
    ox = (cv.width - c.w * scale) / 2; oy = (cv.height - c.h * scale) / 2;
    const im = img(c.id);
    if (im.complete && im.naturalWidth) { ctx.imageSmoothingEnabled = false; ctx.drawImage(im, ox, oy, c.w * scale, c.h * scale); }
    for (const Pt of points()) {
      const p = point(Pt.f), a = c.joins.auto[Pt.f];
      if (a && (!p || p.src === "manual")) {
        const [ax, ay] = toC(a.x, a.y);
        ctx.setLineDash([4, 3]); ctx.strokeStyle = "#888"; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(ax, ay, 8, 0, 7); ctx.stroke(); ctx.setLineDash([]);
      }
      if (!p) continue;
      const [x, y] = toC(p.x, p.y);
      if (p.dir) {
        const [tx, ty] = tip(p);
        ctx.strokeStyle = Pt.color; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(tx, ty); ctx.stroke();
        ctx.fillStyle = Pt.color; ctx.fillRect(tx - 5, ty - 5, 10, 10);
      }
      ctx.lineWidth = Pt.f === active ? 4 : 2.5; ctx.strokeStyle = Pt.color;
      ctx.fillStyle = p.src === "manual" ? Pt.color + "99" : "#ffffff00";
      ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.fill(); ctx.stroke();
    }
  }

  function fmt(v, a) {
    if (v === undefined) return a ? `авто (${a.x.toFixed(0)}, ${a.y.toFixed(0)})` : "авто: немає";
    if (v === "none") return "немає";
    if (Array.isArray(v)) return `вручну (${v[0]}, ${v[1]})`;
    return `вручну (${v.x}, ${v.y})` + (v.dir ? ` ↗ [${v.dir.join(", ")}]` : " · напрямок типовий");
  }
  function panel() {
    const box = $("pointsPanel"); box.innerHTML = "";
    const c = card();
    if (!c) { box.textContent = "Виберіть гліф."; return; }
    if (Ed.cropPending(c.id)) {
      box.insertAdjacentHTML("beforeend", `<p class="hint warn">Для цього гліфа є незбережена рамка (вкладка «Обрізання»).
        Збережіть її — тоді точки покажуться під нову рамку (ручні точки зсунуться самі, на тому ж місці штриха).</p>`);
      return;
    }
    if (Ed.sel.length > 1) box.insertAdjacentHTML("beforeend", `<p class="hint">Вибрано кілька гліфів: точки редагуються для гліфа у фокусі (${c.id}).</p>`);
    const R = roles();
    if (R) {
      if (!(active in R)) active = Object.keys(R)[0];
      box.insertAdjacentHTML("beforeend", `<p class="hint">${Object.values(R).map((t) => "• " + t).join("<br>")}<br>
        Прев'ю праворуч — корені з цим гліфом; параметри даху — нижче (повзунки, теж з прев'ю).</p>`);
    } else if (!c.joins.auto.entry && !c.joins.auto.exit && !Ed.get(c.id, "entry") && !Ed.get(c.id, "exit"))
      box.insertAdjacentHTML("beforeend", `<p class="hint">Точки з'єднань рахуються лише для малих українських літер.</p>`);
    for (const Pt of points()) {
      const d = document.createElement("div");
      d.className = "pt" + (Pt.f === active ? " active" : "");
      d.innerHTML = `<div class="row"><span class="name" style="color:${Pt.color}">${label(Pt)}</span>
        <span class="val">${fmt(Ed.get(c.id, Pt.f), c.joins.auto[Pt.f])}</span></div>
        <div class="row"><button data-a="act">Активна</button><button data-a="auto">Авто</button>
        <button data-a="none">Немає</button><button data-a="dir">Напрямок: типовий</button>
        <button data-a="setdir">Додати стрілку</button></div>`;
      d.querySelectorAll("button").forEach((b) => b.onclick = () => action(Pt.f, b.dataset.a));
      box.appendChild(d);
    }
    if (R) {
      box.insertAdjacentHTML("beforeend", `<div class="buttons"><button id="pointsReset">Точки цього варіанта — авто</button></div>`);
      $("pointsReset").onclick = () => { Ed.snapshot(); for (const Pt of POINTS) Ed.set(c.id, Pt.f, undefined); Ed.changed(); };
      return;
    }
    const t = Ed.target(c.id);
    const et = Ed.get(t, "entry_type") || "", ji = Ed.get(t, "joinable_in"), jo = Ed.get(t, "joinable_out");
    box.insertAdjacentHTML("beforeend", `<div class="box">
      <div class="hint">Тип входу й прапорці — для: ${Ed.scope === "key" ? "усіх варіантів символу" : "цього варіанта"}</div>
      <label>Тип входу <select id="entryType"><option value="">авто</option><option value="tail">хвостиком знизу</option>
        <option value="top">зверху</option></select></label><br>
      <label class="chk"><input type="checkbox" id="joinIn"> з'єднувати з попередньою літерою</label>
      <label class="chk"><input type="checkbox" id="joinOut"> з'єднувати з наступною літерою</label></div>
      <div class="buttons"><button id="pointsReset">Усі точки цього варіанта — авто</button></div>
      <div class="rule">Правило літери в config/joins.yaml: ${Object.keys(c.joins.rule).length ? JSON.stringify(c.joins.rule) : "немає (авто)"}</div>`);
    $("entryType").value = et;
    $("joinIn").checked = ji !== false; $("joinOut").checked = jo !== false;
    $("entryType").onchange = (e) => { Ed.snapshot(); Ed.set(t, "entry_type", e.target.value || undefined); Ed.changed(); };
    $("joinIn").onchange = (e) => { Ed.snapshot(); Ed.set(t, "joinable_in", e.target.checked ? undefined : false); Ed.changed(); };
    $("joinOut").onchange = (e) => { Ed.snapshot(); Ed.set(t, "joinable_out", e.target.checked ? undefined : false); Ed.changed(); };
    $("pointsReset").onclick = () => { Ed.snapshot(); for (const Pt of POINTS) Ed.set(c.id, Pt.f, undefined); Ed.changed(); };
  }
  function action(f, a) {
    if (a === "act") { active = f; P.render(); return; }
    Ed.snapshot();
    const p = point(f) || card().joins.auto[f];
    if (a === "auto") Ed.set(card().id, f, undefined);
    if (a === "none") Ed.set(card().id, f, "none");
    if (a === "dir" && p) setPoint(f, p.x, p.y, null);
    if (a === "setdir" && p) setPoint(f, p.x, p.y, p.dir || (f === "exit" ? [0.9, -0.44] : [-0.9, 0.44]));
    active = f; Ed.changed();
  }

  function hit(cx, cy) {
    for (const Pt of points()) { const p = point(Pt.f); if (p && p.dir) { const [tx, ty] = tip(p); if (Math.abs(cx - tx) < 8 && Math.abs(cy - ty) < 8) return { f: Pt.f, part: "dir" }; } }
    for (const Pt of points()) { const p = point(Pt.f); if (!p) continue; const [x, y] = toC(p.x, p.y); if (Math.hypot(cx - x, cy - y) < 12) return { f: Pt.f, part: "pt" }; }
    return null;
  }
  function pos(e) { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; }
  cv.addEventListener("mousedown", (e) => {
    if (!card() || Ed.cropPending(card().id)) return;
    const [cx, cy] = pos(e), h = hit(cx, cy);
    Ed.snapshot();
    if (h) { drag = h; active = h.f; }
    else { const [gx, gy] = toG(cx, cy), p = point(active); setPoint(active, gx, gy, p ? p.dir : null); drag = { f: active, part: "pt" }; Ed.changed(); }
    P.render();
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag || Ed.tab !== "points") return;
    const [cx, cy] = pos(e), p = point(drag.f) || card().joins.auto[drag.f];
    if (drag.part === "pt") { const [gx, gy] = toG(cx, cy); setPoint(drag.f, gx, gy, p ? p.dir : null); }
    else { const [x, y] = toC(p.x, p.y), dx = cx - x, dy = cy - y, n = Math.hypot(dx, dy); if (n > 3) setPoint(drag.f, p.x, p.y, [dx / n, dy / n]); }
    draw(); panel();
  });
  window.addEventListener("mouseup", () => { if (drag) { drag = null; Ed.changed(); } });

  const P = { render() { if (Ed.tab !== "points") return; panel(); draw(); } };
  Ed.tabs.points = P;
})();

// ⑤ Вкладка «Обрізання» (glyphs/cutout.py): рамка гліфа в сирій клітинці, підсилення чорнила (усього гліфа і в
// прямокутниках). Лише для гліфа у фокусі (у кожного варіанта своя клітинка). Правки — у Ed.drafts, прев'ю праворуч.
// Ручні точки з'єднань зсуває сервер під час збереження рамки, тому разом з незбереженими точками цього гліфа
// рамку не міняємо (і навпаки — вкладка «Точки» чекає, доки рамку збережуть).
"use strict";

(() => {
  const POINTS = ["entry", "exit", "entry_top"];
  const cv = $("ccv"), ctx = cv.getContext("2d");
  const imgs = {};
  let view = "scan", mode = "crop", drag = null, scale = 1, ox = 0, oy = 0, imgTimer = null;

  const card = () => (Ed.focus ? Ed.cards[Ed.focus] : null);
  const info = () => { const c = card(); return c && c.crop && c.crop.available ? c.crop : null; };
  const crop = () => { const c = card(); const v = Ed.get(c.id, "crop"); return v ? [...v] : [...info().auto]; };
  const gain = () => { const v = Ed.get(card().id, "gain"); return v === undefined ? 1 : v; };
  const boosts = () => (Ed.get(card().id, "boosts") || []).map((b) => [...b]);
  const pointDrafts = () => { const d = Ed.drafts[card().id] || {}; return POINTS.some((f) => d[f] !== undefined && d[f] !== null); };
  const locked = () => pointDrafts();

  function url() {
    const c = card();
    if (view === "scan") return `/api/cell/${c.id}.png?view=scan`;
    return `/api/cell/${c.id}.png?view=ink&gain=${gain()}&boosts=${encodeURIComponent(JSON.stringify(boosts()))}`;
  }
  function img() {
    const u = url();
    if (!imgs[u]) { imgs[u] = new Image(); imgs[u].onload = () => draw(); imgs[u].src = u; }
    const key = card().id + view, last = img.last || (img.last = {});
    if (imgs[u].complete && imgs[u].naturalWidth) last[key] = imgs[u];
    return last[key] || imgs[u];                 // поки нова картинка вантажиться — попередня цього ж гліфа
  }
  const toC = (x, y) => [ox + x * scale, oy + y * scale];
  const toG = (cx, cy) => [(cx - ox) / scale, (cy - oy) / scale];
  const R = (v) => Math.round(v);

  function setCrop(b) {
    const I = info();
    let [x0, y0, x1, y1] = b.map(R);
    x0 = Math.max(0, Math.min(x0, I.cell_w - 2)); y0 = Math.max(0, Math.min(y0, I.cell_h - 2));
    x1 = Math.max(x0 + 2, Math.min(x1, I.cell_w)); y1 = Math.max(y0 + 2, Math.min(y1, I.cell_h));
    const v = [x0, y0, x1, y1];
    Ed.set(card().id, "crop", JSON.stringify(v) === JSON.stringify(I.auto) ? undefined : v);
  }
  function setBoosts(list) { Ed.set(card().id, "boosts", list.length ? list : undefined); }
  function setGain(g) {
    const [lo, hi] = Ed.cfg.gain_range;
    g = Math.round(Math.max(lo, Math.min(hi, g)) * 1000) / 1000;
    Ed.set(card().id, "gain", g === 1 ? undefined : g);
  }

  // ------------------------------------------------------------ малювання ----
  function rect(b, color, dash, lw) {
    const [x0, y0] = toC(b[0], b[1]), [x1, y1] = toC(b[2], b[3]);
    ctx.setLineDash(dash || []); ctx.strokeStyle = color; ctx.lineWidth = lw || 2;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
    return [x0, y0, x1, y1];
  }
  function draw() {
    ctx.clearRect(0, 0, cv.width, cv.height);
    const c = card(), I = info(); if (!c || !I) return;
    scale = Math.min((cv.width - 20) / I.cell_w, (cv.height - 20) / I.cell_h, 6);
    ox = (cv.width - I.cell_w * scale) / 2; oy = (cv.height - I.cell_h * scale) / 2;
    const im = img();
    if (im && im.complete && im.naturalWidth) { ctx.imageSmoothingEnabled = false; ctx.drawImage(im, ox, oy, I.cell_w * scale, I.cell_h * scale); }
    const by = oy + I.raw_baseline_px * scale;
    ctx.setLineDash([5, 4]); ctx.strokeStyle = "#3b6fd8"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(ox, by); ctx.lineTo(ox + I.cell_w * scale, by); ctx.stroke(); ctx.setLineDash([]);
    rect(I.auto, "#888", [5, 4], 1.5);
    boosts().forEach((b, i) => {
      const [x0, y0] = rect(b, "#f08c00", null, 2);
      ctx.fillStyle = "#f08c00"; ctx.font = "bold 12px system-ui"; ctx.fillText(`${i + 1}: ×${b[4]}`, x0 + 2, y0 - 3);
    });
    const [x0, y0, x1, y1] = rect(crop(), "#d32f2f", null, 2.5);
    ctx.fillStyle = "#d32f2f";
    for (const [x, y] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) ctx.fillRect(x - 4, y - 4, 8, 8);
  }

  // ----------------------------------------------------------------- панель ----
  function num(v, on) {
    const i = document.createElement("input"); i.type = "number"; i.step = "1"; i.value = v;
    i.onchange = () => { Ed.snapshot(); on(+i.value); Ed.changed(); };
    return i;
  }
  function panel() {
    const box = $("cropPanel"); box.innerHTML = "";
    const c = card();
    if (!c) { box.textContent = "Виберіть гліф."; return; }
    const I = info();
    if (!I) { box.innerHTML = `<p class="hint">Цей гліф не з клітинки шаблону — обрізання недоступне.</p>`; return; }
    if (Ed.sel.length > 1) box.insertAdjacentHTML("beforeend", `<p class="hint">Вибрано кілька гліфів: обрізання — для гліфа у фокусі (${c.id}).</p>`);
    if (locked()) {
      box.insertAdjacentHTML("beforeend", `<p class="hint warn">Для цього гліфа є незбережені точки з'єднань.
        Збережіть їх (Ctrl+S) — тоді можна міняти рамку (точки зсунуться під неї самі).</p>`);
      return;
    }
    const b = crop();
    box.insertAdjacentHTML("beforeend", `<div class="box">
      <div class="crow"><b>Тягнути мишею:</b><button data-m="crop">Рамка</button><button data-m="boost">Підсилення (новий прямокутник)</button></div>
      <div class="crow"><b>Показ:</b><button data-v="scan">Скан</button><button data-v="ink">Чорнило з підсиленням</button></div></div>
      <div class="box"><div><b>Рамка</b> <span class="hint">px клітинки ${I.cell_w}×${I.cell_h}; авто: [${I.auto.join(", ")}]
        ${Ed.get(c.id, "crop") ? "" : "· зараз авто"}</span></div><div class="crow" id="cropNums"></div>
        <div class="crow"><button id="cropAuto">Рамка — авто</button><button id="cropInk">Охопити все чорнило</button></div></div>
      <div class="box"><div><b>Підсилення всього гліфа</b> <span class="hint">(1 — як є; бліде чорнило темніше)</span></div>
        <div class="crow"><input type="range" id="gainR"><input type="number" id="gainN"></div></div>
      <div class="box"><div><b>Підсилення в прямокутниках</b> <span class="hint">(множиться на загальне)</span></div>
        <div id="boostList"></div></div>
      <div class="buttons"><button id="cropReset">Скинути обрізання цього варіанта</button></div>`);
    box.querySelectorAll("[data-m]").forEach((x) => { x.classList.toggle("on", x.dataset.m === mode); x.onclick = () => { mode = x.dataset.m; panel(); }; });
    box.querySelectorAll("[data-v]").forEach((x) => { x.classList.toggle("on", x.dataset.v === view); x.onclick = () => { view = x.dataset.v; C.render(); }; });
    const nums = $("cropNums");
    ["x0", "y0", "x1", "y1"].forEach((n, i) => {
      nums.insertAdjacentHTML("beforeend", `<span>${n}</span>`);
      nums.appendChild(num(b[i], (v) => { const nb = crop(); nb[i] = v; setCrop(nb); }));
    });
    $("cropAuto").onclick = () => { Ed.snapshot(); Ed.set(c.id, "crop", undefined); Ed.changed(); };
    $("cropInk").onclick = () => inkBox();
    const [lo, hi] = Ed.cfg.gain_range, st = Ed.cfg.steps.gain[0];
    for (const id of ["gainR", "gainN"]) {
      const e = $(id); e.min = lo; e.max = hi; e.step = st; e.value = gain();
      e.oninput = () => { if (id === "gainR") $("gainN").value = e.value; };
      e.onchange = () => { Ed.snapshot(); setGain(+e.value); Ed.changed(); };
    }
    const list = $("boostList"), bs = boosts();
    if (!bs.length) list.innerHTML = `<p class="hint">Немає. Режим «Підсилення» → протягніть мишею по блідій частині (крапці).</p>`;
    bs.forEach((bb, k) => {
      const row = document.createElement("div"); row.className = "crow";
      row.insertAdjacentHTML("beforeend", `<b>${k + 1}</b>`);
      bb.slice(0, 4).forEach((v, i) => row.appendChild(num(v, (nv) => { const L = boosts(); L[k][i] = nv; setBoosts(L); })));
      row.insertAdjacentHTML("beforeend", `<span>×</span>`);
      const g = num(bb[4], (nv) => { const L = boosts(); const [blo, bhi] = Ed.cfg.boost_range; L[k][4] = Math.max(blo, Math.min(bhi, nv)); setBoosts(L); });
      g.step = "0.1"; row.appendChild(g);
      const del = document.createElement("button"); del.textContent = "✕";
      del.onclick = () => { Ed.snapshot(); const L = boosts(); L.splice(k, 1); setBoosts(L); Ed.changed(); };
      row.appendChild(del); list.appendChild(row);
    });
    $("cropReset").onclick = () => { Ed.snapshot(); for (const f of ["crop", "gain", "boosts"]) Ed.set(c.id, f, undefined); Ed.changed(); };
  }

  // рамка = авто-рамка ∪ прямокутники підсилення (крапка, яку щойно підсилили, потрапляє в гліф) + 2 px
  function inkBox() {
    const I = info(); let [x0, y0, x1, y1] = I.auto;
    for (const b of boosts()) { x0 = Math.min(x0, b[0] - 2); y0 = Math.min(y0, b[1] - 2); x1 = Math.max(x1, b[2] + 2); y1 = Math.max(y1, b[3] + 2); }
    Ed.snapshot(); setCrop([x0, y0, x1, y1]); Ed.changed();
  }

  // ------------------------------------------------------------------- миша ----
  function pos(e) { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; }
  function edgeHit(cx, cy) {
    const [x0, y0] = toC(crop()[0], crop()[1]), [x1, y1] = toC(crop()[2], crop()[3]), t = 7;
    const inY = cy > y0 - t && cy < y1 + t, inX = cx > x0 - t && cx < x1 + t;
    const h = { l: inY && Math.abs(cx - x0) < t, r: inY && Math.abs(cx - x1) < t, t: inX && Math.abs(cy - y0) < t, b: inX && Math.abs(cy - y1) < t };
    return h.l || h.r || h.t || h.b ? h : null;
  }
  cv.addEventListener("mousedown", (e) => {
    const c = card(); if (!c || !info() || locked()) return;
    const [cx, cy] = pos(e), [gx, gy] = toG(cx, cy);
    if (mode === "crop") {
      const h = edgeHit(cx, cy); if (!h) return;
      Ed.snapshot(); drag = { kind: "crop", h };
    } else {
      const k = boosts().findIndex((b) => gx >= b[0] && gx <= b[2] && gy >= b[1] && gy <= b[3]);
      Ed.snapshot();
      if (k >= 0) drag = { kind: "move", k, gx, gy, b0: boosts()[k] };
      else { const L = boosts(); L.push([R(gx), R(gy), R(gx) + 2, R(gy) + 2, 3]); setBoosts(L); drag = { kind: "new", k: L.length - 1, gx, gy }; }
    }
    draw();
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag || Ed.tab !== "crop") return;
    const I = info(), [gx, gy] = toG(...pos(e));
    const cl = (v, hi) => Math.max(0, Math.min(hi, R(v)));
    if (drag.kind === "crop") {
      const b = crop(), h = drag.h;
      if (h.l) b[0] = gx; if (h.r) b[2] = gx; if (h.t) b[1] = gy; if (h.b) b[3] = gy;
      setCrop(b);
    } else {
      const L = boosts();
      if (drag.kind === "new") {
        const x0 = cl(Math.min(drag.gx, gx), I.cell_w - 2), y0 = cl(Math.min(drag.gy, gy), I.cell_h - 2);
        L[drag.k] = [x0, y0, Math.max(x0 + 2, cl(Math.max(drag.gx, gx), I.cell_w)), Math.max(y0 + 2, cl(Math.max(drag.gy, gy), I.cell_h)), L[drag.k][4]];
      } else {
        const b = drag.b0, w = b[2] - b[0], h = b[3] - b[1];
        const x0 = cl(b[0] + gx - drag.gx, I.cell_w - w), y0 = cl(b[1] + gy - drag.gy, I.cell_h - h);
        L[drag.k] = [x0, y0, x0 + w, y0 + h, b[4]];
      }
      setBoosts(L);
    }
    draw();
  });
  window.addEventListener("mouseup", () => { if (drag) { drag = null; Ed.changed(); } });

  const C = {
    render() { if (Ed.tab !== "crop") return; panel(); clearTimeout(imgTimer); imgTimer = setTimeout(draw, 120); draw(); },
  };
  Ed.tabs.crop = C;
})();

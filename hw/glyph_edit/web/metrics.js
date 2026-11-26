// ⑤ Вкладка «Відступи й метрики»: bearing_l / bearing_r (місце біля чорнила), baseline, scale, exclude.
// Працює для одного або багатьох вибраних гліфів (Shift/Ctrl+клік у списку); правки — у Ed.drafts.
"use strict";

(() => {
  const FIELDS = [
    { f: "bearing_l", name: "Місце зліва", unit: "кроку", step: "bearing", key: "q", code: "KeyQ", def: 0 },
    { f: "bearing_r", name: "Місце справа", unit: "кроку", step: "bearing", key: "w", code: "KeyW", def: 0 },
    { f: "baseline", name: "Базова лінія (+ вище)", unit: "кроку", step: "baseline", key: "e", code: "KeyE", def: 0 },
    { f: "scale", name: "Масштаб", unit: "×", step: "scale", key: "r", code: "KeyR", def: 1 },
  ];
  const cv = $("mcv"), ctx = cv.getContext("2d");
  const imgs = {};
  let active = "bearing_l", drag = null, view = null;

  const fmt = (v, d = 3) => (v === undefined ? "—" : (+v).toFixed(d));
  const round = (v) => Math.round(v * 10000) / 10000;
  const isBearing = (f) => f === "bearing_l" || f === "bearing_r";

  function img(gid) {
    if (!imgs[gid]) { imgs[gid] = new Image(); imgs[gid].onload = () => M.render(); imgs[gid].src = `/api/img/${gid}.png?axis=0`; }
    return imgs[gid];
  }
  function limit(f, v) {
    const c = Ed.cfg;
    if (isBearing(f)) return Math.max(-c.bearing_limit, Math.min(c.bearing_limit, v));
    if (f === "baseline") return Math.max(-c.baseline_limit, Math.min(c.baseline_limit, v));
    return Math.max(c.scale_range[0], Math.min(c.scale_range[1], v));
  }
  // значення, від якого рахується зміна, якщо на цьому шарі поля ще немає
  function startValue(t, f) {
    const v = Ed.get(t, f);
    if (v !== undefined) return v;
    if (isBearing(f) && Ed.scope === "variant") return Ed.effBearing(t, f);   // варіант перекриває символ
    return FIELDS.find((x) => x.f === f).def;
  }
  function adjust(f, d, snap = true) {
    if (!Ed.sel.length) return;
    if (snap) Ed.snapshot();
    for (const t of Ed.targets()) Ed.set(t, f, round(limit(f, startValue(t, f) + d)));
    Ed.changed();
  }
  function setAbs(f, v) {
    Ed.snapshot();
    for (const t of Ed.targets()) Ed.set(t, f, v === null ? undefined : round(limit(f, v)));
    Ed.changed();
  }

  // ------------------------------------------------------------ панель ----
  function renderPanel() {
    const box = $("mfields"); box.innerHTML = "";
    const ts = Ed.targets(), n = Ed.sel.length;
    for (const F of FIELDS) {
      const vals = ts.map((t) => Ed.get(t, F.f));
      const same = vals.every((v) => JSON.stringify(v) === JSON.stringify(vals[0]));
      const layer = !n ? "—" : same ? (vals[0] === undefined ? (Ed.scope === "variant" ? "успадковано" : "авто") : fmt(vals[0])) : "різні";
      const effs = Ed.sel.map((g) => F.f === "baseline" ? Ed.effBaseline(g) : F.f === "scale" ? Ed.effScale(g) : Ed.effBearing(g, F.f));
      const lo = Math.min(...effs), hi = Math.max(...effs);
      const eff = !n ? "" : lo === hi ? `діє: ${fmt(lo)}` : `діє: ${fmt(lo)} … ${fmt(hi)}`;
      const st = Ed.cfg.steps[F.step];
      const d = document.createElement("div");
      d.className = "field" + (F.f === active ? " active" : "");
      d.innerHTML = `<div class="row"><span class="name">${F.name} <span class="hint">(${F.key.toUpperCase()})</span></span>
        <input type="number" step="${st[0]}" value="${same && vals[0] !== undefined ? vals[0] : ""}" placeholder="${layer}">
        <button data-d="${-st[1]}">−−</button><button data-d="${-st[0]}">−</button>
        <button data-d="${st[0]}">+</button><button data-d="${st[1]}">++</button>
        <button data-x="1" title="прибрати правку на цьому шарі">×</button></div>
        <div class="eff">${F.unit} · шар (${Ed.scope === "variant" ? "варіант" : "символ"}): ${layer} · ${eff}</div>`;
      d.onclick = () => { if (active !== F.f) { active = F.f; renderPanel(); } };
      d.querySelector("input").onchange = (e) => setAbs(F.f, e.target.value === "" ? null : +e.target.value);
      d.querySelectorAll("button[data-d]").forEach((b) => b.onclick = (e) => { e.stopPropagation(); active = F.f; adjust(F.f, +b.dataset.d); });
      d.querySelector("button[data-x]").onclick = (e) => { e.stopPropagation(); setAbs(F.f, null); };
      box.appendChild(d);
    }
    const ex = ts.map((t) => !!Ed.get(t, "exclude"));
    const cb = $("excl");
    cb.checked = ex.length > 0 && ex.every(Boolean);
    cb.indeterminate = ex.some(Boolean) && !ex.every(Boolean);
    const fileEx = Ed.sel.filter((g) => Ed.byId[g].excluded_file);
    $("exclNote").textContent = fileEx.length ? `виключено файлом glyphs/exclude.txt (тут не змінюється): ${fileEx.join(", ")}` : "";
  }
  $("excl").onchange = (e) => { Ed.snapshot(); for (const t of Ed.targets()) Ed.set(t, "exclude", e.target.checked ? true : undefined); Ed.changed(); };
  $("resetMetrics").onclick = () => {
    Ed.snapshot();
    for (const t of Ed.targets()) for (const f of ["bearing_l", "bearing_r", "baseline", "scale", "exclude"]) Ed.set(t, f, undefined);
    Ed.changed();
  };

  // ----------------------------------------------------- малювання гліфа ----
  // геометрія гліфа в px кропу: межі чорнила, межі місця (bearing), базова лінія
  function geom(gid) {
    const c = Ed.cards[gid]; if (!c) return null;
    const b = c.bearings, m = c.metrics, s = Ed.effScale(gid);
    const stepEff = m.raw_step_px / s;
    return {
      c, contour: b.contour || [],
      inkL: b.ink_left_px, inkR: b.ink_right_px,
      xL: b.ink_left_px - Ed.effBearing(gid, "bearing_l") * stepEff,
      xR: b.ink_right_px + Ed.effBearing(gid, "bearing_r") * stepEff,
      rawBase: m.raw_baseline_px, base: m.raw_baseline_px + Ed.effBaseline(gid) * m.raw_step_px, stepEff,
    };
  }
  function drawGlyph(g2, gid, W, H, pad, big) {
    const G = geom(gid); if (!G) return null;
    const { c } = G;
    const minX = Math.min(0, G.xL), maxX = Math.max(c.w, G.xR);
    const sc = Math.min((W - 2 * pad) / (maxX - minX), (H - 2 * pad) / c.h, big ? 9 : 4);
    const ox = (W - (maxX - minX) * sc) / 2 - minX * sc, oy = (H - c.h * sc) / 2;
    const X = (x) => ox + x * sc, Y = (y) => oy + y * sc;
    g2.clearRect(0, 0, W, H);
    if (Ed.effExcluded(gid)) { g2.fillStyle = "#fdecea"; g2.fillRect(0, 0, W, H); }
    const im = img(gid);
    if (im.complete && im.naturalWidth) { g2.imageSmoothingEnabled = !big; g2.drawImage(im, X(0), Y(0), c.w * sc, c.h * sc); }
    // контур чорнила
    g2.strokeStyle = "#f2a33a"; g2.lineWidth = big ? 1.5 : 1;
    for (const side of [2, 3]) {                // сходинка по смугах; між несуміжними смугами — розрив
      g2.beginPath();
      let prev = null;
      for (const r of G.contour) {
        const x = X(r[side]), adj = prev && Math.abs(prev[0] - r[1]) < 0.6;
        if (adj) g2.lineTo(x, Y(r[1])); else g2.moveTo(x, Y(r[1]));
        g2.lineTo(x, Y(r[0]));
        prev = r;
      }
      g2.stroke();
    }
    // базові лінії: сира (пунктир) і з правкою
    g2.setLineDash([4, 4]); g2.strokeStyle = "#9aa"; g2.lineWidth = 1;
    g2.beginPath(); g2.moveTo(0, Y(G.rawBase)); g2.lineTo(W, Y(G.rawBase)); g2.stroke(); g2.setLineDash([]);
    g2.strokeStyle = "#3b6fd8"; g2.lineWidth = big ? 2 : 1.2;
    g2.beginPath(); g2.moveTo(0, Y(G.base)); g2.lineTo(W, Y(G.base)); g2.stroke();
    // межі місця (bearing) і межі чорнила
    for (const [x, ink, col] of [[G.xL, G.inkL, "#1a9a3a"], [G.xR, G.inkR, "#d32f2f"]]) {
      g2.strokeStyle = col; g2.lineWidth = big ? 2.5 : 1.5;
      g2.beginPath(); g2.moveTo(X(x), 0); g2.lineTo(X(x), H); g2.stroke();
      if (Math.abs(x - ink) > 0.3) { g2.fillStyle = col + "22"; g2.fillRect(Math.min(X(x), X(ink)), 0, Math.abs(X(x) - X(ink)), H); }
    }
    return { X, Y, sc, G };
  }

  function renderCanvas() {
    const tiles = $("tiles"); tiles.innerHTML = "";
    ctx.clearRect(0, 0, cv.width, cv.height);
    view = null;
    if (!Ed.focus) return;
    view = drawGlyph(ctx, Ed.focus, cv.width, cv.height, 30, true);
    if (view) {
      ctx.fillStyle = "#333"; ctx.font = "13px system-ui";
      ctx.fillText(`зліва ${fmt(Ed.effBearing(Ed.focus, "bearing_l"))}   справа ${fmt(Ed.effBearing(Ed.focus, "bearing_r"))}   ` +
        `база ${fmt(Ed.effBaseline(Ed.focus))}   масштаб ${fmt(Ed.effScale(Ed.focus), 2)}`, 8, 18);
    }
    if (Ed.sel.length > 1) {
      for (const gid of Ed.sel.slice(0, 80)) {
        const wrap = document.createElement("div");
        const c = document.createElement("canvas"); c.width = 160; c.height = 130;
        if (gid === Ed.focus) c.style.outline = "2px solid #f2a33a";
        c.onclick = () => { Ed.focus = gid; Ed.selectionChanged(); };
        drawGlyph(c.getContext("2d"), gid, c.width, c.height, 8, false);
        const t = document.createElement("div"); t.className = "t"; t.textContent = Ed.title(gid).replace(/\(.*\)/, "");
        wrap.append(c, t); tiles.appendChild(wrap);
      }
    }
  }

  // ----------------------------------------------------------- миша ----
  function pos(e) { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; }
  cv.addEventListener("mousedown", (e) => {
    if (!view) return;
    const [x, y] = pos(e), { X, Y, G } = view;
    const cands = [["bearing_l", Math.abs(x - X(G.xL))], ["bearing_r", Math.abs(x - X(G.xR))], ["baseline", Math.abs(y - Y(G.base))]];
    cands.sort((a, b) => a[1] - b[1]);
    if (cands[0][1] > 10) return;
    drag = cands[0][0]; active = drag; Ed.snapshot();
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag || !view) return;
    const [x, y] = pos(e), { sc, G } = view, gid = Ed.focus;
    let d;
    if (drag === "bearing_l") d = (view.X(G.xL) - x) / sc / G.stepEff;
    else if (drag === "bearing_r") d = (x - view.X(G.xR)) / sc / G.stepEff;
    else d = (y - view.Y(G.base)) / sc / Ed.cards[gid].metrics.raw_step_px;
    if (Math.abs(d) < 1e-4) return;
    adjust(drag, d, false);                     // та сама зміна — для всіх вибраних
  });
  window.addEventListener("mouseup", () => { drag = null; });

  const M = {
    render() { if (Ed.tab !== "metrics") return; renderPanel(); renderCanvas(); },
    onKey(e) {
      const F = FIELDS.find((x) => x.code === e.code);       // фізична клавіша — і в українській розкладці (Й/Ц/У/К)
      if (F && !e.ctrlKey && !e.metaKey) { active = F.f; renderPanel(); return; }
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const st = Ed.cfg.steps[FIELDS.find((x) => x.f === active).step];
        adjust(active, (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? st[1] : st[0]));
      }
    },
  };
  Ed.tabs.metrics = M;
})();

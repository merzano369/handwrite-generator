// ⑤ Вкладка «Відступи й метрики»: bearing_l / bearing_r (місце біля чорнила), baseline, top (верхня межа),
// scale, exclude. Працює для одного або багатьох вибраних гліфів (Shift/Ctrl+клік у списку); правки — у Ed.drafts.
//
// Кожне поле — описувач (клас нижче): межі, ефективне значення, від чого рахувати зміну, чи є в нього лінія
// на картці і як рух миші переводиться в зміну значення. Панель, клавіші, миша й малювання працюють лише через
// цей інтерфейс, тож нове поле = новий описувач у FIELDS.
"use strict";

(() => {
  const fmt = (v, d = 3) => (v === undefined || v === null || Number.isNaN(v) ? "—" : (+v).toFixed(d));
  const round = (v) => Math.round(v * 10000) / 10000;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  // ------------------------------------------------------ геометрія гліфа ----
  // px кропу: межі чорнила, межі місця (bearing), базова лінія, крок з урахуванням масштабу, верхня межа
  function geom(gid) {
    const c = Ed.cards[gid]; if (!c) return null;
    const b = c.bearings, m = c.metrics, s = Ed.effScale(gid);
    const stepEff = m.raw_step_px / s;
    const G = {
      gid, c, contour: b.contour || [], stepEff,
      inkL: b.ink_left_px, inkR: b.ink_right_px,
      rawBase: m.raw_baseline_px, base: m.raw_baseline_px + Ed.effBaseline(gid) * m.raw_step_px,
    };
    G.xL = G.inkL - Ed.effBearing(gid, "bearing_l") * stepEff;
    G.xR = G.inkR + Ed.effBearing(gid, "bearing_r") * stepEff;
    return G;
  }

  // ------------------------------------------------------- описувачі полів ----
  class Field {
    constructor(o) { Object.assign(this, o); }       // f, name, unit, step, key, code
    steps() { return Ed.cfg.steps[this.step]; }
    range() { return [-Infinity, Infinity]; }
    limit(v) { const [lo, hi] = this.range(); return clamp(v, lo, hi); }
    eff(gid) { return this.def; }                    // значення, яке діє для гліфа (як у генераторі)
    note(gid) { return ""; }                         // пояснення до ефективного значення (напр. «авто»)
    // значення, від якого рахується зміна, якщо на цьому шарі поля ще немає
    start(t) { const v = Ed.get(t, this.f); return v !== undefined ? v : this.def; }
    // лінія на картці: axis "x" | "y", pos(G) — координата в px кропу; null — лінії немає
    axis = null;
    pos(G) { return null; }
    // рух лінії на dpx px кропу (у бік збільшення координати) → зміна значення
    delta(G, dpx) { return 0; }
    draw(g2, G, T, big) {}
  }

  class BearingField extends Field {
    axis = "x"; def = 0;
    range() { const l = Ed.cfg.bearing_limit; return [-l, l]; }
    eff(gid) { return Ed.effBearing(gid, this.f); }
    start(t) {
      const v = Ed.get(t, this.f);
      if (v !== undefined) return v;
      return Ed.scope === "variant" ? Ed.effBearing(t, this.f) : this.def;    // варіант перекриває символ
    }
    pos(G) { return this.side < 0 ? G.xL : G.xR; }
    delta(G, dpx) { return this.side * dpx / G.stepEff; }   // ліва межа: рух ліворуч — більше місця
    draw(g2, G, T, big) {
      const x = this.pos(G), ink = this.side < 0 ? G.inkL : G.inkR;
      g2.strokeStyle = this.color; g2.lineWidth = big ? 2.5 : 1.5;
      g2.beginPath(); g2.moveTo(T.X(x), 0); g2.lineTo(T.X(x), T.H); g2.stroke();
      if (Math.abs(x - ink) > 0.3) {
        g2.fillStyle = this.color + "22";
        g2.fillRect(Math.min(T.X(x), T.X(ink)), 0, Math.abs(T.X(x) - T.X(ink)), T.H);
      }
    }
  }

  class BaselineField extends Field {
    axis = "y"; def = 0;
    range() { const l = Ed.cfg.baseline_limit; return [-l, l]; }
    eff(gid) { return Ed.effBaseline(gid); }
    pos(G) { return G.base; }
    delta(G, dpx) { return dpx / G.c.metrics.raw_step_px; }   // лінія нижче — гліф стоїть вище
    draw(g2, G, T, big) {
      g2.setLineDash([4, 4]); g2.strokeStyle = "#9aa"; g2.lineWidth = 1;          // сира базова лінія
      g2.beginPath(); g2.moveTo(0, T.Y(G.rawBase)); g2.lineTo(T.W, T.Y(G.rawBase)); g2.stroke(); g2.setLineDash([]);
      g2.strokeStyle = this.color; g2.lineWidth = big ? 2 : 1.2;
      g2.beginPath(); g2.moveTo(0, T.Y(G.base)); g2.lineTo(T.W, T.Y(G.base)); g2.stroke();
    }
  }

  // Верхня межа: висота над базовою лінією в кроках. Без ручного значення — авто (верх чорнила), тому авто
  // рухається разом із baseline/scale, а ручне значення лишається на своїй висоті над базовою лінією.
  class TopField extends Field {
    axis = "y";
    range() { return Ed.cfg.top_range; }
    auto(gid) {
      const G = geom(gid), y = G && G.c.top.ink_top_px;
      return y === null || y === undefined ? undefined : (G.base - y) / G.stepEff;
    }
    manual(gid) { const v = Ed.get(gid, this.f); return v !== undefined ? v : Ed.get(Ed.keyOf(gid), this.f); }
    eff(gid) { const v = this.manual(gid); return v !== undefined ? v : this.auto(gid); }
    note(gid) { return this.manual(gid) === undefined ? " (авто)" : ""; }
    start(t) {
      const v = Ed.get(t, this.f);
      if (v !== undefined) return v;
      // ціль-символ без значення — від гліфа цього символу у фокусі (або першого вибраного)
      const gid = Ed.cards[t] ? t : (Ed.focus && Ed.keyOf(Ed.focus) === t ? Ed.focus : Ed.sel.find((g) => Ed.keyOf(g) === t));
      return this.eff(gid);
    }
    pos(G) { const v = this.eff(G.gid); return v === undefined ? null : G.base - v * G.stepEff; }
    delta(G, dpx) { return -dpx / G.stepEff; }               // лінія вище — більша висота
    draw(g2, G, T, big) {
      const y = this.pos(G); if (y === null) return;
      const auto = this.manual(G.gid) === undefined;
      g2.strokeStyle = this.color; g2.lineWidth = big ? 2 : 1.2;
      if (auto) g2.setLineDash([7, 5]);
      g2.beginPath(); g2.moveTo(0, T.Y(y)); g2.lineTo(T.W, T.Y(y)); g2.stroke(); g2.setLineDash([]);
      if (big) {
        g2.fillStyle = this.color; g2.font = "12px system-ui";
        g2.fillText(auto ? "верх (авто)" : "верх", 6, T.Y(y) - 4);
      }
    }
  }

  class ScaleField extends Field {
    def = 1;
    range() { return Ed.cfg.scale_range; }
    eff(gid) { return Ed.effScale(gid); }
  }

  const FIELDS = [
    new BearingField({ f: "bearing_l", name: "Місце зліва", unit: "кроку", step: "bearing", key: "q", code: "KeyQ", side: -1, color: "#1a9a3a" }),
    new BearingField({ f: "bearing_r", name: "Місце справа", unit: "кроку", step: "bearing", key: "w", code: "KeyW", side: 1, color: "#d32f2f" }),
    new BaselineField({ f: "baseline", name: "Базова лінія (+ вище)", unit: "кроку", step: "baseline", key: "e", code: "KeyE", color: "#3b6fd8" }),
    new ScaleField({ f: "scale", name: "Масштаб", unit: "×", step: "scale", key: "r", code: "KeyR" }),
    new TopField({ f: "top", name: "Верхня межа (над базовою)", unit: "кроку", step: "top", key: "t", code: "KeyT", color: "#8e44ad" }),
  ];
  const byF = Object.fromEntries(FIELDS.map((F) => [F.f, F]));
  const LINES = FIELDS.filter((F) => F.axis);

  const cv = $("mcv"), ctx = cv.getContext("2d");
  const imgs = {};
  let active = "bearing_l", drag = null, view = null;

  function img(gid) {
    const k = gid + "@" + Ed.imgVer;
    if (!imgs[k]) { imgs[k] = new Image(); imgs[k].onload = () => M.render(); imgs[k].src = `/api/img/${gid}.png?axis=0&v=${Ed.imgVer}`; }
    return imgs[k];
  }
  function adjust(F, d, snap = true) {
    if (!Ed.sel.length) return;
    if (snap) Ed.snapshot();
    for (const t of Ed.targets()) {
      const s = F.start(t);
      if (s === undefined || s === null) continue;            // напр. верхня межа гліфа без чорнила
      Ed.set(t, F.f, round(F.limit(s + d)));
    }
    Ed.changed();
  }
  function setAbs(F, v) {
    Ed.snapshot();
    for (const t of Ed.targets()) Ed.set(t, F.f, v === null ? undefined : round(F.limit(v)));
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
      const effs = Ed.sel.map((g) => F.eff(g)).filter((v) => v !== undefined && v !== null);
      const lo = Math.min(...effs), hi = Math.max(...effs);
      const notes = [...new Set(Ed.sel.map((g) => F.note(g)))];
      const eff = !effs.length ? "" : (lo === hi ? `діє: ${fmt(lo)}` : `діє: ${fmt(lo)} … ${fmt(hi)}`) + (notes.length === 1 ? notes[0] : "");
      const st = F.steps();
      const d = document.createElement("div");
      d.className = "field" + (F.f === active ? " active" : "");
      d.innerHTML = `<div class="row"><span class="name">${F.color ? `<span class="sw" style="background:${F.color}"></span>` : ""}${F.name} <span class="hint">(${F.key.toUpperCase()})</span></span>
        <input type="number" step="${st[0]}" value="${same && vals[0] !== undefined ? vals[0] : ""}" placeholder="${layer}">
        <button data-d="${-st[1]}">−−</button><button data-d="${-st[0]}">−</button>
        <button data-d="${st[0]}">+</button><button data-d="${st[1]}">++</button>
        <button data-x="1" title="прибрати правку на цьому шарі">×</button></div>
        <div class="eff">${F.unit} · шар (${Ed.scope === "variant" ? "варіант" : "символ"}): ${layer} · ${eff}</div>`;
      d.onclick = () => { if (active !== F.f) { active = F.f; renderPanel(); } };
      d.querySelector("input").onchange = (e) => setAbs(F, e.target.value === "" ? null : +e.target.value);
      d.querySelectorAll("button[data-d]").forEach((b) => b.onclick = (e) => { e.stopPropagation(); active = F.f; adjust(F, +b.dataset.d); });
      d.querySelector("button[data-x]").onclick = (e) => { e.stopPropagation(); setAbs(F, null); };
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
    for (const t of Ed.targets()) for (const f of [...FIELDS.map((F) => F.f), "exclude"]) Ed.set(t, f, undefined);
    Ed.changed();
  };

  // ----------------------------------------------------- малювання гліфа ----
  function drawGlyph(g2, gid, W, H, pad, big) {
    const G = geom(gid); if (!G) return null;
    const { c } = G;
    const ys = [0, c.h, ...LINES.filter((F) => F.axis === "y").map((F) => F.pos(G)).filter((y) => y !== null)];
    const minX = Math.min(0, G.xL), maxX = Math.max(c.w, G.xR);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const sc = Math.min((W - 2 * pad) / (maxX - minX), (H - 2 * pad) / (maxY - minY), big ? 9 : 4);
    const ox = (W - (maxX - minX) * sc) / 2 - minX * sc, oy = (H - (maxY - minY) * sc) / 2 - minY * sc;
    const T = { X: (x) => ox + x * sc, Y: (y) => oy + y * sc, sc, W, H };
    g2.clearRect(0, 0, W, H);
    if (Ed.effExcluded(gid)) { g2.fillStyle = "#fdecea"; g2.fillRect(0, 0, W, H); }
    const im = img(gid);
    if (im.complete && im.naturalWidth) { g2.imageSmoothingEnabled = !big; g2.drawImage(im, T.X(0), T.Y(0), c.w * sc, c.h * sc); }
    // контур чорнила
    g2.strokeStyle = "#f2a33a"; g2.lineWidth = big ? 1.5 : 1;
    for (const side of [2, 3]) {                // сходинка по смугах; між несуміжними смугами — розрив
      g2.beginPath();
      let prev = null;
      for (const r of G.contour) {
        const x = T.X(r[side]), adj = prev && Math.abs(prev[0] - r[1]) < 0.6;
        if (adj) g2.lineTo(x, T.Y(r[1])); else g2.moveTo(x, T.Y(r[1]));
        g2.lineTo(x, T.Y(r[0]));
        prev = r;
      }
      g2.stroke();
    }
    for (const F of LINES) F.draw(g2, G, T, big);
    return { ...T, G };
  }

  function renderCanvas() {
    const tiles = $("tiles"); tiles.innerHTML = "";
    ctx.clearRect(0, 0, cv.width, cv.height);
    view = null;
    if (!Ed.focus) return;
    view = drawGlyph(ctx, Ed.focus, cv.width, cv.height, 30, true);
    if (view) {
      ctx.fillStyle = "#333"; ctx.font = "13px system-ui";
      const g = Ed.focus, v = (f, d) => fmt(byF[f].eff(g), d);
      ctx.fillText(`зліва ${v("bearing_l")}   справа ${v("bearing_r")}   база ${v("baseline")}   ` +
        `верх ${v("top")}${byF.top.note(g)}   масштаб ${v("scale", 2)}`, 8, 18);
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
  // Хапається найближча лінія (до 10 px екрана); рух миші → та сама зміна для всіх вибраних.
  function pos(e) { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; }
  function screen(F) { const p = F.pos(view.G); return p === null ? null : F.axis === "x" ? view.X(p) : view.Y(p); }
  cv.addEventListener("mousedown", (e) => {
    if (!view) return;
    const [x, y] = pos(e);
    const cands = LINES.map((F) => [F, screen(F)]).filter(([, s]) => s !== null)
      .map(([F, s]) => [F, Math.abs((F.axis === "x" ? x : y) - s)]);
    cands.sort((a, b) => a[1] - b[1]);
    if (!cands.length || cands[0][1] > 10) return;
    drag = cands[0][0]; active = drag.f; Ed.snapshot();
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag || !view) return;
    const [x, y] = pos(e), s = screen(drag);
    if (s === null) return;
    const d = drag.delta(view.G, ((drag.axis === "x" ? x : y) - s) / view.sc);
    if (Math.abs(d) < 1e-4) return;
    adjust(drag, d, false);
  });
  window.addEventListener("mouseup", () => { drag = null; });

  const M = {
    fields: byF,                                             // для тестів у браузері та інших вкладок
    render() { if (Ed.tab !== "metrics") return; renderPanel(); renderCanvas(); },
    onKey(e) {
      const F = FIELDS.find((x) => x.code === e.code);       // фізична клавіша — і в українській розкладці (Й/Ц/У/К/Е)
      if (F && !e.ctrlKey && !e.metaKey) { active = F.f; renderPanel(); }
    },
  };
  Ed.tabs.metrics = M;
})();

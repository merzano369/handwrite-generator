// ⑤ Редактор гліфів — спільна частина: список і виділення, чернетка змін, скасування, прев'ю, збереження.
// Вкладки (metrics.js, points.js; вкладки параметрів — paramtab.js) реєструються в Ed.tabs і працюють лише
// через API нижче. Елементи сторінки з data-tab-for="id1 id2" видно лише на цих вкладках.
// Параметри модулів (params.js; напр. дах кореня) — окрема чернетка Ed.paramDrafts, у прев'ю й збереженні разом.
"use strict";

const $ = (id) => document.getElementById(id);

const Ed = {
  cfg: null,
  list: [], byId: {}, visible: [],
  sel: [], anchor: null, focus: null,          // виділені id; опорний для Shift; гліф у фокусі
  cards: {},                                   // id → картка з сервера (збережений стан)
  drafts: {},                                  // ціль → {поле: значення | null}  (null — прибрати поле)
  params: [],                                  // групи параметрів модулів з сервера (збережені значення)
  paramDrafts: {},                             // група → {ключ: число}  (незаписані значення)
  undo: [], redo: [],
  imgVer: 0,                                   // версія картинок гліфів (після збереження рамки — нові)
  tab: "metrics", scope: "variant",
  tabs: {},

  // ------------------------------------------------------------ сервер ----
  async api(path, body) {
    const r = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) { let e; try { e = (await r.json()).error; } catch { e = r.statusText; } throw new Error(e); }
    return r;
  },
  status(msg, cls = "") { const s = $("status"); s.textContent = msg; s.className = "status " + cls; },

  // -------------------------------------------------------- значення ----
  // збережене значення поля на шарі (ціль — id варіанта або символ)
  saved(target, field) {
    const c = this.cards[target];
    if (c) return c.layers.variant[field];
    const any = Object.values(this.cards).find((x) => x.key === target);
    return any ? any.layers.key[field] : undefined;
  },
  get(target, field) {
    const d = this.drafts[target];
    if (d && field in d) return d[field] === null ? undefined : d[field];
    return this.saved(target, field);
  },
  set(target, field, value) {                // value undefined/null — прибрати (повернути авто/успадковане)
    const d = this.drafts[target] || (this.drafts[target] = {});
    const v = value === undefined ? null : value;
    const sv = this.saved(target, field);
    if ((v === null && sv === undefined) || (v !== null && JSON.stringify(v) === JSON.stringify(sv))) delete d[field];
    else d[field] = v;
    if (!Object.keys(d).length) delete this.drafts[target];
  },
  state() { return JSON.stringify({ d: this.drafts, p: this.paramDrafts }); },
  restore(st) { const o = JSON.parse(st); this.drafts = o.d; this.paramDrafts = o.p; },
  snapshot() { this.undo.push(this.state()); if (this.undo.length > 300) this.undo.shift(); this.redo = []; },
  doUndo() { if (!this.undo.length) return; this.redo.push(this.state()); this.restore(this.undo.pop()); this.changed(); },
  doRedo() { if (!this.redo.length) return; this.undo.push(this.state()); this.restore(this.redo.pop()); this.changed(); },
  dirtyCount() {
    const n = (o) => Object.values(o).reduce((k, d) => k + Object.keys(d).length, 0);
    return n(this.drafts) + n(this.paramDrafts);
  },

  // ------------------------------------------------ параметри модулів ----
  group(id) { return this.params.find((g) => g.id === id); },
  savedParam(id, key) { const g = this.group(id); const p = g && g.params.find((x) => x.key === key); return p ? p.value : undefined; },
  getParam(id, key) { const d = this.paramDrafts[id]; return d && key in d ? d[key] : this.savedParam(id, key); },
  setParam(id, key, value) {                 // value undefined — повернути збережене
    const d = this.paramDrafts[id] || (this.paramDrafts[id] = {});
    if (value === undefined || JSON.stringify(value) === JSON.stringify(this.savedParam(id, key))) delete d[key];
    else d[key] = value;                     // число або пара [від, до]
    if (!Object.keys(d).length) delete this.paramDrafts[id];
  },
  async loadParams() { this.params = await (await this.api("/api/params")).json(); },

  // ефективні значення (як у генераторі: варіант перекриває символ; baseline додається; scale множиться)
  keyOf(gid) { return this.byId[gid].key; },
  effBearing(gid, f) { const v = this.get(gid, f); if (v !== undefined) return v; const k = this.get(this.keyOf(gid), f); return k !== undefined ? k : 0; },
  effBaseline(gid) { return (this.get(this.keyOf(gid), "baseline") || 0) + (this.get(gid, "baseline") || 0); },
  effScale(gid) { return (this.get(this.keyOf(gid), "scale") || 1) * (this.get(gid, "scale") || 1); },
  effExcluded(gid) { return !!(this.byId[gid].excluded_file || this.get(this.keyOf(gid), "exclude") || this.get(gid, "exclude")); },
  // ціль правки для гліфа за областю (варіант або весь символ)
  target(gid) { return this.scope === "key" ? this.keyOf(gid) : gid; },
  targets() { return [...new Set(this.sel.map((g) => this.target(g)))]; },

  // ------------------------------------------------------- список ----
  async loadList() {
    this.list = await (await this.api("/api/glyphs")).json();
    this.byId = Object.fromEntries(this.list.map((x) => [x.id, x]));
    this.renderGrid();
  },
  renderGrid() {
    const q = $("filter").value.trim().toLowerCase(), cls = $("clsFilter").value;
    const onlyMan = $("onlyManual").checked, showEx = $("showExcluded").checked;
    const g = $("grid"); g.innerHTML = "";
    this.visible = [];
    for (const it of this.list) {
      if (q && !it.key.toLowerCase().includes(q) && !it.id.toLowerCase().includes(q)) continue;
      if (cls && it.cls !== cls) continue;
      const draft = !!(this.drafts[it.id] || this.drafts[it.key]);
      if (onlyMan && !it.manual.length && !it.manual_key.length && !draft) continue;
      if (!showEx && it.excluded) continue;
      this.visible.push(it.id);
      const d = document.createElement("div");
      d.className = "cell" + (this.sel.includes(it.id) ? " sel" : "") + (this.focus === it.id ? " focus" : "") +
        (it.excluded ? " excl" : "");
      d.title = `${it.id}` + (it.manual.length ? `\nправки варіанта: ${it.manual.join(", ")}` : "") +
        (it.manual_key.length ? `\nправки символу: ${it.manual_key.join(", ")}` : "");
      const label = it.key.startsWith("w:") ? it.key.slice(2) : it.key;
      d.innerHTML = `<img src="/api/img/${it.id}.png?axis=0&v=${this.imgVer}" loading="lazy"><div class="lbl">${label} · v${it.variant}</div>` +
        (it.manual.length ? `<span class="b man">✎</span>` : "") + (it.manual_key.length ? `<span class="b mank">✎</span>` : "") +
        (it.excluded ? `<span class="b ex">⊘</span>` : "") + (draft ? `<span class="b dr">●</span>` : "");
      d.onclick = (e) => this.click(it.id, e);
      g.appendChild(d);
    }
    $("selN").textContent = this.sel.length;
  },

  // ------------------------------------------------------ виділення ----
  async click(id, e) {
    if (e.shiftKey && this.anchor && this.visible.includes(this.anchor)) {
      const a = this.visible.indexOf(this.anchor), b = this.visible.indexOf(id);
      const range = this.visible.slice(Math.min(a, b), Math.max(a, b) + 1);
      this.sel = e.ctrlKey || e.metaKey ? [...new Set([...this.sel, ...range])] : range;
    } else if (e.ctrlKey || e.metaKey) {
      this.sel = this.sel.includes(id) ? this.sel.filter((x) => x !== id) : [...this.sel, id];
      this.anchor = id;
    } else {
      this.sel = [id];
      this.anchor = id;
    }
    this.focus = this.sel.includes(id) ? id : this.sel[0] || null;
    await this.selectionChanged();
  },
  async setSelection(ids) { this.sel = ids; this.focus = ids[0] || null; this.anchor = ids[0] || null; await this.selectionChanged(); },
  // Перехід стрілками по видимих гліфах: ←/→ — сусідній, ↑/↓ — рядок сітки вище/нижче.
  // Shift — розширити виділення від опорного гліфа (як Shift+клік).
  gridCols() { return getComputedStyle($("grid")).gridTemplateColumns.split(" ").filter(Boolean).length || 1; },
  async move(delta, extend = false) {
    const v = this.visible;
    if (!v.length) return;
    const cur = v.indexOf(this.focus);
    const id = v[cur < 0 ? 0 : Math.max(0, Math.min(v.length - 1, cur + delta))];
    if (id === this.focus && this.sel.length === 1) return;
    if (extend && this.anchor && v.includes(this.anchor)) {
      const a = v.indexOf(this.anchor), b = v.indexOf(id);
      this.sel = v.slice(Math.min(a, b), Math.max(a, b) + 1);
    } else {
      this.sel = [id];
      this.anchor = id;
    }
    this.focus = id;
    await this.selectionChanged();
    const cell = $("grid").querySelector(".cell.focus");
    if (cell) cell.scrollIntoView({ block: "nearest" });
  },
  async ensureCards(ids) {
    const need = ids.filter((g) => !this.cards[g]);
    const got = await Promise.all(need.map((g) => this.api("/api/glyph/" + g).then((r) => r.json())));
    for (const c of got) this.cards[c.id] = c;
  },
  async selectionChanged() {
    try { await this.ensureCards(this.sel); } catch (e) { this.status("помилка: " + e.message, "err"); }
    this.renderGrid();
    const n = this.sel.length;
    $("gname").textContent = !n ? "—" : n === 1 ? this.title(this.sel[0]) : `Вибрано ${n} гліфів (у фокусі: ${this.title(this.focus)})`;
    this.renderTab();
    this.schedulePreview();
  },
  // незбережена рамка гліфа (вкладка «Обрізання»): точки й межі показуються під збережену рамку — їх не редагуємо
  cropPending(gid) { const d = this.drafts[gid]; return !!d && "crop" in d; },
  title(gid) { const c = this.byId[gid]; return c ? `«${c.key.startsWith("w:") ? c.key.slice(2) : c.key}» варіант ${c.variant} (${gid})` : "—"; },

  // ------------------------------------------------------------ зміни ----
  changed() {                         // після будь-якої зміни чернетки
    const n = this.dirtyCount();
    $("dirty").hidden = !n; $("dirtyN").textContent = n;
    this.renderGrid(); this.renderTab(); this.schedulePreview();
  },
  async save() {
    if (!this.dirtyCount()) { this.status("немає змін"); return; }
    try {
      const msg = [];
      if (Object.keys(this.drafts).length) {
        const r = await (await this.api("/api/save", { changes: this.drafts })).json();
        this.drafts = {};
        msg.push(`${r.saved} цілей у glyphs/overrides.yaml (копія — glyphs/backups/)`);
      }
      if (Object.keys(this.paramDrafts).length) {
        await this.api("/api/params/save", { params: this.paramDrafts });
        msg.push(`параметри: ${Object.keys(this.paramDrafts).map((id) => this.group(id).file).join(", ")} (копія — config/backups/)`);
        this.paramDrafts = {};
        await this.loadParams();
      }
      this.undo = []; this.redo = [];
      this.cards = {};
      this.imgVer++;                          // рамка/підсилення могли змінити зображення гліфів
      await this.loadList(); await this.ensureCards(this.sel);
      this.status("збережено: " + msg.join("; "), "ok");
      this.changed();
    } catch (e) { this.status("не збережено: " + e.message, "err"); }
  },

  // ----------------------------------------------------------- прев'ю ----
  previewTimer: null, previewSeq: 0,
  schedulePreview() { clearTimeout(this.previewTimer); this.previewTimer = setTimeout(() => this.refreshPreview(), 220); },
  async refreshPreview() {
    const m = this.tabs[this.tab];
    if (m && m.preview) return m.preview();   // вкладка зі своїм прев'ю (напр. «Дріб»)
    if (!this.sel.length) { $("preview").removeAttribute("src"); return; }
    const seq = ++this.previewSeq;
    const gids = this.focus ? [this.focus, ...this.sel.filter((g) => g !== this.focus)] : this.sel;
    try {
      const r = await this.api("/api/preview", { changes: this.drafts, gids, text: $("ptext").value, params: this.paramDrafts });
      const url = URL.createObjectURL(await r.blob());
      if (seq === this.previewSeq) { $("preview").src = url; this.status(this.dirtyCount() ? "прев'ю з незбереженими змінами" : "готово"); }
    } catch (e) { if (seq === this.previewSeq) this.status("помилка: " + e.message, "err"); }
  },

  // ----------------------------------------------------------- вкладки ----
  setTab(t) {
    this.tab = t;
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
    document.querySelectorAll("[data-tab-for]").forEach((el) => { el.hidden = !el.dataset.tabFor.split(" ").includes(t); });
    this.renderTab();
    this.schedulePreview();
  },
  renderTab() { const m = this.tabs[this.tab]; if (m) m.render(); if (this.paramsPanel) this.paramsPanel.render(); },
};

// ------------------------------------------------------------- події ----
document.querySelectorAll(".tab").forEach((b) => b.onclick = () => Ed.setTab(b.dataset.tab));
document.querySelectorAll("input[name=scope]").forEach((r) => r.onchange = () => { Ed.scope = r.value; Ed.renderTab(); });
$("filter").oninput = () => Ed.renderGrid();
$("clsFilter").onchange = () => Ed.renderGrid();
$("onlyManual").onchange = () => Ed.renderGrid();
$("showExcluded").onchange = () => Ed.renderGrid();
$("selAll").onclick = () => Ed.setSelection([...Ed.visible]);
$("selNone").onclick = () => Ed.setSelection([]);
$("undo").onclick = () => Ed.doUndo();
$("redo").onclick = () => Ed.doRedo();
$("save").onclick = () => Ed.save();
$("ptext").value = localStorage.getItem("hw.ptext") || "Знайти: $M(X)=1,06$ кг, ймовірність";
$("ptext").oninput = () => { localStorage.setItem("hw.ptext", $("ptext").value); Ed.schedulePreview(); };

// Гарячі клавіші — за ФІЗИЧНОЮ клавішею (e.code), тож працюють і в українській розкладці (Ctrl+Я = Ctrl+Z).
// Ctrl+Z/Ctrl+Y скасовують зміни редактора скрізь, крім текстових полів (фільтр, тестовий рядок прев'ю) —
// там лишається звичайне скасування набору тексту.
window.addEventListener("keydown", (e) => {
  const el = document.activeElement;
  const textField = (el.tagName === "INPUT" && (el.type === "text" || el.type === "search" || !el.type)) || el.tagName === "TEXTAREA";
  const anyField = ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) && el.type !== "checkbox" && el.type !== "radio";
  const ctrl = e.ctrlKey || e.metaKey, c = e.code;
  if (ctrl && c === "KeyS") { e.preventDefault(); Ed.save(); return; }
  if (ctrl && !textField && ((c === "KeyZ" && !e.shiftKey) || (c === "KeyY" || (c === "KeyZ" && e.shiftKey)))) {
    e.preventDefault();
    if (el.tagName === "INPUT" && el.type === "number") el.blur();     // число в полі не «перебиває» скасування
    if (c === "KeyZ" && !e.shiftKey) Ed.doUndo(); else Ed.doRedo();
    return;
  }
  if (anyField) return;
  if (ctrl && c === "KeyA") { e.preventDefault(); Ed.setSelection([...Ed.visible]); return; }
  const arrows = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -Ed.gridCols(), ArrowDown: Ed.gridCols() };
  if (!ctrl && c in arrows) { e.preventDefault(); Ed.move(arrows[c], e.shiftKey); return; }
  const m = Ed.tabs[Ed.tab];
  if (m && m.onKey) m.onKey(e);
});
window.addEventListener("beforeunload", (e) => { if (Ed.dirtyCount()) { e.preventDefault(); e.returnValue = ""; } });

// Старт — після DOMContentLoaded: тоді вже виконані ВСІ скрипти сторінки (вкладки, paramtab.js з Ed.initParamTabs).
// Якщо стартувати одразу, відповіді сервера можуть прийти раніше, ніж довантажиться paramtab.js, і вкладки
// параметрів («Дріб») мовчки не створяться.
window.addEventListener("DOMContentLoaded", async () => {
  try {
    Ed.cfg = await (await Ed.api("/api/config")).json();
    Ed.scope = Ed.cfg.default_scope;
    await Ed.loadParams();
    if (Ed.initParamTabs) await Ed.initParamTabs();
    document.querySelector(`input[name=scope][value=${Ed.scope}]`).checked = true;
    await Ed.loadList();
    Ed.setTab("metrics");
    // адреса …/#sel=id1,id2&tab=points — відкрити з готовим виділенням (і вкладкою)
    const h = new URLSearchParams(location.hash.slice(1));
    const pre = (h.get("sel") || "").split(",").filter((g) => Ed.byId[g]);
    if (h.get("tab")) Ed.setTab(h.get("tab"));
    if (pre.length) await Ed.setSelection(pre);
    else if (Ed.list.length) await Ed.setSelection([Ed.list[0].id]);
    Ed.status("виберіть гліф ліворуч");
  } catch (e) { Ed.status("помилка: " + e.message, "err"); }
});

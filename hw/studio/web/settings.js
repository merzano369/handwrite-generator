// ⑧ Налаштування: усі параметри config/*.yaml формами. Ліворуч — файли (модулі), у центрі — параметри,
// праворуч — прев'ю рядка з НЕзаписаними значеннями. Пошук — по всіх файлах одразу.
// Чернетка: {файл: {шлях(JSON): значення}}; «Зберегти» записує все разом (сервер перевіряє до першого запису).
"use strict";

St.kinds.settings = {
  async mount(el, info) {
    this.el = el; this.info = info;
    this.drafts = {}; this.cache = {}; this.query = ""; this.seq = 0;
    this.text = localStorage.getItem("hw.studio.ptext") || info.preview_text;
    this.index = await St.json(this.url("/index"));
    this.name = localStorage.getItem("hw.studio.cfg");
    if (!this.index.find((x) => x.name === this.name)) this.name = this.index[0].name;
    this.unload = (e) => { if (this.count()) { e.preventDefault(); e.returnValue = ""; } };
    window.addEventListener("beforeunload", this.unload);
    this.layout();
    await this.select(this.name);
    this.preview();
  },
  canLeave() { return !this.count() || confirm("Є незбережені налаштування. Піти без збереження?"); },
  unmount() {
    this.gone = true; clearTimeout(this.timer);
    window.removeEventListener("beforeunload", this.unload); this.el.removeEventListener("keydown", this.keys);
  },
  url(p) { return St.sec(this.info.id) + p; },
  count() { return Object.values(this.drafts).reduce((n, d) => n + Object.keys(d).length, 0); },

  // ------------------------------------------------------------ каркас ----
  layout() {
    this.el.innerHTML = St.head(this.info, `<div class="row">
        <span class="dirty-note" hidden>● незбережено: <b class="dn">0</b></span>
        <button class="btn discard" disabled>Скасувати зміни</button>
        <button class="btn primary save" disabled title="Ctrl+S">Зберегти</button></div>`) + `
      <div class="set-grid">
        <aside class="card set-list">
          <input type="search" class="q" placeholder="🔍 Пошук по всіх налаштуваннях">
          <select class="pick"></select>
          <div class="files-nav"></div>
        </aside>
        <section class="set-form"></section>
        <aside class="card set-prev">
          <div class="row"><h2 style="margin:0">Прев'ю</h2><span class="grow"></span><span class="pstat tag"></span></div>
          <p class="muted small">Рядок генерується з незбереженими значеннями. Впливають лише налаштування письма
            (не обробка шаблону, фони чи студія).</p>
          <div class="pimg"><img alt=""></div>
          <textarea rows="3" class="ptext" spellcheck="false"></textarea>
        </aside>
      </div>`;
    const $ = (s) => this.el.querySelector(s);
    this.form = $(".set-form");
    $(".save").onclick = () => this.save();
    $(".discard").onclick = () => { if (confirm("Скасувати всі незбережені зміни?")) { this.drafts = {}; this.changed(); this.renderForm(); } };
    $(".q").oninput = (e) => { this.query = e.target.value.trim().toLowerCase(); this.renderForm(); };
    $(".pick").onchange = (e) => this.select(e.target.value);
    const pt = $(".ptext");
    pt.value = this.text;
    pt.oninput = () => { this.text = pt.value; localStorage.setItem("hw.studio.ptext", pt.value); this.schedule(); };
    this.keys = (e) => { if ((e.ctrlKey || e.metaKey) && e.code === "KeyS") { e.preventDefault(); this.save(); } };
    this.el.addEventListener("keydown", this.keys);
    this.renderNav();
  },
  renderNav() {
    const nav = this.el.querySelector(".files-nav"), pick = this.el.querySelector(".pick");
    nav.innerHTML = ""; pick.innerHTML = "";
    for (const f of this.index) {
      const d = Object.keys(this.drafts[f.name] || {}).length;
      const a = St.el(`<a href="javascript:void 0" class="${f.name === this.name ? "active" : ""}" title="${St.esc(f.file)}">
        <span>${St.esc(f.title)}</span>${d ? `<span class="tag warn">● ${d}</span>` : f.changed ? `<span class="tag" title="змінено відносно типових">${f.changed}</span>` : ""}</a>`);
      a.onclick = () => { this.el.querySelector(".q").value = ""; this.query = ""; this.select(f.name); };
      nav.appendChild(a);
      pick.appendChild(new Option(f.title + (d ? ` ● ${d}` : ""), f.name, false, f.name === this.name));
    }
  },
  async load(name, force) {
    if (force || !this.cache[name]) this.cache[name] = await St.json(this.url("/config?name=" + encodeURIComponent(name)));
    return this.cache[name];
  },
  async select(name) {
    this.name = name;
    localStorage.setItem("hw.studio.cfg", name);
    await this.load(name);
    this.renderNav();
    this.renderForm();
  },

  // ------------------------------------------------------------ форма ----
  async renderForm() {
    const f = this.form;
    if (this.query) {
      await Promise.all(this.index.map((x) => this.load(x.name)));
      f.innerHTML = "";
      let n = 0;
      for (const x of this.index) {
        const hits = [];
        this.walk(this.cache[x.name].fields, (fl) => { if (this.match(fl)) hits.push(fl); });
        if (!hits.length) continue;
        n += hits.length;
        const card = St.el(`<div class="card"><h2>${St.esc(x.title)} <code class="muted">${St.esc(x.file)}</code></h2></div>`);
        for (const fl of hits.slice(0, 60)) card.appendChild(this.row(x.name, fl, true));
        f.appendChild(card);
      }
      if (!n) f.innerHTML = '<div class="card muted">Нічого не знайдено.</div>';
      return;
    }
    const c = this.cache[this.name];
    f.innerHTML = "";
    const head = St.el(`<div class="card"><div class="row"><h2 style="margin:0">${St.esc(c.title)}</h2><code class="muted">${St.esc(c.file)}</code></div>
      ${c.intro ? `<p class="muted small" style="margin:6px 0 0">${St.esc(c.intro)}</p>` : ""}</div>`);
    f.appendChild(head);
    const plain = c.fields.filter((x) => x.type !== "group"), groups = c.fields.filter((x) => x.type === "group");
    if (plain.length) {
      const card = St.el('<div class="card fields"></div>');
      for (const fl of plain) card.appendChild(this.row(this.name, fl));
      f.appendChild(card);
    }
    for (const g of groups) f.appendChild(this.group(this.name, g, 0));
  },
  walk(fields, fn) { for (const x of fields) { if (x.type === "group") this.walk(x.children, fn); else fn(x); } },
  match(fl) { const q = this.query; return fl.path.join(".").toLowerCase().includes(q) || (fl.hint || "").toLowerCase().includes(q) || (fl.note || "").toLowerCase().includes(q); },
  group(name, g, depth) {
    const open = localStorage.getItem(`hw.studio.open.${name}.${g.path.join(".")}`) === "1";
    const d = St.el(`<details class="card grp d${depth}"${open ? " open" : ""}><summary>
        <b>${St.esc(g.key)}</b>${g.changed ? '<span class="tag" title="є значення, відмінні від типових">змінено</span>' : ""}
        <span class="muted small">${St.esc(g.hint || g.note || "")}</span></summary>
        ${g.note && g.hint ? `<p class="muted small">${St.esc(g.note)}</p>` : ""}<div class="fields"></div></details>`);
    d.addEventListener("toggle", () => localStorage.setItem(`hw.studio.open.${name}.${g.path.join(".")}`, d.open ? "1" : "0"));
    const box = d.querySelector(".fields");
    for (const ch of g.children) box.appendChild(ch.type === "group" ? this.group(name, ch, depth + 1) : this.row(name, ch));
    return d;
  },

  // Значення поля: чернетка або збережене
  pk(fl) { return JSON.stringify(fl.path); },
  draft(name, fl) { const d = this.drafts[name]; return d && this.pk(fl) in d ? d[this.pk(fl)] : undefined; },
  val(name, fl) { const v = this.draft(name, fl); return v !== undefined ? v : fl.type === "yaml" ? fl.text : fl.value; },
  setDraft(name, fl, v) {
    const d = this.drafts[name] || (this.drafts[name] = {});
    const saved = fl.type === "yaml" ? fl.text : fl.value;
    if (JSON.stringify(v) === JSON.stringify(saved)) delete d[this.pk(fl)]; else d[this.pk(fl)] = v;
    if (!Object.keys(d).length) delete this.drafts[name];
    this.changed();
  },
  row(name, fl, withPath) {
    const v = this.val(name, fl), dr = this.draft(name, fl) !== undefined;
    const label = fl.hint || fl.note || fl.key;
    const r = St.el(`<div class="frow2${dr ? " dirty" : ""}${fl.changed ? " custom" : ""}">
      <div class="lbl"><div class="t">${St.esc(label)}</div>
        <code class="k">${St.esc(withPath ? fl.path.join(".") : fl.key)}</code>${fl.changed ? `<span class="def" title="типове значення">типово: ${St.esc(this.show(fl.default))}</span>` : ""}</div>
      <div class="ctl"></div>
      <button class="icon-btn rs" title="Повернути типове значення" ${fl.changed || dr ? "" : "disabled"}>↺</button></div>`);
    const ctl = r.querySelector(".ctl");
    const set = (x) => { this.setDraft(name, fl, x); r.classList.toggle("dirty", this.draft(name, fl) !== undefined); };
    if (fl.type === "bool") {
      const s = St.el(`<label class="switch"><input type="checkbox"${v ? " checked" : ""}><span></span></label>`);
      s.querySelector("input").onchange = (e) => set(e.target.checked);
      ctl.appendChild(s);
    } else if (fl.type === "int" || fl.type === "number") {
      ctl.appendChild(this.num(v, fl.type === "int", set));
    } else if (fl.type === "choice") {
      const s = St.el(`<select>${fl.choices.map((c) => `<option${c === v ? " selected" : ""}>${St.esc(c)}</option>`).join("")}</select>`);
      s.onchange = () => set(s.value);
      ctl.appendChild(s);
    } else if (fl.type === "text") {
      const i = St.el(`<input type="text" value="${St.esc(v)}">`);
      i.oninput = () => set(i.value);
      ctl.appendChild(i);
    } else if (fl.type === "numlist") {
      const cur = [...v];
      const box = St.el('<div class="nl"></div>');
      cur.forEach((x, k) => box.appendChild(this.num(x, false, (y) => { cur[k] = y; set([...cur]); })));
      ctl.appendChild(box);
    } else {
      const lines = String(v).split("\n").length;
      const t = St.el(`<textarea rows="${Math.min(14, Math.max(1, lines))}" spellcheck="false" class="mono"></textarea>`);
      t.value = v;
      const err = St.el('<div class="err small" hidden></div>');
      t.oninput = () => set(t.value);
      t.onblur = async () => {
        const d = this.drafts[name] && this.drafts[name][this.pk(fl)];
        if (d === undefined) { err.hidden = true; return; }
        const r2 = await St.json(this.url("/check"), { drafts: { [name]: [[fl.path, d]] } });
        err.textContent = r2.errors[name] || ""; err.hidden = !r2.errors[name];
      };
      ctl.append(t, err);
      if (lines > 1) r.classList.add("wide");
    }
    r.querySelector(".rs").onclick = () => {
      set(fl.type === "yaml" ? this.yaml(fl.default) : fl.default);
      this.renderForm();
    };
    return r;
  },
  num(v, int, set) {
    const i = St.el(`<input type="number" step="${int ? 1 : "any"}" value="${v}">`);
    i.oninput = () => {
      const x = int ? parseInt(i.value, 10) : parseFloat(i.value);
      i.classList.toggle("bad", Number.isNaN(x));
      if (!Number.isNaN(x)) set(x);
    };
    return i;
  },
  show(v) { return v === null ? "null" : typeof v === "object" ? JSON.stringify(v).slice(0, 60) : String(v); },
  yaml(v) { return v === null ? "null" : JSON.stringify(v); },        // JSON — теж правильний YAML

  // ------------------------------------------------- зміни, прев'ю, запис ----
  payload() {
    const out = {};
    for (const [n, d] of Object.entries(this.drafts)) out[n] = Object.entries(d).map(([k, v]) => [JSON.parse(k), v]);
    return out;
  },
  changed() {
    const n = this.count(), $ = (s) => this.el.querySelector(s);
    $(".dirty-note").hidden = !n; $(".dn").textContent = n;
    $(".save").disabled = !n; $(".discard").disabled = !n;
    St.badge(this.info.id, n ? "● " + n : "");
    this.renderNav();
    this.schedule();
  },
  schedule() { clearTimeout(this.timer); this.timer = setTimeout(() => this.preview(), 450); },
  async preview() {
    if (this.gone) return;                                     // розділ уже закрито (таймер прев'ю запізнився)
    const seq = ++this.seq, st = this.el.querySelector(".pstat"), img = this.el.querySelector(".pimg img");
    st.textContent = "генерую…"; st.className = "pstat tag info";
    try {
      const r = await St.api(this.url("/preview"), { drafts: this.payload(), text: this.text });
      const u = URL.createObjectURL(await r.blob());
      if (seq !== this.seq || this.gone) return;
      img.src = u;
      st.textContent = this.count() ? "з незбереженими" : "як у файлах"; st.className = "pstat tag " + (this.count() ? "warn" : "ok");
    } catch (e) {
      if (seq !== this.seq || this.gone) return;
      st.textContent = "помилка"; st.className = "pstat tag err";
      St.toast(e.message, "err", 6000);
    }
  },
  async save() {
    if (!this.count()) return;
    try {
      const r = await St.json(this.url("/save"), { drafts: this.payload() });
      const files = Object.keys(r.saved);
      this.drafts = {};
      for (const n of files) await this.load(n, true);
      this.index = await St.json(this.url("/index"));
      St.toast(`Збережено: ${files.map((n) => `config/${n}.yaml`).join(", ")} (копія — config/backups/)`, "ok", 5000);
      this.changed();
      this.renderForm();
    } catch (e) { St.toast("Не збережено: " + e.message, "err", 8000); }
  },
};

(() => {
  const css = `
  .set-grid { display: grid; grid-template-columns: 230px minmax(0, 1fr) minmax(320px, 34%); gap: 14px; align-items: start; }
  .set-list, .set-prev { position: sticky; top: calc(var(--top-h) + 14px); max-height: calc(100vh - var(--top-h) - 28px); overflow: auto; margin: 0; }
  .set-list .q { width: 100%; margin-bottom: 8px; }
  .set-list .pick { display: none; width: 100%; }
  .files-nav a { display: flex; align-items: center; gap: 6px; padding: 7px 9px; border-radius: 7px; color: var(--text); text-decoration: none; }
  .files-nav a span:first-child { flex: 1; }
  .files-nav a:hover { background: var(--bg); }
  .files-nav a.active { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
  .set-prev .pimg { border: 1px solid var(--line); border-radius: 8px; background: #fff; overflow: auto; min-height: 60px; margin: 6px 0; }
  .set-prev .pimg img { display: block; max-width: 100%; }
  .set-prev textarea { font-size: 13.5px; }
  .grp > summary { cursor: pointer; display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; list-style: none; }
  .grp > summary::before { content: "▸"; color: var(--muted); }
  .grp[open] > summary::before { content: "▾"; }
  .grp .grp { box-shadow: none; margin: 8px 0 0; background: #fbfcfe; }
  .frow2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(150px, 230px) 32px; gap: 10px; align-items: center;
    padding: 8px 4px; border-bottom: 1px solid #eef0f4; }
  .frow2:last-child { border-bottom: 0; }
  .frow2.wide { grid-template-columns: minmax(0, 1fr) 32px; }
  .frow2.wide .ctl { grid-column: 1 / 2; grid-row: 2; }
  .frow2 .t { font-size: 14px; }
  .frow2 .k { color: var(--muted); font-size: 12px; margin-right: 8px; }
  .frow2 .def { font-size: 11.5px; color: var(--muted); }
  .frow2.custom .k { color: #7a4fd0; }
  .frow2.dirty { background: var(--warn-soft); border-radius: 6px; }
  .frow2 .ctl input[type=text], .frow2 .ctl input[type=number], .frow2 .ctl select { width: 100%; }
  .frow2 .ctl textarea { font-size: 12.5px; }
  .frow2 .nl { display: flex; gap: 6px; } .frow2 .nl input { width: 100%; }
  input.bad { border-color: var(--err); background: var(--err-soft); }
  .err { color: var(--err); margin-top: 3px; }
  .dirty-note { color: var(--warn); font-size: 14px; }
  @media (max-width: 1500px) { .set-grid { grid-template-columns: 200px minmax(0, 1fr) minmax(300px, 36%); } }
  @media (max-width: 1000px) {
    .set-grid { grid-template-columns: 200px minmax(0, 1fr); }
    .set-prev { grid-column: 1 / -1; grid-row: 1; position: static; max-height: none; }
    .set-prev .pimg { max-height: 200px; }
  }
  @media (max-width: 800px) {
    .set-grid { grid-template-columns: minmax(0, 1fr); }
    .set-list { position: static; max-height: none; }
    .set-list .pick { display: block; } .files-nav { display: none; }
    .frow2 { grid-template-columns: minmax(0, 1fr) 32px; }
    .frow2 .ctl { grid-column: 1 / 2; grid-row: 2; }
  }`;
  document.head.appendChild(Object.assign(document.createElement("style"), { textContent: css }));
})();

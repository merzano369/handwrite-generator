// ⑧ Оболонка студії: меню розділів (з сервера, порядок — config/studio.yaml → enabled), перехід за адресою (#розділ),
// журнал фонової команди, повідомлення. Розділ — окремий скрипт web/<script>, що реєструє свій вид:
//   St.kinds[kind] = { mount(el, info) { … }, unmount() { … }, canLeave() { … } }
//   (unmount, canLeave — необов'язково; canLeave() → false — лишитися в розділі, напр. є незбережені зміни)
// Оболонка підвантажує скрипт розділу лише при першому відкритті.
"use strict";

const St = {
  sections: [], kinds: {}, current: null, loaded: {},

  // ---------------------------------------------------------- сервер ----
  async api(path, body, raw) {
    const opt = body === undefined ? {} : raw ? { method: "POST", body }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const r = await fetch(path, opt);
    if (!r.ok) { let e; try { e = (await r.json()).error; } catch { e = r.statusText; } throw new Error(e || r.statusText); }
    return r;
  },
  async json(path, body) { return (await this.api(path, body)).json(); },
  sec(id) { return `/studio/api/${id}`; },

  // ---------------------------------------------------- дрібні помічники ----
  esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); },
  el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; },
  toast(msg, cls = "", ms = 3500) {
    const t = document.getElementById("toast");
    t.textContent = msg; t.className = "toast " + cls; t.hidden = false;
    clearTimeout(this._toast); this._toast = setTimeout(() => { t.hidden = true; }, ms);
  },
  size(n) { return n > 1e6 ? (n / 1e6).toFixed(1) + " МБ" : n > 1e3 ? Math.round(n / 1e3) + " КБ" : n + " Б"; },
  ago(t) {
    const s = Math.max(0, Date.now() / 1000 - t);
    return s < 60 ? "щойно" : s < 3600 ? Math.round(s / 60) + " хв тому" : s < 86400 ? Math.round(s / 3600) + " год тому"
      : new Date(t * 1000).toLocaleDateString("uk-UA");
  },
  go(id) { location.hash = id; },

  // ------------------------------------------------------------- меню ----
  renderNav() {
    const nav = document.getElementById("nav");
    nav.innerHTML = this.sections.map((s) =>
      `<a href="#${s.id}" data-id="${s.id}" title="${this.esc(s.hint)}"><span class="ico">${s.icon}</span>` +
      `<span>${this.esc(s.title)}</span><span class="badge" hidden></span></a>`).join("") +
      `<div class="foot">Інструкція: <a href="/studio/guide" target="_blank">docs/GUIDE.md</a><br>Зупинити студію — Ctrl+C у консолі.</div>`;
  },
  badge(id, text) {
    const b = document.querySelector(`#nav a[data-id="${id}"] .badge`);
    if (b) { b.textContent = text || ""; b.hidden = !text; }
  },
  closeNav() { document.body.classList.remove("nav-open"); document.getElementById("scrim").hidden = true; },

  // ----------------------------------------------------------- розділи ----
  loadScript(src) {
    if (!this.loaded[src]) this.loaded[src] = new Promise((ok, bad) => {
      const s = document.createElement("script");
      s.src = "/studio/" + src; s.onload = ok; s.onerror = () => bad(new Error("не завантажився " + src));
      document.body.appendChild(s);
    });
    return this.loaded[src];
  },
  // id — «розділ» або «розділ&параметри» (напр. #glyphs&sel=1_v1&tab=points — редактор з готовим виділенням)
  async open(hash) {
    if (/^(sel|tab)=/.test(hash || "")) hash = "glyphs&" + hash;     // старі посилання редактора: #sel=…&tab=…
    const id = (hash || "").split("&")[0];
    const info = this.sections.find((s) => s.id === id) || this.sections[0];
    if (!info) return;
    if (this.current && this.current.info.id === info.id && this.current.hash === hash) return;
    if (this.current && this.current.view.canLeave && !this.current.view.canLeave()) {
      history.replaceState(null, "", "#" + this.current.hash);   // лишитись: є незбережені зміни
      return;
    }
    if (this.current && this.current.view.unmount) this.current.view.unmount();
    document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.id === info.id));
    this.closeNav();
    const el = document.getElementById("view");
    el.className = "view"; el.innerHTML = '<p class="muted">завантаження…</p>';
    document.title = `${info.title} — Студія почерку`;
    try {
      await this.loadScript(info.script);
      const kind = this.kinds[info.kind];
      if (!kind) throw new Error("немає виду розділу " + info.kind);
      const view = Object.create(kind);
      this.current = { info, view, hash: hash || info.id };
      el.innerHTML = "";
      await view.mount(el, info);
    } catch (e) { el.innerHTML = `<div class="card"><b>Помилка:</b> ${this.esc(e.message)}</div>`; }
  },
  // Шапка розділу: назва, пояснення, кнопки праворуч
  head(info, extra = "") {
    return `<div class="page-head"><div><h1>${info.icon} ${this.esc(info.title)}</h1><p>${this.esc(info.hint)}</p></div>
      <span class="grow"></span>${extra}</div>`;
  },

  // -------------------------------------------------- фонові команди ----
  // Команду запускає розділ (POST …/job); оболонка показує журнал і, коли завершиться, повідомляє розділ.
  jobSeen: null, jobOpen: false, jobListeners: new Set(),
  onJobDone(fn) { this.jobListeners.add(fn); return () => this.jobListeners.delete(fn); },
  async runJob(sectionId, jobId) {
    try {
      const j = await this.json(this.sec(sectionId) + "/job", { id: jobId });
      this.jobOpen = true;
      this.showJob(j);
      this.pollJobs();
      return j;
    } catch (e) { this.toast(e.message, "err", 6000); return null; }
  },
  showJob(j) {
    const pill = document.getElementById("jobBtn");
    pill.hidden = !j;
    if (!j) { document.getElementById("jobDock").hidden = true; return; }
    pill.className = "job-pill" + (j.running ? "" : j.ok ? " ok" : " err");
    pill.textContent = (j.running ? "⏳ " : j.ok ? "✔ " : "✖ ") + j.title;
    document.getElementById("jobTitle").textContent = j.title;
    const st = document.getElementById("jobState");
    st.textContent = j.running ? "виконується" : j.ok ? "готово" : "помилка";
    st.className = "tag " + (j.running ? "info" : j.ok ? "ok" : "err");
    document.getElementById("jobStop").hidden = !j.running;
    const log = document.getElementById("jobLog");
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.textContent = j.log.join("\n");
    if (atEnd) log.scrollTop = log.scrollHeight;
    document.getElementById("jobDock").hidden = !this.jobOpen;
  },
  async pollJobs() {
    clearTimeout(this._poll);
    try {
      const r = await this.json("/studio/api/jobs");
      const j = r.current || r.history[0] || null;
      if (j) this.showJob(j);
      if (r.current) { this.jobSeen = r.current; this._poll = setTimeout(() => this.pollJobs(), 700); return; }
      if (this.jobSeen && j && j.id === this.jobSeen.id) {
        this.jobSeen = null;
        this.toast(j.ok ? `Готово: ${j.title}` : `Помилка: ${j.title} — див. журнал`, j.ok ? "ok" : "err", 5000);
        if (j.ok) setTimeout(() => { if (!this.jobSeen) { this.jobOpen = false; document.getElementById("jobDock").hidden = true; } }, 4000);
        for (const fn of this.jobListeners) { try { fn(j); } catch (e) { console.error(e); } }
      }
    } catch (e) { this._poll = setTimeout(() => this.pollJobs(), 2000); }
  },
  // Кнопки команд розділу (однаковий вигляд скрізь): [{id, title, cmd, last}]
  jobButtons(sectionId, jobs, onlyIds) {
    const box = this.el('<div class="row"></div>');
    for (const j of jobs) {
      if (onlyIds && !onlyIds.includes(j.id)) continue;
      const last = j.last ? (j.last.running ? " ⏳" : j.last.ok ? " ✔" : " ✖") : "";
      const b = this.el(`<button class="btn" title="${this.esc(j.cmd)}">${this.esc(j.title)}${last}</button>`);
      b.onclick = () => this.runJob(sectionId, j.id);
      box.appendChild(b);
    }
    return box;
  },

  async start() {
    document.getElementById("menuBtn").onclick = () => {
      const open = !document.body.classList.contains("nav-open");
      document.body.classList.toggle("nav-open", open);
      document.getElementById("scrim").hidden = !open;
    };
    document.getElementById("scrim").onclick = () => this.closeNav();
    document.getElementById("jobBtn").onclick = () => { this.jobOpen = !this.jobOpen; document.getElementById("jobDock").hidden = !this.jobOpen; };
    document.getElementById("jobClose").onclick = () => { this.jobOpen = false; document.getElementById("jobDock").hidden = true; };
    document.getElementById("jobStop").onclick = async () => { await this.api("/studio/api/jobs/stop", {}); this.pollJobs(); };
    window.addEventListener("hashchange", () => this.open(location.hash.slice(1)));
    try {
      this.sections = await this.json("/studio/api/sections");
      this.renderNav();
      await this.open(location.hash.slice(1));
      this.pollJobs();
    } catch (e) { document.getElementById("view").innerHTML = `<div class="card">Сервер недоступний: ${this.esc(e.message)}</div>`; }
  },
};

window.addEventListener("DOMContentLoaded", () => St.start());

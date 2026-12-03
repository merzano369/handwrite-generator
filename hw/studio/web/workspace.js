// ⑧ Розділ «файли + команди» (шаблон, фото зошита, фони, розв'язки): що робити, файли для завантаження,
// місця для своїх файлів (перетягнути або вибрати; текстові — правка тут же), команди, картинки-результати, звіти.
// Усе — з опису розділу в config/studio.yaml; цей файл однаковий для всіх таких розділів.
"use strict";

St.kinds.workspace = {
  async mount(el, info) {
    this.el = el; this.info = info; this.editing = null;
    this.off = St.onJobDone(() => this.render());
    await this.render();
  },
  unmount() { if (this.off) this.off(); },
  url(p) { return St.sec(this.info.id) + p; },
  file(path, thumb) { return this.url(`/file?path=${encodeURIComponent(path)}${thumb ? "&thumb=" + thumb : ""}&t=${Date.now()}`); },

  async render() {
    const s = await St.json(this.url("/state"));
    this.state = s;
    const el = this.el;
    el.innerHTML = St.head(this.info) + (s.intro ? `<div class="intro">${St.esc(s.intro)}</div>` : "");
    const grid = St.el('<div class="ws-grid"></div>');
    el.appendChild(grid);
    const main = St.el('<div class="ws-main"></div>'), side = St.el('<div class="ws-side"></div>');
    grid.append(main, side);

    if (s.downloads.length) {
      const c = St.el(`<div class="card"><h2>Завантажити</h2><div class="row"></div></div>`);
      for (const d of s.downloads) {
        c.querySelector(".row").appendChild(d.exists
          ? St.el(`<a class="btn" href="${this.file(d.path)}" download="${St.esc(d.path.split("/").pop())}">⬇ ${St.esc(d.title)}</a>`)
          : St.el(`<span class="btn" title="немає файлу ${St.esc(d.path)}" style="opacity:.5">⬇ ${St.esc(d.title)} (немає)</span>`));
      }
      side.appendChild(c);
    }
    if (s.jobs.length) {
      const c = St.el(`<div class="card"><h2>Команди</h2><p class="muted small">Виконуються у фоні по одній; журнал — кнопка вгорі праворуч.</p></div>`);
      c.appendChild(St.jobButtons(this.info.id, s.jobs));
      side.appendChild(c);
    }
    for (const r of s.reports) {
      const c = St.el(`<div class="card"><h2>${St.esc(r.title)}</h2></div>`);
      if (!r.exists) c.appendChild(St.el('<p class="muted small">Ще немає — виконайте команду вище.</p>'));
      else {
        const pre = St.el('<pre class="log report">завантаження…</pre>');
        c.appendChild(pre);
        fetch(this.file(r.path)).then((x) => x.text()).then((t) => { pre.textContent = t; });
      }
      side.appendChild(c);
    }
    for (const slot of s.slots) main.appendChild(this.slotCard(slot));
    for (const g of s.galleries) main.appendChild(this.gallery(g));
  },

  // --------------------------------------------------- місце для файлів ----
  slotCard(slot) {
    const c = St.el(`<div class="card">
      <div class="row"><h2 style="margin:0">${St.esc(slot.title)}</h2><span class="tag">${slot.files.length}</span>
        <span class="grow"></span><code class="muted">${St.esc(slot.dir)}/</code></div>
      ${slot.hint ? `<p class="muted small">${St.esc(slot.hint)}</p>` : ""}
      <label class="drop"><input type="file" multiple accept="${slot.types.map((t) => "." + t).join(",")}">
        <b>Перетягніть файли сюди</b> або натисніть, щоб вибрати <span class="muted small">(${slot.types.join(", ")})</span></label>
      ${slot.edit ? '<div class="row" style="margin-top:8px"><button class="btn small new">+ Новий файл</button></div>' : ""}
      <div class="files"></div></div>`);
    const drop = c.querySelector(".drop"), input = c.querySelector("input");
    input.onchange = () => this.upload(slot, input.files);
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); this.upload(slot, e.dataTransfer.files); });
    if (slot.edit) c.querySelector(".new").onclick = () => {
      const n = prompt("Назва файлу (напр. 21.txt):", "");
      if (n) this.edit(slot, n.endsWith(".txt") ? n : n + ".txt", true);
    };
    const list = c.querySelector(".files");
    const imgs = slot.types.some((t) => ["jpg", "jpeg", "png", "tif", "tiff"].includes(t));
    list.className = imgs ? "files thumbs" : "files list";
    for (const f of slot.files) {
      const item = imgs
        ? St.el(`<figure><a href="${this.file(f.path)}" target="_blank"><img loading="lazy" src="${this.file(f.path, 320)}" alt=""></a>
            <figcaption title="${St.esc(f.name)}">${St.esc(f.name)}</figcaption><button class="x" title="Видалити">✕</button></figure>`)
        : St.el(`<div class="frow"><span class="name">${St.esc(f.name)}</span><span class="muted small">${St.size(f.size)} · ${St.ago(f.mtime)}</span>
            <span class="grow"></span>${slot.edit ? '<button class="btn small ed">Правити</button>' : ""}<button class="btn small x">✕</button></div>`);
      item.querySelector(".x").onclick = () => this.remove(slot, f.name);
      const ed = item.querySelector(".ed");
      if (ed) ed.onclick = () => this.edit(slot, f.name);
      list.appendChild(item);
    }
    if (!slot.files.length) list.appendChild(St.el('<p class="muted small">Поки порожньо.</p>'));
    if (this.editing && this.editing.slot === slot.id) c.appendChild(this.editor(slot));
    return c;
  },
  async upload(slot, files) {
    let n = 0;
    for (const f of files) {
      try {
        St.toast(`Завантаження ${f.name}…`);
        await St.api(this.url(`/upload?slot=${encodeURIComponent(slot.id)}&name=${encodeURIComponent(f.name)}`), f, true);
        n++;
      } catch (e) { St.toast(`${f.name}: ${e.message}`, "err", 6000); }
    }
    if (n) St.toast(`Завантажено файлів: ${n}`, "ok");
    this.render();
  },
  async remove(slot, name) {
    if (!confirm(`Видалити «${name}» з ${slot.dir}/?`)) return;
    try { await St.api(this.url("/delete"), { slot: slot.id, name }); St.toast("Видалено", "ok"); } catch (e) { St.toast(e.message, "err"); }
    this.render();
  },

  // ------------------------------------------------ правка текстового файлу ----
  async edit(slot, name, fresh) {
    const text = fresh ? "" : (await St.json(this.url(`/text?slot=${encodeURIComponent(slot.id)}&name=${encodeURIComponent(name)}`))).text;
    this.editing = { slot: slot.id, name, text };
    this.render();
  },
  editor(slot) {
    const e = this.editing;
    const box = St.el(`<div class="editor"><div class="row"><b>✎ ${St.esc(e.name)}</b><span class="grow"></span>
      <button class="btn small primary sv">Зберегти</button><button class="btn small cl">Закрити</button></div>
      <textarea rows="14" spellcheck="false"></textarea>
      <p class="muted small">Текст і $формули$ LaTeX, як у STYLE.md. Ctrl+S — зберегти.</p></div>`);
    const ta = box.querySelector("textarea");
    ta.value = e.text;
    const save = async () => {
      try { await St.api(this.url("/text"), { slot: slot.id, name: e.name, text: ta.value }); e.text = ta.value; St.toast(`Збережено ${e.name}`, "ok"); this.render(); }
      catch (err) { St.toast(err.message, "err", 6000); }
    };
    box.querySelector(".sv").onclick = save;
    box.querySelector(".cl").onclick = () => { if (ta.value === e.text || confirm("Закрити без збереження?")) { this.editing = null; this.render(); } };
    ta.addEventListener("keydown", (ev) => { if ((ev.ctrlKey || ev.metaKey) && ev.code === "KeyS") { ev.preventDefault(); save(); } });
    setTimeout(() => ta.focus(), 0);
    return box;
  },

  // ---------------------------------------------------------- галерея ----
  gallery(g) {
    const c = St.el(`<div class="card"><div class="row"><h2 style="margin:0">${St.esc(g.title)}</h2>
      <span class="tag">${g.files.length}</span></div><div class="files thumbs big"></div></div>`);
    const box = c.querySelector(".files");
    for (const f of g.files) {
      box.appendChild(St.el(`<figure><a href="${this.file(f.path)}" target="_blank"><img loading="lazy" src="${this.file(f.path, 640)}" alt=""></a>
        <figcaption>${St.esc(f.name)} · <span class="muted">${St.ago(f.mtime)}</span></figcaption></figure>`));
    }
    if (!g.files.length) box.appendChild(St.el('<p class="muted small">Ще немає — виконайте команду.</p>'));
    return c;
  },
};

(() => {
  const css = `
  .ws-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(280px, 360px); gap: 14px; align-items: start; }
  .ws-side { position: sticky; top: calc(var(--top-h) + 14px); }
  @media (max-width: 1000px) { .ws-grid { grid-template-columns: minmax(0, 1fr); } .ws-side { position: static; order: -1; } }
  .drop { display: block; border: 2px dashed #b9c3d6; border-radius: var(--radius); padding: 18px; text-align: center; cursor: pointer;
    background: #fafbfd; margin-top: 8px; }
  .drop.over { border-color: var(--accent); background: var(--accent-soft); }
  .drop input { display: none; }
  .files.thumbs { display: grid; grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); gap: 10px; margin-top: 10px; }
  .files.thumbs.big { grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); }
  .files figure { margin: 0; position: relative; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: #fafbfc; }
  .files figure img { display: block; width: 100%; height: 130px; object-fit: cover; }
  .files.big figure img { height: auto; max-height: 420px; object-fit: contain; background: #fff; }
  .files figcaption { font-size: 12px; padding: 3px 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .files figure .x { position: absolute; top: 4px; right: 4px; border: 0; border-radius: 6px; background: rgba(255,255,255,.9);
    cursor: pointer; padding: 2px 6px; color: var(--err); }
  .files.list { margin-top: 10px; }
  .frow { display: flex; align-items: center; gap: 8px; padding: 6px 2px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
  .frow .name { font-weight: 600; }
  .editor { margin-top: 12px; border-top: 1px solid var(--line); padding-top: 10px; }
  .editor textarea { font: 13.5px/1.5 ui-monospace, Consolas, monospace; margin-top: 6px; }
  .report { max-height: 320px; border: 1px solid var(--line); border-radius: 8px; }`;
  document.head.appendChild(Object.assign(document.createElement("style"), { textContent: css }));
})();

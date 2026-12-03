// ⑧ Гліфи: сторінка редактора гліфів (hw/glyph_edit) на всю площу розділу. Якщо гліфів ще немає —
// пояснення, що зробити спершу. Редактор зберігає сам (Ctrl+S усередині).
"use strict";

St.kinds.glyphs = {
  async mount(el, info) {
    this.el = el; this.info = info;
    const s = await St.json(St.sec(info.id) + "/status");
    if (!s.ready) {
      el.innerHTML = St.head(info) + `<div class="card"><h2>Гліфів ще немає</h2>
        <p>Спершу завантажте скани заповненого шаблону, виріжте клітинки й обробіть чорнило — розділ
        <a href="#template">«Шаблон»</a> (або кроки 1–3 у <a href="#wizard">«Старт»</a>).</p>
        <details><summary class="muted small">Технічна причина</summary><pre class="log">${St.esc(s.error)}</pre></details>
        <button class="btn retry">Перевірити знову</button></div>`;
      el.querySelector(".retry").onclick = async () => { await St.api(St.sec(info.id) + "/reload", {}); this.mount(el, info); };
      return;
    }
    el.className = "view full";
    el.innerHTML = `<iframe class="glyph-frame" src="/glyphs/${location.hash.includes("&") ? "#" + location.hash.split("&").slice(1).join("&") : ""}" title="Редактор гліфів"></iframe>`;
    this.off = St.onJobDone((j) => { if (j.ok && !this.dirty()) el.querySelector("iframe").contentWindow.location.reload(); });
  },
  dirty() {
    const f = this.el.querySelector("iframe");
    // Ed оголошено через const — це не властивість window, тож питаємо в контексті сторінки редактора
    try { return f ? f.contentWindow.eval("typeof Ed !== 'undefined' ? Ed.dirtyCount() : 0") : 0; } catch { return 0; }
  },
  canLeave() { return !this.dirty() || confirm("У редакторі гліфів є незбережені правки. Піти без збереження?"); },
  unmount() { if (this.off) this.off(); },
};

document.head.appendChild(Object.assign(document.createElement("style"), { textContent: `
  .glyph-frame { display: block; width: 100%; height: calc(100vh - var(--top-h)); border: 0; background: var(--bg); }` }));

// ⑤ Вкладки параметрів модулів (напр. «Дріб»): опис — з сервера (/api/tabs; glyph_edit.yaml → param_tabs).
// У центрі — велике прев'ю рядків вкладки (+ свій рядок), праворуч — групи повзунків (Ed.paramGroup).
// Незаписані значення — у тій самій чернетці Ed.paramDrafts: скасування, «Зберегти» (Ctrl+S) — як скрізь.
// Нова вкладка — лише опис у конфігу; цей файл не змінюється.
"use strict";

(() => {
  class ParamTab {
    constructor(info) {
      this.info = info;
      this.name = "p:" + info.id;
      this.seq = 0;
      this.timer = null;
      this.build();
    }

    build() {
      const btn = document.createElement("button");
      btn.className = "tab"; btn.dataset.tab = this.name; btn.textContent = this.info.title;
      btn.onclick = () => Ed.setTab(this.name);
      document.querySelector("nav.tabs").appendChild(btn);

      const key = `hw.ptab.${this.info.id}`;
      this.view = document.createElement("div");
      this.view.className = "ptab"; this.view.dataset.tabFor = this.name; this.view.hidden = true;
      this.view.innerHTML = `<div class="row"><b>Прев'ю</b>
          <label class="chk"><input type="checkbox" class="fit" checked> вписати в ширину</label>
          <span class="hint">без галочки — 1:1, видно справжню товщину ліній</span></div>
        <div class="pimg"><img alt=""></div>
        <textarea rows="2" placeholder="Свій рядок, напр.: $\\frac{a+b}{2}$"></textarea>
        <p class="hint">Рядки прев'ю: glyph_edit.yaml → param_tabs. Випадкові нахил і прогин — однакові при кожному
          перемальовуванні, тож видно саме вплив повзунка.</p>`;
      $("center").appendChild(this.view);
      this.img = this.view.querySelector("img");
      this.text = this.view.querySelector("textarea");
      this.text.value = localStorage.getItem(key) || "";
      this.text.oninput = () => { localStorage.setItem(key, this.text.value); Ed.schedulePreview(); };
      const fit = this.view.querySelector(".fit");
      fit.onchange = () => this.img.classList.toggle("fit", fit.checked);
      this.img.classList.add("fit");

      this.panel = document.createElement("div");
      this.panel.dataset.tabFor = this.name; this.panel.hidden = true;
      $("right").insertBefore(this.panel, $("right").firstChild);
    }

    render() {
      Ed.keepFocus(this.panel, () => {
        this.panel.innerHTML = "";
        for (const id of this.info.groups) {
          const el = Ed.paramGroup(id, "");
          if (el) this.panel.appendChild(el);
        }
      });
      $("gname").textContent = this.info.title;
    }

    async preview() {
      const seq = ++this.seq;
      try {
        const r = await Ed.api("/api/tab_preview", { tab: this.info.id, changes: Ed.drafts, params: Ed.paramDrafts,
                                                     text: this.text.value });
        const url = URL.createObjectURL(await r.blob());
        if (seq === this.seq) { this.img.src = url; Ed.status(Ed.dirtyCount() ? "прев'ю з незбереженими змінами" : "готово"); }
      } catch (e) { if (seq === this.seq) Ed.status("помилка: " + e.message, "err"); }
    }
  }

  Ed.initParamTabs = async () => {
    const tabs = await (await Ed.api("/api/tabs")).json();
    for (const t of tabs) Ed.tabs["p:" + t.id] = new ParamTab(t);
  };
})();

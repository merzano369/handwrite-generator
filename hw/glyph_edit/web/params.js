// ⑤ Параметри модулів (config/*.yaml) для гліфа у фокусі: напр. «Дах кореня» для «√» і «|@2».
// Повзунок або число → незаписане значення (Ed.paramDrafts) → прев'ю перемальовується; «Зберегти» (Ctrl+S)
// записує в config/<файл>.yaml разом з правками гліфів. Опис груп (межі, крок, підписи) — з сервера (/api/params).
"use strict";

(() => {
  const box = $("paramsPanel");
  const fmt = (v, step) => { const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9)); return Number(v).toFixed(d); };

  function render() {
    box.innerHTML = "";
    const c = Ed.focus ? Ed.cards[Ed.focus] : null;
    if (!c || !c.params || !c.params.length) return;
    for (const id of c.params) {
      const g = Ed.group(id); if (!g) continue;
      const dirty = !!Ed.paramDrafts[id];
      const el = document.createElement("div");
      el.className = "box params";
      el.innerHTML = `<div class="row"><b>${g.title}</b> <span class="hint">${g.file} → ${g.section}; спільне для всіх
        ${g.glyphs.join(" ")}</span>${dirty ? ' <span class="dirty">● не збережено</span>' : ""}</div>`;
      for (const p of g.params) {
        const v = Ed.getParam(id, p.key), changed = p.key in (Ed.paramDrafts[id] || {});
        const row = document.createElement("div");
        row.className = "prow" + (changed ? " changed" : "");
        row.innerHTML = `<label title="${p.key}">${p.label}</label>
          <input type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${v}">
          <input type="number" min="${p.min}" max="${p.max}" step="${p.step}" value="${fmt(v, p.step)}">
          <button title="як у файлі (${fmt(p.value, p.step)})"${changed ? "" : " disabled"}>↺</button>`;
        const [rng, num] = row.querySelectorAll("input"), back = row.querySelector("button");
        let snap = false;                         // одна точка скасування на одне перетягування
        const set = (x) => {
          if (Number.isNaN(x)) return;
          if (!snap) { Ed.snapshot(); snap = true; }
          Ed.setParam(id, p.key, Math.min(p.max, Math.max(p.min, x)));
          num.value = fmt(Ed.getParam(id, p.key), p.step); rng.value = Ed.getParam(id, p.key);
          Ed.changed();
        };
        rng.oninput = () => set(parseFloat(rng.value));
        rng.onchange = () => { snap = false; };
        num.onchange = () => { set(parseFloat(num.value)); snap = false; };
        back.onclick = () => { Ed.snapshot(); Ed.setParam(id, p.key, undefined); back.blur(); Ed.changed(); };
        el.appendChild(row);
      }
      const b = document.createElement("div");
      b.className = "buttons";
      b.innerHTML = `<button${dirty ? "" : " disabled"}>Усі параметри групи — як у файлі</button>`;
      b.querySelector("button").onclick = (e) => { Ed.snapshot(); delete Ed.paramDrafts[id]; e.target.blur(); Ed.changed(); };
      el.appendChild(b);
      box.appendChild(el);
    }
  }

  // Ed.changed() → renderTab() → render(): під час перетягування повзунка панель не перебудовується
  // (інакше повзунок втрачає фокус) — лише числа оновлюються в set(); перебудова — коли фокус не в панелі.
  Ed.paramsPanel = { render() { if (!box.contains(document.activeElement)) render(); } };
})();

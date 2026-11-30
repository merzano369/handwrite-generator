// ⑤ Параметри модулів (config/*.yaml): група повзунків (Ed.paramGroup) — спільна для панелі біля гліфа
// (напр. «Дах кореня» для «√» і «|@2») і для вкладок параметрів (paramtab.js, напр. «Дріб»).
// Повзунок або число → незаписане значення (Ed.paramDrafts) → прев'ю перемальовується; «Зберегти» (Ctrl+S)
// записує в config/<файл>.yaml разом з правками гліфів. Параметр — число або пара «від–до» (p.pair).
// Опис груп (межі, крок, підписи) — з сервера (/api/params).
"use strict";

(() => {
  const box = $("paramsPanel");
  const fmt = (v, step) => { const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9)); return Number(v).toFixed(d); };
  const clamp = (p, x) => Math.min(p.max, Math.max(p.min, x));

  // Один рядок: число — повзунок + поле; пара — два (від, до; «від» не більше за «до»).
  function paramRow(id, p) {
    const v = Ed.getParam(id, p.key), changed = p.key in (Ed.paramDrafts[id] || {});
    const vals = p.pair ? v : [v];
    const row = document.createElement("div");
    row.className = "prow" + (p.pair ? " pair" : "") + (changed ? " changed" : "");
    const saved = p.pair ? p.value.map((x) => fmt(x, p.step)).join(" … ") : fmt(p.value, p.step);
    const inputs = vals.map((x, i) => `${p.pair ? `<span class="hint">${i ? "до" : "від"}</span>` : ""}
      <input type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${x}">
      <input type="number" min="${p.min}" max="${p.max}" step="${p.step}" value="${fmt(x, p.step)}">`).join("");
    row.innerHTML = `<label title="${p.key}">${p.label}</label><div class="pin">${inputs}</div>
      <button title="як у файлі (${saved})"${changed ? "" : " disabled"}>↺</button>`;
    const rngs = row.querySelectorAll("input[type=range]"), nums = row.querySelectorAll("input[type=number]");
    const back = row.querySelector("button");
    let snap = false;                             // одна точка скасування на одне перетягування
    const set = (i, x) => {
      if (Number.isNaN(x)) return;
      if (!snap) { Ed.snapshot(); snap = true; }
      x = clamp(p, x);
      let nv = x;
      if (p.pair) {
        const cur = [...Ed.getParam(id, p.key)];
        cur[i] = x;
        if (cur[0] > cur[1]) cur[1 - i] = x;      // тягнемо «від» вище за «до» — «до» йде слідом (і навпаки)
        nv = cur;
      }
      Ed.setParam(id, p.key, nv);
      const now = p.pair ? Ed.getParam(id, p.key) : [Ed.getParam(id, p.key)];
      now.forEach((y, k) => { nums[k].value = fmt(y, p.step); rngs[k].value = y; });
      Ed.changed();
    };
    rngs.forEach((r, i) => { r.oninput = () => set(i, parseFloat(r.value)); r.onchange = () => { snap = false; }; });
    nums.forEach((n, i) => { n.onchange = () => { set(i, parseFloat(n.value)); snap = false; }; });
    back.onclick = () => { Ed.snapshot(); Ed.setParam(id, p.key, undefined); back.blur(); Ed.changed(); };
    return row;
  }

  // Група параметрів (рамка з назвою, рядками й кнопкою «як у файлі»); where — підказка, для чого спільна.
  Ed.paramGroup = (id, where) => {
    const g = Ed.group(id); if (!g) return null;
    const dirty = !!Ed.paramDrafts[id];
    const el = document.createElement("div");
    el.className = "box params";
    el.innerHTML = `<div class="row"><b>${g.title}</b> <span class="hint">${g.file} → ${g.section}${where ? "; " + where : ""}</span>
      ${dirty ? '<span class="dirty">● не збережено</span>' : ""}</div>`;
    for (const p of g.params) el.appendChild(paramRow(id, p));
    const b = document.createElement("div");
    b.className = "buttons";
    b.innerHTML = `<button${dirty ? "" : " disabled"}>Усі параметри групи — як у файлі</button>`;
    b.querySelector("button").onclick = (e) => { Ed.snapshot(); delete Ed.paramDrafts[id]; e.target.blur(); Ed.changed(); };
    el.appendChild(b);
    return el;
  };

  // Ed.changed() → renderTab() → render(): під час перетягування повзунка панель не перебудовується
  // (інакше повзунок втрачає фокус) — лише числа оновлюються в set(); перебудова — коли фокус не в панелі.
  Ed.keepFocus = (container, build) => { if (!container.contains(document.activeElement)) build(); };

  function render() {
    box.innerHTML = "";
    const c = Ed.focus ? Ed.cards[Ed.focus] : null;
    if (!c || !c.params || !c.params.length) return;
    for (const id of c.params) {
      const g = Ed.group(id);
      const el = g && Ed.paramGroup(id, `спільне для всіх ${g.glyphs.join(" ")}`);
      if (el) box.appendChild(el);
    }
  }

  Ed.paramsPanel = { render() { Ed.keepFocus(box, render); } };
})();

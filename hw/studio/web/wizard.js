// ⑧ Майстер: кроки налаштування зі станом (визначає сервер за файлами), прогрес, «що робити далі».
"use strict";

St.kinds.wizard = {
  async mount(el, info) {
    this.el = el; this.info = info;
    this.off = St.onJobDone(() => this.render());
    await this.render();
  },
  unmount() { if (this.off) this.off(); },

  async render() {
    const r = await St.json(St.sec(this.info.id) + "/state");
    const pct = r.total ? Math.round((100 * r.done) / r.total) : 0;
    const icon = { done: "✔", todo: "○", stale: "↻", info: "ℹ" };
    const label = { done: "готово", todo: "не зроблено", stale: "оновіть", info: "порада" };
    const cls = { done: "ok", todo: "", stale: "warn", info: "info" };
    const nxt = r.steps.find((s) => s.next);
    const titles = Object.fromEntries(St.sections.map((s) => [s.id, s.title]));
    St.badge(this.info.id, r.done < r.total ? `${r.done}/${r.total}` : "");
    this.el.innerHTML = St.head(this.info) + `
      <div class="card wiz-progress">
        <div class="row"><b>Пройдено ${r.done} з ${r.total}</b><span class="grow"></span>
          <a class="btn small" href="/studio/guide" target="_blank">📖 Інструкція</a></div>
        <div class="bar"><i style="width:${pct}%"></i></div>
        ${nxt ? `<p class="next">Далі: <b>${St.esc(nxt.title)}</b> — ${St.esc(nxt.hint)}</p>`
              : '<p class="next">Усе налаштовано. Пишіть розв\'язки й генеруйте сторінки.</p>'}
      </div>
      <ol class="steps">${r.steps.map((s, i) => `
        <li class="step ${s.status}${s.next ? " is-next" : ""}">
          <span class="num ${cls[s.status]}">${s.status === "todo" ? i + 1 : icon[s.status]}</span>
          <div class="body">
            <div class="row"><b>${St.esc(s.title)}</b><span class="tag ${cls[s.status]}">${label[s.status]}</span>
              ${s.optional ? '<span class="tag">необов\'язково</span>' : ""}</div>
            <p class="muted small">${St.esc(s.hint)}</p>
            ${s.status === "stale" ? `<p class="small warn-text">Новіші файли: ${s.newer.map(St.esc).join(", ")} — виконайте крок знову.</p>` : ""}
            <div class="row">
              ${s.section && titles[s.section] ? `<a class="btn small" href="#${s.section}">Відкрити «${St.esc(titles[s.section])}»</a>` : ""}
              ${s.job ? `<button class="btn small primary" data-job="${St.esc(s.job)}">▶ Виконати</button>` : ""}
            </div>
          </div>
        </li>`).join("")}
      </ol>`;
    this.el.querySelectorAll("[data-job]").forEach((b) => {
      const [sec, job] = b.dataset.job.split(".");
      b.onclick = () => St.runJob(sec, job);
    });
  },
};

(() => {
  const css = `
  .wiz-progress .bar { height: 10px; background: var(--bg); border-radius: 999px; overflow: hidden; margin: 10px 0 6px; }
  .wiz-progress .bar i { display: block; height: 100%; background: linear-gradient(90deg, #3b6fd8, #4fa36b); }
  .wiz-progress .next { margin: 6px 0 0; }
  .steps { list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; }
  .step { display: flex; gap: 14px; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
    padding: 12px 14px; box-shadow: var(--shadow); }
  .step.is-next { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
  .step .num { flex: none; width: 32px; height: 32px; border-radius: 50%; display: grid; place-items: center; font-weight: 700;
    background: var(--bg); color: var(--muted); }
  .step .num.ok { background: var(--ok-soft); color: var(--ok); }
  .step .num.warn { background: var(--warn-soft); color: var(--warn); }
  .step .num.info { background: var(--accent-soft); color: var(--accent); }
  .step .body { flex: 1; min-width: 0; }
  .step p { margin: 3px 0 6px; }
  .warn-text { color: var(--warn); }`;
  document.head.appendChild(Object.assign(document.createElement("style"), { textContent: css }));
})();

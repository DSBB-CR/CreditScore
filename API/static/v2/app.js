"use strict";

/* ============================================================
   Кредитный скоринг — логика веб-интерфейса
   API на том же origin (страницу раздаёт сам FastAPI).
   Если открываешь index.html отдельно (file://), укажи:
   const API_BASE = "http://127.0.0.1:8000";
   ============================================================ */

const API_BASE = "";

/* Порядок признаков — колонки cs-training.csv без SeriousDlqin2yrs.
   Индекс в массиве = позиция в списке features запроса.
   Если в training.py порядок другой — переставь элементы здесь. */
const FEATURES = [
  { key: "RevolvingUtilizationOfUnsecuredLines", label: "Использование кредитных линий",
    hint: "Доля использованного необеспеченного лимита (обычно 0–1)", group: "finance", min: 0, max: 100, step: "any", def: 0.35 },
  { key: "age", label: "Возраст",
    hint: "Полных лет", group: "person", min: 0, max: 120, step: "1", def: 38 },
  { key: "NumberOfTime30-59DaysPastDueNotWorse", label: "Просрочки 30–59 дней",
    hint: "Число случаев", group: "delinq", min: 0, max: 98, step: "1", def: 0 },
  { key: "DebtRatio", label: "Долговая нагрузка",
    hint: "Отношение платежей к доходу", group: "finance", min: 0, max: 100000, step: "any", def: 0.5 },
  { key: "MonthlyIncome", label: "Ежемесячный доход",
    hint: "0, если доход не подтверждён", group: "finance", min: 0, max: 10000000, step: "any", def: 5400, wide: true },
  { key: "NumberOfOpenCreditLinesAndLoans", label: "Открытые кредиты и линии",
    hint: "Действующие обязательства", group: "credit", min: 0, max: 100, step: "1", def: 8 },
  { key: "NumberOfTimes90DaysLate", label: "Просрочки 90+ дней",
    hint: "Число случаев", group: "delinq", min: 0, max: 98, step: "1", def: 0 },
  { key: "NumberRealEstateLoansOrLines", label: "Кредиты под недвижимость",
    hint: "Ипотеки и залоговые линии", group: "credit", min: 0, max: 100, step: "1", def: 1 },
  { key: "NumberOfTime60-89DaysPastDueNotWorse", label: "Просрочки 60–89 дней",
    hint: "Число случаев", group: "delinq", min: 0, max: 98, step: "1", def: 0 },
  { key: "NumberOfDependents", label: "Иждивенцы",
    hint: "Без самого заёмщика", group: "person", min: 0, max: 50, step: "1", def: 1 },
];

/* Имена полей GMSCFeatures (Pydantic) в том же порядке, что FEATURES.
   Отправляются в POST /advise. */
const ADVISE_FIELDS = [
  "RevolvingUtilizationOfUnsecuredLines",
  "age",
  "NumberOfTime30_59DaysPastDueNotWorse",
  "DebtRatio",
  "MonthlyIncome",
  "NumberOfOpenCreditLinesAndLoans",
  "NumberOfTimes90DaysLate",
  "NumberRealEstateLoansOrLines",
  "NumberOfTime60_89DaysPastDueNotWorse",
  "NumberOfDependents",
];

const GROUPS = [
  { id: "person",  title: "Заёмщик" },
  { id: "finance", title: "Финансы" },
  { id: "credit",  title: "Кредитная нагрузка" },
  { id: "delinq",  title: "История просрочек" },
];

const DISPLAY_NAMES = {
  logistic_regression: "Логистическая регрессия",
  random_forest: "Случайный лес",
  credit_scoring_mlp: "Нейросеть MLP",
};

/* Готовые примеры (в каноническом порядке признаков) */
const PRESETS = {
  good:       [0.08, 47, 0, 0.28, 9200, 9, 0, 2, 0, 1],
  borderline: [0.52, 31, 1, 0.75, 4100, 7, 0, 0, 0, 1],
  risky:      [0.97, 24, 3, 1.90, 2300, 5, 2, 0, 2, 3],
};

const state = { models: [], selected: new Set(), busy: false };

/* ---------------- Утилиты ---------------- */

const $ = (sel) => document.querySelector(sel);

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

const displayName = (name) => DISPLAY_NAMES[name] || name;
const familyOf = (name) => (state.models.find((m) => m.name === name) || {}).family || "sklearn";

function fmtPct(p) {
  return (p * 100).toFixed(1).replace(".", ",") + "%";
}

function riskHue(p) {
  return Math.round(140 * (1 - Math.min(Math.max(p, 0), 1)));
}
function riskColor(p, alpha = 1) {
  return `hsl(${riskHue(p)} 75% 55% / ${alpha})`;
}
function riskLevel(p) {
  if (p < 0.2) return "низкий";
  if (p < 0.5) return "умеренный";
  if (p < 0.8) return "высокий";
  return "очень высокий";
}

function formatDetail(detail) {
  if (detail == null) return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        const loc = Array.isArray(d.loc) ? d.loc.slice(1).join(".") : "";
        return (loc ? loc + ": " : "") + (d.msg || JSON.stringify(d));
      })
      .join("; ");
  }
  return JSON.stringify(detail);
}

/* ---------------- Форма ---------------- */

function renderForm() {
  const html = GROUPS.map((g) => {
    const fields = FEATURES
      .map((f, i) => ({ ...f, i }))
      .filter((f) => f.group === g.id)
      .map((f) => `
        <div class="field ${f.wide ? "field-wide" : ""}">
          <label for="f${f.i}">
            <span>${esc(f.label)}</span>
          </label>
          <input id="f${f.i}" type="number" inputmode="decimal"
                 min="${f.min}" max="${f.max}" step="${f.step}"
                 value="${f.def}" required
                 title="${esc(f.key)}">
          <span class="hint">${esc(f.hint)}</span>
        </div>`)
      .join("");
    return `<div class="group"><p class="group-title">${esc(g.title)}</p><div class="fields">${fields}</div></div>`;
  }).join("");
  $("#form-groups").innerHTML = html;
}

function randomPreset() {
  const rnd = (a, b) => a + Math.random() * (b - a);
  const ri = (a, b) => Math.round(rnd(a, b));
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  return [
    +rnd(0, 1.1).toFixed(2), ri(21, 70), pick([0, 0, 0, 1, 1, 2, 3]),
    +rnd(0, 2).toFixed(2), ri(15, 150) * 100, ri(2, 14),
    pick([0, 0, 0, 0, 1, 2]), ri(0, 3), pick([0, 0, 0, 1]), ri(0, 4),
  ];
}

function applyPreset(key) {
  const values = key === "random" ? randomPreset() : PRESETS[key];
  if (!values) return;
  values.forEach((v, i) => { const el = $("#f" + i); if (el) el.value = v; });
}

/* ---------------- Модели: чипы и описания ---------------- */

async function loadModels() {
  try {
    const res = await fetch(API_BASE + "/models");
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    state.models = data.models || [];
    state.selected = new Set(state.models.map((m) => m.name));
    renderChips();
    renderModelInfo();
  } catch (err) {
    $("#model-chips").innerHTML =
      `<div class="chips-loading">Не удалось получить список моделей (${esc(err.message)}). API запущен?</div>`;
  }
}

function renderChips() {
  $("#model-chips").innerHTML = state.models.map((m) => `
    <button type="button" class="chip active" data-name="${esc(m.name)}" title="${esc(m.description)}">
      <span class="check">
        <svg width="11" height="11" viewBox="0 0 12 12"><path d="M2 6.5L4.8 9 10 3" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </span>
      <span class="chip-name">${esc(displayName(m.name))}<small>${esc(m.name)}</small></span>
      <span class="family family-${esc(m.family)}">${esc(m.family)}</span>
    </button>`).join("");

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const name = chip.dataset.name;
      if (state.selected.has(name)) { state.selected.delete(name); chip.classList.remove("active"); }
      else { state.selected.add(name); chip.classList.add("active"); }
      $("#model-warning").classList.toggle("hidden", state.selected.size > 0);
    });
  });
}

function renderModelInfo() {
  $("#model-info").innerHTML = state.models.map((m) => `
    <div class="mi-card">
      <div class="mi-head">
        <span class="mi-name">${esc(m.name)}</span>
        <span class="family family-${esc(m.family)}">${esc(m.family)}</span>
      </div>
      <p>${esc(m.description)}</p>
    </div>`).join("");
}

function animateWithin(root) {
  requestAnimationFrame(() => requestAnimationFrame(() => {
    root.querySelectorAll(".g-fill").forEach((el) => { el.style.strokeDashoffset = el.dataset.target; });
    root.querySelectorAll(".bar-fill").forEach((el) => { el.style.width = el.dataset.w + "%"; });
  }));
}

/* ---------------- Статус API / демо ---------------- */

async function checkHealth() {
  const pill = $("#api-status");
  try {
    const res = await fetch(API_BASE + "/health");
    if (!res.ok) throw new Error();
    pill.className = "pill pill-ok";
    pill.innerHTML = '<span class="dot"></span>API на связи';
  } catch {
    pill.className = "pill pill-err";
    pill.innerHTML = '<span class="dot"></span>API недоступен';
  }
}

async function checkDemo() {
  try {
    const res = await fetch(API_BASE + "/_demo");
    if (res.ok) {
      $("#demo-badge").classList.remove("hidden");
      $("#demo-banner").classList.remove("hidden");
    }
  } catch { /* обычный режим — плашка не нужна */ }
}

/* ---------------- Запрос предсказания ---------------- */

async function predict(name, body) {
  const t0 = performance.now();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 120000);
  try {
    const res = await fetch(`${API_BASE}/predict/${encodeURIComponent(name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    const ms = Math.round(performance.now() - t0);
    const data = await res.json().catch(() => null);
    if (!res.ok) throw new Error(formatDetail(data && data.detail) || "HTTP " + res.status);
    return { ...data, ms };
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("Таймаут 120 с — модель, вероятно, ещё загружается. Повтори запрос.");
    }
    if (err instanceof TypeError) {
      throw new Error("Сеть недоступна: проверь, что API запущен.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

/* ---------------- Отрисовка результатов ---------------- */

function gaugeHTML(p) {
  const R = 56, C = 2 * Math.PI * R;
  const color = riskColor(p);
  return `
    <div class="gauge">
      <svg width="132" height="132" viewBox="0 0 132 132">
        <circle class="g-track" cx="66" cy="66" r="${R}" fill="none" stroke-width="11"/>
        <circle class="g-fill" cx="66" cy="66" r="${R}" fill="none" stroke-width="11"
                stroke="${color}" stroke-linecap="round"
                stroke-dasharray="${C.toFixed(1)}" stroke-dashoffset="${C.toFixed(1)}"
                data-target="${(C * (1 - p)).toFixed(1)}"/>
      </svg>
      <div class="g-center">
        <span class="g-num" style="color:${color}">${fmtPct(p)}</span>
        <span class="g-lbl">Вероятность дефолта</span>
      </div>
    </div>`;
}

function animateWithin(root) {
  requestAnimationFrame(() => requestAnimationFrame(() => {
    root.querySelectorAll(".g-fill").forEach((el) => { el.style.strokeDashoffset = el.dataset.target; });
    root.querySelectorAll(".bar-fill").forEach((el) => { el.style.width = el.dataset.w + "%"; });
  }));
}

function cardHead(name) {
  return `
    <div class="mc-head">
      <span class="name">${esc(displayName(name))}<small>${esc(name)}</small></span>
      <span class="family family-${esc(familyOf(name))}">${esc(familyOf(name))}</span>
    </div>`;
}

function loadingCard(name) {
  return `
    <div class="model-card mc-loading" id="mc-${esc(name)}" data-name="${esc(name)}">
      ${cardHead(name)}
      <div class="spinner"></div>
      <span>Считаем…</span>
    </div>`;
}

function renderModelCard(name, r) {
  const el = document.getElementById("mc-" + name);
  if (!el) return;
  el.classList.remove("mc-loading");
  const approve = r.prediction === 0;
  el.innerHTML = `
    ${cardHead(name)}
    ${gaugeHTML(r.probability)}
    <span class="verdict ${approve ? "verdict-approve" : "verdict-reject"}">
      ${approve ? "Одобрить" : "Отказ"}
    </span>
    <span class="mc-risk">Риск: ${esc(riskLevel(r.probability))}</span>
    <span class="mc-meta">${r.ms} мс · порог 0.5 · класс ${r.prediction}</span>`;
  animateWithin(el);
}

function renderModelError(name, message) {
  const el = document.getElementById("mc-" + name);
  if (!el) return;
  el.classList.remove("mc-loading");
  el.classList.add("mc-error");
  el.innerHTML = `
    ${cardHead(name)}
    <span class="verdict verdict-reject">Ошибка</span>
    <span class="err-msg">${esc(message)}</span>`;
}

function renderSummary(results) {
  const card = $("#summary-card");
  const ok = results.filter((r) => r.ok);
  if (!ok.length) {
    card.className = "card summary-card summary-bad";
    card.innerHTML = `
      <div class="summary-verdict">
        <h2>Предсказания не получены</h2>
        <p>Все запросы завершились ошибкой — подробности в карточках ниже.</p>
      </div>`;
    return;
  }
  const rejects = ok.filter((r) => r.prediction === 1).length;
  const avg = ok.reduce((s, r) => s + r.probability, 0) / ok.length;
  let cls, title;
  if (rejects * 2 > ok.length) { cls = "bad"; title = "Склоняемся к отказу"; }
  else if (rejects * 2 < ok.length) { cls = "good"; title = "Склоняемся к одобрению"; }
  else { cls = "split"; title = "Модели разделились"; }
  const errs = results.length - ok.length;
  card.className = "card summary-card summary-" + cls;
  card.innerHTML = `
    <div class="summary-verdict">
      <h2>${title}</h2>
      <p>${rejects} из ${ok.length} моделей прогнозируют дефолт (класс 1)${errs ? ` · ошибок: ${errs}` : ""}</p>
    </div>
    <div class="summary-avg">
      <div class="num" style="color:${riskColor(avg)}">${fmtPct(avg)}</div>
      <div class="lbl">средняя вероятность дефолта</div>
    </div>`;
}

function renderChart(results) {
  const ok = results.filter((r) => r.ok);
  const chart = $("#chart");
  if (!ok.length) { chart.innerHTML = '<p class="chart-note">Нет успешных ответов для графика.</p>'; return; }
  const rows = ok.map((r) => {
    const color = riskColor(r.probability);
    return `
      <div class="chart-row">
        <span class="cl" title="${esc(r.name)}">${esc(displayName(r.name))}</span>
        <div class="bar-track">
          <span class="bar-fill" data-w="${(r.probability * 100).toFixed(2)}"
                style="background:linear-gradient(90deg, ${riskColor(r.probability, 0.45)}, ${color})"></span>
          <span class="bar-threshold"></span>
        </div>
        <span class="cv">${fmtPct(r.probability)}</span>
      </div>`;
  }).join("");
  chart.innerHTML = rows + `
    <div class="chart-axis">
      <span></span>
      <span class="ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></span>
      <span></span>
    </div>`;
  animateWithin(chart);
}

/* ---------------- Советы LLM (GigaChat /advise) ---------------- */

function resetAdvice() {
  const e = (id) => document.getElementById(id);
  if (e("advice-empty"))   e("advice-empty").classList.remove("hidden");
  if (e("advice-loading")) e("advice-loading").classList.add("hidden");
  if (e("advice-content")) { e("advice-content").classList.add("hidden"); e("advice-content").innerHTML = ""; }
  if (e("advice-error"))   { e("advice-error").classList.add("hidden"); e("advice-error").textContent = ""; }
  if (e("advice-badge"))   e("advice-badge").classList.add("hidden");
}

function adviceImpactClass(impact) {
  const v = String(impact || "").toLowerCase();
  if (v === "high" || v === "высокий") return "impact-high";
  if (v === "medium" || v === "средний") return "impact-medium";
  if (v === "low" || v === "низкий") return "impact-low";
  return "";
}

function adviceImpactLabel(impact) {
  const v = String(impact || "").toLowerCase();
  if (v === "high" || v === "высокий") return "сильное влияние";
  if (v === "medium" || v === "средний") return "умеренное влияние";
  if (v === "low" || v === "низкий") return "слабое влияние";
  return impact ? String(impact) : "";
}

function renderAdvice(data) {
  const contentEl = document.getElementById("advice-content");
  const loadingEl = document.getElementById("advice-loading");
  const errorEl   = document.getElementById("advice-error");
  if (!contentEl) return;

  const summary = data.summary || data.overview || "";
  const items = data.advice || data.recommendations || data.tips || [];
  if (!summary && (!items || !items.length)) {
    if (loadingEl) loadingEl.classList.add("hidden");
    if (errorEl) { errorEl.classList.remove("hidden"); errorEl.textContent = "Нейросеть вернула пустой ответ."; }
    return;
  }

  const parts = [];
  if (summary) parts.push(`<div class="advice-summary">${esc(summary)}</div>`);

  if (items.length) {
    parts.push(`<ul class="advice-list">${items.map((it, i) => {
      const title = it.title || it.name || it.heading || "";
      const text = it.text || it.description || it.body || "";
      const impact = it.impact || it.priority || "";
      const cls = adviceImpactClass(impact);
      const lbl = adviceImpactLabel(impact);
      return `
        <li class="advice-item">
          <span class="advice-num">${i + 1}</span>
          <div class="advice-body">
            ${title ? `<div class="advice-title">${esc(title)}</div>` : ""}
            ${text ? `<div class="advice-text">${esc(text)}</div>` : ""}
            ${lbl ? `<span class="advice-impact ${cls}">${esc(lbl)}</span>` : ""}
          </div>
        </li>`;
    }).join("")}</ul>`);
  }

  parts.push(`<p class="advice-disclaimer">Советы сгенерированы моделью GigaChat и носят рекомендательный характер.</p>`);

  contentEl.innerHTML = parts.join("");
  contentEl.classList.remove("hidden");
  if (loadingEl) loadingEl.classList.add("hidden");
  const badge = document.getElementById("advice-badge");
  if (badge && data.model) {
    badge.textContent = data.model;
    badge.classList.remove("hidden");
  }
}

async function loadAdvice(features, results) {
  resetAdvice();
  const emptyEl = document.getElementById("advice-empty");
  const loadEl  = document.getElementById("advice-loading");
  const errEl   = document.getElementById("advice-error");
  if (emptyEl) emptyEl.classList.add("hidden");
  if (loadEl)  loadEl.classList.remove("hidden");

  /* Плоский объект под GMSCFeatures (имена = поля Pydantic-модели). */
  const body = {};
  features.forEach((v, i) => {
    const key = ADVISE_FIELDS[i];
    if (key) body[key] = v;
  });

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 120000);
  try {
    const res = await fetch(API_BASE + "/advise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) throw new Error(formatDetail(data && data.detail) || "HTTP " + res.status);
    renderAdvice(data);
  } catch (err) {
    if (loadEl) loadEl.classList.add("hidden");
    if (errEl) {
      errEl.classList.remove("hidden");
      if (err.name === "AbortError") {
        errEl.textContent = "Таймаут 120 с — нейросеть не успела ответить. Попробуй повторить оценку.";
      } else if (err instanceof TypeError) {
        errEl.textContent = "Сеть недоступна: проверь, что API запущен.";
      } else {
        errEl.textContent = "Не удалось получить советы: " + err.message;
      }
    }
  } finally {
    clearTimeout(timer);
  }
}

/* ---------------- Отправка формы ---------------- */

function setButtonBusy(busy) {
  const btn = $("#submit-btn");
  btn.disabled = busy;
  btn.innerHTML = busy
    ? '<span class="spinner"></span><span class="submit-label">Считаем…</span>'
    : '<span class="submit-label">Оценить заявку</span>';
}

async function onSubmit(e) {
  e.preventDefault();
  if (state.busy) return;

  const names = state.models.filter((m) => state.selected.has(m.name)).map((m) => m.name);
  if (!names.length) {
    $("#model-warning").classList.remove("hidden");
    return;
  }

  const features = FEATURES.map((_, i) => Number($("#f" + i).value));
  if (features.some((x) => !Number.isFinite(x))) return;
  const body = { features };

  state.busy = true;
  setButtonBusy(true);
  $("#results-empty").classList.add("hidden");
  $("#results").classList.remove("hidden");
  $("#summary-card").className = "card summary-card";
  $("#summary-card").innerHTML = `
    <div class="summary-verdict"><h2>Оцениваем заявку…</h2>
    <p>Опрошено моделей: ${names.length}. Первый запрос может занять время.</p></div>`;
  $("#model-cards").innerHTML = names.map(loadingCard).join("");
  $("#chart").innerHTML = "";
  resetAdvice();
  const emptyEl = document.getElementById("advice-empty");
  const loadEl  = document.getElementById("advice-loading");
  if (emptyEl) emptyEl.classList.add("hidden");
  if (loadEl)  loadEl.classList.remove("hidden");

  const results = await Promise.all(names.map(async (name) => {
    try {
      const r = await predict(name, body);
      renderModelCard(name, r);
      return { name, ok: true, probability: r.probability, prediction: r.prediction, ms: r.ms };
    } catch (err) {
      renderModelError(name, err.message);
      return { name, ok: false, error: err.message };
    }
  }));

  renderSummary(results);
  renderChart(results);
  loadAdvice(features, results);
  state.busy = false;
  setButtonBusy(false);
}

/* ---------------- Инициализация ---------------- */

function init() {
  renderForm();
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });
  $("#application-form").addEventListener("submit", onSubmit);
  $("#api-status").addEventListener("click", checkHealth);
  loadModels();
  checkHealth();
  checkDemo();
}

document.addEventListener("DOMContentLoaded", init);
"use strict";

/* PhishGuard UI. Надсилає рядок URL на POST /v1/analyze і показує відповідь.
 * Сторінка за введеною адресою ніколи не відкривається й не завантажується:
 * URL лише відображається як текст. Історія ніде не зберігається. */

(() => {
  const API_ANALYZE = "/v1/analyze";
  const API_HEALTH = "/health";
  const TIMEOUT_MS = 30000;
  const MAX_LEN = 2048;

  const $ = (sel, root = document) => root.querySelector(sel);
  const form = $("#check-form");
  const input = $("#url-input");
  const field = $("#field");
  const clearBtn = $("#clear-btn");
  const submitBtn = $("#submit-btn");
  const explainToggle = $("#explain-toggle");
  const inputError = $("#input-error");
  const result = $("#result");
  const tpl = $("#result-template");
  const modelStatus = $("#model-status");
  const footerModel = $("#footer-model");

  let inflight = null;

  const DECISIONS = {
    phishing:   { label: "Виявлено ознаки фішингу", desc: "Модель відносить цей URL до фішингових." },
    uncertain:  { label: "Результат невизначений",  desc: "Оцінка потрапила в зону невизначеності — перевірте посилання вручну." },
    legitimate: { label: "Ознак фішингу не виявлено", desc: "Модель відносить цей URL до легітимних." },
  };
  const RISK = { high: "Високий ризик", medium: "Середній ризик", low: "Низький ризик" };
  const ICONS = {
    high: '<path d="M12 3 2.5 20h19z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M12 10v4.5M12 17.2v.1" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>',
    medium: '<circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M9.6 9.4a2.5 2.5 0 1 1 3.4 2.3c-.6.3-1 .8-1 1.5v.4M12 16.8v.1" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>',
    low: '<path d="M12 2 4 5v6c0 5 3.4 9.4 8 11 4.6-1.6 8-6 8-11V5z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="m8.5 12 2.4 2.4 4.6-4.8" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
  };
  const ALERT_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M12 7.5v5.5M12 16.3v.1" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>';

  // Людські назви ознак (phishguard.features.extractor.FEATURES). Невідомі ознаки показуються як є.
  const FEATURE_LABELS = {
    url_length: "Довжина URL", url_num_letters: "Кількість літер", url_num_digits: "Кількість цифр",
    url_letter_ratio: "Частка літер", url_digit_ratio: "Частка цифр", url_num_dots: "Кількість крапок",
    url_num_hyphens: "Кількість дефісів", url_num_underscores: "Кількість «_»", url_num_slashes: "Кількість «/»",
    url_num_question: "Кількість «?»", url_num_equals: "Кількість «=»", url_num_ampersand: "Кількість «&»",
    url_num_at: "Кількість «@»", url_num_percent: "Кількість «%»", url_num_hash: "Кількість «#»",
    url_num_other_special: "Інші спецсимволи", url_special_ratio: "Частка спецсимволів",
    url_num_uppercase: "Великі літери", url_entropy: "Ентропія URL", url_max_digit_run: "Найдовша послідовність цифр",
    url_num_encoded: "Закодовані символи %XX", url_has_non_ascii: "Не-ASCII символи в URL",
    is_https: "HTTPS", host_length: "Довжина хоста", host_is_ip: "Хост — IP-адреса",
    host_ip_nonstandard: "Нестандартний запис IP", host_num_labels: "Кількість міток хоста",
    host_num_subdomains: "Кількість піддоменів", host_num_hyphens: "Дефіси в хості", host_num_digits: "Цифри в хості",
    host_digit_ratio: "Частка цифр у хості", host_has_punycode: "Punycode (xn--)", host_has_non_ascii: "Не-ASCII у хості",
    host_max_label_length: "Найдовша мітка хоста", host_entropy: "Ентропія хоста", host_has_www: "Префікс www",
    has_userinfo: "user@ перед хостом", has_nondefault_port: "Нестандартний порт", tld: "Доменна зона (TLD)",
    tld_length: "Довжина TLD", domain_label_length: "Довжина імені домену", domain_num_hyphens: "Дефіси в домені",
    domain_num_digits: "Цифри в домені", path_length: "Довжина шляху", path_depth: "Глибина шляху",
    path_max_segment_length: "Найдовший сегмент шляху", path_entropy: "Ентропія шляху",
    path_has_double_slash: "«//» у шляху", query_length: "Довжина параметрів", query_num_params: "Кількість параметрів",
    fragment_length: "Довжина фрагмента #", kw_host: "Підозрілі слова в хості",
    kw_path_query: "Підозрілі слова в шляху/параметрах",
  };
  const BOOL_FEATURES = new Set(["url_has_non_ascii", "is_https", "host_is_ip", "host_ip_nonstandard",
    "host_has_punycode", "host_has_non_ascii", "host_has_www", "has_userinfo", "has_nondefault_port",
    "path_has_double_slash"]);

  const INVALID_REASONS = {
    empty: "Порожній URL.",
    too_long: "URL задовгий (понад 2048 символів).",
    invalid_characters: "URL містить пробіли або керівні символи.",
    malformed: "Некоректний формат URL.",
    missing_host: "В адресі не знайдено хост (домен або IP).",
    not_a_string: "URL має бути рядком.",
    unsupported_scheme: "Підтримуються лише адреси http:// та https://.",
  };

  // ---------- helpers ----------
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function fmtPct(p) {
    if (typeof p !== "number" || !isFinite(p)) return "—";
    const v = p * 100;
    if (v > 99.9) return ">99.9%";
    if (v < 0.1) return "<0.1%";
    return v.toFixed(1) + "%";
  }

  function fmtValue(feature, value) {
    if (typeof value === "string") return value;
    if (typeof value !== "number" || !isFinite(value)) return "—";   // NaN у JSON приходить як null
    // Показуємо і фактичне значення, яке отримала модель (0/1): саме «ні» легко прочитати як «hi».
    if (BOOL_FEATURES.has(feature)) return value ? "так (1)" : "ні (0)";
    return Number.isInteger(value) ? String(value) : value.toFixed(2);
  }

  function fmtDate(iso) {
    if (!iso) return null;
    const d = new Date(iso);
    return isNaN(d) ? iso : d.toLocaleString("uk-UA", { dateStyle: "medium", timeStyle: "short" });
  }

  function setLoading(on) {
    submitBtn.disabled = on;
    submitBtn.classList.toggle("is-loading", on);
    $(".btn__label", submitBtn).textContent = on ? "Перевіряємо…" : "Перевірити посилання";
    form.setAttribute("aria-busy", String(on));
  }

  function showInputError(msg) {
    inputError.textContent = msg;
    inputError.hidden = false;
    field.classList.add("is-invalid");
  }

  function clearInputError() {
    inputError.hidden = true;
    inputError.textContent = "";
    field.classList.remove("is-invalid");
  }

  function syncClear() { clearBtn.hidden = input.value.length === 0; }

  function showSkeleton() {
    result.hidden = false;
    result.replaceChildren();
    const sk = el("div", "skeleton");
    sk.setAttribute("aria-label", "Аналіз виконується");
    [["40%", 18], ["100%", 8], ["75%", 12], ["60%", 12]].forEach(([w, h]) => {
      const i = el("i"); i.style.width = w; i.style.height = h + "px"; sk.append(i);
    });
    result.append(sk);
  }

  function showError(title, message) {
    result.hidden = false;
    const box = el("div", "alert");
    box.setAttribute("role", "alert");
    box.innerHTML = ALERT_ICON;
    const txt = el("div");
    txt.append(el("strong", null, title));
    if (message) txt.append(el("p", null, message));
    box.append(txt);
    result.replaceChildren(box);
  }

  // ---------- rendering ----------
  function urlParts(normalized) {
    // Розбір рядка в браузері — лише для відображення; запит за адресою не робиться.
    try {
      const u = new URL(normalized);
      const params = [...u.searchParams.keys()].length;
      return [
        ["Схема", u.protocol.replace(":", "")],
        ["Хост", u.hostname],
        ["Шлях", u.pathname || "/"],
        ["Параметри", params ? String(params) : "немає"],
      ];
    } catch {
      return [];
    }
  }

  function renderMeter(card, data) {
    const meter = $('[data-slot="meter"]', card);
    const fill = $('[data-slot="meter-fill"]', card);
    const foot = $('[data-slot="score-foot"]', card);
    const p = data.scores.phishing;
    $('[data-slot="score-value"]', card).textContent = fmtPct(p);
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = (p * 100).toFixed(2) + "%"; }));

    const { legitimate_max: lo, phishing_min: hi } = data.thresholds;
    const marks = [];
    if (lo != null && hi != null && Math.abs(lo - hi) < 1e-12) {
      marks.push([lo, "поріг " + fmtPct(lo)]);
      foot.textContent = `Поріг рішення: ${fmtPct(lo)}. Вище — «фішинг», нижче — «легітимний».`;
    } else {
      if (lo != null) marks.push([lo, fmtPct(lo)]);
      if (hi != null) marks.push([hi, fmtPct(hi)]);
      const parts = [];
      if (lo != null) parts.push(`≤ ${fmtPct(lo)} — «легітимний»`);
      if (hi != null) parts.push(`≥ ${fmtPct(hi)} — «фішинг»`);
      if (lo != null && hi != null) parts.push("між ними — невизначено");
      foot.textContent = parts.length ? "Пороги: " + parts.join("; ") + "." : "";
    }
    marks.forEach(([t, label]) => {
      const m = el("span", "meter__mark");
      m.style.left = (t * 100).toFixed(2) + "%";
      m.dataset.label = label;
      meter.append(m);
    });
  }

  function renderExplanation(card, exp) {
    const block = $('[data-slot="explain-block"]', card);
    if (!exp || !Array.isArray(exp.contributions) || !exp.contributions.length) return;
    block.hidden = false;
    const list = $('[data-slot="factors"]', card);
    const max = Math.max(...exp.contributions.map(c => Math.abs(c.shap))) || 1;

    const legend = el("div", "factors__legend");
    legend.innerHTML = '<span><i style="background:var(--danger)"></i>до «фішинг»</span><span><i style="background:var(--ok)"></i>до «легітимний»</span>';
    list.before(legend);

    exp.contributions.forEach(c => {
      const li = el("li", "factor");
      li.dataset.dir = c.direction;
      const name = el("div");
      name.append(el("span", "factor__name", FEATURE_LABELS[c.feature] || c.feature));
      const v = el("span", "factor__value", `${c.feature} = ${fmtValue(c.feature, c.value)}`);
      name.append(v);
      const bar = el("div", "factor__bar");
      const fill = el("span");
      bar.append(fill);
      const shap = el("div", "factor__shap", (c.shap > 0 ? "+" : "") + c.shap.toFixed(2));
      shap.title = "Внесок SHAP (log-odds)";
      li.append(name, bar, shap);
      list.append(li);
      requestAnimationFrame(() => requestAnimationFrame(() => {
        fill.style.width = (Math.abs(c.shap) / max * 100).toFixed(1) + "%";
      }));
    });
    const note = [exp.note];
    if (typeof exp.other_features_shap === "number") {
      note.push(`Сумарний внесок решти ознак: ${(exp.other_features_shap > 0 ? "+" : "") + exp.other_features_shap.toFixed(2)}.`);
    }
    $('[data-slot="explain-note"]', card).textContent = note.filter(Boolean).join(" ");
  }

  function renderResult(data) {
    const frag = tpl.content.cloneNode(true);
    const card = $(".card", frag);
    const risk = data.risk_level;
    const dec = DECISIONS[data.decision] || { label: data.decision, desc: "" };
    card.dataset.risk = risk;

    $('[data-slot="icon"]', card).innerHTML = ICONS[risk] || ICONS.medium;
    $('[data-slot="label"]', card).textContent = dec.label;
    $('[data-slot="desc"]', card).textContent = dec.desc;
    $('[data-slot="risk"]', card).textContent = RISK[risk] || risk;

    renderMeter(card, data);

    $('[data-slot="url"]', card).textContent = data.url_normalized;
    const copy = $('[data-slot="copy"]', card);
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(data.url_normalized);
        copy.textContent = "Скопійовано";
      } catch {
        copy.textContent = "Не вдалося";
      }
      setTimeout(() => { copy.textContent = "Копіювати"; }, 1500);
    });

    const grid = $('[data-slot="url-parts"]', card);
    urlParts(data.url_normalized).forEach(([k, v]) => {
      const d = el("div");
      d.append(el("dt", null, k), el("dd", null, v));
      grid.append(d);
    });
    if (!grid.children.length) grid.remove();

    if (Array.isArray(data.warnings) && data.warnings.length) {
      $('[data-slot="warnings-block"]', card).hidden = false;
      const ul = $('[data-slot="warnings"]', card);
      data.warnings.forEach(w => ul.append(el("li", null, w)));
    }

    renderExplanation(card, data.explanation);

    $('[data-slot="raw"]', card).textContent = JSON.stringify(data, null, 2);
    $('[data-slot="disclaimer"]', card).textContent = data.disclaimer || "";

    if (data.model && data.model.run_id) {
      const when = fmtDate(data.model.trained_at);
      footerModel.textContent = `Модель ${data.model.run_id}` + (when ? ` · навчена ${when}` : "");
    }

    result.hidden = false;
    result.replaceChildren(frag);
  }

  // ---------- API ----------
  function describeHttpError(status, body) {
    const detail = body && body.detail;
    if (status === 503) {
      return ["Модель не завантажена", "Сервер запущено без моделі. Вкажіть PHISHGUARD_MODEL_DIR і перезапустіть API."];
    }
    if (status === 422) {
      if (detail && typeof detail === "object" && !Array.isArray(detail) && detail.reason) {
        return ["URL не можна проаналізувати", INVALID_REASONS[detail.reason] || detail.message || detail.reason];
      }
      if (Array.isArray(detail) && detail.length) {
        return ["Некоректний запит", detail.map(d => d.msg).filter(Boolean).join("; ")];
      }
      return ["URL не можна проаналізувати", null];
    }
    const msg = typeof detail === "string" ? detail : null;
    return [`Помилка сервера (${status})`, msg || "Спробуйте ще раз трохи пізніше."];
  }

  async function analyze(url, explain) {
    if (inflight) inflight.abort();
    const ctrl = new AbortController();
    inflight = ctrl;
    const timer = setTimeout(() => ctrl.abort("timeout"), TIMEOUT_MS);

    setLoading(true);
    showSkeleton();
    try {
      const res = await fetch(API_ANALYZE, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ url, explain }),
        signal: ctrl.signal,
        cache: "no-store",
        credentials: "same-origin",
      });
      let body = null;
      try { body = await res.json(); } catch { /* не JSON */ }
      if (ctrl !== inflight) return;
      if (!res.ok) {
        const [title, msg] = describeHttpError(res.status, body);
        showError(title, msg);
        return;
      }
      if (!body || !body.scores || !body.decision) {
        showError("Неочікувана відповідь API", "Сервер повернув дані в невідомому форматі.");
        return;
      }
      renderResult(body);
    } catch (err) {
      if (ctrl !== inflight) return;
      if (ctrl.signal.aborted) {
        showError("Час очікування вичерпано", "Сервер не відповів за 30 секунд.");
      } else {
        showError("Немає з'єднання з API", "Перевірте, що сервер PhishGuard запущено.");
      }
      checkHealth();   // оновити індикатор стану в шапці
    } finally {
      clearTimeout(timer);
      if (ctrl === inflight) {
        inflight = null;
        setLoading(false);
      }
    }
  }

  async function checkHealth() {
    const text = $(".status__text", modelStatus);
    try {
      const res = await fetch(API_HEALTH, { cache: "no-store" });
      const h = await res.json();
      if (h.model_loaded) {
        modelStatus.dataset.state = "ok";
        text.textContent = "Модель активна";
        if (h.run_id) modelStatus.title = "run_id: " + h.run_id;
      } else {
        modelStatus.dataset.state = "down";
        text.textContent = "Модель не завантажена";
      }
    } catch {
      modelStatus.dataset.state = "down";
      text.textContent = "API недоступний";
    }
  }

  // ---------- events ----------
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const url = input.value.trim();
    if (!url) {
      showInputError("Вставте посилання для перевірки.");
      input.focus();
      return;
    }
    if (url.length > MAX_LEN) {
      showInputError(`URL задовгий: максимум ${MAX_LEN} символів.`);
      return;
    }
    if (/\s/.test(url)) {
      showInputError("URL не повинен містити пробілів.");
      return;
    }
    clearInputError();
    analyze(url, explainToggle.checked);
  });

  input.addEventListener("input", () => { syncClear(); if (!inputError.hidden) clearInputError(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && input.value) { e.preventDefault(); clearBtn.click(); }
  });

  clearBtn.addEventListener("click", () => {
    if (inflight) { const c = inflight; inflight = null; c.abort(); setLoading(false); }
    input.value = "";
    syncClear();
    clearInputError();
    result.hidden = true;
    result.replaceChildren();
    input.focus();
  });

  syncClear();
  input.focus();
  checkHealth();
})();

"use strict";

const labels = {
  zh: {
    skip: "跳到词元对照", nav: "主导航", inspect: "逐词对照", bench: "基准结果", repro: "复现",
    category: "监督微调 / 训练目标", hero1: "同一段对话，", hero2: "权重变了吗？",
    intro: "用同一个模型重放两份微调配置，从反向传播中测出原文里的每个词元在训练损失中占多少权重。",
    inspectAction: "打开词元对照", json: "原始 JSON", plotTitle: "逐词权重剖面",
    before: "配置 A", after: "配置 B", loading: "正在读取测量记录……",
    unavailable: "暂时无法读取测量记录。", retry: "重新读取", plotEmpty: "暂无词元测量",
    caseLabel: "测量案例", explore: "逐词对照", caseSource: "案例来源 ↗",
    tokens: "词元记录", filterLabel: "词元过滤", filterAll: "全部", filterDiff: "有变化", tokenList: "选择词元",
    keyChange: "权重不同", keySame: "权重相同", keyMissing: "未测定", keyHint: "← → 切换词元", selection: "当前词元",
    runTitle: "运行汇总", config: "配置", supervised: "监督词元", templateTokens: "模板词元",
    answerWeight: "回答权重占比", loss: "损失", benchLabel: "数据集对照", datasetSource: "数据集来源 ↗",
    changedRows: "变化行", changedTokens: "变化词元", maxDelta: "最大差值", reproTitle: "在本地复现",
    commands: "复现命令", copy: "复制", copied: "已复制", copyFail: "请选择并复制命令",
    role: "角色", origin: "原文来源", position: "输入位置（从 0 计）", delta: "B − A", none: "—", nrows: "样本行", nvalid: "参考配置的有效目标词元",
    restored: "修复后的两次复测一致", unrestored: "修复后的两次复测有差异", noData: "暂无记录",
    noMatches: "本组已测词元的权重没有变化。", choose: "请选择词元", sample: "展示词元",
    page: "SFT Diff · 训练权重逐词对照", model: "模型", token: "词元", noCommands: "记录未提供命令。",
    plotExplain: "同尺度 · 权重绝对值", notes: "测量说明", prev: "前一个词元", next: "后一个词元",
    unknownRows: "含未辨识项的行", unknownTargets: "未辨识目标", coverage: "有效目标总数含未辨识项。最大差值只采用两侧系数均已测定的词元。同一行可以同时有已确认的变化和未辨识项。",
    environment: "版本与数据指纹", modelRev: "模型版本", dataRev: "数据版本", dataHash: "数据 SHA-256", threads: "CPU 线程",
    originFilter: "来源字段", allOrigins: "全部字段", fieldEmpty: "所选字段中没有符合条件的词元。", cwd: "安装 SFT Diff 后，从仓库根目录运行。", setup: "安装说明 ↗",
    extraTargets: "变化词元也计入了新加入监督的目标，所以可能多于参考配置的有效目标数。"
  },
  en: {
    skip: "Skip to the token comparison", nav: "Primary navigation", inspect: "Token inspector", bench: "Benchmark", repro: "Reproduce",
    category: "Supervised fine-tuning / Objective", hero1: "Same dialogue.", hero2: "Same weights?",
    intro: "Replay two fine-tuning configurations on the same model. Use the backward pass to measure how much each token in the source text counts toward the loss.",
    inspectAction: "Inspect the tokens", json: "Raw JSON", plotTitle: "Token weight profile",
    before: "Run A", after: "Run B", loading: "Loading measured results…",
    unavailable: "The measurement file could not be loaded.", retry: "Try again", plotEmpty: "No token measurements available",
    caseLabel: "Measured case", explore: "Token inspector", caseSource: "Case source ↗",
    tokens: "Recorded tokens", filterLabel: "Filter tokens", filterAll: "All", filterDiff: "Changed", tokenList: "Select a token",
    keyChange: "Different weight", keySame: "Same weight", keyMissing: "Unmeasured", keyHint: "← → Select token", selection: "Selected token",
    runTitle: "Run summary", config: "Configuration", supervised: "Supervised tokens", templateTokens: "Template tokens",
    answerWeight: "Answer weight share", loss: "Loss", benchLabel: "Dataset comparison", datasetSource: "Dataset source ↗",
    changedRows: "Changed rows", changedTokens: "Changed tokens", maxDelta: "Max. delta", reproTitle: "Reproduce locally",
    commands: "Reproduction commands", copy: "Copy", copied: "Copied", copyFail: "Select and copy the commands",
    role: "Role", origin: "Source", position: "Input position (0-based)", delta: "B − A", none: "—", nrows: "Sample rows", nvalid: "Valid targets in reference run",
    restored: "Corrected runs agree", unrestored: "Corrected runs differ", noData: "No records available",
    noMatches: "The measured tokens have the same weight in both runs.", choose: "Select a token", sample: "Shown tokens",
    page: "SFT Diff · Token weight inspector", model: "Model", token: "Token", noCommands: "No commands supplied in the record.",
    plotExplain: "Shared scale · magnitude", notes: "Measurement notes", prev: "Previous token", next: "Next token",
    unknownRows: "Rows with unresolved items", unknownTargets: "Unresolved targets", coverage: "Valid targets include unresolved items. The maximum difference uses tokens with measured weights on both sides. A row can contain both a confirmed change and an unresolved item.",
    environment: "Versions and data fingerprint", modelRev: "Model revision", dataRev: "Dataset revision", dataHash: "Data SHA-256", threads: "CPU threads",
    originFilter: "Source field", allOrigins: "All fields", fieldEmpty: "No tokens match this field and filter.", cwd: "Install SFT Diff and run from the repository root.", setup: "Installation guide ↗",
    extraTargets: "Changed tokens include newly supervised targets, so their count can exceed the reference run’s valid targets."
  }
};
const knownText = new Map([
  ["Assistant role header · Prime-RL #2492", "助手角色标记 · Prime-RL #2492"],
  ["Local loss-path replay of the reported mask change with SmolLM2 and the upstream Hi / Hello world! regression fixture.", "在本地用 SmolLM2 和上游的「Hi / Hello world!」测试对话，重放报告中的监督掩码变化。"],
  ["Restored means the corrected configuration matched its first run after toggling the old mask back on and fixing it again. Local tokenizer and checkpoint differ from the upstream issue.", "切回旧掩码后再次修复，两次修复所得的权重一致。本地使用的分词器与模型检查点和上游报告不同。"],
  ["First rows in original test order. CPU FP32, 256-token right truncation, logical batch 4. Weight differences use absolute tolerance 1e-7 and relative tolerance 1e-5. This is a supervision regression benchmark.", "按测试集原顺序抽取开头的样本。使用 CPU FP32，向右截断至 256 个词元，每个逻辑批次含 4 个样本。以绝对容差 1e-7、相对容差 1e-5 判定权重变化，衡量监督目标回归。"],
  ["Role header included", "监督助手角色标记"], ["Role header excluded", "排除助手角色标记"],
  ["Fixed reference", "修复后的参考配置"], ["Equivalent microbatch split", "等价的微批次拆分"],
  ["Assistant header supervised", "监督助手角色标记"], ["Mean of microbatch means", "对各微批次的均值取平均"]
]);
const fieldNames = {
  zh: {header:"角色标记", content:"正文", eos:"结束符", template:"模板", mixed:"跨字段"},
  en: {header:"Role header", content:"Content", eos:"End marker", template:"Template", mixed:"Mixed"}
};

const byId = id => document.getElementById(id);
const el = (tag, value) => {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  return node;
};
let lang = "zh";
try { if (localStorage.getItem("sft-diff.language") === "en") lang = "en"; } catch { /* Browser storage is optional. */ }
const tr = key => labels[lang][key];
let data = null;
let loadStatus = "loading";
let selected = -1;
let changedOnly = false;
let originFilter = "";
let copyTimer;
const number = value => typeof value === "number" && Number.isFinite(value);
const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
const measured = t => number(t.before) && number(t.after);
const changed = t => measured(t) && Math.abs(t.before - t.after) > Math.max(1e-7, 1e-5 * Math.max(Math.abs(t.before), Math.abs(t.after)));
function display(value) {
  if (typeof value === "string") return lang === "zh" ? knownText.get(value) ?? value : value;
  if (value == null) return "";
  if (record(value) && (typeof value.zh === "string" || typeof value.en === "string")) {
    return value[lang] || value.en || value.zh;
  }
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}
function fmt(value) {
  if (!number(value)) return tr("keyMissing");
  if (value === 0) return "0";
  if (Math.abs(value) < .0001) return value.toExponential(3).replace(/\.?(0+)(?=e)/, "");
  return Number(value.toPrecision(7)).toString();
}
function count(value) {
  return number(value) ? value.toLocaleString(lang === "zh" ? "zh-CN" : "en-US") : tr("none");
}
function percent(value) {
  return number(value) ? new Intl.NumberFormat(lang === "zh" ? "zh-CN" : "en-US", {
    style: "percent", maximumFractionDigits: 2
  }).format(value) : tr("keyMissing");
}
function visibleText(text) {
  if (text === "") return "∅";
  return String(text ?? "").replace(/\r\n|\n|\r/g, "↵").replace(/\t/g, "⇥").replace(/^ +$|^ +| +$/g, spaces => "␠".repeat(spaces.length));
}
function safeLink(node, url) {
  try {
    const target = new URL(url);
    if (!["https:", "http:"].includes(target.protocol)) throw new Error();
    node.href = target.href;
    node.hidden = false;
  } catch {
    node.removeAttribute("href");
    node.hidden = true;
  }
}
function translatedLayout() {
  document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
  document.title = tr("page");
  document.querySelectorAll("[data-i]").forEach(node => { node.textContent = tr(node.dataset.i); });
  document.querySelectorAll("[data-ia]").forEach(node => { node.setAttribute("aria-label", tr(node.dataset.ia)); });
  byId("language").textContent = lang === "en" ? "中文" : "EN";
  byId("language").setAttribute("aria-label", lang === "en" ? "切换为中文" : "Switch to English");
  render();
}
function currentTokens() {
  return data.case.tokens.map((token, index) => ({ token, index }))
    .filter(({token}) => (!changedOnly || changed(token)) && (!originFilter || token.origin === originFilter));
}
function renderProfile() {
  const profile = byId("profile");
  profile.replaceChildren();
  const tokens = data?.case.tokens ?? [];
  ["a", "b"].forEach((tag, i) => {
    const name = display(data?.case.runs[i]?.name);
    byId("plot-name-" + tag).textContent = name ? tag.toUpperCase() + " · " + name : tr(i ? "after" : "before");
  });
  const axisLabels = byId("profile-axis");
  axisLabels.replaceChildren();
  axisLabels.hidden = !tokens.length || tokens.length > 16;
  axisLabels.style.setProperty("--cols", tokens.length || 1);
  if (!axisLabels.hidden) tokens.forEach((token, i) => {
    const label = el("span", visibleText(token.text));
    label.classList.toggle("is-selected", selected === i);
    axisLabels.append(label);
  });
  const values = tokens.flatMap(t => [t.before, t.after]).filter(number);
  const active = tokens[selected];
  byId("plot-readout").hidden = !active;
  if (active) {
    byId("plot-token").textContent = visibleText(active.text);
    byId("plot-values").textContent = fmt(active.before) + " → " + fmt(active.after);
    const available = currentTokens().length > 1;
    byId("plot-prev").disabled = !available;
    byId("plot-next").disabled = !available;
  }
  if (!values.length) {
    delete profile.dataset.ready;
    const placeholder = el("span", loadStatus === "loading" ? tr("loading") : tr("plotEmpty"));
    placeholder.className = "profile-placeholder";
    profile.append(placeholder);
    byId("plot-note").textContent = "";
    return;
  }
  const scale = values.reduce((max, v) => Math.max(max, Math.abs(v)), 0);
  profile.style.setProperty("--cols", tokens.length);
  profile.style.setProperty("--marker-x", (100 * selected / tokens.length) + "%");
  profile.style.setProperty("--marker-w", (100 / tokens.length) + "%");
  if (selected >= 0) profile.dataset.ready = "true";
  else delete profile.dataset.ready;
  const axis = el("div");
  axis.className = "zero";
  for (const [row, property] of ["before", "after"].entries()) {
    const lane = el("div");
    lane.className = "plot-lane" + (row ? " bottom" : "");
    tokens.forEach((t, i) => {
      const bar = el("i");
      const v = t[property];
      bar.style.height = !number(v) ? "100%" : scale ? (Math.abs(v) / scale * 94) + "%" : "0";
      bar.classList.toggle("missing", !number(v));
      bar.classList.toggle("is-selected", selected === i);
      lane.append(bar);
    });
    if (row) profile.append(axis);
    profile.append(lane);
  }
  byId("plot-note").textContent = tr("plotExplain") + (tokens.some(t => !measured(t)) ? (lang === "zh" ? " · 斜线为未测定" : " · hatched = unmeasured") : "");
}
function renderNotes(id, notes) {
  const area = byId(id);
  area.replaceChildren();
  const list = (Array.isArray(notes) ? notes : [notes]).map(display).filter(Boolean);
  if (list.length) {
    area.setAttribute("aria-label", tr("notes"));
    list.forEach(note => area.append(el("p", note)));
  }
}
function tableRows(id, rows, columns, runLabels = false) {
  const body = byId(id);
  body.replaceChildren();
  if (!rows.length) {
    const row = el("tr");
    const cell = el("td", tr("noData"));
    cell.colSpan = columns.length + 1;
    row.append(cell);
    body.append(row);
  }
  rows.forEach((entry, index) => {
    const row = el("tr");
    const name = el("td");
    if (runLabels && index < 2) {
      const badge = el("span", index === 0 ? "A" : "B");
      badge.className = index === 0 ? "run-label" : "run-label b";
      name.append(badge);
    }
    name.append(document.createTextNode(display(entry.name) || tr("none")));
    row.append(name);
    columns.forEach(([key, formatter]) => {
      const cell = el("td", formatter(entry[key]));
      if (number(entry[key])) cell.title = String(entry[key]);
      row.append(cell);
    });
    body.append(row);
  });
}
function renderInspector() {
  const origins = [...new Set(data.case.tokens.map(token => token.origin).filter(origin => typeof origin === "string" && origin))];
  const fieldSelect = byId("origin-filter");
  const originOptions = [["",tr("allOrigins")], ...origins.map(origin => [origin,fieldNames[lang][origin] || origin])];
  fieldSelect.replaceChildren(...originOptions.map(([value, text]) => {
    const option = el("option",text);
    option.value = value;
    return option;
  }));
  fieldSelect.value = originFilter;
  byId("origin-filter-wrap").hidden = origins.length < 2;
  const visible = currentTokens();
  if (!visible.some(item => item.index === selected)) selected = visible[0]?.index ?? -1;
  byId("all").setAttribute("aria-pressed", String(!changedOnly));
  byId("changed").setAttribute("aria-pressed", String(changedOnly));
  byId("token-count").textContent = visible.length + " / " + data.case.tokens.length;
  byId("unknown-key").hidden = !data.case.tokens.some(token => !measured(token));
  const list = byId("token-list");
  list.replaceChildren();
  visible.forEach(({token, index}) => {
    const button = el("button", visibleText(token.text));
    button.type = "button";
    button.className = "token";
    button.classList.toggle("diff", changed(token));
    button.classList.toggle("unknown", !measured(token));
    button.dataset.index = index;
    button.tabIndex = selected === index ? 0 : -1;
    button.setAttribute("aria-pressed", String(selected === index));
    const status = measured(token) ? tr(changed(token) ? "keyChange" : "keySame") : tr("keyMissing");
    button.setAttribute("aria-label", tr("token") + " " + (index + 1) + " · " + visibleText(token.text) + " · " + status);
    button.title = fmt(token.before) + " → " + fmt(token.after);
    list.append(button);
  });
  byId("token-empty").hidden = visible.length > 0;
  byId("token-empty").textContent = tr(!data.case.tokens.length ? "noData" : originFilter ? "fieldEmpty" : "noMatches");
  const token = data.case.tokens[selected];
  byId("detail-index").textContent = token ? (selected + 1) + " / " + data.case.tokens.length : "";
  byId("detail-token").textContent = token ? visibleText(token.text) : tr("choose");
  const weights = byId("detail-weights");
  const attributes = byId("detail-attrs");
  weights.replaceChildren();
  attributes.replaceChildren();
  if (token) {
    ["before","after"].forEach(key => {
      const item = el("div");
      item.className = "weight";
      const value = el("strong", fmt(token[key]));
      if (number(token[key])) value.title = String(token[key]);
      item.append(el("small", tr(key)), value);
      if (typeof token[key + "_status"] === "string") item.append(el("code", token[key + "_status"]));
      weights.append(item);
    });
    const delta = measured(token) ? token.after - token.before : null;
    const fields = [[tr("delta"), number(delta) && delta > 0 ? "+" + fmt(delta) : fmt(delta)],
      [tr("role"), display(token.role)], [tr("origin"), fieldNames[lang][token.origin] || display(token.origin)]];
    if (Number.isInteger(token.position)) fields.push([tr("position"), String(token.position)]);
    fields.forEach(([name, value]) => {
      attributes.append(el("dt", name), el("dd", value || tr("none")));
    });
  }
  renderProfile();
}
function render() {
  const state = byId("load-state");
  state.hidden = loadStatus === "ready";
  byId("report").hidden = loadStatus !== "ready";
  byId("hero-measure").hidden = true;
  if (loadStatus !== "ready") {
    renderProfile();
    state.replaceChildren(el("p", tr(loadStatus === "loading" ? "loading" : "unavailable")));
    if (loadStatus === "error") {
      const retry = el("button", tr("retry"));
      retry.type = "button";
      retry.addEventListener("click", load);
      state.append(retry);
    }
    return;
  }
  const sample = data.case;
  const bench = data.benchmark;
  if (sample.runs.length >= 2 && sample.runs.slice(0,2).some(run => Object.hasOwn(run, "answer_weight"))) {
    byId("hero-measure").hidden = false;
    byId("share-a").textContent = percent(sample.runs[0].answer_weight);
    byId("share-b").textContent = percent(sample.runs[1].answer_weight);
  }
  byId("case-title").textContent = display(sample.title);
  byId("case-description").textContent = display(sample.description);
  safeLink(byId("case-source"), sample.source_url);
  safeLink(byId("data-source"), bench.source_url);
  if (data.repo) document.querySelectorAll("[data-repo]").forEach(node => safeLink(node, data.repo));
  renderInspector();
  const caseFields = [["supervised",count],["template_tokens",count],["answer_weight",percent],["loss",fmt]];
  const hasUnknownCase = sample.runs.some(run => run.unresolved_targets > 0);
  byId("case-unresolved").hidden = !hasUnknownCase;
  if (hasUnknownCase) caseFields.push(["unresolved_targets",count]);
  tableRows("runs", sample.runs, caseFields, true);
  const restored = byId("restored");
  restored.hidden = typeof sample.restored !== "boolean";
  restored.textContent = sample.restored ? tr("restored") : tr("unrestored");
  restored.classList.toggle("warn", sample.restored === false);
  byId("dataset").textContent = display(bench.dataset);
  byId("model").textContent = display(bench.model) ? tr("model") + " / " + display(bench.model) : "";
  const totals = byId("bench-numbers");
  totals.replaceChildren();
  [[bench.rows,"nrows"],[bench.valid_tokens,"nvalid"]].forEach(([metric, name]) => {
    const item = el("div");
    item.append(el("b",count(metric)), el("span",tr(name)));
    totals.append(item);
  });
  const benchFields = [["changed_rows",count],["changed_tokens",count],["max_delta",fmt]];
  const hasUnknownRows = bench.runs.some(run => run.unresolved_rows > 0);
  const hasUnknownTargets = bench.runs.some(run => run.unresolved_targets > 0);
  byId("changed-note").hidden = !number(bench.valid_tokens) || !bench.runs.some(run => run.changed_tokens > bench.valid_tokens);
  byId("bench-unknown-rows").hidden = !hasUnknownRows;
  byId("bench-unknown-targets").hidden = !hasUnknownTargets;
  byId("coverage-note").hidden = !hasUnknownRows && !hasUnknownTargets;
  if (hasUnknownRows) benchFields.push(["unresolved_rows",count]);
  if (hasUnknownTargets) benchFields.push(["unresolved_targets",count]);
  tableRows("bench-runs", bench.runs, benchFields);
  renderNotes("case-notes", sample.notes);
  renderNotes("bench-notes", bench.notes);
  renderNotes("meta-notes", data.metadata?.notes);
  const versions = byId("versions");
  versions.replaceChildren();
  [[tr("modelRev"),bench.model_revision], [tr("dataRev"),bench.data_revision], [tr("dataHash"),bench.data_sha256],
    ["PyTorch",bench.torch], ["Transformers",bench.transformers], ["Python",bench.python], [tr("threads"),bench.threads]]
    .filter(([,value]) => value !== null && value !== undefined && value !== "")
    .forEach(([label,value]) => versions.append(el("dt",label), el("dd",String(value))));
  byId("bench-details").hidden = !versions.children.length;
  const command = Array.isArray(data.reproduce) ? data.reproduce.join("\n") : display(data.reproduce);
  byId("command").textContent = command || tr("noCommands");
  byId("copy").disabled = !command;
}
function select(index, focus) {
  selected = index;
  renderInspector();
  if (focus) byId("token-list").querySelector('[tabindex="0"]')?.focus({preventScroll:true});
}
[["plot-prev",-1],["plot-next",1]].forEach(([id, direction]) => {
  byId(id).addEventListener("click", () => {
    const choices = currentTokens();
    const index = choices.findIndex(item => item.index === selected);
    if (choices.length) select(choices[(index + direction + choices.length) % choices.length].index, false);
  });
});
byId("profile").addEventListener("click", event => {
  if (!data?.case.tokens.length) return;
  const box = byId("profile").getBoundingClientRect();
  const index = Math.max(0, Math.min(data.case.tokens.length - 1, Math.floor((event.clientX - box.left) / box.width * data.case.tokens.length)));
  if (changedOnly && !changed(data.case.tokens[index])) changedOnly = false;
  if (originFilter && originFilter !== data.case.tokens[index].origin) originFilter = "";
  select(index, false);
});
byId("token-list").addEventListener("click", event => {
  const button = event.target.closest("button[data-index]");
  if (button) select(Number(button.dataset.index), true);
});
byId("token-list").addEventListener("keydown", event => {
  const keys = ["ArrowRight","ArrowLeft","Home","End"];
  if (!keys.includes(event.key)) return;
  const choices = currentTokens();
  if (!choices.length) return;
  event.preventDefault();
  const current = choices.findIndex(item => item.index === selected);
  let next;
  if (event.key === "Home") next = 0;
  else if (event.key === "End") next = choices.length - 1;
  else next = (current + (event.key === "ArrowRight" ? 1 : -1) + choices.length) % choices.length;
  select(choices[next].index, true);
  byId("token-list").querySelector('[tabindex="0"]')?.scrollIntoView({block:"nearest", inline:"nearest"});
});
[["all",false],["changed",true]].forEach(([id, value]) => {
  byId(id).addEventListener("click", () => { changedOnly = value; renderInspector(); });
});
byId("origin-filter").addEventListener("change", event => {
  originFilter = event.target.value;
  renderInspector();
});
byId("language").addEventListener("click", () => {
  lang = lang === "zh" ? "en" : "zh";
  try { localStorage.setItem("sft-diff.language", lang); } catch { /* Optional. */ }
  translatedLayout();
});
byId("copy").addEventListener("click", async () => {
  const button = byId("copy");
  clearTimeout(copyTimer);
  try {
    await navigator.clipboard.writeText(byId("command").textContent);
    button.textContent = tr("copied");
  } catch {
    const range = document.createRange();
    range.selectNodeContents(byId("command"));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    button.textContent = tr("copyFail");
  }
  copyTimer = setTimeout(() => { button.textContent = tr("copy"); }, 2200);
});
async function load() {
  data = null;
  loadStatus = "loading";
  render();
  try {
    const response = await fetch("./data/showcase.json", {cache:"no-cache"});
    if (!response.ok) throw new Error();
    const payload = await response.json();
    if (!record(payload.case) || !record(payload.benchmark) ||
        ![payload.case.runs, payload.case.tokens, payload.benchmark.runs].every(items => Array.isArray(items) && items.every(record))) throw new Error();
    data = payload;
    selected = payload.case.tokens.findIndex(changed);
    if (selected < 0 && payload.case.tokens.length) selected = 0;
    changedOnly = false;
    originFilter = "";
    loadStatus = "ready";
  } catch {
    loadStatus = "error";
  }
  render();
}
translatedLayout();
load();

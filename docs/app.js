"use strict";

const labels = {
  zh: {
    preTitle: "截断后还剩多少回答？", preText: "用同一分词器预检 64 条对话，只改变从右侧截断的长度。有效目标是保留下来、确实可供前一个位置预测的词元。",
    preLimit: "长度上限", preEmpty: "有效目标为零的对话", preTargets: "可训练词元总数",
    preMethod: "每条对话的计数均用该版本的 ChatML 消息边界独立核对。此处只读取分词器和标签；损失系数见上方的反向传播实验。",
    preReport: "打开逐条预检示例", preCapture: "捕获实际 TRL 标签",
    skip: "跳到词元对照", nav: "主导航", inspect: "逐词对照", bench: "基准实验", repro: "复现",
    category: "监督微调差异检查器", hero1: "哪些词，", hero2: "算进了训练", heroMark: "？",
    localAction: "本地复现", proofTitle: "修订对照", assistantReply: "助手回答", revision: "选择运行", oldRun: "A · 修复前", newRun: "B · 修复后",
    play: "播放修订", pause: "暂停", resume: "继续", replay: "重看修订", manual: "逐步查看", nextFrame: "下一步", keyRemoved: "退出监督", keyRetained: "权重改变", rowChart: "每组对照中发生变化的样本",
    experimentGuide: "实验复现指南 ↗", rawRuns: "查看四次运行记录 ↗", realReport: "打开本次 CLI 报告 ↗",
    intro: "同一个模型，同一段对话。对照两份微调配置，找出哪些词元参与训练，以及每个词元在损失中占多少权重。",
    inspectAction: "逐词检查", json: "原始 JSON", plotTitle: "逐词权重剖面",
    before: "配置 A", after: "配置 B", loading: "正在读取测量记录……",
    unavailable: "暂时无法读取测量记录。", retry: "重新读取", plotEmpty: "暂无词元测量",
    caseLabel: "训练样本", explore: "逐词对照", caseSource: "案例来源 ↗",
    tokens: "词元记录", filterLabel: "词元过滤", filterAll: "全部", filterDiff: "有变化", tokenList: "选择词元",
    keyChange: "权重不同", keySame: "权重相同", keyMissing: "未测定", keyHint: "← → 切换词元", selection: "当前词元",
    runTitle: "运行汇总", config: "配置", supervised: "监督词元", templateTokens: "模板词元",
    answerWeight: "正文权重占比", loss: "损失", benchLabel: "验证与对照", datasetSource: "数据集来源 ↗",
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
    preTitle: "What survives truncation?", preText: "The same tokenizer processes 64 conversations at three right-truncation limits. A valid target is a retained label the previous position can predict.",
    preLimit: "Token limit", preEmpty: "Conversations with zero targets", preTargets: "Total valid targets",
    preMethod: "We checked each row against an independent count from the pinned ChatML message boundaries. This check reads tokenization and labels only. The experiment above measures weights by backpropagation.",
    preReport: "Read a per-conversation preflight", preCapture: "Capture labels from TRL",
    skip: "Skip to the token comparison", nav: "Primary navigation", inspect: "Token inspector", bench: "Benchmark", repro: "Reproduce",
    category: "Supervised fine-tuning inspector", hero1: "Which tokens", hero2: "count", heroMark: "?",
    localAction: "Run locally", proofTitle: "Revision proof", assistantReply: "Assistant reply", revision: "Select a run", oldRun: "A · Before", newRun: "B · After",
    play: "Play revision", pause: "Pause", resume: "Resume", replay: "Replay", manual: "Step through", nextFrame: "Next step", keyRemoved: "Supervision removed", keyRetained: "Weight changed", rowChart: "Conversations affected by each change",
    experimentGuide: "Experiment guide ↗", rawRuns: "All four recorded runs ↗", realReport: "Open the CLI report ↗",
    intro: "One model, one conversation, two fine-tuning configurations. See exactly which tokens contribute to the loss and how much weight each receives.",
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
let filterMode = "all";
let originFilter = "";
let copyTimer;
let activeRun = 1;
let playbackTimer = null;
let playbackPhase = null;
let playbackDeadline = 0;
let remainingTime = 0;
const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
let proofSelection = null;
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
  byId("language").setAttribute("aria-label", lang === "en" ? "中文 · 切换为中文" : "EN · Switch to English");
  render();
}
function currentTokens() {
  return data.case.tokens.map((token, index) => ({ token, index }))
    .filter(({token}) => (filterMode === "all" || (filterMode === "removed" ? removed(token) : changed(token))) && (!originFilter || token.origin === originFilter));
}
function removed(token) {
  return token.before_status === "measured" && token.after_status === "masked";
}

function proofMessage() {
  if (!data) return "";
  const tokens = data.case.tokens;
  if (proofSelection !== null && tokens[proofSelection]) {
    const token = tokens[proofSelection];
    const position = Number.isInteger(token.position) ? "#" + token.position + "  ·  " : "";
    return position + visibleText(token.text) + "  ·  " + percent(token.before) + " → " + percent(token.after);
  }
  const runs = data.case.runs;
  if (playbackPhase === 0) {
    return lang === "zh" ? "修复前，" + count(runs[0]?.supervised) + " 个词元参与训练。"
      : "Before the fix, " + count(runs[0]?.supervised) + " tokens contributed to the loss.";
  }
  if (playbackPhase === 2) {
    const content = tokens.filter(t => t.role === "assistant" && t.origin === "content" && t.before > 0 && t.after > 0);
    const a = percent(runs[0]?.answer_weight);
    const b = percent(runs[1]?.answer_weight);
    return lang === "zh" ? "保留的 " + content.length + " 个正文词元，权重占比从 " + a + " 变为 " + b + "。"
      : content.length + " retained reply tokens. Their share changes from " + a + " to " + b + ".";
  }
  const excluded = tokens.filter(removed);
  const names = new Map();
  excluded.forEach(token => {
    const key = visibleText(token.text);
    names.set(key, (names.get(key) ?? 0) + 1);
  });
  const list = Array.from(names, ([name, times]) => name + (times > 1 ? " ×" + times : "")).join(" · ");
  const lead = lang === "zh" ? excluded.length + " 个词元退出监督" : excluded.length + (excluded.length === 1 ? " token excluded" : " tokens excluded");
  return list ? lead + "　" + list : lead;
}

function renderRevision() {
  const proof = document.querySelector(".proof");
  proof.dataset.run = activeRun === 0 ? "before" : "after";
  if (playbackPhase === null) delete proof.dataset.phase;
  else proof.dataset.phase = String(playbackPhase);
  const run = data?.case.runs[activeRun];
  const maxTargets = Math.max(0, ...(data?.case.runs ?? []).map(entry => entry.supervised).filter(number));
  proof.style.setProperty("--active-targets", maxTargets && number(run?.supervised) ? run.supervised / maxTargets : 0);
  proof.style.setProperty("--active-share", number(run?.answer_weight) ? run.answer_weight : 0);
  ["step-before", "step-after"].forEach((id, index) => {
    byId(id).setAttribute("aria-pressed", String(index === activeRun));
    byId(id).disabled = !data;
  });
  byId("play-proof").disabled = !data;
  const automatic = playbackTimer !== null;
  let action = motionPreference.matches ? "manual" : "play";
  if (automatic) action = "pause";
  else if (playbackPhase === 2) action = "replay";
  else if (playbackPhase !== null) action = motionPreference.matches ? "nextFrame" : "resume";
  byId("play-label").textContent = tr(action);
  byId("play-proof").querySelector(".play-icon").textContent = automatic ? "Ⅱ" : "▷";
  byId("proof-unit").textContent = playbackPhase === null ? "×" : String(playbackPhase + 1) + "/3";
  byId("proof-annotation").textContent = proofMessage();
  proof.classList.toggle("probed", proofSelection !== null);
}

function renderProof() {
  const sample = data?.case;
  const tokens = sample?.tokens ?? [];
  const lines = byId("proof-lines");
  lines.replaceChildren();
  byId("proof-metrics").hidden = !sample?.runs?.length;
  byId("proof-model").textContent = sample?.model?.split("/").pop() || "";
  const reply = byId("proof-reply");
  reply.textContent = tokens.filter(t => t.role === "assistant" && t.origin === "content").map(t => t.text).join("") || "…";
  const scale = Math.max(0, ...tokens.flatMap(t => [t.before,t.after]).filter(number).map(Math.abs));
  ["before", "after"].forEach((key, rowIndex) => {
    const run = sample?.runs[rowIndex];
    const suffix = rowIndex ? "b" : "a";
    byId("targets-" + suffix).textContent = count(run?.supervised);
    byId("share-" + suffix).textContent = percent(run?.answer_weight);
    if (!tokens.length) return;
    const row = el("div");
    row.className = "proof-row " + key;
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", tr(rowIndex ? "newRun" : "oldRun"));
    const heading = el("span", rowIndex ? "B" : "A");
    heading.className = "lane-name";
    heading.setAttribute("aria-hidden", "true");
    row.append(heading);
    tokens.forEach((token, index) => {
      const cell = el("button");
      const value = token[key];
      const isKnown = number(value);
      cell.type = "button";
      cell.className = "punch";
      cell.dataset.index = String(index);
      cell.dataset.row = String(rowIndex);
      cell.tabIndex = index === (proofSelection ?? 0) ? 0 : -1;
      cell.setAttribute("aria-pressed", String(proofSelection === index && activeRun === rowIndex));
      cell.setAttribute("aria-label", [Number.isInteger(token.position) ? "#" + token.position : "", visibleText(token.text), percent(value)].filter(Boolean).join(" · "));
      cell.title = visibleText(token.text) + " · " + percent(value);
      cell.classList.toggle("excluded", isKnown && value === 0);
      cell.classList.toggle("unmeasured", !isKnown);
      cell.classList.toggle("body-token", token.origin === "content");
      cell.classList.toggle("selected", proofSelection === index);
      cell.style.setProperty("--weight", scale && isKnown ? Math.abs(value) / scale : 0);
      cell.append(el("i"));
      if (!isKnown || value === 0) {
        const mark = el("span", isKnown ? "×" : "?");
        mark.setAttribute("aria-hidden", "true");
        cell.append(mark);
      }
      row.append(cell);
    });
    lines.append(row);
  });
  renderRevision();
}

function pausePlayback() {
  if (playbackTimer === null) return;
  clearTimeout(playbackTimer);
  playbackTimer = null;
  remainingTime = Math.max(0, playbackDeadline - performance.now());
}
function stopPlayback() {
  pausePlayback();
  playbackPhase = null;
  remainingTime = 0;
}
function schedulePhase(delay) {
  playbackDeadline = performance.now() + delay;
  playbackTimer = setTimeout(() => showPhase(playbackPhase + 1), delay);
}
function showPhase(phase) {
  pausePlayback();
  playbackPhase = phase;
  proofSelection = null;
  activeRun = phase === 0 ? 0 : 1;
  if (phase < 2 && !motionPreference.matches) schedulePhase(phase === 0 ? 2100 : 3000);
  renderProof();
  byId("proof-live").textContent = proofMessage();
}
function setRevision(index) {
  stopPlayback();
  activeRun = index;
  proofSelection = null;
  renderProof();
  const run = data?.case.runs[index];
  if (run) {
    byId("proof-live").textContent = [display(run.name), tr("supervised") + " " + count(run.supervised), tr("answerWeight") + " " + percent(run.answer_weight)].join(" · ");
  }
}
function inspectPunch(index, row, focus) {
  if (!data?.case.tokens[index]) return;
  stopPlayback();
  activeRun = row;
  proofSelection = index;
  const token = data.case.tokens[index];
  if (!currentTokens().some(item => item.index === index)) filterMode = "all";
  if (originFilter && token.origin !== originFilter) originFilter = "";
  select(index, false);
  byId("proof-live").textContent = proofMessage();
  if (focus) byId("proof-lines").querySelector(`[data-index="${index}"][data-row="${row}"]`)?.focus({preventScroll: true});
}
let selectedBenchmarkName;

function renderBenchChart(bench) {
  const chart = byId("bench-chart");
  chart.replaceChildren();
  const comparisons = (bench.runs || []).slice(1);
  chart.parentElement.hidden = !bench.rows || !comparisons.length;
  if (!bench.rows || !comparisons.length) return;
  const labels = lang === "zh" ? {
    select: "选择一组配置，查看变化来源", targets: "个词元发生变化",
    state: "监督状态变化", weight: "仅权重变化", other: "其他差异", empty: "两份配置的训练信号在设定容差内一致。"
  } : {
    select: "Select a configuration to inspect the changes", targets: "changed tokens",
    state: "Supervision changed", weight: "Weight only", other: "Other differences", empty: "Both configurations agree within the comparison tolerance."
  };
  const choices = el("div");
  choices.className = "bench-choices";
  choices.setAttribute("role", "group");
  choices.setAttribute("aria-label", labels.select);
  const detail = el("div");
  detail.className = "bench-breakdown";
  detail.id = "bench-breakdown";
  detail.setAttribute("aria-live", "polite");
  detail.setAttribute("aria-atomic", "true");
  const buttons = comparisons.map(run => {
    const item = el("button");
    item.type = "button";
    item.className = "chart-item";
    item.setAttribute("aria-controls", detail.id);
    const top = el("span");
    top.className = "chart-label";
    top.append(el("span", display(run.name)), el("b", count(run.changed_rows) + " / " + count(bench.rows)));
    const track = el("span");
    track.className = "chart-track";
    track.setAttribute("aria-hidden", "true");
    const fill = el("i");
    const fraction = number(run.changed_rows) && bench.rows > 0 ? run.changed_rows / bench.rows : 0;
    fill.style.width = (100 * Math.max(0, Math.min(1, fraction))) + "%";
    track.append(fill);
    item.append(top, track);
    item.addEventListener("click", () => selectRun(run));
    choices.append(item);
    return item;
  });
  function selectRun(run) {
    selectedBenchmarkName = run.name;
    buttons.forEach((button, index) => button.setAttribute("aria-pressed", String(comparisons[index] === run)));
    const total = run.changed_tokens;
    const headline = el("p");
    headline.className = "breakdown-heading";
    headline.append(el("strong", count(total)), document.createTextNode(" " + labels.targets));
    detail.replaceChildren(headline);
    if (total === 0) {
      detail.append(el("p", labels.empty));
      return;
    }
    if (!number(total) || !run.stages) return;
    const supervision = run.stages.supervision || 0;
    const weight = run.stages.weight || 0;
    const parts = [[labels.state, supervision, "state"], [labels.weight, weight, "weight"]];
    if (total > supervision + weight) parts.push([labels.other, total - supervision - weight, "other"]);
    const bar = el("div");
    bar.className = "breakdown-bar";
    bar.setAttribute("aria-hidden", "true");
    const key = el("ul");
    key.className = "breakdown-key";
    parts.forEach(([label, value, kind]) => {
      const segment = el("span");
      segment.className = kind;
      segment.style.flexGrow = String(value);
      bar.append(segment);
      const entry = el("li");
      entry.className = kind;
      entry.append(el("b", count(value)), document.createTextNode(" " + label));
      key.append(entry);
    });
    detail.append(bar, key);
  }
  chart.append(el("p", labels.select), choices, detail);
  selectRun(comparisons.find(run => run.name === selectedBenchmarkName)
    || comparisons.find(run => run.stages?.supervision > 0) || comparisons[0]);
}
function renderNotes(id, notes) {
  const area = byId(id);
  area.replaceChildren();
  const list = (Array.isArray(notes) ? notes : [notes]).map(display).filter(Boolean);
  if (list.length) {
    area.setAttribute("role", "group");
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
  if (proofSelection !== null) proofSelection = selected >= 0 ? selected : null;
  ["all", "changed", "removed"].forEach(mode => byId(mode).setAttribute("aria-pressed", String(filterMode === mode)));
  byId("token-count").textContent = visible.length + " / " + data.case.tokens.length;
  byId("unknown-key").hidden = !data.case.tokens.some(token => !measured(token));
  const list = byId("token-list");
  list.replaceChildren();
  visible.forEach(({token, index}) => {
    const button = el("button", visibleText(token.text));
    button.type = "button";
    button.className = "token";
    button.classList.toggle("diff", changed(token));
    button.classList.toggle("removed", removed(token));
    if (Number.isInteger(token.position)) button.prepend(el("small", "#" + token.position));
    button.classList.toggle("unknown", !measured(token));
    button.dataset.index = index;
    button.tabIndex = selected === index ? 0 : -1;
    button.setAttribute("aria-pressed", String(selected === index));
    const status = !measured(token) ? tr("keyMissing") : removed(token) ? tr("keyRemoved") : tr(changed(token) ? "keyRetained" : "keySame");
    button.setAttribute("aria-label", button.textContent + " · " + status);
    button.title = fmt(token.before) + " → " + fmt(token.after);
    list.append(button);
  });
  byId("token-empty").hidden = visible.length > 0;
  byId("token-empty").textContent = tr(!data.case.tokens.length ? "noData" : originFilter || filterMode === "removed" ? "fieldEmpty" : "noMatches");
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
  renderProof();
}
function render() {
  const state = byId("load-state");
  state.hidden = loadStatus === "ready";
  byId("report").hidden = loadStatus !== "ready";
  if (loadStatus !== "ready") {
    renderProof();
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
  renderBenchChart(bench);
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
byId("step-before").addEventListener("click", () => setRevision(0));
byId("step-after").addEventListener("click", () => setRevision(1));
byId("play-proof").addEventListener("click", () => {
  if (playbackTimer !== null) {
    pausePlayback();
    renderRevision();
  } else if (playbackPhase === null || playbackPhase === 2) {
    showPhase(0);
  } else if (motionPreference.matches) {
    showPhase(playbackPhase + 1);
  } else {
    schedulePhase(remainingTime || 2100);
    renderRevision();
  }
});
motionPreference.addEventListener("change", () => {
  if (motionPreference.matches) pausePlayback();
  renderRevision();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { pausePlayback(); renderRevision(); }
});
byId("proof-lines").addEventListener("click", event => {
  const cell = event.target.closest("button[data-index]");
  if (cell) inspectPunch(Number(cell.dataset.index), Number(cell.dataset.row), true);
});
byId("proof-lines").addEventListener("keydown", event => {
  const cell = event.target.closest("button[data-index]");
  if (!cell || !data) return;
  let index = Number(cell.dataset.index);
  let row = Number(cell.dataset.row);
  switch (event.key) {
    case "ArrowRight": index = Math.min(index + 1, data.case.tokens.length - 1); break;
    case "ArrowLeft": index = Math.max(index - 1, 0); break;
    case "Home": index = 0; break;
    case "End": index = data.case.tokens.length - 1; break;
    case "ArrowDown": row = 1; break;
    case "ArrowUp": row = 0; break;
    default: return;
  }
  event.preventDefault();
  inspectPunch(index, row, true);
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
["all", "changed", "removed"].forEach(mode => {
  byId(mode).addEventListener("click", () => { filterMode = mode; renderInspector(); });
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
    filterMode = "all";
    originFilter = "";
    loadStatus = "ready";
  } catch {
    loadStatus = "error";
  }
  render();
}
translatedLayout();
load();
fetch("./data/preflight-benchmark.json").then(response => {
  if (!response.ok) throw new Error("Preflight data unavailable");
  return response.json();
}).then(aggregate => {
  const rows = aggregate.runs.map(run => {
    const row = el("tr");
    row.append(el("th", String(run.max_length)), el("td", run.zero_target_rows + " / " + run.rows),
      el("td", run.valid_targets.toLocaleString("en-US")));
    row.firstElementChild.scope = "row";
    return row;
  });
  byId("pre-runs").replaceChildren(...rows);
}).catch(() => { byId("preflight").querySelector(".table-wrap").hidden = true; });

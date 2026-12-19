/* SVWB 实时打牌助手前端逻辑（纯原生 JS，零构建） */
"use strict";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clone = (obj) => JSON.parse(JSON.stringify(obj));

const APP = {
  boot: null,
  cards: {},
  cardsList: [],
  emblemById: {},
  state: null,
  tracker: null,
  eventLog: [],
  advice: null,
  adviceError: null,
  overlay: [],
  rawState: null,
  frameMeta: null,
  lastPhase: "battle",
  overlayEnabled: true,
  roiCfg: null,
  editRoi: null,
  roiMode: false,
  deckModalOpen: false,
  drag: null,
  picker: null,
  boardEditor: null,
  deckScan: null,
  stream: null,
  capturing: false,
  paused: false,
  timer: null,
  mumuMode: false,
  mumuPaused: false,
  mumuBusy: false,
  mumuTimer: null,
  mumuImage: null,
  mumuPreviewAt: 0,
  mumuStatus: null,
  busy: false,
  analyzeBusy: false,
  patchBusy: false,
  uploadedImage: null,
  useUploaded: false,
  sendCanvas: null,
  diffCanvas: null,
  prevTinyBytes: null,
  prevTinyDim: null,
  lastPendingChange: false,
  frameCount: 0,
  lastScanError: "",
  lastFrameAt: 0,
  toastTimer: null,
};

/* ---------------- 基础工具 ---------------- */
function esc(v) {
  return String(v == null ? "" : v)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
function num(v, d = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : d;
}
function fmt1(v) { return num(v, 0).toFixed(1); }
function cardOf(cid) { return APP.cards[String(cid)] || null; }
function cardName(cid) { const c = cardOf(cid); return c ? c.name : `卡牌#${cid}`; }
function cardImg(cid) { return `/api/card_img/${Number(cid)}`; }

function toast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.toggle("error", !!isError);
  el.classList.add("show");
  clearTimeout(APP.toastTimer);
  APP.toastTimer = setTimeout(() => el.classList.remove("show"), isError ? 3800 : 2400);
}

async function api(url, opts = {}) {
  const init = { method: opts.method || "GET", headers: {} };
  if (opts.form) {
    init.body = opts.form;
  } else if (opts.body !== undefined && opts.body !== null) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.body);
  }
  let res;
  try {
    res = await fetch(url, init);
  } catch (e) {
    throw new Error("无法连接本地服务，请确认已启动「启动实时助手.bat」");
  }
  const ct = res.headers.get("content-type") || "";
  let data = null;
  if (ct.includes("application/json")) {
    data = await res.json().catch(() => null);
  } else {
    data = await res.text().catch(() => "");
  }
  if (!res.ok) {
    let msg = `请求失败（HTTP ${res.status}）`;
    if (data && data.detail) {
      msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } else if (typeof data === "string" && data.trim()) {
      msg = data.trim().slice(0, 200);
    }
    throw new Error(msg);
  }
  return data;
}

/* ---------------- 初始化 ---------------- */
async function init() {
  bindStaticEvents();
  try {
    const boot = await api("/api/bootstrap");
    APP.boot = boot;
    APP.cards = boot.cards || {};
    APP.cardsList = Object.values(APP.cards).sort((a, b) => {
      const ta = a.is_token ? 1 : 0, tb = b.is_token ? 1 : 0;
      return (ta - tb) || a.cost - b.cost || a.class_id - b.class_id || a.card_id - b.card_id;
    });
    APP.roiCfg = clone(boot.roi_config);
    APP.editRoi = clone(boot.roi_config);
    $("server-status").textContent = `服务已连接 · 卡池 ${boot.card_count} 张 · 模型 ${boot.models.length} 个`;
    fillSelects(boot);
    fillEmblemSelect(boot);
    buildRoiEditor();
    await setupSession(false);
    requestAnimationFrame(previewLoop);
  } catch (e) {
    $("server-status").textContent = "连接失败：" + e.message;
    toast("初始化失败：" + e.message, true);
  }
}

function fillDeckSelect(decks, selectedId) {
  const classes = (APP.boot && APP.boot.classes) || [];
  const clsOrder = classes.map((c) => c.id);
  const groups = new Map(clsOrder.map((id) => [id, []]));
  for (const d of decks || []) {
    if (!groups.has(d.class_id)) groups.set(d.class_id, []);
    groups.get(d.class_id).push(d);
  }
  const selDeck = $("sel-deck");
  let dh = "";
  for (const c of classes) {
    const arr = groups.get(c.id) || [];
    if (!arr.length) continue;
    dh += `<optgroup label="${esc(c.name)}（${arr.length} 套）">`;
    for (const d of arr) {
      const fmt = d.is_rotation ? "指定" : "无限";
      const tag = d.source === "captured" ? "[采集] · " : (d.is_custom ? "自组 · " : "");
      dh += `<option value="${esc(d.id)}" ${d.id === selectedId ? "selected" : ""}>${esc(tag)}${esc(d.name)} · ${esc(d.archetype)} · ${fmt}</option>`;
    }
    dh += `</optgroup>`;
  }
  selDeck.innerHTML = dh;
  if (selectedId && Array.from(selDeck.options).some((o) => o.value === selectedId)) {
    selDeck.value = selectedId;
  }
}

function fillSelects(boot) {
  const selModel = $("sel-model");
  selModel.innerHTML = boot.models.map((m) =>
    `<option value="${esc(m.id)}" ${m.id === boot.default_model ? "selected" : ""}>${esc(m.label)}</option>`
  ).join("");

  const selDepth = $("sel-depth");
  if (selDepth) {
    const profiles = boot.search_profiles || [];
    const defDepth = boot.default_depth || "standard";
    selDepth.innerHTML = profiles.map((p) =>
      `<option value="${esc(p.id)}" title="${esc(p.description || "")}" ${p.id === defDepth ? "selected" : ""}>${esc(p.label)}</option>`
    ).join("");
  }

  fillDeckSelect(boot.decks, boot.default_deck_id);

  $("sel-opp").innerHTML = boot.classes.map((c) => `<option value="${c.id}" ${c.id === 6 ? "selected" : ""}>${esc(c.name)}</option>`).join("");
  const dCls = $("deck-scan-class");
  if (dCls) {
    dCls.innerHTML = boot.classes.map((c) => `<option value="${c.id}">${esc(c.name)}</option>`).join("");
  }
}

function fillEmblemSelect(boot) {
  const list = boot.emblems || [];
  APP.emblemById = {};
  for (const e of list) APP.emblemById[e.id] = e;
  $("emblem-select").innerHTML = list.map((e) => {
    const extra = e.countdown != null ? ` · 倒数${e.countdown}` : "";
    return `<option value="${esc(e.id)}" title="${esc(e.text_zh || e.label)}">${esc(e.label)}${extra}</option>`;
  }).join("");
}

/* ---------------- 会话设置 ---------------- */
async function setupSession(showToast = true) {
  const deckId = $("sel-deck").value;
  const opp = Number($("sel-opp").value) || 1;
  const model = $("sel-model").value;
  try {
    const r = await api("/api/session/setup", {
      method: "POST",
      body: { deck_id: deckId, opp_class_id: opp, first: 0, model_id: model, depth: currentDepth() },
    });
    applyServerState(r);
    APP.advice = null;
    APP.adviceError = null;
    APP.overlay = [];
    APP.rawState = null;
    APP.frameMeta = null;
    APP.lastPhase = "battle";
    renderAll();
    if (showToast) toast("已按所选卡组与对手职业开始新对局，请抓拍画面或手动修正盘面");
  } catch (e) {
    toast("开始对局失败：" + e.message, true);
  }
}

function applyServerState(r) {
  if (r && r.state) APP.state = r.state;
  if (r && r.tracker) APP.tracker = r.tracker;
  if (r && r.event_log) APP.eventLog = r.event_log;
  else if (r && r.tracker && Array.isArray(r.tracker.event_log)) APP.eventLog = r.tracker.event_log;
  if (r && r.advice && typeof r.advice === "object") {
    if (r.advice.ok === false) {
      APP.advice = null;
      APP.adviceError = r.advice.error || r.adviceError || "分析失败";
    } else if (r.advice.ok) {
      APP.advice = r.advice;
      APP.adviceError = null;
    }
  } else if (r && r.advice_error) {
    APP.adviceError = r.advice_error;
  }
}

async function newRound() {
  try {
    const r = await api("/api/session/new", { method: "POST", body: {} });
    applyServerState(r);
    APP.advice = null;
    APP.adviceError = null;
    APP.overlay = [];
    APP.rawState = null;
    APP.frameMeta = null;
    APP.lastPhase = "battle";
    renderAll();
    toast("已开始新的一局：盘面与对手公开牌追踪已重置");
  } catch (e) {
    toast("新开一局失败：" + e.message, true);
  }
}

async function onDeckOrOppChange() {
  const ok = confirm("切换我方卡组或对手职业将重置当前盘面与已公开牌追踪，是否继续？");
  if (!ok) {
    renderHeaderStateFromServer();
    return;
  }
  await setupSession(true);
}

async function onModelChange() {
  const mid = $("sel-model").value;
  try {
    const r = await api("/api/state/override", { method: "POST", body: { patch: { model_id: mid }, analyze: false } });
    APP.state = r.state || APP.state;
    APP.tracker = r.tracker || APP.tracker;
    if (Array.isArray(r.event_log)) APP.eventLog = r.event_log;
    if (APP.advice) {
      await runAnalyze();
    } else {
      renderAll();
      toast("已切换模型，下一次分析生效");
    }
  } catch (e) {
    toast("切换模型失败：" + e.message, true);
  }
}

function renderHeaderStateFromServer() {
  if (!APP.state) return;
  // 恢复下拉框为服务器当前状态
  const st = APP.state;
  const optDeck = Array.from($("sel-deck").options).some((o) => o.value === st.deck_id);
  if (optDeck) $("sel-deck").value = st.deck_id;
  if (st.opp && st.opp.class_id) $("sel-opp").value = String(st.opp.class_id);
  if (st.model_id) $("sel-model").value = st.model_id;
  if (st.search_depth && $("sel-depth")) $("sel-depth").value = st.search_depth;
}

function currentDepth() {
  const el = $("sel-depth");
  return (el && el.value) || "standard";
}

/* ---------------- 采集与预览 ---------------- */
async function startCapture() {
  if (APP.mumuMode) stopMumuCapture(false);
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    toast("当前浏览器不支持窗口共享采集，请使用最新版 Edge / Chrome，或使用「上传测试截图」", true);
    return;
  }
  try {
    if (APP.stream) stopStreamOnly();
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 10, max: 30 }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
    APP.stream = stream;
    APP.capturing = true;
    APP.paused = false;
    APP.useUploaded = false;
    APP.lastScanError = "";
    const v = $("video");
    v.srcObject = stream;
    v.hidden = true;
    await v.play().catch(() => {});
    stream.getVideoTracks()[0].addEventListener("ended", () => {
      stopCaptureInternal();
      toast("屏幕共享已结束，采集已停止");
    });
    scheduleTimer();
    updateCaptureUI();
    setTimeout(() => { if (APP.capturing && !APP.roiMode) captureFrame(false); }, 350);
  } catch (e) {
    if (e && (e.name === "NotAllowedError" || e.name === "AbortError")) {
      toast("已取消选择游戏窗口");
    } else {
      toast("开始采集失败：" + (e.message || e), true);
    }
  }
}

function stopStreamOnly() {
  if (APP.stream) {
    try { APP.stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* 忽略 */ }
  }
  APP.stream = null;
  const v = $("video");
  if (v) v.srcObject = null;
}

function stopCaptureInternal() {
  clearTimer();
  APP.capturing = false;
  APP.paused = false;
  stopStreamOnly();
  updateCaptureUI();
}

function stopMumuTimer() {
  if (APP.mumuTimer) { clearTimeout(APP.mumuTimer); APP.mumuTimer = null; }
}

function stopMumuCapture(clearImage = true) {
  stopMumuTimer();
  APP.mumuMode = false;
  APP.mumuPaused = false;
  APP.mumuBusy = false;
  if (clearImage) {
    APP.mumuImage = null;
    APP.overlay = [];
  }
  updateCaptureUI();
}

async function startMumuCapture() {
  stopTimer();
  stopStreamOnly();
  APP.capturing = false;
  APP.paused = false;
  APP.mumuMode = true;
  APP.mumuPaused = false;
  APP.useUploaded = false;
  APP.lastScanError = "";
  APP.overlay = [];
  updateCaptureUI();
  toast("已启动本地无损帧采集（MuMu 渲染帧 / ADB）");
  await mumuCaptureOnce(true);
  scheduleMumu(0);
}

function toggleMumuCapture() {
  if (APP.mumuMode) stopMumuCapture(true);
  else startMumuCapture();
}

function scheduleMumu(delay = 0) {
  stopMumuTimer();
  if (!APP.mumuMode || APP.mumuPaused) return;
  let ms = Number($("sel-fps").value) || 0;
  if (ms <= 0) ms = 900;
  ms = Math.max(600, ms);
  APP.mumuTimer = setTimeout(() => {
    if (APP.mumuMode && !APP.mumuPaused) {
      mumuCaptureOnce(false).finally(() => scheduleMumu(0));
    }
  }, delay > 0 ? delay : ms);
}

function loadMumuPreview(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      APP.mumuImage = img;
      APP.mumuPreviewAt = Date.now();
      showEmptyOverlay(false);
      resolve(true);
    };
    img.onerror = () => resolve(false);
    img.src = url;
  });
}

async function mumuCaptureOnce(forceAdvice = false) {
  if (APP.mumuBusy) return;
  APP.mumuBusy = true;
  try {
    const fd = new FormData();
    fd.append("auto_analyze", (forceAdvice || $("chk-auto").checked) ? "true" : "false");
    fd.append("use_ocr", "true");
    fd.append("debug", "false");
    const t0 = performance.now();
    const res = await api("/api/capture/mumu/frame", { method: "POST", form: fd });
    const rtt = Math.round(performance.now() - t0);
    if (res.capture_status) APP.mumuStatus = res.capture_status;
    const previewUrl = `/api/capture/mumu/preview.jpg?t=${Date.now()}`;
    await loadMumuPreview(previewUrl);
    const backend = res.capture_backend || (APP.mumuStatus && APP.mumuStatus.backend) || "?";
    const w = num(res.preview_w, 0), h = num(res.preview_h, 0);
    if (res.session_ready !== false) {
      applyVisionResponse(res, rtt);
      const fm = res.frame_meta || {};
      setFrameInfo(`第 ${APP.frameCount} 帧 · 识别 ${Math.round(num(fm.elapsed_ms))} ms · 往返 ${rtt} ms · 本地帧 ${w}×${h}（${backend}）`);
    } else {
      APP.lastScanError = "";
      APP.frameCount += 1;
      APP.lastFrameAt = Date.now();
      APP.overlay = res.overlay_boxes || [];
      APP.rawState = res.raw_state || null;
      APP.frameMeta = res.frame_meta || null;
      APP.lastPhase = res.phase || "idle";
      setFrameInfo(`本地帧 ${w}×${h} · 采集通道 ${backend} · 往返 ${rtt} ms`);
      setScan(res.hint || "本地帧已采集；新开一局后自动解析盘面");
      renderAll();
    }
  } catch (e) {
    handleFrameError(e);
  } finally {
    APP.mumuBusy = false;
  }
}

function togglePause() {
  if (APP.mumuMode) {
    APP.mumuPaused = !APP.mumuPaused;
    if (APP.mumuPaused) stopMumuTimer();
    else scheduleMumu(0);
    updateCaptureUI();
    return;
  }
  if (!APP.capturing) return;
  APP.paused = !APP.paused;
  stopTimer();
  APP.prevTinyBytes = null;
  APP.lastPendingChange = false;
  updateCaptureUI();
  if (!APP.paused && !APP.roiMode) captureFrame(false);
}

function stopTimer() {
  if (APP.timer) { clearTimeout(APP.timer); APP.timer = null; }
}
function clearTimer() { stopTimer(); }

function scheduleTimer() {
  stopTimer();
  if (APP.deckModalOpen) return;
  if (!APP.capturing || APP.paused || APP.roiMode) return;
  const ms = Number($("sel-fps").value) || 0;
  if (ms > 0) {
    APP.timer = setTimeout(() => {
      if (!APP.busy && APP.capturing && !APP.paused && !APP.roiMode && !APP.deckModalOpen) captureFrame(false);
    }, ms);
  }
}

function currentSource() {
  if (APP.mumuMode && APP.mumuImage) {
    return { el: APP.mumuImage, w: APP.mumuImage.naturalWidth || APP.mumuImage.width,
             h: APP.mumuImage.naturalHeight || APP.mumuImage.height };
  }
  const up = APP.uploadedImage;
  const v = $("video");
  if (up && (!APP.stream || APP.useUploaded)) {
    return { el: up, w: up.naturalWidth || up.width, h: up.naturalHeight || up.height };
  }
  if (APP.stream && v && v.readyState >= 2 && v.videoWidth > 0) {
    return { el: v, w: v.videoWidth, h: v.videoHeight };
  }
  if (up) return { el: up, w: up.naturalWidth || up.width, h: up.naturalHeight || up.height };
  return null;
}

function updateCaptureUI() {
  const pill = $("capture-status");
  const btnCap = $("btn-capture");
  const btnPause = $("btn-pause");
  const btnMumu = $("btn-mumu-capture");
  if (APP.mumuMode) {
    btnPause.disabled = false;
    btnPause.textContent = APP.mumuPaused ? "恢复采集" : "暂停采集";
    btnCap.textContent = "重新选择窗口";
    if (btnMumu) btnMumu.textContent = "退出本地无损帧采集";
    pill.classList.remove("live", "warn", "off");
    if (APP.roiMode) {
      pill.textContent = "ROI 校准中";
      pill.classList.add("warn");
    } else if (APP.mumuPaused) {
      pill.textContent = "本地采集已暂停";
      pill.classList.add("warn");
    } else {
      const st = APP.mumuStatus || {};
      const b = st.backend ? ` · ${st.backend === "renderer_ipc" ? "渲染帧无压缩" : st.backend.toUpperCase()}` : "";
      pill.textContent = "本地无损帧采集中" + b;
      pill.classList.add("live");
    }
    showEmptyOverlay(!currentSource() && !APP.roiMode);
    return;
  }
  if (btnMumu) btnMumu.textContent = "本地无损帧采集";
  btnPause.disabled = !APP.capturing;
  btnPause.textContent = APP.paused ? "恢复采集" : "暂停采集";
  btnCap.textContent = APP.capturing ? "重新选择窗口" : "选择游戏窗口（开始采集）";
  pill.classList.remove("live", "warn", "off");
  if (APP.roiMode) {
    pill.textContent = "ROI 校准中";
    pill.classList.add("warn");
  } else if (!APP.capturing) {
    pill.textContent = APP.uploadedImage ? "已载入测试截图" : "未开始采集";
    pill.classList.add(APP.uploadedImage ? "live" : "off");
  } else if (APP.paused) {
    pill.textContent = "已暂停采集";
    pill.classList.add("warn");
  } else if ((Number($("sel-fps").value) || 0) === 0) {
    pill.textContent = "手动抓拍模式";
    pill.classList.add("live");
  } else {
    const fpsVal = $("sel-fps").value;
    pill.textContent = "采集中 · " + (fpsVal === "350" ? "极速(自动)" : fpsVal === "1000" ? "1 FPS" : "0.5 FPS");
    pill.classList.add("live");
  }
  showEmptyOverlay(!currentSource() && !APP.roiMode);
}

function showEmptyOverlay(show) {
  const el = $("no-video");
  if (el) el.classList.toggle("hidden", !show);
}

function setFrameInfo(txt) { $("frame-info").textContent = txt; }
function setScan(txt) { $("scan-info").textContent = txt; }

async function captureFrame(forceAdvice) {
  if (APP.mumuMode) {
    await mumuCaptureOnce(!!forceAdvice);
    return;
  }
  if (!APP.stream) {
    if (forceAdvice) toast("请先点击「选择游戏窗口（开始采集）」共享游戏画面", true);
    return;
  }
  const v = $("video");
  if (!v || v.readyState < 2 || !v.videoWidth) {
    if (forceAdvice) toast("画面尚未就绪，请稍候再试", true);
    return;
  }
  if (APP.busy) return;
  APP.busy = true;
  APP.useUploaded = false;
  try {
    const dCanvas = APP.diffCanvas || (APP.diffCanvas = document.createElement("canvas"));
    if (dCanvas.width !== 64 || dCanvas.height !== 36) { dCanvas.width = 64; dCanvas.height = 36; }
    const dCtx = dCanvas.getContext("2d", { willReadFrequently: true });
    dCtx.drawImage(v, 0, 0, 64, 36);
    const tiny = dCtx.getImageData(0, 0, 64, 36).data;
    const dimKey = `${v.videoWidth}x${v.videoHeight}`;
    if (!forceAdvice && !APP.lastPendingChange && APP.prevTinyBytes && APP.prevTinyDim === dimKey) {
      let sumDiff = 0;
      const nPix = 64 * 36;
      for (let i = 0; i < tiny.length; i += 4) {
        const g1 = (tiny[i] * 30 + tiny[i + 1] * 59 + tiny[i + 2] * 11) / 100;
        const g0 = (APP.prevTinyBytes[i] * 30 + APP.prevTinyBytes[i + 1] * 59 + APP.prevTinyBytes[i + 2] * 11) / 100;
        sumDiff += Math.abs(g1 - g0);
      }
      if (sumDiff / nPix < 1.8) {
        setScan("画面静止，保持当前盘面");
        return;
      }
    }
    APP.prevTinyBytes = new Uint8ClampedArray(tiny);
    APP.prevTinyDim = dimKey;

    const canvas = APP.sendCanvas || (APP.sendCanvas = document.createElement("canvas"));
    const s0 = Math.min(1, Math.max(1280 / v.videoWidth, 720 / v.videoHeight));
    const maxDim = Math.max(v.videoWidth * s0, v.videoHeight * s0);
    const s = maxDim > 2240 ? s0 * (2240 / maxDim) : s0;
    canvas.width = Math.max(2, Math.round(v.videoWidth * s));
    canvas.height = Math.max(2, Math.round(v.videoHeight * s));
    const ctx = canvas.getContext("2d");
    ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.84));
    if (!blob) throw new Error("无法生成画面截图");
    await uploadFrameBlob(blob, "frame.jpg", !!forceAdvice);
  } catch (e) {
    handleFrameError(e);
  } finally {
    APP.busy = false;
    scheduleTimer();
  }
}

function handleFrameError(e) {
  const msg = e && e.message ? e.message : String(e);
  setScan("抓拍失败：" + msg);
  if (msg !== APP.lastScanError) {
    APP.lastScanError = msg;
    toast("画面解析失败：" + msg, true);
  }
}

async function uploadFrameBlob(blob, filename, forceAdvice) {
  const fd = new FormData();
  fd.append("file", blob, filename);
  fd.append("auto_analyze", (forceAdvice || $("chk-auto").checked) ? "true" : "false");
  fd.append("use_ocr", "true");
  fd.append("debug", "false");
  const t0 = performance.now();
  const res = await api("/api/vision/frame", { method: "POST", form: fd });
  const rtt = Math.round(performance.now() - t0);
  applyVisionResponse(res, rtt);
}

function applyVisionResponse(res, rtt) {
  APP.lastScanError = "";
  APP.frameCount += 1;
  APP.lastFrameAt = Date.now();
  APP.overlay = res.overlay_boxes || [];
  APP.rawState = res.raw_state || null;
  APP.frameMeta = res.frame_meta || null;
  APP.lastPhase = res.phase || "battle";
  APP.lastPendingChange = !!res.pending_change;
  if (res.state) {
    APP.state = res.state;
    renderHeaderStateFromServer();
  }
  if (res.tracker) APP.tracker = res.tracker;
  if (Array.isArray(res.event_log)) APP.eventLog = res.event_log;
  else if (res.tracker && Array.isArray(res.tracker.event_log)) APP.eventLog = res.tracker.event_log;
  if (res.phase === "match_intro") {
    APP.advice = null;
    APP.adviceError = null;
    const msg = res.hint || "已检测到开场对阵并自动同步对手职业";
    setFrameInfo(`第 ${APP.frameCount} 帧 · 识别 ${Math.round(num((res.frame_meta || {}).elapsed_ms))} ms${formatVisionTiming(res.frame_meta || {})} · 往返 ${rtt} ms`);
    setScan(msg);
    toast(msg);
    renderAll();
    return;
  }
  if (res.phase === "mulligan" && !res.advice && !res.advice_error) {
    APP.advice = null;
    APP.adviceError = null;
  } else if (res.advice) applyServerState({ advice: res.advice });
  else if (res.advice_error) APP.adviceError = res.advice_error;

  const fm = res.frame_meta || {};
  setFrameInfo(`第 ${APP.frameCount} 帧 · 识别 ${Math.round(num(fm.elapsed_ms))} ms${formatVisionTiming(fm)} · 往返 ${rtt} ms`);
  if (res.phase === "mulligan") setScan(res.hint || "当前处于起手换牌阶段");
  else if (res.phase === "non_battle") setScan(res.hint || "当前为非战斗画面");
  else if (res.accepted) setScan("识别结果已更新（2 帧防抖通过）");
  else if (res.pending_change) setScan("画面发生变化，等待下一帧确认（防抖 1/2）");
  else setScan("画面与上一帧一致，保持当前盘面");
  renderAll();
}

function formatVisionTiming(fm) {
  const tm = fm && fm.timing_ms && typeof fm.timing_ms === "object" ? fm.timing_ms : null;
  if (tm && Object.keys(tm).length) {
    const labels = {
      canvas: "画布", phase: "阶段", hud: "HUD", board: "场面",
      match_a: "匹配", hand: "手牌", mulligan: "换牌", cache: "缓存",
    };
    const order = ["canvas", "phase", "hud", "board", "match_a", "hand", "mulligan", "cache"];
    const parts = [];
    for (const k of order) {
      if (tm[k] == null || !isFinite(Number(tm[k]))) continue;
      parts.push(`${labels[k] || k} ${Math.round(num(tm[k]))}`);
    }
    for (const k of Object.keys(tm)) {
      if (k === "total" || order.includes(k) || tm[k] == null || !isFinite(Number(tm[k]))) continue;
      parts.push(`${k} ${Math.round(num(tm[k]))}`);
    }
    if (parts.length) return `（${parts.join(" / ")}）`;
  }
  return `（OCR ${Math.round(num(fm && fm.ocr_ms))} / 匹配 ${Math.round(num(fm && fm.match_ms))}）`;
}

/* ---------------- 上传测试截图 ---------------- */
function handleFileUpload(ev) {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  ev.target.value = "";
  if (!file.type.startsWith("image/")) {
    toast("请选择 JPG / PNG / WebP 图片文件", true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = async () => {
      APP.uploadedImage = img;
      APP.useUploaded = true;
      APP.overlay = [];
      APP.rawState = null;
      APP.frameMeta = null;
      updateCaptureUI();
      drawPreview();
      try {
        setScan("正在上传并解析测试截图…");
        await uploadFrameBlob(file, file.name || "test.png", true);
      } catch (e) {
        handleFrameError(e);
      }
    };
    img.onerror = () => toast("测试截图加载失败，请更换图片", true);
    img.src = reader.result;
  };
  reader.onerror = () => toast("读取图片失败", true);
  reader.readAsDataURL(file);
}

/* ---------------- 预览画布 ---------------- */
function previewLoop() {
  drawPreview();
  requestAnimationFrame(previewLoop);
}

function drawPreview() {
  if (APP.roiMode) {
    drawRoiEditorCanvas();
    return;
  }
  const canvas = $("preview-canvas");
  const ctx = canvas.getContext("2d");
  const src = currentSource();
  showEmptyOverlay(!src);
  if (!src) {
    if (canvas.width !== 960 || canvas.height !== 540) { canvas.width = 960; canvas.height = 540; }
    ctx.fillStyle = "#040910";
    ctx.fillRect(0, 0, 960, 540);
    return;
  }
  const ga = (APP.roiCfg || {}).game_area || { x0: 0, y0: 0, x1: 1, y1: 1 };
  const isDefaultGa = Math.abs(num(ga.x0)) < 1e-4 && Math.abs(num(ga.y0)) < 1e-4
    && Math.abs(num(ga.x1, 1) - 1) < 1e-4 && Math.abs(num(ga.y1, 1) - 1) < 1e-4;
  const cn = APP.frameMeta && Array.isArray(APP.frameMeta.crop_norm) && APP.frameMeta.crop_norm.length === 4
    ? APP.frameMeta.crop_norm : null;
  let sx = ga.x0 * src.w, sy = ga.y0 * src.h;
  let sw = Math.max(2, (ga.x1 - ga.x0) * src.w), sh = Math.max(2, (ga.y1 - ga.y0) * src.h);
  if (isDefaultGa && cn && cn[2] > 0.05 && cn[3] > 0.05) {
    sx = cn[0] * src.w;
    sy = cn[1] * src.h;
    sw = Math.max(2, cn[2] * src.w);
    sh = Math.max(2, cn[3] * src.h);
  }
  let tw = 960, th = Math.round(tw * sh / sw);
  if (th > 1100) { th = 1100; tw = Math.round(th * sw / sh); }
  if (canvas.width !== tw || canvas.height !== th) { canvas.width = tw; canvas.height = th; }
  try {
    ctx.drawImage(src.el, sx, sy, sw, sh, 0, 0, tw, th);
  } catch (e) {
    ctx.fillStyle = "#040910";
    ctx.fillRect(0, 0, tw, th);
  }
  if (!$("chk-overlay").checked) return;
  for (const b of APP.overlay) drawOverlayBox(ctx, b, tw, th);
}

function drawOverlayBox(ctx, b, W, H) {
  const r = b.rect || [0, 0, 0, 0];
  const x = r[0] * W, y = r[1] * H, w = r[2] * W, h = r[3] * H;
  if (w <= 1 || h <= 1) return;
  let color = "#f1c96b", fill = "rgba(241,201,107,0.06)";
  if (b.kind === "card") { color = "#5fd8ff"; fill = "rgba(95,216,255,0.08)"; }
  else if (b.kind === "turn") { color = "#c1a8ff"; fill = "rgba(193,168,255,0.08)"; }
  else if (b.kind === "empty") { color = "rgba(142,166,194,0.5)"; fill = "rgba(0,0,0,0)"; }
  ctx.save();
  ctx.lineWidth = b.kind === "card" ? 2 : 1.25;
  ctx.strokeStyle = color;
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.fill();
  ctx.stroke();
  if (b.label && b.kind !== "empty") {
    const label = String(b.label).length > 26 ? String(b.label).slice(0, 26) + "…" : String(b.label);
    ctx.font = '600 11px "Microsoft YaHei UI", "Microsoft YaHei", sans-serif';
    const tw = Math.min(W - 4, ctx.measureText(label).width + 8);
    let lx = Math.max(2, Math.min(W - tw - 2, x));
    let ly = y - 16 >= 0 ? y - 16 : y + 1;
    ctx.fillStyle = "rgba(5, 12, 22, 0.86)";
    ctx.fillRect(lx, ly, tw, 15);
    ctx.strokeStyle = color;
    ctx.lineWidth = 0.8;
    ctx.strokeRect(lx + 0.5, ly + 0.5, tw - 1, 14);
    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx + 4, ly + 8, tw - 6);
  }
  ctx.restore();
}

/* ---------------- ROI 校准 ---------------- */
function buildRoiEditor() {
  const wrap = $("roi-offset-rows");
  const labels = (APP.boot && APP.boot.region_labels) || { turn: "回合/按钮", me: "我方数值区", opp: "对手数值区", board: "场面区", hand: "手牌区" };
  const groups = ["turn", "me", "opp", "board", "hand"];
  let html = "";
  for (const g of groups) {
    const off = ((APP.editRoi || {}).offsets || {})[g] || { dx: 0, dy: 0 };
    const fmt = (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(3)}`;
    html += `<div class="roi-group">
      <div class="roi-group-name">${esc(labels[g] || g)}</div>
      <label class="roi-slider">X<input type="range" min="-0.10" max="0.10" step="0.005" value="${num(off.dx)}" data-roi-group="${g}" data-roi-axis="dx" /><span class="roi-val">${fmt(num(off.dx))}</span></label>
      <label class="roi-slider">Y<input type="range" min="-0.10" max="0.10" step="0.005" value="${num(off.dy)}" data-roi-group="${g}" data-roi-axis="dy" /><span class="roi-val">${fmt(num(off.dy))}</span></label>
    </div>`;
  }
  wrap.innerHTML = html;
}

function syncRoiControls() {
  const am = $("roi-aspect-mode");
  if (am && APP.editRoi) am.value = APP.editRoi.aspect_mode || "auto";
  document.querySelectorAll("#roi-offset-rows input[type=range]").forEach((inp) => {
    const g = inp.dataset.roiGroup, ax = inp.dataset.roiAxis;
    const off = ((APP.editRoi || {}).offsets || {})[g] || { dx: 0, dy: 0 };
    const v = num(off[ax]);
    inp.value = String(v);
    const out = inp.parentElement.querySelector(".roi-val");
    if (out) out.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
  });
}

function enterRoiMode() {
  if (APP.roiMode) return;
  APP.roiMode = true;
  APP.editRoi = clone(APP.roiCfg);
  APP.drag = null;
  stopTimer();
  $("roi-editor").classList.remove("hidden");
  $("btn-roi").classList.add("active-mode");
  $("btn-roi").textContent = "退出 ROI 校准";
  $("preview-canvas").classList.add("roi-cursor");
  syncRoiControls();
  updateCaptureUI();
  setScan("ROI 校准中：拖动有效游戏区四边或四角，或调整子区域偏移");
  drawRoiEditorCanvas();
}

function exitRoiMode(force = false) {
  if (!APP.roiMode) return;
  if (!force && JSON.stringify(APP.editRoi) !== JSON.stringify(APP.roiCfg)) {
    if (!confirm("存在未保存的 ROI 调整，确定放弃并退出校准模式？")) return;
  }
  APP.roiMode = false;
  APP.drag = null;
  $("roi-editor").classList.add("hidden");
  $("btn-roi").classList.remove("active-mode");
  $("btn-roi").textContent = "ROI 校准模式";
  $("preview-canvas").classList.remove("roi-cursor");
  APP.editRoi = clone(APP.roiCfg);
  updateCaptureUI();
  scheduleTimer();
  setScan(APP.capturing ? "已退出 ROI 校准，恢复实时采集" : "已退出 ROI 校准");
  drawPreview();
}

function projectRectJs(baseRect, anchor, effW, effH, aspectMode) {
  const x = baseRect[0], y = baseRect[1], w = baseRect[2], h = baseRect[3];
  const s = Math.min(effW / 1280, effH / 720) || 1;
  const W = Math.max(16, effW / s), H = Math.max(16, effH / s);
  const sw = Math.min(W, H * 16 / 9), sh = Math.min(H, W * 9 / 16);
  const ox = (W - sw) * 0.5, oy = (H - sh) * 0.5;
  const err = Math.abs((W / H) - (16 / 9)) / (16 / 9);
  const dock = (err < 0.025 || aspectMode === "safe16x9") ? "safe16x9" : "edge";
  const pw = w * sw, ph = h * sh;
  let px = ox + x * sw, py = oy + y * sh;
  if (dock === "edge" && anchor !== "center") {
    if (anchor === "mid_right") { px = W - (1 - x) * sw; py = oy + y * sh; }
    else if (anchor === "top_right") { px = W - (1 - x) * sw; py = y * sh; }
    else if (anchor === "bottom_left") { px = x * sw; py = H - (1 - y) * sh; }
    else if (anchor === "bottom_right") { px = W - (1 - x) * sw; py = H - (1 - y) * sh; }
    else if (anchor === "bottom_center") { px = ox + x * sw; py = H - (1 - y) * sh; }
  }
  const nx = Math.max(0, Math.min(0.995, px / W));
  const ny = Math.max(0, Math.min(0.995, py / H));
  return [nx, ny, Math.max(0.005, Math.min(pw / W, 1 - nx)), Math.max(0.005, Math.min(ph / H, 1 - ny))];
}

function computeEffectiveRects(cfg, effW = 1280, effH = 720) {
  const out = [];
  const regs = cfg.regions || {};
  const offs = cfg.offsets || {};
  const anchors = (APP.boot && APP.boot.region_anchors) || {};
  const amode = cfg.aspect_mode || "auto";
  const add = (key, rect, group, label) => {
    const off = offs[group] || { dx: 0, dy: 0 };
    let x = rect[0] + num(off.dx), y = rect[1] + num(off.dy), w = rect[2], h = rect[3];
    x = Math.max(0, Math.min(0.995, x)); y = Math.max(0, Math.min(0.995, y));
    w = Math.min(w, 1 - x); h = Math.min(h, 1 - y);
    const pr = projectRectJs([x, y, w, h], anchors[key] || "center", effW, effH, amode);
    out.push({ key, rect: pr, group, label });
  };
  for (const [key, rect] of Object.entries(regs)) {
    let group = "turn";
    if (key.startsWith("me_")) group = key === "me_board" ? "board" : "me";
    else if (key.startsWith("opp_")) group = key === "opp_board" ? "board" : "opp";
    else if (key === "hand_strip") group = "hand";
    add(key, rect, group, key);
  }
  const n = Number(cfg.board_slots) || 5;
  for (const side of ["me", "opp"]) {
    const name = side === "me" ? "me_board" : "opp_board";
    if (!regs[name]) continue;
    const off = offs.board || { dx: 0, dy: 0 };
    const bx = Math.max(0, Math.min(0.98, regs[name][0] + num(off.dx)));
    const by = Math.max(0, Math.min(0.98, regs[name][1] + num(off.dy)));
    const bw = regs[name][2], bh = regs[name][3], gap = 0.004;
    const sw = (bw - gap * (n - 1)) / n;
    for (let i = 0; i < n; i++) {
      const sx = bx + i * (sw + gap);
      const pr = projectRectJs([sx, by, Math.min(sw, 1 - sx), Math.min(bh, 1 - by)], "center", effW, effH, amode);
      out.push({ key: `${name}_${i}`, rect: pr, group: "board", label: `${side === "me" ? "我" : "对"}${i + 1}` });
    }
  }
  const fan = cfg.hand_fan || {};
  const hOff = offs.hand || { dx: 0, dy: 0 };
  const hc = Math.max(1, Math.min(9, (APP.state && APP.state.me && (APP.state.me.hand || []).length) || 5));
  const cw = num(fan.card_w, 0.076), ch = num(fan.card_h, 0.19), cx = num(fan.cx, 0.5) + num(hOff.dx), bottom = num(fan.bottom, 0.992) + num(hOff.dy);
  let spacing = num(fan.spacing, 0.04);
  if (spacing * (hc - 1) + cw > 0.92) spacing = Math.max(0.012, (0.92 - cw) / Math.max(1, hc - 1));
  const mid = (hc - 1) / 2;
  for (let i = 0; i < hc; i++) {
    const rel = hc > 1 ? (i - mid) / mid : 0;
    const x = Math.max(0, Math.min(1 - cw, cx + (i - mid) * spacing - cw / 2));
    const y = Math.max(0, Math.min(1 - ch, bottom - ch + num(fan.arc, 0.022) * Math.pow(Math.abs(rel), 1.6)));
    const pr = projectRectJs([x, y, cw, ch], "bottom_center", effW, effH, amode);
    out.push({ key: `hand_${i}`, rect: pr, group: "hand", label: `手${i + 1}` });
  }
  return out;
}

function fullRectOf(cfg, rect) {
  const ga = cfg.game_area || { x0: 0, y0: 0, x1: 1, y1: 1 };
  const gw = ga.x1 - ga.x0, gh = ga.y1 - ga.y0;
  return [ga.x0 + rect[0] * gw, ga.y0 + rect[1] * gh, rect[2] * gw, rect[3] * gh];
}

function drawRoiEditorCanvas() {
  const canvas = $("preview-canvas");
  const ctx = canvas.getContext("2d");
  const src = currentSource();
  const W = 960;
  let H = 540;
  if (src) H = Math.max(200, Math.min(1100, Math.round(W * src.h / src.w)));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  ctx.fillStyle = "#040910";
  ctx.fillRect(0, 0, W, H);
  if (!src) {
    ctx.strokeStyle = "rgba(95,216,255,0.12)";
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
    ctx.fillStyle = "rgba(232,241,251,0.75)";
    ctx.font = '600 15px "Microsoft YaHei UI", sans-serif';
    ctx.textAlign = "center";
    ctx.fillText("暂无画面：请先选择游戏窗口或上传测试截图，再拖拽调整 ROI", W / 2, H / 2);
    ctx.textAlign = "start";
    return;
  }
  const cfg = APP.editRoi;
  const ga = cfg.game_area;
  const gx = ga.x0 * W, gy = ga.y0 * H, gw = (ga.x1 - ga.x0) * W, gh = (ga.y1 - ga.y0) * H;
  try { ctx.drawImage(src.el, 0, 0, W, H); } catch (e) { /* 忽略 */ }
  // 压暗游戏区外
  ctx.fillStyle = "rgba(2, 6, 12, 0.68)";
  ctx.fillRect(0, 0, W, gy);
  ctx.fillRect(0, gy + gh, W, H - gy - gh);
  ctx.fillRect(0, gy, gx, gh);
  ctx.fillRect(gx + gw, gy, W - gx - gw, gh);
  // 有效游戏区边框
  ctx.strokeStyle = "#f1c96b";
  ctx.lineWidth = 2;
  ctx.strokeRect(gx, gy, gw, gh);
  // 子区域框（按裁剪后游戏区真实宽高做比例投影预览）
  const rects = computeEffectiveRects(cfg, (ga.x1 - ga.x0) * src.w, (ga.y1 - ga.y0) * src.h);
  ctx.font = '600 9px "Microsoft YaHei UI", sans-serif';
  for (const r of rects) {
    const fr = fullRectOf(cfg, r.rect);
    const x = fr[0] * W, y = fr[1] * H, w = fr[2] * W, h = fr[3] * H;
    let col = "rgba(95,216,255,0.72)";
    if (r.group === "me") col = "rgba(70,226,155,0.72)";
    else if (r.group === "opp") col = "rgba(255,120,135,0.72)";
    else if (r.group === "turn") col = "rgba(193,168,255,0.75)";
    else if (r.group === "hand") col = "rgba(241,201,107,0.72)";
    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, w, h);
    if (w > 16 && h > 10) {
      ctx.fillStyle = "rgba(4,10,18,0.72)";
      const tw = Math.min(w, ctx.measureText(r.label).width + 4);
      ctx.fillRect(x, y, tw, 11);
      ctx.fillStyle = col;
      ctx.fillText(r.label, x + 2, y + 9);
    }
  }
  // 拖拽手柄（4 角 + 4 边中点）
  for (const [hx, hy] of roiHandles(ga)) {
    const px = hx * W, py = hy * H;
    ctx.fillStyle = "#0b1626";
    ctx.strokeStyle = "#ffe2a2";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.rect(px - 6, py - 6, 12, 12);
    ctx.fill();
    ctx.stroke();
  }
}

function roiHandles(ga) {
  return [
    [ga.x0, ga.y0], [0.5 * (ga.x0 + ga.x1), ga.y0], [ga.x1, ga.y0],
    [ga.x1, 0.5 * (ga.y0 + ga.y1)], [ga.x1, ga.y1],
    [0.5 * (ga.x0 + ga.x1), ga.y1], [ga.x0, ga.y1], [ga.x0, 0.5 * (ga.y0 + ga.y1)],
  ];
}
const ROI_HANDLE_NAMES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];

function canvasPointFromEvent(ev) {
  const canvas = $("preview-canvas");
  const r = canvas.getBoundingClientRect();
  if (!r.width || !r.height) return null;
  const x = (ev.clientX - r.left) * (canvas.width / r.width);
  const y = (ev.clientY - r.top) * (canvas.height / r.height);
  return { x, y, nx: Math.max(0, Math.min(1, x / canvas.width)), ny: Math.max(0, Math.min(1, y / canvas.height)), scaleCss: r.width / canvas.width };
}

function onRoiPointerDown(ev) {
  if (!APP.roiMode) return;
  const pt = canvasPointFromEvent(ev);
  if (!pt) return;
  const canvas = $("preview-canvas");
  const ga = APP.editRoi.game_area;
  const handles = roiHandles(ga);
  let best = -1, bestD = 1e9;
  handles.forEach(([hx, hy], i) => {
    const dx = pt.x - hx * canvas.width, dy = pt.y - hy * canvas.height;
    const d = Math.hypot(dx, dy);
    if (d < bestD) { bestD = d; best = i; }
  });
  if (bestD <= 22) {
    APP.drag = { handle: ROI_HANDLE_NAMES[best] };
    try { canvas.setPointerCapture(ev.pointerId); } catch (e) { /* 忽略 */ }
    ev.preventDefault();
  }
}

function onRoiPointerMove(ev) {
  if (!APP.roiMode || !APP.drag) return;
  const pt = canvasPointFromEvent(ev);
  if (!pt) return;
  const ga = APP.editRoi.game_area;
  const minGap = 0.08;
  const nx = pt.nx, ny = pt.ny;
  const h = APP.drag.handle;
  if (h.includes("w")) ga.x0 = Math.max(0, Math.min(ga.x1 - minGap, nx));
  if (h.includes("e")) ga.x1 = Math.min(1, Math.max(ga.x0 + minGap, nx));
  if (h.includes("n")) ga.y0 = Math.max(0, Math.min(ga.y1 - minGap, ny));
  if (h.includes("s")) ga.y1 = Math.min(1, Math.max(ga.y0 + minGap, ny));
  ga.x0 = Number(Math.max(0, Math.min(0.98, ga.x0)).toFixed(4));
  ga.y0 = Number(Math.max(0, Math.min(0.98, ga.y0)).toFixed(4));
  ga.x1 = Number(Math.max(ga.x0 + minGap, Math.min(1, ga.x1)).toFixed(4));
  ga.y1 = Number(Math.max(ga.y0 + minGap, Math.min(1, ga.y1)).toFixed(4));
  drawRoiEditorCanvas();
}

function onRoiPointerUp(ev) {
  if (!APP.drag) return;
  APP.drag = null;
  try { $("preview-canvas").releasePointerCapture(ev.pointerId); } catch (e) { /* 忽略 */ }
}

async function saveRoi() {
  try {
    const r = await api("/api/roi", { method: "POST", body: { config: APP.editRoi } });
    APP.roiCfg = clone(r.config);
    APP.editRoi = clone(r.config);
    if (APP.boot) APP.boot.roi_config = clone(r.config);
    syncRoiControls();
    drawPreview();
    toast("ROI 已保存并立即生效");
  } catch (e) {
    toast("保存 ROI 失败：" + e.message, true);
  }
}

async function resetRoi() {
  if (!confirm("确定恢复默认 ROI 配置？当前自定义裁剪与偏移将被覆盖。")) return;
  try {
    const r = await api("/api/roi/reset", { method: "POST", body: {} });
    APP.roiCfg = clone(r.config);
    APP.editRoi = clone(r.config);
    if (APP.boot) APP.boot.roi_config = clone(r.config);
    syncRoiControls();
    drawRoiEditorCanvas();
    toast("ROI 已恢复为默认值（记得退出校准模式）");
  } catch (e) {
    toast("重置 ROI 失败：" + e.message, true);
  }
}

/* ---------------- 盘面状态表 ---------------- */
const STAT_LIMITS = {
  "turn": [1, 60],
  "me.hp": [0, 99], "me.pp": [0, 10], "me.max_pp": [0, 10], "me.evo": [0, 9], "me.super_evo": [0, 9],
  "me.hand_count": [0, 10], "me.deck_count": [0, 40], "me.graveyard_count": [0, 40], "me.shadows": [0, 99],
  "me.cards_played_this_turn": [0, 20],
  "opp.hp": [0, 99], "opp.pp": [0, 10], "opp.max_pp": [0, 10], "opp.evo": [0, 9], "opp.super_evo": [0, 9],
  "opp.hand_count": [0, 10], "opp.deck_count": [0, 40], "opp.graveyard_count": [0, 60], "opp.shadows": [0, 99],
};
const STAT_LABELS = {
  "me.hp": "体力", "me.evo": "EP", "me.super_evo": "SEP", "me.hand_count": "手牌", "me.deck_count": "牌库", "me.graveyard_count": "墓地", "me.shadows": "墓地/灵魂值",
  "me.cards_played_this_turn": "本回合连击",
  "opp.hp": "体力", "opp.evo": "EP", "opp.super_evo": "SEP", "opp.hand_count": "手牌", "opp.deck_count": "牌库", "opp.graveyard_count": "墓地", "opp.shadows": "连击/墓值",
};

function statTile(label, path, value, unit, extraClass = "") {
  return `<div class="stat ${extraClass}">
    <div class="stat-lbl">${esc(label)}</div>
    <div class="stat-main">
      <span class="stat-val">${esc(value)}${unit ? `<em>${esc(unit)}</em>` : ""}</span>
      <span class="stat-btns">
        <button class="stat-btn" type="button" title="${esc(label)} -1" data-step="-1" data-path="${path}">−</button>
        <button class="stat-btn up" type="button" title="${esc(label)} +1" data-step="1" data-path="${path}">＋</button>
      </span>
    </div>
  </div>`;
}

function ppTile(label, side, pp, maxPp) {
  return `<div class="stat">
    <div class="stat-lbl">${esc(label)}
      <span class="maxctl">
        <button class="stat-btn mini" type="button" title="PP 上限 -1" data-step="-1" data-path="${side}.max_pp">上−</button>
        <button class="stat-btn mini" type="button" title="PP 上限 +1" data-step="1" data-path="${side}.max_pp">上＋</button>
      </span>
    </div>
    <div class="stat-main">
      <span class="stat-val">${num(pp)}<em>/${num(maxPp)}</em></span>
      <span class="stat-btns">
        <button class="stat-btn" type="button" title="${esc(label)} -1" data-step="-1" data-path="${side}.pp">−</button>
        <button class="stat-btn up" type="button" title="${esc(label)} +1" data-step="1" data-path="${side}.pp">＋</button>
      </span>
    </div>
  </div>`;
}

function renderStateGrid() {
  const el = $("state-grid");
  const st = APP.state;
  if (!st) { el.innerHTML = `<div class="placeholder">尚未开始对局</div>`; return; }
  const me = st.me || {}, opp = st.opp || {};
  const firstTxt = Number(st.first) === 1 ? "敌方先手" : "我方先手";
  const myTurnTxt = st.my_turn === true ? "我方回合" : (st.my_turn === false ? "敌方回合" : "未识别");
  const myTurnCls = st.my_turn === true ? "color:#7dff86" : (st.my_turn === false ? "color:#ff8a8a" : "color:#8aa0bb");
  let html = "";
  html += `<div class="state-row round-row">
    <div class="row-lbl">对局</div>
    ${statTile("回合数", "turn", num(st.turn, 1))}
    <div class="stat">
      <div class="stat-lbl">当前回合</div>
      <div class="round-toggle">
        <span class="round-val" id="my-turn-val" style="${myTurnCls}">${myTurnTxt}</span>
        <button class="btn tiny" type="button" data-action="toggle-turn" title="手动切换 我方回合 / 敌方回合">切换</button>
      </div>
    </div>
    <div class="stat">
      <div class="stat-lbl">先后手</div>
      <div class="round-toggle">
        <span class="round-val">${firstTxt}</span>
        <button class="btn tiny" type="button" data-action="toggle-first" title="切换先后手">切换</button>
      </div>
    </div>
  </div>`;
  html += `<div class="state-row">
    <div class="row-lbl">我方</div>
    ${statTile("体力", "me.hp", num(me.hp))}
    ${ppTile("PP", "me", me.pp, me.max_pp)}
    ${statTile("EP", "me.evo", num(me.evo))}
    ${statTile("SEP", "me.super_evo", num(me.super_evo))}
  </div>`;
  html += `<div class="state-row">
    <div class="row-lbl"></div>
    ${statTile("手牌", "me.hand_count", num(me.hand_count))}
    ${statTile("牌库", "me.deck_count", num(me.deck_count))}
    ${statTile("墓地", "me.graveyard_count", num(me.graveyard_count))}
    ${statTile("墓地/灵魂值", "me.shadows", num(me.shadows))}
  </div>`;
  html += `<div class="state-row">
    <div class="row-lbl"></div>
    ${statTile("本回合连击", "me.cards_played_this_turn", num(me.cards_played_this_turn))}
    <div class="stat">
      <div class="stat-lbl">额外PP</div>
      <div class="stat-main">
        <span class="stat-val">${me.extra_pp_available ? "可用" : "已用"}</span>
        <span class="stat-btns"><button class="stat-btn" type="button" data-action="toggle-extra-pp" title="切换额外PP可用/已用">切换</button></span>
      </div>
    </div>
    <div class="stat">
      <div class="stat-lbl">本回合进化</div>
      <div class="stat-main">
        <span class="stat-val">${me.evolved_this_turn ? "已使用" : "未使用"}</span>
        <span class="stat-btns"><button class="stat-btn" type="button" data-action="toggle-evolved" title="切换本回合是否已进化">切换</button></span>
      </div>
    </div>
  </div>`;
  html += `<div class="state-row">
    <div class="row-lbl">对手</div>
    ${statTile("体力", "opp.hp", num(opp.hp))}
    ${ppTile("PP", "opp", opp.pp, opp.max_pp)}
    ${statTile("EP", "opp.evo", num(opp.evo))}
    ${statTile("SEP", "opp.super_evo", num(opp.super_evo))}
  </div>`;
  html += `<div class="state-row">
    <div class="row-lbl"></div>
    ${statTile("手牌", "opp.hand_count", num(opp.hand_count))}
    ${statTile("牌库", "opp.deck_count", num(opp.deck_count))}
    ${statTile("墓地", "opp.graveyard_count", num(opp.graveyard_count))}
    ${statTile("连击/墓值", "opp.shadows", num(opp.shadows))}
  </div>`;
  el.innerHTML = html;
}

function nestedValue(obj, path) {
  return path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
}

function buildPatch(paths) {
  const patch = {};
  for (const [path, val] of Object.entries(paths)) {
    const parts = path.split(".");
    let cur = patch;
    for (let i = 0; i < parts.length - 1; i++) {
      if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
      cur = cur[parts[i]];
    }
    cur[parts[parts.length - 1]] = val;
  }
  return patch;
}

async function onStateGridClick(ev) {
  const btn = ev.target.closest("button");
  if (!btn || !APP.state) return;
  if (btn.dataset.action === "toggle-turn") {
    await applyPatch({ my_turn: APP.state.my_turn === true ? false : true });
    return;
  }
  if (btn.dataset.action === "toggle-first") {
    await applyPatch({ first: Number(APP.state.first) === 1 ? 0 : 1 });
    return;
  }
  if (btn.dataset.action === "toggle-extra-pp") {
    await applyPatch({ me: { extra_pp_available: !APP.state.me.extra_pp_available } });
    return;
  }
  if (btn.dataset.action === "toggle-evolved") {
    await applyPatch({ me: { evolved_this_turn: !APP.state.me.evolved_this_turn } });
    return;
  }
  const path = btn.dataset.path;
  if (!path) return;
  const step = Number(btn.dataset.step);
  const lim = STAT_LIMITS[path] || [0, 99];
  const cur = num(nestedValue(APP.state, path), lim[0]);
  let nv = Math.max(lim[0], Math.min(lim[1], cur + step));
  const changes = { [path]: nv };
  if (path.endsWith(".pp")) {
    const side = path.split(".")[0];
    const maxPp = num(APP.state[side] && APP.state[side].max_pp, 0);
    if (nv > maxPp) changes[`${side}.max_pp`] = nv;
  } else if (path.endsWith(".max_pp")) {
    const side = path.split(".")[0];
    const pp = num(APP.state[side] && APP.state[side].pp, 0);
    if (nv < pp) changes[`${side}.pp`] = nv;
  }
  await applyPatch(buildPatch(changes));
}

/* ---------------- 手动修正与选卡弹窗 ---------------- */
function confClass(conf) {
  const c = num(conf, 1);
  if (c >= 0.62) return "conf-high";
  if (c >= 0.38) return "conf-mid";
  return "conf-low";
}

function fixCardHtml(side, kind, index, cid, conf, extra) {
  const meta = cardOf(cid) || { name: cardName(cid), cost: "?" };
  const pct = Math.round(Math.max(0, Math.min(1, num(conf, 1))) * 100);
  const stats = kind === "board" && extra ? extra : `${cOf(meta)}费`;
  const editBtn = kind === "board"
    ? `<button class="fc-edit" type="button" title="编辑随从/护符属性" data-edit="1">✎</button>`
    : "";
  return `<div class="fix-card ${confClass(conf)}" data-side="${side}" data-kind="${kind}" data-index="${index}" title="${esc(meta.name)}｜点击替换">
    <button class="fc-x" type="button" title="移除该卡" data-remove="1">✕</button>
    ${editBtn}
    <img src="${cardImg(cid)}" loading="lazy" alt="${esc(meta.name)}" onerror="this.style.visibility='hidden'">
    <div class="fc-name">${esc(meta.name)}</div>
    <div class="fc-meta"><span>${kind === "board" ? (stats || "") : esc(stats)}</span><span class="conf">${pct}%</span></div>
  </div>`;
}
function cOf(meta) { return meta && meta.cost != null ? meta.cost : "?"; }

function boardExtra(item, side) {
  if (!item) return "";
  if (item.kind === "amulet") return `护符${item.countdown != null ? "·" + item.countdown : ""}`;
  const meta = cardOf(item.card) || {};
  const baseAtk = meta.atk != null ? num(meta.atk, 0) : null;
  const baseHp = meta.hp != null ? num(meta.hp, 1) : null;
  const atk = num(item.atk, 0), hp = num(item.hp, 1);
  const atkCol = baseAtk != null && atk > baseAtk ? "#7dff86" : (baseAtk != null && atk < baseAtk ? "#ff9a9a" : "");
  const hpCol = baseHp != null && hp < baseHp ? "#ff7b7b" : (baseHp != null && hp > baseHp ? "#7dff86" : "");
  const atkHtml = atkCol ? `<b style="color:${atkCol}">${atk}</b>` : `${atk}`;
  const hpHtml = hpCol ? `<b style="color:${hpCol}">${hp}</b>` : `${hp}`;
  let tag = "";
  if (side === "me") {
    let txt = "", col = "#8aa0bb", bg = "rgba(120,140,170,0.18)";
    if (item.can_attack === false) {
      txt = "不可攻";
    } else if (item.can_attack === true && item.leader_attack === false) {
      txt = "仅解场"; col = "#ffe066"; bg = "rgba(255,210,60,0.16)";
    } else if (item.leader_attack === true || (item.can_attack === true && item.leader_attack !== false)) {
      txt = "可攻"; col = "#7dff86"; bg = "rgba(90,255,110,0.16)";
    }
    if (txt) tag = `<span style="display:inline-block;margin-left:3px;padding:0 4px;border-radius:4px;font-size:10px;line-height:15px;color:${col};background:${bg};border:1px solid ${col}">${txt}</span>`;
  }
  const evoTxt = item.super_evolved ? "·超进化" : (item.evolved ? "·进化" : "");
  return `${atkHtml}/${hpHtml}${evoTxt}${tag}`;
}

function renderFixPanels() {
  const st = APP.state;
  if (!st) return;
  const me = st.me || {}, opp = st.opp || {};
  const hand = me.hand || [];
  const handConf = me.hand_confidence || [];
  $("fix-hand-count").textContent = String(hand.length);
  $("fix-hand").innerHTML = hand.length
    ? hand.map((cid, i) => fixCardHtml("me", "hand", i, cid, handConf[i] != null ? handConf[i] : 1, "")).join("")
    : `<div class="fix-empty">暂无手牌：点「＋ 添加手牌」，或抓拍画面自动识别</div>`;
  for (const [side, id, cntId] of [["me", "fix-me-board", "fix-me-board-count"], ["opp", "fix-opp-board", "fix-opp-board-count"]]) {
    const board = (st[side] && st[side].board) || [];
    $(cntId).textContent = String(board.length);
    $(id).innerHTML = board.length
      ? board.map((b, i) => fixCardHtml(side, "board", i, b.card, b.confidence != null ? b.confidence : 1, boardExtra(b, side))).join("")
      : `<div class="fix-empty">暂无场面卡牌：点「＋ 添加随从 / 护符」</div>`;
  }
  const embs = [];
  for (const side of ["me", "opp"]) {
    for (const e of ((st[side] && st[side].emblems) || [])) embs.push({ ...e, side });
  }
  $("fix-emblem-count").textContent = String(embs.length);
  $("fix-emblems").innerHTML = embs.length
    ? embs.map((e) => {
        const meta = APP.emblemById[e.id] || { label: e.id, text_zh: "" };
        const cd = e.countdown != null ? ` · 倒数${e.countdown}` : "";
        return `<span class="mini-chip emblem-chip" title="${esc(meta.text_zh || meta.label)}">
          <span class="em-side">${e.side === "me" ? "我" : "对"}</span>
          <span class="mc-name">${esc(meta.label)}${cd}</span>
          <button class="em-x" type="button" data-emblem-side="${e.side}" data-emblem-id="${esc(e.id)}" title="移除该纹章">✕</button>
        </span>`;
      }).join("")
    : `<div class="fix-empty">暂无附加纹章：在上方选择归属与纹章后点「＋ 添加」</div>`;
}

async function addEmblem() {
  if (!APP.state) return;
  const side = $("emblem-side").value === "opp" ? "opp" : "me";
  const eid = $("emblem-select").value;
  const meta = APP.emblemById[eid];
  if (!meta) { toast("暂无可选纹章", true); return; }
  const cur = ((APP.state[side] && APP.state[side].emblems) || []).map((e) => ({ id: e.id, countdown: e.countdown }));
  if (cur.some((e) => e.id === eid)) { toast("该方已附加此纹章，无需重复添加", true); return; }
  cur.push({ id: eid, countdown: meta.countdown });
  await applyPatch({ [side]: { emblems: cur } });
}

async function onFixEmblemsClick(ev) {
  const btn = ev.target.closest("button[data-emblem-id]");
  if (!btn || !APP.state) return;
  const side = btn.dataset.emblemSide === "opp" ? "opp" : "me";
  const eid = btn.dataset.emblemId;
  const cur = ((APP.state[side] && APP.state[side].emblems) || [])
    .filter((e) => e.id !== eid).map((e) => ({ id: e.id, countdown: e.countdown }));
  await applyPatch({ [side]: { emblems: cur } });
}

async function onFixRowClick(ev) {
  const card = ev.target.closest(".fix-card");
  if (!card) return;
  const side = card.dataset.side, kind = card.dataset.kind, index = Number(card.dataset.index);
  if (ev.target.closest(".fc-x")) {
    await removeFixSlot(side, kind, index);
    return;
  }
  if (ev.target.closest(".fc-edit")) {
    openBoardEditor(side, index);
    return;
  }
  openPicker("replace", side, kind, index);
}

/* ---------------- 场面卡牌属性编辑（随从攻防 / 护符倒数 / 进化状态） ---------------- */
function openBoardEditor(side, index) {
  if (!APP.state) return;
  const board = (APP.state[side] && APP.state[side].board) || [];
  const item = board[index];
  if (!item) { toast("未找到该场面卡牌", true); return; }
  const meta = cardOf(item.card) || {};
  const isAmulet = item.kind === "amulet" || meta.type === "护符";
  APP.boardEditor = { side, index, isAmulet };
  $("board-editor-title").textContent = `编辑${side === "me" ? "我方" : "对手"}场面 · ${meta.name || cardName(item.card)}`;
  let html = "";
  if (isAmulet) {
    html = `<div class="be-grid">
      <label class="be-field"><span>倒数（留空 = 永久护符）</span>
        <input id="be-countdown" class="input" type="number" min="0" max="99" step="1" value="${item.countdown != null ? esc(item.countdown) : ""}" placeholder="永久" />
      </label>
      <label class="check be-check"><input id="be-activated" type="checkbox" ${item.activated ? "checked" : ""} /> 本回合已启动</label>
    </div>`;
  } else {
    const atk = item.atk != null ? item.atk : num(meta.atk, 0);
    const hp = item.hp != null ? item.hp : num(meta.hp, 1);
    const mhp = item.max_hp != null ? item.max_hp : Math.max(hp, num(meta.hp, 1));
    html = `<div class="be-grid">
      <label class="be-field"><span>攻击力</span><input id="be-atk" class="input" type="number" min="0" max="99" step="1" value="${esc(atk)}" /></label>
      <label class="be-field"><span>当前体力</span><input id="be-hp" class="input" type="number" min="1" max="99" step="1" value="${esc(hp)}" /></label>
      <label class="be-field"><span>最大体力</span><input id="be-maxhp" class="input" type="number" min="1" max="99" step="1" value="${esc(mhp)}" /></label>
    </div>
    <div class="be-checks">
      <label class="check be-check"><input id="be-evolved" type="checkbox" ${item.evolved ? "checked" : ""} /> 已进化</label>
      <label class="check be-check"><input id="be-super" type="checkbox" ${item.super_evolved ? "checked" : ""} /> 已超进化</label>
      <label class="check be-check"><input id="be-summoned" type="checkbox" ${item.summoned_this_turn ? "checked" : ""} /> 本回合登场</label>
      <label class="check be-check"><input id="be-attacked" type="checkbox" ${item.attacked ? "checked" : ""} /> 本回合已攻击</label>
    </div>`;
  }
  $("board-editor-body").innerHTML = html;
  $("board-editor-modal").classList.add("show");
  $("board-editor-modal").setAttribute("aria-hidden", "false");
}

function closeBoardEditor() {
  APP.boardEditor = null;
  $("board-editor-modal").classList.remove("show");
  $("board-editor-modal").setAttribute("aria-hidden", "true");
}

async function saveBoardEditor() {
  const ed = APP.boardEditor;
  if (!ed || !APP.state) return;
  const board = ((APP.state[ed.side] && APP.state[ed.side].board) || []).map((b, i) => {
    const meta = cardOf(b.card) || {};
    // 逐张按自身类型保留字段，避免编辑护符时把同排随从写成护符、或反之串台
    const isAm = b.kind === "amulet" || meta.type === "护符";
    const out = {
      card: b.card,
      slot: b.slot != null ? b.slot : i,
      kind: isAm ? "amulet" : "unit",
      confidence: b.confidence,
      score: b.score,
    };
    if (isAm) {
      out.countdown = b.countdown != null ? b.countdown : null;
      out.activated = !!b.activated;
    } else {
      out.atk = b.atk;
      out.hp = b.hp;
      out.max_hp = b.max_hp != null ? b.max_hp : Math.max(num(b.hp, 1), 1);
      out.evolved = !!b.evolved;
      out.super_evolved = !!b.super_evolved;
      out.summoned_this_turn = !!b.summoned_this_turn;
      out.attacked = !!b.attacked;
      out.kw = b.kw || [];
      // 保留状态机/视觉给出的可攻击态，避免手动改攻血时把「可攻/仅解场」标签抹掉
      if (b.can_attack !== undefined) {
        out.can_attack = !!b.can_attack;
        out.leader_attack = !!b.leader_attack;
        out.attacks_remaining = b.attacks_remaining != null ? b.attacks_remaining : (b.can_attack ? 1 : 0);
      }
    }
    return out;
  });
  const cur = board[ed.index];
  if (!cur) { closeBoardEditor(); return; }
  if (ed.isAmulet) {
    const raw = ($("be-countdown").value || "").trim();
    cur.countdown = raw === "" ? null : Math.max(0, Math.min(99, Math.round(Number(raw))));
    cur.activated = $("be-activated").checked;
  } else {
    cur.atk = Math.max(0, Math.min(99, Math.round(num($("be-atk").value, 0))));
    cur.hp = Math.max(1, Math.min(99, Math.round(num($("be-hp").value, 1))));
    cur.max_hp = Math.max(cur.hp, Math.min(99, Math.round(num($("be-maxhp").value, cur.hp))));
    cur.evolved = $("be-evolved").checked;
    cur.super_evolved = $("be-super").checked;
    cur.summoned_this_turn = $("be-summoned").checked;
    cur.attacked = $("be-attacked").checked;
  }
  closeBoardEditor();
  await applyPatch({ [ed.side]: { board } });
}

function onAddFixClick(ev) {
  const btn = ev.target.closest("button[data-add]");
  if (!btn) return;
  const v = btn.dataset.add;
  if (v === "hand") openPicker("add", "me", "hand", -1);
  else if (v === "me-board") openPicker("add", "me", "board", -1);
  else if (v === "opp-board") openPicker("add", "opp", "board", -1);
}

function nextFreeSlot(board) {
  const used = new Set(board.map((b, i) => (b.slot != null ? Number(b.slot) : i)));
  for (let i = 0; i < 7; i++) if (!used.has(i)) return i;
  return board.length;
}

async function removeFixSlot(side, kind, index) {
  if (!APP.state) return;
  if (kind === "hand") {
    const hand = (APP.state.me.hand || []).slice();
    hand.splice(index, 1);
    await applyPatch({ me: { hand } });
  } else {
    const board = ((APP.state[side] && APP.state[side].board) || []).slice();
    board.splice(index, 1);
    await applyPatch({ [side]: { board: board.map((b, i) => ({ ...b, slot: b.slot != null ? b.slot : i })) } });
  }
}

function openPicker(mode, side, kind, index) {
  if (!APP.state && kind !== "deck") return;
  APP.picker = { mode, side, kind, index };
  const sideZh = side === "me" ? "我方" : "对手";
  let title = "";
  if (kind === "deck") {
    title = mode === "add" ? "向采集卡组添加卡牌" : `替换采集卡组第 ${index + 1} 种卡牌`;
  } else if (kind === "hand") {
    title = mode === "add" ? "添加我方手牌" : `替换我方手牌第 ${index + 1} 张`;
  } else {
    title = mode === "add" ? `添加${sideZh}场面卡牌` : `替换${sideZh}场面第 ${index + 1} 张卡牌`;
  }
  $("picker-title").textContent = title + " · 支持中文 / 拼音搜索";
  $("picker-search").value = "";
  $("picker-scope").value = "usable";
  renderPicker();
  $("picker-modal").classList.add("show");
  $("picker-modal").setAttribute("aria-hidden", "false");
  setTimeout(() => $("picker-search").focus(), 30);
}

function closePicker() {
  APP.picker = null;
  $("picker-modal").classList.remove("show");
  $("picker-modal").setAttribute("aria-hidden", "true");
}

function renderPicker() {
  const pk = APP.picker;
  if (!pk) return;
  const q = ($("picker-search").value || "").trim().toLowerCase();
  const scope = $("picker-scope").value;
  let targetCls = 1;
  if (pk.kind === "deck") {
    targetCls = num((APP.deckScan && APP.deckScan.class_id) || $("deck-scan-class").value, 6);
  } else {
    targetCls = pk.side === "opp" ? num(APP.state && APP.state.opp && APP.state.opp.class_id, 1) : num(APP.state && APP.state.me && APP.state.me.class_id, 1);
  }
  const terms = q.split(/\s+/).filter(Boolean);
  const matched = [];
  for (const c of APP.cardsList) {
    if (scope === "usable") {
      if (!(c.class_id === 0 || c.class_id === targetCls)) continue;
      if (pk.kind === "deck" && c.is_token) continue;
    } else if (scope === "class") {
      if (c.class_id !== targetCls) continue;
      if (pk.kind === "deck" && c.is_token) continue;
    } else if (scope === "neutral") {
      if (c.class_id !== 0) continue;
      if (pk.kind === "deck" && c.is_token) continue;
    } else if (scope === "token") {
      if (!c.is_token) continue;
    } else if (scope === "all") {
      if (pk.kind === "deck" && c.is_token) continue;
    }
    if (terms.length) {
      const hay = `${c.name} ${c.py || ""} ${c.py_short || ""} ${c.card_id} ${c.class_name} ${c.type} ${c.trait || ""}`.toLowerCase();
      if (!terms.every((t) => hay.includes(t))) continue;
    }
    matched.push(c);
  }
  const limit = 120;
  const show = matched.slice(0, limit);
  $("picker-hint").textContent = matched.length
    ? `共匹配 ${matched.length} 张${matched.length > limit ? `，显示前 ${limit} 张（请输入关键词缩小范围）` : ""}`
    : "没有符合条件的卡牌，请更换关键词或筛选范围";
  $("picker-grid").innerHTML = show.map((c) => {
    const extra = c.is_token ? "衍生物" : (c.type === "随从" ? `攻${c.atk ?? "-"}/血${c.hp ?? "-"}` : c.type);
    return `<div class="pick-card" data-pick-cid="${c.card_id}" title="${esc(c.name)}｜${esc(c.effect_zh || "")}">
      <img src="${esc(c.image_url || cardImg(c.card_id))}" loading="lazy" alt="${esc(c.name)}" onerror="this.style.visibility='hidden'">
      <div class="pk-name"><span class="pk-cost">${c.cost}</span>${esc(c.name)}</div>
      <div class="pk-meta">${esc(c.class_name)} · ${esc(extra)}${c.py_short ? " · " + esc(c.py_short) : ""}</div>
    </div>`;
  }).join("");
}

async function choosePickerCard(cid) {
  const pk = APP.picker;
  if (!pk) return;
  if (pk.kind === "deck") {
    if (!APP.deckScan) return;
    const meta = cardOf(cid);
    if (!meta || meta.is_token) { toast("卡组只能添加可收集卡牌", true); return; }
    const cards = APP.deckScan.cards || [];
    if (pk.mode === "replace") {
      const old = cards[pk.index];
      const keepCnt = old ? num(old.count, 1) : 1;
      const existIdx = cards.findIndex((x, i) => i !== pk.index && Number(x.card_id) === Number(cid));
      if (existIdx >= 0) {
        cards[existIdx].count = Math.min(3, num(cards[existIdx].count, 1) + keepCnt);
        cards.splice(pk.index, 1);
      } else {
        cards[pk.index] = { card_id: Number(cid), name: meta.name, cost: meta.cost, class_id: meta.class_id, class_name: meta.class_name, card_type: meta.type, count: keepCnt, image_url: meta.image_url };
      }
    } else {
      const exist = cards.find((x) => Number(x.card_id) === Number(cid));
      if (exist) {
        if (exist.count >= 3) { toast(`「${meta.name}」已达 3 张上限`, true); return; }
        exist.count += 1;
      } else {
        cards.push({ card_id: Number(cid), name: meta.name, cost: meta.cost, class_id: meta.class_id, class_name: meta.class_name, card_type: meta.type, count: 1, image_url: meta.image_url });
      }
    }
    cards.sort((a, b) => (num(a.cost) - num(b.cost)) || (num(a.class_id) - num(b.class_id)) || (num(a.card_id) - num(b.card_id)));
    APP.deckScan.validation = null;
    closePicker();
    renderDeckModal();
    return;
  }
  if (!APP.state) return;
  const patch = {};
  if (pk.kind === "hand") {
    const hand = (APP.state.me.hand || []).slice();
    if (pk.mode === "replace") hand[pk.index] = cid; else hand.push(cid);
    if (hand.length > 10) { toast("手牌最多 10 张", true); return; }
    patch.me = { hand };
  } else {
    const board = ((APP.state[pk.side] && APP.state[pk.side].board) || []).map((b, i) => ({ ...b, slot: b.slot != null ? b.slot : i }));
    if (pk.mode === "replace") {
      const slot = board[pk.index] && board[pk.index].slot != null ? board[pk.index].slot : pk.index;
      board[pk.index] = { card: cid, slot };
    } else {
      board.push({ card: cid, slot: nextFreeSlot(board) });
    }
    patch[pk.side] = { board };
  }
  closePicker();
  await applyPatch(patch);
}

/* ---------------- 手动补丁 & 分析 ---------------- */
async function applyPatch(patch, opts = {}) {
  if (APP.patchBusy) { toast("上一次修正仍在计算，请稍候"); return; }
  APP.patchBusy = true;
  try {
    const r = await api("/api/state/override", { method: "POST", body: { patch, analyze: opts.analyze !== false, depth: currentDepth() } });
    applyServerState(r);
    if (r.advice && r.advice.ok === false) APP.adviceError = r.advice.error || "分析失败";
    renderAll();
  } catch (e) {
    toast("修正失败：" + e.message, true);
  } finally {
    APP.patchBusy = false;
  }
}

async function runAnalyze() {
  if (APP.analyzeBusy) return;
  if (!APP.state) { toast("尚未开始对局", true); return; }
  APP.analyzeBusy = true;
  const btn = $("btn-analyze");
  btn.disabled = true;
  btn.textContent = "分析中…";
  $("advice-meta").textContent = "PIMC 推演中…";
  try {
    const res = await api("/api/advice/analyze", { method: "POST", body: { model_id: $("sel-model").value, depth: currentDepth() } });
    APP.advice = res;
    APP.adviceError = null;
    if (res.tracker) APP.tracker = res.tracker;
    renderAll();
  } catch (e) {
    APP.advice = null;
    APP.adviceError = e.message;
    renderAll();
    toast("分析失败：" + e.message, true);
  } finally {
    APP.analyzeBusy = false;
    btn.disabled = false;
    btn.textContent = "立即分析";
  }
}

/* ---------------- 渲染：KPI / 抽牌 / 建议 / 追踪 / 候补 ---------------- */
function adviceOk() { return APP.advice && APP.advice.ok !== false; }

function renderKPI() {
  const a = adviceOk() ? APP.advice : null;
  const valEl = $("kpi-win"), bar = $("kpi-bar"), lethCard = $("kpi-lethal-card");
  if (!a) {
    valEl.innerHTML = `--<small>%</small>`;
    valEl.className = "kpi-value";
    bar.style.width = "0%";
    $("kpi-model").textContent = "模型：等待分析";
    $("kpi-lethal").textContent = APP.adviceError ? "分析失败" : "等待分析";
    lethCard.classList.remove("danger");
    $("kpi-pimc").textContent = "PIMC 耗时 -- ms";
    $("kpi-elapsed").textContent = "总耗时 -- ms";
    return;
  }
  const wp = num(a.best && a.best.win_pct, 0);
  valEl.innerHTML = `${wp.toFixed(1)}<small>%</small>`;
  valEl.className = "kpi-value " + (wp >= 60 ? "good" : wp < 40 ? "bad" : "warn");
  bar.style.width = `${Math.max(0, Math.min(100, wp))}%`;
  $("kpi-model").textContent = `模型：${a.model_name || a.model_id} · ${a.depth_label || a.depth || "标准"}${a.lethal && a.lethal.worlds ? ` · worlds=${a.lethal.worlds}` : ""}`;
  const L = a.lethal || {};
  if (a.phase === "mulligan") {
    $("kpi-lethal").textContent = a.first === 1 ? "换牌阶段 · 后手" : "换牌阶段 · 先手";
    lethCard.classList.remove("danger");
    $("kpi-pimc").textContent = `神经推理 ${num(a.pimc_ms).toFixed(1)} ms`;
  } else {
    if (L.verified) {
      $("kpi-lethal").textContent = "当回合必斩（确定性已验证）";
      lethCard.classList.add("danger");
    } else if (L.triggered) {
      $("kpi-lethal").textContent = "存在斩杀线（含随机/抽牌，请逐步重算）";
      lethCard.classList.add("danger");
    } else {
      $("kpi-lethal").textContent = "暂无当回合斩杀";
      lethCard.classList.remove("danger");
    }
    $("kpi-pimc").textContent = `PIMC 耗时 ${num(a.pimc_ms).toFixed(0)} ms`;
  }
  $("kpi-elapsed").textContent = `总耗时 ${num(a.elapsed_ms).toFixed(0)} ms`;
}

function stepTag(desc, isLast, verified) {
  if (isLast && verified) return "斩杀";
  if (desc.startsWith("保留")) return "保留";
  if (desc.startsWith("换掉")) return "换掉";
  if (desc.includes("超进化")) return "超进化";
  if (desc.includes("进化")) return "进化";
  if (desc.includes("攻击")) return "攻击";
  if (desc.includes("结束回合")) return "收尾";
  if (desc.includes("护符")) return "护符";
  return "";
}

function renderAdvice() {
  const stateEl = $("advice-state"), routeEl = $("best-route"), warnEl = $("advice-warnings");
  const a = adviceOk() ? APP.advice : null;
  const err = APP.adviceError || (APP.advice && APP.advice.ok === false ? APP.advice.error : "");
  if (!a) {
    if (APP.lastPhase === "match_intro") {
      stateEl.className = "advice-state";
      stateEl.textContent = "已检测到开场对阵并自动同步对手职业，等待进入起手换牌阶段…";
    } else if (APP.lastPhase === "mulligan") {
      stateEl.className = "advice-state";
      stateEl.textContent = "当前处于起手换牌阶段：正在识别起手 4 张牌…";
    } else if (err) {
      stateEl.className = "advice-state error";
      stateEl.textContent = "暂不能推演：" + err;
    } else {
      stateEl.className = "advice-state";
      stateEl.textContent = APP.state ? "盘面已就绪：抓拍画面或手动添加手牌/场面后，点击「立即分析」。" : "等待对局初始化…";
    }
    routeEl.innerHTML = "";
    warnEl.innerHTML = "";
    $("advice-meta").textContent = "";
    return;
  }
  const best = a.best || {};
  const isMull = a.phase === "mulligan";
  const L = a.lethal || {};
  $("advice-meta").textContent = isMull
    ? `${a.model_name || a.model_id} · ${a.depth_label || "起手换牌"} · ${num(a.pimc_ms).toFixed(1)} ms`
    : `${a.model_name || a.model_id} · ${a.depth_label || a.depth || "标准"} · ${num(a.pimc_ms).toFixed(0)} ms`;
  const forkLethal = !isMull && !!(L.verified === false && (L.triggered || L.all_lethal || num(L.lethal_worlds) > 0));
  const lethalHot = !isMull && !!(L.verified || L.triggered);
  stateEl.className = "advice-state" + (lethalHot ? " lethal" : "");
  if (isMull) {
    stateEl.textContent = `${best.summary_zh || "起手换牌推荐"} · 预估对局胜率 ${fmt1(best.win_pct)}%`;
  } else if (L.verified) {
    stateEl.textContent = `当回合必斩（确定性已验证）：已找到 ${best.steps ? best.steps.length : 0} 步可直接取胜路线，请按下方顺序执行！`;
  } else if (forkLethal) {
    stateEl.textContent = `存在斩杀线（含随机/抽牌，请逐步重算）：搜索在 ${num(L.lethal_worlds)}/${num(L.worlds)} 个定化世界找到斩杀线${L.diverged ? "，主线路中途分叉" : ""}，执行关键步后请抓拍重算。`;
  } else if (L.diverged || best.diverged) {
    stateEl.textContent = `主推荐胜率 ${fmt1(best.win_pct)}% · 共 ${best.steps ? best.steps.length : 0} 步 · 主路线含抽牌或随机效果，执行关键步后请抓拍重算。`;
  } else {
    stateEl.textContent = `主推荐胜率 ${fmt1(best.win_pct)}% · 共 ${best.steps ? best.steps.length : 0} 步 · PIMC ${num(a.pimc_ms).toFixed(0)} ms`;
  }
  const steps = best.steps || [];
  if (!steps.length) {
    routeEl.innerHTML = `<div class="placeholder">当前没有可执行的己方回合动作</div>`;
  } else {
    let h = "";
    steps.forEach((s, i) => {
      const tag = stepTag(s.desc_zh || "", i === steps.length - 1, !!best.verified_lethal);
      const tagCls = tag === "保留" ? " keep" : (tag === "换掉" ? " swap" : "");
      h += `<div class="route-step"><span class="idx">${i + 1}</span><span class="txt">${esc(s.desc_zh || "动作")}</span>${tag ? `<span class="tag${tagCls}">${esc(tag)}</span>` : ""}</div>`;
      if (i < steps.length - 1) h += `<div class="route-arrow">▼</div>`;
    });
    if (isMull) {
      h += `<div class="best-summary">
        <span class="tag-chip cyan">推荐度 ${fmt1(best.prob_pct)}%</span>
        <span class="tag-chip green">${a.first === 1 ? "后手起手" : "先手起手"}</span>
        <span class="tag-chip">预估胜率 ${fmt1(best.win_pct)}%</span>
      </div>`;
    } else {
      h += `<div class="best-summary">
        <span class="tag-chip cyan">主推荐胜率 ${fmt1(best.win_pct)}%</span>
        <span class="tag-chip">${steps.length} 步</span>
        <span class="tag-chip ${(best.verified_lethal || forkLethal) ? "red" : ""}">${best.verified_lethal ? "当回合必斩（确定性已验证）" : (forkLethal ? "存在斩杀线（含随机/抽牌，请逐步重算）" : (best.diverged ? "主路线含随机/抽牌分叉（非斩杀警报）" : "未见当回合斩杀"))}</span>
        <span class="tag-chip">世界 ${num(L.worlds)} 个</span>
      </div>`;
    }
    routeEl.innerHTML = h;
  }
  const warns = a.warnings || [];
  warnEl.innerHTML = warns.map((w) =>
    `<div class="warn-item ${esc(w.level || "info")}">${esc(w.text || "")}</div>`
  ).join("");
}

function renderDrawProbs() {
  const el = $("draw-probs");
  const st = APP.state;
  const tr = APP.tracker || {};
  const rows = (tr.draw_probs && tr.draw_probs.length ? tr.draw_probs : (APP.advice && APP.advice.draw_probs) || []);
  const remaining = num(st && st.me && st.me.deck_count, num(tr.deck_remaining, 0));
  $("draw-deck-info").textContent = `剩余牌库 ${rows.length ? num(rows[0].deck_remaining, remaining) : remaining} / 40`;
  if (!rows.length) {
    el.innerHTML = `<div class="placeholder">牌库为空或尚未识别出剩余牌库，可在左侧手动修正「牌库」张数</div>`;
    return;
  }
  el.innerHTML = rows.map((r) => {
    const meta = cardOf(r.card_id) || {};
    const effect = meta.effect_zh || "";
    return `<div class="draw-item" title="${esc(effect || r.name || "")}">
      <img src="${esc(r.image_url || cardImg(r.card_id))}" loading="lazy" alt="${esc(r.name)}" onerror="this.style.visibility='hidden'">
      <div style="min-width:0">
        <div class="draw-name">${esc(r.name || cardName(r.card_id))}</div>
        <div class="draw-sub">
          <span>${num(r.copies)} 张 / 余 ${num(r.deck_remaining)}</span>
          <span class="draw-bar"><i style="width:${Math.max(2, Math.min(100, num(r.prob) * 2))}%"></i></span>
        </div>
      </div>
      <div class="draw-pct">${fmt1(r.prob)}%</div>
    </div>`;
  }).join("");
}

function miniCardChip(cid, extraTitle = "", count = 1) {
  const meta = cardOf(cid) || { name: cardName(cid) };
  const n = Math.max(1, num(count, 1));
  const cnt = n > 1 ? `<span class="mc-count">×${n}</span>` : "";
  return `<span class="mini-chip" title="${esc(meta.name + (extraTitle ? "｜" + extraTitle : ""))}"><img src="${cardImg(cid)}" loading="lazy" alt="" onerror="this.style.visibility='hidden'"><span class="mc-name">${esc(meta.name)}</span>${cnt}</span>`;
}

function renderTrack() {
  const st = APP.state, tr = APP.tracker || {};
  const myEl = $("my-track"), oppEl = $("opp-track");
  if (!st) { myEl.innerHTML = `<div class="placeholder">等待开局</div>`; oppEl.innerHTML = `<div class="placeholder">等待开局</div>`; renderEventLog(); return; }
  const me = st.me || {}, opp = st.opp || {};
  const deckMeta = APP.boot && APP.boot.decks ? APP.boot.decks.find((d) => d.id === st.deck_id) : null;
  $("my-deck-format").textContent = deckMeta ? (deckMeta.is_rotation ? "指定环境" : "无限环境") : "";
  const hand = me.hand || [];
  let mh = `<div class="track-line"><span>当前卡组</span><b title="${esc(st.deck_name || "")}">${esc(st.deck_name || "未命名")}</b></div>
    <div class="track-line"><span>形态 / 职业</span><span><span class="accent">${esc(st.archetype || "—")}</span> · ${esc(classCn(me.class_id))}</span></div>
    <div class="track-line"><span>剩余牌库</span><span><span class="accent">${num(me.deck_count)}</span> / 40 张</span></div>
    <div class="track-line"><span>墓地 / 连击值</span><span>墓地 <b>${num(me.graveyard_count)}</b> · 连击/墓值 <b>${num(me.shadows)}</b></span></div>
    <div class="track-divider"></div>
    <div class="track-line"><span>当前手牌（${hand.length}）</span><span class="dim small">${num(me.hand_count)} 张计数</span></div>
    <div class="mini-cards">${hand.length ? hand.map((c) => miniCardChip(c)).join("") : `<span class="dim small">暂无已识别手牌</span>`}</div>
    <div class="track-sub">已激活纹章：${esc(emblemText(me, opp))}</div>`;
  myEl.innerHTML = mh;

  const belief = (APP.advice && APP.advice.ok && APP.advice.opp_belief && APP.advice.opp_belief.length)
    ? APP.advice.opp_belief : (tr.opp_archetypes || []);
  $("opp-class-lbl").textContent = "对手职业 " + classCn(opp.class_id);
  let bh = "";
  if (belief.length) {
    bh = belief.map((b) => `<div class="belief-row">
      <span class="belief-name">${esc(b.archetype)}</span><span class="belief-pct">${fmt1(b.prob)}%</span>
      <span class="belief-bar"><i style="width:${Math.max(0, Math.min(100, num(b.prob)))}%"></i></span>
    </div>`).join("");
  } else {
    bh = `<div class="track-sub">尚无公开牌，等待对手亮牌后给出形态后验…</div>`;
  }
  const pub = tr.opp_public_cards || [];
  const pubTotal = pub.reduce((acc, c) => acc + Math.max(1, num(c.count, 1)), 0);
  const dangerWarns = ((APP.advice && APP.advice.warnings) || []).filter((w) => w.level === "danger" && w.kind !== "lethal");
  let oh = `<div class="track-line"><span>剩余牌库 / 手牌</span><span><span class="accent">${num(opp.deck_count)}</span> / 40 · 手牌 <b>${num(opp.hand_count)}</b></span></div>
    <div class="track-line"><span>形态推断 Top-3</span><span class="dim small">基于已公开牌</span></div>
    ${bh}
    <div class="track-divider"></div>
    <div class="track-line"><span>已公开 / 墓地（${pubTotal}）</span><span class="dim small">墓地 ${num(opp.graveyard_count)}</span></div>
    <div class="mini-cards">${pub.length ? pub.slice(0, 14).map((c) => miniCardChip(c.card_id, c.effect_zh, c.count != null ? c.count : 1)).join("") : `<span class="dim small">尚未观察到公开卡牌</span>`}</div>`;
  if (dangerWarns.length) {
    oh += `<div class="warn-list" style="margin-top:2px">${dangerWarns.slice(0, 2).map((w) => `<div class="warn-item danger">${esc(w.text)}</div>`).join("")}</div>`;
  }
  oppEl.innerHTML = oh;
  renderEventLog();
}

/* 对局事件日志（状态机流水，最新在上） */
function renderEventLog() {
  const el = $("eventlog-list");
  if (!el) return;
  const raw = Array.isArray(APP.eventLog)
    ? APP.eventLog
    : ((APP.tracker && Array.isArray(APP.tracker.event_log)) ? APP.tracker.event_log : []);
  const cnt = $("eventlog-count");
  if (cnt) cnt.textContent = raw.length ? `最近 ${raw.length} 条` : "";
  if (!raw.length) {
    el.innerHTML = `<div class="placeholder">暂无对局事件（回合切换 / 出牌 / 召唤 / 进化 / 攻击 / 离场均会自动记录）</div>`;
    return;
  }
  const icon = { TURN_START: "⏱", PLAY_CARD: "🃏", SUMMON: "＋", EVOLVE: "✦", SUPER_EVOLVE: "✧", ATTACK: "⚔", DESTROY: "✕" };
  const rows = raw.slice(-30).reverse();
  el.innerHTML = rows.map((e) => {
    const side = e.side === "opp" ? "opp" : (e.side === "me" ? "me" : "sys");
    const t = String(e.type || "");
    return `<div class="eventlog-row ${side} type-${esc(t)}">
      <span class="evt-ico">${icon[t] || "•"}</span>
      <span class="evt-text">${esc(e.text || "")}</span>
      <span class="evt-at">${esc(e.at || "")}</span>
    </div>`;
  }).join("");
}

function classCn(id) {
  const map = { 0: "中立", 1: "精灵", 2: "皇家护卫", 3: "巫师", 4: "龙族", 5: "梦魇", 6: "主教", 7: "超越者" };
  return map[Number(id)] || "未知";
}

function emblemText(me, opp) {
  const names = [];
  for (const [side, label] of [["me", "我"], ["opp", "对"]]) {
    for (const e of ((side === "me" ? me : opp).emblems || [])) {
      const meta = APP.emblemById[e.id] || { label: e.id };
      names.push(`${label}方·${meta.label}${e.countdown != null ? `(倒${e.countdown})` : ""}`);
    }
  }
  return names.length ? names.join("、") : "无";
}

function renderCandidates() {
  const el = $("candidates");
  const a = adviceOk() ? APP.advice : null;
  if (!a) {
    el.innerHTML = `<div class="placeholder">分析后展示 3 套候选回合路线</div>`;
    return;
  }
  const cands = a.candidates || [];
  let h = "";
  for (let i = 0; i < 3; i++) {
    const c = cands[i];
    if (!c) {
      h += `<div class="cand-item"><div class="cand-head"><span class="cand-rank">#${i + 1}</span><span class="cand-label dim">暂无更多可用候补首动</span></div></div>`;
      continue;
    }
    const delta = num(c.delta_pct, 0);
    const dTxt = `${delta > 0 ? "+" : ""}${delta.toFixed(1)}%`;
    const steps = c.steps || [];
    const stepHtml = steps.length
      ? steps.map((s, k) => `<span class="cand-step">${k + 1}. ${esc(s.desc_zh || "动作")}</span>`).join(`<span class="cand-sep">→</span>`)
      : `<span class="dim small">无可用步骤</span>`;
    h += `<div class="cand-item ${i === 0 ? "rank-1" : ""} ${c.verified_lethal ? "lethal" : ""}">
      <div class="cand-head">
        <span class="cand-rank">#${c.rank || i + 1}</span>
        <span class="cand-label">${esc(c.label || (i === 0 ? "主推荐" : "候补"))}</span>
        <span class="cand-win">${a.phase === "mulligan" ? `推荐度 ${fmt1(c.prob_pct != null ? c.prob_pct : c.win_pct)}%` : `胜率 ${fmt1(c.win_pct)}%`}</span>
        <span class="cand-delta ${Math.abs(delta) < 0.05 ? "zero" : ""}">Δ ${dTxt}</span>
        ${c.verified_lethal ? `<span class="tag-chip red">当回合斩杀</span>` : ""}
        <span class="tag-chip">${steps.length} 步</span>
      </div>
      <div class="cand-steps">${stepHtml}</div>
    </div>`;
  }
  el.innerHTML = h;
}

function renderAll() {
  renderStateGrid();
  renderFixPanels();
  renderKPI();
  renderDrawProbs();
  renderAdvice();
  renderTrack();
  renderCandidates();
  updateCaptureUI();
}

/* ---------------- 采集当前卡组弹窗 ---------------- */
function defaultDeckCaptureName(clsId) {
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  return `采集·${classCn(clsId)} ${hh}:${mm}`;
}

function openDeckModal() {
  APP.deckModalOpen = true;
  stopTimer();
  const curCls = num((APP.state && APP.state.me && APP.state.me.class_id) || 6, 6);
  if (!APP.deckScan) {
    APP.deckScan = { class_id: curCls, cards: [], validation: null, elapsed_ms: 0 };
  }
  $("deck-scan-class").value = String(APP.deckScan.class_id || curCls);
  if (!$("deck-scan-name").value.trim()) {
    $("deck-scan-name").value = defaultDeckCaptureName(APP.deckScan.class_id || curCls);
  }
  $("deck-modal").classList.add("show");
  $("deck-modal").setAttribute("aria-hidden", "false");
  renderDeckModal();
  if (APP.stream) {
    captureWindowForDeckScan();
  }
}

function closeDeckModal() {
  $("deck-modal").classList.remove("show");
  $("deck-modal").setAttribute("aria-hidden", "true");
  APP.deckModalOpen = false;
  scheduleTimer();
}

async function captureWindowForDeckScan() {
  if (!APP.stream) {
    toast("当前未共享游戏窗口，请点击「上传卡组截图」或先选择游戏窗口", true);
    return;
  }
  const v = $("video");
  if (!v || v.readyState < 2 || !v.videoWidth) {
    toast("共享画面尚未就绪，请稍候重试", true);
    return;
  }
  try {
    const canvas = document.createElement("canvas");
    const s0 = Math.min(1, Math.max(1280 / v.videoWidth, 720 / v.videoHeight));
    const maxDim = Math.max(v.videoWidth * s0, v.videoHeight * s0);
    const s = maxDim > 2240 ? s0 * (2240 / maxDim) : s0;
    canvas.width = Math.max(2, Math.round(v.videoWidth * s));
    canvas.height = Math.max(2, Math.round(v.videoHeight * s));
    canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("截图失败");
    await scanDeckBlob(blob, "deck.png");
  } catch (e) {
    toast("抓拍卡组失败：" + e.message, true);
  }
}

function handleDeckFileUpload(ev) {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  ev.target.value = "";
  scanDeckBlob(file, file.name || "deck.png");
}

async function scanDeckBlob(blob, filename) {
  $("deck-scan-elapsed").textContent = "正在识别卡组页面…";
  $("deck-scan-validation").className = "deck-val-banner";
  $("deck-scan-validation").textContent = "正在识别职业、费用曲线、卡画与数量徽章…";
  try {
    const fd = new FormData();
    fd.append("file", blob, filename);
    const res = await api("/api/deck/scan", { method: "POST", form: fd });
    if (!res.ok) {
      $("deck-scan-elapsed").textContent = "识别未完成";
      $("deck-scan-validation").className = "deck-val-banner err";
      $("deck-scan-validation").textContent = res.error || "未能识别卡组";
      return;
    }
    APP.deckScan = {
      class_id: num(res.class_id, 6),
      cards: (res.cards || []).map((c) => ({ ...c })),
      validation: res.validation || null,
      elapsed_ms: num(res.elapsed_ms, 0),
    };
    $("deck-scan-class").value = String(APP.deckScan.class_id);
    $("deck-scan-name").value = defaultDeckCaptureName(APP.deckScan.class_id);
    $("deck-scan-elapsed").textContent = `识别耗时 ${Math.round(APP.deckScan.elapsed_ms)} ms · ${res.grid ? `${res.grid.rows}行/${res.grid.total_slots}格` : ""}`;
    renderDeckModal();
  } catch (e) {
    $("deck-scan-elapsed").textContent = "识别失败";
    $("deck-scan-validation").className = "deck-val-banner err";
    $("deck-scan-validation").textContent = "卡组识别失败：" + e.message;
  }
}

function renderDeckModal() {
  const ds = APP.deckScan || { class_id: 6, cards: [], validation: null };
  const cards = ds.cards || [];
  const total = cards.reduce((acc, c) => acc + Math.max(0, num(c.count, 0)), 0);
  const cntEl = $("deck-scan-count");
  cntEl.textContent = `${total} / 40`;
  cntEl.className = "pill deck-cnt-badge" + (total === 40 ? " ok" : "");

  const val = ds.validation;
  const valEl = $("deck-scan-validation");
  const clsId = num($("deck-scan-class").value || ds.class_id, 6);
  const badClassCards = cards.filter((c) => {
    const meta = cardOf(c.card_id);
    return meta && meta.class_id !== 0 && meta.class_id !== clsId;
  });

  if (!cards.length) {
    valEl.className = "deck-val-banner";
    valEl.textContent = "请抓取游戏内「编辑牌组」画面或上传卡组截图，也可点击「＋ 添加卡牌」手动组卡。";
  } else if (badClassCards.length) {
    valEl.className = "deck-val-banner err";
    valEl.textContent = `存在与当前职业（${classCn(clsId)}）不符的卡牌：${badClassCards.map((c) => c.name).join("、")}`;
  } else if (total === 40 && val && val.valid) {
    valEl.className = "deck-val-banner ok";
    valEl.textContent = val.summary || "校验通过：40/40 张卡表与顶部曲线完全一致";
  } else if (total === 40) {
    valEl.className = "deck-val-banner ok";
    valEl.textContent = "已凑齐 40/40 张合法卡组，可直接保存并应用。";
  } else {
    valEl.className = "deck-val-banner warn";
    valEl.textContent = (val && val.summary && val.total_count === total)
      ? val.summary
      : `当前 ${total}/40 张（需凑齐 40 张方可保存应用；可用 −/＋ 调整或点击卡牌替换）`;
  }

  $("btn-deck-apply").disabled = !(total === 40 && badClassCards.length === 0);

  const grid = $("deck-scan-grid");
  if (!cards.length) {
    grid.innerHTML = `<div class="placeholder">暂无识别卡牌</div>`;
    return;
  }
  grid.innerHTML = cards.map((c, i) => {
    const meta = cardOf(c.card_id) || {};
    const img = c.image_url || meta.image_url || cardImg(c.card_id);
    const tp = c.card_type || meta.type || "";
    return `<div class="deck-card" data-deck-idx="${i}">
      <div class="deck-card-top" title="点击替换为其他卡牌">
        <img src="${esc(img)}" loading="lazy" alt="${esc(c.name)}" onerror="this.style.visibility='hidden'" />
        <div class="deck-card-info">
          <div class="deck-card-name">[${num(c.cost)}] ${esc(c.name || cardName(c.card_id))}</div>
          <div class="deck-card-sub">${esc(classCn(c.class_id))} · ${esc(tp)}</div>
        </div>
      </div>
      <div class="deck-card-ctrl">
        <button class="btn tiny" type="button" data-deck-delta="-1">−</button>
        <span class="cnt-val">×${num(c.count, 1)}</span>
        <button class="btn tiny" type="button" data-deck-delta="1">＋</button>
      </div>
    </div>`;
  }).join("");
}

function onDeckGridClick(ev) {
  const cardEl = ev.target.closest(".deck-card");
  if (!cardEl || !APP.deckScan) return;
  const idx = Number(cardEl.dataset.deckIdx);
  const cards = APP.deckScan.cards || [];
  const item = cards[idx];
  if (!item) return;
  const btn = ev.target.closest("button[data-deck-delta]");
  if (btn) {
    const d = Number(btn.dataset.deckDelta) || 0;
    const next = num(item.count, 1) + d;
    if (next <= 0) cards.splice(idx, 1);
    else item.count = Math.min(3, next);
    APP.deckScan.validation = null;
    renderDeckModal();
    return;
  }
  if (ev.target.closest(".deck-card-top")) {
    openPicker("replace", "me", "deck", idx);
  }
}

async function applyCapturedDeck() {
  if (!APP.deckScan) return;
  const clsId = num($("deck-scan-class").value || APP.deckScan.class_id, 6);
  const name = ($("deck-scan-name").value || "").trim() || defaultDeckCaptureName(clsId);
  const cardIds = [];
  for (const c of APP.deckScan.cards || []) {
    const cnt = Math.max(0, Math.min(3, num(c.count, 0)));
    for (let k = 0; k < cnt; k++) cardIds.push(Number(c.card_id));
  }
  if (cardIds.length !== 40) { toast(`当前共 ${cardIds.length} 张，需满 40 张`, true); return; }
  const btn = $("btn-deck-apply");
  btn.disabled = true;
  btn.textContent = "应用中…";
  try {
    const res = await api("/api/deck/apply", {
      method: "POST",
      body: { name, class_id: clsId, card_ids: cardIds, save: true, apply_now: true },
    });
    if (APP.boot && res.decks) {
      APP.boot.decks = res.decks;
    }
    fillDeckSelect(res.decks || (APP.boot && APP.boot.decks) || [], res.deck && res.deck.id);
    applyServerState(res);
    APP.advice = null;
    APP.adviceError = null;
    APP.overlay = [];
    APP.rawState = null;
    renderAll();
    closeDeckModal();
    toast(`已保存并应用卡组「${res.deck.name}」（${res.deck.archetype}）`);
  } catch (e) {
    toast("保存应用卡组失败：" + e.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "保存并应用为我方卡组";
  }
}

/* ---------------- 事件绑定 ---------------- */
function bindStaticEvents() {
  $("btn-capture").addEventListener("click", startCapture);
  const btnMumu = $("btn-mumu-capture");
  if (btnMumu) btnMumu.addEventListener("click", toggleMumuCapture);
  $("btn-pause").addEventListener("click", togglePause);
  $("btn-snap").addEventListener("click", () => captureFrame(true));
  $("file-upload").addEventListener("change", handleFileUpload);
  $("btn-capture-deck").addEventListener("click", openDeckModal);
  $("btn-newgame").addEventListener("click", newRound);
  $("btn-roi").addEventListener("click", () => { if (APP.roiMode) exitRoiMode(false); else enterRoiMode(); });
  $("btn-analyze").addEventListener("click", runAnalyze);
  $("sel-fps").addEventListener("change", () => { scheduleTimer(); updateCaptureUI(); });
  $("sel-model").addEventListener("change", onModelChange);
  $("sel-deck").addEventListener("change", onDeckOrOppChange);
  $("sel-opp").addEventListener("change", onDeckOrOppChange);
  $("chk-overlay").addEventListener("change", (e) => { APP.overlayEnabled = e.target.checked; });

  $("state-grid").addEventListener("click", onStateGridClick);
  $("fix-hand").addEventListener("click", onFixRowClick);
  $("fix-me-board").addEventListener("click", onFixRowClick);
  $("fix-opp-board").addEventListener("click", onFixRowClick);
  document.querySelectorAll("button[data-add]").forEach((b) => b.addEventListener("click", onAddFixClick));
  $("btn-add-emblem").addEventListener("click", addEmblem);
  $("fix-emblems").addEventListener("click", onFixEmblemsClick);

  // 场面卡牌属性编辑弹窗
  $("board-editor-save").addEventListener("click", saveBoardEditor);
  $("board-editor-cancel").addEventListener("click", closeBoardEditor);
  $("board-editor-close").addEventListener("click", closeBoardEditor);
  $("board-editor-modal").addEventListener("click", (ev) => {
    if (ev.target === $("board-editor-modal")) closeBoardEditor();
  });

  // ROI 控件
  $("btn-roi-save").addEventListener("click", saveRoi);
  $("btn-roi-reset").addEventListener("click", resetRoi);
  $("btn-roi-exit").addEventListener("click", () => exitRoiMode(false));
  if ($("roi-aspect-mode")) {
    $("roi-aspect-mode").addEventListener("change", (ev) => {
      if (!APP.editRoi) return;
      APP.editRoi.aspect_mode = ev.target.value || "auto";
      drawRoiEditorCanvas();
    });
  }
  $("roi-offset-rows").addEventListener("input", (ev) => {
    const inp = ev.target.closest("input[type=range]");
    if (!inp || !APP.editRoi) return;
    const g = inp.dataset.roiGroup, ax = inp.dataset.roiAxis;
    const v = Math.max(-0.1, Math.min(0.1, Number(inp.value) || 0));
    APP.editRoi.offsets[g] = APP.editRoi.offsets[g] || { dx: 0, dy: 0 };
    APP.editRoi.offsets[g][ax] = Number(v.toFixed(4));
    const out = inp.parentElement.querySelector(".roi-val");
    if (out) out.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
    drawRoiEditorCanvas();
  });

  // ROI 画布拖拽
  const canvas = $("preview-canvas");
  canvas.addEventListener("pointerdown", onRoiPointerDown);
  canvas.addEventListener("pointermove", onRoiPointerMove);
  canvas.addEventListener("pointerup", onRoiPointerUp);
  canvas.addEventListener("pointercancel", onRoiPointerUp);

  // 选卡弹窗
  $("picker-search").addEventListener("input", renderPicker);
  $("picker-scope").addEventListener("change", renderPicker);
  $("picker-close").addEventListener("click", closePicker);
  $("picker-modal").addEventListener("click", (ev) => {
    if (ev.target === $("picker-modal")) closePicker();
    else {
      const c = ev.target.closest(".pick-card");
      if (c) choosePickerCard(Number(c.dataset.pickCid));
    }
  });

  // 采集卡组弹窗
  $("deck-modal-close").addEventListener("click", closeDeckModal);
  $("deck-modal-cancel").addEventListener("click", closeDeckModal);
  $("deck-modal").addEventListener("click", (ev) => {
    if (ev.target === $("deck-modal")) closeDeckModal();
  });
  $("btn-deck-recapture").addEventListener("click", captureWindowForDeckScan);
  $("file-deck-upload").addEventListener("change", handleDeckFileUpload);
  $("deck-scan-class").addEventListener("change", (ev) => {
    if (APP.deckScan) APP.deckScan.class_id = Number(ev.target.value) || 6;
    renderDeckModal();
  });
  $("btn-deck-add-card").addEventListener("click", () => openPicker("add", "me", "deck", -1));
  $("deck-scan-grid").addEventListener("click", onDeckGridClick);
  $("btn-deck-apply").addEventListener("click", applyCapturedDeck);

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if ($("picker-modal").classList.contains("show")) { closePicker(); ev.preventDefault(); return; }
      if ($("deck-modal").classList.contains("show")) { closeDeckModal(); ev.preventDefault(); return; }
      if ($("board-editor-modal").classList.contains("show")) { closeBoardEditor(); ev.preventDefault(); return; }
      if (APP.roiMode) { exitRoiMode(false); ev.preventDefault(); }
    }
  });
  window.addEventListener("resize", () => { if (APP.roiMode) drawRoiEditorCanvas(); });
  window.addEventListener("beforeunload", () => { if (APP.stream) { try { APP.stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* 忽略 */ } } });
}

document.addEventListener("DOMContentLoaded", init);

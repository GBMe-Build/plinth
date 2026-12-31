/* Plinth — Frontend Controller (Zero-build vanilla ES2022) */

const state = {
  step: 1,
  health: null,
  projects: [],
  project: null,
  plan: null,
  readiness: null,
  selectedImageId: null,
  selectedCaptionId: null,
  modelFamily: "sdxl",
  trainingGoal: "person",
  vaeMode: "baked",
  // Interactive cropper canvas state
  cropImgEl: null,
  cropDrawRect: null, // {x, y, w, h} where image is drawn on canvas
  dragging: false,
  dragStart: null,
  // Polling timers
  captionPollTimer: null,
  trainPollTimer: null,
  mode: "generate",
  cropNavBusy: false,
  cropSaveChain: Promise.resolve(),
  pendingCropSpecs: new Map(),
  cropDrainRunning: false,
  applyingCrops: false,
  logAutoFollow: true,
  // Plinth Native / Generate Studio state
  activeEngine: "native",
  forgeOnline: false,
  genLoras: [],
  genExtraModules: [],
  genGallery: [],
  genGenerating: false,
  genAbortController: null,
  genStopSafetyTimer: null,
  genLastSeed: -1,
  genProgressTimer: null,
  compareProjects: [],
  compareRunning: false,
  genModelPreset: "sdxl",
  lightbox: null,
  // PNG Info state
  pngInfoData: null,
  // Active training reattach
  activeTraining: [],
  trainingIndicatorTimer: null,
  bootReattachDone: false,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, duration = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), duration);
}

function formatHttpErrorMessage(status, rawBody, fallback) {
  const code = Number(status) || 0;
  const text = typeof rawBody === "string" ? rawBody.trim() : "";
  const looksLikeHtml =
    /^<!doctype\s+html/i.test(text) ||
    /^<html[\s>]/i.test(text) ||
    /<(head|body|title|div|style|script)[\s>]/i.test(text);

  if (code === 524) {
    return "Server proxy timed out (HTTP 524). The backend may still be busy warming up or loading a model — check GPU status and retry.";
  }
  if (code === 502 || code === 503 || code === 504) {
    return "Server proxy error (HTTP " + code + "). The backend may be restarting or busy — check GPU status and retry.";
  }
  if (code >= 520 && code <= 526) {
    return "Proxy connection error (HTTP " + code + "). Check pod status and retry.";
  }
  if (looksLikeHtml) {
    const titleMatch = text.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const titleText = titleMatch
      ? titleMatch[1].replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim()
      : "";
    if (titleText && titleText.length <= 120) {
      return titleText + (code ? " (HTTP " + code + ")" : "");
    }
    return fallback || ("Server error" + (code ? " (HTTP " + code + ")" : ""));
  }
  if (text) {
    return text.length > 400 ? text.slice(0, 400) + "…" : text;
  }
  return fallback || ("Request failed" + (code ? " (HTTP " + code + ")" : ""));
}
if (typeof window !== "undefined") {
  window.formatHttpErrorMessage = formatHttpErrorMessage;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const contentType = res.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const data = isJson ? await res.json().catch(() => null) : await res.text();
  if (!res.ok) {
    let detail = (data && typeof data === "object" && data.detail) || (typeof data === "string" ? data : "");
    if (Array.isArray(detail)) {
      detail = detail
        .map((d) => (d && d.msg ? ((d.loc || []).slice(1).join(".") + ": " + d.msg).replace(/^: /, "") : String(d)))
        .join("; ");
    } else if (detail && typeof detail === "object") {
      detail = JSON.stringify(detail);
    }
    const httpErr = new Error(formatHttpErrorMessage(res.status, detail, "Request failed (HTTP " + res.status + ")"));
    httpErr.status = res.status;
    if (data && typeof data === "object" && typeof data.error_code === "string") {
      httpErr.errorCode = data.error_code;
    }
    throw httpErr;
  }
  return data;
}

/* ------------------------------------------------------------------------
   Upload progress (XMLHttpRequest so xhr.upload.onprogress is available).
   Shows "Uploading N files… 64%" while bytes go up, then a processing label
   until the server responds, and hides cleanly on success or error.
   ------------------------------------------------------------------------ */
function setUploadProgress(prefix, visible, text, pct) {
  const wrap = $(prefix + "Wrap");
  if (!wrap) return;
  wrap.classList.toggle("hidden", !visible);
  if (text != null && $(prefix + "Text")) $(prefix + "Text").textContent = text;
  if (pct != null) {
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    if ($(prefix + "Pct")) $(prefix + "Pct").textContent = clamped + "%";
    if ($(prefix + "Bar")) $(prefix + "Bar").style.width = clamped + "%";
  }
}

function uploadWithProgress(url, formData, prefix, uploadLabel, processingLabel) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    setUploadProgress(prefix, true, uploadLabel + " 0%", 0);
    xhr.upload.onprogress = (e) => {
      if (!e.lengthComputable) return;
      const pct = e.total ? (e.loaded / e.total) * 100 : 0;
      setUploadProgress(prefix, true, uploadLabel + " " + Math.round(pct) + "%", pct);
    };
    xhr.upload.onload = () => {
      setUploadProgress(prefix, true, processingLabel || "Processing…", 100);
      if ($(prefix + "Wrap")) $(prefix + "Wrap").classList.add("processing");
    };
    xhr.onload = () => {
      setUploadProgress(prefix, false);
      if ($(prefix + "Wrap")) $(prefix + "Wrap").classList.remove("processing");
      let data = null;
      try {
        data = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        data = null;
      }
      if (xhr.status < 200 || xhr.status >= 300) {
        let detail = data && data.detail ? data.detail : (xhr.responseText || "");
        if (typeof detail !== "string") detail = JSON.stringify(detail);
        reject(new Error(formatHttpErrorMessage(xhr.status, detail, "Request failed (HTTP " + xhr.status + ")")));
        return;
      }
      resolve(data);
    };
    xhr.onerror = () => {
      setUploadProgress(prefix, false);
      if ($(prefix + "Wrap")) $(prefix + "Wrap").classList.remove("processing");
      reject(new Error("Network error during upload"));
    };
    xhr.onabort = () => {
      setUploadProgress(prefix, false);
      reject(new Error("Upload cancelled"));
    };
    xhr.send(formData);
  });
}

function snapTo64(val) {
  const clamped = Math.max(256, Math.min(2048, Math.round(Number(val) || 832)));
  return Math.max(256, Math.min(2048, Math.round(clamped / 64) * 64));
}

function snapGenDim(val, fallback) {
  // Forge only requires multiples of 8; never snap Generate sizes to 64 (keeps 800×1200 etc.).
  const n = Number(val);
  const base = Number.isFinite(n) && n > 0 ? n : fallback;
  return Math.max(64, Math.min(2048, Math.round(base / 8) * 8));
}

function numberOr(val, fallback) {
  if (val === null || val === undefined || String(val).trim() === "") return fallback;
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function computeForgeUrl() {
  const { protocol, hostname } = window.location;
  if (hostname.includes("-8080.")) {
    return protocol + "//" + hostname.replace("-8080.", "-7860.") + "/";
  }
  return "http://" + (hostname || "localhost") + ":7860/";
}

function setWorkspaceMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".nav-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  document.querySelectorAll(".mode-view").forEach((view) => {
    view.classList.toggle("active", view.id === "view-" + mode);
  });
  const subbar = $("trainerSubbar");
  if (subbar) subbar.classList.toggle("hidden", mode !== "trainer");
  if (mode === "generate") {
    refreshForgeState();
  }
  if (window.PlinthNative && typeof window.PlinthNative.onWorkspaceModeChange === "function") {
    window.PlinthNative.onWorkspaceModeChange(mode);
  }
  if (mode === "trainer") {
    reattachTrainingOnTrainerOpen();
  }
  if (mode === "merge" && typeof window.onMergeTabOpen === "function") {
    window.onMergeTabOpen();
  }
  if (mode === "models" && typeof window.onModelsTabOpen === "function") {
    window.onModelsTabOpen();
  }
  if (mode === "experimental" && typeof window.onExperimentalTabOpen === "function") {
    window.onExperimentalTabOpen();
  }
  rememberUiLocation();
}

function goToStep(stepNum) {
  state.step = stepNum;
  document.querySelectorAll(".step-panel").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".step-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.step) === stepNum);
  });
  const panel = $("step-" + stepNum);
  if (panel) panel.classList.add("active");
  rememberUiLocation();

  if (stepNum === 2) {
    renderGuideAndReadiness();
    renderPhotoGallery();
    renderCropper();
  } else if (stepNum === 3) {
    renderCaptionGallery();
    renderCaptionInspector();
  } else if (stepNum === 4) {
    refreshTrainingView();
  }
}

/* ========================================================================
   BOOT & HEALTH
   ======================================================================== */

async function init() {
  const forgeUrl = computeForgeUrl();
  if ($("openForgeBtn")) $("openForgeBtn").href = forgeUrl;
  if ($("topbarForgeBtn")) $("topbarForgeBtn").href = forgeUrl;
  wireEvents();
  setWorkspaceMode("generate");

  try {
    const health = await api("/api/health");
    state.health = health;
    const gpu = health.gpu || {};
    $("gpuLabel").textContent = gpu.label || "CPU / Dev Mode";
    if (gpu.available) {
      $("gpuDot").classList.add("online");
    }
    updateCivitaiBadge(Boolean(health.has_civitai_key));
  } catch (err) {
    $("gpuLabel").textContent = "Backend Offline";
  }

  await refreshLocalModels();
  await refreshProjectsList();
  await restoreUiAfterReload();
}

function updateCivitaiBadge(hasKey) {
  const modelsBadge = $("modelsApiKeyStatus");
  if (modelsBadge) {
    if (hasKey) {
      modelsBadge.textContent = "Active in RAM";
      modelsBadge.className = "badge emerald";
    } else {
      modelsBadge.textContent = "Public Mode";
      modelsBadge.className = "badge slate";
    }
  }
}
window.updateCivitaiBadge = updateCivitaiBadge;

async function refreshLocalModels() {
  try {
    const data = await api("/api/models");
    const ckptSel = $("localCheckpointSelect");
    ckptSel.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = data.checkpoints.length
      ? "Select checkpoint…"
      : "No local checkpoints";
    ckptSel.appendChild(defOpt);
    data.checkpoints.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.path;
      opt.textContent = m.filename + " (" + m.size_mb + " MB)";
      ckptSel.appendChild(opt);
    });

    const vaeSel = $("localVaeSelect");
    vaeSel.innerHTML = "";
    const vDef = document.createElement("option");
    vDef.value = "";
    vDef.textContent = data.vaes.length ? "— Select a local VAE —" : "— No local VAEs yet —";
    vaeSel.appendChild(vDef);
    data.vaes.forEach((v) => {
      const opt = document.createElement("option");
      opt.value = v.path;
      opt.textContent = v.filename + " (" + v.size_mb + " MB)";
      vaeSel.appendChild(opt);
    });
  } catch (err) {
    console.warn("Could not list local models:", err);
  }
}

async function refreshProjectsList() {
  try {
    const data = await api("/api/projects");
    state.projects = data.projects || [];
    const sel = $("projectSwitcher");
    sel.innerHTML = '<option value="">+ New Project</option>';
    state.projects.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.slug;
      opt.textContent = p.name;
      sel.appendChild(opt);
    });
    if (state.project) {
      sel.value = state.project.slug;
    }
  } catch (err) {
    console.warn(err);
  }
}

async function loadProject(slug) {
  if (!slug) {
    state.project = null;
    state.selectedImageId = null;
    state.selectedCaptionId = null;
    clearTimeout(state.trainPollTimer);
    rememberUiLocation();
    return;
  }
  const data = await api("/api/projects/" + encodeURIComponent(slug));
  state.project = data.project;
  state.plan = data.plan;
  state.readiness = data.readiness;

  // Populate Step 1 fields
  $("projectName").value = state.project.name || "";
  $("triggerWord").value = state.project.trigger_word || "ohwx woman";
  $("focusNote").value = state.project.focus_note || "";
  $("baseModelPath").value = state.project.base_model_path || "";
  $("targetWidth").value = state.project.target_width || 832;
  $("targetHeight").value = state.project.target_height || 1152;
  setModelFamily(state.project.model_family || "sdxl");
  setTrainingGoal(state.project.training_goal || "person");
  setVaeMode(state.project.vae_mode || "baked");
  if (state.project.vae_path) $("customVaePath").value = state.project.vae_path;
  $("ponyScoreTagsToggle").checked = Boolean(state.project.use_pony_score_tags);
  if ($("tagsOnlyCaptionsToggle")) $("tagsOnlyCaptionsToggle").checked = Boolean(state.project.tags_only_captions);
  if ($("keepFullResToggle")) $("keepFullResToggle").checked = Boolean(state.project.keep_full_resolution);

  if (state.project.images && state.project.images.length > 0) {
    state.selectedImageId = state.project.images[0].id;
    const firstCropped = state.project.images.find((i) => i.cropped);
    state.selectedCaptionId = firstCropped ? firstCropped.id : null;
  } else {
    state.selectedImageId = null;
    state.selectedCaptionId = null;
  }

  setTrainingEngineUi("native");
  $("downloadDatasetZipBtn").href = "/api/projects/" + encodeURIComponent(slug) + "/dataset.zip";
  renderGuideAndReadiness();
  renderPhotoGallery();
  renderCropper();
  renderCaptionGallery();
  renderCaptionInspector();
  updateTrainerSetupSummary();
  rememberUiLocation();
}

/* ========================================================================
   ACTIVE TRAINING REATTACH (tab switches + page reload)
   ======================================================================== */

const UI_LOCATION_KEY = "plinthUiLocation";

function readUiLocation() {
  try {
    return JSON.parse(localStorage.getItem(UI_LOCATION_KEY) || "{}") || {};
  } catch {
    return {};
  }
}

function rememberUiLocation() {
  if (!state.bootReattachDone) return; // don't overwrite saved location during boot
  try {
    localStorage.setItem(
      UI_LOCATION_KEY,
      JSON.stringify({
        mode: state.mode,
        step: state.step,
        project: state.project ? state.project.slug : "",
      })
    );
  } catch {
    // ignore storage errors
  }
}

function syncTrainerRestartButton() {
  const btn = $("trainerRestartBtn");
  if (!btn) return;
  const busy = Array.isArray(state.activeTraining) && state.activeTraining.length > 0;
  btn.disabled = busy;
  btn.title = busy
    ? "Stop training before restarting."
    : "Start over with a fresh setup. Saved projects are kept.";
}

function setTrainingIndicator(active) {
  state.activeTraining = Array.isArray(active) ? active : [];
  syncTrainerRestartButton();
  const pill = $("trainingIndicatorPill");
  if (!pill) return;
  const first = state.activeTraining[0];
  pill.classList.toggle("hidden", !first);
  if (first) {
    pill.dataset.slug = first.slug;
    const label = $("trainingIndicatorLabel");
    if (label) label.textContent = first.status === "stopping" ? "Stopping…" : "Training…";
    pill.title = (first.name || first.slug) + " is training — click to open LoRA Trainer";
  }
}

async function refreshTrainingIndicator() {
  try {
    const res = await api("/api/training/active");
    setTrainingIndicator(res.active || []);
  } catch {
    // backend briefly unavailable — keep the last known indicator state
  }
  return state.activeTraining;
}

function startTrainingIndicatorWatch() {
  clearTimeout(state.trainingIndicatorTimer);
  const tick = async () => {
    await refreshTrainingIndicator();
    state.trainingIndicatorTimer = setTimeout(tick, 5000);
  };
  state.trainingIndicatorTimer = setTimeout(tick, 5000);
}

async function openTrainingProject(slug, step) {
  if (!state.project || state.project.slug !== slug) {
    await loadProject(slug);
    await refreshProjectsList();
    if ($("projectSwitcher")) $("projectSwitcher").value = slug;
  }
  goToStep(step);
}

async function reattachTrainingOnTrainerOpen() {
  const active = await refreshTrainingIndicator();
  const running = active[0];
  if (running && (!state.project || !active.some((a) => a.slug === state.project.slug))) {
    // No project open (e.g. after reload) or a different project is open: attach to the running run.
    try {
      await openTrainingProject(running.slug, 4);
      return;
    } catch (err) {
      console.warn("Could not reattach to running training:", err);
    }
  }
  if (state.project && state.step === 4) {
    await pollTrainingStatus(true);
  } else if (running && state.project && running.slug === state.project.slug) {
    goToStep(4);
  }
}

async function restoreUiAfterReload() {
  const saved = readUiLocation();
  const active = await refreshTrainingIndicator();
  const running = active[0];
  try {
    if (saved.project && state.projects.some((p) => p.slug === saved.project)) {
      await loadProject(saved.project);
      if ($("projectSwitcher")) $("projectSwitcher").value = saved.project;
    }
    if (running && (!state.project || (saved.mode === "trainer" && !active.some((a) => a.slug === state.project.slug)))) {
      await openTrainingProject(running.slug, 4);
    } else if (saved.project && state.project && saved.step) {
      goToStep(Number(saved.step) || 1);
    }
    if (running && state.project && running.slug === state.project.slug && saved.mode === "trainer") {
      goToStep(4);
    }
    if (saved.mode && ["generate", "trainer", "merge", "models", "png-info"].includes(saved.mode)) {
      setWorkspaceMode(saved.mode);
    }
  } catch (err) {
    console.warn("Could not restore previous view:", err);
  }
  state.bootReattachDone = true;
  rememberUiLocation();
  startTrainingIndicatorWatch();
}

/* ========================================================================
   STEP 1: SETUP & MODEL DOWNLOADS
   ======================================================================== */

const FAMILY_LABELS = {
  sdxl: "Standard SDXL",
  pony: "Pony",
  illustrious: "Illustrious",
  sd15: "SD 1.5",
  flux_dit: "Flux (Unsupported)",
  sd3: "SD 3 (Unsupported)",
  unknown: "Unknown",
};

const FAMILY_PROMPT_PLACEHOLDERS = {
  sdxl: {
    pos: "Natural-language prompt (e.g. a candid portrait in soft natural window light)… Ctrl/Cmd+Enter to generate.",
    neg: "blurry, low quality, deformed, bad anatomy, artifacts, watermark…",
  },
  pony: {
    pos: "score_9, score_8_up, score_7_up, photo, realistic, … Ctrl/Cmd+Enter to generate.",
    neg: "cartoon, anime, 3d render, plastic skin, blurry, deformed, bad anatomy, watermark…",
  },
  illustrious: {
    pos: "masterpiece, best quality, newest, 1girl, … Ctrl/Cmd+Enter to generate.",
    neg: "lowres, bad anatomy, bad hands, worst quality, low quality, blurry, watermark, signature…",
  },
};

function detectClientModelFamily(ckptNameOrObj) {
  if (ckptNameOrObj && typeof ckptNameOrObj === "object" && ckptNameOrObj.model_family) {
    return String(ckptNameOrObj.model_family).toLowerCase();
  }
  const low = String(ckptNameOrObj || "").toLowerCase();
  if (!low) return "sdxl";
  if (/(?:^|[^a-z0-9])flux(?:[^a-z0-9]|$)/.test(low)) return "flux_dit";
  if (/(?:^|[^a-z0-9])sd3(?:.5)?(?:[^a-z0-9]|$)/.test(low)) return "sd3";
  if (/(pony|pdxl|realtastic|autismmix|cyberrealistic_pony)/.test(low)) return "pony";
  if (/(illustrious|noobai|noob[-_]ai|ilxl|[-_]il[-_])/.test(low)) return "illustrious";
  if (/(sd15|sd[-_ ]?1.5|v1[-_]5)/.test(low)) return "sd15";
  return "sdxl";
}

function getSelectedGenFamily() {
  const modelSel = $("genModelSelect");
  const val = modelSel ? modelSel.value : "";
  const map = state.genCheckpointFamilies || {};
  if (val && map[val]) return map[val];
  return detectClientModelFamily(val);
}

function updateGenFamilyBadge() {
  const fam = getSelectedGenFamily();
  const badge = $("genFamilyBadge");
  if (badge) {
    const label = FAMILY_LABELS[fam] || "SDXL";
    badge.textContent = label;
    badge.classList.remove("slate", "cobalt", "emerald", "amber");
    badge.classList.add(fam === "pony" ? "cobalt" : fam === "illustrious" ? "emerald" : "slate");
    badge.title = "Detected family: " + label + " (Auto CLIP skip: " + ((fam === "pony" || fam === "illustrious") ? "2" : "1") + ")";
  }
  const ph = FAMILY_PROMPT_PLACEHOLDERS[fam] || FAMILY_PROMPT_PLACEHOLDERS.sdxl;
  const posEl = $("genPrompt");
  const negEl = $("genNegPrompt");
  if (posEl) posEl.placeholder = ph.pos;
  if (negEl) negEl.placeholder = ph.neg;
}

function updateStep1FamilyDetected(ckptPathOrName) {
  const fam = detectClientModelFamily(ckptPathOrName);
  const el = $("modelFamilyDetected");
  if (el) {
    if (ckptPathOrName) {
      el.textContent = "Detected: " + (FAMILY_LABELS[fam] || "Standard SDXL");
      el.classList.remove("hidden");
    } else {
      el.classList.add("hidden");
    }
  }
  if (state.modelFamily === "auto" && $("ponyScoreToggleWrap")) {
    $("ponyScoreToggleWrap").classList.toggle("hidden", fam !== "pony");
  }
  updateTrainerSetupSummary();
}

function resolvedStep1ModelFamily() {
  if (state.modelFamily && state.modelFamily !== "auto") return state.modelFamily;
  const ckpt = ($("baseModelPath") && $("baseModelPath").value) || ($("localCheckpointSelect") && $("localCheckpointSelect").value) || "";
  const det = detectClientModelFamily(ckpt);
  return (det === "pony" || det === "illustrious" || det === "sdxl") ? det : "sdxl";
}

function setModelFamily(val) {
  const normalized = (val === "auto" || val === "pony" || val === "illustrious" || val === "sdxl") ? val : "sdxl";
  state.modelFamily = normalized;
  document.querySelectorAll("#modelFamilyGroup .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.value === normalized);
  });
  const hints = {
    auto: "Auto detects the family from your selected checkpoint (defaults to Standard SDXL).",
    pony: "Pony uses rating tags & photo/realistic prefix (score tags off by default).",
    sdxl: "Standard SDXL uses clean natural language + descriptive tags without Pony rating/score tags.",
    illustrious: "Illustrious uses clean Danbooru tags without Pony score/rating tags.",
  };
  if ($("modelFamilyHint")) $("modelFamilyHint").textContent = hints[normalized] || "";
  const effFam = resolvedStep1ModelFamily();
  if ($("ponyScoreToggleWrap")) $("ponyScoreToggleWrap").classList.toggle("hidden", effFam !== "pony");
  updateTrainerSetupSummary();
}

const GOAL_HINTS = {
  person: "Person / Character (20–40 photos): Strips hair, eye & skin tags so your trigger learns the person's identity across any outfit or scene.",
  detail: "Detail / Feature (30–60 photos): Skin pores, eyes, or anatomy. Uses gentler LR + LoCon conv layers so the texture generalizes to anyone.",
  style: "Style / Lighting (40–80+ photos): Strips lighting, lens & mood words so your trigger absorbs the visual aesthetic cleanly.",
  pose: "Pose / Concept (20–40 photos): Strips posture & angle terms so your trigger captures the pose across different people.",
};

function setTrainingGoal(val) {
  state.trainingGoal = val;
  document.querySelectorAll("#goalGrid .goal-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.goal === val);
  });
  const hint = $("goalSelectedHint");
  if (hint) hint.textContent = GOAL_HINTS[val] || GOAL_HINTS.person;
  updateTrainerSetupSummary();
}

const GOAL_SUMMARY_LABELS = {
  person: "Person / Character",
  detail: "Detail / Feature",
  style: "Style / Lighting",
  pose: "Pose / Concept",
};

const VAE_SUMMARY_LABELS = {
  baked: "Baked-in VAE",
  sdxl_fp16_fix: "SDXL FP16-Fix",
  custom: "Custom Path",
};

function updateTrainerSetupSummary() {
  if (!$("trainerSetupSummaryCard")) return;
  const name = ($("projectName") && $("projectName").value.trim()) || "—";
  const trigger = ($("triggerWord") && $("triggerWord").value.trim()) || "—";
  const goal = GOAL_SUMMARY_LABELS[state.trainingGoal] || state.trainingGoal || "Person / Character";
  const effFam = resolvedStep1ModelFamily();
  const famLabel = FAMILY_LABELS[effFam] || "Standard SDXL";

  const ckptRaw = ($("baseModelPath") && $("baseModelPath").value.trim()) || ($("localCheckpointSelect") && $("localCheckpointSelect").value) || "";
  const ckptShort = ckptRaw ? ckptRaw.split(/[\\/]/).pop() : "Not selected";

  let vaeText = VAE_SUMMARY_LABELS[state.vaeMode] || "Baked-in VAE";
  if (state.vaeMode === "custom") {
    const vp = ($("customVaePath") && $("customVaePath").value.trim()) || "";
    vaeText = vp ? vp.split(/[\\/]/).pop() : "Custom Path (not set)";
  }

  const w = ($("targetWidth") && $("targetWidth").value) || 832;
  const h = ($("targetHeight") && $("targetHeight").value) || 1152;

  if ($("trainerSumName")) $("trainerSumName").textContent = name;
  if ($("trainerSumTrigger")) $("trainerSumTrigger").textContent = trigger;
  if ($("trainerSumGoal")) $("trainerSumGoal").textContent = goal;
  if ($("trainerSumCheckpoint")) {
    $("trainerSumCheckpoint").textContent = ckptShort;
    $("trainerSumCheckpoint").title = ckptRaw || "";
  }
  if ($("trainerSumVae")) $("trainerSumVae").textContent = vaeText;
  if ($("trainerSumResolution")) $("trainerSumResolution").textContent = w + " × " + h;

  const badge = $("trainerSumFamilyBadge");
  if (badge) {
    badge.textContent = famLabel;
    badge.classList.remove("slate", "cobalt", "emerald", "amber");
    badge.classList.add(effFam === "pony" ? "cobalt" : effFam === "illustrious" ? "emerald" : "slate");
  }

  const dsEl = $("trainerSumDataset");
  if (dsEl) {
    if (state.project && Array.isArray(state.project.images)) {
      const imgs = state.project.images;
      const cropped = imgs.filter((i) => i.cropped).length;
      const captioned = imgs.filter((i) => i.caption_raw && String(i.caption_raw).trim()).length;
      dsEl.textContent = imgs.length + " photos (" + cropped + " cropped) · " + captioned + " captioned";
    } else {
      dsEl.textContent = "Not saved yet";
    }
  }
}

function setVaeMode(val) {
  state.vaeMode = val;
  document.querySelectorAll("#vaeModeGroup .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.value === val);
  });
  $("vaeFixPanel").classList.toggle("hidden", val !== "sdxl_fp16_fix");
  $("vaeCustomPanel").classList.toggle("hidden", val !== "custom");
  updateTrainerSetupSummary();
}

async function computeUniqueRestartProjectName() {
  let projects = Array.isArray(state.projects) ? state.projects : [];
  try {
    const res = await api("/api/projects");
    if (res && Array.isArray(res.projects)) {
      state.projects = res.projects;
      projects = res.projects;
    }
  } catch {
    // fallback to cached state.projects; never write on Restart
  }
  const taken = new Set();
  for (const p of projects) {
    if (p && p.name) taken.add(String(p.name).trim().toLowerCase());
    if (p && p.slug) taken.add(String(p.slug).trim().toLowerCase());
  }
  let n = 1;
  while (taken.has("my_sdxl_lora_" + n)) n++;
  return "my_sdxl_lora_" + n;
}

function openTrainerRestartModal() {
  if (Array.isArray(state.activeTraining) && state.activeTraining.length > 0) {
    showToast("Stop training before restarting.");
    return;
  }
  const modal = $("trainerRestartModal");
  if (modal) modal.classList.remove("hidden");
}

function closeTrainerRestartModal() {
  const modal = $("trainerRestartModal");
  if (modal) modal.classList.add("hidden");
}

async function restartTrainerScreen() {
  closeTrainerRestartModal();
  if (Array.isArray(state.activeTraining) && state.activeTraining.length > 0) {
    showToast("Stop training before restarting.");
    return;
  }

  const nextName = await computeUniqueRestartProjectName();

  clearTimeout(state.trainPollTimer);
  clearTimeout(state.captionPollTimer);
  state.project = null;
  state.plan = null;
  state.readiness = null;
  state.selectedImageId = null;
  state.selectedCaptionId = null;
  state.cropImgEl = null;
  state.cropDrawRect = null;
  state.pendingCropSpecs.clear();

  if ($("projectSwitcher")) $("projectSwitcher").value = "";
  if ($("projectName")) $("projectName").value = nextName;
  if ($("triggerWord")) $("triggerWord").value = "ohwx woman";
  if ($("focusNote")) $("focusNote").value = "";
  if ($("localCheckpointSelect")) $("localCheckpointSelect").value = "";
  if ($("baseModelPath")) $("baseModelPath").value = "";
  if ($("civitaiVersionId")) $("civitaiVersionId").value = "";
  if ($("civitaiFilename")) $("civitaiFilename").value = "";
  if ($("localVaeSelect")) $("localVaeSelect").value = "";
  if ($("customVaePath")) $("customVaePath").value = "";
  if ($("targetWidth")) $("targetWidth").value = "832";
  if ($("targetHeight")) $("targetHeight").value = "1152";
  if ($("keepFullResToggle")) $("keepFullResToggle").checked = false;
  if ($("stripGoalTagsToggle")) $("stripGoalTagsToggle").checked = true;
  if ($("tagsOnlyCaptionsToggle")) $("tagsOnlyCaptionsToggle").checked = false;
  if ($("ponyScoreTagsToggle")) $("ponyScoreTagsToggle").checked = false;
  if ($("bulkValueInput")) $("bulkValueInput").value = "";
  if ($("bulkReplaceInput")) $("bulkReplaceInput").value = "";

  setModelFamily("sdxl");
  setTrainingGoal("person");
  setVaeMode("baked");
  updateStep1FamilyDetected("");

  // Reset Step 2 & Step 3 views
  renderGuideAndReadiness();
  renderPhotoGallery();
  renderCropper();
  renderCaptionGallery();
  renderCaptionInspector();
  if ($("captionStatusText")) $("captionStatusText").textContent = "Ready to caption cropped images";
  if ($("cropErrorBanner")) $("cropErrorBanner").classList.add("hidden");

  // Reset Step 4 plan, prompts, progress, epochs, previews & log
  if ($("planSummaryText")) $("planSummaryText").textContent = "Configure project and upload photos to calculate training math.";
  if ($("planStatPills")) $("planStatPills").innerHTML = "";
  if ($("gpuProfileNote")) $("gpuProfileNote").textContent = "";
  if ($("advancedDrawer")) $("advancedDrawer").classList.add("hidden");
  if ($("toggleAdvancedBtn")) $("toggleAdvancedBtn").setAttribute("aria-expanded", "false");
  for (const id of ["advRepeats", "advEpochs", "advBatchSize", "advUnetLr", "advTeLr", "advDim", "advAlpha", "advKeepTokens"]) {
    if ($(id)) $(id).value = "";
  }
  if ($("advTrainingRoutine")) $("advTrainingRoutine").value = "auto";
  if ($("advOptimizer")) $("advOptimizer").value = "";
  if ($("advLrScheduler")) $("advLrScheduler").value = "cosine";
  if ($("advLossType")) $("advLossType").value = "mse";
  if ($("advGradCkpt")) $("advGradCkpt").value = "auto";
  if ($("advNoiseOffset")) $("advNoiseOffset").value = "0";
  if ($("advTagDropout")) $("advTagDropout").value = "0";
  if ($("advLocon")) $("advLocon").checked = false;
  if ($("advBucket")) $("advBucket").checked = false;
  if ($("advShuffleTags")) $("advShuffleTags").checked = false;
  updateTrainingRoutineHint();

  if ($("samplePromptCards")) $("samplePromptCards").innerHTML = "";
  if ($("samplePromptCount")) $("samplePromptCount").textContent = "";
  if ($("samplePromptsDetails")) $("samplePromptsDetails").open = false;

  if ($("trainStatusBadge")) {
    $("trainStatusBadge").textContent = "Idle";
    $("trainStatusBadge").className = "badge slate";
  }
  if ($("trainStageBadge")) {
    $("trainStageBadge").textContent = "";
    $("trainStageBadge").classList.add("hidden");
  }
  if ($("trainMetricsText")) $("trainMetricsText").textContent = "Step 0 / 0 · Epoch 0 / 0";
  if ($("trainProgressBar")) $("trainProgressBar").style.width = "0%";
  if ($("trainSparklineWrap")) $("trainSparklineWrap").classList.add("hidden");
  if ($("trainLossSparkline")) $("trainLossSparkline").innerHTML = "";
  if ($("trainErrorAlert")) $("trainErrorAlert").classList.add("hidden");
  if ($("startTrainingBtn")) {
    $("startTrainingBtn").classList.remove("hidden");
    $("startTrainingBtn").disabled = false;
  }
  if ($("stopTrainingBtn")) $("stopTrainingBtn").classList.add("hidden");
  if ($("trainFromRatingsStep4Btn")) $("trainFromRatingsStep4Btn").classList.add("hidden");
  if ($("openEvalLabFromEpochsBtn")) $("openEvalLabFromEpochsBtn").classList.add("hidden");
  if ($("epochsList")) {
    $("epochsList").innerHTML = '<div class="empty-state">Finished epoch .safetensors files will appear here as soon as Epoch 1 completes.</div>';
  }
  if ($("samplesGrid")) {
    $("samplesGrid").innerHTML = '<div class="empty-state">Preview renders appear automatically after each epoch.</div>';
  }
  if ($("rawLogOutput")) $("rawLogOutput").textContent = "No training output yet.";
  if ($("logDrawer")) $("logDrawer").open = false;
  if ($("downloadDatasetZipBtn")) $("downloadDatasetZipBtn").href = "#";

  goToStep(1);
  try {
    localStorage.setItem(UI_LOCATION_KEY, JSON.stringify({ mode: "trainer", step: 1, project: "" }));
  } catch {
    // ignore storage errors
  }
  updateTrainerSetupSummary();
  showToast("LoRA Trainer reset to a fresh setup.");
}

async function saveSetup(advance = true) {
  const name = $("projectName").value.trim();
  const trigger = $("triggerWord").value.trim();
  if (!name) return showToast("Please enter a project name.");
  if (!trigger) return showToast("Please enter a trigger word.");

  const vaePath = state.vaeMode === "custom" ? $("customVaePath").value.trim() : "";

  const payload = {
    name,
    trigger_word: trigger,
    model_family: resolvedStep1ModelFamily(),
    training_goal: state.trainingGoal,
    focus_note: $("focusNote").value.trim(),
    base_model_path: $("baseModelPath").value.trim(),
    vae_mode: state.vaeMode,
    vae_path: vaePath,
    target_width: snapTo64($("targetWidth").value),
    target_height: snapTo64($("targetHeight").value),
    use_pony_score_tags: $("ponyScoreTagsToggle").checked,
  };

  try {
    const res = await api("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.project = res.project;
    state.plan = res.plan;
    $("downloadDatasetZipBtn").href = "/api/projects/" + encodeURIComponent(state.project.slug) + "/dataset.zip";
    await refreshProjectsList();
    updateTrainerSetupSummary();
    showToast("Project setup saved!");
    if (advance) goToStep(2);
  } catch (err) {
    showToast("Error: " + err.message);
  }
}

async function pollDownload(jobId, wrapId, textId, pctId, barId, onDone) {
  $(wrapId).classList.remove("hidden");
  const tick = async () => {
    try {
      const job = await api("/api/downloads/" + encodeURIComponent(jobId));
      const pct = Number(job.percent || 0);
      $(barId).style.width = pct + "%";
      $(pctId).textContent = pct.toFixed(1) + "%";
      const mb = (job.downloaded_bytes / (1024 * 1024)).toFixed(0);
      const totMb = job.total_bytes ? " / " + (job.total_bytes / (1024 * 1024)).toFixed(0) + " MB" : " MB";
      $(textId).textContent = job.filename + " (" + mb + totMb + ")";

      if (job.status === "completed") {
        showToast("Downloaded " + job.filename);
        await refreshLocalModels();
        if (onDone) onDone(job);
        return;
      }
      if (job.status === "error") {
        showToast("Download failed: " + job.error);
        $(textId).textContent = "Error: " + job.error;
        return;
      }
      setTimeout(tick, 900);
    } catch (err) {
      showToast("Download status error: " + err.message);
    }
  };
  tick();
}

/* ========================================================================
   STEP 2: UPLOAD, DATASET GUIDE & INTERACTIVE CROPPER
   ======================================================================== */

function renderGuideAndReadiness() {
  const goal = (state.project && state.project.training_goal) || state.trainingGoal || "person";
  const guides = (state.health && state.health.defaults && state.health.defaults.dataset_guides) || {};
  const guide = guides[goal] || {
    label: "Person / Character",
    sweet_spot_min: 20,
    sweet_spot_max: 40,
    fewer_note: "Fewer photos may overfit specific backgrounds or angles.",
    more_note: "More sharp, varied photos improve flexibility.",
  };

  const count = (state.project && state.project.images && state.project.images.length) || 0;
  $("guideGoalBadge").textContent = guide.label;
  $("guideFewerNote").textContent = guide.fewer_note;
  $("guideMoreNote").textContent = guide.more_note;
  $("photoCountStat").textContent = count + " photo" + (count === 1 ? "" : "s");

  if (state.readiness) {
    $("readinessHeadline").textContent = state.readiness.headline;
    $("readinessAdjustment").textContent = state.readiness.adjustment_note;
    $("readinessMeterBar").style.width = state.readiness.meter_percent + "%";
  } else {
    $("readinessHeadline").textContent =
      "Upload " + guide.sweet_spot_min + "–" + guide.sweet_spot_max + " photos for the " + guide.label + " sweet spot";
    $("readinessMeterBar").style.width = "0%";
  }
}

function renderPhotoGallery() {
  const grid = $("photoGallery");
  const images = (state.project && state.project.images) || [];
  $("galleryCount").textContent = String(images.length);

  if (!images.length) {
    grid.innerHTML = '<div class="empty-state">No photos uploaded yet. Drop images above or import a saved Dataset ZIP.</div>';
    return;
  }

  grid.innerHTML = "";
  images.forEach((img) => {
    const tile = document.createElement("div");
    tile.className = "photo-tile" + (img.id === state.selectedImageId ? " selected" : "");
    tile.onclick = () => selectCropperImage(img.id);

    const warnCount = (img.warnings || []).length + (img.upscale_warning ? 1 : 0);
    const orient = img.target_width > img.target_height ? "Land" : img.target_height > img.target_width ? "Port" : "Sq";

    tile.innerHTML =
      '<div class="tile-badges">' +
      (img.cropped ? '<span class="badge emerald">Cropped</span>' : "") +
      (warnCount > 0 ? '<span class="badge amber">!</span>' : "") +
      "</div>" +
      '<button type="button" class="tile-del" title="Remove photo">×</button>' +
      '<img src="/api/projects/' + encodeURIComponent(state.project.slug) + "/images/" + encodeURIComponent(img.id) + '/raw" alt="" loading="lazy" />' +
      '<div class="photo-tile-foot">' +
      "<span>" + img.target_width + "×" + img.target_height + "</span>" +
      '<span class="muted">' + orient + "</span>" +
      "</div>";

    tile.querySelector(".tile-del").onclick = async (e) => {
      e.stopPropagation();
      try {
        const res = await api(
          "/api/projects/" + encodeURIComponent(state.project.slug) + "/images/" + encodeURIComponent(img.id),
          { method: "DELETE" }
        );
        state.project.images = res.images;
        state.readiness = res.readiness;
        if (state.selectedImageId === img.id) {
          state.selectedImageId = res.images[0] ? res.images[0].id : null;
        }
        renderGuideAndReadiness();
        renderPhotoGallery();
        renderCropper();
      } catch (err) {
        showToast("Delete failed: " + err.message);
      }
    };
    grid.appendChild(tile);
  });
}

function getSelectedImage() {
  if (!state.project || !state.project.images) return null;
  return state.project.images.find((i) => i.id === state.selectedImageId) || null;
}

function computeAutoCenterCropJS(origW, origH, targetW, targetH) {
  const srcRatio = origW / origH;
  const tgtRatio = targetW / targetH;
  let w = 1, h = 1, x = 0, y = 0;
  if (srcRatio > tgtRatio) {
    w = tgtRatio / srcRatio;
    x = (1 - w) / 2;
  } else {
    h = srcRatio / tgtRatio;
    y = (1 - h) / 2;
  }
  return { x, y, w, h };
}

function updateUpscaleUI(img) {
  const cropPxW = Math.round(img.width * img.crop.w);
  const cropPxH = Math.round(img.height * img.crop.h);
  const upscales = cropPxW < img.target_width || cropPxH < img.target_height;
  img.upscale_warning = upscales;

  $("cropSizeReadout").textContent =
    "Source crop: " + cropPxW + "×" + cropPxH + " → Target: " + img.target_width + "×" + img.target_height;
  const banner = $("trainerUpscaleWarningBanner");
  if (upscales) {
    banner.classList.remove("hidden");
    $("upscaleWarningText").textContent =
      "Selected crop (" + cropPxW + "×" + cropPxH + ") is smaller than target (" +
      img.target_width + "×" + img.target_height + ") and will upscale.";
  } else {
    banner.classList.add("hidden");
  }
}

function renderCropper() {
  const img = getSelectedImage();
  const canvas = $("cropCanvas");
  const ctx = canvas.getContext("2d");

  if (!img) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    $("cropperEmpty").classList.remove("hidden");
    $("perImageFlipBtn").disabled = true;
    $("resetCropBtn").disabled = true;
    if ($("cropDeleteBtn")) $("cropDeleteBtn").disabled = true;
    $("cropZoomSlider").disabled = true;
    $("trainerUpscaleWarningBanner").classList.add("hidden");
    $("imageWarningsList").innerHTML = "";
    $("cropperMeta").textContent = "Select a photo on the left to adjust framing";
    updateCropperNav();
    return;
  }

  ensureImageCrop(img);
  $("cropperEmpty").classList.add("hidden");
  $("perImageFlipBtn").disabled = false;
  $("resetCropBtn").disabled = false;
  if ($("cropDeleteBtn")) $("cropDeleteBtn").disabled = false;
  $("cropZoomSlider").disabled = false;
  updateCropperNav();
  $("cropperMeta").textContent =
    img.original_filename + " (" + img.width + "×" + img.height + ") → " + img.target_width + "×" + img.target_height;

  const pills = $("imageWarningsList");
  pills.innerHTML = "";
  (img.warnings || []).forEach((w) => {
    const sp = document.createElement("span");
    sp.className = "badge amber";
    sp.textContent = w;
    pills.appendChild(sp);
  });

  const maxCrop = computeAutoCenterCropJS(img.width, img.height, img.target_width, img.target_height);
  const currentScale = Math.min(1, img.crop.w / maxCrop.w);
  $("cropZoomSlider").value = String(Math.round(currentScale * 100));
  updateUpscaleUI(img);

  const srcUrl = "/api/projects/" + encodeURIComponent(state.project.slug) + "/images/" + encodeURIComponent(img.id) + "/raw";
  if (!state.cropImgEl || state.cropImgEl.dataset.src !== srcUrl) {
    const imageEl = new Image();
    imageEl.dataset.src = srcUrl;
    imageEl.onload = () => {
      // Ignore stale loads if the user already switched to another photo.
      if (state.selectedImageId !== img.id) return;
      state.cropImgEl = imageEl;
      const current = getSelectedImage() || img;
      drawCropCanvas(current);
    };
    imageEl.src = srcUrl;
  } else {
    drawCropCanvas(img);
  }
}

function drawCropCanvas(img) {
  const canvas = $("cropCanvas");
  const ctx = canvas.getContext("2d");
  const imageEl = state.cropImgEl;
  if (!imageEl) return;

  const cw = canvas.width;
  const ch = canvas.height;
  ctx.clearRect(0, 0, cw, ch);

  const pad = 16;
  const scale = Math.min((cw - pad * 2) / imageEl.naturalWidth, (ch - pad * 2) / imageEl.naturalHeight);
  const drawW = imageEl.naturalWidth * scale;
  const drawH = imageEl.naturalHeight * scale;
  const drawX = (cw - drawW) / 2;
  const drawY = (ch - drawH) / 2;
  state.cropDrawRect = { x: drawX, y: drawY, w: drawW, h: drawH };

  ctx.drawImage(imageEl, drawX, drawY, drawW, drawH);
  ctx.fillStyle = "rgba(15, 23, 42, 0.45)";
  ctx.fillRect(drawX, drawY, drawW, drawH);

  const cx = drawX + img.crop.x * drawW;
  const cy = drawY + img.crop.y * drawH;
  const bw = img.crop.w * drawW;
  const bh = img.crop.h * drawH;

  ctx.save();
  ctx.beginPath();
  ctx.rect(cx, cy, bw, bh);
  ctx.clip();
  ctx.drawImage(imageEl, drawX, drawY, drawW, drawH);
  ctx.restore();

  ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
  ctx.lineWidth = 1;
  for (let i = 1; i <= 2; i++) {
    ctx.beginPath();
    ctx.moveTo(cx + (bw * i) / 3, cy);
    ctx.lineTo(cx + (bw * i) / 3, cy + bh);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx, cy + (bh * i) / 3);
    ctx.lineTo(cx + bw, cy + (bh * i) / 3);
    ctx.stroke();
  }

  ctx.strokeStyle = img.upscale_warning ? "#D97706" : "#2563EB";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(cx, cy, bw, bh);
}

// Landscape photos get the landscape target, portrait photos the portrait
// target; square photos or a square project resolution keep the default.
function orientationTargetJS(origW, origH, projW, projH) {
  if (projW === projH || origW === origH) return [projW, projH];
  const longSide = Math.max(projW, projH);
  const shortSide = Math.min(projW, projH);
  return origW > origH ? [longSide, shortSide] : [shortSide, longSide];
}

function updateGlobalResolution(w, h, applyToAll = true) {
  const sw = snapTo64(w);
  const sh = snapTo64(h);
  const snapped = sw !== Number(w) || sh !== Number(h);
  $("targetWidth").value = sw;
  $("targetHeight").value = sh;
  $("snapNotice").classList.toggle("hidden", !snapped);

  if (state.project) {
    state.project.target_width = sw;
    state.project.target_height = sh;
    if (applyToAll && state.project.images) {
      state.project.images.forEach((img) => {
        const [tw, th] = orientationTargetJS(img.width, img.height, sw, sh);
        img.target_width = tw;
        img.target_height = th;
        img.crop = computeAutoCenterCropJS(img.width, img.height, tw, th);
      });
      renderPhotoGallery();
      renderCropper();
    }
  }
}

async function uploadPhotoFiles(fileList) {
  if (!state.project) {
    await saveSetup(false);
    if (!state.project) return;
  }
  const fd = new FormData();
  Array.from(fileList).forEach((f) => fd.append("files", f));
  const uploadLabel = "Uploading " + fileList.length + " file" + (fileList.length === 1 ? "" : "s") + "…";
  showToast(uploadLabel);

  try {
    // Keep crop edits on photos already in the dataset (the server copy may
    // lag behind what is on screen for the photo currently being edited).
    const localById = new Map((state.project.images || []).map((i) => [i.id, i]));
    const current = getSelectedImage();
    if (current) {
      try { await queueCropSave(current); } catch (e) { console.warn(e); }
    }
    const res = await uploadWithProgress(
      "/api/projects/" + encodeURIComponent(state.project.slug) + "/images",
      fd,
      "photoUploadProgress",
      uploadLabel,
      "Processing images…"
    );
    state.project.images = res.images.map((srv) => {
      const loc = localById.get(srv.id);
      if (loc && loc.crop) {
        return { ...srv, crop: { ...loc.crop }, target_width: loc.target_width, target_height: loc.target_height };
      }
      return srv;
    });
    state.readiness = res.readiness;
    if (!state.selectedImageId && res.images.length) {
      state.selectedImageId = res.images[0].id;
    }
    renderGuideAndReadiness();
    renderPhotoGallery();
    renderCropper();
    showToast("Uploaded " + res.added_count + " photo(s).");
  } catch (err) {
    setUploadProgress("photoUploadProgress", false);
    showToast("Upload failed: " + err.message);
  }
}

function clampNum(v, lo, hi, fallback) {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(lo, Math.min(hi, n));
}

// Make sure an image always has a valid crop box and target size, without
// touching a crop the user already set.
function ensureImageCrop(img) {
  if (!img) return img;
  img.target_width = snapTo64(img.target_width || (state.project && state.project.target_width) || 832);
  img.target_height = snapTo64(img.target_height || (state.project && state.project.target_height) || 1152);
  const c = img.crop;
  if (!c || ![c.x, c.y, c.w, c.h].every((v) => Number.isFinite(Number(v))) || Number(c.w) <= 0 || Number(c.h) <= 0) {
    img.crop = computeAutoCenterCropJS(img.width, img.height, img.target_width, img.target_height);
    return img;
  }
  const w = clampNum(c.w, 0.001, 1, 1);
  const h = clampNum(c.h, 0.001, 1, 1);
  img.crop = {
    x: clampNum(c.x, 0, 1 - w, 0),
    y: clampNum(c.y, 0, 1 - h, 0),
    w,
    h,
  };
  return img;
}

// Crop payload with values clamped to the 0..1 range the server accepts.
function cropSpecFor(img) {
  ensureImageCrop(img);
  const r6 = (v) => Math.round(v * 1e6) / 1e6;
  const w = r6(img.crop.w);
  const h = r6(img.crop.h);
  return {
    image_id: img.id,
    x: r6(Math.max(0, Math.min(1 - w, img.crop.x))),
    y: r6(Math.max(0, Math.min(1 - h, img.crop.y))),
    w,
    h,
    target_width: img.target_width,
    target_height: img.target_height,
  };
}

// Save one photo's crop asynchronously in the background.
// Ordered & deduplicated per image: rapid switching updates the latest spec
// for each image_id and drains saves sequentially without dropping or racing edits.
function queueCropSave(img) {
  if (!img || !state.project) return Promise.resolve();
  const slug = state.project.slug;
  const spec = cropSpecFor(img);
  state.pendingCropSpecs.set(spec.image_id, { slug, spec, filename: img.original_filename || spec.image_id });
  return drainCropSaveQueue();
}

function drainCropSaveQueue() {
  if (state.cropDrainRunning) return state.cropSaveChain;
  state.cropDrainRunning = true;

  const runLoop = async () => {
    try {
      while (state.pendingCropSpecs.size > 0) {
        const [imageId, entry] = state.pendingCropSpecs.entries().next().value;
        state.pendingCropSpecs.delete(imageId);
        try {
          const res = await api(
            "/api/projects/" + encodeURIComponent(entry.slug) + "/images/" + encodeURIComponent(entry.spec.image_id) + "/crop",
            {
              method: "PUT",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(entry.spec),
            }
          );
          if (res && res.image && state.project && state.project.slug === entry.slug) {
            const local = cropperImages().find((x) => x.id === entry.spec.image_id);
            if (local) {
              local.cropped = res.image.cropped;
              local.cropped_filename = res.image.cropped_filename;
              local.upscale_warning = res.image.upscale_warning;
            }
          }
        } catch (err) {
          showToast("Could not save crop for " + entry.filename + ": " + err.message);
        }
      }
    } finally {
      state.cropDrainRunning = false;
      if (state.pendingCropSpecs.size > 0) {
        drainCropSaveQueue();
      }
    }
  };

  state.cropSaveChain = state.cropSaveChain.then(runLoop, runLoop);
  return state.cropSaveChain;
}

async function flushPendingCropSaves() {
  while (state.pendingCropSpecs.size > 0 || state.cropDrainRunning) {
    await drainCropSaveQueue();
    await state.cropSaveChain;
  }
}

// Thumbnail click: swap immediately in the UI and save the previous crop asynchronously.
function selectCropperImage(id) {
  if (!state.project) return;
  if (id === state.selectedImageId) return;
  if (!cropperImages().some((i) => i.id === id)) return;
  const current = getSelectedImage();
  if (current) {
    queueCropSave(current);
  }
  state.selectedImageId = id;
  renderPhotoGallery();
  renderCropper();
}

function cropperImages() {
  return (state.project && state.project.images) || [];
}

function updateCropperNav() {
  const images = cropperImages();
  const idx = images.findIndex((i) => i.id === state.selectedImageId);
  const counter = $("cropperCounter");
  if (idx < 0) {
    counter.textContent = images.length ? "— / " + images.length : "—";
    $("cropPrevBtn").disabled = true;
    $("cropNextBtn").disabled = true;
    return;
  }
  counter.textContent = (idx + 1) + " / " + images.length;
  $("cropPrevBtn").disabled = idx <= 0;
  $("cropNextBtn").disabled = idx >= images.length - 1;
}

async function saveSingleCrop(img) {
  return queueCropSave(img);
}

// Instant Previous / Next switching: swap UI immediately, persist previous crop in background.
function stepCropper(delta) {
  if (state.step !== 2) return;
  const images = cropperImages();
  const idx = images.findIndex((i) => i.id === state.selectedImageId);
  if (idx < 0) return;
  const nextIdx = idx + delta;
  if (nextIdx < 0 || nextIdx >= images.length) return;

  const current = images[idx];
  const target = images[nextIdx];
  if (current) {
    queueCropSave(current);
  }
  if (target) {
    state.selectedImageId = target.id;
  }
  renderPhotoGallery();
  renderCropper();
  const tile = document.querySelector("#photoGallery .photo-tile.selected");
  if (tile && tile.scrollIntoView) tile.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

async function autoMatchOrientations() {
  if (!state.project || !state.project.images || !state.project.images.length) {
    return showToast("Upload photos first.");
  }
  try {
    await flushPendingCropSaves();
    const res = await api(
      "/api/projects/" + encodeURIComponent(state.project.slug) + "/crop/auto-match-orientations",
      { method: "POST" }
    );
    state.project.images = res.images;
    state.project.mixed_orientations = res.mixed_orientations;
    renderPhotoGallery();
    renderCropper();
    showToast("Auto-matched orientations for " + res.updated_count + " photos (1152×832 landscape / 832×1152 portrait).");
  } catch (err) {
    showToast("Auto-match failed: " + err.message, 5000);
  }
}

function setCropError(msg) {
  const banner = $("cropErrorBanner");
  if (!banner) return;
  if (msg) {
    banner.textContent = msg;
    banner.classList.remove("hidden");
  } else {
    banner.textContent = "";
    banner.classList.add("hidden");
  }
}

function updateApplyCropsProgressUI(done, total, pct, filename) {
  const wrap = $("applyCropsProgressWrap");
  if (!wrap) return;
  wrap.classList.remove("hidden");
  const label = filename
    ? "Cropping " + done + " / " + total + " — " + filename + "…"
    : "Cropping " + done + " / " + total + "…";
  $("applyCropsProgressText").textContent = label;
  $("applyCropsProgressPct").textContent = pct + "%";
  $("applyCropsProgressBar").style.width = pct + "%";
}

async function applyAllCrops() {
  if (state.applyingCrops) return;
  if (!state.project || !state.project.images || !state.project.images.length) {
    return showToast("Upload at least one photo first.");
  }
  const btn = $("applyCropsBtn");
  const originalLabel = btn.textContent;
  state.applyingCrops = true;
  btn.disabled = true;
  btn.textContent = "Cropping…";
  setCropError("");

  const totalCount = state.project.images.length;
  updateApplyCropsProgressUI(0, totalCount, 0, "");

  try {
    // Ensure any in-flight background crop saves complete before Apply Crops runs.
    const current = getSelectedImage();
    if (current) queueCropSave(current);
    await flushPendingCropSaves();

    const crops = state.project.images.map((img) => cropSpecFor(img));
    const keepFullRes = Boolean($("keepFullResToggle") && $("keepFullResToggle").checked);
    const slug = state.project.slug;

    await api("/api/projects/" + encodeURIComponent(slug) + "/crop/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        crops,
        output_format: "png",
        keep_full_resolution: keepFullRes,
      }),
    });

    let res = null;
    while (true) {
      const prog = await api("/api/projects/" + encodeURIComponent(slug) + "/crop/progress");
      updateApplyCropsProgressUI(prog.completed || 0, prog.total || totalCount, prog.percent || 0, prog.current_filename || "");
      if (prog.status === "completed") {
        res = prog.result;
        break;
      }
      if (prog.status === "error") {
        throw new Error(prog.error || "Apply crops job failed.");
      }
      await new Promise((r) => setTimeout(r, 200));
    }

    if (res) {
      state.project.images = res.images;
      state.project.cropped_dir = res.cropped_dir;
      state.project.keep_full_resolution = Boolean(res.keep_full_resolution);
      state.plan = res.plan;
      if (res.images.length) state.selectedCaptionId = res.images[0].id;
      showToast(
        "Cropped " + res.cropped_count + " photos" +
        (res.keep_full_resolution ? " at full original resolution" : "") +
        (res.mixed_orientations ? " (mixed orientations — aspect-ratio bucketing enabled)" : "")
      );
      goToStep(3);
    }
  } catch (err) {
    const msg = "Apply crops failed: " + (err && err.message ? err.message : String(err));
    setCropError(msg);
    showToast(msg, 8000);
  } finally {
    state.applyingCrops = false;
    btn.disabled = false;
    btn.textContent = originalLabel;
    setTimeout(() => {
      const wrap = $("applyCropsProgressWrap");
      if (wrap && !state.applyingCrops) wrap.classList.add("hidden");
    }, 1200);
  }
}

/* ========================================================================
   STEP 3: LOCAL JOYCAPTION & CAPTION REVIEW
   ======================================================================== */

function syncStep3PrimaryCta(cropped) {
  const runBtn = $("runJoyCaptionBtn");
  const contBtn = $("continueToTrainBtn");
  if (!runBtn || !contBtn) return;
  const hasCaptions = Array.isArray(cropped) && cropped.some((i) => Boolean(i.caption_raw));
  runBtn.classList.toggle("primary", !hasCaptions);
  runBtn.classList.toggle("secondary", hasCaptions);
  contBtn.classList.toggle("primary", hasCaptions);
  contBtn.classList.toggle("secondary", !hasCaptions);
}

function renderCaptionGallery() {
  const grid = $("captionGallery");
  const cropped = ((state.project && state.project.images) || []).filter((i) => i.cropped);
  $("captionGalleryCount").textContent = String(cropped.length);
  syncStep3PrimaryCta(cropped);

  if (!cropped.length) {
    grid.innerHTML = '<div class="empty-state">Apply crops in Step 2 first to review and edit captions here.</div>';
    return;
  }

  if (!state.selectedCaptionId || !cropped.some((c) => c.id === state.selectedCaptionId)) {
    state.selectedCaptionId = cropped[0].id;
  }

  grid.innerHTML = "";
  cropped.forEach((img) => {
    const tile = document.createElement("div");
    tile.className = "photo-tile" + (img.id === state.selectedCaptionId ? " selected" : "");
    tile.onclick = async () => {
      if (img.id !== state.selectedCaptionId) {
        try {
          await saveCaptionInspectorEdits({ silent: true });
        } catch (err) {
          showToast("Could not save caption: " + err.message);
          return;
        }
      }
      state.selectedCaptionId = img.id;
      renderCaptionGallery();
      renderCaptionInspector();
    };

    const hasCap = Boolean(img.caption_raw);
    tile.innerHTML =
      '<div class="tile-badges">' +
      (hasCap ? '<span class="badge emerald">Tagged</span>' : '<span class="badge slate">Untagged</span>') +
      "</div>" +
      '<img src="/api/projects/' + encodeURIComponent(state.project.slug) + "/images/" + encodeURIComponent(img.id) + '/cropped" alt="" loading="lazy" />' +
      '<div class="photo-tile-foot"><span>' + img.cropped_filename + "</span></div>";
    grid.appendChild(tile);
  });
}

function renderCaptionInspector() {
  const images = (state.project && state.project.images) || [];
  const img = images.find((i) => i.id === state.selectedCaptionId && i.cropped);
  if (!img) {
    $("captionInspectorBody").classList.add("hidden");
    $("captionInspectorEmpty").classList.remove("hidden");
    $("saveCaptionBtn").disabled = true;
    updateCaptionInspectorNav();
    return;
  }

  $("captionInspectorBody").classList.remove("hidden");
  $("captionInspectorEmpty").classList.add("hidden");
  $("saveCaptionBtn").disabled = false;

  $("inspectorImg").src =
    "/api/projects/" + encodeURIComponent(state.project.slug) + "/images/" + encodeURIComponent(img.id) + "/cropped";
  $("inspectorFilename").textContent = img.cropped_filename;
  $("inspectorDims").textContent = img.target_width + " × " + img.target_height + " px";
  const stripped = img.caption_stripped_tags || [];
  $("strippedTagsNote").textContent = stripped.length
    ? "Goal-stripped tags (" + stripped.length + "): " + stripped.join(", ")
    : "";

  $("captionSentenceInput").value = img.caption_sentence || "";
  $("captionRawInput").value = img.caption_raw || "";
  const sentenceField = $("captionSentenceInput").closest("label");
  if (sentenceField) sentenceField.classList.toggle("hidden", isTagsOnlyCaptions());
  renderTagChips(img);
  updateCaptionInspectorNav();
  state.captionInspectorSnapshot = captionInspectorSnapshot(img);
}

function isTagsOnlyCaptions() {
  return Boolean(state.project && state.project.tags_only_captions);
}

function captionInspectorImages() {
  return ((state.project && state.project.images) || []).filter((i) => i.cropped);
}

function getCaptionInspectorImage() {
  return captionInspectorImages().find((i) => i.id === state.selectedCaptionId) || null;
}

function captionInspectorSnapshot(img) {
  return {
    id: img.id,
    sentence: $("captionSentenceInput").value.trim(),
    raw: $("captionRawInput").value.trim(),
    tags: JSON.stringify(img.caption_tags || []),
  };
}

function captionInspectorHasUnsavedEdits(img) {
  const snap = state.captionInspectorSnapshot;
  if (!img || !snap || snap.id !== img.id) return false;
  return (
    $("captionSentenceInput").value.trim() !== snap.sentence ||
    $("captionRawInput").value.trim() !== snap.raw ||
    JSON.stringify(img.caption_tags || []) !== snap.tags
  );
}

function updateCaptionInspectorNav() {
  const list = captionInspectorImages();
  const idx = list.findIndex((i) => i.id === state.selectedCaptionId);
  if ($("captionNavCounter")) $("captionNavCounter").textContent = (idx >= 0 ? idx + 1 : 0) + " / " + list.length;
  if ($("captionPrevBtn")) $("captionPrevBtn").disabled = idx <= 0;
  if ($("captionNextBtn")) $("captionNextBtn").disabled = idx < 0 || idx >= list.length - 1;
}

async function saveCaptionInspectorEdits({ silent = false } = {}) {
  const img = getCaptionInspectorImage();
  if (!img) return false;
  if (silent && !captionInspectorHasUnsavedEdits(img)) return false;
  const rawEdited = $("captionRawInput").value.trim();
  const sentence = $("captionSentenceInput").value.trim();
  const payload =
    rawEdited !== (img.caption_raw || "").trim()
      ? { raw_caption: rawEdited }
      : { sentence, tags: img.caption_tags || [] };

  const res = await api(
    "/api/projects/" + encodeURIComponent(state.project.slug) + "/captions/" + encodeURIComponent(img.id),
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  Object.assign(img, res.image);
  state.captionInspectorSnapshot = null;
  if (!silent) {
    renderCaptionGallery();
    renderCaptionInspector();
    showToast("Caption saved to .txt file.");
  }
  return true;
}

async function stepCaptionInspector(delta) {
  const list = captionInspectorImages();
  const idx = list.findIndex((i) => i.id === state.selectedCaptionId);
  if (idx < 0) return;
  const next = idx + delta;
  if (next < 0 || next >= list.length) return;
  if (state.captionNavBusy) return;
  state.captionNavBusy = true;
  try {
    const saved = await saveCaptionInspectorEdits({ silent: true });
    state.selectedCaptionId = list[next].id;
    renderCaptionGallery();
    renderCaptionInspector();
    if (saved) showToast("Caption saved — showing photo " + (next + 1) + " / " + list.length + ".", 1800);
  } catch (err) {
    showToast("Could not save caption: " + err.message);
  } finally {
    state.captionNavBusy = false;
  }
}

async function applyTagsOnlyCaptionMode(tagsOnly) {
  if (!state.project) return;
  try {
    await saveCaptionInspectorEdits({ silent: true });
  } catch (err) {
    console.warn(err);
  }
  try {
    const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/captions/mode", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tags_only: Boolean(tagsOnly), rebuild: true }),
    });
    state.project.tags_only_captions = Boolean(res.tags_only_captions);
    state.project.images = res.images;
    renderCaptionGallery();
    renderCaptionInspector();
    const n = res.rebuilt_count || 0;
    showToast(
      (tagsOnly ? "Tags only: plain-English descriptions removed" : "Plain-English descriptions restored") +
        (n ? " in " + n + " caption" + (n === 1 ? "" : "s") + "." : "."),
      4500
    );
  } catch (err) {
    if ($("tagsOnlyCaptionsToggle")) $("tagsOnlyCaptionsToggle").checked = isTagsOnlyCaptions();
    showToast("Could not change caption mode: " + err.message);
  }
}

function renderTagChips(img) {
  const wrap = $("tagChipsContainer");
  wrap.innerHTML = "";
  (img.caption_tags || []).forEach((tag, idx) => {
    const chip = document.createElement("span");
    chip.className = "tag-chip";
    const span = document.createElement("span");
    span.textContent = tag;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.title = "Remove";
    btn.textContent = "×";
    btn.onclick = () => {
      img.caption_tags.splice(idx, 1);
      renderTagChips(img);
    };
    chip.appendChild(span);
    chip.appendChild(btn);
    wrap.appendChild(chip);
  });
}

async function startJoyCaption() {
  if (!state.project) return showToast("Create a project first.");
  const gpuAvailable = Boolean(state.health && state.health.gpu && state.health.gpu.available);
  try {
    await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/captions/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        use_pony_score_tags: $("ponyScoreTagsToggle").checked,
        strip_goal_tags: $("stripGoalTagsToggle").checked,
        tags_only: $("tagsOnlyCaptionsToggle") ? $("tagsOnlyCaptionsToggle").checked : false,
        rating_default: "rating_safe",
        overwrite_existing: true,
        mock_mode: !gpuAvailable,
      }),
    });
    $("captionProgressWrap").classList.remove("hidden");
    pollCaptionProgress();
  } catch (err) {
    showToast("Captioning error: " + err.message);
  }
}

function pollCaptionProgress() {
  clearTimeout(state.captionPollTimer);
  const tick = async () => {
    try {
      const st = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/captions/status");
      const pct = st.total > 0 ? Math.round((st.processed / st.total) * 100) : 0;
      $("captionProgressBar").style.width = pct + "%";
      $("captionProgressPct").textContent = pct + "%";
      $("captionProgressMsg").textContent = st.message || "Tagging…";
      $("captionStatusText").textContent = st.message || "";

      if (st.status === "completed") {
        await loadProject(state.project.slug);
        renderCaptionGallery();
        renderCaptionInspector();
        showToast("JoyCaption finished and freed 100% of GPU VRAM.");
        return;
      }
      if (st.status === "error") {
        showToast("JoyCaption error: " + st.error);
        return;
      }
      state.captionPollTimer = setTimeout(tick, 1000);
    } catch (err) {
      console.warn(err);
    }
  };
  tick();
}

/* ========================================================================
   STEP 4: TRAINING PLAN, PLINTH NATIVE RUNNER & FORGE NEO HANDOFF
   ======================================================================== */

/* ------------------------------------------------------------------------
   Structured Per-Epoch Preview Prompt cards.
   Sample prompt lines look like:
     <prompt> --n <negative> --w <w> --h <h> --s <steps> --l <cfg> --d <seed>
   These helpers parse them into structured cards and serialize cards back to
   the exact same line format (matching app/services/sample_prompt_codec.py).
   ------------------------------------------------------------------------ */

const SAMPLE_RES_PRESETS = [
  [832, 1152, "832×1152 Portrait"],
  [1152, 832, "1152×832 Landscape"],
  [1024, 1024, "1024×1024 Square"],
  [896, 1152, "896×1152"],
  [1152, 896, "1152×896"],
];
const SAMPLE_DEFAULT_NEGATIVE = "cartoon, anime, 3d render, plastic skin, blurry, deformed, bad anatomy, watermark";

function parseSamplePromptLine(line) {
  const entry = { prompt: "", negative_prompt: "", width: null, height: null, steps: null, cfg: null, seed: null, extra_flags: [] };
  const parts = String(line || "").trim().split(" --");
  entry.prompt = parts[0].trim();
  const known = { w: "width", h: "height", d: "seed", s: "steps", l: "cfg" };
  for (let i = 1; i < parts.length; i++) {
    const parg = parts[i];
    let m = /^(w|h|d|s) (\d+)/i.exec(parg);
    if (m) {
      const key = known[m[1].toLowerCase()];
      entry[key] = parseInt(m[2], 10);
      if (key === "steps") entry.steps = Math.max(0, Math.min(1000, entry.steps));
      continue;
    }
    m = /^l ([\d\.]+)/i.exec(parg);
    if (m) {
      const v = parseFloat(m[1]);
      if (Number.isNaN(v)) entry.extra_flags.push("--" + parg.replace(/\s+$/, ""));
      else entry.cfg = v;
      continue;
    }
    m = /^n (.+)/i.exec(parg);
    if (m) {
      entry.negative_prompt = m[1].trim();
      continue;
    }
    if (parg.trim()) entry.extra_flags.push("--" + parg.replace(/\s+$/, ""));
  }
  return entry;
}

function parseSamplePrompts(lines) {
  return (lines || [])
    .filter((l) => String(l || "").trim() && !String(l).trim().startsWith("#"))
    .map(parseSamplePromptLine);
}

function oneLine(text) {
  return String(text || "").replace(/\s*\r?\n\s*/g, " ").trim();
}

function serializeSamplePrompt(entry) {
  const prompt = oneLine(entry.prompt);
  if (!prompt) return "";
  let out = prompt;
  const neg = oneLine(entry.negative_prompt);
  if (neg) out += " --n " + neg;
  for (const [key, flag] of [["width", "w"], ["height", "h"], ["steps", "s"], ["cfg", "l"], ["seed", "d"]]) {
    const v = entry[key];
    if (v === null || v === undefined || v === "" || Number.isNaN(v)) continue;
    out += " --" + flag + " " + String(v);
  }
  for (const extra of entry.extra_flags || []) {
    const e = String(extra || "").trim();
    if (e) out += " " + (e.startsWith("--") ? e : "--" + e);
  }
  return out;
}

function escAttr(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function numOrNull(v, asInt) {
  if (v === "" || v === null || v === undefined) return null;
  const n = asInt ? parseInt(v, 10) : parseFloat(v);
  return Number.isNaN(n) ? null : n;
}

function sampleCardHtml(entry, idx) {
  const w = entry.width, h = entry.height;
  const presetIdx = SAMPLE_RES_PRESETS.findIndex((p) => p[0] === w && p[1] === h);
  const isCustom = presetIdx < 0 && w != null && h != null;
  const opts = SAMPLE_RES_PRESETS.map((p, i) =>
    '<option value="' + i + '"' + (i === presetIdx ? " selected" : "") + ">" + p[2] + "</option>").join("")
    + '<option value="custom"' + (isCustom || (w == null && h == null) ? " selected" : "") + ">Custom…</option>";
  const neg = entry.negative_prompt || "";
  return '<div class="sample-prompt-card" data-idx="' + idx + '" data-extra="' + escAttr(JSON.stringify(entry.extra_flags || [])) + '">'
    + '<div class="sample-prompt-head"><span class="sample-prompt-index">Preview ' + (idx + 1) + '</span>'
    + '<button type="button" class="sample-prompt-remove" data-action="remove" title="Remove this preview prompt" aria-label="Remove preview prompt ' + (idx + 1) + '">×</button></div>'
    + '<label class="field compact"><span>Prompt</span><textarea class="sp-prompt" rows="2" placeholder="Describe the preview image…">' + escAttr(entry.prompt) + '</textarea></label>'
    + '<details class="sample-neg"><summary>Negative Prompt <span class="sample-neg-preview">' + escAttr(neg || "(none — default)") + '</span></summary>'
    + '<textarea class="sp-neg" rows="2" placeholder="' + escAttr(SAMPLE_DEFAULT_NEGATIVE) + '">' + escAttr(neg) + '</textarea></details>'
    + '<div class="sample-prompt-options">'
    + '<label class="field compact"><span>Resolution</span><select class="sp-res">' + opts + '</select>'
    + '<div class="sample-custom-res' + (isCustom || (w == null && h == null) ? "" : " hidden") + '">'
    + '<input type="number" class="sp-w" min="256" max="2048" step="64" placeholder="W" value="' + escAttr(w == null ? "" : w) + '" aria-label="Custom width" />'
    + '<span>×</span>'
    + '<input type="number" class="sp-h" min="256" max="2048" step="64" placeholder="H" value="' + escAttr(h == null ? "" : h) + '" aria-label="Custom height" />'
    + '</div></label>'
    + '<label class="field compact"><span>Steps</span><input type="number" class="sp-steps" min="1" max="150" step="1" placeholder="24" value="' + escAttr(entry.steps == null ? "" : entry.steps) + '" /></label>'
    + '<label class="field compact"><span>CFG</span><input type="number" class="sp-cfg" min="1" max="30" step="0.5" placeholder="4.5" value="' + escAttr(entry.cfg == null ? "" : entry.cfg) + '" /></label>'
    + '<label class="field compact"><span>Seed</span><input type="number" class="sp-seed" min="0" step="1" placeholder="random" value="' + escAttr(entry.seed == null ? "" : entry.seed) + '" /></label>'
    + '</div></div>';
}

function renderSamplePromptCards(entries) {
  const box = $("samplePromptCards");
  if (!box) return;
  state.samplePromptEntries = entries.map((e) => Object.assign({}, e));
  if (!entries.length) {
    box.innerHTML = '<div class="sample-prompt-empty">No preview prompts — training will run without per-epoch preview images. Use “+ Add Prompt” or “Reset Suggested” to add some.</div>';
  } else {
    box.innerHTML = entries.map((e, i) => sampleCardHtml(e, i)).join("");
  }
  updateSamplePromptCount();
}

function readSamplePromptCards() {
  const box = $("samplePromptCards");
  if (!box) return [];
  return Array.from(box.querySelectorAll(".sample-prompt-card")).map((card) => {
    const sel = card.querySelector(".sp-res").value;
    let width, height;
    if (sel === "custom") {
      width = numOrNull(card.querySelector(".sp-w").value, true);
      height = numOrNull(card.querySelector(".sp-h").value, true);
    } else {
      const p = SAMPLE_RES_PRESETS[Number(sel)];
      width = p ? p[0] : null;
      height = p ? p[1] : null;
    }
    let extra = [];
    try { extra = JSON.parse(card.dataset.extra || "[]"); } catch (e) { extra = []; }
    return {
      prompt: card.querySelector(".sp-prompt").value,
      negative_prompt: card.querySelector(".sp-neg").value,
      width, height,
      steps: numOrNull(card.querySelector(".sp-steps").value, true),
      cfg: numOrNull(card.querySelector(".sp-cfg").value, false),
      seed: numOrNull(card.querySelector(".sp-seed").value, true),
      extra_flags: extra,
    };
  });
}

function collectSamplePromptLines() {
  return readSamplePromptCards().map(serializeSamplePrompt).filter(Boolean);
}

function updateSamplePromptCount() {
  const el = $("samplePromptCount");
  if (!el) return;
  const n = readSamplePromptCards().filter((e) => oneLine(e.prompt)).length;
  el.textContent = n === 0 ? "No previews will be rendered." : n + " preview image" + (n === 1 ? "" : "s") + " per epoch";
}

function loadSamplePromptsIntoCards(lines) {
  renderSamplePromptCards(parseSamplePrompts(lines));
}

function isProjectPony() {
  const p = state.project || {};
  const ckpt = String(p.base_model_path || "").toLowerCase();
  return String(p.model_family || "").toLowerCase() === "pony" || ckpt.includes("pony") || ckpt.includes("realtastic");
}

function buildNewSamplePromptEntry(existing) {
  const p = state.project || {};
  const trigger = String(p.trigger_word || "").trim();
  const lead = trigger ? trigger + ", " : "";
  const prompt = isProjectPony()
    ? lead + "score_9, score_8_up, score_7_up, photo, realistic, portrait, soft natural lighting"
    : lead + "photorealistic photograph, portrait, soft natural lighting";
  const seeds = existing.map((e) => e.seed).filter((s) => s != null);
  const last = existing[existing.length - 1];
  const w = (last && last.width) || p.target_width || 832;
  const h = (last && last.height) || p.target_height || 1152;
  return {
    prompt,
    negative_prompt: (last && last.negative_prompt) || SAMPLE_DEFAULT_NEGATIVE,
    width: w,
    height: h,
    steps: (last && last.steps) || 24,
    cfg: (last && last.cfg != null) ? last.cfg : 4.5,
    seed: seeds.length ? Math.max.apply(null, seeds) + 1 : 1001,
    extra_flags: [],
  };
}

function wireSamplePromptCards() {
  const box = $("samplePromptCards");
  if (!box) return;
  box.addEventListener("click", (ev) => {
    const btn = ev.target.closest('[data-action="remove"]');
    if (!btn) return;
    const card = btn.closest(".sample-prompt-card");
    const entries = readSamplePromptCards();
    entries.splice(Number(card.dataset.idx), 1);
    renderSamplePromptCards(entries);
  });
  box.addEventListener("change", (ev) => {
    if (ev.target.classList.contains("sp-res")) {
      const card = ev.target.closest(".sample-prompt-card");
      const custom = card.querySelector(".sample-custom-res");
      const isCustom = ev.target.value === "custom";
      if (isCustom && !card.querySelector(".sp-w").value) {
        // Seed custom inputs from the previously selected preset.
        const prev = SAMPLE_RES_PRESETS[Number(ev.target.dataset.prev || 0)] || SAMPLE_RES_PRESETS[0];
        card.querySelector(".sp-w").value = prev[0];
        card.querySelector(".sp-h").value = prev[1];
      }
      custom.classList.toggle("hidden", !isCustom);
    }
    updateSamplePromptCount();
  });
  box.addEventListener("focusin", (ev) => {
    if (ev.target.classList.contains("sp-res")) ev.target.dataset.prev = ev.target.value;
  });
  box.addEventListener("input", () => updateSamplePromptCount());

  if ($("addSamplePromptBtn")) {
    $("addSamplePromptBtn").onclick = () => {
      if (!state.project) return showToast("Save project setup first.");
      const entries = readSamplePromptCards();
      entries.push(buildNewSamplePromptEntry(entries));
      renderSamplePromptCards(entries);
    };
  }
  if ($("resetSuggestedPromptsBtn")) {
    $("resetSuggestedPromptsBtn").onclick = async () => {
      if (!state.project) return showToast("Save project setup first.");
      try {
        const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/sample-prompts/suggested");
        loadSamplePromptsIntoCards(res.prompts || []);
        showToast("Suggested preview prompts loaded — click Save Prompts to keep them.");
      } catch (err) {
        showToast(err.message);
      }
    };
  }
}

async function refreshTrainingView() {
  if (!state.project) return;
  $("downloadDatasetZipBtn").href = "/api/projects/" + encodeURIComponent(state.project.slug) + "/dataset.zip";
  try {
    const planRes = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(null),
    });
    state.plan = planRes.plan;
    renderTrainingPlan(state.plan);

    loadSamplePromptsIntoCards(state.project.sample_prompts || []);
    await pollTrainingStatus(true);
  } catch (err) {
    console.warn(err);
  }
}

function renderTrainingPlan(plan) {
  if (!plan) return;
  $("planSummaryText").textContent = plan.summary_text || "";
  $("gpuProfileNote").textContent = plan.gpu_note || "";

  const pills = [
    ["Goal", plan.goal_label],
    ["Resolution", plan.resolution_width + "×" + plan.resolution_height],
    ["UNet LR", plan.unet_lr],
    ["TE LR", plan.text_encoder_lr],
    ["Dim / Alpha", plan.network_dim + " / " + plan.network_alpha],
    ["Precision", plan.mixed_precision + " + SDPA"],
    ["Bucketing", plan.enable_bucket ? "Enabled (Mixed)" : "Fixed Size"],
    ["LoCon", plan.use_locon ? "Conv " + plan.conv_dim + "/" + plan.conv_alpha : "Standard LoRA"],
  ];
  $("planStatPills").innerHTML = pills
    .map(([k, v]) => '<div class="stat-pill"><span class="muted">' + k + ":</span> <strong>" + v + "</strong></div>")
    .join("");

  $("advRepeats").value = plan.repeats;
  $("advEpochs").value = plan.epochs;
  $("advBatchSize").value = plan.batch_size;
  $("advKeepTokens").value = plan.keep_tokens;
  $("advUnetLr").value = plan.unet_lr;
  $("advTeLr").value = plan.text_encoder_lr;
  $("advDim").value = plan.network_dim;
  $("advAlpha").value = plan.network_alpha;
  $("advLocon").checked = Boolean(plan.use_locon);
  $("advBucket").checked = Boolean(plan.enable_bucket);

  const ov = (state.project && state.project.training_overrides) || {};
  if ($("advTrainingRoutine")) $("advTrainingRoutine").value = ov.training_routine || "auto";
  if ($("advOptimizer")) $("advOptimizer").value = ov.optimizer || "";
  if ($("advLrScheduler")) $("advLrScheduler").value = ov.lr_scheduler || plan.lr_scheduler || "cosine";
  if ($("advLossType")) $("advLossType").value = ov.loss_type || plan.loss_type || "mse";
  if ($("advGradCkpt")) $("advGradCkpt").value = ov.gradient_checkpointing || "auto";
  if ($("advTagDropout")) {
    $("advTagDropout").value =
      ov.tag_dropout_rate != null ? ov.tag_dropout_rate : (plan.caption_tag_dropout_rate != null ? plan.caption_tag_dropout_rate : 0);
  }
  if ($("advNoiseOffset")) {
    $("advNoiseOffset").value =
      ov.noise_offset != null ? ov.noise_offset : (plan.noise_offset != null ? plan.noise_offset : 0);
  }
  if ($("advShuffleTags")) {
    $("advShuffleTags").checked = ov.shuffle_tags != null ? Boolean(ov.shuffle_tags) : plan.shuffle_tags === true;
  }
  updateTrainingRoutineHint();
}

const TRAINING_ROUTINE_DESCRIPTIONS = {
  auto: "Matches your project goal automatically.",
  person: "Likeness training with uniform UNet blocks and Huber loss: text encoders train for the first 50% of epochs, then freeze and offload for the second half to keep identity sharp without overfitting.",
  standard: "Uniform training across all layers with no special weighting or stage changes.",
  detail: "Focuses on fine skin, eyes, and micro-texture at lower noise levels.",
  pose: "Emphasizes body pose, framing, and composition structure.",
  style: "Emphasizes color palette, lighting, and overall rendering style.",
};

function updateTrainingRoutineHint() {
  const sel = $("advTrainingRoutine");
  const hint = $("trainingRoutineHint");
  if (!sel || !hint) return;
  const val = sel.value || "auto";
  const desc = TRAINING_ROUTINE_DESCRIPTIONS[val] || TRAINING_ROUTINE_DESCRIPTIONS.auto;
  const label = sel.options[sel.selectedIndex] ? sel.options[sel.selectedIndex].text : val;
  hint.innerHTML = "<strong>" + label + ":</strong> " + desc;
}

function readAdvancedOverrides() {
  return {
    repeats: Number($("advRepeats").value) || undefined,
    epochs: Number($("advEpochs").value) || undefined,
    batch_size: Number($("advBatchSize").value) || undefined,
    keep_tokens: Number($("advKeepTokens").value),
    unet_lr: Number($("advUnetLr").value) || undefined,
    text_encoder_lr: Number($("advTeLr").value),
    network_dim: Number($("advDim").value) || undefined,
    network_alpha: Number($("advAlpha").value) || undefined,
    use_locon: $("advLocon").checked,
    enable_bucket: $("advBucket").checked,
    training_routine: ($("advTrainingRoutine") && $("advTrainingRoutine").value) || undefined,
    optimizer: ($("advOptimizer") && $("advOptimizer").value) || undefined,
    lr_scheduler: ($("advLrScheduler") && $("advLrScheduler").value) || undefined,
    loss_type: ($("advLossType") && $("advLossType").value) || undefined,
    gradient_checkpointing: ($("advGradCkpt") && $("advGradCkpt").value) || undefined,
    tag_dropout_rate: $("advTagDropout") ? Number($("advTagDropout").value) : undefined,
    noise_offset: $("advNoiseOffset") ? Number($("advNoiseOffset").value) : undefined,
    shuffle_tags: $("advShuffleTags") ? $("advShuffleTags").checked : undefined,
  };
}

function renderTrainingLossSparkline(history) {
  const wrap = $("trainSparklineWrap");
  const svg = $("trainLossSparkline");
  const meta = $("trainSparklineMeta");
  if (!wrap || !svg) return;
  const pts = Array.isArray(history) ? history.filter((h) => h && Number.isFinite(Number(h.ema ?? h.loss))) : [];
  if (pts.length < 2) {
    wrap.classList.add("hidden");
    svg.innerHTML = "";
    return;
  }
  wrap.classList.remove("hidden");
  const W = 360, H = 64, padX = 4, padY = 6;
  const vals = pts.map((p) => Number(p.ema ?? p.loss));
  const rawVals = pts.map((p) => Number(p.loss ?? p.ema));
  const allV = vals.concat(rawVals);
  let minV = Math.min(...allV);
  let maxV = Math.max(...allV);
  if (maxV - minV < 1e-6) { minV -= 0.01; maxV += 0.01; }
  const xAt = (i) => padX + (i / Math.max(1, pts.length - 1)) * (W - padX * 2);
  const yAt = (v) => padY + (1 - (v - minV) / (maxV - minV)) * (H - padY * 2);
  const emaPath = vals.map((v, i) => (i === 0 ? "M" : "L") + xAt(i).toFixed(1) + "," + yAt(v).toFixed(1)).join(" ");
  const rawPath = rawVals.map((v, i) => (i === 0 ? "M" : "L") + xAt(i).toFixed(1) + "," + yAt(v).toFixed(1)).join(" ");
  const areaPath = emaPath + " L" + xAt(vals.length - 1).toFixed(1) + "," + (H - padY) + " L" + xAt(0).toFixed(1) + "," + (H - padY) + " Z";
  svg.innerHTML =
    '<path d="' + areaPath + '" fill="rgba(37,99,235,0.10)" stroke="none"></path>' +
    '<path d="' + rawPath + '" fill="none" stroke="#cbd5e1" stroke-width="1"></path>' +
    '<path d="' + emaPath + '" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path>';
  if (meta) {
    const latest = vals[vals.length - 1];
    meta.textContent = "Latest EMA " + latest.toFixed(4) + " · Min " + Math.min(...vals).toFixed(4) + " · Max " + Math.max(...vals).toFixed(4);
  }
}

async function pollTrainingStatus(keepPolling = true) {
  if (!state.project) return;
  const polledSlug = state.project.slug;
  clearTimeout(state.trainPollTimer);
  try {
    const st = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/status");
    const running = st.status === "running" || st.status === "stopping";

    $("startTrainingBtn").classList.toggle("hidden", running);
    const stopBtn = $("stopTrainingBtn");
    stopBtn.classList.toggle("hidden", !running);
    stopBtn.textContent = st.status === "stopping" ? "Force Stop Training" : "Stop Training (Keep Saved Epochs)";

    const badge = $("trainStatusBadge");
    badge.textContent = st.status.toUpperCase();
    badge.className =
      "badge " +
      (st.status === "completed" ? "emerald" : st.status === "running" ? "cobalt" : st.status === "error" ? "amber" : "slate");

    const engBadge = $("trainEngineBadge");
    if (engBadge) {
      engBadge.textContent = "Plinth Native";
      engBadge.className = "badge emerald";
    }
    const stageBadge = $("trainStageBadge");
    if (stageBadge) {
      const showStage = Boolean(st.stage && st.stage !== "Training" && (running || st.status === "completed"));
      stageBadge.classList.toggle("hidden", !showStage);
      if (showStage) {
        stageBadge.textContent = st.stage;
        stageBadge.className = "badge " + (String(st.stage).includes("Frozen") ? "emerald" : "cobalt");
      }
    }
    const parts = [];
    parts.push("Step " + st.current_step + " / " + st.total_steps);
    parts.push("Epoch " + st.current_epoch + " / " + st.total_epochs);
    if (st.ema_loss != null) parts.push("EMA " + st.ema_loss.toFixed(4));
    else if (st.loss != null) parts.push("Loss " + st.loss.toFixed(4));
    if (st.steps_per_sec != null) parts.push(st.steps_per_sec.toFixed(2) + " it/s");
    if (st.vram_gb != null) parts.push(st.vram_gb.toFixed(1) + " GB VRAM");
    if (st.eta_sec != null && st.status === "running" && st.current_step > 0) {
      const mins = Math.floor(st.eta_sec / 60);
      const secs = Math.floor(st.eta_sec % 60);
      parts.push("ETA " + (mins > 0 ? mins + "m " : "") + secs + "s");
    }
    $("trainMetricsText").textContent = parts.join(" · ");
    $("trainProgressBar").style.width = (st.percent || 0) + "%";
    renderTrainingLossSparkline(st.loss_history || []);

    const errBox = $("trainErrorAlert");
    if (st.error) {
      errBox.textContent = st.error;
      errBox.classList.remove("hidden");
    } else {
      errBox.classList.add("hidden");
    }

    const epochsEl = $("epochsList");
    if (st.epochs && st.epochs.length) {
      epochsEl.innerHTML = "";
      st.epochs.forEach((ep) => {
        const isBest = Boolean(ep.is_recommended_best);
        const simPct = typeof ep.face_similarity === "number" && Number.isFinite(ep.face_similarity)
          ? Math.round(ep.face_similarity * 100)
          : null;
        const bestBadge = isBest
          ? ' <span class="badge emerald epoch-best-badge" title="Highest face likeness against your training photos">★ Best match</span>'
          : "";
        const simMeta = simPct !== null ? " · Likeness " + simPct + "%" : "";
        const row = document.createElement("div");
        row.className = "epoch-row" + (isBest ? " epoch-row-best" : "");
        row.innerHTML =
          '<div class="epoch-info"><div class="epoch-title-line"><strong>' + ep.filename + '</strong>' + bestBadge + '</div><span class="muted small">' +
          ep.size_mb + ' MB' + simMeta + ' · Ready in Plinth Native</span></div>' +
          '<div class="row-actions">' +
          '<button type="button" class="btn secondary sm copy-prompt-btn">Copy Test Prompt</button>' +
          '<a href="/api/projects/' + encodeURIComponent(state.project.slug) + "/epochs/" + encodeURIComponent(ep.filename) +
          '" download="' + ep.filename + '" class="btn primary sm">Download LoRA</a></div>';
        row.querySelector(".copy-prompt-btn").onclick = async () => {
          try {
            await navigator.clipboard.writeText(ep.forge_prompt);
            showToast("Copied test prompt with <lora:...> tag!");
          } catch {
            showToast(ep.forge_prompt, 5000);
          }
        };
        epochsEl.appendChild(row);
      });
    } else {
      epochsEl.innerHTML = '<div class="empty-state">Finished epoch .safetensors files will appear here as soon as Epoch 1 completes.</div>';
    }
    const evalBtn = $("openEvalLabFromEpochsBtn");
    if (evalBtn) {
      const hasEpochs = Boolean(st.epochs && st.epochs.length);
      evalBtn.classList.toggle("hidden", !hasEpochs);
      if (hasEpochs) {
        evalBtn.onclick = () => {
          const fnames = st.epochs.map((e) => e.filename);
          const trigger = (state.project && state.project.trigger_word) ? state.project.trigger_word : "";
          const firstPrompt = (state.project && Array.isArray(state.project.sample_prompts) && state.project.sample_prompts[0])
            ? String(state.project.sample_prompts[0]).split(" --")[0].trim()
            : trigger;
          if (window.PlinthNative && typeof window.PlinthNative.openEvalLabForProject === "function") {
            window.PlinthNative.openEvalLabForProject(state.project.slug, fnames, firstPrompt);
          }
        };
      }
    }

    renderSampleGalleryIncremental(state.project.slug, st.samples || [], st.recommended_best_epoch);
    updateTrainingLogOutput(st.logs && st.logs.length ? st.logs.join("\n") : "No training output yet.");

    if (keepPolling && running) {
      state.trainPollTimer = setTimeout(() => {
        // Don't keep polling a project the user has since switched away from.
        if (state.project && state.project.slug === polledSlug) pollTrainingStatus(true);
      }, 2000);
    }
    if (!running && state.activeTraining.some((a) => a.slug === polledSlug)) {
      refreshTrainingIndicator();
    } else if (running) {
      setTrainingIndicator([{ slug: polledSlug, name: (state.project && state.project.name) || polledSlug, status: st.status }]);
    }
  } catch (err) {
    console.warn("Training poll error:", err);
    if (keepPolling && state.project && state.project.slug === polledSlug) {
      state.trainPollTimer = setTimeout(() => pollTrainingStatus(true), 4000);
    }
  }
}

/* ========================================================================
   EVENT WIRING
   ======================================================================== */

function wireEvents() {
  wirePlinthEvents();
  wirePhaseAC1Events();
  document.querySelectorAll(".step-btn").forEach((btn) => {
    btn.onclick = () => goToStep(Number(btn.dataset.step));
  });

  $("projectSwitcher").onchange = (e) => loadProject(e.target.value);

  document.querySelectorAll("#modelFamilyGroup .seg-btn").forEach((b) => {
    b.onclick = () => setModelFamily(b.dataset.value);
  });
  document.querySelectorAll("#goalGrid .goal-card").forEach((c) => {
    c.onclick = () => setTrainingGoal(c.dataset.goal);
  });
  document.querySelectorAll("#vaeModeGroup .seg-btn").forEach((b) => {
    b.onclick = () => setVaeMode(b.dataset.value);
  });

  $("downloadCheckpointBtn").onclick = async () => {
    try {
      const res = await api("/api/models/download/checkpoint", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version_id: $("civitaiVersionId").value.trim(),
          filename: $("civitaiFilename").value.trim() || null,
        }),
      });
      pollDownload(
        res.job.job_id,
        "checkpointProgressWrap",
        "checkpointProgressText",
        "checkpointProgressPct",
        "checkpointProgressBar",
        (job) => {
          $("baseModelPath").value = job.path;
        }
      );
    } catch (err) {
      showToast(err.message);
    }
  };

  $("downloadVaeBtn").onclick = async () => {
    try {
      const res = await api("/api/models/download/vae", { method: "POST" });
      pollDownload(
        res.job.job_id,
        "vaeProgressWrap",
        "vaeProgressText",
        "vaeProgressPct",
        "vaeProgressBar",
        (job) => {
          $("customVaePath").value = job.path;
        }
      );
    } catch (err) {
      showToast(err.message);
    }
  };

  $("refreshModelsBtn").onclick = refreshLocalModels;
  $("localCheckpointSelect").onchange = (e) => {
    if (e.target.value) $("baseModelPath").value = e.target.value;
    updateStep1FamilyDetected(e.target.value);
  };
  $("localVaeSelect").onchange = (e) => {
    if (e.target.value) $("customVaePath").value = e.target.value;
    updateTrainerSetupSummary();
  };
  for (const id of ["projectName", "triggerWord", "focusNote", "baseModelPath", "customVaePath", "targetWidth", "targetHeight"]) {
    if ($(id)) {
      $(id).addEventListener("input", updateTrainerSetupSummary);
      $(id).addEventListener("change", updateTrainerSetupSummary);
    }
  }
  if ($("trainerRestartBtn")) $("trainerRestartBtn").onclick = openTrainerRestartModal;
  if ($("trainerRestartCancelBtn")) $("trainerRestartCancelBtn").onclick = closeTrainerRestartModal;
  if ($("trainerRestartOkBtn")) $("trainerRestartOkBtn").onclick = () => restartTrainerScreen();
  if ($("trainerRestartModal")) {
    $("trainerRestartModal").addEventListener("click", (e) => {
      if (e.target === $("trainerRestartModal")) closeTrainerRestartModal();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("trainerRestartModal") && !$("trainerRestartModal").classList.contains("hidden")) {
      closeTrainerRestartModal();
    }
  });
  syncTrainerRestartButton();
  updateTrainerSetupSummary();
  $("saveSetupBtn").onclick = () => saveSetup(true);

  $("targetWidth").onchange = () => updateGlobalResolution($("targetWidth").value, $("targetHeight").value);
  $("targetHeight").onchange = () => updateGlobalResolution($("targetWidth").value, $("targetHeight").value);
  $("globalFlipBtn").onclick = () => updateGlobalResolution($("targetHeight").value, $("targetWidth").value);

  // Only the Step 2 crop presets — a broader ".preset-chips .chip" selector also matched the
  // Generate resolution pills and overwrote their click handlers.
  document.querySelectorAll("#step-2 .preset-chips .chip").forEach((ch) => {
    ch.onclick = () => updateGlobalResolution(Number(ch.dataset.w), Number(ch.dataset.h));
  });

  $("browsePhotosBtn").onclick = () => $("photoUploadInput").click();
  $("photoUploadInput").onchange = (e) => {
    if (e.target.files.length) uploadPhotoFiles(e.target.files);
    e.target.value = "";
  };

  const dz = $("dropZone");
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
  dz.ondragleave = () => dz.classList.remove("dragover");
  dz.ondrop = (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files.length) uploadPhotoFiles(e.dataTransfer.files);
  };

  $("zipImportInput").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    if (!state.project) await saveSetup(false);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await uploadWithProgress(
        "/api/projects/" + encodeURIComponent(state.project.slug) + "/import-zip",
        fd,
        "zipImportProgress",
        "Uploading dataset ZIP…",
        "Processing images…"
      );
      if (res.project) {
        state.project = res.project;
        syncProjectFieldsToUi(state.project);
      } else {
        state.project.images = res.images;
      }
      state.readiness = res.readiness;
      if (res.images && res.images.length) {
        state.selectedImageId = res.images[0].id;
        state.selectedCaptionId = res.images[0].id;
      }
      renderGuideAndReadiness();
      renderPhotoGallery();
      renderCropper();
      renderCaptionGallery();
      renderCaptionInspector();
      if (state.step === 4) refreshTrainingView();
      const shaNote = res.dataset_sha256 ? " (sha256:" + res.dataset_sha256.slice(0, 8) + (res.verified === true ? " ✓" : "") + ")" : "";
      showToast("Imported " + res.imported_count + " photos and " + res.captions_count + " captions from ZIP!" + shaNote, 4500);
    } catch (err) {
      setUploadProgress("zipImportProgress", false);
      showToast("ZIP import failed: " + err.message);
    }
    e.target.value = "";
  };

  const canvas = $("cropCanvas");
  canvas.onmousedown = (e) => {
    const img = getSelectedImage();
    if (!img || !state.cropDrawRect) return;
    state.dragging = true;
    state.dragStart = { clientX: e.clientX, clientY: e.clientY, origX: img.crop.x, origY: img.crop.y };
  };
  window.addEventListener("mousemove", (e) => {
    if (!state.dragging || !state.dragStart || !state.cropDrawRect) return;
    const img = getSelectedImage();
    if (!img) return;
    const dx = (e.clientX - state.dragStart.clientX) / state.cropDrawRect.w;
    const dy = (e.clientY - state.dragStart.clientY) / state.cropDrawRect.h;
    img.crop.x = Math.max(0, Math.min(1 - img.crop.w, state.dragStart.origX + dx));
    img.crop.y = Math.max(0, Math.min(1 - img.crop.h, state.dragStart.origY + dy));
    drawCropCanvas(img);
  });
  window.addEventListener("mouseup", () => { state.dragging = false; });

  $("cropZoomSlider").oninput = (e) => {
    const img = getSelectedImage();
    if (!img) return;
    const pct = Number(e.target.value) / 100;
    const maxCrop = computeAutoCenterCropJS(img.width, img.height, img.target_width, img.target_height);
    const centerX = img.crop.x + img.crop.w / 2;
    const centerY = img.crop.y + img.crop.h / 2;
    const newW = maxCrop.w * pct;
    const newH = maxCrop.h * pct;
    img.crop.w = newW;
    img.crop.h = newH;
    img.crop.x = Math.max(0, Math.min(1 - newW, centerX - newW / 2));
    img.crop.y = Math.max(0, Math.min(1 - newH, centerY - newH / 2));
    updateUpscaleUI(img);
    drawCropCanvas(img);
  };

  $("perImageFlipBtn").onclick = () => {
    const img = getSelectedImage();
    if (!img) return;
    const tmp = img.target_width;
    img.target_width = img.target_height;
    img.target_height = tmp;
    img.crop = computeAutoCenterCropJS(img.width, img.height, img.target_width, img.target_height);
    renderPhotoGallery();
    renderCropper();
  };

  $("resetCropBtn").onclick = () => {
    const img = getSelectedImage();
    if (!img) return;
    img.crop = computeAutoCenterCropJS(img.width, img.height, img.target_width, img.target_height);
    renderCropper();
  };

  if ($("cropDeleteBtn")) {
    $("cropDeleteBtn").onclick = async () => {
      const img = getSelectedImage();
      if (!img || !state.project) return;
      const beforeImages = cropperImages();
      const curIdx = beforeImages.findIndex((i) => i.id === img.id);
      const delBtn = $("cropDeleteBtn");
      delBtn.disabled = true;
      try {
        const res = await api(
          "/api/projects/" + encodeURIComponent(state.project.slug) + "/images/" + encodeURIComponent(img.id),
          { method: "DELETE" }
        );
        state.project.images = res.images || [];
        state.readiness = res.readiness;
        if (state.project.images.length) {
          const nextIdx = Math.min(Math.max(0, curIdx), state.project.images.length - 1);
          state.selectedImageId = state.project.images[nextIdx].id;
        } else {
          state.selectedImageId = null;
        }
        renderGuideAndReadiness();
        renderPhotoGallery();
        renderCropper();
        showToast("Deleted " + (img.original_filename || "photo") + ".");
      } catch (err) {
        showToast("Delete failed: " + err.message, 4500);
        delBtn.disabled = false;
      }
    };
  }

  $("cropPrevBtn").onclick = () => stepCropper(-1);
  $("cropNextBtn").onclick = () => stepCropper(1);

  document.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    if (state.mode !== "trainer" || state.step !== 2 || e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target;
    if (t && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName))) return;
    if (!$("step-2") || !$("step-2").classList.contains("active")) return;
    if (!getSelectedImage()) return;
    e.preventDefault();
    stepCropper(e.key === "ArrowLeft" ? -1 : 1);
  });

  $("applyCropsBtn").onclick = applyAllCrops;

  $("runJoyCaptionBtn").onclick = startJoyCaption;
  $("continueToTrainBtn").onclick = () => goToStep(4);

  $("bulkActionSelect").onchange = (e) => {
    $("bulkReplaceInput").classList.toggle("hidden", e.target.value !== "find_replace");
  };

  $("applyBulkCaptionBtn").onclick = async () => {
    if (!state.project) return;
    const val = $("bulkValueInput").value.trim();
    if (!val) return showToast("Enter a tag or text to modify.");
    try {
      const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/captions/bulk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: $("bulkActionSelect").value,
          value: val,
          replace_with: $("bulkReplaceInput").value,
        }),
      });
      state.project.images = res.images;
      renderCaptionGallery();
      renderCaptionInspector();
      showToast("Updated " + res.updated_count + " captions.");
    } catch (err) {
      showToast(err.message);
    }
  };

  $("newTagInput").onkeydown = (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const tag = e.target.value.trim();
    const img = ((state.project && state.project.images) || []).find((i) => i.id === state.selectedCaptionId);
    if (!tag || !img) return;
    img.caption_tags = img.caption_tags || [];
    img.caption_tags.push(tag);
    e.target.value = "";
    renderTagChips(img);
  };

  $("saveCaptionBtn").onclick = async () => {
    try {
      await saveCaptionInspectorEdits();
    } catch (err) {
      showToast(err.message);
    }
  };

  if ($("captionPrevBtn")) $("captionPrevBtn").onclick = () => stepCaptionInspector(-1);
  if ($("captionNextBtn")) $("captionNextBtn").onclick = () => stepCaptionInspector(1);
  if ($("tagsOnlyCaptionsToggle")) {
    $("tagsOnlyCaptionsToggle").onchange = (e) => applyTagsOnlyCaptionMode(e.target.checked);
  }

  document.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    if (state.mode !== "trainer" || state.step !== 3 || e.altKey || e.ctrlKey || e.metaKey) return;
    if (state.lightbox) return;
    const t = e.target;
    if (t && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName))) return;
    if (!$("step-3") || !$("step-3").classList.contains("active")) return;
    if (!getCaptionInspectorImage()) return;
    e.preventDefault();
    stepCaptionInspector(e.key === "ArrowLeft" ? -1 : 1);
  });

  $("toggleAdvancedBtn").onclick = () => {
    $("advancedDrawer").classList.toggle("hidden");
    const isOpen = !$("advancedDrawer").classList.contains("hidden");
    $("toggleAdvancedBtn").setAttribute("aria-expanded", String(isOpen));
  };

  if ($("advTrainingRoutine")) {
    $("advTrainingRoutine").addEventListener("change", () => {
      updateTrainingRoutineHint();
      if (state.project) {
        state.project.training_overrides = Object.assign({}, state.project.training_overrides || {}, {
          training_routine: $("advTrainingRoutine").value || "auto",
        });
      }
    });
    updateTrainingRoutineHint();
  }

  $("applyOverridesBtn").onclick = async () => {
    if (!state.project) return;
    try {
      const ov = readAdvancedOverrides();
      const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(ov),
      });
      state.project.training_overrides = res.overrides || ov;
      state.plan = res.plan;
      renderTrainingPlan(res.plan);
      showToast("Training plan recalculated.");
    } catch (err) {
      showToast(err.message);
    }
  };

  $("savePromptsBtn").onclick = async () => {
    if (!state.project) return;
    const prompts = collectSamplePromptLines();
    try {
      const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/sample-prompts", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompts }),
      });
      state.project.sample_prompts = res.prompts;
      showToast("Preview prompts saved.");
    } catch (err) {
      showToast(err.message);
    }
  };

  $("startTrainingBtn").onclick = async () => {
    if (!state.project) return showToast("Save project setup first.");
    const prompts = collectSamplePromptLines();
    try {
      await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          overrides: readAdvancedOverrides(),
          sample_prompts: prompts,
          training_engine: "native",
          dry_run: false,
        }),
      });
      showToast("Plinth Native training started!");
      pollTrainingStatus(true);
    } catch (err) {
      showToast("Cannot start training: " + err.message, 5000);
    }
  };

  $("stopTrainingBtn").onclick = async () => {
    if (!state.project) return;
    const isForce = $("stopTrainingBtn").textContent.includes("Force");
    try {
      await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/stop", { method: "POST" });
      showToast(
        isForce
          ? "Force-stopping training immediately…"
          : "Stopping training cleanly — already-saved epochs are preserved."
      );
      pollTrainingStatus(true);
    } catch (err) {
      showToast(err.message);
    }
  };
}



/* ========================================================================
   INCREMENTAL SAMPLES (NO FLASH) & SMART TRAINING LOG DRAWER
   ======================================================================== */

function renderSampleGalleryIncremental(slug, samples, recommendedBestEpoch) {
  const samplesEl = $("samplesGrid");
  if (!samplesEl) return;

  if (samplesEl.dataset.projectSlug !== slug) {
    samplesEl.innerHTML = "";
    samplesEl.dataset.projectSlug = slug;
  }

  if (!samples || !samples.length) {
    if (!samplesEl.querySelector(".empty-state")) {
      samplesEl.innerHTML = '<div class="empty-state">Preview renders appear automatically after each epoch.</div>';
    }
    return;
  }

  const emptyEl = samplesEl.querySelector(".empty-state");
  if (emptyEl) emptyEl.remove();

  const incomingKeys = new Set();
  const existingMap = new Map();
  samplesEl.querySelectorAll(".sample-card[data-sample-key]").forEach((card) => {
    existingMap.set(card.dataset.sampleKey, card);
  });

  samples.forEach((s) => {
    const key = s.filename + ":" + Math.floor(s.mtime || 0);
    incomingKeys.add(key);
    if (existingMap.has(key)) return; // Already rendered — do not rebuild or flash!

    const card = document.createElement("div");
    card.className = "sample-card";
    card.dataset.sampleKey = key;
    card.dataset.filename = s.filename;
    card.title = "Click to view full screen";
    card.tabIndex = 0;
    card.onclick = () => openLightbox("training", trainingSampleCards().indexOf(card));
    card.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        card.click();
      }
    };

    const img = document.createElement("img");
    img.src =
      "/api/projects/" +
      encodeURIComponent(slug) +
      "/samples/" +
      encodeURIComponent(s.filename) +
      "?t=" +
      Math.floor(s.mtime || 0);
    img.alt = s.filename;
    img.loading = "lazy";

    const label = document.createElement("span");
    label.textContent = s.filename;

    card.appendChild(img);
    const epMatch = String(s.filename || "").match(/(?:^|[_-])e(\d+)(?:[_.-]|$)/i) || String(s.filename || "").match(/epoch[_-]?(\d+)/i);
    const epNum = epMatch ? Number(epMatch[1]) : null;
    if (recommendedBestEpoch != null && epNum !== null && Number(recommendedBestEpoch) === epNum) {
      const bestPill = document.createElement("span");
      bestPill.className = "sample-best-badge";
      bestPill.textContent = "★ Best match";
      card.appendChild(bestPill);
    }
    if (window.PlinthPrefs && typeof window.PlinthPrefs.createRatePair === "function") {
      const sampleRef = "/api/projects/" + encodeURIComponent(slug) + "/samples/" + encodeURIComponent(s.filename);
      card.appendChild(window.PlinthPrefs.createRatePair({
        imageRef: sampleRef,
        source: "train_preview",
        overlay: true,
        preventDefault: true,
        params: {
          prompt: (state.project && Array.isArray(state.project.sample_prompts) && state.project.sample_prompts[0]) || "",
          checkpoint: (state.project && state.project.base_model_path) || "",
          epoch: epNum,
        },
      }));
    }
    card.appendChild(label);
    samplesEl.appendChild(card);
  });

  existingMap.forEach((card, key) => {
    if (!incomingKeys.has(key)) card.remove();
  });
}

function updateLogFollowBadge() {
  const badge = $("logAutoFollowStatus");
  if (!badge) return;
  if (state.logAutoFollow) {
    badge.textContent = "Auto-following";
    badge.className = "badge emerald";
  } else {
    badge.textContent = "Paused (scrolled up)";
    badge.className = "badge amber";
  }
}

function updateTrainingLogOutput(text) {
  const pre = $("rawLogOutput");
  if (!pre) return;
  if (pre.textContent !== text) {
    pre.textContent = text;
  }
  if (state.logAutoFollow) {
    pre.scrollTop = pre.scrollHeight;
  }
}

/* ========================================================================
   PROMPT WEIGHT KEYBOARD SHORTCUTS (Ctrl/Cmd+Up/Down & Ctrl/Cmd+Enter)
   ======================================================================== */

function adjustPromptWeight(textarea, delta) {
  if (!textarea) return;
  const val = textarea.value;
  let start = textarea.selectionStart;
  let end = textarea.selectionEnd;

  // If no selection, expand to current word/phrase around cursor
  if (start === end) {
    let s = start;
    let e = end;
    while (s > 0 && !/[,\n]/.test(val[s - 1])) s--;
    while (e < val.length && !/[,\n]/.test(val[e])) e++;
    while (s < e && /\s/.test(val[s])) s++;
    while (e > s && /\s/.test(val[e - 1])) e--;
    start = s;
    end = e;
  }
  if (start >= end) return;

  // If selection is directly inside an existing (phrase:weight) wrapper, include the wrapper
  let sel = val.slice(start, end);
  if (start > 0 && val[start - 1] === "(") {
    const after = val.slice(end);
    const closeMatch = after.match(/^:([+-]?\d*(?:\.\d+)?)\)/);
    if (closeMatch) {
      start -= 1;
      end += closeMatch[0].length;
      sel = val.slice(start, end);
    }
  }

  let inner = sel;
  let weight = 1.0;
  const wrapped = sel.match(/^\((.+):([+-]?\d*(?:\.\d+)?)\)$/);
  if (wrapped) {
    inner = wrapped[1];
    const parsed = parseFloat(wrapped[2]);
    if (!Number.isNaN(parsed)) weight = parsed;
  }

  const nextWeight = Math.max(0.1, Math.min(3.0, Math.round((weight + delta) * 10) / 10));
  const replacement = Math.abs(nextWeight - 1.0) < 1e-6 ? inner : "(" + inner + ":" + nextWeight.toFixed(1) + ")";

  textarea.value = val.slice(0, start) + replacement + val.slice(end);
  textarea.focus();
  textarea.setSelectionRange(start, start + replacement.length);
}

function attachPromptShortcuts(textarea) {
  if (!textarea) return;
  textarea.addEventListener("keydown", (e) => {
    const mod = e.ctrlKey || e.metaKey;
    if (!mod) return;
    // Ctrl/Cmd+Enter is handled by the document-level Generate shortcut below (avoids double-firing).
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      adjustPromptWeight(textarea, e.key === "ArrowUp" ? 0.1 : -0.1);
    }
  });
}

// Global Ctrl/Cmd+Enter: trigger Generate from anywhere on the Generate tab.
function isGenerateOverlayOpen() {
  if (state.lightbox) return true;
  return Array.from(document.querySelectorAll('[aria-modal="true"], [role="dialog"]')).some(
    (el) => {
      // Note: offsetParent is always null for position:fixed overlays, so check computed style instead.
      if (el.classList.contains("hidden")) return false;
      const cs = window.getComputedStyle(el);
      return cs.display !== "none" && cs.visibility !== "hidden" && el.getClientRects().length > 0;
    }
  );
}

document.addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey) || e.key !== "Enter" || e.altKey || e.shiftKey) return;
  if (state.mode !== "generate") return;
  const view = $("view-generate");
  if (!view || !view.classList.contains("active")) return;
  if (isGenerateOverlayOpen()) return;
  const btn = $("genRunBtn");
  if (!btn || btn.disabled || state.genGenerating) return;
  e.preventDefault();
  runForgeGenerate();
});

/* ========================================================================
   GENERATE STUDIO (FORGE NEO OVERLAY)
   ======================================================================== */

function populateSelectOptions(selectEl, items, currentVal) {
  if (!selectEl || !Array.isArray(items) || !items.length) return;
  const prev = currentVal || selectEl.value;
  selectEl.innerHTML = "";
  const normalized = items.map((item) =>
    typeof item === "string" ? { value: item, label: item } : item
  );
  normalized.forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item.value;
    opt.textContent = item.label;
    selectEl.appendChild(opt);
  });
  if (prev && normalized.some((i) => i.value === prev)) {
    selectEl.value = prev;
  }
}

function syncActiveModelState() {
  const ckpt = $("genModelSelect") ? $("genModelSelect").value : "";
  const vae = $("genVaeSelect") ? $("genVaeSelect").value : "";
  const mods = Array.isArray(state.genExtraModules)
    ? state.genExtraModules.map((m) => m.filename || m.name).filter(Boolean)
    : [];
  fetch("/api/engine/active-state", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ checkpoint: ckpt, vae, modules: mods }),
  }).catch(() => {});
}

async function refreshForgeState() {
  state.activeEngine = "native";
  const nativeBadge = $("nativeStatusBadge");
  try {
    const [data, st] = await Promise.all([
      api("/api/engine/models"),
      api("/api/engine/status").catch(() => null),
    ]);

    // Checkpoints
    const modelSel = $("genModelSelect");
    if (modelSel) {
      const prev = modelSel.value;
      const ckpts = Array.isArray(data.checkpoints) ? data.checkpoints : [];
      modelSel.innerHTML = "";
      state.genCheckpointFamilies = {};
      if (!ckpts.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No local checkpoints found";
        modelSel.appendChild(opt);
      } else {
        ckpts.forEach((m) => {
          const key = m.filename || m.title;
          state.genCheckpointFamilies[key] = m.model_family || detectClientModelFamily(key);
          const opt = document.createElement("option");
          opt.value = key;
          opt.textContent = key;
          modelSel.appendChild(opt);
        });
        if (prev && Array.from(modelSel.options).some((o) => o.value === prev)) {
          modelSel.value = prev;
        }
      }
      updateGenFamilyBadge();
    }

    // LoRAs (with saved trigger words & recommended weights)
    const loras = Array.isArray(data.loras) ? data.loras : [];
    cacheForgeLoraMeta(loras);
    const loraSel = $("genLoraSelect");
    if (loraSel) {
      const prevL = loraSel.value;
      loraSel.innerHTML = '<option value="">Select a LoRA to add…</option>';
      loras.forEach((l) => {
        const opt = document.createElement("option");
        opt.value = l.name;
        opt.textContent = l.source === "project"
          ? "[Project: " + (l.project_name || "Epoch") + "] " + l.name
          : l.name;
        loraSel.appendChild(opt);
      });
      if (prevL && Array.from(loraSel.options).some((o) => o.value === prevL)) {
        loraSel.value = prevL;
      }
    }

    // VAEs
    const vaeSel = $("genVaeSelect");
    if (vaeSel && Array.isArray(data.vaes) && data.vaes.length) {
      const prevV = vaeSel.value || "Automatic";
      vaeSel.innerHTML = "";
      data.vaes.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.model_name;
        opt.textContent = v.label || v.model_name;
        vaeSel.appendChild(opt);
      });
      if (Array.from(vaeSel.options).some((o) => o.value === prevV)) {
        vaeSel.value = prevV;
      }
    }

    // Extra VAE / Text Encoder modules
    populateExtraModulesSelect(Array.isArray(data.modules) ? data.modules : []);

    // Samplers, Schedulers (Automatic default), Upscalers (None default)
    if (Array.isArray(data.samplers) && data.samplers.length) {
      populateSelectOptions($("genSamplerSelect"), data.samplers, $("genSamplerSelect").value || "Euler a");
    }
    if (Array.isArray(data.schedulers) && data.schedulers.length) {
      populateSelectOptions($("genSchedulerSelect"), data.schedulers, $("genSchedulerSelect").value || "Automatic");
    }
    if (Array.isArray(data.upscalers) && data.upscalers.length) {
      populateSelectOptions($("genHrUpscaler"), data.upscalers, $("genHrUpscaler").value || "None");
    }

    const ns = (st && st.native) || {};
    if (nativeBadge) {
      if (ns.loaded_checkpoint_name) {
        nativeBadge.textContent = "Loaded: " + ns.loaded_checkpoint_name;
        nativeBadge.className = "badge emerald";
      } else {
        nativeBadge.textContent = ns.running ? "Plinth Native · Idle" : "Plinth Native · Ready";
        nativeBadge.className = "badge cobalt";
      }
    }
    syncActiveModelState();
  } catch (err) {
    if (nativeBadge) {
      nativeBadge.textContent = "Plinth Native · Offline";
      nativeBadge.className = "badge amber";
    }
  }
}

// Surface LoRA load warnings recorded by the native worker (e.g. a LoRA file that could not be found).
function showLoraNotes(info) {
  const notes = info && Array.isArray(info.notes) ? info.notes : [];
  notes.forEach((n) => {
    if (n && /LoRA/i.test(String(n)) && /NOT loaded|not found/i.test(String(n))) {
      showToast("Warning: " + n, 9000);
    }
  });
}

// Send the exact file path (when known) so the backend loads that file and never a same-named copy.
function loraPayloadEntry(l) {
  const entry = { name: l.name, weight: Number(l.weight) };
  const meta = (state.loraMetaByName && state.loraMetaByName[String(l.name || "").toLowerCase()]) || null;
  const path = l.path || (meta && meta.path) || "";
  if (path) entry.path = path;
  return entry;
}

function lookupLoraPath(name) {
  const meta = (state.loraMetaByName && state.loraMetaByName[String(name || "").toLowerCase()]) || null;
  return (meta && meta.path) || "";
}

function cacheForgeLoraMeta(loras) {
  if (!state.loraMetaByName) state.loraMetaByName = {};
  (loras || []).forEach((l) => {
    if (!l || !l.name) return;
    state.loraMetaByName[String(l.name).toLowerCase()] = {
      trigger_words: Array.isArray(l.trigger_words) ? l.trigger_words : [],
      recommended_weight: typeof l.recommended_weight === "number" ? l.recommended_weight : null,
      base_model: l.base_model || "",
      path: l.path || "",
    };
  });
}

function appendTriggerWordsToPrompt(words) {
  const promptEl = $("genPrompt");
  if (!promptEl || !Array.isArray(words) || !words.length) return;
  const current = promptEl.value || "";
  const lower = current.toLowerCase();
  const toAdd = words.filter((w) => w && !lower.includes(String(w).toLowerCase()));
  if (!toAdd.length) {
    showToast("Trigger words are already in your prompt.");
    return;
  }
  const sep = current.trim() ? (current.trim().endsWith(",") ? " " : ", ") : "";
  promptEl.value = current.trim() + sep + toAdd.join(", ");
  promptEl.dispatchEvent(new Event("input", { bubbles: true }));
  showToast("Added trigger words: " + toAdd.join(", "));
}

async function loadForgeLorasOnly() {
  return refreshForgeState();
}

function renderActiveLoraChips() {
  const wrap = $("genActiveLoras");
  if (!wrap) return;
  wrap.innerHTML = "";
  state.genLoras.forEach((lora, idx) => {
    const row = document.createElement("div");
    row.className = "lora-chip-row";

    const name = document.createElement("span");
    name.className = "lora-chip-name";
    name.title = lora.name;
    name.textContent = lora.name;

    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "lora-chip-slider";
    slider.min = "0";
    slider.max = "2";
    slider.step = "0.05";
    slider.value = String(lora.weight);

    const weightInput = document.createElement("input");
    weightInput.type = "number";
    weightInput.className = "lora-chip-weight-input";
    weightInput.step = "0.05";
    weightInput.inputMode = "decimal";
    weightInput.value = Number(lora.weight).toFixed(2);
    weightInput.title = "LoRA weight — type a value (e.g. 0.75, -0.5, 1.25)";
    weightInput.setAttribute("aria-label", "Weight for " + lora.name);

    const sliderMin = Math.min(-2, Number(lora.weight) || 0);
    const sliderMax = Math.max(2, Number(lora.weight) || 0);
    slider.min = String(sliderMin);
    slider.max = String(sliderMax);
    slider.value = String(lora.weight);

    const syncSliderTo = (n) => {
      if (n < Number(slider.min)) slider.min = String(n);
      if (n > Number(slider.max)) slider.max = String(n);
      slider.value = String(n);
    };

    slider.oninput = (e) => {
      lora.weight = Number(e.target.value);
      weightInput.value = lora.weight.toFixed(2);
    };

    // While typing, update state + slider only when the text is a complete number,
    // and never rewrite the input, so partial entries ("-", "0.", "1.2") aren't fought.
    weightInput.oninput = () => {
      const raw = weightInput.value.trim();
      if (raw === "" || raw === "-" || raw === "." || raw === "-." || /[.]$/.test(raw)) return;
      const n = Number(raw);
      if (!Number.isFinite(n)) return;
      lora.weight = n;
      syncSliderTo(n);
    };

    const commitWeightInput = () => {
      const raw = weightInput.value.trim();
      let n = Number(raw);
      if (raw === "" || !Number.isFinite(n)) n = Number(lora.weight);
      if (!Number.isFinite(n)) n = 1;
      n = Math.round(n * 1000) / 1000;
      lora.weight = n;
      syncSliderTo(n);
      weightInput.value = n.toFixed(2);
    };
    weightInput.onblur = commitWeightInput;
    weightInput.onkeydown = (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        commitWeightInput();
      }
    };
    weightInput.onchange = () => {
      const n = Number(weightInput.value);
      if (weightInput.value.trim() !== "" && Number.isFinite(n)) {
        lora.weight = n;
        syncSliderTo(n);
      }
    };

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "lora-chip-remove";
    removeBtn.title = "Remove LoRA";
    removeBtn.textContent = "×";
    removeBtn.onclick = () => {
      state.genLoras.splice(idx, 1);
      renderActiveLoraChips();
    };

    row.appendChild(name);
    const meta = (state.loraMetaByName && state.loraMetaByName[String(lora.name || "").toLowerCase()]) || null;
    const triggers = (lora.trigger_words && lora.trigger_words.length)
      ? lora.trigger_words
      : (meta && meta.trigger_words ? meta.trigger_words : []);
    if (triggers.length > 0) {
      const trigBtn = document.createElement("button");
      trigBtn.type = "button";
      trigBtn.className = "lora-chip-triggers-btn";
      trigBtn.textContent = "+ Triggers";
      trigBtn.title = "Insert saved trigger words: " + triggers.join(", ");
      trigBtn.onclick = () => appendTriggerWordsToPrompt(triggers);
      row.appendChild(trigBtn);
    }
    row.appendChild(slider);
    row.appendChild(weightInput);
    row.appendChild(removeBtn);
    wrap.appendChild(row);
  });
}

function formatLoraWeight(w) {
  const n = Number(w);
  if (!Number.isFinite(n)) return "1";
  // Clean weight text like Forge's extra-networks UI: 0.8 not 0.80, 1 not 1.00.
  return String(Math.round(n * 1000) / 1000);
}

function buildEffectivePrompt(basePrompt, loras) {
  // Forge's extra-networks UI appends " <lora:name:weight>" separated by a space (no comma),
  // so the CLIP token layout matches what the same prompt produces in the Forge UI.
  let prompt = (basePrompt || "").trim();
  (loras || []).forEach((l) => {
    const tag = "<lora:" + l.name + ":" + formatLoraWeight(l.weight) + ">";
    if (!prompt.toLowerCase().includes("<lora:" + String(l.name).toLowerCase() + ":")) {
      prompt = prompt ? prompt + " " + tag : tag;
    }
  });
  return prompt;
}

function readHrCfgInput() {
  const el = $("genHrCfg");
  if (!el) return 0;
  const n = numberOr(el.value, 0);
  return n > 0 ? n : 0;
}

function readGeneratePayload(overrides = {}) {
  const enableHr = overrides.enable_hr !== undefined ? overrides.enable_hr : $("genEnableHr").checked;
  const prompt = overrides.prompt !== undefined
    ? overrides.prompt
    : buildEffectivePrompt($("genPrompt").value, state.genLoras);

  const payload = {
    prompt,
    negative_prompt: $("genNegPrompt").value.trim(),
    sampler_name: $("genSamplerSelect").value || "Euler a",
    scheduler: $("genSchedulerSelect").value || "Automatic",
    width: snapGenDim($("genWidth").value, 832),
    height: snapGenDim($("genHeight").value, 1152),
    steps: Math.max(1, Math.round(numberOr($("genSteps").value, 28))),
    cfg_scale: Math.max(1, numberOr($("genCfg").value, 6.5)),
    batch_size: 1,
    n_iter: overrides.n_iter !== undefined ? overrides.n_iter : Math.max(1, Math.min(8, Number($("genBatchCount").value) || 1)),
    seed: overrides.seed !== undefined ? overrides.seed : readSeedInput(),
    enable_hr: Boolean(enableHr),
    model_preset: state.genModelPreset || "sdxl",
  };
  if (enableHr) {
    payload.hr_upscaler = $("genHrUpscaler").value || "None";
    payload.hr_scale = numberOr($("genHrScale").value, 1.5);
    // 0 = "use the same number of steps as the first pass" in Forge — must not become 12.
    payload.hr_second_pass_steps = Math.max(0, Math.round(numberOr($("genHrSteps").value, 0)));
    payload.denoising_strength = numberOr($("genHrDenoising").value, 0.35);
    // Forge Neo requires a list here when enable_hr is true (None crashes the hires pass).
    payload.hr_additional_modules = ["Use same choices"];
    const hrCfg = readHrCfgInput();
    if (hrCfg > 0) payload.hr_cfg = hrCfg;
  }
  if (state.genModelPreset === "flux" && $("genDistilledCfg")) {
    payload.distilled_cfg_scale = numberOr($("genDistilledCfg").value, 3.5);
  }
  if ($("genTorchCompile")) {
    payload.torch_compile = Boolean($("genTorchCompile").checked);
  }
  const overrideSettings = {};
  const clipSkip = $("genClipSkip") ? $("genClipSkip").value : "2";
  if (clipSkip && clipSkip !== "auto") overrideSettings.CLIP_stop_at_last_layers = Number(clipSkip);
  const vae = $("genVaeSelect") ? $("genVaeSelect").value : "Automatic";
  if (vae && vae !== "Automatic") overrideSettings.sd_vae = vae;
  if (Array.isArray(state.genExtraModules) && state.genExtraModules.length) {
    const modNames = state.genExtraModules.map((m) => m.filename || m.name).filter(Boolean);
    if (vae && vae !== "Automatic" && vae !== "None" && !modNames.includes(vae)) {
      modNames.unshift(vae);
    }
    if (modNames.length) overrideSettings.forge_additional_modules = modNames;
  }
  if (Object.keys(overrideSettings).length) {
    payload.override_settings = overrideSettings;
    payload.override_settings_restore_afterwards = true;
  }
  return payload;
}

function readSeedInput() {
  const raw = String($("genSeed").value || "").trim();
  if (raw === "") return -1;
  const n = Math.trunc(Number(raw));
  return Number.isFinite(n) ? n : -1;
}

function resolveUsedSeed(info, index, fallback) {
  const candidates = [];
  if (info && Array.isArray(info.all_seeds)) candidates.push(info.all_seeds[index], info.all_seeds[0]);
  if (info) candidates.push(info.seed);
  candidates.push(fallback);
  for (const c of candidates) {
    if (c === undefined || c === null || c === "") continue;
    const n = Number(c);
    if (Number.isFinite(n) && n >= 0) return Math.trunc(n);
  }
  return -1;
}

function flashSeedButton(btn) {
  if (!btn) return;
  btn.classList.add("flash");
  clearTimeout(btn._flashTimer);
  btn._flashTimer = setTimeout(() => btn.classList.remove("flash"), 900);
}

function updateLiveOutputBoxPreview(src, labelText) {
  const gallery = $("genGallery");
  if (!gallery) return;
  let card = $("genLiveOutputCard");
  if (!card) {
    const empty = gallery.querySelector(".empty-state");
    if (empty) empty.remove();
    card = document.createElement("div");
    card.id = "genLiveOutputCard";
    card.className = "gen-card gen-live-output-card";
    card.innerHTML =
      '<div class="gen-card-img-wrap">' +
        '<img id="genLiveOutputImg" alt="Live denoising preview" />' +
        '<span class="gen-live-output-badge" id="genLiveOutputBadge">Live Preview</span>' +
      '</div>';
    gallery.prepend(card);
  }
  const img = $("genLiveOutputImg");
  if (img && img.src !== src) img.src = src;
  const badge = $("genLiveOutputBadge");
  if (badge) badge.textContent = labelText || "Live Preview";
}

function clearLiveOutputBoxPreview() {
  const card = $("genLiveOutputCard");
  if (!card) return;
  const img = card.querySelector("img");
  if (img) img.removeAttribute("src");
  card.remove();
}

function startForgeProgressPolling() {
  clearTimeout(state.genProgressTimer);
  const isNative = state.activeEngine === "native";
  const pollUrl = isNative ? "/api/native/progress" : "/api/forge/progress";
  const poll = async () => {
    if (!state.genGenerating) return;
    try {
      const p = await api(pollUrl);
      const pct = Math.round((Number(p.progress) || 0) * 100);
      $("genTopProgressWrap").classList.remove("hidden");
      $("genProgressPct").textContent = pct + "%";
      $("genProgressBar").style.width = pct + "%";
      const phase = p.phase && p.phase !== "idle" ? ("[" + p.phase + "] ") : "";
      const stepInfo = p.state && p.state.sampling_steps
        ? phase + "Step " + (p.state.sampling_step || 0) + " / " + p.state.sampling_steps
        : (p.message || "Generating…");
      $("genProgressText").textContent = stepInfo;
      const previewWrap = $("genLivePreviewWrap");
      if (previewWrap) previewWrap.classList.add("hidden");
      if (p.current_image) {
        const src = String(p.current_image).startsWith("data:")
          ? p.current_image
          : "data:image/jpeg;base64," + p.current_image;
        updateLiveOutputBoxPreview(src, stepInfo + " (" + pct + "%)");
      }
    } catch {
      // ignore transient progress poll errors
    }
    if (state.genGenerating) {
      state.genProgressTimer = setTimeout(poll, 450);
    }
  };
  state.genProgressTimer = setTimeout(poll, 350);
}

function applyGenProgressSnapshot(p) {
  if (!p) return;
  const pct = Math.round((Number(p.progress) || 0) * 100);
  $("genTopProgressWrap").classList.remove("hidden");
  $("genProgressPct").textContent = pct + "%";
  $("genProgressBar").style.width = pct + "%";
  const phase = p.phase && p.phase !== "idle" ? ("[" + p.phase + "] ") : "";
  const stepInfo = p.state && p.state.sampling_steps
    ? phase + "Step " + (p.state.sampling_step || 0) + " / " + p.state.sampling_steps
    : (p.message || "Generating…");
  $("genProgressText").textContent = stepInfo;
  const previewWrap = $("genLivePreviewWrap");
  if (previewWrap) previewWrap.classList.add("hidden");
  if (p.current_image) {
    const src = String(p.current_image).startsWith("data:")
      ? p.current_image
      : "data:image/jpeg;base64," + p.current_image;
    updateLiveOutputBoxPreview(src, stepInfo + " (" + pct + "%)");
  }
}

async function runNativeGenerationJob(startUrl, payload, opts = {}) {
  const signal = opts.signal || null;
  const onProgress = typeof opts.onProgress === "function" ? opts.onProgress : null;
  const started = await api(startUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  const jobId = started && started.job_id;
  if (!jobId) {
    throw new Error("Server did not return a generation job ID.");
  }
  state.genActiveJobId = jobId;

  const sleep = (ms) => new Promise((resolve, reject) => {
    if (signal && signal.aborted) {
      const e = new Error("Aborted");
      e.name = "AbortError";
      reject(e);
      return;
    }
    const timer = setTimeout(() => {
      if (signal) signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      const e = new Error("Aborted");
      e.name = "AbortError";
      reject(e);
    };
    if (signal) signal.addEventListener("abort", onAbort, { once: true });
  });

  let consecutiveErrors = 0;
  try {
    while (true) {
      if (signal && signal.aborted) {
        const e = new Error("Aborted");
        e.name = "AbortError";
        throw e;
      }
      let job = null;
      try {
        job = await api("/api/native/jobs/" + encodeURIComponent(jobId), { signal });
        consecutiveErrors = 0;
      } catch (pollErr) {
        if (pollErr && pollErr.name === "AbortError") throw pollErr;
        consecutiveErrors += 1;
        if (consecutiveErrors >= 8) {
          throw pollErr;
        }
        await sleep(750);
        continue;
      }

      if (job.status === "queued" || job.status === "running") {
        if (onProgress && job.progress_info) {
          onProgress(job.progress_info, job);
        }
        await sleep(450);
        continue;
      }
      if (job.status === "completed") {
        return job.result || {};
      }
      if (job.status === "cancelled" || job.cancelled) {
        return { cancelled: true, message: job.message || "Generation cancelled." };
      }
      throw new Error(job.error || job.message || "Plinth Native generation failed.");
    }
  } finally {
    if (state.genActiveJobId === jobId) {
      state.genActiveJobId = null;
    }
  }
}

async function runForgeGenerate(customPayload = null, labelPrefix = "") {
  if (state.genGenerating) return;
  const payload = customPayload || readGeneratePayload();
  state.genGenerating = true;
  clearTimeout(state.genStopSafetyTimer);
  const controller = new AbortController();
  state.genAbortController = controller;
  $("genRunBtn").disabled = true;
  $("genRunBtn").textContent = labelPrefix ? labelPrefix + "…" : "Generating…";
  $("genInterruptBtn").disabled = false;
  $("genInterruptBtn").textContent = "Stop";
  $("genInterruptBtn").classList.remove("hidden");
  $("genTopProgressWrap").classList.remove("hidden");
  $("genProgressText").textContent = labelPrefix || "Starting generation…";
  $("genProgressPct").textContent = "0%";
  $("genProgressBar").style.width = "0%";

  const isNative = state.activeEngine === "native";
  if (!isNative) {
    startForgeProgressPolling();
  }
  if (isNative) {
    payload.checkpoint = $("genModelSelect") ? $("genModelSelect").value : "";
    payload.vae = $("genVaeSelect") ? $("genVaeSelect").value : "";
    payload.modules = Array.isArray(state.genExtraModules)
      ? state.genExtraModules.map((m) => m.filename || m.name).filter(Boolean)
      : [];
    payload.loras = Array.isArray(state.genLoras) ? state.genLoras.map(loraPayloadEntry) : [];
    const csRaw = $("genClipSkip") ? $("genClipSkip").value : "auto";
    payload.clip_skip = (csRaw && csRaw !== "auto") ? (Number(csRaw) || 1) : "auto";
    payload.enable_face_detailer = Boolean($("genEnableFaceDetailer") && $("genEnableFaceDetailer").checked);
    payload.face_denoise = $("genFaceDenoise") ? Number($("genFaceDenoise").value || 0.4) : 0.4;
    payload.face_steps = $("genFaceSteps") ? Number($("genFaceSteps").value || 16) : 16;
    payload.face_padding = $("genFacePadding") ? Number($("genFacePadding").value || 48) : 48;
    payload.face_max_faces = $("genFaceMaxFaces") ? Number($("genFaceMaxFaces").value || 3) : 3;
    payload.improve_while_generating = Boolean($("genImproveWhileGenerating") && $("genImproveWhileGenerating").checked);
  }
  const previewWrapInit = $("genLivePreviewWrap");
  if (previewWrapInit) previewWrapInit.classList.add("hidden");

  try {
    const res = isNative
      ? await runNativeGenerationJob("/api/native/txt2img/jobs", payload, {
          signal: controller.signal,
          onProgress: (prog) => applyGenProgressSnapshot(prog),
        })
      : await api("/api/forge/txt2img", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });

    if (res && res.cancelled) {
      showToast("Generation stopped.");
      return;
    }

    const images = res.images || [];
    const info = res.parsed_info || {};
    const allSeeds = Array.isArray(info.all_seeds) ? info.all_seeds : [];

    const galleryMeta = Array.isArray(res.gallery) ? res.gallery : [];
    // Release any previous blob URLs and keep ONLY the latest single image in Single Generate
    (state.genGallery || []).forEach((oldItem) => {
      if (oldItem && typeof oldItem.dataUrl === "string" && oldItem.dataUrl.startsWith("blob:")) {
        try { URL.revokeObjectURL(oldItem.dataUrl); } catch {}
      }
    });
    if (images.length > 0) {
      const lastIdx = images.length - 1;
      const b64 = images[lastIdx];
      const usedSeed = resolveUsedSeed(info, lastIdx, payload.seed);
      if (usedSeed >= 0) state.genLastSeed = usedSeed;
      const meta = galleryMeta[lastIdx] || {};
      const dataUrl = b64.startsWith("data:") ? b64 : "data:image/png;base64," + b64;
      const isHires = Boolean(payload.enable_hr);
      state.genGallery = [{
        id: "gen_" + Date.now() + "_" + lastIdx,
        dataUrl: meta.url || dataUrl,
        origDataUrl: !isHires ? (meta.url || dataUrl) : null,
        filename: meta.filename || clientFallbackFilename(usedSeed, isHires),
        width: meta.width || null,
        height: meta.height || null,
        origWidth: Number(payload.width) || meta.width || null,
        origHeight: Number(payload.height) || meta.height || null,
        seed: usedSeed,
        isHires,
        params: { ...payload, seed: usedSeed, n_iter: 1 },
        label: labelPrefix || (isHires ? "Hires Fix" : "Generated"),
        hiresBusy: false,
        hiresStatus: "",
        hiresProgress: 0,
      }];
    }

    renderGenGallery();
    showToast("Generated " + images.length + " image" + (images.length === 1 ? "" : "s") + ".");
    showLoraNotes(info);
  } catch (err) {
    if (err && (err.name === "AbortError" || /cancelled|aborted/i.test(String(err.message || "")))) {
      showToast("Generation stopped.");
    } else {
      showToast("Generation failed: " + err.message, 6000);
    }
  } finally {
    clearTimeout(state.genStopSafetyTimer);
    state.genStopSafetyTimer = null;
    if (state.genAbortController === controller) {
      state.genAbortController = null;
    }
    state.genGenerating = false;
    clearTimeout(state.genProgressTimer);
    clearLiveOutputBoxPreview();
    $("genRunBtn").disabled = false;
    $("genRunBtn").textContent = "Generate";
    $("genInterruptBtn").disabled = false;
    $("genInterruptBtn").textContent = "Stop";
    $("genInterruptBtn").classList.add("hidden");
    $("genTopProgressWrap").classList.add("hidden");
  }
}

function clientFallbackFilename(seed, hires) {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = d.getFullYear() + pad(d.getMonth() + 1) + pad(d.getDate()) + "-" + pad(d.getHours()) + pad(d.getMinutes()) + pad(d.getSeconds());
  const id = Math.random().toString(36).slice(2, 6).padEnd(4, "0");
  const seedPart = Number.isFinite(Number(seed)) ? String(Math.trunc(Number(seed))) : "0";
  return "plinth_" + stamp + "_" + seedPart + (hires ? "_hr" : "") + "_" + id + ".png";
}

function roundTo8(n) {
  return Math.max(8, Math.floor(Number(n) / 8 + 0.5) * 8);
}

function readImageDimensions(src) {
  return new Promise((resolve) => {
    const im = new Image();
    im.onload = () => resolve({ width: im.naturalWidth, height: im.naturalHeight });
    im.onerror = () => resolve(null);
    im.src = src;
  });
}

async function imageSrcToDataUrl(src) {
  if (String(src).startsWith("data:")) return src;
  const blob = await (await fetch(src)).blob();
  return await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read image data."));
    reader.readAsDataURL(blob);
  });
}

function itemDimensionsText(item) {
  const w = item.width || (item.params && item.params.width);
  const h = item.height || (item.params && item.params.height);
  return w && h ? w + "×" + h : "";
}

function renderGenGallery() {
  const wrap = $("genGallery");
  if (!wrap) return;
  if (!state.genGallery.length) {
    wrap.innerHTML = '<div class="empty-state">Your latest generated image will appear here. Press <strong>Generate</strong> or <strong>Ctrl/Cmd + Enter</strong>.</div>';
    return;
  }
  wrap.innerHTML = "";
  state.genGallery.forEach((item) => {
    const card = document.createElement("div");
    card.className = "gen-card" + (item.hiresBusy ? " hires-busy" : "");
    card.dataset.itemId = item.id;

    const imgWrap = document.createElement("div");
    imgWrap.className = "gen-card-img-wrap";
    const img = document.createElement("img");
    img.src = item.dataUrl;
    img.alt = (item.filename || "Generated seed " + item.seed);
    img.title = "Click to view full screen";
    imgWrap.classList.add("lightbox-clickable");
    imgWrap.onclick = () => openLightbox("gallery", state.genGallery.indexOf(item));
    imgWrap.appendChild(img);

    const badge = document.createElement("span");
    badge.className = "gen-card-badge" + (item.isHires ? " hires-done" : "");
    const dims = itemDimensionsText(item);
    badge.textContent = (item.isHires ? "Hires Fix ✓ · " : "") + (dims ? dims + " · " : "") + "Seed " + item.seed;
    imgWrap.appendChild(badge);

    if (item.hiresBusy) {
      const overlay = document.createElement("div");
      overlay.className = "gen-card-hires-overlay";
      const status = document.createElement("div");
      status.className = "gen-card-hires-status";
      status.textContent = item.hiresStatus || "Applying Hires Fix…";
      const track = document.createElement("div");
      track.className = "progress-track";
      const fill = document.createElement("div");
      fill.className = "progress-fill";
      fill.style.width = Math.round(item.hiresProgress || 0) + "%";
      track.appendChild(fill);
      overlay.appendChild(status);
      overlay.appendChild(track);
      imgWrap.appendChild(overlay);
    }

    const body = document.createElement("div");
    body.className = "gen-card-body";

    const meta = document.createElement("div");
    meta.className = "gen-card-meta";
    meta.textContent =
      (dims ? dims + " · " : "") +
      item.params.sampler_name +
      " · " + item.params.steps + " steps" +
      " · CFG " + item.params.cfg_scale +
      (item.isHires && item.hiresSummary ? " · " + item.hiresSummary : "");
    if (item.filename) meta.title = item.filename;

    const actions = document.createElement("div");
    actions.className = "gen-card-actions";

    const hrBtn = document.createElement("button");
    hrBtn.type = "button";
    hrBtn.className = "btn primary sm";
    hrBtn.textContent = item.hiresBusy ? "Applying Hires Fix…" : (item.isHires ? "Apply Hires Fix Again" : "Apply Hires Fix");
    hrBtn.disabled = Boolean(item.hiresBusy);
    hrBtn.onclick = () => applyHiresFixToGalleryItem(item);

    const seedBtn = document.createElement("button");
    seedBtn.type = "button";
    seedBtn.className = "btn secondary sm";
    seedBtn.textContent = "Reuse Seed";
    seedBtn.onclick = () => {
      $("genSeed").value = String(item.seed);
      showToast("Seed " + item.seed + " loaded.");
    };

    const dlLink = document.createElement("a");
    dlLink.className = "btn ghost sm";
    dlLink.href = item.dataUrl;
    dlLink.download = item.filename || clientFallbackFilename(item.seed, item.isHires);
    dlLink.textContent = "Save PNG";

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "btn secondary sm";
    upBtn.textContent = "Send to Upscale";
    upBtn.onclick = () => {
      if (window.PlinthUpscale && typeof window.PlinthUpscale.sendToUpscale === "function") {
        window.PlinthUpscale.sendToUpscale({
          url: item.dataUrl,
          filename: item.filename || clientFallbackFilename(item.seed, item.isHires),
          origin: "generate",
        });
      }
    };

    actions.appendChild(hrBtn);
    actions.appendChild(upBtn);
    actions.appendChild(seedBtn);
    actions.appendChild(dlLink);
    let rateRow = null;
    if (window.PlinthPrefs && typeof window.PlinthPrefs.createRatePair === "function") {
      const ref = (item.dataUrl && !item.dataUrl.startsWith("data:")) ? item.dataUrl : (item.filename || item.id);
      rateRow = document.createElement("div");
      rateRow.className = "gen-card-rate-row";
      rateRow.appendChild(window.PlinthPrefs.createRatePair({
        imageRef: ref,
        source: "generate",
        params: {
          ...(item.params || {}),
          seed: item.seed,
          checkpoint: (item.params && item.params.checkpoint) || ($("genModelSelect") ? $("genModelSelect").value : ""),
        },
        imageB64: (item.dataUrl && item.dataUrl.startsWith("data:")) ? item.dataUrl : undefined,
      }));
    }

    body.appendChild(meta);
    body.appendChild(actions);
    card.appendChild(imgWrap);
    if (rateRow) card.appendChild(rateRow);
    card.appendChild(body);
    wrap.appendChild(card);
  });
}

function startCardHiresProgress(item) {
  clearTimeout(item._hiresTimer);
  const poll = async () => {
    if (!item.hiresBusy) return;
    try {
      const p = await api(state.activeEngine === "native" ? "/api/native/progress" : "/api/forge/progress");
      item.hiresProgress = Math.round((Number(p.progress) || 0) * 100);
      const card = document.querySelector('.gen-card[data-item-id="' + item.id + '"]');
      if (card) {
        const fill = card.querySelector(".gen-card-hires-overlay .progress-fill");
        if (fill) fill.style.width = item.hiresProgress + "%";
      }
      const pct = item.hiresProgress;
      $("genProgressBar").style.width = pct + "%";
      $("genProgressPct").textContent = pct + "%";
    } catch {
      // ignore transient errors
    }
    if (item.hiresBusy) item._hiresTimer = setTimeout(poll, 500);
  };
  item._hiresTimer = setTimeout(poll, 400);
}

async function applyHiresFixToGalleryItem(item) {
  if (!item) return;
  if (state.genGenerating || item.hiresBusy) {
    showToast("Plinth Native is busy — wait for the current job to finish.");
    return;
  }
  const scale = Number($("genHrScale").value) || 1.5;
  if (!(scale > 1)) {
    showToast("Set the Hires Fix Upscale Factor above 1.0 to enlarge the image.", 5000);
    return;
  }
  const hrSteps = Math.max(0, Math.round(numberOr($("genHrSteps").value, 0)));
  const denoise = numberOr($("genHrDenoising").value, 0.35);
  const upscaler = $("genHrUpscaler").value || "None";
  let hrCfg = readHrCfgInput();
  if (!(hrCfg > 0) && item.params && numberOr(item.params.hr_cfg, 0) > 0) hrCfg = Number(item.params.hr_cfg);

  if (!item.isHires && !item.origDataUrl) {
    item.origDataUrl = item.dataUrl;
  }
  const sourceUrl = item.origDataUrl || item.dataUrl;
  let baseW = item.origWidth || (item.params && item.params.width) || item.width;
  let baseH = item.origHeight || (item.params && item.params.height) || item.height;
  if (!baseW || !baseH) {
    const dims = await readImageDimensions(sourceUrl);
    if (dims) {
      baseW = dims.width;
      baseH = dims.height;
    }
  }
  if (baseW && baseH) {
    item.origWidth = baseW;
    item.origHeight = baseH;
  }
  const srcW = baseW;
  const srcH = baseH;
  let targetW = roundTo8(baseW * scale);
  let targetH = roundTo8(baseH * scale);
  const MAX_HR_EDGE = 3072;
  if (targetW > MAX_HR_EDGE || targetH > MAX_HR_EDGE) {
    const ratio = Math.min(MAX_HR_EDGE / targetW, MAX_HR_EDGE / targetH);
    targetW = roundTo8(targetW * ratio);
    targetH = roundTo8(targetH * ratio);
    showToast("Clamped Hires Fix target to " + targetW + "×" + targetH + " to stay within safe VRAM limits.", 4500);
  }

  item.hiresBusy = true;
  item.hiresProgress = 0;
  item.hiresStatus = "Applying Hires Fix (" + scale + "× → " + targetW + "×" + targetH + ")…";
  state.genGenerating = true;
  clearTimeout(state.genStopSafetyTimer);
  const hrController = new AbortController();
  state.genAbortController = hrController;
  $("genRunBtn").disabled = true;
  $("genInterruptBtn").disabled = false;
  $("genInterruptBtn").textContent = "Stop";
  $("genInterruptBtn").classList.remove("hidden");
  $("genTopProgressWrap").classList.remove("hidden");
  $("genProgressText").textContent = item.hiresStatus;
  $("genProgressPct").textContent = "0%";
  $("genProgressBar").style.width = "0%";
  renderGenGallery();

  const isNativeHr = state.activeEngine === "native";
  if (!isNativeHr) {
    startCardHiresProgress(item);
  }
  try {
    const imageData = await imageSrcToDataUrl(sourceUrl);
    const hrClipRaw = $("genClipSkip") ? $("genClipSkip").value : "auto";
    const hrBody = isNativeHr
      ? {
          image_b64: imageData,
          checkpoint: $("genModelSelect") ? $("genModelSelect").value : "",
          vae: $("genVaeSelect") ? $("genVaeSelect").value : "",
          modules: Array.isArray(state.genExtraModules) ? state.genExtraModules.map((m) => m.filename || m.name).filter(Boolean) : [],
          prompt: (item.params && item.params.prompt) || ($("genPrompt") ? $("genPrompt").value : ""),
          negative_prompt: (item.params && item.params.negative_prompt) || ($("genNegPrompt") ? $("genNegPrompt").value : ""),
          loras: Array.isArray(state.genLoras) ? state.genLoras.map(loraPayloadEntry) : [],
          sampler_name: (item.params && item.params.sampler_name) || ($("genSamplerSelect") ? $("genSamplerSelect").value : "Euler a"),
          scheduler: (item.params && item.params.scheduler) || ($("genSchedulerSelect") ? $("genSchedulerSelect").value : "Automatic"),
          steps: (item.params && item.params.steps) || Number($("genSteps") ? $("genSteps").value : 28),
          cfg_scale: (item.params && item.params.cfg_scale) || Number($("genCfg") ? $("genCfg").value : 6.5),
          clip_skip: (hrClipRaw && hrClipRaw !== "auto") ? (Number(hrClipRaw) || 1) : "auto",
          width: srcW,
          height: srcH,
          target_width: targetW,
          target_height: targetH,
          seed: item.seed,
          hr_scale: scale,
          hr_second_pass_steps: hrSteps,
          denoising_strength: denoise,
          hr_upscaler: upscaler,
          hr_cfg: hrCfg > 0 ? hrCfg : 0,
        }
      : {
          image: imageData,
          width: srcW,
          height: srcH,
          seed: item.seed,
          hr_scale: scale,
          hr_second_pass_steps: hrSteps,
          denoising_strength: denoise,
          hr_upscaler: upscaler,
          hr_cfg: hrCfg > 0 ? hrCfg : null,
          params: item.params,
        };
    const res = isNativeHr
      ? await runNativeGenerationJob("/api/native/hires-fix/jobs", hrBody, {
          signal: hrController.signal,
          onProgress: (p) => {
            if (!p) return;
            const pct = Math.round((Number(p.progress) || 0) * 100);
            item.hiresProgress = pct;
            const card = document.querySelector('.gen-card[data-item-id="' + item.id + '"]');
            if (card) {
              const fill = card.querySelector(".gen-card-hires-overlay .progress-fill");
              if (fill) fill.style.width = pct + "%";
            }
            $("genProgressBar").style.width = pct + "%";
            $("genProgressPct").textContent = pct + "%";
            if (p.message) $("genProgressText").textContent = p.message;
          },
        })
      : await api("/api/forge/hires-fix", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(hrBody),
          signal: hrController.signal,
        });
    if (res && res.cancelled) {
      showToast("Hires Fix stopped.");
      return;
    }
    const b64 = (res.images || [])[0];
    if (!b64) throw new Error("Plinth Native returned no image.");
    showLoraNotes(res.parsed_info);
    const meta = (Array.isArray(res.gallery) && res.gallery[0]) || {};
    const newSrc = meta.url || (b64.startsWith("data:") ? b64 : "data:image/png;base64," + b64);
    let newW = meta.width;
    let newH = meta.height;
    if (!newW || !newH) {
      const dims = await readImageDimensions(newSrc);
      if (dims) {
        newW = dims.width;
        newH = dims.height;
      }
    }
    if (!newW || !newH || (newW <= srcW && newH <= srcH)) {
      throw new Error("Plinth Native returned an image that was not upscaled (" + (newW || "?") + "×" + (newH || "?") + ").");
    }

    item.dataUrl = newSrc;
    item.filename = meta.filename || clientFallbackFilename(item.seed, true);
    item.width = newW;
    item.height = newH;
    item.isHires = true;
    item.label = "Hires Fix";
    item.hiresSummary = "Hires " + upscaler + " " + scale + "× · denoise " + denoise;
    item.params = {
      ...item.params,
      enable_hr: true,
      hr_upscaler: upscaler,
      hr_scale: scale,
      hr_second_pass_steps: hrSteps,
      denoising_strength: denoise,
      hr_cfg: hrCfg > 0 ? hrCfg : null,
    };
    showToast("Hires Fix applied: " + srcW + "×" + srcH + " → " + newW + "×" + newH, 5000);
  } catch (err) {
    if (err && (err.name === "AbortError" || /cancelled|aborted/i.test(String(err.message || "")))) {
      showToast("Hires Fix stopped.");
    } else {
      showToast("Hires Fix failed: " + err.message, 6000);
    }
  } finally {
    clearTimeout(state.genStopSafetyTimer);
    state.genStopSafetyTimer = null;
    if (state.genAbortController === hrController) {
      state.genAbortController = null;
    }
    item.hiresBusy = false;
    clearTimeout(item._hiresTimer);
    state.genGenerating = false;
    $("genRunBtn").disabled = false;
    $("genInterruptBtn").disabled = false;
    $("genInterruptBtn").textContent = "Stop";
    $("genInterruptBtn").classList.add("hidden");
    $("genTopProgressWrap").classList.add("hidden");
    renderGenGallery();
    if (state.lightbox && state.lightbox.source === "gallery") {
      // Refresh lightbox items so it shows the updated image if it is open.
      const idx = state.lightbox.index;
      state.lightbox.items = state.genGallery.map((g) => galleryLightboxItem(g));
      state.lightbox.index = Math.min(idx, state.lightbox.items.length - 1);
      if (!$("imageLightbox").classList.contains("hidden")) renderLightbox();
    }
  }
}

function galleryLightboxItem(g) {
  return {
    dataUrl: g.dataUrl,
    filename: g.filename,
    label: (g.label || "Generated") + (itemDimensionsText(g) ? " · " + itemDimensionsText(g) : "") + " · Seed " + g.seed + (g.isHires ? " · Hires Fix ✓" : ""),
    seed: g.seed,
    params: g.params,
    galleryItem: g,
    source: "gallery",
  };
}

/* ========================================================================
   QUICK EPOCH COMPARE
   ======================================================================== */

async function inspectPngInfoFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    $("pngInfoPreview").src = e.target.result;
  };
  reader.readAsDataURL(file);

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await uploadWithProgress(
      "/api/forge/png-info",
      form,
      "pngInfoUploadProgress",
      "Uploading image…",
      "Reading PNG info…"
    );
    state.pngInfoData = res;
    renderPngInfoResult(res);
  } catch (err) {
    setUploadProgress("pngInfoUploadProgress", false);
    showToast("PNG Info error: " + err.message, 5000);
  }
}

function renderPngInfoResult(res) {
  if ($("pngInfoEmptyState")) $("pngInfoEmptyState").classList.add("hidden");
  $("pngInfoResultWrap").classList.remove("hidden");
  const badge = $("pngInfoSourceBadge");
  badge.textContent = "Local Pillow";
  $("pngInfoRaw").textContent = res.raw_parameters || "No A1111/Forge generation parameters found in this image.";

  const hasMeta = Boolean(res.has_metadata && res.parsed);
  $("pngInfoSendToGenBtn").disabled = !hasMeta;

  const container = $("pngInfoParsedFields");
  container.innerHTML = "";
  const p = res.parsed || {};

  const addBlock = (label, value) => {
    if (!value) return;
    const block = document.createElement("div");
    block.className = "png-field-block";
    block.innerHTML = '<div class="png-field-label"></div><div class="png-field-value"></div>';
    block.querySelector(".png-field-label").textContent = label;
    block.querySelector(".png-field-value").textContent = value;
    container.appendChild(block);
  };

  addBlock("Prompt", p.prompt || p.full_prompt);
  addBlock("Negative Prompt", p.negative_prompt);

  if (p.loras && p.loras.length) {
    addBlock("LoRAs", p.loras.map((l) => l.name + " (" + l.weight + ")").join(", "));
  }

  const pills = [];
  if (p.model) pills.push("Model: " + p.model);
  if (p.sampler) pills.push("Sampler: " + p.sampler);
  if (p.scheduler) pills.push("Scheduler: " + p.scheduler);
  if (p.width && p.height) pills.push("Size: " + p.width + "×" + p.height);
  if (p.steps != null) pills.push("Steps: " + p.steps);
  if (p.cfg_scale != null) pills.push("CFG: " + p.cfg_scale);
  if (p.seed != null) pills.push("Seed: " + p.seed);
  if (p.model_hash) pills.push("Model hash: " + p.model_hash);
  if (p.enable_face_detailer) {
    pills.push(
      "Face Detailer: On" +
        (p.face_denoise != null ? " · denoise " + p.face_denoise : "") +
        (p.face_steps != null ? " · " + p.face_steps + " steps" : "") +
        (p.face_max_faces != null ? " · max " + p.face_max_faces : "")
    );
  }
  if (p.enable_hr) {
    pills.push(
      "Hires Fix: " +
        (p.hr_upscaler || "Latent") +
        (p.hr_scale ? " ×" + p.hr_scale : "") +
        (p.hr_second_pass_steps != null ? " (" + p.hr_second_pass_steps + " steps)" : "") +
        (p.denoising_strength != null ? " · denoise " + p.denoising_strength : "")
    );
  }

  if (pills.length) {
    const kvWrap = document.createElement("div");
    kvWrap.className = "png-kv-pills";
    pills.forEach((txt) => {
      const s = document.createElement("span");
      s.className = "stat-pill";
      s.textContent = txt;
      kvWrap.appendChild(s);
    });
    container.appendChild(kvWrap);
  }
}

function modelKeyOf(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/\\/g, "/")
    .split("/")
    .pop()
    .replace(/\s*\[[0-9a-f]+\]\s*$/i, "")
    .replace(/\.(safetensors|ckpt|pt|pth|bin)$/i, "")
    .trim();
}

function findModelOption(selectEl, modelName) {
  const want = modelKeyOf(modelName);
  if (!selectEl || !want) return null;
  const opts = Array.from(selectEl.options).filter((o) => o.value);
  return (
    opts.find((o) => modelKeyOf(o.value) === want || modelKeyOf(o.textContent) === want) ||
    opts.find((o) => modelKeyOf(o.value).includes(want) || modelKeyOf(o.textContent).includes(want)) ||
    null
  );
}

function selectOptionCaseInsensitive(selectEl, value) {
  if (!selectEl || value == null || String(value).trim() === "") return false;
  const want = String(value).trim();
  const opts = Array.from(selectEl.options);
  const match =
    opts.find((o) => o.value === want) ||
    opts.find((o) => o.value.toLowerCase() === want.toLowerCase() || o.textContent.trim().toLowerCase() === want.toLowerCase());
  if (match) {
    selectEl.value = match.value;
    return true;
  }
  const opt = document.createElement("option");
  opt.value = want;
  opt.textContent = want;
  selectEl.appendChild(opt);
  selectEl.value = want;
  return true;
}

function inferModelPresetFromPngInfo(p, modelLabel) {
  const name = String(modelLabel || p.model || "").toLowerCase();
  if (/flux/.test(name)) return "flux";
  if (/(sdxl|pony|xl[_\- ]|[_\- ]xl\b|illustrious|noob)/.test(name)) return "sdxl";
  if (/(sd[_\- ]?1[._\-]?5|v1[_\- ]?5|1\.5)/.test(name)) return "sd15";
  const w = Number(p.width) || 0;
  const h = Number(p.height) || 0;
  if (w && h && Math.max(w, h) <= 768) return "sd15";
  return null;
}

function highlightModelPresetPill(presetId) {
  if (!presetId || !MODEL_PRESETS[presetId]) return;
  state.genModelPreset = presetId;
  document.querySelectorAll("#genModelPresetPills .chip").forEach((c) => {
    const on = c.dataset.preset === presetId;
    c.classList.toggle("active", on);
    c.setAttribute("aria-pressed", on ? "true" : "false");
  });
  const distilledWrap = $("genDistilledCfgWrap");
  if (distilledWrap) distilledWrap.classList.toggle("hidden", presetId !== "flux");
  try {
    localStorage.setItem("plinthGenPreset", presetId);
  } catch {
    // ignore
  }
}

function stripLoraTagsFromPrompt(text) {
  return String(text || "")
    .replace(/<lora:[^>]+>/gi, "")
    .replace(/\s*,\s*,+/g, ", ")
    .replace(/^[\s,]+|[\s,]+$/g, "")
    .replace(/ {2,}/g, " ");
}

async function sendPngInfoToGenerate() {
  if (!state.pngInfoData || !state.pngInfoData.parsed) return;
  const p = state.pngInfoData.parsed;
  const applied = [];
  const missing = [];

  // If Forge catalogs have not loaded yet (e.g. Forge was still booting), try once more.
  const modelSel = $("genModelSelect");
  if (modelSel && Array.from(modelSel.options).filter((o) => o.value).length === 0) {
    try {
      await refreshForgeState();
    } catch {
      // ignore
    }
  }

  // Prompts — LoRA tags are moved into the LoRA chips; readGeneratePayload re-adds them once.
  const promptText = p.prompt != null && p.prompt !== "" ? p.prompt : stripLoraTagsFromPrompt(p.full_prompt || "");
  $("genPrompt").value = stripLoraTagsFromPrompt(promptText);
  $("genNegPrompt").value = p.negative_prompt || "";
  applied.push("prompt");

  // Checkpoint
  let modelLabel = "";
  if (p.model) {
    const match = findModelOption(modelSel, p.model);
    if (match) {
      modelLabel = match.textContent || match.value;
      if (modelSel.value !== match.value) {
        modelSel.value = match.value;
        modelSel.dispatchEvent(new Event("change"));
      }
      applied.push("model " + p.model);
    } else {
      missing.push("model " + p.model + " (not found in local checkpoints)");
    }
  }

  // LoRAs
  if (Array.isArray(p.loras)) {
    state.genLoras = p.loras.map((l) => {
      const entry = {
        name: l.name,
        weight: Number.isFinite(Number(l.weight)) ? Number(l.weight) : 1.0,
      };
      const path = l.path || lookupLoraPath(l.name);
      if (path) entry.path = path;
      return entry;
    });
    renderActiveLoraChips();
    if (state.genLoras.length) applied.push(state.genLoras.length + " LoRA" + (state.genLoras.length === 1 ? "" : "s"));
  }

  // VAE
  if (p.vae && $("genVaeSelect")) {
    const vaeSel = $("genVaeSelect");
    const want = String(p.vae).trim();
    const wantKey = modelKeyOf(want);
    const match = Array.from(vaeSel.options).find(
      (o) => o.value.toLowerCase() === want.toLowerCase() || modelKeyOf(o.value) === wantKey || modelKeyOf(o.textContent) === wantKey
    );
    if (match) {
      vaeSel.value = match.value;
    } else {
      const opt = document.createElement("option");
      opt.value = want;
      opt.textContent = want;
      vaeSel.appendChild(opt);
      vaeSel.value = want;
    }
    applied.push("VAE " + want);
  }

  // CLIP skip
  if (p.clip_skip != null && $("genClipSkip")) {
    ensureSelectOption($("genClipSkip"), String(p.clip_skip));
    applied.push("CLIP skip " + p.clip_skip);
  }

  // Sampler & scheduler (case-insensitive match against Forge's options first)
  if (p.sampler && selectOptionCaseInsensitive($("genSamplerSelect"), p.sampler)) applied.push("sampler " + p.sampler);
  if (p.scheduler && selectOptionCaseInsensitive($("genSchedulerSelect"), p.scheduler)) applied.push("scheduler " + p.scheduler);

  // Model type pill (highlight only — never overwrite imported values)
  const inferred = inferModelPresetFromPngInfo(p, modelLabel);
  if (inferred) highlightModelPresetPill(inferred);

  // Size + resolution pill
  if (p.width && p.height) {
    $("genWidth").value = String(p.width);
    $("genHeight").value = String(p.height);
    applied.push(p.width + "×" + p.height);
  }

  if (p.steps != null) {
    $("genSteps").value = String(p.steps);
    applied.push(p.steps + " steps");
  }
  if (p.cfg_scale != null) {
    $("genCfg").value = String(p.cfg_scale);
    applied.push("CFG " + p.cfg_scale);
  }
  if (p.seed != null) {
    $("genSeed").value = String(p.seed);
    applied.push("seed " + p.seed);
  }

  // Hires Fix — sync checkbox and show/hide settings body
  const hrOn = Boolean(p.enable_hr);
  $("genEnableHr").checked = hrOn;
  syncGenHiresVisibility();
  if (hrOn) {
    selectOptionCaseInsensitive($("genHrUpscaler"), p.hr_upscaler || "None");
    if (p.hr_scale != null) $("genHrScale").value = String(p.hr_scale);
    if (p.hr_second_pass_steps != null) $("genHrSteps").value = String(p.hr_second_pass_steps);
    if (p.denoising_strength != null) $("genHrDenoising").value = String(p.denoising_strength);
    if ($("genHrCfg")) {
      $("genHrCfg").value = p.hr_cfg != null && Number(p.hr_cfg) > 0 ? String(p.hr_cfg) : "";
      if (p.hr_cfg != null && Number(p.hr_cfg) > 0) applied.push("Hires CFG " + p.hr_cfg);
    }
    applied.push("Hires Fix (" + ($("genHrUpscaler").value || "None") + ")");
  } else if ($("genHrCfg")) {
    $("genHrCfg").value = "";
  }
  if (!hrOn && p.denoising_strength != null && p.hr_scale == null) {
    // img2img-style denoise without hires: leave Hires Fix off
  }

  // Face Detailer — restore enabled state and per-face settings
  const fdCheck = $("genEnableFaceDetailer");
  if (fdCheck) {
    const fdOn = Boolean(p.enable_face_detailer);
    fdCheck.checked = fdOn;
    fdCheck.dispatchEvent(new Event("change"));
    if (fdOn) {
      if (p.face_denoise != null && $("genFaceDenoise")) $("genFaceDenoise").value = String(p.face_denoise);
      if (p.face_steps != null && $("genFaceSteps")) $("genFaceSteps").value = String(p.face_steps);
      if (p.face_padding != null && $("genFacePadding")) $("genFacePadding").value = String(p.face_padding);
      if (p.face_max_faces != null && $("genFaceMaxFaces")) $("genFaceMaxFaces").value = String(p.face_max_faces);
      applied.push("Face Detailer");
    }
    if (typeof window.updateGenerateAccordionSummaries === "function") window.updateGenerateAccordionSummaries();
  }

  // Live Preference Steering — restore toggle if recorded in PNG metadata
  const tasteCheck = $("genImproveWhileGenerating");
  if (tasteCheck && p.improve_while_generating !== undefined) {
    tasteCheck.checked = Boolean(p.improve_while_generating);
    tasteCheck.dispatchEvent(new Event("change"));
    if (tasteCheck.checked) applied.push("Live Steering");
  }

  setWorkspaceMode("generate");
  let msg = "Imported to Generate: " + applied.join(", ") + ".";
  if (missing.length) msg += " Not applied: " + missing.join(", ") + ".";
  showToast(msg, 6000);
}

function wirePlinthEvents() {
  // Primary top-bar mode switcher
  document.querySelectorAll(".nav-mode-btn").forEach((btn) => {
    btn.onclick = () => setWorkspaceMode(btn.dataset.mode);
  });
  if ($("trainingIndicatorPill")) {
    $("trainingIndicatorPill").onclick = async () => {
      const slug = $("trainingIndicatorPill").dataset.slug || (state.activeTraining[0] && state.activeTraining[0].slug);
      if (slug) {
        try {
          await openTrainingProject(slug, 4);
        } catch (err) {
          showToast("Could not open training project: " + err.message);
        }
      }
      setWorkspaceMode("trainer");
      if (state.project) goToStep(4);
    };
  }

  // Step 2: Auto-Match Orientations & Keep Full Resolution toggle
  if ($("autoMatchOrientationsBtn")) {
    $("autoMatchOrientationsBtn").onclick = autoMatchOrientations;
  }
  if ($("keepFullResToggle")) {
    $("keepFullResToggle").onchange = async (e) => {
      const enabled = Boolean(e.target.checked);
      if (state.project) {
        state.project.keep_full_resolution = enabled;
        try {
          await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/crop/options", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ keep_full_resolution: enabled }),
          });
          showToast(enabled ? "Full-resolution cropping enabled." : "Standard target resizing enabled.");
        } catch (err) {
          showToast("Could not save crop option: " + err.message);
        }
      }
    };
  }

  // Step 4: Training log drawer (Copy Log, Smart Auto-follow, Jump to Latest)
  const rawLog = $("rawLogOutput");
  if (rawLog) {
    rawLog.addEventListener("scroll", () => {
      const distFromBottom = rawLog.scrollHeight - rawLog.scrollTop - rawLog.clientHeight;
      state.logAutoFollow = distFromBottom <= 24;
      updateLogFollowBadge();
    });
  }
  if ($("jumpToLatestLogBtn")) {
    $("jumpToLatestLogBtn").onclick = () => {
      if (!rawLog) return;
      state.logAutoFollow = true;
      rawLog.scrollTop = rawLog.scrollHeight;
      updateLogFollowBadge();
    };
  }
  if ($("copyLogBtn")) {
    $("copyLogBtn").onclick = async () => {
      const btn = $("copyLogBtn");
      const text = rawLog ? rawLog.textContent : "";
      try {
        await navigator.clipboard.writeText(text);
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = orig; }, 1600);
      } catch {
        showToast("Could not access clipboard.");
      }
    };
  }

  // Generate Studio controls
  if ($("forgeRefreshBtn")) $("forgeRefreshBtn").onclick = refreshForgeState;
  if ($("genModelSelect")) {
    $("genModelSelect").onchange = (e) => {
      const model = e.target.value;
      if (!model) return;
      updateGenFamilyBadge();
      syncActiveModelState();
      showToast("Selected checkpoint: " + model);
    };
  }
  if ($("genVaeSelect")) {
    $("genVaeSelect").onchange = () => syncActiveModelState();
  }

  if ($("genAddLoraBtn")) {
    $("genAddLoraBtn").onclick = () => {
      const name = $("genLoraSelect").value;
      if (!name) return showToast("Pick a LoRA from the dropdown first.");
      if (state.genLoras.some((l) => l.name === name)) {
        return showToast("LoRA is already active.");
      }
      const meta = (state.loraMetaByName && state.loraMetaByName[String(name).toLowerCase()]) || null;
      const defaultW = (meta && typeof meta.recommended_weight === "number") ? meta.recommended_weight : 0.8;
      const loraEntry = {
        name,
        weight: defaultW,
        trigger_words: (meta && meta.trigger_words) ? meta.trigger_words : [],
      };
      if (meta && meta.path) loraEntry.path = meta.path;
      state.genLoras.push(loraEntry);
      renderActiveLoraChips();
    };
  }

  attachPromptShortcuts($("genPrompt"));
  attachPromptShortcuts($("genNegPrompt"));

  if ($("genSwapDimsBtn")) {
    $("genSwapDimsBtn").onclick = () => {
      const wEl = $("genWidth");
      const hEl = $("genHeight");
      if (!wEl || !hEl) return;
      const oldW = wEl.value;
      wEl.value = hEl.value;
      hEl.value = oldW;
      wEl.dispatchEvent(new Event("input", { bubbles: true }));
      wEl.dispatchEvent(new Event("change", { bubbles: true }));
      hEl.dispatchEvent(new Event("input", { bubbles: true }));
      hEl.dispatchEvent(new Event("change", { bubbles: true }));
    };
  }

  if ($("genRandomSeedBtn")) {
    $("genRandomSeedBtn").onclick = (e) => {
      if (e) {
        e.preventDefault();
        e.stopPropagation();
      }
      const input = $("genSeed");
      if (input) {
        input.value = "-1";
        input.defaultValue = "-1";
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      }
      flashSeedButton($("genRandomSeedBtn"));
      showToast("Seed reset to -1 — a new random seed is used on every Generate.");
    };
  }
  if ($("genReuseSeedBtn")) {
    $("genReuseSeedBtn").onclick = (e) => {
      if (e) {
        e.preventDefault();
        e.stopPropagation();
      }
      let last = Number(state.genLastSeed);
      if (!(last >= 0) && state.genGallery.length) {
        const g = state.genGallery.find((it) => Number(it.seed) >= 0);
        if (g) last = Number(g.seed);
      }
      if (last >= 0) {
        const input = $("genSeed");
        if (input) {
          input.value = String(last);
          input.dispatchEvent(new Event("input", { bubbles: true }));
          input.dispatchEvent(new Event("change", { bubbles: true }));
        }
        state.genLastSeed = last;
        flashSeedButton($("genReuseSeedBtn"));
        showToast("Reusing last seed: " + last);
      } else {
        showToast("No previous seed yet — generate an image first to reuse its seed.");
      }
    };
  }

  if ($("genRunBtn")) $("genRunBtn").onclick = () => runForgeGenerate();
  if ($("genInterruptBtn")) {
    $("genInterruptBtn").onclick = async () => {
      const stopBtn = $("genInterruptBtn");
      if (stopBtn) {
        stopBtn.disabled = true;
        stopBtn.textContent = "Stopping…";
      }
      try {
        const url = state.activeEngine === "native"
          ? (state.genActiveJobId
              ? "/api/native/jobs/" + encodeURIComponent(state.genActiveJobId) + "/cancel"
              : "/api/native/interrupt")
          : "/api/forge/interrupt";
        await api(url, { method: "POST" });
        showToast("Stopping generation…");
      } catch (err) {
        showToast(err.message);
      }
      // Safety net: if the in-flight HTTP request hangs behind a proxy or takes too long to unwind,
      // abort the client fetch so the UI always resets cleanly and allows a new generation immediately.
      clearTimeout(state.genStopSafetyTimer);
      state.genStopSafetyTimer = setTimeout(() => {
        if (state.genAbortController) {
          try {
            state.genAbortController.abort();
          } catch {}
        }
        if (state.genGenerating) {
          state.genGenerating = false;
          clearTimeout(state.genProgressTimer);
          if ($("genRunBtn")) {
            $("genRunBtn").disabled = false;
            $("genRunBtn").textContent = "Generate";
          }
          if ($("genInterruptBtn")) {
            $("genInterruptBtn").disabled = false;
            $("genInterruptBtn").textContent = "Stop";
            $("genInterruptBtn").classList.add("hidden");
          }
          if ($("genTopProgressWrap")) $("genTopProgressWrap").classList.add("hidden");
        }
      }, 2500);
    };
  }
  if ($("genClearGalleryBtn")) {
    $("genClearGalleryBtn").onclick = () => {
      (state.genGallery || []).forEach((oldItem) => {
        if (oldItem && typeof oldItem.dataUrl === "string" && oldItem.dataUrl.startsWith("blob:")) {
          try { URL.revokeObjectURL(oldItem.dataUrl); } catch {}
        }
      });
      state.genGallery = [];
      renderGenGallery();
    };
  }

  // PNG Info Inspector
  const pngDz = $("pngInfoDropZone");
  const pngInput = $("pngInfoFileInput");
  if ($("pngInfoBrowseBtn") && pngInput) {
    $("pngInfoBrowseBtn").onclick = () => pngInput.click();
    pngInput.onchange = (e) => {
      if (e.target.files && e.target.files[0]) inspectPngInfoFile(e.target.files[0]);
      e.target.value = "";
    };
  }
  if ($("pngInfoEmptyChooseBtn") && pngInput) {
    $("pngInfoEmptyChooseBtn").onclick = () => pngInput.click();
  }
  if ($("pngInfoOpenGalleryBtn")) {
    $("pngInfoOpenGalleryBtn").onclick = () => {
      switchMode("generate");
      if (window.PlinthNative && typeof window.PlinthNative.switchGenSubView === "function") {
        window.PlinthNative.switchGenSubView("gallery");
      }
    };
  }
  if (pngDz) {
    pngDz.ondragover = (e) => { e.preventDefault(); pngDz.classList.add("dragover"); };
    pngDz.ondragleave = () => pngDz.classList.remove("dragover");
    pngDz.ondrop = (e) => {
      e.preventDefault();
      pngDz.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        inspectPngInfoFile(e.dataTransfer.files[0]);
      }
    };
  }
  if ($("genEnableHr")) {
    $("genEnableHr").onchange = syncGenHiresVisibility;
    syncGenHiresVisibility();
  }
  [
    "genSamplerSelect", "genSchedulerSelect", "genWidth", "genHeight",
    "genSteps", "genCfg", "genBatchCount", "genClipSkip",
    "genEnableHr", "genHrUpscaler", "genHrScale", "genHrSteps", "genHrDenoising", "genHrCfg",
    "genEnableFaceDetailer", "genFaceDenoise", "genFaceSteps", "genFacePadding", "genFaceMaxFaces",
  ].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("input", updateGenerateAccordionSummaries);
    el.addEventListener("change", updateGenerateAccordionSummaries);
  });
  if ($("genSwapDimsBtn")) {
    $("genSwapDimsBtn").addEventListener("click", () => setTimeout(updateGenerateAccordionSummaries, 0));
  }
  updateGenerateAccordionSummaries();
  ["resetSuggestedPromptsBtn", "savePromptsBtn", "addSamplePromptBtn"].forEach((btnId) => {
    const el = $(btnId);
    if (!el) return;
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      if (btnId === "addSamplePromptBtn" && $("samplePromptsDetails")) {
        $("samplePromptsDetails").open = true;
      }
    });
  });
  if ($("pngInfoSendToGenBtn")) $("pngInfoSendToGenBtn").onclick = sendPngInfoToGenerate;
  if ($("pngInfoCopyRawBtn")) {
    $("pngInfoCopyRawBtn").onclick = async () => {
      try {
        await navigator.clipboard.writeText($("pngInfoRaw").textContent || "");
        showToast("Copied raw PNG parameters.");
      } catch {
        showToast("Could not access clipboard.");
      }
    };
  }
}

document.addEventListener("DOMContentLoaded", init);
document.addEventListener("DOMContentLoaded", wireSamplePromptCards);
document.addEventListener("DOMContentLoaded", initLightboxAndPresets);

/* ========================================================================
   MODEL TYPE PRESETS + CLIP SKIP + VAE (Forge Neo parity)
   ======================================================================== */

const MODEL_PRESETS = {
  sdxl: { label: "SDXL", width: 832, height: 1152, cfg: 6.5, steps: 28, clipSkip: "auto", sampler: "Euler a", scheduler: "Automatic" },
  sd15: { label: "SD 1.5", width: 512, height: 768, cfg: 7.0, steps: 25, clipSkip: "2", sampler: "Euler a", scheduler: "Automatic" },
  flux: { label: "Flux", width: 896, height: 1152, cfg: 1.0, distilledCfg: 3.5, steps: 20, clipSkip: "auto", sampler: "Euler", scheduler: "Simple" },
};

function ensureSelectOption(selectEl, value) {
  if (!selectEl || !value) return;
  if (!Array.from(selectEl.options).some((o) => o.value === value)) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = value;
    selectEl.appendChild(opt);
  }
  selectEl.value = value;
}

function applyModelPreset(presetId, announce = true) {
  const preset = MODEL_PRESETS[presetId] || MODEL_PRESETS.sdxl;
  state.genModelPreset = MODEL_PRESETS[presetId] ? presetId : "sdxl";
  document.querySelectorAll("#genModelPresetPills .chip").forEach((c) => {
    const on = c.dataset.preset === state.genModelPreset;
    c.classList.toggle("active", on);
    c.setAttribute("aria-pressed", on ? "true" : "false");
  });
  $("genWidth").value = String(preset.width);
  $("genHeight").value = String(preset.height);
  $("genCfg").value = String(preset.cfg);
  $("genSteps").value = String(preset.steps);
  if ($("genClipSkip")) ensureSelectOption($("genClipSkip"), preset.clipSkip);
  ensureSelectOption($("genSamplerSelect"), preset.sampler);
  ensureSelectOption($("genSchedulerSelect"), preset.scheduler);
  const distilledWrap = $("genDistilledCfgWrap");
  if (distilledWrap) distilledWrap.classList.toggle("hidden", state.genModelPreset !== "flux");
  if (state.genModelPreset === "flux" && $("genDistilledCfg")) {
    $("genDistilledCfg").value = String(preset.distilledCfg);
  }
  try {
    localStorage.setItem("plinthGenPreset", state.genModelPreset);
  } catch {
    // ignore storage errors
  }
  if (announce) showToast(preset.label + " preset applied — you can still tweak any field.");
}

function updateGenerateAccordionSummaries() {
  const sampSum = $("genSamplingSummary");
  if (sampSum) {
    const sampler = ($("genSamplerSelect") && $("genSamplerSelect").value) || "Euler a";
    const sched = ($("genSchedulerSelect") && $("genSchedulerSelect").value) || "Automatic";
    const w = ($("genWidth") && $("genWidth").value) || "832";
    const h = ($("genHeight") && $("genHeight").value) || "1152";
    const steps = ($("genSteps") && $("genSteps").value) || "28";
    const cfg = ($("genCfg") && $("genCfg").value) || "6.5";
    sampSum.textContent = sampler + " · " + sched + " · " + w + "×" + h + " · " + steps + " steps · CFG " + cfg;
  }

  const hrSum = $("genHiresSummary");
  if (hrSum) {
    const hrOn = Boolean($("genEnableHr") && $("genEnableHr").checked);
    if (!hrOn) {
      hrSum.textContent = "Hires: Off";
    } else {
      const up = ($("genHrUpscaler") && $("genHrUpscaler").value) || "None";
      const scale = ($("genHrScale") && $("genHrScale").value) || "2";
      const denoise = ($("genHrDenoising") && $("genHrDenoising").value) || "0.25";
      const hrSteps = ($("genHrSteps") && $("genHrSteps").value) || "10";
      const hrCfg = ($("genHrCfg") && $("genHrCfg").value) || "";
      hrSum.textContent =
        "Hires: On · " + up + " · " + scale + "× · denoise " + denoise +
        " · " + hrSteps + " steps" + (hrCfg ? " · CFG " + hrCfg : "");
    }
  }

  const fdSum = $("genFaceDetailerSummary");
  if (fdSum) {
    const fdOn = Boolean($("genEnableFaceDetailer") && $("genEnableFaceDetailer").checked);
    if (!fdOn) {
      fdSum.textContent = "Face Detailer: Off";
    } else {
      const dn = ($("genFaceDenoise") && $("genFaceDenoise").value) || "0.4";
      const st = ($("genFaceSteps") && $("genFaceSteps").value) || "16";
      const mf = ($("genFaceMaxFaces") && $("genFaceMaxFaces").value) || "3";
      fdSum.textContent = "Face Detailer: On · denoise " + dn + " · " + st + " steps · max " + mf;
    }
  }
}
window.updateGenerateAccordionSummaries = updateGenerateAccordionSummaries;

function syncGenHiresVisibility() {
  const hrFields = $("genHrFields");
  const hrCheck = $("genEnableHr");
  if (!hrFields || !hrCheck) return;
  hrFields.classList.toggle("hidden", !hrCheck.checked);
  hrFields.classList.remove("disabled-panel");
  updateGenerateAccordionSummaries();
}

function renderGenActiveModules() {
  const host = $("genActiveModules");
  const countBadge = $("genOverridesCountBadge");
  const mods = state.genExtraModules || [];
  if (countBadge) {
    countBadge.textContent = String(mods.length);
    countBadge.classList.toggle("hidden", mods.length === 0);
  }
  if (!host) return;
  host.innerHTML = "";
  mods.forEach((m, idx) => {
    const chip = document.createElement("div");
    chip.className = "lora-chip";
    const badge = document.createElement("span");
    badge.className = "module-role-pill";
    badge.textContent = m.role_label || m.role || "MOD";
    const name = document.createElement("span");
    name.textContent = m.filename || m.name;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "lora-chip-remove";
    rm.title = "Remove module";
    rm.textContent = "×";
    rm.onclick = () => {
      state.genExtraModules.splice(idx, 1);
      renderGenActiveModules();
      syncActiveModelState();
    };
    chip.appendChild(badge);
    chip.appendChild(name);
    chip.appendChild(rm);
    host.appendChild(chip);
  });
}

function populateExtraModulesSelect(mods) {
  const sel = $("genExtraModuleSelect");
  if (!sel) return;
  sel.innerHTML = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = mods.length
    ? "Attach an external VAE or Text Encoder…"
    : "No VAE / TE installed";
  sel.appendChild(def);
  mods.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.filename || m.name;
    opt.dataset.role = m.role || "unknown";
    opt.dataset.roleLabel = m.role_label || m.role || "Module";
    opt.dataset.path = m.path || "";
    opt.textContent = "[" + (m.role_label || m.role || "MOD") + "] " + (m.filename || m.name);
    sel.appendChild(opt);
  });
  const addBtn = $("genAddModuleBtn");
  if (addBtn && !addBtn.dataset.wired) {
    addBtn.dataset.wired = "1";
    addBtn.onclick = () => {
      const opt = sel.options[sel.selectedIndex];
      if (!opt || !opt.value) return;
      const role = opt.dataset.role || "unknown";
      // Enforce at most 1 VAE, 1 CLIP-L (te1), 1 CLIP-G (te2)
      if (role === "vae" || role === "te1" || role === "te2") {
        state.genExtraModules = (state.genExtraModules || []).filter((x) => x.role !== role);
      } else if ((state.genExtraModules || []).some((x) => x.filename === opt.value)) {
        return;
      }
      state.genExtraModules.push({
        filename: opt.value,
        name: opt.value,
        path: opt.dataset.path || "",
        role,
        role_label: opt.dataset.roleLabel || role,
      });
      sel.value = "";
      renderGenActiveModules();
      syncActiveModelState();
    };
  }
}

function trainingSampleCards() {
  return Array.from(document.querySelectorAll("#samplesGrid .sample-card"));
}

function collectTrainingLightboxItems() {
  return trainingSampleCards().map((card) => {
    const img = card.querySelector("img");
    const filename = card.dataset.filename || (img ? img.alt : "");
    return {
      dataUrl: img ? img.src : "",
      filename,
      label: "Training preview · " + filename,
      seed: "",
      params: null,
      source: "training",
    };
  });
}

function collectCompareLightboxItems() {
  return Array.from(document.querySelectorAll("#epochCompareGrid .compare-card")).map((card) => {
    const img = card.querySelector("img");
    return {
      dataUrl: img ? img.src : "",
      filename: card.dataset.filename || "",
      label: card.dataset.label || (img ? img.alt : ""),
      seed: card.dataset.seed || "",
      params: card._plinthParams || null,
      source: "compare",
    };
  });
}

const lightboxZoomState = { scale: 1, panX: 0, panY: 0, dragging: false, startX: 0, startY: 0, origX: 0, origY: 0 };

function applyLightboxTransform() {
  const img = $("lightboxImg");
  const stage = $("lightboxStage");
  const pct = $("lightboxZoomPct");
  if (!img) return;
  const s = lightboxZoomState.scale;
  if (s <= 1.001) {
    lightboxZoomState.scale = 1;
    lightboxZoomState.panX = 0;
    lightboxZoomState.panY = 0;
    img.style.transform = "";
    if (stage) stage.classList.remove("is-zoomed", "is-dragging");
    if (pct) pct.textContent = "Fit";
  } else {
    img.style.transform =
      "translate(" + lightboxZoomState.panX.toFixed(1) + "px, " + lightboxZoomState.panY.toFixed(1) + "px) scale(" + s.toFixed(3) + ")";
    if (stage) stage.classList.add("is-zoomed");
    if (pct) pct.textContent = Math.round(s * 100) + "%";
  }
}

function resetLightboxZoom() {
  lightboxZoomState.scale = 1;
  lightboxZoomState.panX = 0;
  lightboxZoomState.panY = 0;
  lightboxZoomState.dragging = false;
  applyLightboxTransform();
}

function setLightboxZoom(nextScale) {
  lightboxZoomState.scale = Math.max(1, Math.min(6, nextScale));
  if (lightboxZoomState.scale <= 1.001) {
    lightboxZoomState.panX = 0;
    lightboxZoomState.panY = 0;
  }
  applyLightboxTransform();
}

function setLightboxZoom100() {
  const img = $("lightboxImg");
  if (!img || !img.naturalWidth || !img.clientWidth) {
    setLightboxZoom(2);
    return;
  }
  const ratio = img.naturalWidth / Math.max(1, img.clientWidth);
  setLightboxZoom(Math.max(1.25, Math.min(6, ratio)));
}

function openLightbox(sourceOrItems, index = 0) {
  let items = [];
  let source = "custom";
  if (Array.isArray(sourceOrItems)) {
    items = sourceOrItems.filter((it) => it && (it.dataUrl || it.url));
    items = items.map((it) => ({
      dataUrl: it.dataUrl || it.url,
      filename: it.filename || "",
      label: it.label || "",
      seed: it.seed != null ? it.seed : "",
      params: it.params || null,
      galleryItem: it.galleryItem || null,
      source: it.source || "custom",
    }));
  } else {
    source = sourceOrItems || "gallery";
    items = source === "compare"
      ? collectCompareLightboxItems()
      : source === "training"
        ? collectTrainingLightboxItems()
        : state.genGallery.map((g) => galleryLightboxItem(g));
  }
  if (!items.length) return;
  state.lightbox = { items, index: Math.max(0, Math.min(index || 0, items.length - 1)), source };
  resetLightboxZoom();
  renderLightbox();
  const lb = $("imageLightbox");
  lb.classList.remove("hidden");
  document.body.classList.add("lightbox-open");
  $("lightboxCloseBtn").focus();
}

function openLightboxSingle(url, label = "", filename = "") {
  if (!url) return;
  openLightbox([{ dataUrl: url, label, filename, source: "training" }], 0);
}

function closeLightbox() {
  const lb = $("imageLightbox");
  if (!lb || lb.classList.contains("hidden")) return;
  resetLightboxZoom();
  lb.classList.add("hidden");
  document.body.classList.remove("lightbox-open");
  state.lightbox = null;
}

function stepLightbox(delta) {
  if (!state.lightbox) return;
  const n = state.lightbox.items.length;
  state.lightbox.index = (state.lightbox.index + delta + n) % n;
  resetLightboxZoom();
  renderLightbox();
}

function currentLightboxItem() {
  return state.lightbox ? state.lightbox.items[state.lightbox.index] : null;
}

function renderLightbox() {
  const item = currentLightboxItem();
  if (!item) return;
  $("lightboxImg").src = item.dataUrl;
  $("lightboxLabel").textContent = item.label || (item.seed !== "" ? "Seed " + item.seed : "");
  $("lightboxCounter").textContent = (state.lightbox.index + 1) + " / " + state.lightbox.items.length;
  const dl = $("lightboxDownloadBtn");
  dl.href = item.dataUrl;
  dl.download = item.filename || (item.galleryItem && item.galleryItem.filename) || clientFallbackFilename(item.seed, false);
  const multi = state.lightbox.items.length > 1;
  $("lightboxPrevBtn").classList.toggle("hidden", !multi);
  $("lightboxNextBtn").classList.toggle("hidden", !multi);
  const hasRealParams = Boolean(item.params && Object.keys(item.params).length);
  $("lightboxHiresBtn").classList.toggle("hidden", !hasRealParams);
  if ($("lightboxPngInfoBtn")) $("lightboxPngInfoBtn").classList.toggle("hidden", item.source === "training");
  if (window.PlinthPrefs && typeof window.PlinthPrefs.updateLightboxRatePair === "function") {
    const src = item.source || (item.galleryItem ? "generate" : "gallery");
    const ref = (item.dataUrl && !item.dataUrl.startsWith("data:"))
      ? item.dataUrl.split("?")[0]
      : (item.filename || (item.galleryItem && item.galleryItem.id) || "");
    window.PlinthPrefs.updateLightboxRatePair(
      (src === "png_info" || src === "compare" || !ref)
        ? null
        : {
            imageRef: ref,
            source: src === "training" ? "train_preview" : src,
            params: { ...(item.params || {}), seed: item.seed },
            imageB64: (item.dataUrl && item.dataUrl.startsWith("data:")) ? item.dataUrl : undefined,
          }
    );
  }
}

async function sendLightboxToPngInfo() {
  const item = currentLightboxItem();
  if (!item) return;
  try {
    const blob = await (await fetch(item.dataUrl)).blob();
    const file = new File([blob], item.filename || "plinth_" + (item.seed || "image") + ".png", { type: blob.type || "image/png" });
    closeLightbox();
    setWorkspaceMode("png-info");
    await inspectPngInfoFile(file);
  } catch (err) {
    showToast("Could not open image in PNG Info: " + err.message);
  }
}

function applyLightboxHiresFix() {
  const item = currentLightboxItem();
  if (!item) return;
  let target = item.galleryItem || null;
  if (!target && item.params) {
    // Epoch compare image: add it to the gallery so the hires result has a card to live in.
    target = {
      id: "gen_" + Date.now() + "_cmp",
      dataUrl: item.dataUrl,
      filename: item.filename || clientFallbackFilename(item.seed, false),
      width: null,
      height: null,
      seed: item.seed,
      isHires: false,
      params: { ...item.params },
      label: item.label || "Generated",
      hiresBusy: false,
    };
    state.genGallery = [target];
  }
  if (!target) return;
  closeLightbox();
  setWorkspaceMode("generate");
  applyHiresFixToGalleryItem(target);
}

function initLightboxAndPresets() {
  document.querySelectorAll("#genModelPresetPills .chip").forEach((chip) => {
    chip.onclick = () => applyModelPreset(chip.dataset.preset);
  });
  let savedPreset = "sdxl";
  try {
    savedPreset = localStorage.getItem("plinthGenPreset") || "sdxl";
  } catch {
    savedPreset = "sdxl";
  }
  applyModelPreset(savedPreset, false);

  const lb = $("imageLightbox");
  if (!lb) return;
  $("lightboxCloseBtn").onclick = closeLightbox;
  $("lightboxPrevBtn").onclick = (e) => { e.stopPropagation(); stepLightbox(-1); };
  $("lightboxNextBtn").onclick = (e) => { e.stopPropagation(); stepLightbox(1); };
  const stage = $("lightboxStage");
  const lbImg = $("lightboxImg");
  if ($("lightboxZoomInBtn")) $("lightboxZoomInBtn").onclick = (e) => { e.stopPropagation(); setLightboxZoom(lightboxZoomState.scale * 1.35); };
  if ($("lightboxZoomOutBtn")) $("lightboxZoomOutBtn").onclick = (e) => { e.stopPropagation(); setLightboxZoom(lightboxZoomState.scale / 1.35); };
  if ($("lightboxZoomFitBtn")) $("lightboxZoomFitBtn").onclick = (e) => { e.stopPropagation(); resetLightboxZoom(); };
  if ($("lightboxZoom100Btn")) $("lightboxZoom100Btn").onclick = (e) => { e.stopPropagation(); setLightboxZoom100(); };

  if (stage) {
    stage.addEventListener("wheel", (e) => {
      if (!state.lightbox) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
      setLightboxZoom(lightboxZoomState.scale * factor);
    }, { passive: false });

    stage.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || lightboxZoomState.scale <= 1.001) return;
      e.preventDefault();
      lightboxZoomState.dragging = true;
      lightboxZoomState.startX = e.clientX;
      lightboxZoomState.startY = e.clientY;
      lightboxZoomState.origX = lightboxZoomState.panX;
      lightboxZoomState.origY = lightboxZoomState.panY;
      stage.classList.add("is-dragging");
    });

    window.addEventListener("mousemove", (e) => {
      if (!lightboxZoomState.dragging) return;
      lightboxZoomState.panX = lightboxZoomState.origX + (e.clientX - lightboxZoomState.startX);
      lightboxZoomState.panY = lightboxZoomState.origY + (e.clientY - lightboxZoomState.startY);
      applyLightboxTransform();
    });

    window.addEventListener("mouseup", () => {
      if (!lightboxZoomState.dragging) return;
      lightboxZoomState.dragging = false;
      stage.classList.remove("is-dragging");
    });

    stage.onclick = (e) => {
      if (e.target === stage && lightboxZoomState.scale <= 1.001) closeLightbox();
    };
  }

  if (lbImg) {
    lbImg.addEventListener("dblclick", (e) => {
      e.stopPropagation();
      if (lightboxZoomState.scale <= 1.001) setLightboxZoom100();
      else resetLightboxZoom();
    });
  }

  if ($("pngInfoPreview")) {
    $("pngInfoPreview").onclick = () => {
      const src = $("pngInfoPreview").getAttribute("src");
      if (src) openLightboxSingle(src, "PNG Info Preview", "png_info.png");
    };
  }

  lb.onclick = (e) => {
    if (e.target === lb) closeLightbox();
  };
  $("lightboxPngInfoBtn").onclick = sendLightboxToPngInfo;
  if ($("lightboxUpscaleBtn")) {
    $("lightboxUpscaleBtn").onclick = () => {
      const item = currentLightboxItem();
      if (!item) return;
      closeLightbox();
      if (window.PlinthUpscale && typeof window.PlinthUpscale.sendToUpscale === "function") {
        window.PlinthUpscale.sendToUpscale({
          url: item.dataUrl,
          filename: item.filename || (item.galleryItem && item.galleryItem.filename) || clientFallbackFilename(item.seed, false),
          origin: item.source === "persistent-gallery" ? "gallery" : "generate",
        });
      }
    };
  }
  $("lightboxHiresBtn").onclick = applyLightboxHiresFix;
  document.addEventListener("keydown", (e) => {
    if (!state.lightbox) return;
    if (e.key === "Escape") {
      e.preventDefault();
      closeLightbox();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepLightbox(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stepLightbox(1);
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      setLightboxZoom(lightboxZoomState.scale * 1.35);
    } else if (e.key === "-") {
      e.preventDefault();
      setLightboxZoom(lightboxZoomState.scale / 1.35);
    } else if (e.key === "0") {
      e.preventDefault();
      resetLightboxZoom();
    } else if (e.key === "1") {
      e.preventDefault();
      setLightboxZoom100();
    }
  });
}


/* ========================================================================
   PHASE 2 INTEGRATION: USE MODEL IN GENERATE
   ======================================================================== */
window.setWorkspaceMode = setWorkspaceMode;
window.refreshForgeState = refreshForgeState;
window.refreshLocalModels = refreshLocalModels;
window.useModelInGenerate = async function (category, item) {
  setWorkspaceMode("generate");
  if (!item) return;
  const stem = String(item.filename || "").replace(/\.[^.]+$/, "");
  if (category === "loras") {
    const exists = state.genLoras.some((l) => String(l.name).toLowerCase() === stem.toLowerCase());
    if (!exists) {
      const w = typeof item.recommended_weight === "number" ? item.recommended_weight : 0.8;
      const loraEntry = {
        name: stem,
        weight: w,
        trigger_words: Array.isArray(item.trigger_words) ? item.trigger_words : [],
      };
      if (item.path) loraEntry.path = item.path;
      state.genLoras.push(loraEntry);
      renderActiveLoraChips();
    }
    showToast("Added LoRA " + stem + " to Generate.");
    return;
  }
  if (category === "checkpoints") {
    const sel = $("genModelSelect");
    if (sel) {
      let target = Array.from(sel.options).find(
        (o) => o.value.toLowerCase().includes(stem.toLowerCase()) || o.textContent.toLowerCase().includes(stem.toLowerCase())
      );
      if (!target) {
        await refreshForgeState();
        target = Array.from(sel.options).find(
          (o) => o.value.toLowerCase().includes(stem.toLowerCase()) || o.textContent.toLowerCase().includes(stem.toLowerCase())
        );
      }
      if (target) {
        sel.value = target.value;
        sel.dispatchEvent(new Event("change", { bubbles: true }));
        showToast("Selected checkpoint " + stem + " in Generate.");
        return;
      }
    }
    showToast("Switched to Generate — click Refresh Models if " + stem + " is not listed yet.");
    return;
  }
  if (category === "vae" || category === "text_encoder") {
    showToast("Switched to Generate — select " + item.filename + " in the VAE / Text Encoder controls.");
  }
};


/* ========================================================================
   PHASE 3 INTEGRATION: NATIVE ENGINE + GALLERY REUSE SETTINGS
   ======================================================================== */
function applyRecipeToGenerate(recipe) {
  if (!recipe || typeof recipe !== "object") return;
  if ($("genPrompt") && recipe.prompt !== undefined) $("genPrompt").value = String(recipe.prompt || "");
  if ($("genNegPrompt") && recipe.negative_prompt !== undefined) $("genNegPrompt").value = String(recipe.negative_prompt || "");
  if ($("genSamplerSelect") && (recipe.sampler_name || recipe.sampler)) {
    const s = String(recipe.sampler_name || recipe.sampler);
    if (Array.from($("genSamplerSelect").options).some((o) => o.value === s)) $("genSamplerSelect").value = s;
  }
  if ($("genSchedulerSelect") && recipe.scheduler) {
    const sc = String(recipe.scheduler);
    if (Array.from($("genSchedulerSelect").options).some((o) => o.value === sc)) $("genSchedulerSelect").value = sc;
  }
  if ($("genSteps") && recipe.steps) $("genSteps").value = String(recipe.steps);
  if ($("genCfg") && recipe.cfg_scale) $("genCfg").value = String(recipe.cfg_scale);
  if ($("genClipSkip") && recipe.clip_skip != null) ensureSelectOption($("genClipSkip"), String(recipe.clip_skip));
  if ($("genWidth") && recipe.width) $("genWidth").value = String(recipe.width);
  if ($("genHeight") && recipe.height) $("genHeight").value = String(recipe.height);

  if ($("genSeed") && recipe.seed !== undefined && recipe.seed !== null) $("genSeed").value = String(recipe.seed);
  if ($("genModelSelect") && recipe.checkpoint) {
    const ck = String(recipe.checkpoint).toLowerCase();
    const match = Array.from($("genModelSelect").options).find(
      (o) => o.value.toLowerCase().includes(ck) || o.textContent.toLowerCase().includes(ck)
    );
    if (match) $("genModelSelect").value = match.value;
  }
  if ($("genVaeSelect") && recipe.vae) {
    const v = String(recipe.vae);
    if (Array.from($("genVaeSelect").options).some((o) => o.value === v)) $("genVaeSelect").value = v;
  }
  if (Array.isArray(recipe.loras)) {
    state.genLoras = recipe.loras.map((l) => {
      const entry = {
        name: String(l.name || ""),
        weight: Number(l.weight !== undefined ? l.weight : 1.0),
      };
      const path = l.path || lookupLoraPath(entry.name);
      if (path) entry.path = path;
      return entry;
    }).filter((l) => l.name);
    renderActiveLoraChips();
  }
  if ($("genEnableHr") && recipe.enable_hr !== undefined) {
    $("genEnableHr").checked = Boolean(recipe.enable_hr);
    syncGenHiresVisibility();
  }
  if ($("genTorchCompile") && recipe.torch_compile !== undefined) {
    $("genTorchCompile").checked = Boolean(recipe.torch_compile);
  }
  if ($("genHrScale") && recipe.hr_scale) $("genHrScale").value = String(recipe.hr_scale);
  if ($("genHrUpscaler") && recipe.hr_upscaler) {
    const up = String(recipe.hr_upscaler);
    if (Array.from($("genHrUpscaler").options).some((o) => o.value === up)) $("genHrUpscaler").value = up;
  }
  if ($("genHrSteps") && recipe.hr_second_pass_steps !== undefined) $("genHrSteps").value = String(recipe.hr_second_pass_steps);
  if ($("genHrDenoising") && recipe.denoising_strength) $("genHrDenoising").value = String(recipe.denoising_strength);
  if ($("genHrCfg") && recipe.hr_cfg !== undefined) $("genHrCfg").value = recipe.hr_cfg > 0 ? String(recipe.hr_cfg) : "";
  if ($("genEnableFaceDetailer") && recipe.enable_face_detailer !== undefined) {
    $("genEnableFaceDetailer").checked = Boolean(recipe.enable_face_detailer);
    $("genEnableFaceDetailer").dispatchEvent(new Event("change"));
  }
  if ($("genFaceDenoise") && recipe.face_denoise) $("genFaceDenoise").value = String(recipe.face_denoise);
  if ($("genFaceSteps") && recipe.face_steps) $("genFaceSteps").value = String(recipe.face_steps);
}

window.PlinthLightbox = {
  open: openLightbox,
  openSingle: openLightboxSingle,
  close: closeLightbox,
};

window.PlinthGen = {
  state,
  showToast,
  readGeneratePayload,
  refreshForgeState,
  applyRecipeToGenerate,
  applyHiresFixToGalleryItem,
  renderGenActiveLoras: renderActiveLoraChips,
  openLightbox: typeof openLightbox === "function" ? openLightbox : null,
  inspectPngInfoFile: typeof inspectPngInfoFile === "function" ? inspectPngInfoFile : null,
};


/* ========================================================================
   PHASE A & C1: POD DATASET SNAPSHOTS + TRAINING ENGINE TOGGLE
   ======================================================================== */

function syncProjectFieldsToUi(proj) {
  if (!proj) return;
  $("projectName").value = proj.name || "";
  $("triggerWord").value = proj.trigger_word || "ohwx woman";
  $("focusNote").value = proj.focus_note || "";
  $("baseModelPath").value = proj.base_model_path || "";
  $("targetWidth").value = proj.target_width || 832;
  $("targetHeight").value = proj.target_height || 1152;
  setModelFamily(proj.model_family || "sdxl");
  setTrainingGoal(proj.training_goal || "person");
  setVaeMode(proj.vae_mode || "baked");
  if (proj.vae_path) $("customVaePath").value = proj.vae_path;
  $("ponyScoreTagsToggle").checked = Boolean(proj.use_pony_score_tags);
  if ($("tagsOnlyCaptionsToggle")) $("tagsOnlyCaptionsToggle").checked = Boolean(proj.tags_only_captions);
  if ($("keepFullResToggle")) $("keepFullResToggle").checked = Boolean(proj.keep_full_resolution);
  setTrainingEngineUi("native");
  if ($("downloadDatasetZipBtn") && proj.slug) {
    $("downloadDatasetZipBtn").href = "/api/projects/" + encodeURIComponent(proj.slug) + "/dataset.zip";
  }
}

function setTrainingEngineUi() {
  const natRow = $("nativeAdvancedRow");
  if (natRow) natRow.classList.remove("hidden");
  const titleEl = $("trainPlanTitle");
  if (titleEl) titleEl.textContent = "Auto-Scaled Plinth Native Plan";
  const badge = $("trainEngineBadge");
  if (badge) {
    badge.textContent = "Plinth Native";
    badge.className = "badge emerald";
  }
}

async function saveCurrentDatasetToPod() {
  if (!state.project) return showToast("Save project setup first.");
  const hasCropped = (state.project.images || []).some((im) => im.cropped);
  if (!hasCropped) return showToast("Apply crops first before saving this dataset to the pod.");
  const defaultName = state.project.name || state.project.slug;
  const chosen = window.prompt("Snapshot name to save locally:", defaultName);
  if (chosen === null) return;
  try {
    const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/save-to-pod", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ snapshot_name: chosen.trim() || defaultName, overwrite: false }),
    });
    const s = res.snapshot || {};
    showToast(
      "Saved pod snapshot '" + (s.slug || defaultName) + "' (" + (s.image_count || 0) + " photos · sha256:" + (s.short_hash || "") + ")",
      5000
    );
  } catch (err) {
    showToast("Save to pod failed: " + err.message, 5000);
  }
}

async function openPodDatasetsModal() {
  const modal = $("podDatasetsModal");
  if (!modal) return;
  modal.classList.remove("hidden");
  await refreshPodDatasetsList();
}

function closePodDatasetsModal() {
  const modal = $("podDatasetsModal");
  if (modal) modal.classList.add("hidden");
}

async function refreshPodDatasetsList() {
  const listEl = $("podDatasetsList");
  if (!listEl) return;
  listEl.innerHTML = '<div class="empty-state">Loading pod snapshots…</div>';
  try {
    const res = await api("/api/pod-datasets");
    const snaps = res.snapshots || [];
    if (!snaps.length) {
      listEl.innerHTML = '<div class="empty-state">No pod dataset snapshots saved yet. Click <strong>Save to Pod</strong> on any cropped project to create one.</div>';
      return;
    }
    listEl.innerHTML = "";
    snaps.forEach((s) => {
      const row = document.createElement("div");
      row.className = "pod-snapshot-row";
      row.innerHTML =
        '<div class="pod-snapshot-info">' +
          '<div class="pod-snapshot-title"><strong>' + s.name + '</strong> ' +
            '<span class="badge cobalt">' + (s.training_goal || "person") + '</span> ' +
            '<span class="badge slate">sha256:' + (s.short_hash || "—") + '</span></div>' +
          '<div class="muted small">' +
            s.image_count + ' photos · ' + s.captions_count + ' captions · Trigger: <code>' + (s.trigger_word || "—") + '</code> · ' +
            s.target_width + '×' + s.target_height + ' · ' + s.total_size_mb + ' MB' +
          '</div>' +
        '</div>' +
        '<div class="row-actions">' +
          '<button type="button" class="btn primary sm clone-project-btn" title="Clone into a brand-new project">Clone to New Project</button>' +
          '<button type="button" class="btn secondary sm import-here-btn" title="Import into the current project">Import Here</button>' +
          '<button type="button" class="btn ghost sm delete-snap-btn" title="Delete pod snapshot">Delete</button>' +
        '</div>';

      row.querySelector(".clone-project-btn").onclick = async () => {
        const suggested = s.name + "_copy";
        const projName = window.prompt("New project name for cloned run:", suggested);
        if (projName === null) return;
        try {
          const out = await api("/api/pod-datasets/" + encodeURIComponent(s.slug) + "/clone", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ project_name: projName.trim() || suggested, training_engine: "native" }),
          });
          closePodDatasetsModal();
          await refreshProjectsList();
          if (out.project && out.project.slug) {
            $("projectSwitcher").value = out.project.slug;
            await loadProject(out.project.slug);
            goToStep(4);
          }
          showToast(
            "Cloned '" + s.name + "' into '" + (out.project ? out.project.name : suggested) + "' (" +
            (out.verified ? "SHA-256 verified ✓" : "ready") + ")",
            5000
          );
        } catch (err) {
          showToast("Clone failed: " + err.message, 5000);
        }
      };

      row.querySelector(".import-here-btn").onclick = async () => {
        if (!state.project) await saveSetup(false);
        try {
          const out = await api(
            "/api/projects/" + encodeURIComponent(state.project.slug) + "/import-pod/" + encodeURIComponent(s.slug),
            { method: "POST" }
          );
          closePodDatasetsModal();
          if (out.project) {
            state.project = out.project;
            syncProjectFieldsToUi(state.project);
          }
          state.readiness = out.readiness;
          if (out.images && out.images.length) {
            state.selectedImageId = out.images[0].id;
            state.selectedCaptionId = out.images[0].id;
          }
          renderGuideAndReadiness();
          renderPhotoGallery();
          renderCropper();
          renderCaptionGallery();
          renderCaptionInspector();
          if (state.step === 4) refreshTrainingView();
          showToast("Imported " + out.imported_count + " photos from snapshot '" + s.name + "'!", 4500);
        } catch (err) {
          showToast("Snapshot import failed: " + err.message, 5000);
        }
      };

      row.querySelector(".delete-snap-btn").onclick = async () => {
        if (!window.confirm("Delete saved snapshot '" + s.name + "'?")) return;
        try {
          await api("/api/pod-datasets/" + encodeURIComponent(s.slug), { method: "DELETE" });
          showToast("Deleted pod snapshot '" + s.name + "'.");
          await refreshPodDatasetsList();
        } catch (err) {
          showToast("Delete failed: " + err.message);
        }
      };

      listEl.appendChild(row);
    });
  } catch (err) {
    listEl.innerHTML = '<div class="empty-state">Failed to load pod snapshots: ' + err.message + '</div>';
  }
}

function wirePhaseAC1Events() {
  // Guard Download Dataset ZIP click when no cropped images exist
  if ($("downloadDatasetZipBtn")) {
    $("downloadDatasetZipBtn").addEventListener("click", (e) => {
      const hasCropped = state.project && (state.project.images || []).some((im) => im.cropped);
      if (!hasCropped) {
        e.preventDefault();
        showToast("Apply crops first before downloading the dataset ZIP.");
      }
    });
  }

  if ($("saveToPodStep2Btn")) $("saveToPodStep2Btn").onclick = saveCurrentDatasetToPod;
  if ($("saveToPodStep4Btn")) $("saveToPodStep4Btn").onclick = saveCurrentDatasetToPod;
  if ($("openPodDatasetsBtn")) $("openPodDatasetsBtn").onclick = openPodDatasetsModal;
  if ($("openPodDatasetsStep4Btn")) $("openPodDatasetsStep4Btn").onclick = openPodDatasetsModal;
  if ($("closePodDatasetsModalBtn")) $("closePodDatasetsModalBtn").onclick = closePodDatasetsModal;
  if ($("podDatasetsModal")) {
    $("podDatasetsModal").addEventListener("click", (e) => {
      if (e.target === $("podDatasetsModal")) closePodDatasetsModal();
    });
  }

  document.querySelectorAll("#trainEngineGroup .seg-btn").forEach((btn) => {
    btn.onclick = async () => {
      const eng = btn.dataset.engine || "native";
      setTrainingEngineUi(eng);
      if (!state.project) return;
      state.project.training_engine = eng;
      try {
        await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/engine", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ training_engine: eng }),
        });
        showToast("Training engine set to " + "Plinth Native");
        pollTrainingStatus(false);
      } catch (err) {
        showToast("Could not switch training engine: " + err.message);
      }
    };
  });
}

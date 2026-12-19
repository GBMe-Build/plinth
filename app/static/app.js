/* SDXL LoRA Studio — Frontend Controller (Zero-build vanilla ES2022) */

const state = {
  step: 1,
  health: null,
  projects: [],
  project: null,
  plan: null,
  readiness: null,
  selectedImageId: null,
  selectedCaptionId: null,
  modelFamily: "pony",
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
  cropNavBusy: false,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, duration = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), duration);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = (data && data.detail) || (typeof data === "string" ? data : "Request failed");
    throw new Error(detail);
  }
  return data;
}

function snapTo64(val) {
  const clamped = Math.max(256, Math.min(2048, Math.round(Number(val) || 832)));
  return Math.max(256, Math.min(2048, Math.round(clamped / 64) * 64));
}

function computeForgeUrl() {
  const { protocol, hostname, port } = window.location;
  if (hostname.includes("-8080.proxy.runpod.net")) {
    return protocol + "//" + hostname.replace("-8080.proxy.runpod.net", "-7860.proxy.runpod.net") + "/";
  }
  if (port === "8080") {
    return protocol + "//" + hostname + ":7860/";
  }
  return "http://localhost:7860/";
}

function goToStep(stepNum) {
  state.step = stepNum;
  document.querySelectorAll(".step-panel").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".step-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.step) === stepNum);
  });
  const panel = $("step-" + stepNum);
  if (panel) panel.classList.add("active");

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
  $("openForgeBtn").href = computeForgeUrl();
  wireEvents();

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
}

function updateCivitaiBadge(hasKey) {
  const badge = $("civitaiKeyBadge");
  if (hasKey) {
    badge.textContent = "Active in RAM";
    badge.className = "badge emerald";
  } else {
    badge.textContent = "Not set";
    badge.className = "badge slate";
  }
}

async function refreshLocalModels() {
  try {
    const data = await api("/api/models");
    const ckptSel = $("localCheckpointSelect");
    ckptSel.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = data.checkpoints.length
      ? "— Select a local checkpoint —"
      : "— No local checkpoints downloaded yet —";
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
  setModelFamily(state.project.model_family || "pony");
  setTrainingGoal(state.project.training_goal || "person");
  setVaeMode(state.project.vae_mode || "baked");
  if (state.project.vae_path) $("customVaePath").value = state.project.vae_path;
  $("ponyScoreTagsToggle").checked = Boolean(state.project.use_pony_score_tags);

  if (state.project.images && state.project.images.length > 0) {
    state.selectedImageId = state.project.images[0].id;
    const firstCropped = state.project.images.find((i) => i.cropped);
    state.selectedCaptionId = firstCropped ? firstCropped.id : null;
  } else {
    state.selectedImageId = null;
    state.selectedCaptionId = null;
  }

  $("downloadDatasetZipBtn").href = "/api/projects/" + encodeURIComponent(slug) + "/dataset.zip";
  renderGuideAndReadiness();
  renderPhotoGallery();
  renderCropper();
  renderCaptionGallery();
  renderCaptionInspector();
}

/* ========================================================================
   STEP 1: SETUP & MODEL DOWNLOADS
   ======================================================================== */

function setModelFamily(val) {
  state.modelFamily = val;
  document.querySelectorAll("#modelFamilyGroup .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.value === val);
  });
  const hints = {
    pony: "Pony uses rating tags & photo/realistic prefix (score tags off by default).",
    sdxl: "Standard SDXL uses clean natural language + booru tags without Pony rating/score tags.",
    illustrious: "Illustrious uses clean trigger + sentence + booru tags without Pony score tags.",
  };
  $("modelFamilyHint").textContent = hints[val] || "";
  $("ponyScoreToggleWrap").classList.toggle("hidden", val !== "pony");
}

function setTrainingGoal(val) {
  state.trainingGoal = val;
  document.querySelectorAll("#goalGrid .goal-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.goal === val);
  });
}

function setVaeMode(val) {
  state.vaeMode = val;
  document.querySelectorAll("#vaeModeGroup .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.value === val);
  });
  $("vaeFixPanel").classList.toggle("hidden", val !== "sdxl_fp16_fix");
  $("vaeCustomPanel").classList.toggle("hidden", val !== "custom");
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
    model_family: state.modelFamily,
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
    tile.onclick = () => {
      state.selectedImageId = img.id;
      renderPhotoGallery();
      renderCropper();
    };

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
    y = Math.max(0, Math.min(1 - h, (1 - h) * 0.35));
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
  const banner = $("upscaleWarningBanner");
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
    $("cropZoomSlider").disabled = true;
    $("upscaleWarningBanner").classList.add("hidden");
    $("imageWarningsList").innerHTML = "";
    $("cropperMeta").textContent = "Select a photo on the left to adjust framing";
    updateCropperNav();
    return;
  }

  $("cropperEmpty").classList.add("hidden");
  $("perImageFlipBtn").disabled = false;
  $("resetCropBtn").disabled = false;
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
      state.cropImgEl = imageEl;
      drawCropCanvas(img);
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
        img.target_width = sw;
        img.target_height = sh;
        img.crop = computeAutoCenterCropJS(img.width, img.height, sw, sh);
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
  showToast("Uploading " + fileList.length + " photo(s)…");

  try {
    const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/images", {
      method: "POST",
      body: fd,
    });
    state.project.images = res.images;
    state.readiness = res.readiness;
    if (!state.selectedImageId && res.images.length) {
      state.selectedImageId = res.images[0].id;
    }
    renderGuideAndReadiness();
    renderPhotoGallery();
    renderCropper();
    showToast("Uploaded " + res.added_count + " photo(s).");
  } catch (err) {
    showToast("Upload failed: " + err.message);
  }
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
  $("cropPrevBtn").disabled = state.cropNavBusy || idx <= 0;
  $("cropNextBtn").disabled = state.cropNavBusy || idx >= images.length - 1;
}

async function saveSingleCrop(img) {
  const res = await api(
    "/api/projects/" + encodeURIComponent(state.project.slug) + "/images/" + encodeURIComponent(img.id) + "/crop",
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_id: img.id,
        x: img.crop.x,
        y: img.crop.y,
        w: img.crop.w,
        h: img.crop.h,
        target_width: img.target_width,
        target_height: img.target_height,
      }),
    }
  );
  // Merge only this image back, so unsaved adjustments on other photos stay intact.
  if (res.image) {
    const images = cropperImages();
    const i = images.findIndex((x) => x.id === img.id);
    if (i >= 0) images[i] = res.image;
  }
  return res;
}

async function stepCropper(delta) {
  if (state.cropNavBusy || state.step !== 2) return;
  const images = cropperImages();
  const idx = images.findIndex((i) => i.id === state.selectedImageId);
  if (idx < 0) return;
  const nextIdx = idx + delta;
  if (nextIdx < 0 || nextIdx >= images.length) return;

  const current = images[idx];
  state.cropNavBusy = true;
  updateCropperNav();
  try {
    await saveSingleCrop(current);
  } catch (err) {
    state.cropNavBusy = false;
    updateCropperNav();
    showToast("Could not save crop: " + err.message);
    return;
  }
  state.cropNavBusy = false;
  const fresh = cropperImages();
  const target = fresh[nextIdx];
  if (target) state.selectedImageId = target.id;
  renderPhotoGallery();
  renderCropper();
  const tile = document.querySelector("#photoGallery .photo-tile.selected");
  if (tile && tile.scrollIntoView) tile.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

async function applyAllCrops() {
  if (!state.project || !state.project.images || !state.project.images.length) {
    return showToast("Upload at least one photo first.");
  }
  const crops = state.project.images.map((img) => ({
    image_id: img.id,
    x: img.crop.x,
    y: img.crop.y,
    w: img.crop.w,
    h: img.crop.h,
    target_width: img.target_width,
    target_height: img.target_height,
  }));

  try {
    const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/crop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ crops, output_format: "png" }),
    });
    state.project.images = res.images;
    state.project.cropped_dir = res.cropped_dir;
    state.plan = res.plan;
    if (res.images.length) state.selectedCaptionId = res.images[0].id;
    showToast(
      "Cropped " + res.cropped_count + " photos" +
      (res.mixed_orientations ? " (mixed orientations detected — Kohya bucketing enabled)" : "")
    );
    goToStep(3);
  } catch (err) {
    showToast("Crop failed: " + err.message);
  }
}

/* ========================================================================
   STEP 3: LOCAL JOYCAPTION & CAPTION REVIEW
   ======================================================================== */

function renderCaptionGallery() {
  const grid = $("captionGallery");
  const cropped = ((state.project && state.project.images) || []).filter((i) => i.cropped);
  $("captionGalleryCount").textContent = String(cropped.length);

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
    tile.onclick = () => {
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
  renderTagChips(img);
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
   STEP 4: TRAINING PLAN, KOHYA RUNNER & FORGE NEO HANDOFF
   ======================================================================== */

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

    const prompts = state.project.sample_prompts || [];
    $("samplePromptsTextarea").value = prompts.join("\n");
    await pollTrainingStatus(false);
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
  };
}

async function pollTrainingStatus(keepPolling = true) {
  if (!state.project) return;
  clearTimeout(state.trainPollTimer);
  try {
    const st = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/status");
    const running = st.status === "running" || st.status === "stopping";

    $("startTrainingBtn").classList.toggle("hidden", running);
    $("stopTrainingBtn").classList.toggle("hidden", !running);

    const badge = $("trainStatusBadge");
    badge.textContent = st.status.toUpperCase();
    badge.className =
      "badge " +
      (st.status === "completed" ? "emerald" : st.status === "running" ? "cobalt" : st.status === "error" ? "amber" : "slate");

    const lossStr = st.loss != null ? " · Loss " + st.loss.toFixed(4) : "";
    $("trainMetricsText").textContent =
      "Step " + st.current_step + " / " + st.total_steps + " · Epoch " + st.current_epoch + " / " + st.total_epochs + lossStr;
    $("trainProgressBar").style.width = (st.percent || 0) + "%";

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
        const row = document.createElement("div");
        row.className = "epoch-row";
        row.innerHTML =
          '<div class="epoch-info"><strong>' + ep.filename + '</strong><span class="muted small">' +
          ep.size_mb + ' MB · Linked to Forge Neo</span></div>' +
          '<div class="row-actions">' +
          '<button type="button" class="btn secondary sm copy-prompt-btn">Copy Forge Prompt</button>' +
          '<a href="/api/projects/' + encodeURIComponent(state.project.slug) + "/epochs/" + encodeURIComponent(ep.filename) +
          '" class="btn primary sm">Download LoRA</a></div>';
        row.querySelector(".copy-prompt-btn").onclick = async () => {
          try {
            await navigator.clipboard.writeText(ep.forge_prompt);
            showToast("Copied Forge Neo prompt with <lora:...> tag!");
          } catch {
            showToast(ep.forge_prompt, 5000);
          }
        };
        epochsEl.appendChild(row);
      });
    } else {
      epochsEl.innerHTML = '<div class="empty-state">Finished epoch .safetensors files will appear here as soon as Epoch 1 completes.</div>';
    }

    const samplesEl = $("samplesGrid");
    if (st.samples && st.samples.length) {
      samplesEl.innerHTML = st.samples
        .map(
          (s) =>
            '<div class="sample-card"><img src="/api/projects/' +
            encodeURIComponent(state.project.slug) + "/samples/" + encodeURIComponent(s.filename) +
            "?t=" + Math.floor(s.mtime) + '" alt="" loading="lazy" /><span>' + s.filename + "</span></div>"
        )
        .join("");
    } else {
      samplesEl.innerHTML = '<div class="empty-state">Preview renders appear automatically after each epoch.</div>';
    }

    $("rawLogOutput").textContent = st.logs && st.logs.length ? st.logs.join("\n") : "No training output yet.";

    if (keepPolling && running) {
      state.trainPollTimer = setTimeout(() => pollTrainingStatus(true), 2000);
    }
  } catch (err) {
    console.warn("Training poll error:", err);
  }
}

/* ========================================================================
   EVENT WIRING
   ======================================================================== */

function wireEvents() {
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

  $("saveKeyBtn").onclick = async () => {
    const key = $("civitaiApiKey").value.trim();
    if (!key) return showToast("Paste your Civitai API key first.");
    try {
      await api("/api/session/civitai-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: key }),
      });
      $("civitaiApiKey").value = "";
      updateCivitaiBadge(true);
      showToast("Civitai API key stored in session memory only.");
    } catch (err) {
      showToast(err.message);
    }
  };

  $("clearKeyBtn").onclick = async () => {
    await api("/api/session/civitai-key", { method: "DELETE" });
    $("civitaiApiKey").value = "";
    updateCivitaiBadge(false);
    showToast("Civitai API key cleared from memory.");
  };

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
  };
  $("localVaeSelect").onchange = (e) => {
    if (e.target.value) $("customVaePath").value = e.target.value;
  };
  $("saveSetupBtn").onclick = () => saveSetup(true);

  $("targetWidth").onchange = () => updateGlobalResolution($("targetWidth").value, $("targetHeight").value);
  $("targetHeight").onchange = () => updateGlobalResolution($("targetWidth").value, $("targetHeight").value);
  $("globalFlipBtn").onclick = () => updateGlobalResolution($("targetHeight").value, $("targetWidth").value);

  document.querySelectorAll(".preset-chips .chip").forEach((ch) => {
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
      const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/import-zip", {
        method: "POST",
        body: fd,
      });
      state.project.images = res.images;
      state.readiness = res.readiness;
      if (res.images.length) {
        state.selectedImageId = res.images[0].id;
        state.selectedCaptionId = res.images[0].id;
      }
      renderGuideAndReadiness();
      renderPhotoGallery();
      renderCropper();
      showToast("Imported " + res.imported_count + " photos and " + res.captions_count + " captions from ZIP!");
    } catch (err) {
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

  $("cropPrevBtn").onclick = () => stepCropper(-1);
  $("cropNextBtn").onclick = () => stepCropper(1);

  document.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    if (state.step !== 2 || e.altKey || e.ctrlKey || e.metaKey) return;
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
    const img = ((state.project && state.project.images) || []).find((i) => i.id === state.selectedCaptionId);
    if (!img) return;
    const rawEdited = $("captionRawInput").value.trim();
    const sentence = $("captionSentenceInput").value.trim();
    const payload =
      rawEdited !== (img.caption_raw || "").trim()
        ? { raw_caption: rawEdited }
        : { sentence, tags: img.caption_tags || [] };

    try {
      const res = await api(
        "/api/projects/" + encodeURIComponent(state.project.slug) + "/captions/" + encodeURIComponent(img.id),
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      Object.assign(img, res.image);
      renderCaptionGallery();
      renderCaptionInspector();
      showToast("Caption saved to .txt file.");
    } catch (err) {
      showToast(err.message);
    }
  };

  $("toggleAdvancedBtn").onclick = () => {
    $("advancedDrawer").classList.toggle("hidden");
  };

  $("applyOverridesBtn").onclick = async () => {
    if (!state.project) return;
    try {
      const res = await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readAdvancedOverrides()),
      });
      state.plan = res.plan;
      renderTrainingPlan(res.plan);
      showToast("Training plan recalculated.");
    } catch (err) {
      showToast(err.message);
    }
  };

  $("savePromptsBtn").onclick = async () => {
    if (!state.project) return;
    const prompts = $("samplePromptsTextarea").value.split("\n").map((s) => s.trim()).filter(Boolean);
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
    const prompts = $("samplePromptsTextarea").value.split("\n").map((s) => s.trim()).filter(Boolean);
    try {
      await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          overrides: readAdvancedOverrides(),
          sample_prompts: prompts,
          dry_run: false,
        }),
      });
      showToast("Kohya SDXL training started!");
      pollTrainingStatus(true);
    } catch (err) {
      showToast("Cannot start training: " + err.message, 5000);
    }
  };

  $("stopTrainingBtn").onclick = async () => {
    if (!state.project) return;
    try {
      await api("/api/projects/" + encodeURIComponent(state.project.slug) + "/training/stop", { method: "POST" });
      showToast("Stopping training cleanly — already-saved epochs are preserved.");
      pollTrainingStatus(false);
    } catch (err) {
      showToast(err.message);
    }
  };
}

document.addEventListener("DOMContentLoaded", init);

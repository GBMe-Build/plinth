/* ============================================================================
 * Plinth — Topaz-Style Photo Upscaling (Generate -> Upscale Sub-View)
 * ============================================================================ */

(function () {
  "use strict";

  const STORAGE_KEY = "plinth.upscale.settings";
  const EXCLUDED_UPSCALERS = new Set([
    "none",
    "latent",
    "latent (bicubic)",
    "latent (nearest)",
    "lanczos",
  ]);
  const LARGE_MP_THRESHOLD = 32.0;

  const $ = (id) => document.getElementById(id);

  function toast(msg, ms = 3200) {
    if (typeof window.showToast === "function") window.showToast(msg, ms);
    else console.log("[upscale]", msg);
  }

  const upState = {
    sourceFile: null,      // File | Blob
    sourceUrl: "",         // object URL or remote URL for preview
    sourceObjectUrl: "",   // revoke when replaced
    sourcePath: "",        // optional server path (e.g. /api/gallery/file/...)
    sourceName: "",
    sourceOrigin: "",      // "" | "generate" | "gallery"
    sourceWidth: 0,
    sourceHeight: 0,
    sourceToken: 0,        // increments every time a new source photo is loaded
    resultSourceToken: -1, // sourceToken that produced lastResult

    // Immutable copy of the photo the user loaded. Every run (main button or re-run after
    // changing settings) uploads THIS, never a previous upscaled result.
    originalSourceFile: null,
    originalSourceName: "",

    upscalers: [],
    checkpoints: [],

    scaleMode: "2",        // "2" | "4" | "custom"
    customScale: 2.5,
    detailStrength: 0.0,
    detailCheckpoint: "auto",
    tileSize: 512,
    tileOverlap: 64,
    outputFormat: "png",
    jpgQuality: 95,

    viewMode: "split",     // "split" | "before" | "after"
    splitPct: 50,
    zoom100: false,

    running: false,
    activeJobId: null,
    pollTimer: null,
    lastResult: null,      // completed job object (kept visible while a new run is in progress)
  };

  function loadSettings() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (!saved || typeof saved !== "object") return;
      if (["2", "4", "custom"].includes(String(saved.scaleMode || ""))) {
        upState.scaleMode = String(saved.scaleMode);
      }
      if (typeof saved.customScale === "number" && saved.customScale >= 1 && saved.customScale <= 4) {
        upState.customScale = saved.customScale;
      }
      if (typeof saved.detailStrength === "number" && saved.detailStrength >= 0 && saved.detailStrength <= 0.6) {
        upState.detailStrength = saved.detailStrength;
      }
      if (typeof saved.detailCheckpoint === "string" && saved.detailCheckpoint) {
        upState.detailCheckpoint = saved.detailCheckpoint;
      }
      if ([512, 768, 1024].includes(Number(saved.tileSize))) {
        upState.tileSize = Number(saved.tileSize);
      }
      if ([32, 64, 128].includes(Number(saved.tileOverlap))) {
        upState.tileOverlap = Number(saved.tileOverlap);
      }
      if (["png", "jpg", "webp"].includes(String(saved.outputFormat || ""))) {
        upState.outputFormat = String(saved.outputFormat);
      }
      if (typeof saved.jpgQuality === "number" && saved.jpgQuality >= 50 && saved.jpgQuality <= 100) {
        upState.jpgQuality = saved.jpgQuality;
      }
      if (typeof saved.upscalerModel === "string") {
        upState.preferredUpscaler = saved.upscalerModel;
      }
    } catch (_err) {
      // Ignore corrupt localStorage
    }
  }

  function saveSettings() {
    try {
      const sel = $("upscaleModelSelect");
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          upscalerModel: sel ? sel.value : upState.preferredUpscaler || "",
          scaleMode: upState.scaleMode,
          customScale: upState.customScale,
          detailStrength: upState.detailStrength,
          detailCheckpoint: upState.detailCheckpoint,
          tileSize: upState.tileSize,
          tileOverlap: upState.tileOverlap,
          outputFormat: upState.outputFormat,
          jpgQuality: upState.jpgQuality,
        })
      );
    } catch (_err) {
      // Ignore storage quota issues
    }
  }

  function getActiveScale() {
    if (upState.scaleMode === "2") return 2.0;
    if (upState.scaleMode === "4") return 4.0;
    const v = parseFloat($("upscaleCustomScaleInput") ? $("upscaleCustomScaleInput").value : upState.customScale);
    if (!Number.isFinite(v)) return 2.0;
    return Math.max(1.0, Math.min(4.0, Math.round(v * 10) / 10));
  }

  function isUpscaleActive() {
    const viewGen = $("view-generate");
    const panel = $("genSubView-upscale");
    return Boolean(
      viewGen && viewGen.classList.contains("active") &&
      panel && !panel.classList.contains("hidden")
    );
  }

  // -------------------------------------------------------------------------
  // Models & Checkpoints Sync
  // -------------------------------------------------------------------------

  async function refreshUpscalers(modelsData) {
    try {
      let data = modelsData;
      if (!data) {
        const res = await fetch("/api/engine/models");
        if (res.ok) data = await res.json();
      }
      if (!data) return;

      const rawUps = Array.isArray(data.upscalers) ? data.upscalers : [];
      const filtered = rawUps.filter((u) => {
        const low = String(u || "").trim().toLowerCase();
        return low && !EXCLUDED_UPSCALERS.has(low);
      });
      upState.upscalers = filtered;

      const sel = $("upscaleModelSelect");
      const emptyBox = $("upscaleNoModelEmpty");
      if (sel) {
        const prev = sel.value || upState.preferredUpscaler || "";
        sel.innerHTML = "";
        if (filtered.length === 0) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "No upscaler installed";
          sel.appendChild(opt);
          sel.disabled = true;
          if (emptyBox) emptyBox.classList.remove("hidden");
        } else {
          sel.disabled = false;
          if (emptyBox) emptyBox.classList.add("hidden");
          filtered.forEach((name) => {
            const opt = document.createElement("option");
            opt.value = name;
            opt.textContent = name;
            sel.appendChild(opt);
          });
          if (prev && filtered.includes(prev)) {
            sel.value = prev;
          } else {
            const findPref = (needles) =>
              filtered.find((u) => {
                const low = u.toLowerCase();
                return needles.some((n) => low.includes(n));
              });
            const preferred =
              findPref(["4xrealwebphoto_v4_dat2", "realwebphoto"]) ||
              findPref(["4xnomos2_hq_dat2", "nomos2_hq", "nomos2"]) ||
              findPref(["4x-ultrasharp", "ultrasharp"]);
            sel.value = preferred || filtered[0];
          }
        }
      }

      const rawCkpts = Array.isArray(data.checkpoints) ? data.checkpoints : [];
      upState.checkpoints = rawCkpts.map((c) => (typeof c === "string" ? c : c.name || c.filename || "")).filter(Boolean);
      const ckptSel = $("upscaleDetailCkptSelect");
      if (ckptSel) {
        const prevC = ckptSel.value || upState.detailCheckpoint || "auto";
        ckptSel.innerHTML = "";
        const autoOpt = document.createElement("option");
        autoOpt.value = "auto";
        autoOpt.textContent = "Auto (current Generate checkpoint)";
        ckptSel.appendChild(autoOpt);
        upState.checkpoints.forEach((name) => {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          ckptSel.appendChild(opt);
        });
        if (prevC && Array.from(ckptSel.options).some((o) => o.value === prevC)) {
          ckptSel.value = prevC;
        } else {
          ckptSel.value = "auto";
        }
        upState.detailCheckpoint = ckptSel.value;
      }

      updateAdvancedSummary();
      updateActionState();
    } catch (err) {
      console.warn("[upscale] refreshUpscalers error:", err);
    }
  }

  function selectUpscaler(name) {
    const sel = $("upscaleModelSelect");
    if (!sel || !name) return;
    const stem = String(name).replace(/\.(safetensors|pth|pt)$/i, "").toLowerCase();
    const match = Array.from(sel.options).find(
      (o) => o.value.toLowerCase() === String(name).toLowerCase() || o.value.toLowerCase() === stem
    );
    if (match) {
      sel.value = match.value;
      upState.preferredUpscaler = match.value;
      saveSettings();
      updateActionState();
    }
  }

  // -------------------------------------------------------------------------
  // Source Image Loading & Metadata
  // -------------------------------------------------------------------------

  function clearSourceImage() {
    if (upState.sourceObjectUrl) {
      URL.revokeObjectURL(upState.sourceObjectUrl);
      upState.sourceObjectUrl = "";
    }
    upState.sourceFile = null;
    upState.sourceUrl = "";
    upState.sourcePath = "";
    upState.sourceName = "";
    upState.sourceOrigin = "";
    upState.sourceWidth = 0;
    upState.sourceHeight = 0;
    upState.originalSourceFile = null;
    upState.originalSourceName = "";
    upState.sourceToken += 1;
    if ($("upscaleFileInput")) $("upscaleFileInput").value = "";
    renderSourceCard();
    if (!upState.lastResult) {
      renderComparisonStage();
    }
    updateActionState();
  }

  function probeImageDims(url) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve({ width: im.naturalWidth, height: im.naturalHeight });
      im.onerror = () => reject(new Error("Could not read image dimensions."));
      im.src = url;
    });
  }

  async function loadSourceFromFile(file, opts = {}) {
    if (!file) return;
    const okTypes = ["image/png", "image/jpeg", "image/webp"];
    const name = file.name || opts.filename || "photo.png";
    if (file.type && !okTypes.includes(file.type) && !/\.(png|jpe?g|webp)$/i.test(name)) {
      toast("Please choose a PNG, JPG, or WebP image.");
      return;
    }
    if (upState.sourceObjectUrl) {
      URL.revokeObjectURL(upState.sourceObjectUrl);
      upState.sourceObjectUrl = "";
    }
    const objUrl = URL.createObjectURL(file);
    try {
      const dims = await probeImageDims(objUrl);
      upState.sourceObjectUrl = objUrl;
      upState.sourceFile = file;
      upState.sourceUrl = objUrl;
      upState.sourcePath = opts.sourcePath || "";
      upState.sourceName = name;
      upState.sourceOrigin = opts.origin || "";
      upState.sourceWidth = dims.width;
      upState.sourceHeight = dims.height;
      upState.originalSourceFile = file;
      upState.originalSourceName = name;
      upState.sourceToken += 1;
      renderSourceCard();
      renderComparisonStage();
      updateActionState();
    } catch (err) {
      URL.revokeObjectURL(objUrl);
      toast(err.message || "Could not load image.");
    }
  }

  async function sendToUpscale(payload) {
    if (!payload) return;
    if (typeof window.setWorkspaceMode === "function") {
      window.setWorkspaceMode("generate");
    }
    if (window.PlinthNative && typeof window.PlinthNative.switchGenSubView === "function") {
      window.PlinthNative.switchGenSubView("upscale");
    }

    let url = payload.url || payload.dataUrl || "";
    const filename = payload.filename || "photo.png";
    // Never load a previous upscaled RESULT as the source (that compounds size on every re-run).
    const resultMatch = url.match(/^(\/api\/upscale\/jobs\/[a-f0-9]{12,32})\/(result|download)(?:\?.*)?$/);
    if (resultMatch) url = resultMatch[1] + "/source";
    const origin = payload.origin || "";
    let sourcePath = payload.sourcePath || (url.startsWith("/api/gallery/file/") ? url : "");
    const pathResultMatch = String(sourcePath).match(/^(\/api\/upscale\/jobs\/[a-f0-9]{12,32})\/(result|download)(?:\?.*)?$/);
    if (pathResultMatch) sourcePath = pathResultMatch[1] + "/source";

    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error("Failed to load photo.");
      const blob = await resp.blob();
      const file = new File([blob], filename, { type: blob.type || "image/png" });
      await loadSourceFromFile(file, { filename, origin, sourcePath });
      toast("Photo loaded into Upscale.");
    } catch (err) {
      toast("Could not load photo into Upscale: " + err.message, 4500);
    }
  }

  function renderSourceCard() {
    const emptyEl = $("upscaleDropEmpty");
    const loadedEl = $("upscaleDropLoaded");
    const badgeEl = $("upscaleSourceBadge");
    if (!emptyEl || !loadedEl) return;

    if (!upState.sourceUrl) {
      emptyEl.classList.remove("hidden");
      loadedEl.classList.add("hidden");
      if (badgeEl) badgeEl.classList.add("hidden");
      return;
    }

    emptyEl.classList.add("hidden");
    loadedEl.classList.remove("hidden");
    if ($("upscaleSourceThumb")) $("upscaleSourceThumb").src = upState.sourceUrl;
    if ($("upscaleSourceName")) {
      $("upscaleSourceName").textContent = upState.sourceName || "photo.png";
      $("upscaleSourceName").title = upState.sourceName || "";
    }

    if (badgeEl) {
      if (upState.sourceOrigin === "generate") {
        badgeEl.textContent = "From Generate";
        badgeEl.classList.remove("hidden");
      } else if (upState.sourceOrigin === "gallery") {
        badgeEl.textContent = "From Gallery";
        badgeEl.classList.remove("hidden");
      } else {
        badgeEl.classList.add("hidden");
      }
    }

    updateTargetDimsDisplay();
  }

  function updateTargetDimsDisplay() {
    const dimsEl = $("upscaleDimsLine");
    const pillEl = $("upscaleMpPill");
    if (!dimsEl || !pillEl || !upState.sourceWidth || !upState.sourceHeight) return;

    const scale = getActiveScale();
    const tw = Math.max(1, Math.round(upState.sourceWidth * scale));
    const th = Math.max(1, Math.round(upState.sourceHeight * scale));
    const mp = (tw * th) / 1e6;

    dimsEl.textContent = upState.sourceWidth + "×" + upState.sourceHeight + " → " + tw + "×" + th;
    if (mp > LARGE_MP_THRESHOLD) {
      pillEl.className = "badge amber";
      pillEl.textContent = mp.toFixed(1) + " MP · Large output · may be slow";
    } else {
      pillEl.className = "badge slate";
      pillEl.textContent = mp.toFixed(1) + " MP";
    }
  }

  // -------------------------------------------------------------------------
  // Controls & Hints
  // -------------------------------------------------------------------------

  function updateDetailUi() {
    const val = upState.detailStrength;
    if ($("upscaleDetailVal")) $("upscaleDetailVal").textContent = val.toFixed(2);
    const hint = $("upscaleDetailHint");
    if (hint) {
      hint.classList.remove("upscale-detail-warn");
      if (val <= 0.001) {
        hint.textContent = "Pure upscale (exact original, no diffusion)";
      } else if (val <= 0.25) {
        hint.textContent = "Locked micro-detail (color & structure preserved)";
      } else if (val <= 0.45) {
        hint.textContent = "Stronger micro-texture (color & lighting locked)";
      } else {
        hint.textContent = "Heavy micro-detail (may look over-textured)";
        hint.classList.add("upscale-detail-warn");
      }
    }
    const ckptSel = $("upscaleDetailCkptSelect");
    if (ckptSel) {
      ckptSel.disabled = val <= 0.001;
    }
    updateAdvancedSummary();
    updateActionState();
  }

  function updateAdvancedSummary() {
    const el = $("upscaleAdvancedSummary");
    if (!el) return;
    const ckptLabel = upState.detailCheckpoint === "auto" ? "Auto" : upState.detailCheckpoint;
    const fmtLabel = String(upState.outputFormat || "png").toUpperCase();
    el.textContent = "Checkpoint: " + ckptLabel + " · Tile " + upState.tileSize + " / " + upState.tileOverlap + " · " + fmtLabel;
    const jpgWrap = $("upscaleJpgQualityWrap");
    if (jpgWrap) jpgWrap.classList.toggle("hidden", upState.outputFormat !== "jpg");
  }

  function updateActionState() {
    const runBtn = $("upscaleRunBtn");
    const cancelBtn = $("upscaleCancelBtn");
    const helper = $("upscaleDisabledHelper");
    if (!runBtn) return;

    if (upState.running) {
      runBtn.disabled = true;
      runBtn.textContent = "Upscaling…";
      if (cancelBtn) cancelBtn.classList.remove("hidden");
      if (helper) helper.textContent = "";
      return;
    }

    runBtn.textContent = "Upscale Photo";
    if (cancelBtn) cancelBtn.classList.add("hidden");

    let reason = "";
    if (!upState.sourceUrl) {
      reason = "Add a photo to upscale.";
    } else if (!upState.upscalers.length) {
      reason = "Install an upscaler model first.";
    } else if (upState.detailStrength > 0.001 && !upState.checkpoints.length) {
      reason = "Choose a detail checkpoint.";
    }

    runBtn.disabled = Boolean(reason);
    if (helper) helper.textContent = reason;
  }

  function syncControlsFromState() {
    const seg = $("upscaleScaleSeg");
    if (seg) {
      seg.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.scale === upState.scaleMode);
      });
    }
    if ($("upscaleCustomScaleWrap")) {
      $("upscaleCustomScaleWrap").classList.toggle("hidden", upState.scaleMode !== "custom");
    }
    if ($("upscaleCustomScaleInput")) $("upscaleCustomScaleInput").value = String(upState.customScale);
    if ($("upscaleDetailSlider")) $("upscaleDetailSlider").value = String(upState.detailStrength);
    if ($("upscaleTileSizeSelect")) $("upscaleTileSizeSelect").value = String(upState.tileSize);
    if ($("upscaleTileOverlapSelect")) $("upscaleTileOverlapSelect").value = String(upState.tileOverlap);
    if ($("upscaleFormatSelect")) $("upscaleFormatSelect").value = upState.outputFormat;
    if ($("upscaleJpgQualityInput")) $("upscaleJpgQualityInput").value = String(upState.jpgQuality);
    updateDetailUi();
    updateTargetDimsDisplay();
    updateAdvancedSummary();
    updateActionState();
  }

  // -------------------------------------------------------------------------
  // Interactive Before / After Comparison
  // -------------------------------------------------------------------------

  function setSplitPercent(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    upState.splitPct = clamped;
    const stage = $("upscaleCompareStage");
    if (stage) stage.style.setProperty("--split", clamped.toFixed(2) + "%");
    const vp = $("upscaleCompareViewport");
    if (vp) vp.setAttribute("aria-valuenow", String(Math.round(clamped)));
  }

  function setViewMode(mode) {
    upState.viewMode = mode;
    const seg = $("upscaleViewModeSeg");
    if (seg) {
      seg.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.mode === mode);
      });
    }
    const stage = $("upscaleCompareStage");
    if (stage) {
      stage.classList.toggle("mode-before", mode === "before");
      stage.classList.toggle("mode-after", mode === "after");
    }
  }

  function hasSourceTokenMismatch() {
    return upState.resultSourceToken !== upState.sourceToken;
  }

  function renderComparisonStage() {
    const stage = $("upscaleCompareStage");
    const emptyEl = $("upscaleResultEmpty");
    const vp = $("upscaleCompareViewport");
    const beforeImg = $("upscaleBeforeImg");
    const afterImg = $("upscaleAfterImg");
    const footer = $("upscaleResultFooter");
    const zoomBtn = $("upscaleZoomToggleBtn");
    const fsBtn = $("upscaleFullscreenBtn");
    if (!stage || !emptyEl || !vp) return;

    // Only show a result that was produced from the CURRENT source photo. After loading a
    // different photo, show that photo instead of the previous (already upscaled) result.
    const hasResult = Boolean(
      upState.lastResult &&
      upState.lastResult.result_url &&
      (!upState.sourceUrl || !hasSourceTokenMismatch())
    );
    const hasSource = Boolean(upState.sourceUrl);

    if (!hasResult && !hasSource) {
      emptyEl.classList.remove("hidden");
      vp.classList.add("hidden");
      stage.classList.add("no-result");
      if (footer) footer.classList.add("hidden");
      if (zoomBtn) zoomBtn.disabled = true;
      if (fsBtn) fsBtn.disabled = true;
      return;
    }

    emptyEl.classList.add("hidden");
    vp.classList.remove("hidden");
    if (zoomBtn) zoomBtn.disabled = false;
    if (fsBtn) fsBtn.disabled = false;

    if (hasResult) {
      stage.classList.remove("no-result");
      const job = upState.lastResult;
      const cacheBust = "?t=" + encodeURIComponent(job.job_id);
      if (beforeImg) beforeImg.src = job.source_url + cacheBust;
      if (afterImg) afterImg.src = job.result_url + cacheBust;
      setSplitPercent(upState.splitPct);
      setViewMode(upState.viewMode);
      renderFooter(job);
    } else {
      // Source loaded but no result yet: show source cleanly
      stage.classList.add("no-result");
      if (beforeImg) beforeImg.src = upState.sourceUrl;
      if (afterImg) afterImg.src = upState.sourceUrl;
      if (footer) footer.classList.add("hidden");
    }
  }

  function renderFooter(job) {
    const footer = $("upscaleResultFooter");
    const dlBtn = $("upscaleDownloadBtn");
    const saveBtn = $("upscaleSaveGalleryBtn");
    const pngBtn = $("upscaleSendPngInfoBtn");
    const metaEl = $("upscaleResultMeta");
    const warnEl = $("upscaleWarningBanner");
    if (!footer) return;

    footer.classList.remove("hidden");
    if (warnEl) {
      const warnText = String(job.warning || "").trim();
      if (warnText) {
        warnEl.textContent = warnText;
        warnEl.classList.remove("hidden");
      } else {
        warnEl.textContent = "";
        warnEl.classList.add("hidden");
      }
    }
    const fmt = String(job.output_format || "png").toUpperCase();
    const dims = (job.output_width || 0) + "×" + (job.output_height || 0);
    if (dlBtn) {
      dlBtn.href = job.download_url || (job.result_url + "?download=1");
      dlBtn.download = job.download_filename || ("upscaled." + (job.output_format || "png"));
      dlBtn.textContent = "Download " + fmt + " · " + dims;
    }
    if (saveBtn) {
      if (job.saved_to_gallery) {
        saveBtn.textContent = "Saved ✓";
        saveBtn.disabled = true;
      } else {
        saveBtn.textContent = "Save to Gallery";
        saveBtn.disabled = false;
      }
    }
    if (pngBtn) {
      pngBtn.classList.toggle("hidden", String(job.output_format || "png").toLowerCase() !== "png");
    }
    if (metaEl) {
      const detailTxt = job.detail_strength > 0 ? "Detail " + Number(job.detail_strength).toFixed(2) : "Pure upscale";
      const elapsedTxt = typeof job.elapsed_sec === "number" ? job.elapsed_sec.toFixed(1) + "s" : "";
      const diag = job.diagnostics && typeof job.diagnostics === "object" ? job.diagnostics : {};
      const modelFile = String(diag.model_file || "");
      const modelArch = String(diag.model_arch || "");
      const modelLabel = (job.upscaler_model || "Upscaler") + (modelArch && modelArch !== "resample" ? " (" + modelArch + ")" : "");
      metaEl.textContent = [
        modelLabel,
        Number(job.scale || 2).toFixed(1).replace(/\.0$/, "") + "×",
        detailTxt,
        elapsedTxt,
      ].filter(Boolean).join(" · ");
      if (modelFile) metaEl.title = "Upscaler file: " + String(diag.model_path || modelFile);
    }
  }

  // -------------------------------------------------------------------------
  // Run / Poll / Cancel Upscale Job
  // -------------------------------------------------------------------------

  function showLoadingOverlay(visible, stageLabel, pct, elapsedSec) {
    const ov = $("upscaleLoadingOverlay");
    if (!ov) return;
    ov.classList.toggle("hidden", !visible);
    if (!visible) return;
    if ($("upscaleProgressStage")) $("upscaleProgressStage").textContent = stageLabel || "Preparing…";
    const p = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    const el = Number(elapsedSec || 0).toFixed(1) + "s";
    if ($("upscaleProgressStats")) $("upscaleProgressStats").textContent = p + "% · " + el;
    if ($("upscaleProgressFill")) $("upscaleProgressFill").style.width = p + "%";
    ov.classList.toggle("is-indeterminate", !(p > 0));
    const track = ov.querySelector(".progress-track");
    if (track) track.setAttribute("aria-valuenow", String(p));
  }

  function formatStageLabel(job) {
    const st = String(job.stage || "preparing");
    if (st === "preparing") return "Preparing…";
    if (st === "upscaling") {
      if (job.tile_total > 0) return "Upscaling tiles (" + job.tile_current + "/" + job.tile_total + ")…";
      return "Upscaling tiles…";
    }
    if (st === "detailing") {
      if (job.tile_total > 0) return "Adding subtle detail (" + job.tile_current + "/" + job.tile_total + ")…";
      return "Adding subtle detail…";
    }
    if (st === "saving") return "Saving…";
    return job.message || "Working…";
  }

  async function startUpscaleRun() {
    if (upState.running) return;
    if (!upState.sourceFile && !upState.sourcePath) {
      toast("Add a photo to upscale.");
      return;
    }
    const modelSel = $("upscaleModelSelect");
    const upscalerModel = modelSel ? modelSel.value : "";
    if (!upscalerModel) {
      toast("Install an upscaler model first.");
      return;
    }

    saveSettings();
    upState.running = true;
    updateActionState();
    showLoadingOverlay(true, "Preparing…", 2, 0);

    try {
      const fd = new FormData();
      // Always submit the immutable original photo loaded by the user.
      const runFile = upState.originalSourceFile || upState.sourceFile;
      if (runFile) {
        fd.append("file", runFile, upState.originalSourceName || upState.sourceName || "photo.png");
      } else if (/\/api\/upscale\/jobs\/[a-f0-9]{12,32}\/(result|download)/.test(upState.sourcePath || "")) {
        throw new Error("Refusing to re-upscale a previous result. Load the original photo again.");
      } else {
        fd.append("source_path", upState.sourcePath);
      }
      fd.append("upscaler_model", upscalerModel);
      fd.append("scale", String(getActiveScale()));
      fd.append("detail_strength", String(upState.detailStrength));
      fd.append("detail_checkpoint", upState.detailCheckpoint || "auto");
      fd.append("tile_size", String(upState.tileSize));
      fd.append("tile_overlap", String(upState.tileOverlap));
      fd.append("output_format", upState.outputFormat || "png");
      fd.append("jpg_quality", String(upState.jpgQuality || 95));

      const res = await fetch("/api/upscale/jobs", { method: "POST", body: fd });
      const ct = res.headers.get("content-type") || "";
      const data = ct.includes("application/json") ? await res.json().catch(() => ({})) : await res.text();
      if (!res.ok || !data || typeof data !== "object" || !data.job) {
        const raw = (data && typeof data === "object" ? data.detail : String(data || ""));
        const msg = typeof window.formatHttpErrorMessage === "function"
          ? window.formatHttpErrorMessage(res.status, raw, "Could not start upscale job.")
          : (raw || "Could not start upscale job.");
        throw new Error(msg);
      }
      upState.activeJobId = data.job.job_id;
      pollActiveJob();
    } catch (err) {
      upState.running = false;
      upState.activeJobId = null;
      showLoadingOverlay(false);
      updateActionState();
      toast("Upscale error: " + err.message, 5000);
    }
  }

  function pollActiveJob() {
    clearTimeout(upState.pollTimer);
    if (!upState.activeJobId) return;
    const jobId = upState.activeJobId;

    const tick = async () => {
      if (upState.activeJobId !== jobId) return;
      try {
        const res = await fetch("/api/upscale/jobs/" + encodeURIComponent(jobId));
        const ct = res.headers.get("content-type") || "";
        const data = ct.includes("application/json") ? await res.json().catch(() => ({})) : await res.text();
        if (!res.ok || !data || typeof data !== "object" || !data.job) {
          const raw = (data && typeof data === "object" ? data.detail : String(data || ""));
          const msg = typeof window.formatHttpErrorMessage === "function"
            ? window.formatHttpErrorMessage(res.status, raw, "Lost connection to upscale job.")
            : (raw || "Lost connection to upscale job.");
          throw new Error(msg);
        }
        const job = data.job;
        if (job.status === "running") {
          showLoadingOverlay(true, formatStageLabel(job), job.progress, job.elapsed_sec);
          upState.pollTimer = setTimeout(tick, 450);
          return;
        }

        upState.running = false;
        upState.activeJobId = null;
        showLoadingOverlay(false);
        updateActionState();

        if (job.status === "done") {
          upState.lastResult = job;
          upState.resultSourceToken = upState.sourceToken;
          renderComparisonStage();
          toast("Upscaled to " + job.output_width + "×" + job.output_height + ".");
        } else if (job.status === "canceled") {
          toast("Upscale cancelled.");
        } else {
          toast("Upscale failed: " + (job.error || "Unknown error"), 5500);
        }
      } catch (err) {
        upState.running = false;
        upState.activeJobId = null;
        showLoadingOverlay(false);
        updateActionState();
        toast("Upscale status error: " + err.message, 5000);
      }
    };
    tick();
  }

  async function cancelUpscaleRun() {
    if (!upState.activeJobId) return;
    try {
      await fetch("/api/upscale/jobs/" + encodeURIComponent(upState.activeJobId) + "/cancel", {
        method: "POST",
      });
    } catch (_err) {
      // Ignore network hiccup during cancel
    }
  }

  async function saveResultToGallery() {
    const job = upState.lastResult;
    if (!job || !job.job_id || job.saved_to_gallery) return;
    const btn = $("upscaleSaveGalleryBtn");
    if (btn) btn.disabled = true;
    try {
      const res = await fetch("/api/upscale/jobs/" + encodeURIComponent(job.job_id) + "/save-gallery", {
        method: "POST",
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "Could not save to gallery.");
      upState.lastResult = data.job || { ...job, saved_to_gallery: true };
      renderFooter(upState.lastResult);
      toast("Saved upscaled photo to Gallery.");
      if (window.PlinthNative && typeof window.PlinthNative.loadPersistentGallery === "function") {
        window.PlinthNative.loadPersistentGallery(0);
      }
    } catch (err) {
      if (btn) btn.disabled = false;
      toast("Save to Gallery failed: " + err.message, 4500);
    }
  }

  async function sendResultToPngInfo() {
    const job = upState.lastResult;
    if (!job || !job.result_url) return;
    try {
      const resp = await fetch(job.result_url);
      if (!resp.ok) throw new Error("Failed to fetch result PNG.");
      const blob = await resp.blob();
      const file = new File([blob], job.download_filename || "upscaled.png", { type: "image/png" });
      if (typeof window.setWorkspaceMode === "function") window.setWorkspaceMode("png-info");
      if (window.PlinthGen && typeof window.PlinthGen.inspectPngInfoFile === "function") {
        await window.PlinthGen.inspectPngInfoFile(file);
      }
    } catch (err) {
      toast("Could not open in PNG Info: " + err.message, 4500);
    }
  }

  async function upscaleResultAgain() {
    // Re-run the ORIGINAL source photo, never the already-upscaled result. Feeding the
    // result back in multiplies the pixel count by scale^2 on every click (4x -> 16x area),
    // which made each successive upscale progressively slower.
    const job = upState.lastResult;
    if (!job) return;
    const url = job.source_url || "";
    if (!url) {
      toast("Original photo is no longer available. Upload it again to upscale.");
      return;
    }
    await sendToUpscale({
      url,
      filename: job.original_filename || "photo.png",
      origin: "",
      sourcePath: url,
    });
  }

  // -------------------------------------------------------------------------
  // Event Binding
  // -------------------------------------------------------------------------

  function bindEvents() {
    const dz = $("upscaleDropZone");
    const fileInput = $("upscaleFileInput");
    if (dz && fileInput) {
      dz.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        fileInput.click();
      });
      dz.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          fileInput.click();
        }
      });
      dz.addEventListener("dragover", (e) => {
        e.preventDefault();
        dz.classList.add("drag-over");
      });
      dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
      dz.addEventListener("drop", (e) => {
        e.preventDefault();
        dz.classList.remove("drag-over");
        const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (f) loadSourceFromFile(f);
      });
      fileInput.addEventListener("change", (e) => {
        const f = e.target.files && e.target.files[0];
        if (f) loadSourceFromFile(f);
      });
    }

    if ($("upscaleReplaceBtn") && fileInput) {
      $("upscaleReplaceBtn").onclick = () => fileInput.click();
    }
    if ($("upscaleRemoveBtn")) {
      $("upscaleRemoveBtn").onclick = () => clearSourceImage();
    }

    // Paste photo while Upscale sub-view is active
    document.addEventListener("paste", (e) => {
      if (!isUpscaleActive()) return;
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      for (const it of items) {
        if (it.type && it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) {
            e.preventDefault();
            loadSourceFromFile(f, { filename: "pasted_photo.png" });
            toast("Pasted photo into Upscale.");
            return;
          }
        }
      }
    });

    if ($("upscaleModelSelect")) {
      $("upscaleModelSelect").onchange = () => {
        upState.preferredUpscaler = $("upscaleModelSelect").value;
        saveSettings();
        updateActionState();
      };
    }

    if ($("upscaleGetModelBtn")) {
      $("upscaleGetModelBtn").onclick = () => {
        if (typeof window.openModelsCategory === "function") {
          window.openModelsCategory("upscalers");
        } else if (typeof window.setWorkspaceMode === "function") {
          window.setWorkspaceMode("models");
        }
      };
    }

    if ($("upscaleQuickDownloadBtn")) {
      $("upscaleQuickDownloadBtn").onclick = async () => {
        const btn = $("upscaleQuickDownloadBtn");
        const statusEl = $("upscaleQuickDownloadStatus");
        if (btn) btn.disabled = true;
        if (statusEl) {
          statusEl.textContent = "Starting recommended upscaler download from Hugging Face…";
          statusEl.classList.remove("hidden");
        }
        try {
          const rec = await uApi("/api/models/upscalers/recommended");
          const items = Array.isArray(rec.items) ? rec.items : [];
          const pick = items.find((x) => x.recommended_default) || items[0];
          if (!pick) throw new Error("No recommended upscaler available.");
          const job = await uApi("/api/models/huggingface/download", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              url: pick.download_url,
              category: "upscalers",
              save_filename: pick.filename,
              model_name: pick.name,
              expected_size_bytes: pick.size_bytes || 0,
            }),
          });
          toast("Downloading " + pick.name + "…");
          const poll = async () => {
            const st = await uApi("/api/models/downloads/" + encodeURIComponent(job.job_id));
            if (st.status === "completed") {
              if (statusEl) statusEl.classList.add("hidden");
              if (btn) btn.disabled = false;
              await refreshUpscalers();
              toast(pick.name + " installed and ready!");
              return;
            }
            if (st.status === "error" || st.status === "cancelled") {
              if (statusEl) statusEl.textContent = st.error || "Download stopped.";
              if (btn) btn.disabled = false;
              return;
            }
            const pct = Math.round(Number(st.percent) || 0);
            if (statusEl) {
              statusEl.textContent =
                st.status === "verifying"
                  ? "Verifying " + pick.name + "…"
                  : "Downloading " + pick.name + (pct > 0 ? "… " + pct + "%" : "…");
            }
            setTimeout(poll, 1200);
          };
          setTimeout(poll, 800);
        } catch (err) {
          if (statusEl) {
            statusEl.textContent = err.message || "Could not start download.";
            statusEl.classList.remove("hidden");
          }
          if (btn) btn.disabled = false;
        }
      };
    }

    const scaleSeg = $("upscaleScaleSeg");
    if (scaleSeg) {
      scaleSeg.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.onclick = () => {
          upState.scaleMode = btn.dataset.scale || "2";
          scaleSeg.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
          if ($("upscaleCustomScaleWrap")) {
            $("upscaleCustomScaleWrap").classList.toggle("hidden", upState.scaleMode !== "custom");
          }
          updateTargetDimsDisplay();
          saveSettings();
        };
      });
    }

    if ($("upscaleCustomScaleInput")) {
      $("upscaleCustomScaleInput").oninput = () => {
        upState.customScale = getActiveScale();
        updateTargetDimsDisplay();
        saveSettings();
      };
    }

    if ($("upscaleDetailSlider")) {
      $("upscaleDetailSlider").oninput = (e) => {
        upState.detailStrength = Math.max(0, Math.min(0.6, parseFloat(e.target.value) || 0));
        updateDetailUi();
        saveSettings();
      };
    }

    if ($("upscaleDetailCkptSelect")) {
      $("upscaleDetailCkptSelect").onchange = (e) => {
        upState.detailCheckpoint = e.target.value || "auto";
        updateAdvancedSummary();
        saveSettings();
      };
    }

    if ($("upscaleTileSizeSelect")) {
      $("upscaleTileSizeSelect").onchange = (e) => {
        upState.tileSize = parseInt(e.target.value, 10) || 512;
        updateAdvancedSummary();
        saveSettings();
      };
    }

    if ($("upscaleTileOverlapSelect")) {
      $("upscaleTileOverlapSelect").onchange = (e) => {
        upState.tileOverlap = parseInt(e.target.value, 10) || 64;
        updateAdvancedSummary();
        saveSettings();
      };
    }

    if ($("upscaleFormatSelect")) {
      $("upscaleFormatSelect").onchange = (e) => {
        upState.outputFormat = e.target.value || "png";
        updateAdvancedSummary();
        saveSettings();
      };
    }

    if ($("upscaleJpgQualityInput")) {
      $("upscaleJpgQualityInput").oninput = (e) => {
        const q = parseInt(e.target.value, 10);
        if (Number.isFinite(q)) upState.jpgQuality = Math.max(50, Math.min(100, q));
        saveSettings();
      };
    }

    if ($("upscaleRunBtn")) $("upscaleRunBtn").onclick = startUpscaleRun;
    if ($("upscaleCancelBtn")) $("upscaleCancelBtn").onclick = cancelUpscaleRun;
    if ($("upscaleSaveGalleryBtn")) $("upscaleSaveGalleryBtn").onclick = saveResultToGallery;
    if ($("upscaleSendPngInfoBtn")) $("upscaleSendPngInfoBtn").onclick = sendResultToPngInfo;
    if ($("upscaleAgainBtn")) $("upscaleAgainBtn").onclick = upscaleResultAgain;

    // View Mode segmented control
    const viewSeg = $("upscaleViewModeSeg");
    if (viewSeg) {
      viewSeg.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.onclick = () => setViewMode(btn.dataset.mode || "split");
      });
    }

    // Fit / 100% zoom toggle
    if ($("upscaleZoomToggleBtn")) {
      $("upscaleZoomToggleBtn").onclick = () => {
        upState.zoom100 = !upState.zoom100;
        const stage = $("upscaleCompareStage");
        if (stage) stage.classList.toggle("zoom-100", upState.zoom100);
        $("upscaleZoomToggleBtn").textContent = upState.zoom100 ? "100%" : "Fit";
      };
    }

    // Fullscreen via existing Lightbox
    if ($("upscaleFullscreenBtn")) {
      $("upscaleFullscreenBtn").onclick = () => {
        const url = (upState.lastResult && upState.lastResult.result_url) || upState.sourceUrl;
        if (!url) return;
        const label = upState.lastResult
          ? "Upscaled " + upState.lastResult.output_width + "×" + upState.lastResult.output_height
          : upState.sourceName || "Source Photo";
        const fname = (upState.lastResult && upState.lastResult.download_filename) || upState.sourceName || "photo.png";
        if (window.PlinthLightbox && typeof window.PlinthLightbox.openSingle === "function") {
          window.PlinthLightbox.openSingle(url, label, fname);
        }
      };
    }

    // Interactive pointer/touch + keyboard before/after slider
    const vp = $("upscaleCompareViewport");
    if (vp) {
      let dragging = false;
      const updateFromClientX = (clientX) => {
        const rect = vp.getBoundingClientRect();
        if (rect.width <= 0) return;
        const pct = ((clientX - rect.left) / rect.width) * 100;
        setSplitPercent(pct);
      };
      vp.addEventListener("pointerdown", (e) => {
        if (!upState.lastResult || upState.viewMode !== "split") return;
        dragging = true;
        vp.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      });
      vp.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        updateFromClientX(e.clientX);
      });
      const endDrag = () => { dragging = false; };
      vp.addEventListener("pointerup", endDrag);
      vp.addEventListener("pointercancel", endDrag);

      vp.addEventListener("keydown", (e) => {
        if (!upState.lastResult || upState.viewMode !== "split") return;
        const step = e.shiftKey ? 10 : 2;
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          setSplitPercent(upState.splitPct - step);
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          setSplitPercent(upState.splitPct + step);
        } else if (e.key === "Home") {
          e.preventDefault();
          setSplitPercent(0);
        } else if (e.key === "End") {
          e.preventDefault();
          setSplitPercent(100);
        }
      });
    }
  }

  function init() {
    loadSettings();
    bindEvents();
    syncControlsFromState();
    refreshUpscalers();
  }

  window.PlinthUpscale = {
    sendToUpscale,
    refreshUpscalers,
    selectUpscaler,
    isActive: isUpscaleActive,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

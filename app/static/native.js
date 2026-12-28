/* Plinth Phase 3: Engine Toggle, Plinth Native Controls, Face Detailer, Persistent Gallery, and LoRA Eval Lab */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const nativeState = {
    engine: "native",
    forgeOnline: false,
    nativeStatus: null,
    activeSubView: "single",
    galleryItems: [],
    galleryTotal: 0,
    galleryOffset: 0,
    galleryLimit: 24,
    gridJobId: null,
    gridPollTimer: null,
    stressJobId: null,
    stressPollTimer: null,
    evalEpochs: [],
    stressDefaultsLoaded: false,
  };

  function toast(msg, ms) {
    if (window.PlinthGen && typeof window.PlinthGen.showToast === "function") {
      window.PlinthGen.showToast(msg, ms);
    }
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const contentType = res.headers.get("content-type") || "";
    const isJson = contentType.includes("application/json");
    const data = isJson ? await res.json().catch(() => ({})) : await res.text();
    if (!res.ok) {
      const raw = (data && typeof data === "object" ? (data.detail || data.error || "") : String(data || ""));
      const msg = typeof window.formatHttpErrorMessage === "function"
        ? window.formatHttpErrorMessage(res.status, raw, "HTTP " + res.status)
        : (raw || ("HTTP " + res.status));
      throw new Error(msg);
    }
    return data;
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // -------------------------------------------------------------------------
  // Engine Toggle & Status
  // -------------------------------------------------------------------------

  function updateEngineUI() {
    nativeState.engine = "native";
    if (window.PlinthGen && window.PlinthGen.state) {
      window.PlinthGen.state.activeEngine = "native";
    }

    const unloadBtn = $("nativeUnloadBtn");
    if (unloadBtn) unloadBtn.classList.remove("hidden");

    const ns = nativeState.nativeStatus || {};
    const nativeBadge = $("nativeStatusBadge");
    if (nativeBadge) {
      nativeBadge.classList.remove("hidden");
      if (ns.loaded_checkpoint_name) {
        nativeBadge.textContent = "Loaded: " + ns.loaded_checkpoint_name;
        nativeBadge.className = "badge emerald";
      } else if (ns.state === "busy") {
        nativeBadge.textContent = "Plinth Native · Generating";
        nativeBadge.className = "badge cobalt";
      } else if (ns.state === "loading") {
        nativeBadge.textContent = "Plinth Native · Loading…";
        nativeBadge.className = "badge cobalt";
      } else {
        nativeBadge.textContent = ns.running ? "Plinth Native · Idle" : "Plinth Native · Ready";
        nativeBadge.className = "badge cobalt";
      }
    }

    const note = $("genFaceDetailerEngineNote");
    if (note) {
      note.textContent = "ADetailer-lite feathered face refinement pass";
    }
  }

  async function refreshEngineStatus() {
    try {
      const st = await apiJson("/api/engine/status");
      nativeState.engine = "native";
      nativeState.forgeOnline = false;
      nativeState.nativeStatus = st.native || null;
      updateEngineUI();
    } catch (_err) {
      // ignore transient startup errors
    }
  }

  async function selectEngine(engine) {
    try {
      const res = await apiJson("/api/engine/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine }),
      });
      nativeState.engine = res.engine;
      nativeState.nativeStatus = res.native || null;
      updateEngineUI();
      if (engine === "native") {
        await populateNativeModelsIfNeeded();
        toast("Switched to Plinth Native engine.");
      } else {
        // Free Plinth Native VRAM to 0 MB so Forge Neo never OOMs when switching back
        apiJson("/api/native/unload", { method: "POST" })
          .then(() => {
            if (nativeState.nativeStatus) {
              nativeState.nativeStatus.running = false;
              nativeState.nativeStatus.loaded_checkpoint = null;
              nativeState.nativeStatus.loaded_checkpoint_name = null;
              nativeState.nativeStatus.state = "stopped";
            }
            updateEngineUI();
          })
          .catch(() => {});
        if (window.PlinthGen && typeof window.PlinthGen.refreshForgeState === "function") {
          window.PlinthGen.refreshForgeState();
        }
        toast("Unloaded Plinth Native VRAM.");
      }
    } catch (err) {
      toast("Failed to switch engine: " + err.message, 5000);
    }
  }

  async function populateNativeModelsIfNeeded() {
    try {
      const data = await apiJson("/api/engine/models");
      const modelSel = $("genModelSelect");
      if (modelSel && Array.isArray(data.checkpoints) && data.checkpoints.length) {
        const prev = modelSel.value;
        modelSel.innerHTML = "";
        data.checkpoints.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.filename || m.title;
          opt.textContent = m.filename || m.title;
          modelSel.appendChild(opt);
        });
        if (prev && Array.from(modelSel.options).some((o) => o.value === prev)) {
          modelSel.value = prev;
        }
      }

      const loraSel = $("genLoraSelect");
      if (loraSel && Array.isArray(data.loras)) {
        const prevL = loraSel.value;
        loraSel.innerHTML = '<option value="">Select a LoRA to add…</option>';
        data.loras.forEach((l) => {
          const opt = document.createElement("option");
          opt.value = l.name;
          opt.textContent = l.source === "project" ? "[Epoch] " + l.name : l.name;
          loraSel.appendChild(opt);
        });
        if (prevL) loraSel.value = prevL;
      }

      const upSel = $("genHrUpscaler");
      if (upSel && Array.isArray(data.upscalers) && data.upscalers.length) {
        const prevU = upSel.value;
        upSel.innerHTML = "";
        data.upscalers.forEach((u) => {
          const opt = document.createElement("option");
          opt.value = u;
          opt.textContent = u;
          upSel.appendChild(opt);
        });
        if (prevU && Array.from(upSel.options).some((o) => o.value === prevU)) {
          upSel.value = prevU;
        }
      }
      if (window.PlinthUpscale && typeof window.PlinthUpscale.refreshUpscalers === "function") {
        window.PlinthUpscale.refreshUpscalers(data);
      }

      const sampSel = $("genSamplerSelect");
      if (sampSel && Array.isArray(data.samplers) && data.samplers.length) {
        const prevS = sampSel.value;
        sampSel.innerHTML = "";
        data.samplers.forEach((s) => {
          const opt = document.createElement("option");
          opt.value = s;
          opt.textContent = s;
          sampSel.appendChild(opt);
        });
        if (prevS && Array.from(sampSel.options).some((o) => o.value === prevS)) {
          sampSel.value = prevS;
        }
      }

      const schedSel = $("genSchedulerSelect");
      if (schedSel && Array.isArray(data.schedulers) && data.schedulers.length) {
        const prevSc = schedSel.value;
        schedSel.innerHTML = "";
        data.schedulers.forEach((s) => {
          const opt = document.createElement("option");
          opt.value = s;
          opt.textContent = s;
          schedSel.appendChild(opt);
        });
        if (prevSc && Array.from(schedSel.options).some((o) => o.value === prevSc)) {
          schedSel.value = prevSc;
        }
      }
    } catch (_err) {
      // ignore
    }
  }

  async function unloadNativeVram() {
    const btn = $("nativeUnloadBtn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Unloading…";
    }
    try {
      const res = await apiJson("/api/native/unload", { method: "POST" });
      const used = typeof res.gpu_vram_used_mb === "number" ? " (GPU at " + res.gpu_vram_used_mb + " MB)" : " (worker reset)";
      toast("Plinth Native VRAM freed" + used + ".");
      await refreshEngineStatus();
    } catch (err) {
      toast("Unload failed: " + err.message, 5000);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Unload VRAM";
      }
    }
  }

  // -------------------------------------------------------------------------
  // Generate Sub-View Switcher
  // -------------------------------------------------------------------------

  function clearPersistentGalleryDOM() {
    const grid = $("persGalleryGrid");
    if (grid) {
      grid.querySelectorAll("img").forEach((img) => {
        img.removeAttribute("src");
      });
      grid.innerHTML = "";
    }
    const pag = $("persGalleryPagination");
    if (pag) {
      pag.innerHTML = "";
      pag.classList.add("hidden");
    }
    nativeState.galleryItems = [];
  }

  function onWorkspaceModeChange(mode) {
    if (mode !== "generate") {
      clearPersistentGalleryDOM();
    } else if (nativeState.activeSubView === "gallery") {
      loadPersistentGallery(nativeState.galleryOffset || 0);
    }
  }

  function switchGenSubView(viewName) {
    const prevView = nativeState.activeSubView;
    nativeState.activeSubView = viewName;
    const tabs = $("genSubViewTabs");
    if (tabs) {
      tabs.querySelectorAll("button[data-gen-subview]").forEach((btn) => {
        const active = btn.dataset.genSubview === viewName;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });
    }
    ["single", "grid", "stress", "gallery", "upscale"].forEach((name) => {
      const panel = $("genSubView-" + name);
      if (panel) panel.classList.toggle("hidden", name !== viewName);
    });

    const isSingle = viewName === "single";
    if ($("genPresetGroup")) $("genPresetGroup").classList.toggle("hidden", !isSingle);
    if ($("genRunActions")) $("genRunActions").classList.toggle("hidden", !isSingle);

    if (viewName === "gallery") {
      loadPersistentGallery(0);
    } else {
      if (prevView === "gallery") {
        clearPersistentGalleryDOM();
      }
      if (viewName === "grid" || viewName === "stress") {
        loadEvalLoraOptions();
        if (viewName === "stress" && !nativeState.stressDefaultsLoaded) {
          loadStressDefaults();
        }
      } else if (viewName === "upscale") {
        if (window.PlinthUpscale && typeof window.PlinthUpscale.refreshUpscalers === "function") {
          window.PlinthUpscale.refreshUpscalers();
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Persistent Searchable Gallery
  // -------------------------------------------------------------------------

  async function loadPersistentGallery(offset = 0) {
    nativeState.galleryOffset = Math.max(0, offset);
    const q = ($("persGallerySearch") ? $("persGallerySearch").value : "").trim();
    const lora = ($("persGalleryLoraFilter") ? $("persGalleryLoraFilter").value : "").trim();
    const engine = ($("persGalleryEngineFilter") ? $("persGalleryEngineFilter").value : "all").trim();

    const params = new URLSearchParams({
      limit: String(nativeState.galleryLimit),
      offset: String(nativeState.galleryOffset),
    });
    if (q) params.set("q", q);
    if (lora) params.set("lora", lora);
    if (engine && engine !== "all") params.set("engine", engine);

    try {
      const data = await apiJson("/api/gallery?" + params.toString());
      nativeState.galleryItems = data.items || [];
      nativeState.galleryTotal = Number(data.total || 0);
      renderPersistentGallery();
    } catch (err) {
      toast("Failed to load gallery: " + err.message, 5000);
    }
  }

  function renderPersistentGallery() {
    const grid = $("persGalleryGrid");
    const countBadge = $("persGalleryCountBadge");
    if (countBadge) {
      countBadge.textContent = nativeState.galleryTotal + " saved";
    }
    if (!grid) return;

    if (!nativeState.galleryItems.length) {
      grid.innerHTML = '<div class="empty-state">No saved gallery images match your filters yet.</div>';
      return;
    }

    grid.innerHTML = "";
    nativeState.galleryItems.forEach((item) => {
      const card = document.createElement("div");
      card.className = "gen-card pers-gallery-card";

      const imgWrap = document.createElement("div");
      imgWrap.className = "gen-card-img-wrap";
      const img = document.createElement("img");
      img.src = item.thumb_url || item.url;
      img.alt = item.label || "Generated image";
      img.loading = "lazy";
      img.decoding = "async";
      img.onclick = () => {
        const lbOpen = (window.PlinthLightbox && window.PlinthLightbox.open) || (window.PlinthGen && window.PlinthGen.openLightbox);
        if (typeof lbOpen === "function") {
          const allItems = nativeState.galleryItems.map((gi) => ({
            dataUrl: gi.url,
            filename: gi.filename,
            seed: gi.seed,
            label: (gi.engine === "native" ? "Plinth Native" : "Plinth") + " · Seed " + gi.seed,
            params: gi.recipe || {},
          }));
          const idx = nativeState.galleryItems.indexOf(item);
          lbOpen(allItems, Math.max(0, idx));
        }
      };
      imgWrap.appendChild(img);

      const badge = document.createElement("span");
      badge.className = "gen-seed-badge";
      badge.textContent = (item.engine === "native" ? "Native" : "Forge") + " · " + item.seed;
      imgWrap.appendChild(badge);

      if (window.PlinthPrefs && typeof window.PlinthPrefs.createRatePair === "function") {
        const ref = (item.url || "").split("?")[0] || item.filename || item.id;
        imgWrap.appendChild(window.PlinthPrefs.createRatePair({
          imageRef: ref,
          source: "gallery",
          overlay: true,
          params: {
            prompt: item.prompt || "",
            negative_prompt: item.negative_prompt || "",
            checkpoint: item.checkpoint || "",
            loras: item.loras || [],
            seed: item.seed,
            sampler: item.sampler || "",
            scheduler: item.scheduler || "",
            steps: item.steps,
            cfg_scale: item.cfg_scale,
            width: item.width,
            height: item.height,
          },
        }));
      }

      const body = document.createElement("div");
      body.className = "gen-card-body";

      const meta = document.createElement("div");
      meta.className = "gen-card-meta";
      meta.textContent = [
        item.width && item.height ? item.width + "×" + item.height : "",
        item.sampler || "",
        item.steps ? item.steps + " steps" : "",
        item.cfg_scale ? "CFG " + item.cfg_scale : "",
        item.checkpoint || "",
      ].filter(Boolean).join(" · ");

      const promptPrev = document.createElement("div");
      promptPrev.className = "muted small pers-gallery-prompt";
      promptPrev.textContent = (item.prompt || "").slice(0, 120);

      const actions = document.createElement("div");
      actions.className = "gen-card-actions";

      const reuseBtn = document.createElement("button");
      reuseBtn.type = "button";
      reuseBtn.className = "btn primary sm";
      reuseBtn.textContent = "Reuse Settings";
      reuseBtn.onclick = () => {
        if (window.PlinthGen && typeof window.PlinthGen.applyRecipeToGenerate === "function") {
          window.PlinthGen.applyRecipeToGenerate(item.recipe || item);
          switchGenSubView("single");
          toast("Loaded full recipe into Generate.");
        }
      };

      const upBtn = document.createElement("button");
      upBtn.type = "button";
      upBtn.className = "btn secondary sm";
      upBtn.textContent = "Send to Upscale";
      upBtn.onclick = () => {
        if (window.PlinthUpscale && typeof window.PlinthUpscale.sendToUpscale === "function") {
          window.PlinthUpscale.sendToUpscale({
            url: item.url,
            sourcePath: item.url,
            filename: item.filename || "gallery_photo.png",
            origin: "gallery",
          });
        }
      };

      const dl = document.createElement("a");
      dl.className = "btn ghost sm";
      dl.href = item.url + "?download=1";
      dl.download = item.filename;
      dl.textContent = "Download";

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn ghost sm danger-text";
      delBtn.textContent = "Delete";
      delBtn.onclick = async () => {
        try {
          await apiJson("/api/gallery/" + encodeURIComponent(item.id), { method: "DELETE" });
          toast("Deleted from gallery.");
          loadPersistentGallery(nativeState.galleryOffset);
        } catch (err) {
          toast("Delete failed: " + err.message, 5000);
        }
      };

      actions.append(reuseBtn, upBtn, dl, delBtn);
      body.append(meta, promptPrev, actions);
      card.append(imgWrap, body);
      grid.appendChild(card);
    });

    renderPersistentGalleryPagination();
  }

  function renderPersistentGalleryPagination() {
    const pag = $("persGalleryPagination");
    if (!pag) return;
    const total = nativeState.galleryTotal;
    const limit = nativeState.galleryLimit;
    const offset = nativeState.galleryOffset;
    if (total <= limit) {
      pag.innerHTML = "";
      pag.classList.add("hidden");
      return;
    }
    const page = Math.floor(offset / limit) + 1;
    const totalPages = Math.max(1, Math.ceil(total / limit));
    pag.innerHTML = "";
    pag.classList.remove("hidden");

    const prevBtn = document.createElement("button");
    prevBtn.type = "button";
    prevBtn.className = "btn secondary sm";
    prevBtn.textContent = "← Previous";
    prevBtn.disabled = offset <= 0;
    prevBtn.onclick = () => loadPersistentGallery(Math.max(0, offset - limit));

    const info = document.createElement("span");
    info.className = "muted small";
    info.textContent = "Page " + page + " of " + totalPages + " (" + total + " total)";

    const nextBtn = document.createElement("button");
    nextBtn.type = "button";
    nextBtn.className = "btn secondary sm";
    nextBtn.textContent = "Next →";
    nextBtn.disabled = offset + limit >= total;
    nextBtn.onclick = () => loadPersistentGallery(offset + limit);

    pag.append(prevBtn, info, nextBtn);
  }

  // -------------------------------------------------------------------------
  // LoRA Evaluation Lab: Epoch x Weight Matrix & Prompt Stress-Test
  // -------------------------------------------------------------------------

  async function loadEvalLoraOptions() {
    try {
      const data = await apiJson("/api/engine/models");
      const loras = data.loras || [];
      nativeState.evalEpochs = loras;

      const listEl = $("evalGridEpochsList");
      if (listEl) {
        if (!loras.length) {
          listEl.innerHTML = '<div class="muted small">No local LoRAs or trained epochs found yet.</div>';
        } else {
          listEl.innerHTML = "";
          loras.forEach((l, idx) => {
            const label = document.createElement("label");
            label.className = "eval-epoch-check";
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.value = l.name;
            cb.dataset.path = l.path || "";
            if (idx < 2) cb.checked = true;
            const span = document.createElement("span");
            span.textContent = (l.source === "project" ? "[Epoch] " : "") + l.name;
            label.append(cb, span);
            listEl.appendChild(label);
          });
        }
      }

      const stressSel = $("evalStressLoraSelect");
      if (stressSel) {
        const prev = stressSel.value;
        stressSel.innerHTML = '<option value="">(No LoRA — Base Checkpoint Only)</option>';
        loras.forEach((l) => {
          const opt = document.createElement("option");
          opt.value = l.name;
          opt.dataset.path = l.path || "";
          opt.textContent = (l.source === "project" ? "[Epoch] " : "") + l.name;
          stressSel.appendChild(opt);
        });
        if (prev) stressSel.value = prev;
      }
    } catch (_err) {
      // ignore
    }
  }

  async function loadStressDefaults() {
    try {
      const data = await apiJson("/api/eval/defaults");
      const prompts = data.stress_prompts || [];
      const box = $("evalStressPromptsInput");
      if (box && !box.value.trim()) {
        box.value = prompts.map((p) => p.label + " :: " + p.prompt).join("\n");
      }
      nativeState.stressDefaultsLoaded = true;
    } catch (_err) {
      // ignore
    }
  }

  function readBaseGenSettingsForEval() {
    const p = window.PlinthGen && typeof window.PlinthGen.readGeneratePayload === "function"
      ? window.PlinthGen.readGeneratePayload()
      : {};
    return {
      engine: nativeState.engine,
      checkpoint: $("genModelSelect") ? $("genModelSelect").value : "",
      vae: $("genVaeSelect") ? $("genVaeSelect").value : "",
      modules: window.PlinthGen && window.PlinthGen.state ? ((window.PlinthGen.state.genExtraModules || []).map((m) => m.filename || m.name).filter(Boolean)) : [],
      prompt: $("genPrompt") ? $("genPrompt").value.trim() : (p.prompt || ""),
      negative_prompt: $("genNegPrompt") ? $("genNegPrompt").value.trim() : (p.negative_prompt || ""),
      sampler_name: p.sampler_name || "Euler a",
      scheduler: p.scheduler || "Automatic",
      steps: p.steps || 28,
      cfg_scale: p.cfg_scale || 6.5,
      clip_skip: ($("genClipSkip") && $("genClipSkip").value !== "auto") ? (Number($("genClipSkip").value) || 1) : "auto",
      width: p.width || 832,
      height: p.height || 1152,
      seed: p.seed !== undefined ? Number(p.seed) : -1,
      enable_hr: Boolean(p.enable_hr),
      hr_scale: p.hr_scale || 2,
      hr_upscaler: p.hr_upscaler || "None",
      hr_second_pass_steps: p.hr_second_pass_steps || 10,
      denoising_strength: p.denoising_strength || 0.25,
      hr_cfg: p.hr_cfg || 0,
      enable_face_detailer: Boolean($("genEnableFaceDetailer") && $("genEnableFaceDetailer").checked),
    };
  }

  async function startEpochWeightGrid() {
    const checked = Array.from(document.querySelectorAll("#evalGridEpochsList input[type='checkbox']:checked"));
    if (!checked.length) {
      toast("Select at least 1 LoRA / epoch for the matrix.", 4000);
      return;
    }
    if (checked.length > 6) {
      toast("Select at most 6 epochs per matrix.", 4000);
      return;
    }
    const rawW = ($("evalGridWeightsInput") ? $("evalGridWeightsInput").value : "0.6, 0.8, 1.0").trim();
    const weights = rawW.split(",").map((s) => Number(s.trim())).filter((n) => Number.isFinite(n) && n >= -2 && n <= 3);
    if (!weights.length) {
      toast("Enter at least one valid weight (e.g. 0.6, 0.8, 1.0).", 4000);
      return;
    }

    const base = readBaseGenSettingsForEval();
    const epochs = checked.map((cb) => ({ name: cb.value, label: cb.value, path: cb.dataset.path || "" }));

    try {
      const job = await apiJson("/api/eval/grid", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...base, epochs, weights }),
      });
      nativeState.gridJobId = job.id;
      $("evalGridRunBtn").disabled = true;
      $("evalGridCancelBtn").classList.remove("hidden");
      $("evalGridProgressWrap").classList.remove("hidden");
      renderEvalGridJob(job);
      pollEvalJob(job.id, "grid");
    } catch (err) {
      toast("Could not start matrix: " + err.message, 6000);
    }
  }

  async function startStressTest() {
    const raw = ($("evalStressPromptsInput") ? $("evalStressPromptsInput").value : "").trim();
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (!lines.length) {
      toast("Enter at least one stress-test prompt.", 4000);
      return;
    }
    const prompts = lines.map((line, idx) => {
      if (line.includes("::")) {
        const [label, ...rest] = line.split("::");
        return { label: label.trim() || ("Prompt " + (idx + 1)), prompt: rest.join("::").trim() };
      }
      return { label: "Prompt " + (idx + 1), prompt: line };
    }).filter((p) => p.prompt);

    const base = readBaseGenSettingsForEval();
    const sel = $("evalStressLoraSelect");
    const opt = sel && sel.selectedIndex >= 0 ? sel.options[sel.selectedIndex] : null;
    const lora_name = sel ? sel.value : "";
    const lora_path = opt && opt.dataset ? (opt.dataset.path || "") : "";
    const lora_weight = Number(($("evalStressWeightInput") ? $("evalStressWeightInput").value : "0.8") || 0.8);
    const trigger_prefix = ($("evalStressTriggerInput") ? $("evalStressTriggerInput").value : "").trim();

    try {
      const job = await apiJson("/api/eval/stress-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...base, prompts, lora_name, lora_path, lora_weight, trigger_prefix }),
      });
      nativeState.stressJobId = job.id;
      $("evalStressRunBtn").disabled = true;
      $("evalStressCancelBtn").classList.remove("hidden");
      $("evalStressProgressWrap").classList.remove("hidden");
      renderStressJob(job);
      pollEvalJob(job.id, "stress");
    } catch (err) {
      toast("Could not start stress-test: " + err.message, 6000);
    }
  }

  function pollEvalJob(jobId, mode) {
    const timerKey = mode === "grid" ? "gridPollTimer" : "stressPollTimer";
    clearTimeout(nativeState[timerKey]);

    const tick = async () => {
      try {
        const job = await apiJson("/api/eval/jobs/" + encodeURIComponent(jobId));
        if (mode === "grid") renderEvalGridJob(job);
        else renderStressJob(job);

        if (job.status === "running" || job.status === "cancelling") {
          nativeState[timerKey] = setTimeout(tick, 900);
        } else {
          if (mode === "grid") {
            $("evalGridRunBtn").disabled = false;
            $("evalGridCancelBtn").classList.add("hidden");
          } else {
            $("evalStressRunBtn").disabled = false;
            $("evalStressCancelBtn").classList.add("hidden");
          }
          if (job.status === "completed") {
            toast((mode === "grid" ? "Epoch × Weight Matrix" : "Prompt Stress-Test") + " completed!");
          } else if (job.status === "failed") {
            toast("Eval failed: " + (job.error || "Unknown error"), 6000);
          }
        }
      } catch (_err) {
        nativeState[timerKey] = setTimeout(tick, 1500);
      }
    };
    nativeState[timerKey] = setTimeout(tick, 500);
  }

  function renderEvalGridJob(job) {
    const pct = Math.round(Number(job.percent || 0));
    if ($("evalGridProgressBar")) $("evalGridProgressBar").style.width = pct + "%";
    if ($("evalGridProgressPct")) $("evalGridProgressPct").textContent = pct + "%";
    if ($("evalGridProgressText")) {
      $("evalGridProgressText").textContent =
        job.status === "completed"
          ? "Completed " + job.total_cells + " cells (Seed " + job.seed + ")"
          : (job.current_label || "Running…") + " (" + job.completed_cells + "/" + job.total_cells + ")";
    }

    const host = $("evalGridResults");
    if (!host) return;
    if (!job.cells || !job.cells.length) {
      host.innerHTML = '<div class="empty-state">Rendering comparison cells…</div>';
      return;
    }

    const cols = Number(job.cols || 1);
    const wrap = document.createElement("div");
    wrap.className = "eval-matrix-grid";
    wrap.style.gridTemplateColumns = "repeat(" + cols + ", minmax(180px, 1fr))";

    job.cells.forEach((cell) => {
      const card = document.createElement("div");
      card.className = "gen-card";
      card.innerHTML =
        '<div class="gen-card-img-wrap">' +
          '<img src="' + escapeHtml(cell.url) + '" alt="' + escapeHtml(cell.cell_label) + '" />' +
          '<span class="gen-seed-badge">' + escapeHtml(cell.cell_label) + '</span>' +
        '</div>' +
        '<div class="gen-card-body">' +
          '<div class="gen-card-actions">' +
            '<button type="button" class="btn primary sm eval-use-btn">Use this Epoch &amp; Weight</button>' +
          '</div>' +
        '</div>';

      const img = card.querySelector("img");
      if (img) {
        img.onclick = () => {
          if (window.PlinthGen && typeof window.PlinthGen.openLightbox === "function") {
            const items = job.cells.map((c) => ({
              dataUrl: c.url,
              filename: c.filename,
              seed: c.seed,
              label: c.cell_label + " · Seed " + c.seed,
              params: {},
            }));
            const idx = job.cells.indexOf(cell);
            window.PlinthGen.openLightbox(items, Math.max(0, idx));
          }
        };
      }
      const useBtn = card.querySelector(".eval-use-btn");
      if (useBtn) {
        useBtn.onclick = () => {
          if (window.PlinthGen && window.PlinthGen.state) {
            window.PlinthGen.state.genLoras = [{ name: cell.epoch_name, weight: Number(cell.weight) }];
            if (typeof window.PlinthGen.renderGenActiveLoras === "function") {
              window.PlinthGen.renderGenActiveLoras();
            }
            if ($("genSeed")) $("genSeed").value = String(cell.seed);
            switchGenSubView("single");
            toast("Applied " + cell.epoch_name + " @ " + cell.weight + " to Generate.");
          }
        };
      }
      wrap.appendChild(card);
    });

    host.innerHTML = "";
    if (job.grid_image_url) {
      const dlBar = document.createElement("div");
      dlBar.className = "row-actions";
      dlBar.style.marginBottom = "10px";
      dlBar.innerHTML = '<a class="btn secondary sm" href="' + escapeHtml(job.grid_image_url) + '?download=1" download>Download Composite Grid PNG</a>';
      host.appendChild(dlBar);
    }
    host.appendChild(wrap);
  }

  function renderStressJob(job) {
    const pct = Math.round(Number(job.percent || 0));
    if ($("evalStressProgressBar")) $("evalStressProgressBar").style.width = pct + "%";
    if ($("evalStressProgressPct")) $("evalStressProgressPct").textContent = pct + "%";
    if ($("evalStressProgressText")) {
      $("evalStressProgressText").textContent =
        job.status === "completed"
          ? "Completed " + job.total_cells + " prompts (Seed " + job.seed + ")"
          : (job.current_label || "Running…") + " (" + job.completed_cells + "/" + job.total_cells + ")";
    }

    const host = $("evalStressResults");
    if (!host) return;
    if (!job.cells || !job.cells.length) {
      host.innerHTML = '<div class="empty-state">Running stress-test prompts…</div>';
      return;
    }

    const wrap = document.createElement("div");
    wrap.className = "gen-gallery";
    job.cells.forEach((cell) => {
      const card = document.createElement("div");
      card.className = "gen-card";
      card.innerHTML =
        '<div class="gen-card-img-wrap">' +
          '<img src="' + escapeHtml(cell.url) + '" alt="' + escapeHtml(cell.cell_label) + '" />' +
          '<span class="gen-seed-badge">' + escapeHtml(cell.cell_label) + '</span>' +
        '</div>' +
        '<div class="gen-card-body">' +
          '<div class="muted small">' + escapeHtml((cell.prompt || "").slice(0, 120)) + '</div>' +
        '</div>';
      const img = card.querySelector("img");
      if (img) {
        img.onclick = () => {
          if (window.PlinthGen && typeof window.PlinthGen.openLightbox === "function") {
            const items = job.cells.map((c) => ({
              dataUrl: c.url,
              filename: c.filename,
              seed: c.seed,
              label: c.cell_label + " · Seed " + c.seed,
              params: {},
            }));
            window.PlinthGen.openLightbox(items, Math.max(0, job.cells.indexOf(cell)));
          }
        };
      }
      wrap.appendChild(card);
    });
    host.innerHTML = "";
    host.appendChild(wrap);
  }

  // -------------------------------------------------------------------------
  // Init & Event Wiring
  // -------------------------------------------------------------------------

  function initNativePhase3() {
    const pill = $("engineTogglePill");
    if (pill) {
      pill.querySelectorAll("button[data-engine]").forEach((btn) => {
        btn.addEventListener("click", () => selectEngine(btn.dataset.engine));
      });
    }

    if ($("nativeUnloadBtn")) {
      $("nativeUnloadBtn").addEventListener("click", unloadNativeVram);
    }

    const subTabs = $("genSubViewTabs");
    if (subTabs) {
      subTabs.querySelectorAll("button[data-gen-subview]").forEach((btn) => {
        btn.addEventListener("click", () => switchGenSubView(btn.dataset.genSubview));
      });
    }

    const fdCheck = $("genEnableFaceDetailer");
    const fdFields = $("genFaceDetailerFields");
    if (fdCheck && fdFields) {
      const syncFd = () => {
        fdFields.classList.toggle("hidden", !fdCheck.checked);
        if (typeof window.updateGenerateAccordionSummaries === "function") {
          window.updateGenerateAccordionSummaries();
        }
      };
      fdCheck.addEventListener("change", syncFd);
      syncFd();
    }

    if ($("persGalleryRefreshBtn")) $("persGalleryRefreshBtn").addEventListener("click", () => loadPersistentGallery(0));
    if ($("persGallerySearch")) {
      $("persGallerySearch").addEventListener("keydown", (e) => {
        if (e.key === "Enter") loadPersistentGallery(0);
      });
    }
    if ($("persGalleryLoraFilter")) {
      $("persGalleryLoraFilter").addEventListener("keydown", (e) => {
        if (e.key === "Enter") loadPersistentGallery(0);
      });
    }
    if ($("persGalleryEngineFilter")) {
      $("persGalleryEngineFilter").addEventListener("change", () => loadPersistentGallery(0));
    }

    if ($("evalGridRunBtn")) $("evalGridRunBtn").addEventListener("click", startEpochWeightGrid);
    if ($("evalGridCancelBtn")) {
      $("evalGridCancelBtn").addEventListener("click", async () => {
        if (nativeState.gridJobId) {
          await apiJson("/api/eval/jobs/" + encodeURIComponent(nativeState.gridJobId) + "/cancel", { method: "POST" }).catch(() => {});
          toast("Cancelling matrix…");
        }
      });
    }

    if ($("evalStressRunBtn")) $("evalStressRunBtn").addEventListener("click", startStressTest);
    if ($("evalStressCancelBtn")) {
      $("evalStressCancelBtn").addEventListener("click", async () => {
        if (nativeState.stressJobId) {
          await apiJson("/api/eval/jobs/" + encodeURIComponent(nativeState.stressJobId) + "/cancel", { method: "POST" }).catch(() => {});
          toast("Cancelling stress-test…");
        }
      });
    }

    refreshEngineStatus();
  }

  async function openEvalLabForProject(slug, epochFilenames, triggerPrompt) {
    if (typeof window.setWorkspaceMode === "function") {
      window.setWorkspaceMode("generate");
    }
    switchGenSubView("grid");
    await loadEvalLoraOptions();
    const listEl = $("evalGridEpochsList");
    if (listEl && Array.isArray(epochFilenames) && epochFilenames.length) {
      const targetStems = epochFilenames.map((f) => String(f).replace(/\.safetensors$/i, "").toLowerCase());
      const boxes = Array.from(listEl.querySelectorAll("input[type='checkbox']"));
      boxes.forEach((cb) => { cb.checked = false; });
      const matching = boxes.filter((cb) => {
        const val = String(cb.value || "").toLowerCase();
        const pth = String(cb.dataset.path || "").toLowerCase();
        return targetStems.some((st) => val === st || val.endsWith("/" + st) || pth.includes(st + ".safetensors"));
      });
      // Select up to 6 evenly spaced epochs if more than 6 exist
      let picked = matching;
      if (matching.length > 6) {
        picked = [];
        for (let i = 0; i < 6; i++) {
          const idx = Math.round((i * (matching.length - 1)) / 5);
          if (!picked.includes(matching[idx])) picked.push(matching[idx]);
        }
      }
      picked.forEach((cb) => { cb.checked = true; });
    }
    if (triggerPrompt && $("genPrompt") && !$("genPrompt").value.trim()) {
      $("genPrompt").value = triggerPrompt;
    }
    toast("Opened Epoch × Weight Grid with your project's saved epochs pre-selected!");
  }

  window.PlinthNative = {
    state: nativeState,
    refreshEngineStatus,
    selectEngine,
    switchGenSubView,
    loadPersistentGallery,
    onWorkspaceModeChange,
    clearPersistentGalleryDOM,
    openEvalLabForProject,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initNativePhase3);
  } else {
    initNativePhase3();
  }
})();

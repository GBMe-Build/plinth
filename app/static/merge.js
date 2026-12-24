/* ========================================================================
   PLINTH PHASE 1 — NATIVE MERGE & LORA TOOLS CONTROLLER
   ======================================================================== */

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const mergeState = {
    initialized: false,
    catalog: null,
    models: { checkpoints: [], loras: [], vaes: [], text_encoders: [] },
    presets: [],
    activeSubTab: "ckpt",
    extraDonors: [], // [{ path, weight }]
    saveActiveOverrides: [], // [{ path, filename, role, role_label }]
    activeJobId: null,
    pollTimer: null,
    ckptSlider: null,
    bakeSlider: null,
  };

  function toast(msg) {
    if (typeof window.showToast === "function") {
      window.showToast(msg);
    } else {
      console.log("[Plinth Merge]", msg);
    }
  }

  async function mergeApi(url, opts) {
    if (typeof window.api === "function") {
      return window.api(url, opts);
    }
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Request failed (" + res.status + ")");
    return data;
  }

  function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n >= 1024 ** 3) return (n / 1024 ** 3).toFixed(2) + " GB";
    if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
    return n + " B";
  }

  /* ----------------------------------------------------------------------
     SHARED SLIDER COMPONENT (Used by Checkpoint Merge & LoRA Bake-in)
     ---------------------------------------------------------------------- */
  function createSliderWidget(hostEl, options) {
    const idPrefix = options.idPrefix;
    const minVal = options.min ?? 0;
    const maxVal = options.max ?? 1;
    const stepVal = options.step ?? 0.05;
    const defaultVal = options.defaultVal ?? 0.5;
    const title = options.title || "Block & Text Encoder Weights";

    const isBakeWidget = idPrefix === "bake";
    const widgetState = {
      mode: "easy", // "easy" | "blocks" | "global"
      isSd15: false,
      activeGoalPreset: null,
      easyWeights: {},
      blockWeights: {},
      teWeight: defaultVal,
    };

    const blocks = (mergeState.catalog && mergeState.catalog.blocks) || [];
    const easyGroups = (mergeState.catalog && mergeState.catalog.easy_groups) || [];
    easyGroups.forEach((g) => {
      widgetState.easyWeights[g.id] = defaultVal;
    });
    blocks.forEach((b) => {
      widgetState.blockWeights[b.id] = defaultVal;
    });

    function render() {
      hostEl.innerHTML = "";

      const head = document.createElement("div");
      head.className = "card-head-row";
      const h2 = document.createElement("h2");
      h2.className = "card-title";
      h2.textContent = title;
      head.appendChild(h2);

      const controls = document.createElement("div");
      controls.className = "row-actions";

      const toggle = document.createElement("div");
      toggle.className = "slider-mode-toggle";
      toggle.id = idPrefix + "ModeToggle";
      [
        { id: "easy", label: "Easy" },
        { id: "blocks", label: "20 Blocks" },
        { id: "global", label: "Global Only" },
      ].forEach((m) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "slider-mode-btn" + (widgetState.mode === m.id ? " active" : "");
        btn.dataset.sliderMode = m.id;
        btn.textContent = m.label;
        btn.disabled = widgetState.isSd15 && m.id !== "global";
        btn.onclick = () => {
          widgetState.mode = m.id;
          render();
        };
        toggle.appendChild(btn);
      });
      controls.appendChild(toggle);

      const resetBtn = document.createElement("button");
      resetBtn.type = "button";
      resetBtn.className = "btn ghost sm";
      resetBtn.textContent = "Reset";
      resetBtn.onclick = () => {
        easyGroups.forEach((g) => { widgetState.easyWeights[g.id] = defaultVal; });
        blocks.forEach((b) => { widgetState.blockWeights[b.id] = defaultVal; });
        widgetState.teWeight = defaultVal;
        widgetState.activeGoalPreset = null;
        render();
      };
      controls.appendChild(resetBtn);
      head.appendChild(controls);
      hostEl.appendChild(head);

      // Built-in Goal Preset pill bar (SDXL / Pony only)
      const goalPresets = (mergeState.catalog && mergeState.catalog.goal_presets) || [];
      if (!widgetState.isSd15 && goalPresets.length) {
        const presetBar = document.createElement("div");
        presetBar.className = "goal-preset-bar";
        presetBar.id = idPrefix + "GoalPresetBar";
        const barLabel = document.createElement("span");
        barLabel.className = "muted small goal-preset-label";
        barLabel.textContent = "Goal Presets:";
        presetBar.appendChild(barLabel);

        const pillsWrap = document.createElement("div");
        pillsWrap.className = "goal-preset-pills";
        goalPresets.forEach((gp) => {
          const pill = document.createElement("button");
          pill.type = "button";
          pill.className = "chip goal-preset-pill" + (widgetState.activeGoalPreset === gp.id ? " active" : "");
          pill.dataset.goalPreset = gp.id;
          pill.textContent = gp.label;
          pill.title = gp.description || "";
          pill.onclick = () => {
            const ew = (isBakeWidget && gp.bake_easy_weights) ? gp.bake_easy_weights : gp.easy_weights;
            const bw = (isBakeWidget && gp.bake_block_weights) ? gp.bake_block_weights : gp.block_weights;
            const te = (isBakeWidget && gp.bake_text_encoder_weight !== undefined)
              ? gp.bake_text_encoder_weight
              : gp.text_encoder_weight;
            if (ew) Object.assign(widgetState.easyWeights, ew);
            if (bw) Object.assign(widgetState.blockWeights, bw);
            if (te !== undefined && te !== null) widgetState.teWeight = Number(te);
            widgetState.activeGoalPreset = gp.id;
            if (widgetState.mode === "global") widgetState.mode = "blocks";
            render();
            toast("Applied goal preset: " + gp.label + " (editable)");
          };
          pillsWrap.appendChild(pill);
        });
        presetBar.appendChild(pillsWrap);

        const activeObj = goalPresets.find((x) => x.id === widgetState.activeGoalPreset);
        if (activeObj && activeObj.description) {
          const descEl = document.createElement("div");
          descEl.className = "muted small goal-preset-desc";
          descEl.textContent = activeObj.description;
          presetBar.appendChild(descEl);
        }
        hostEl.appendChild(presetBar);
      }

      // SD 1.5 auto-hide notice
      if (widgetState.isSd15) {
        const note = document.createElement("div");
        note.id = idPrefix + "Sd15Notice";
        note.className = "alert amber";
        note.style.marginTop = "10px";
        note.innerHTML =
          "<strong>SD 1.5 checkpoint detected:</strong> SD 1.5 uses a different UNet layout than SDXL/Pony, so the Easy and 20 SDXL block sliders are hidden. Global Alpha/Strength and the Text Encoders slider apply cleanly.";
        hostEl.appendChild(note);
      }

      // Separate Text Encoders slider (always available)
      const teBox = document.createElement("div");
      teBox.className = "te-slider-box";
      const teHead = document.createElement("div");
      teHead.className = "slider-label-row";
      const teLbl = document.createElement("span");
      teLbl.innerHTML = "<strong>Text Encoders (CLIP-L / CLIP-G)</strong> <span class='muted small'>— prompt following vs. likeness</span>";
      const teValEl = document.createElement("strong");
      teValEl.id = idPrefix + "TeVal";
      teValEl.textContent = Number(widgetState.teWeight).toFixed(2);
      teHead.appendChild(teLbl);
      teHead.appendChild(teValEl);
      const teInput = document.createElement("input");
      teInput.type = "range";
      teInput.id = idPrefix + "TeSlider";
      teInput.min = String(minVal);
      teInput.max = String(maxVal);
      teInput.step = String(stepVal);
      teInput.value = String(widgetState.teWeight);
      teInput.oninput = () => {
        widgetState.teWeight = Number(teInput.value);
        teValEl.textContent = widgetState.teWeight.toFixed(2);
        if (widgetState.activeGoalPreset) {
          widgetState.activeGoalPreset = null;
          hostEl.querySelectorAll(".goal-preset-pill.active").forEach((el) => el.classList.remove("active"));
        }
      };
      teBox.appendChild(teHead);
      teBox.appendChild(teInput);
      hostEl.appendChild(teBox);

      if (widgetState.isSd15 || widgetState.mode === "global") {
        if (!widgetState.isSd15) {
          const p = document.createElement("p");
          p.className = "muted small";
          p.style.marginTop = "12px";
          p.textContent = "Global Only mode applies your Global Alpha / Strength uniformly across all 20 SDXL/Pony UNet blocks.";
          hostEl.appendChild(p);
        }
        return;
      }

      if (widgetState.mode === "easy") {
        const list = document.createElement("div");
        list.className = "easy-slider-list";
        list.id = idPrefix + "EasyList";
        easyGroups.forEach((g) => {
          const item = document.createElement("div");
          item.className = "easy-slider-item";
          const row = document.createElement("div");
          row.className = "slider-label-row";
          const lbl = document.createElement("strong");
          lbl.textContent = g.label;
          const valSpan = document.createElement("span");
          valSpan.className = "badge slate";
          valSpan.textContent = Number(widgetState.easyWeights[g.id]).toFixed(2);
          row.appendChild(lbl);
          row.appendChild(valSpan);

          const desc = document.createElement("div");
          desc.className = "muted small";
          desc.style.marginBottom = "6px";
          desc.textContent = g.description;

          const slider = document.createElement("input");
          slider.type = "range";
          slider.min = String(minVal);
          slider.max = String(maxVal);
          slider.step = String(stepVal);
          slider.value = String(widgetState.easyWeights[g.id]);
          slider.oninput = () => {
            const v = Number(slider.value);
            widgetState.easyWeights[g.id] = v;
            valSpan.textContent = v.toFixed(2);
            if (widgetState.activeGoalPreset) {
              widgetState.activeGoalPreset = null;
              hostEl.querySelectorAll(".goal-preset-pill.active").forEach((el) => el.classList.remove("active"));
            }
            // Keep 20-block values synced so switching Easy -> 20 Blocks preserves adjustments
            (g.blocks || []).forEach((bid) => {
              widgetState.blockWeights[bid] = v;
            });
          };

          item.appendChild(row);
          item.appendChild(desc);
          item.appendChild(slider);
          list.appendChild(item);
        });
        hostEl.appendChild(list);
      } else {
        const grid = document.createElement("div");
        grid.className = "block-slider-grid";
        grid.id = idPrefix + "BlockGrid";
        blocks.forEach((b) => {
          const cell = document.createElement("div");
          cell.className = "block-slider-cell";
          cell.title = b.description;
          const bhead = document.createElement("div");
          bhead.className = "block-head";
          const nameSpan = document.createElement("span");
          nameSpan.textContent = b.label;
          const valSpan = document.createElement("span");
          valSpan.textContent = Number(widgetState.blockWeights[b.id]).toFixed(2);
          bhead.appendChild(nameSpan);
          bhead.appendChild(valSpan);

          const slider = document.createElement("input");
          slider.type = "range";
          slider.min = String(minVal);
          slider.max = String(maxVal);
          slider.step = String(stepVal);
          slider.value = String(widgetState.blockWeights[b.id]);
          slider.oninput = () => {
            const v = Number(slider.value);
            widgetState.blockWeights[b.id] = v;
            valSpan.textContent = v.toFixed(2);
            if (widgetState.activeGoalPreset) {
              widgetState.activeGoalPreset = null;
              hostEl.querySelectorAll(".goal-preset-pill.active").forEach((el) => el.classList.remove("active"));
            }
          };

          cell.appendChild(bhead);
          cell.appendChild(slider);
          grid.appendChild(cell);
        });
        hostEl.appendChild(grid);
      }
    }

    render();

    return {
      render,
      setArchitecture(arch) {
        const sd15 = arch === "sd15";
        widgetState.isSd15 = sd15;
        if (sd15) widgetState.mode = "global";
        render();
      },
      setValues(cfg) {
        if (cfg.slider_mode && !widgetState.isSd15) widgetState.mode = cfg.slider_mode;
        if (cfg.easy_weights) Object.assign(widgetState.easyWeights, cfg.easy_weights);
        if (cfg.block_weights) Object.assign(widgetState.blockWeights, cfg.block_weights);
        if (cfg.text_encoder_weight !== undefined && cfg.text_encoder_weight !== null) {
          widgetState.teWeight = Number(cfg.text_encoder_weight);
        }
        render();
      },
      getValues() {
        return {
          slider_mode: widgetState.isSd15 ? "global" : widgetState.mode,
          easy_weights: { ...widgetState.easyWeights },
          block_weights: { ...widgetState.blockWeights },
          text_encoder_weight: Number(widgetState.teWeight),
        };
      },
    };
  }

  /* ----------------------------------------------------------------------
     METHOD CARD & TUNING PARAMS
     ---------------------------------------------------------------------- */
  function updateMethodCard() {
    const sel = $("mergeMethodSelect");
    if (!sel || !mergeState.catalog) return;
    const methodId = sel.value;
    const m = (mergeState.catalog.methods || []).find((x) => x.id === methodId);
    if (!m) return;

    $("methodCardName").textContent = m.name;
    $("methodCardFormula").textContent = m.formula_hint || "";
    $("methodCardTagline").textContent = m.tagline || "";
    $("methodCardPlain").textContent = m.plain_english || "";
    $("methodCardWhen").textContent = m.when_to_use || "";

    $("mergeModelCWrap").classList.toggle("hidden", !m.requires_model_c);
    $("mergeExtraDonorsWrap").classList.toggle("hidden", !m.supports_multi_donor);

    const params = m.params || [];
    $("mergeTuningWrap").classList.toggle("hidden", params.length === 0);
    $("mergeDensityWrap").classList.toggle("hidden", !params.includes("density"));
    $("mergeEpsilonWrap").classList.toggle("hidden", !params.includes("epsilon"));
    $("mergeGammaWrap").classList.toggle("hidden", !params.includes("gamma"));
    $("mergeRowwiseWrap").classList.toggle("hidden", !params.includes("nuslerp_rowwise"));
  }

  /* ----------------------------------------------------------------------
     POPULATE MODEL DROPDOWNS
     ---------------------------------------------------------------------- */
  function fillSelect(sel, items, emptyText, labelFn) {
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";
    const def = document.createElement("option");
    def.value = "";
    def.textContent = emptyText;
    sel.appendChild(def);
    items.forEach((it) => {
      const opt = document.createElement("option");
      opt.value = it.path;
      opt.textContent = labelFn ? labelFn(it) : it.name;
      if (it.architecture) opt.dataset.arch = it.architecture;
      if (it.role) opt.dataset.role = it.role;
      if (it.role_label) opt.dataset.roleLabel = it.role_label;
      opt.dataset.filename = it.filename || it.name;
      sel.appendChild(opt);
    });
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
      sel.value = prev;
    }
  }

  function ckptLabel(c) {
    const arch = (c.architecture || "unknown").toUpperCase();
    return c.name + " [" + arch + " · " + formatBytes(c.size_bytes) + "]";
  }

  function updateArchBadge(selectEl, badgeEl, sliderWidget) {
    if (!selectEl || !badgeEl) return;
    const opt = selectEl.options[selectEl.selectedIndex];
    const arch = opt && opt.dataset ? opt.dataset.arch : "";
    if (!opt || !opt.value) {
      badgeEl.textContent = "Select Checkpoint";
      badgeEl.className = "badge slate";
      if (sliderWidget) sliderWidget.setArchitecture("sdxl");
      return;
    }
    badgeEl.textContent = arch ? arch.toUpperCase() : "UNKNOWN";
    badgeEl.className = arch === "sd15" ? "badge amber" : "badge emerald";
    if (sliderWidget) sliderWidget.setArchitecture(arch || "sdxl");
  }

  function renderExtraDonors() {
    const host = $("mergeExtraDonorsList");
    if (!host) return;
    host.innerHTML = "";
    mergeState.extraDonors.forEach((d, idx) => {
      const row = document.createElement("div");
      row.className = "donor-row";

      const sel = document.createElement("select");
      fillSelect(sel, mergeState.models.checkpoints, "Select donor checkpoint…", ckptLabel);
      sel.value = d.path || "";
      sel.onchange = () => { d.path = sel.value; };

      const wInput = document.createElement("input");
      wInput.type = "number";
      wInput.min = "0";
      wInput.max = "4";
      wInput.step = "0.05";
      wInput.value = String(d.weight ?? 1.0);
      wInput.title = "Donor weight";
      wInput.oninput = () => { d.weight = Number(wInput.value) || 0; };

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "btn ghost sm";
      rmBtn.textContent = "×";
      rmBtn.onclick = () => {
        mergeState.extraDonors.splice(idx, 1);
        renderExtraDonors();
      };

      row.appendChild(sel);
      row.appendChild(wInput);
      row.appendChild(rmBtn);
      host.appendChild(row);
    });
  }

  function renderSaveActiveOverrides() {
    const host = $("saveActiveOverridesList");
    if (!host) return;
    host.innerHTML = "";
    if (!mergeState.saveActiveOverrides.length) {
      const empty = document.createElement("span");
      empty.className = "muted small";
      empty.textContent = "No overrides attached yet — add a VAE, CLIP-L (TE1), or CLIP-G (TE2) above.";
      host.appendChild(empty);
      return;
    }
    mergeState.saveActiveOverrides.forEach((ov, idx) => {
      const chip = document.createElement("div");
      chip.className = "lora-chip";
      const roleSpan = document.createElement("span");
      roleSpan.className = "module-role-pill";
      roleSpan.textContent = ov.role_label || ov.role || "MOD";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = ov.filename || ov.name;
      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "lora-chip-remove";
      rm.textContent = "×";
      rm.onclick = () => {
        mergeState.saveActiveOverrides.splice(idx, 1);
        renderSaveActiveOverrides();
      };
      chip.appendChild(roleSpan);
      chip.appendChild(nameSpan);
      chip.appendChild(rm);
      host.appendChild(chip);
    });
  }

  async function refreshMergeModels() {
    const data = await mergeApi("/api/merge/models");
    mergeState.models = data;
    const ckpts = data.checkpoints || [];
    const loras = data.loras || [];
    const vaes = data.vaes || [];
    const tes = data.text_encoders || [];
    const allModules = [...vaes, ...tes];
    const allFiles = [...ckpts, ...loras, ...vaes, ...tes];

    fillSelect($("mergeModelA"), ckpts, ckpts.length ? "Select Model A (base)…" : "No checkpoints in /workspace/models/checkpoints", ckptLabel);
    fillSelect($("mergeModelB"), ckpts, ckpts.length ? "Select Model B (donor)…" : "No checkpoints found", ckptLabel);
    fillSelect($("mergeModelC"), ckpts, "Select Model C (reference base)…", ckptLabel);
    fillSelect($("mergeVaeSelect"), vaes, "Keep Model A VAE", (v) => v.name);

    fillSelect($("bakeCheckpointSelect"), ckpts, ckpts.length ? "Select target checkpoint…" : "No checkpoints found", ckptLabel);
    fillSelect($("bakeLoraSelect"), loras, loras.length ? "Select LoRA / DoRA / LoKr…" : "No LoRAs found", (l) => l.name + (l.lora_format ? " [" + l.lora_format + "]" : ""));
    fillSelect($("bakeVaeSelect"), vaes, "Keep Checkpoint VAE", (v) => v.name);

    fillSelect($("loraMergeA"), loras, loras.length ? "Select LoRA A…" : "No LoRAs found", (l) => l.name);
    fillSelect($("loraMergeB"), loras, loras.length ? "Select LoRA B…" : "No LoRAs found", (l) => l.name);

    fillSelect($("extractFinetunedSelect"), ckpts, "Select fine-tuned checkpoint…", ckptLabel);
    fillSelect($("extractBaseSelect"), ckpts, "Select base checkpoint…", ckptLabel);

    fillSelect($("saveActiveCheckpointSelect"), ckpts, "Select base checkpoint…", ckptLabel);
    fillSelect($("saveActiveOverrideSelect"), allModules, allModules.length ? "Select VAE or Text Encoder…" : "No VAEs or Text Encoders found", (m) => "[" + (m.role_label || m.role || "MOD") + "] " + m.name);

    fillSelect($("inspectModelSelect"), allFiles, allFiles.length ? "Select any .safetensors file…" : "No local .safetensors files found", (f) => "[" + (f.kind || "file").toUpperCase() + "] " + f.name);

    updateArchBadge($("mergeModelA"), $("ckptArchBadge"), mergeState.ckptSlider);
    updateArchBadge($("bakeCheckpointSelect"), $("bakeArchBadge"), mergeState.bakeSlider);
    renderExtraDonors();
  }

  async function refreshPresets() {
    const res = await mergeApi("/api/merge/presets");
    mergeState.presets = (res && res.presets) || [];
    const sel = $("mergePresetSelect");
    if (!sel) return;
    sel.innerHTML = "";
    const def = document.createElement("option");
    def.value = "";
    def.textContent = mergeState.presets.length ? "Saved presets…" : "No saved presets";
    sel.appendChild(def);
    mergeState.presets.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.name;
      opt.textContent = p.name + " (" + (p.method || "weighted_sum") + ")";
      sel.appendChild(opt);
    });
  }

  async function refreshActiveModel() {
    const banner = $("saveActiveDetectedBanner");
    if (banner) banner.textContent = "Checking active model in Generate…";
    try {
      const res = await mergeApi("/api/merge/active-model");
      if (res.has_active_model && res.checkpoint_path) {
        if ($("saveActiveCheckpointSelect")) $("saveActiveCheckpointSelect").value = res.checkpoint_path;
        mergeState.saveActiveOverrides = (res.overrides || []).map((o) => ({
          path: o.path,
          filename: o.filename,
          role: o.role,
          role_label: o.role_label,
        }));
        renderSaveActiveOverrides();
        if (banner) {
          banner.className = "alert emerald";
          banner.innerHTML =
            "<strong>Active model detected:</strong> " +
            res.checkpoint_name +
            (res.overrides && res.overrides.length
              ? " + " + res.overrides.map((o) => o.filename + " (" + o.role_label + ")").join(", ")
              : " (no external VAE/TE overrides attached)");
        }
      } else {
        if (banner) {
          banner.className = "alert amber";
          banner.textContent =
            "No active model detected from Generate — you can still pick a base checkpoint and VAE / Text Encoder overrides manually below.";
        }
      }
    } catch (err) {
      if (banner) {
        banner.className = "alert amber";
        banner.textContent = "Could not query active model (" + err.message + "). Pick files manually below.";
      }
    }
  }

  /* ----------------------------------------------------------------------
     ACTIVE JOB POLLING & SURVIVES-RELOAD BANNER
     ---------------------------------------------------------------------- */
  function renderJobBanner(job) {
    const banner = $("mergeJobBanner");
    const pill = $("mergeIndicatorPill");
    if (!job) {
      if (banner) banner.classList.add("hidden");
      if (pill) pill.classList.add("hidden");
      return;
    }
    banner.classList.remove("hidden");
    $("mergeJobTitle").textContent = "Job · " + job.kind.replace(/_/g, " ").toUpperCase();
    $("mergeJobMsg").textContent = job.message || "";
    const pct = Math.max(0, Math.min(100, Number(job.percent) || 0));
    $("mergeJobPct").textContent = pct + "%";
    $("mergeJobBar").style.width = pct + "%";

    const badge = $("mergeJobStatusBadge");
    const cancelBtn = $("mergeJobCancelBtn");
    const dismissBtn = $("mergeJobDismissBtn");
    const summaryEl = $("mergeJobSummary");

    if (job.status === "running" || job.status === "queued") {
      badge.textContent = "Running";
      badge.className = "badge cobalt";
      cancelBtn.classList.remove("hidden");
      dismissBtn.classList.add("hidden");
      summaryEl.classList.add("hidden");
      if (pill) {
        pill.classList.remove("hidden");
        $("mergeIndicatorLabel").textContent = "Merging " + pct + "%";
      }
    } else if (job.status === "completed") {
      badge.textContent = "Completed";
      badge.className = "badge emerald";
      cancelBtn.classList.add("hidden");
      dismissBtn.classList.remove("hidden");
      if (pill) pill.classList.add("hidden");
      if (job.result) {
        summaryEl.classList.remove("hidden");
        const r = job.result;
        summaryEl.innerHTML =
          "<strong>Saved:</strong> " +
          (r.output_filename || r.output_path || "") +
          (r.output_size_bytes ? " (" + formatBytes(r.output_size_bytes) + ")" : "") +
          (r.elapsed_seconds !== undefined ? " · " + r.elapsed_seconds + "s" : "") +
          (r.unmatched_tensors ? " · Unmatched keys kept from Model A: " + r.unmatched_tensors : "");
      }
    } else {
      badge.textContent = job.status === "cancelled" ? "Cancelled" : "Error";
      badge.className = job.status === "cancelled" ? "badge amber" : "badge danger";
      cancelBtn.classList.add("hidden");
      dismissBtn.classList.remove("hidden");
      if (pill) pill.classList.add("hidden");
      if (job.error) {
        summaryEl.classList.remove("hidden");
        summaryEl.textContent = "Error: " + job.error;
      }
    }
  }

  function startJobPolling(jobId) {
    mergeState.activeJobId = jobId;
    clearTimeout(mergeState.pollTimer);
    const tick = async () => {
      try {
        const job = await mergeApi("/api/jobs/" + encodeURIComponent(jobId));
        renderJobBanner(job);
        if (job.status === "running" || job.status === "queued") {
          mergeState.pollTimer = setTimeout(tick, 600);
        } else {
          if (job.status === "completed") {
            toast("Merge job completed: " + (job.result && job.result.output_filename ? job.result.output_filename : "done"));
            refreshMergeModels().catch(() => {});
          }
        }
      } catch {
        // stop polling if job disappears
      }
    };
    tick();
  }

  async function reattachActiveMergeJob() {
    try {
      const res = await mergeApi("/api/jobs?active=1");
      const active = (res && res.jobs && res.jobs[0]) || null;
      if (active) {
        renderJobBanner(active);
        startJobPolling(active.job_id);
      }
    } catch {
      // ignore
    }
  }

  /* ----------------------------------------------------------------------
     ACTIONS (Merge, Bake, LoRA Merge, Extract, Save Active, Inspect)
     ---------------------------------------------------------------------- */
  function buildCheckpointMergePayload() {
    const modelA = $("mergeModelA").value;
    const modelB = $("mergeModelB").value;
    const donors = [];
    if (modelB) donors.push({ path: modelB, weight: 1.0 });
    mergeState.extraDonors.forEach((d) => {
      if (d.path) donors.push({ path: d.path, weight: Number(d.weight) || 1.0 });
    });
    const sliders = mergeState.ckptSlider ? mergeState.ckptSlider.getValues() : {};
    return {
      method: $("mergeMethodSelect").value,
      model_a: modelA,
      donors,
      model_c: $("mergeModelC").value || null,
      vae_path: $("mergeVaeSelect").value || null,
      output_name: $("mergeOutputName").value.trim(),
      alpha: Number($("mergeAlphaSlider").value),
      slider_mode: sliders.slider_mode || "easy",
      easy_weights: sliders.easy_weights || {},
      block_weights: sliders.block_weights || {},
      text_encoder_weight: sliders.text_encoder_weight,
      density: Number($("mergeDensityInput").value) || 0.5,
      epsilon: Number($("mergeEpsilonInput").value) || 0.1,
      gamma: Number($("mergeGammaInput").value) || 0.01,
      nuslerp_rowwise: Boolean($("mergeRowwiseToggle").checked),
      norm_clamp: Boolean($("mergeNormClampToggle").checked),
      precision: $("mergePrecisionSelect").value,
      save_metadata: Boolean($("mergeSaveMetaToggle").checked),
    };
  }

  function wireEvents() {
    // Sub-tab switching + plain-English one-line description
    const MERGE_TAB_DESCRIPTIONS = {
      ckpt: "Blend two or more checkpoints together with weighted sum, SLERP, TIES, or DARE — zero VRAM required.",
      "save-active": "Save your currently loaded Generate checkpoint and active LoRAs as a single standalone checkpoint.",
      bake: "Permanently bake one or more LoRAs into a base checkpoint at custom strengths.",
      "lora-merge": "Combine multiple LoRA files into a single LoRA with individual weights.",
      extract: "Extract a LoRA representing the difference between a fine-tuned checkpoint and its base.",
      inspect: "Inspect any .safetensors file's architecture, precision, tensor count, and embedded metadata.",
    };
    document.querySelectorAll(".merge-subtab").forEach((btn) => {
      btn.onclick = () => {
        const tab = btn.dataset.mergeTab;
        mergeState.activeSubTab = tab;
        document.querySelectorAll(".merge-subtab").forEach((b) => {
          const active = b.dataset.mergeTab === tab;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".merge-panel").forEach((p) => {
          p.classList.toggle("active", p.id === "merge-panel-" + tab);
        });
        const descEl = $("mergeTabDesc");
        if (descEl && MERGE_TAB_DESCRIPTIONS[tab]) {
          descEl.textContent = MERGE_TAB_DESCRIPTIONS[tab];
        }
        if (tab === "save-active") refreshActiveModel();
      };
    });

    if ($("mergeIndicatorPill")) {
      $("mergeIndicatorPill").onclick = () => {
        if (typeof window.setWorkspaceMode === "function") {
          window.setWorkspaceMode("merge");
        } else {
          const btn = document.querySelector('.nav-mode-btn[data-mode="merge"]');
          if (btn) btn.click();
        }
      };
    }

    $("mergeRefreshModelsBtn").onclick = async () => {
      await refreshMergeModels();
      toast("Model list refreshed.");
    };

    $("mergeMethodSelect").onchange = updateMethodCard;
    $("mergeModelA").onchange = () => updateArchBadge($("mergeModelA"), $("ckptArchBadge"), mergeState.ckptSlider);
    $("bakeCheckpointSelect").onchange = () => updateArchBadge($("bakeCheckpointSelect"), $("bakeArchBadge"), mergeState.bakeSlider);

    $("mergeAlphaSlider").oninput = () => {
      $("mergeAlphaVal").textContent = Number($("mergeAlphaSlider").value).toFixed(2);
    };
    $("bakeStrengthSlider").oninput = () => {
      $("bakeStrengthVal").textContent = Number($("bakeStrengthSlider").value).toFixed(2);
    };

    $("mergeAddDonorBtn").onclick = () => {
      if (mergeState.extraDonors.length >= 3) {
        toast("Maximum 4 total donors (Model B + 3 extra donors).");
        return;
      }
      mergeState.extraDonors.push({ path: "", weight: 1.0 });
      renderExtraDonors();
    };

    // Presets
    $("mergeSavePresetBtn").onclick = async () => {
      const name = $("mergePresetNameInput").value.trim();
      if (!name) return toast("Enter a preset name first.");
      const sliders = mergeState.ckptSlider ? mergeState.ckptSlider.getValues() : {};
      try {
        await mergeApi("/api/merge/presets", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name,
            method: $("mergeMethodSelect").value,
            alpha: Number($("mergeAlphaSlider").value),
            ...sliders,
            density: Number($("mergeDensityInput").value) || 0.5,
            epsilon: Number($("mergeEpsilonInput").value) || 0.1,
            gamma: Number($("mergeGammaInput").value) || 0.01,
            nuslerp_rowwise: Boolean($("mergeRowwiseToggle").checked),
            norm_clamp: Boolean($("mergeNormClampToggle").checked),
          }),
        });
        $("mergePresetNameInput").value = "";
        await refreshPresets();
        toast("Saved preset: " + name);
      } catch (err) {
        toast("Save preset failed: " + err.message);
      }
    };

    $("mergeLoadPresetBtn").onclick = () => {
      const name = $("mergePresetSelect").value;
      const p = mergeState.presets.find((x) => x.name === name);
      if (!p) return;
      if (p.method) $("mergeMethodSelect").value = p.method;
      if (p.alpha !== undefined) {
        $("mergeAlphaSlider").value = String(p.alpha);
        $("mergeAlphaVal").textContent = Number(p.alpha).toFixed(2);
      }
      if (p.density !== undefined) $("mergeDensityInput").value = String(p.density);
      if (p.epsilon !== undefined) $("mergeEpsilonInput").value = String(p.epsilon);
      if (p.gamma !== undefined) $("mergeGammaInput").value = String(p.gamma);
      $("mergeRowwiseToggle").checked = Boolean(p.nuslerp_rowwise);
      $("mergeNormClampToggle").checked = Boolean(p.norm_clamp);
      updateMethodCard();
      if (mergeState.ckptSlider) mergeState.ckptSlider.setValues(p);
      toast("Loaded preset: " + p.name);
    };

    $("mergeDeletePresetBtn").onclick = async () => {
      const name = $("mergePresetSelect").value;
      if (!name) return;
      try {
        await mergeApi("/api/merge/presets/" + encodeURIComponent(name), { method: "DELETE" });
        await refreshPresets();
        toast("Deleted preset: " + name);
      } catch (err) {
        toast("Delete failed: " + err.message);
      }
    };

    // Checkpoint Merge Preflight & Run
    $("mergePreflightBtn").onclick = async () => {
      const box = $("mergePreflightBox");
      try {
        const res = await mergeApi("/api/merge/preflight", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildCheckpointMergePayload()),
        });
        box.classList.remove("hidden");
        box.className = res.warnings && res.warnings.length ? "alert amber" : "alert emerald";
        box.innerHTML =
          "<strong>Preflight OK:</strong> " +
          res.output_filename +
          " (" + res.architecture.toUpperCase() + ", est. " + formatBytes(res.estimated_output_bytes) + ")" +
          (res.warnings && res.warnings.length ? "<br/>" + res.warnings.join("<br/>") : "");
      } catch (err) {
        box.classList.remove("hidden");
        box.className = "alert danger";
        box.textContent = "Preflight error: " + err.message;
      }
    };

    $("mergeRunBtn").onclick = async () => {
      try {
        const job = await mergeApi("/api/merge/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildCheckpointMergePayload()),
        });
        renderJobBanner(job);
        startJobPolling(job.job_id);
      } catch (err) {
        toast("Merge failed to start: " + err.message);
      }
    };

    // LoRA Bake-in Dry Run & Run
    function buildBakePayload(dryRun) {
      const sliders = mergeState.bakeSlider ? mergeState.bakeSlider.getValues() : {};
      return {
        checkpoint_path: $("bakeCheckpointSelect").value,
        lora_path: $("bakeLoraSelect").value,
        vae_path: $("bakeVaeSelect").value || null,
        output_name: $("bakeOutputName").value.trim(),
        strength: Number($("bakeStrengthSlider").value),
        slider_mode: sliders.slider_mode || "easy",
        easy_weights: sliders.easy_weights || {},
        block_weights: sliders.block_weights || {},
        text_encoder_weight: sliders.text_encoder_weight,
        precision: $("bakePrecisionSelect").value,
        dry_run: Boolean(dryRun),
      };
    }

    $("bakeDryRunBtn").onclick = async () => {
      const box = $("bakeDryRunReport");
      try {
        const r = await mergeApi("/api/merge/bake", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildBakePayload(true)),
        });
        box.classList.remove("hidden");
        box.innerHTML =
          "<strong>Dry Run Match Report:</strong> " +
          r.matched_modules + " / " + r.total_lora_modules + " LoRA modules matched (" +
          r.lora_format + " → " + r.checkpoint_architecture.toUpperCase() + ", est. " +
          formatBytes(r.estimated_output_bytes) + ")." +
          (r.unmatched_modules ? "<br/><span class='muted'>Unmatched: " + r.unmatched_modules + "</span>" : "");
      } catch (err) {
        box.classList.remove("hidden");
        box.textContent = "Dry run failed: " + err.message;
      }
    };

    $("bakeRunBtn").onclick = async () => {
      try {
        const job = await mergeApi("/api/merge/bake", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildBakePayload(false)),
        });
        renderJobBanner(job);
        startJobPolling(job.job_id);
      } catch (err) {
        toast("LoRA Bake-in failed: " + err.message);
      }
    };

    // LoRA Merge
    $("loraMergeRunBtn").onclick = async () => {
      try {
        const job = await mergeApi("/api/merge/lora-merge", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            lora_a: $("loraMergeA").value,
            lora_b: $("loraMergeB").value,
            weight_a: Number($("loraMergeWeightA").value),
            weight_b: Number($("loraMergeWeightB").value),
            precision: $("loraMergePrecision").value,
            output_name: $("loraMergeOutputName").value.trim(),
          }),
        });
        renderJobBanner(job);
        startJobPolling(job.job_id);
      } catch (err) {
        toast("LoRA Merge failed: " + err.message);
      }
    };

    // LoRA Extract
    $("extractRunBtn").onclick = async () => {
      try {
        const job = await mergeApi("/api/merge/extract", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            finetuned_path: $("extractFinetunedSelect").value,
            base_path: $("extractBaseSelect").value,
            rank: Number($("extractRankInput").value) || 16,
            conv_rank: Number($("extractConvRankInput").value) || 8,
            clamp: Number($("extractClampInput").value) || 0.99,
            include_text_encoders: Boolean($("extractIncludeTeToggle").checked),
            precision: $("extractPrecisionSelect").value,
            output_name: $("extractOutputName").value.trim(),
          }),
        });
        renderJobBanner(job);
        startJobPolling(job.job_id);
      } catch (err) {
        toast("LoRA Extract failed: " + err.message);
      }
    };

    // Save Active Model
    $("saveActiveRefreshBtn").onclick = refreshActiveModel;
    $("saveActiveAddOverrideBtn").onclick = () => {
      const sel = $("saveActiveOverrideSelect");
      const opt = sel.options[sel.selectedIndex];
      if (!opt || !opt.value) return;
      const role = opt.dataset.role || "unknown";
      // Enforce at most 1 VAE, 1 CLIP-L (te1), 1 CLIP-G (te2)
      if (role === "vae" || role === "te1" || role === "te2") {
        mergeState.saveActiveOverrides = mergeState.saveActiveOverrides.filter((x) => x.role !== role);
      }
      mergeState.saveActiveOverrides.push({
        path: opt.value,
        filename: opt.dataset.filename || opt.textContent,
        role,
        role_label: opt.dataset.roleLabel || role,
      });
      sel.value = "";
      renderSaveActiveOverrides();
    };

    function buildSaveActivePayload(dryRun) {
      return {
        checkpoint_path: $("saveActiveCheckpointSelect").value,
        override_paths: mergeState.saveActiveOverrides.map((o) => o.path),
        precision: $("saveActivePrecisionSelect").value,
        output_name: $("saveActiveOutputName").value.trim(),
        dry_run: Boolean(dryRun),
      };
    }

    $("saveActiveDryRunBtn").onclick = async () => {
      const box = $("saveActiveDryRunReport");
      try {
        const r = await mergeApi("/api/merge/save-active", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildSaveActivePayload(true)),
        });
        box.classList.remove("hidden");
        const lines = (r.overrides || []).map(
          (o) =>
            "• " + o.filename + " [" + o.label + "]: replaces " + o.replaced_keys + " keys, adds " + o.added_keys +
            (o.shape_mismatches ? " (⚠ " + o.shape_mismatches + " shape mismatches!)" : "")
        );
        box.innerHTML =
          "<strong>Dry Run Preview (" + r.architecture.toUpperCase() + ", " + r.target_precision + ", est. " +
          formatBytes(r.estimated_output_bytes) + "):</strong><br/>" +
          (lines.length ? lines.join("<br/>") : "No overrides selected (will save a clean copy).");
      } catch (err) {
        box.classList.remove("hidden");
        box.textContent = "Dry run failed: " + err.message;
      }
    };

    $("saveActiveRunBtn").onclick = async () => {
      try {
        const job = await mergeApi("/api/merge/save-active", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildSaveActivePayload(false)),
        });
        renderJobBanner(job);
        startJobPolling(job.job_id);
      } catch (err) {
        toast("Save Active Model failed: " + err.message);
      }
    };

    // Model Inspector & Clear Metadata
    $("inspectRunBtn").onclick = async () => {
      const path = $("inspectModelSelect").value;
      if (!path) return toast("Select a model file to inspect.");
      try {
        const r = await mergeApi("/api/merge/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path }),
        });
        $("inspectResultArea").classList.remove("hidden");
        $("inspectClearMetaBtn").disabled = false;

        const stats = [
          { k: "Architecture", v: (r.architecture || "unknown").toUpperCase() + (r.lora_format ? " (" + r.lora_format + ")" : "") },
          { k: "Precision", v: r.dominant_dtype || "—" },
          { k: "Tensors", v: String(r.tensor_count || 0) },
          { k: "File Size", v: formatBytes(r.file_size_bytes) },
          { k: "Metadata Keys", v: String(r.metadata_key_count || 0) },
        ];
        $("inspectStatCards").innerHTML = stats
          .map((s) => "<div class='stat-pill'><span class='stat-k'>" + s.k + "</span><strong class='stat-v'>" + s.v + "</strong></div>")
          .join("");

        const triggers = r.trigger_words || [];
        $("inspectTriggersWrap").classList.toggle("hidden", triggers.length === 0);
        $("inspectTriggersList").innerHTML = triggers
          .map((t) => "<span class='tag-chip'>" + t.tag + " (" + t.count + ")</span>")
          .join("");

        const grid = $("inspectDetailsGrid");
        grid.innerHTML = "";
        const blocks = [
          { title: "Dtype Breakdown", data: r.dtype_breakdown },
          { title: "Training / ModelSpec Info", data: r.training_info },
          { title: "Merge Recipes", data: r.merge_recipes },
        ];
        blocks.forEach((b) => {
          const card = document.createElement("div");
          const h = document.createElement("strong");
          h.className = "small";
          h.textContent = b.title;
          const pre = document.createElement("pre");
          pre.className = "inspector-pre";
          pre.style.marginTop = "6px";
          pre.textContent = JSON.stringify(b.data || {}, null, 2);
          card.appendChild(h);
          card.appendChild(pre);
          grid.appendChild(card);
        });
      } catch (err) {
        toast("Inspect failed: " + err.message);
      }
    };

    $("inspectClearMetaBtn").onclick = async () => {
      const path = $("inspectModelSelect").value;
      if (!path) return;
      try {
        const res = await mergeApi("/api/merge/clear-metadata", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path }),
        });
        toast("Saved clean copy without metadata (" + res.removed_metadata_keys + " keys removed).");
        await refreshMergeModels();
      } catch (err) {
        toast("Clear metadata failed: " + err.message);
      }
    };

    // Job Banner Cancel / Dismiss
    $("mergeJobCancelBtn").onclick = async () => {
      if (!mergeState.activeJobId) return;
      try {
        const job = await mergeApi("/api/jobs/" + encodeURIComponent(mergeState.activeJobId) + "/cancel", {
          method: "POST",
        });
        renderJobBanner(job);
        toast("Merge job cancelled.");
      } catch (err) {
        toast("Cancel failed: " + err.message);
      }
    };

    $("mergeJobDismissBtn").onclick = () => {
      $("mergeJobBanner").classList.add("hidden");
    };
  }

  async function initMergeTab() {
    if (mergeState.initialized) {
      await refreshMergeModels();
      await reattachActiveMergeJob();
      return;
    }
    mergeState.initialized = true;

    try {
      mergeState.catalog = await mergeApi("/api/merge/methods");
    } catch (err) {
      console.error("Failed to load merge catalog:", err);
      return;
    }

    // Populate 11-method selector
    const sel = $("mergeMethodSelect");
    if (sel) {
      sel.innerHTML = "";
      (mergeState.catalog.methods || []).forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.name;
        sel.appendChild(opt);
      });
    }
    updateMethodCard();

    // Mount Shared Slider Widget identically on Checkpoint Merge & LoRA Bake-in
    mergeState.ckptSlider = createSliderWidget($("ckptSliderHost"), {
      idPrefix: "ckpt",
      min: 0,
      max: 1,
      step: 0.05,
      defaultVal: 0.5,
      title: "Per-Block & Text Encoder Blend Weights",
    });
    mergeState.bakeSlider = createSliderWidget($("bakeSliderHost"), {
      idPrefix: "bake",
      min: -2,
      max: 2,
      step: 0.05,
      defaultVal: 1.0,
      title: "Per-Block & Text Encoder Bake Strengths",
    });

    wireEvents();
    await Promise.all([refreshMergeModels(), refreshPresets(), reattachActiveMergeJob()]);
  }

  window.onMergeTabOpen = () => {
    initMergeTab().catch((err) => console.error("Merge tab init error:", err));
  };

  // On boot, check if a merge job is already running so the topbar indicator pill reattaches after reload
  document.addEventListener("DOMContentLoaded", () => {
    reattachActiveMergeJob().catch(() => {});
  });
  window.refreshMergeModels = refreshMergeModels;
})();
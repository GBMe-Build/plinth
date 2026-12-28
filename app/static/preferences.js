/* Plinth v1 Preference Ratings, Live Steering Accordion, Portable Zip Export/Import & Train-from-Ratings Modal */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const prefState = {
    byRef: {},
    summary: {
      up: 0,
      down: 0,
      total: 0,
      distinct_prompts: 0,
      paired_count: 0,
      steering_ready: false,
      steering_status_text: "Needs 5 more 👍, 5 more 👎, 3 more distinct prompts to activate live steering",
    },
    loraTargets: [],
    loaded: false,
  };

  function toast(msg, ms) {
    if (typeof window.showToast === "function") {
      window.showToast(msg, ms || 3500);
    }
  }

  function getVerdict(imageRef) {
    if (!imageRef) return null;
    const rec = prefState.byRef[imageRef];
    return rec && rec.verdict ? rec.verdict : null;
  }

  function updateTasteUi() {
    const cb = $("genImproveWhileGenerating");
    const isOn = Boolean(cb && cb.checked);
    const s = prefState.summary || {};
    const up = Number(s.up || 0);
    const down = Number(s.down || 0);
    const total = up + down;

    const sumEl = $("genTasteSummary");
    if (sumEl) {
      if (total === 0) {
        sumEl.textContent = (isOn ? "On" : "Off") + " · 0 ratings yet";
      } else {
        sumEl.textContent = (isOn ? "On" : "Off") + " · " + up + " liked · " + down + " skipped";
      }
    }

    const noteEl = $("genTasteStatusNote");
    if (noteEl) {
      noteEl.textContent = s.steering_status_text || "";
    }

    const step4Btn = $("trainFromRatingsStep4Btn");
    if (step4Btn) {
      step4Btn.classList.toggle("hidden", total <= 0);
    }

    const trainBtn = $("genTasteTrainBtn");
    if (trainBtn) {
      trainBtn.disabled = up <= 0;
    }
    const clearBtn = $("genTasteClearBtn");
    if (clearBtn) {
      clearBtn.disabled = total <= 0;
    }
  }

  function syncRatePairElement(el, imageRef) {
    if (!el) return;
    const v = getVerdict(imageRef);
    const upBtn = el.querySelector(".rate-up");
    const downBtn = el.querySelector(".rate-down");
    if (upBtn) {
      upBtn.classList.toggle("is-up", v === "up");
      upBtn.setAttribute("aria-pressed", v === "up" ? "true" : "false");
    }
    if (downBtn) {
      downBtn.classList.toggle("is-down", v === "down");
      downBtn.setAttribute("aria-pressed", v === "down" ? "true" : "false");
    }
  }

  function syncAllRatePairs() {
    document.querySelectorAll(".rate-pair[data-image-ref]").forEach((el) => {
      syncRatePairElement(el, el.dataset.imageRef || "");
    });
  }

  function emitRatingChanged(detail) {
    updateTasteUi();
    syncAllRatePairs();
    window.dispatchEvent(new CustomEvent("plinth:rating-changed", { detail: detail || {} }));
  }

  async function loadRatings() {
    try {
      const ckpt = $("genModelSelect") ? $("genModelSelect").value : "";
      const qs = ckpt ? "?checkpoint=" + encodeURIComponent(ckpt) : "";
      const res = await fetch("/api/preferences/ratings" + qs);
      if (!res.ok) return prefState.summary;
      const data = await res.json();
      prefState.byRef = data.by_ref || {};
      prefState.summary = {
        up: Number(data.up || 0),
        down: Number(data.down || 0),
        total: Number(data.total || 0),
        distinct_prompts: Number(data.distinct_prompts || 0),
        paired_count: Number(data.paired_count || 0),
        steering_ready: Boolean(data.steering_ready),
        steering_status_text: data.steering_status_text || "",
      };
      prefState.loaded = true;
      emitRatingChanged({ type: "loaded", summary: prefState.summary });
      return prefState.summary;
    } catch (_e) {
      return prefState.summary;
    }
  }

  async function submitRating(opts, verdict) {
    if (!opts || !opts.imageRef) return null;
    try {
      const body = {
        image_ref: opts.imageRef,
        image_path: opts.imagePath || "",
        verdict: verdict,
        source: opts.source || "generate",
        params: opts.params || {},
      };
      if (opts.imageB64) body.image_b64 = opts.imageB64;
      const res = await fetch("/api/preferences/rate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        toast("Could not save rating: " + (err.detail || res.statusText));
        return null;
      }
      const data = await res.json();
      if (data.verdict && data.record) {
        prefState.byRef[opts.imageRef] = data.record;
      } else {
        delete prefState.byRef[opts.imageRef];
      }
      prefState.summary = {
        up: Number(data.up || 0),
        down: Number(data.down || 0),
        total: Number(data.total || 0),
        distinct_prompts: Number(data.distinct_prompts || 0),
        paired_count: Number(data.paired_count || 0),
        steering_ready: Boolean(data.steering_ready),
        steering_status_text: data.steering_status_text || "",
      };
      emitRatingChanged({
        imageRef: opts.imageRef,
        verdict: data.verdict,
        action: data.action,
        summary: prefState.summary,
      });
      return data;
    } catch (e) {
      toast("Rating error: " + e.message);
      return null;
    }
  }

  function createRatePair(opts) {
    const wrap = document.createElement("div");
    wrap.className =
      "rate-pair" +
      (opts && opts.overlay ? " rate-overlay" : "") +
      (opts && opts.dark ? " rate-dark" : "");
    wrap.setAttribute("role", "group");
    wrap.setAttribute("aria-label", "Rate image");
    if (opts && opts.imageRef) wrap.dataset.imageRef = opts.imageRef;

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "rate-btn rate-up";
    upBtn.title = "Like (👍)";
    upBtn.setAttribute("aria-label", "Like image");
    upBtn.textContent = "👍";

    const downBtn = document.createElement("button");
    downBtn.type = "button";
    downBtn.className = "rate-btn rate-down";
    downBtn.title = "Dislike (👎)";
    downBtn.setAttribute("aria-label", "Dislike image");
    downBtn.textContent = "👎";

    const handleClick = (verdict) => (e) => {
      e.stopPropagation();
      if (opts && opts.preventDefault) e.preventDefault();
      submitRating(opts, verdict);
    };
    upBtn.onclick = handleClick("up");
    downBtn.onclick = handleClick("down");

    wrap.appendChild(upBtn);
    wrap.appendChild(downBtn);
    syncRatePairElement(wrap, opts ? opts.imageRef : "");
    return wrap;
  }

  let _lightboxRateOpts = null;

  function updateLightboxRatePair(opts) {
    const el = $("lightboxRatePair");
    if (!el) return;
    if (!opts || !opts.imageRef || opts.source === "png_info" || opts.source === "compare") {
      _lightboxRateOpts = null;
      el.classList.add("hidden");
      delete el.dataset.imageRef;
      return;
    }
    _lightboxRateOpts = opts;
    el.dataset.imageRef = opts.imageRef;
    el.classList.remove("hidden");
    syncRatePairElement(el, opts.imageRef);
  }

  function setModalMode(mode) {
    const isNew = mode !== "continue";
    if ($("prefModeNewRadio")) $("prefModeNewRadio").checked = isNew;
    if ($("prefModeContinueRadio")) $("prefModeContinueRadio").checked = !isNew;
    if ($("prefModeNewCard")) $("prefModeNewCard").classList.toggle("is-selected", isNew);
    if ($("prefModeContinueCard")) $("prefModeContinueCard").classList.toggle("is-selected", !isNew);
    if ($("prefModeNewFields")) $("prefModeNewFields").classList.toggle("hidden", !isNew);
    if ($("prefModeContinueFields")) $("prefModeContinueFields").classList.toggle("hidden", isNew);
  }

  async function openTrainFromRatingsModal() {
    const modal = $("trainFromRatingsModal");
    if (!modal) return;
    modal.classList.remove("hidden");
    setModalMode("new");

    await loadRatings();
    const s = prefState.summary;
    if ($("trainFromRatingsCounts")) {
      $("trainFromRatingsCounts").textContent =
        s.up + " liked (👍) · " + s.down + " skipped (👎) · " + s.paired_count + " prompt-matched DPO pairs";
    }

    const notesEl = $("trainFromRatingsNotes");
    if (notesEl) {
      const notes = [];
      const unpairedDown = Math.max(0, s.down - s.paired_count);
      if (unpairedDown > 0) {
        notes.push("Note: " + unpairedDown + " unpaired 👎 image(s) without a matching 👍 prompt will be skipped.");
      }
      if (s.up === 0) {
        notes.push("Rate at least 1 image with 👍 before training.");
      }
      if (notes.length) {
        notesEl.textContent = notes.join(" ");
        notesEl.classList.remove("hidden");
      } else {
        notesEl.classList.add("hidden");
      }
    }

    // Populate Base Checkpoint select from #genModelSelect
    const ckptSel = $("prefNewBaseCheckpoint");
    const genSel = $("genModelSelect");
    if (ckptSel) {
      ckptSel.innerHTML = "";
      if (genSel && genSel.options.length) {
        Array.from(genSel.options).forEach((o) => {
          const opt = document.createElement("option");
          opt.value = o.value;
          opt.textContent = o.textContent;
          if (o.value === genSel.value) opt.selected = true;
          ckptSel.appendChild(opt);
        });
      } else {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Default Checkpoint";
        ckptSel.appendChild(opt);
      }
    }

    // Populate Continue LoRA picker from /api/preferences/lora-targets
    const contSel = $("prefContinueLoraSelect");
    if (contSel) {
      contSel.innerHTML = '<option value="">Loading LoRAs…</option>';
      try {
        const res = await fetch("/api/preferences/lora-targets");
        const data = res.ok ? await res.json() : { targets: [] };
        prefState.loraTargets = data.targets || [];
        contSel.innerHTML = "";
        if (!prefState.loraTargets.length) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "No saved .safetensors LoRAs found";
          contSel.appendChild(opt);
        } else {
          prefState.loraTargets.forEach((t, idx) => {
            const opt = document.createElement("option");
            opt.value = t.file_path;
            opt.dataset.idx = String(idx);
            opt.textContent = t.label + (t.cropped_dir ? " (35% replay ready)" : "");
            contSel.appendChild(opt);
          });
        }
      } catch (_e) {
        contSel.innerHTML = '<option value="">Could not load LoRAs</option>';
      }
    }
  }

  function closeTrainFromRatingsModal() {
    const modal = $("trainFromRatingsModal");
    if (modal) modal.classList.add("hidden");
  }

  async function handlePrepareTraining() {
    const mode = $("prefModeContinueRadio") && $("prefModeContinueRadio").checked ? "continue" : "new";
    const payload = { mode };
    if (mode === "new") {
      payload.name = ($("prefNewLoraName") && $("prefNewLoraName").value.trim()) || "my_taste_lora";
      payload.base_checkpoint = ($("prefNewBaseCheckpoint") && $("prefNewBaseCheckpoint").value) || "";
    } else {
      const sel = $("prefContinueLoraSelect");
      const targetPath = sel ? sel.value : "";
      if (!targetPath) {
        toast("Please select an existing LoRA to continue.");
        return;
      }
      const match = prefState.loraTargets.find((t) => t.file_path === targetPath) || {};
      payload.target_lora_path = targetPath;
      payload.target_project_slug = match.project_slug || "";
      payload.replay_cropped_dir = match.cropped_dir || "";
      payload.base_checkpoint = match.base_model_path || ($("genModelSelect") ? $("genModelSelect").value : "");
    }

    const btn = $("trainFromRatingsOpenBtn");
    if (btn) btn.disabled = true;
    try {
      const res = await fetch("/api/preferences/prepare-training", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        toast("Could not prepare training: " + (data.detail || res.statusText), 5000);
        return;
      }
      closeTrainFromRatingsModal();
      const slug = data.slug || data.project_id;
      if (typeof window.setWorkspaceMode === "function") {
        window.setWorkspaceMode("train");
      }
      if (typeof window.loadProject === "function" && slug) {
        await window.loadProject(slug);
      }
      if (typeof window.goToStep === "function") {
        window.goToStep(4);
      }
      const warnText = (data.warnings && data.warnings.length) ? " · " + data.warnings[0] : "";
      toast("Prepared " + (data.summary && data.summary.output_name ? data.summary.output_name : slug) + " in Trainer Step 4" + warnText, 6000);
    } catch (e) {
      toast("Prepare training failed: " + e.message, 5000);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function wireEvents() {
    const cb = $("genImproveWhileGenerating");
    if (cb) {
      cb.addEventListener("change", () => updateTasteUi());
    }
    const modelSel = $("genModelSelect");
    if (modelSel) {
      modelSel.addEventListener("change", () => loadRatings());
    }

    const expBtn = $("genTasteExportBtn");
    if (expBtn) {
      expBtn.onclick = () => {
        window.location.href = "/api/preferences/export";
      };
    }

    const impBtn = $("genTasteImportBtn");
    const impInput = $("genTasteImportInput");
    if (impBtn && impInput) {
      impBtn.onclick = () => impInput.click();
      impInput.onchange = async () => {
        const file = impInput.files && impInput.files[0];
        if (!file) return;
        const fd = new FormData();
        fd.append("file", file);
        try {
          const res = await fetch("/api/preferences/import", { method: "POST", body: fd });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) {
            toast("Import failed: " + (data.detail || res.statusText), 5000);
          } else {
            toast(
              "Imported preferences: +" + data.added + " added, " + data.updated + " updated, " + data.skipped + " skipped.",
              5000
            );
            await loadRatings();
          }
        } catch (e) {
          toast("Import error: " + e.message, 5000);
        } finally {
          impInput.value = "";
        }
      };
    }

    const clearBtn = $("genTasteClearBtn");
    if (clearBtn) {
      clearBtn.onclick = async () => {
        if (!window.confirm("Clear all saved 👍 / 👎 ratings?")) return;
        try {
          const res = await fetch("/api/preferences/ratings", { method: "DELETE" });
          if (res.ok) {
            prefState.byRef = {};
            const data = await res.json();
            prefState.summary = {
              up: 0,
              down: 0,
              total: 0,
              distinct_prompts: 0,
              paired_count: 0,
              steering_ready: false,
              steering_status_text: data.steering_status_text || "",
            };
            emitRatingChanged({ type: "cleared", summary: prefState.summary });
            toast("All ratings cleared.");
          }
        } catch (e) {
          toast("Could not clear ratings: " + e.message);
        }
      };
    }

    if ($("genTasteTrainBtn")) $("genTasteTrainBtn").onclick = openTrainFromRatingsModal;
    if ($("trainFromRatingsStep4Btn")) $("trainFromRatingsStep4Btn").onclick = openTrainFromRatingsModal;
    if ($("trainFromRatingsCloseBtn")) $("trainFromRatingsCloseBtn").onclick = closeTrainFromRatingsModal;
    if ($("trainFromRatingsCancelBtn")) $("trainFromRatingsCancelBtn").onclick = closeTrainFromRatingsModal;
    if ($("trainFromRatingsModal")) $("trainFromRatingsModal").onclick = (e) => { if (e.target === $("trainFromRatingsModal")) closeTrainFromRatingsModal(); };
    if ($("trainFromRatingsOpenBtn")) $("trainFromRatingsOpenBtn").onclick = handlePrepareTraining;

    if ($("prefModeNewRadio")) $("prefModeNewRadio").onchange = () => setModalMode("new");
    if ($("prefModeContinueRadio")) $("prefModeContinueRadio").onchange = () => setModalMode("continue");

    if ($("lightboxRateUpBtn")) {
      $("lightboxRateUpBtn").onclick = (e) => {
        e.stopPropagation();
        if (_lightboxRateOpts) submitRating(_lightboxRateOpts, "up");
      };
    }
    if ($("lightboxRateDownBtn")) {
      $("lightboxRateDownBtn").onclick = (e) => {
        e.stopPropagation();
        if (_lightboxRateOpts) submitRating(_lightboxRateOpts, "down");
      };
    }

    window.addEventListener("plinth:rating-changed", () => {
      syncAllRatePairs();
      updateTasteUi();
    });
  }

  window.PlinthPrefs = {
    state: prefState,
    loadRatings,
    getVerdict,
    submitRating,
    createRatePair,
    syncRatePairElement,
    updateLightboxRatePair,
    openTrainFromRatingsModal,
    closeTrainFromRatingsModal,
    updateTasteUi,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      wireEvents();
      loadRatings();
    });
  } else {
    wireEvents();
    loadRatings();
  }
})();

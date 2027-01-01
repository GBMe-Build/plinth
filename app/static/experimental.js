/* Plinth Experimental Training Tab */
(function () {
  "use strict";

  const xtState = {
    options: null,
    status: null,
    startMode: "continue",
    prefSource: "auto",
    prefStrength: "medium",
    filter: "all",
    page: 1,
    userPagedBack: false,
    userEditedAdvanced: false,
    pollTimer: null,
    confirmAction: null,
  };

  function el(id) {
    return document.getElementById(id);
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToastMsg(msg) {
    if (typeof window.showToast === "function") {
      window.showToast(msg);
      return;
    }
    const toast = document.getElementById("toast");
    if (toast) {
      toast.textContent = msg;
      toast.classList.remove("hidden");
      setTimeout(function () { toast.classList.add("hidden"); }, 3200);
    }
  }

  function familyLabel(fam) {
    const map = {
      sdxl: "Standard SDXL",
      pony: "Pony",
      illustrious: "Illustrious",
      sd15: "SD 1.5",
      flux_dit: "Flux (Unsupported)",
      sd3: "SD 3 (Unsupported)",
      unknown: "Unknown",
    };
    return map[String(fam || "sdxl").toLowerCase()] || "Standard SDXL";
  }

  function familyBadgeClass(fam) {
    const f = String(fam || "sdxl").toLowerCase();
    if (f === "pony") return "badge amber";
    if (f === "illustrious") return "badge cobalt";
    if (f === "flux_dit" || f === "sd3" || f === "sd15" || f === "unknown") return "badge danger";
    return "badge slate";
  }

  function getSelectedDatasetObj() {
    const sel = el("xtDatasetSelect");
    if (!sel || !sel.value || !xtState.options) return null;
    const parts = sel.value.split(":");
    const kind = parts[0];
    const id = parts.slice(1).join(":");
    const list =
      kind === "snapshot"
        ? (xtState.options.datasets && xtState.options.datasets.snapshots) || []
        : (xtState.options.datasets && xtState.options.datasets.projects) || [];
    return list.find(function (d) { return d.id === id; }) || null;
  }

  function getSelectedCheckpointObj() {
    const sel = el("xtCheckpointSelect");
    if (!sel || !sel.value || !xtState.options) return null;
    return (xtState.options.checkpoints || []).find(function (c) { return c.name === sel.value; }) || null;
  }

  function getSelectedLoraObj() {
    const sel = el("xtLoraSelect");
    if (!sel || !sel.value || !xtState.options) return null;
    return (xtState.options.loras || []).find(function (l) {
      return l.path === sel.value || l.filename === sel.value;
    }) || null;
  }

  function clampSyntheticInput() {
    const inp = el("xtSyntheticCap");
    const valEl = el("xtSyntheticCapValue");
    if (!inp) return 35;
    let v = Math.round(Number(inp.value || 35));
    if (!Number.isFinite(v)) v = 35;
    v = Math.max(30, Math.min(40, v));
    inp.value = String(v);
    if (valEl) valEl.textContent = v + "%";
    return v;
  }

  function updateSettingsSummary() {
    const rounds = Number((el("xtRounds") && el("xtRounds").value) || 3);
    const cands = Number((el("xtCandidates") && el("xtCandidates").value) || 24);
    const cap = clampSyntheticInput();
    const scoreLabel = xtState.prefSource === "ratings" ? "My 👍 / 👎 ratings" : "Auto scoring";
    const strMap = { low: "Low", medium: "Medium", high: "High" };
    const strLabel = (strMap[xtState.prefStrength] || "Medium") + " strength";
    const sum = el("xtSettingsSummary");
    if (sum) {
      sum.textContent =
        rounds + " rounds · " + cands + " images per round · up to " + cap +
        "% generated images · " + scoreLabel + " · " + strLabel;
    }
  }

  function updateDatasetPreview() {
    const ds = getSelectedDatasetObj();
    const countEl = el("xtDatasetCount");
    const thumbsEl = el("xtDatasetThumbs");
    const msgEl = el("xtDatasetMsg");
    const allProjects = (xtState.options && xtState.options.datasets && xtState.options.datasets.projects) || [];
    const allSnaps = (xtState.options && xtState.options.datasets && xtState.options.datasets.snapshots) || [];

    if (!allProjects.length && !allSnaps.length) {
      if (countEl) countEl.classList.add("hidden");
      if (thumbsEl) {
        thumbsEl.innerHTML = "";
        thumbsEl.classList.add("hidden");
      }
      if (msgEl) {
        msgEl.textContent = "No datasets yet. Create one in LoRA Trainer first.";
        msgEl.classList.remove("hidden");
      }
      return;
    }

    if (msgEl) msgEl.classList.add("hidden");
    if (!ds) {
      if (countEl) countEl.classList.add("hidden");
      if (thumbsEl) {
        thumbsEl.innerHTML = "";
        thumbsEl.classList.add("hidden");
      }
      return;
    }

    if (countEl) {
      countEl.textContent = ds.image_count + " photos";
      countEl.classList.remove("hidden");
    }
    if (msgEl && (ds.needs_crops || ds.error)) {
      msgEl.textContent = ds.error || "Apply crops in LoRA Trainer Step 2 first.";
      msgEl.classList.remove("hidden");
    }
    if (thumbsEl) {
      const thumbs = (ds.thumbnails || []).slice(0, 8);
      if (thumbs.length) {
        thumbsEl.innerHTML = thumbs
          .map(function (u) {
            return '<img src="' + esc(u) + '" alt="Dataset photo" loading="lazy" />';
          })
          .join("");
        thumbsEl.classList.remove("hidden");
      } else {
        thumbsEl.innerHTML = "";
        thumbsEl.classList.add("hidden");
      }
    }
  }

  function updateFamilyAndLoraWarning() {
    const ckpt = getSelectedCheckpointObj();
    const fam = ckpt ? ckpt.model_family : "sdxl";
    const badge = el("xtFamilyBadge");
    if (badge) {
      badge.textContent = familyLabel(fam);
      badge.className = familyBadgeClass(fam);
    }
    const warn = el("xtLoraFamilyWarn");
    const lora = getSelectedLoraObj();
    if (warn) {
      const mismatch =
        xtState.startMode === "continue" &&
        ckpt &&
        lora &&
        lora.model_family &&
        ckpt.model_family &&
        lora.model_family !== ckpt.model_family;
      warn.classList.toggle("hidden", !mismatch);
    }
  }

  function updateStartModeUi() {
    const contBtn = el("xtModeContinueBtn");
    const scrBtn = el("xtModeScratchBtn");
    const contWrap = el("xtContinueWrap");
    const scrWrap = el("xtScratchWrap");
    if (contBtn) contBtn.classList.toggle("active", xtState.startMode === "continue");
    if (scrBtn) scrBtn.classList.toggle("active", xtState.startMode === "scratch");
    if (contWrap) contWrap.classList.toggle("hidden", xtState.startMode !== "continue");
    if (scrWrap) scrWrap.classList.toggle("hidden", xtState.startMode !== "scratch");
    updateFamilyAndLoraWarning();
  }

  function getValidationError() {
    if (xtState.loadError) {
      return xtState.loadError;
    }
    const st = xtState.status;
    if (st && (st.status === "running" || st.status === "stopping")) {
      return "";
    }
    const gpuDeps = xtState.options && xtState.options.gpu_deps;
    if (gpuDeps && gpuDeps.ok === false) {
      const missing = (gpuDeps.missing && gpuDeps.missing.length) ? gpuDeps.missing.join(", ") : "required ML packages";
      return "Missing GPU runtime dependencies: " + missing + ". Restart the pod so startup installs them.";
    }
    const gpuCoord = (st && st.gpu) || (xtState.options && xtState.options.gpu_coordinator) || {};
    if (gpuCoord.owner && gpuCoord.owner !== "idle" && gpuCoord.owner !== "experimental") {
      const labels = {
        training: "LoRA training",
        captioning: "JoyCaption tagging",
        native: "image generation",
      };
      return "The GPU is busy with " + (labels[gpuCoord.owner] || gpuCoord.owner) + ". Wait for it to finish.";
    }
    const ds = getSelectedDatasetObj();
    if (!ds) return "Choose a dataset to continue.";
    if (ds.needs_crops || ds.error) {
      return ds.error || "Apply crops in LoRA Trainer Step 2 first.";
    }
    if (ds.image_count < 10) {
      return "This dataset has " + ds.image_count + " photos. Experimental Training needs at least 10.";
    }
    if (ds.image_count > 50) {
      return "This dataset has " + ds.image_count + " photos. Use 50 or fewer, or use LoRA Trainer for larger sets.";
    }
    const ckpt = getSelectedCheckpointObj();
    if (!ckpt) return "Choose a base checkpoint.";
    if (!ckpt.supported) return "This checkpoint isn't supported for training yet.";

    if (xtState.startMode === "continue") {
      const loras = (xtState.options && xtState.options.loras) || [];
      if (!loras.length) {
        return "No saved LoRAs yet. Choose Start from scratch, or train one in LoRA Trainer.";
      }
      if (!getSelectedLoraObj()) {
        return "Choose the LoRA to continue, or switch to Start from scratch.";
      }
    }

    if (xtState.prefSource === "ratings") {
      const r = (xtState.options && xtState.options.ratings) || { liked: 0, disliked: 0 };
      if ((r.liked || 0) < 5 || (r.disliked || 0) < 5) {
        return "You have " + (r.liked || 0) + " 👍 and " + (r.disliked || 0) + " 👎. Rate more images in Generate, or use Auto.";
      }
    }
    return "";
  }

  function updateValidationAndControls() {
    const st = xtState.status || { status: "idle" };
    const isRunning = st.status === "running" || st.status === "stopping";
    const err = getValidationError();
    const isHardErr = Boolean(
      xtState.loadError ||
      (xtState.options && xtState.options.gpu_deps && xtState.options.gpu_deps.ok === false)
    );

    const startBtn = el("xtStartBtn");
    const stopBtn = el("xtStopBtn");
    const retryBtn = el("xtRetryBtn");
    const reloadBtn = el("xtReloadOptionsBtn");
    const shouldDisableStart = Boolean(err) || isRunning;

    const valEl = el("xtValidationMsg");
    if (valEl) {
      const displayMsg = err || (shouldDisableStart && !isRunning ? "Choose a dataset and model to continue." : "");
      valEl.textContent = displayMsg;
      valEl.classList.toggle("hidden", !displayMsg);
      valEl.classList.toggle("is-error", isHardErr);
    }

    if (startBtn) {
      startBtn.classList.toggle("hidden", isRunning || st.status === "error");
      startBtn.disabled = shouldDisableStart;
      startBtn.textContent =
        st.status === "stopped" || st.status === "rolled_back"
          ? "Start new run"
          : "Start Experimental Training";
    }
    if (stopBtn) {
      stopBtn.classList.toggle("hidden", !isRunning);
      stopBtn.disabled = st.status === "stopping";
      stopBtn.textContent = st.status === "stopping" ? "Stopping…" : "Stop";
    }
    if (retryBtn) {
      retryBtn.classList.toggle("hidden", st.status !== "error");
      retryBtn.disabled = Boolean(err);
    }
    if (reloadBtn) {
      reloadBtn.classList.toggle("hidden", !xtState.loadError);
    }

    const lockIds = [
      "xtDatasetSelect",
      "xtCheckpointSelect",
      "xtLoraSelect",
      "xtNewLoraName",
      "xtRounds",
      "xtCandidates",
      "xtResolution",
      "xtSyntheticCap",
      "xtModeContinueBtn",
      "xtModeScratchBtn",
      "xtPrefAutoBtn",
      "xtPrefRatingsBtn",
    ];
    lockIds.forEach(function (id) {
      const node = el(id);
      if (node) node.disabled = isRunning;
    });
    const ratingsTotal =
      (xtState.options && xtState.options.ratings && xtState.options.ratings.total) || 0;
    const prefRatingsBtn = el("xtPrefRatingsBtn");
    if (prefRatingsBtn && !isRunning) {
      prefRatingsBtn.disabled = ratingsTotal === 0;
    }

    const badge = el("xtStatusBadge");
    if (badge) {
      if (st.status === "running") {
        badge.textContent = "Running";
        badge.className = "badge cobalt";
      } else if (st.status === "stopping") {
        badge.textContent = "Stopping";
        badge.className = "badge amber";
      } else if (st.status === "completed") {
        badge.textContent = "Completed";
        badge.className = "badge emerald";
      } else if (st.status === "rolled_back") {
        badge.textContent = "Rolled back";
        badge.className = "badge amber";
      } else if (st.status === "stopped") {
        badge.textContent = "Stopped";
        badge.className = "badge slate";
      } else if (st.status === "error") {
        badge.textContent = "Error";
        badge.className = "badge danger";
      } else if (!err) {
        badge.textContent = "Ready";
        badge.className = "badge cobalt";
      } else {
        badge.textContent = "Not set up";
        badge.className = "badge slate";
      }
    }

    const pill = el("xtIndicatorPill");
    const pillLabel = el("xtIndicatorLabel");
    if (pill) {
      pill.classList.toggle("hidden", !isRunning);
      if (pillLabel && isRunning) {
        pillLabel.textContent = "Experimental R" + (st.current_round || 0) + "/" + (st.total_rounds || 3);
      }
    }
  }

  function getPerPage() {
    if (window.innerWidth <= 1080) return 9999;
    return window.innerHeight <= 760 ? 6 : 8;
  }

  function renderCandidates() {
    const grid = el("xtCandidateGrid");
    const pager = el("xtCandidatePager");
    const prevBtn = el("xtCandPrevBtn");
    const nextBtn = el("xtCandNextBtn");
    const pageLabel = el("xtCandPageLabel");
    if (!grid) return;

    const allCands = (xtState.status && xtState.status.candidates) || [];
    const filtered = allCands.filter(function (c) {
      if (xtState.filter === "accepted") return Boolean(c.accepted);
      if (xtState.filter === "rejected") return !c.accepted;
      return true;
    });

    const perPage = getPerPage();
    grid.classList.toggle("per-page-6", perPage === 6);

    if (!filtered.length) {
      grid.classList.add("is-empty");
      grid.innerHTML =
        '<div class="empty-state xt-empty-state">Your rounds will show up here. Choose photos and a model, then press Start.</div>';
      if (pager) pager.classList.add("hidden");
      return;
    }

    grid.classList.remove("is-empty");
    const totalPages = Math.max(1, Math.ceil(filtered.length / perPage));
    const isRunning =
      xtState.status &&
      (xtState.status.status === "running" || xtState.status.status === "stopping");
    if (isRunning && !xtState.userPagedBack) {
      xtState.page = totalPages;
    }
    xtState.page = Math.max(1, Math.min(totalPages, xtState.page));

    const startIdx = (xtState.page - 1) * perPage;
    const slice = filtered.slice(startIdx, startIdx + perPage);

    grid.innerHTML = slice
      .map(function (c) {
        const cls = c.accepted ? "xt-cand is-accepted" : "xt-cand is-rejected";
        const label = esc(c.reason_label || (c.accepted ? "Accepted" : "Rejected"));
        return (
          '<div class="' + cls + '" title="' + label + '">' +
          '<div class="xt-cand-img-wrap"><img src="' + esc(c.url) + '" alt="' + esc(c.file || "Candidate") + '" loading="lazy" /></div>' +
          '<div class="xt-cand-reason">' + label + "</div>" +
          "</div>"
        );
      })
      .join("");

    if (pager) {
      const showPager = totalPages > 1 && window.innerWidth > 1080;
      pager.classList.toggle("hidden", !showPager);
      if (pageLabel) pageLabel.textContent = "Page " + xtState.page + " of " + totalPages;
      if (prevBtn) prevBtn.disabled = xtState.page <= 1;
      if (nextBtn) nextBtn.disabled = xtState.page >= totalPages;
    }
  }

  function renderSparkline(svgId, valueId, values, color) {
    const svg = el(svgId);
    const valEl = el(valueId);
    if (!svg) return;
    if (!values || !values.length) {
      svg.innerHTML = "";
      if (valEl) valEl.textContent = "—";
      return;
    }
    const last = Number(values[values.length - 1]);
    if (valEl) valEl.textContent = Number.isFinite(last) ? last.toFixed(2) : "—";
    if (values.length === 1) {
      svg.innerHTML = '<circle cx="100" cy="20" r="3" fill="' + color + '" />';
      return;
    }
    const min = Math.min.apply(null, values);
    const max = Math.max.apply(null, values);
    const span = max - min || 0.1;
    const pts = values
      .map(function (v, i) {
        const x = (i / (values.length - 1)) * 192 + 4;
        const y = 36 - ((v - min) / span) * 30;
        return x.toFixed(1) + "," + y.toFixed(1);
      })
      .join(" ");
    svg.innerHTML = '<polyline fill="none" stroke="' + color + '" stroke-width="2" points="' + pts + '" />';
  }

  function renderSnapshots() {
    const list = el("xtSnapshotList");
    if (!list) return;
    const st = xtState.status || {};
    const snaps = st.snapshots || [];
    const isRunning = st.status === "running" || st.status === "stopping";
    if (!snaps.length) {
      list.innerHTML = '<div class="muted small">No saved rounds yet.</div>';
      return;
    }
    list.innerHTML = snaps
      .map(function (s) {
        const rowCls = [
          "xt-snapshot-row",
          s.is_current ? "is-current" : "",
          s.inactive ? "is-inactive" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const idStr = Number(s.identity_mean || 0).toFixed(2);
        const divStr = Number(s.diversity || 0).toFixed(2);
        const badges = [];
        if (s.is_current) badges.push('<span class="badge cobalt">Current</span>');
        if (s.is_best) badges.push('<span class="epoch-best-badge">★ Best match</span>');
        if (s.rolled_back) badges.push('<span class="badge amber">Rolled back</span>');
        const dis = isRunning ? "disabled" : "";
        return (
          '<div class="' + rowCls + '">' +
          '<div class="xt-snapshot-meta">' +
          "<span>Round " + s.round + " · Likeness " + idStr + " · Variety " + divStr + " · " +
          (s.kept || 0) + " kept / " + (s.rejected || 0) + " rejected" +
          (s.real_only ? " · real photos only" : "") +
          (s.gate_summary ? " · " + esc(s.gate_summary) : "") + "</span>" +
          badges.join(" ") +
          "</div>" +
          '<div class="xt-snapshot-actions">' +
          '<button type="button" class="btn ghost sm xt-rb-btn" data-round="' + s.round + '" ' + dis + ">Roll back</button>" +
          '<button type="button" class="btn primary sm xt-use-btn" data-round="' + s.round + '" ' + dis + ">Use this round</button>" +
          "</div></div>"
        );
      })
      .join("");
  }

  function renderStatus(st) {
    xtState.status = st;
    const roundLabel = el("xtRoundLabel");
    const phaseBadge = el("xtPhaseBadge");
    const progWrap = el("xtRunProgressWrap");
    const progText = el("xtRunProgressText");
    const progBar = el("xtRunProgressBar");
    const etaText = el("xtEtaText");
    const banner = el("xtRunBanner");

    const isRunning = st.status === "running" || st.status === "stopping";
    if (roundLabel) {
      roundLabel.textContent = "Round " + (st.current_round || 0) + " of " + (st.total_rounds || 3);
    }
    if (phaseBadge) {
      if (isRunning && st.phase_label) {
        phaseBadge.textContent = st.phase_label;
        phaseBadge.className = "badge cobalt";
      } else {
        phaseBadge.classList.add("hidden");
      }
    }
    if (progWrap) {
      progWrap.classList.toggle("hidden", !isRunning);
      if (progText) progText.textContent = st.progress_text || "";
      if (progBar) progBar.style.width = Math.round((st.progress || 0) * 100) + "%";
      if (etaText) etaText.textContent = st.eta_sec ? "~" + Math.ceil(st.eta_sec / 60) + "m left" : "";
    }
    if (banner) {
      if (st.banner) {
        banner.textContent = st.banner;
        const cls =
          st.status === "error"
            ? "alert danger"
            : st.status === "completed"
              ? "alert emerald"
              : "alert amber";
        banner.className = cls;
      } else {
        banner.className = "alert hidden";
      }
    }

    renderCandidates();
    const trends = st.trends || { identity: [], diversity: [] };
    renderSparkline("xtIdentitySpark", "xtIdentityValue", trends.identity || [], "#2563eb");
    renderSparkline("xtDiversitySpark", "xtDiversityValue", trends.diversity || [], "#10b981");
    renderSnapshots();
    updateValidationAndControls();

    if (isRunning) {
      schedulePoll();
    } else if (xtState.pollTimer) {
      clearTimeout(xtState.pollTimer);
      xtState.pollTimer = null;
    }
  }

  function schedulePoll() {
    if (xtState.pollTimer) clearTimeout(xtState.pollTimer);
    xtState.pollTimer = setTimeout(async function () {
      try {
        const res = await fetch("/api/experimental/status");
        if (res.ok) {
          renderStatus(await res.json());
        }
      } catch (_e) {}
    }, 2000);
  }

  function populateOptions(opts) {
    xtState.options = opts;

    const dsSel = el("xtDatasetSelect");
    if (dsSel) {
      const prev = dsSel.value;
      const projects = (opts.datasets && opts.datasets.projects) || [];
      const snaps = (opts.datasets && opts.datasets.snapshots) || [];
      let html = '<option value="">Choose a dataset…</option>';
      if (projects.length) {
        html +=
          '<optgroup label="Trainer projects">' +
          projects
            .map(function (p) {
              return '<option value="project:' + esc(p.id) + '">' + esc(p.name) + " (" + p.image_count + " photos)</option>";
            })
            .join("") +
          "</optgroup>";
      }
      if (snaps.length) {
        html +=
          '<optgroup label="Saved dataset snapshots">' +
          snaps
            .map(function (s) {
              return '<option value="snapshot:' + esc(s.id) + '">' + esc(s.name) + " (" + s.image_count + " photos)</option>";
            })
            .join("") +
          "</optgroup>";
      }
      dsSel.innerHTML = html;
      if (prev) dsSel.value = prev;
    }

    const ckptSel = el("xtCheckpointSelect");
    if (ckptSel) {
      const prev = ckptSel.value;
      const ckpts = opts.checkpoints || [];
      ckptSel.innerHTML =
        '<option value="">Choose a base checkpoint…</option>' +
        ckpts
          .map(function (c) {
            return '<option value="' + esc(c.name) + '">' + esc(c.name) + "</option>";
          })
          .join("");
      if (prev) ckptSel.value = prev;
      else if (ckpts.length === 1) ckptSel.value = ckpts[0].name;
    }

    const loraSel = el("xtLoraSelect");
    const loras = opts.loras || [];
    if (loraSel) {
      const prev = loraSel.value;
      loraSel.innerHTML =
        '<option value="">Choose a LoRA…</option>' +
        loras
          .map(function (l) {
            const label = l.name || l.filename || l.path;
            const suffix = l.filename && label.indexOf(l.filename) === -1 ? " (" + l.filename + ")" : "";
            return '<option value="' + esc(l.path) + '">' + esc(label + suffix) + "</option>";
          })
          .join("");
      if (prev) {
        loraSel.value = prev;
      } else if (loras.length > 0) {
        loraSel.value = loras[0].path;
      }
    }
    if (!xtState.userPickedStartMode) {
      if (loras.length === 0 && xtState.startMode !== "scratch") {
        xtState.userPickedStartMode = true;
        xtState.startMode = "scratch";
        updateStartModeUi();
      } else if (loras.length > 0 && xtState.startMode !== "continue") {
        xtState.userPickedStartMode = true;
        xtState.startMode = "continue";
        updateStartModeUi();
      }
    }

    const defs = opts.defaults || {};
    const vramNote = el("xtVramNote");
    if (vramNote && defs.vram_note) {
      vramNote.textContent = defs.vram_note;
    }
    if (!xtState.userEditedAdvanced) {
      if (el("xtRounds") && defs.rounds) el("xtRounds").value = String(defs.rounds);
      if (el("xtCandidates") && defs.candidates_per_round) {
        el("xtCandidates").value = String(defs.candidates_per_round);
      }
      if (el("xtResolution") && defs.resolution) el("xtResolution").value = String(defs.resolution);
      if (el("xtSyntheticCap") && defs.synthetic_cap_pct) {
        el("xtSyntheticCap").value = String(defs.synthetic_cap_pct);
      }
    }

    const r = opts.ratings || { total: 0, liked: 0, disliked: 0 };
    const rCount = el("xtRatingsCount");
    if (rCount) {
      rCount.textContent =
        (r.total || 0) + " ratings in Generate (" + (r.liked || 0) + " 👍 · " + (r.disliked || 0) + " 👎)";
    }

    updateDatasetPreview();
    updateFamilyAndLoraWarning();
    updateSettingsSummary();
    updateValidationAndControls();
  }

  async function refreshExperimentalData() {
    const showLoadErr = function (reason) {
      const msg = "Couldn't load Experimental Training options: " + reason;
      xtState.loadError = msg;
      const banner = el("xtRunBanner");
      if (banner) {
        banner.textContent = msg;
        banner.className = "alert danger";
      }
      updateValidationAndControls();
    };
    try {
      const results = await Promise.all([
        fetch("/api/experimental/options"),
        fetch("/api/experimental/status"),
      ]);
      if (!results[0].ok) {
        let detail = "HTTP " + results[0].status;
        try {
          const body = await results[0].json();
          if (body && body.detail) detail = String(body.detail);
        } catch (_ignored) {}
        showLoadErr(detail);
        return;
      }
      if (!results[1].ok) {
        let detail = "HTTP " + results[1].status;
        try {
          const body = await results[1].json();
          if (body && body.detail) detail = String(body.detail);
        } catch (_ignored) {}
        showLoadErr(detail);
        return;
      }
      const optsData = await results[0].json();
      const statusData = await results[1].json();
      xtState.loadError = "";
      populateOptions(optsData);
      renderStatus(statusData);
    } catch (err) {
      showLoadErr(err && err.message ? err.message : String(err));
    }
  }

  async function startRun() {
    const ds = getSelectedDatasetObj();
    const ckpt = getSelectedCheckpointObj();
    const lora = getSelectedLoraObj();
    const payload = {
      dataset_kind: ds ? ds.kind : "project",
      dataset_id: ds ? ds.id : "",
      checkpoint: ckpt ? ckpt.name : "",
      start_mode: xtState.startMode,
      starting_lora: xtState.startMode === "continue" && lora ? lora.path : "",
      new_lora_name: (el("xtNewLoraName") && el("xtNewLoraName").value) || "subject_experimental",
      rounds: Number((el("xtRounds") && el("xtRounds").value) || 3),
      candidates_per_round: Number((el("xtCandidates") && el("xtCandidates").value) || 24),
      resolution: (el("xtResolution") && el("xtResolution").value) || "832x1152",
      synthetic_cap_pct: clampSyntheticInput(),
      pref_source: xtState.prefSource,
      pref_strength: xtState.prefStrength,
    };
    xtState.userPagedBack = false;
    try {
      const res = await fetch("/api/experimental/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg = data.detail || "Could not start Experimental Training.";
        const banner = el("xtRunBanner");
        if (banner) {
          banner.textContent = msg;
          banner.className = "alert danger";
        }
        showToastMsg(msg);
        return;
      }
      renderStatus(data);
    } catch (err) {
      showToastMsg("Failed to start Experimental Training: " + err);
    }
  }

  async function stopRun() {
    try {
      const res = await fetch("/api/experimental/stop", { method: "POST" });
      if (res.ok) {
        renderStatus(await res.json());
        showToastMsg("Stopping after the current step…");
      }
    } catch (_e) {}
  }

  function openConfirmModal(opts) {
    const modal = el("xtConfirmModal");
    if (!modal) return;
    el("xtConfirmTitle").textContent = opts.title;
    el("xtConfirmBody").textContent = opts.body;
    el("xtConfirmOkBtn").textContent = opts.okLabel || "Confirm";
    const nameWrap = el("xtConfirmNameWrap");
    const nameInput = el("xtConfirmNameInput");
    if (nameWrap && nameInput) {
      nameWrap.classList.toggle("hidden", !opts.showNameInput);
      nameInput.value = opts.defaultName || "";
    }
    xtState.confirmAction = opts.onConfirm;
    modal.classList.remove("hidden");
  }

  function closeConfirmModal() {
    const modal = el("xtConfirmModal");
    if (modal) modal.classList.add("hidden");
    xtState.confirmAction = null;
  }

  function bindEvents() {
    const dsSel = el("xtDatasetSelect");
    if (dsSel) {
      dsSel.addEventListener("change", function () {
        updateDatasetPreview();
        updateValidationAndControls();
      });
    }
    const openTrainerBtn = el("xtOpenTrainerBtn");
    if (openTrainerBtn) {
      openTrainerBtn.addEventListener("click", function () {
        if (typeof window.setWorkspaceMode === "function") {
          window.setWorkspaceMode("trainer");
        } else {
          const btn = document.querySelector('.nav-mode-btn[data-mode="trainer"]');
          if (btn) btn.click();
        }
      });
    }
    const ckptSel = el("xtCheckpointSelect");
    if (ckptSel) {
      ckptSel.addEventListener("change", function () {
        updateFamilyAndLoraWarning();
        updateValidationAndControls();
      });
    }
    const loraSel = el("xtLoraSelect");
    if (loraSel) {
      loraSel.addEventListener("change", function () {
        updateFamilyAndLoraWarning();
        updateValidationAndControls();
      });
    }
    const refBtn = el("xtRefreshModelsBtn");
    if (refBtn) {
      refBtn.addEventListener("click", refreshExperimentalData);
    }

    const contBtn = el("xtModeContinueBtn");
    const scrBtn = el("xtModeScratchBtn");
    if (contBtn) {
      contBtn.addEventListener("click", function () {
        xtState.startMode = "continue";
        updateStartModeUi();
        updateValidationAndControls();
      });
    }
    if (scrBtn) {
      scrBtn.addEventListener("click", function () {
        xtState.startMode = "scratch";
        updateStartModeUi();
        updateValidationAndControls();
      });
    }

    ["xtRounds", "xtCandidates", "xtResolution"].forEach(function (id) {
      const n = el(id);
      if (n) {
        n.addEventListener("input", function () {
          xtState.userEditedAdvanced = true;
          updateSettingsSummary();
        });
        n.addEventListener("change", function () {
          xtState.userEditedAdvanced = true;
          updateSettingsSummary();
        });
      }
    });

    const capSlider = el("xtSyntheticCap");
    if (capSlider) {
      const onCap = function () {
        xtState.userEditedAdvanced = true;
        clampSyntheticInput();
        updateSettingsSummary();
      };
      capSlider.addEventListener("input", onCap);
      capSlider.addEventListener("blur", onCap);
    }

    const prefAuto = el("xtPrefAutoBtn");
    const prefRat = el("xtPrefRatingsBtn");
    if (prefAuto) {
      prefAuto.addEventListener("click", function () {
        xtState.prefSource = "auto";
        prefAuto.classList.add("active");
        if (prefRat) prefRat.classList.remove("active");
        updateSettingsSummary();
        updateValidationAndControls();
      });
    }
    if (prefRat) {
      prefRat.addEventListener("click", function () {
        if (prefRat.disabled) return;
        xtState.prefSource = "ratings";
        prefRat.classList.add("active");
        if (prefAuto) prefAuto.classList.remove("active");
        updateSettingsSummary();
        updateValidationAndControls();
      });
    }

    const strGroup = el("xtPrefStrength");
    if (strGroup) {
      strGroup.addEventListener("click", function (ev) {
        const btn = ev.target.closest("button[data-strength]");
        if (!btn) return;
        xtState.prefStrength = btn.dataset.strength;
        strGroup.querySelectorAll("button").forEach(function (b) {
          b.classList.toggle("active", b === btn);
        });
        updateSettingsSummary();
      });
    }

    const startBtn = el("xtStartBtn");
    if (startBtn) startBtn.addEventListener("click", startRun);
    const retryBtn = el("xtRetryBtn");
    if (retryBtn) retryBtn.addEventListener("click", startRun);
    const stopBtn = el("xtStopBtn");
    if (stopBtn) stopBtn.addEventListener("click", stopRun);
    const reloadBtn = el("xtReloadOptionsBtn");
    if (reloadBtn) reloadBtn.addEventListener("click", refreshExperimentalData);

    const filterGroup = el("xtCandidateFilter");
    if (filterGroup) {
      filterGroup.addEventListener("click", function (ev) {
        const chip = ev.target.closest("button[data-filter]");
        if (!chip) return;
        xtState.filter = chip.dataset.filter;
        xtState.page = 1;
        xtState.userPagedBack = false;
        filterGroup.querySelectorAll("button").forEach(function (b) {
          b.classList.toggle("active", b === chip);
        });
        renderCandidates();
      });
    }

    const prevBtn = el("xtCandPrevBtn");
    const nextBtn = el("xtCandNextBtn");
    if (prevBtn) {
      prevBtn.addEventListener("click", function () {
        if (xtState.page > 1) {
          xtState.page -= 1;
          xtState.userPagedBack = true;
          renderCandidates();
        }
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        xtState.page += 1;
        renderCandidates();
      });
    }

    const snapList = el("xtSnapshotList");
    if (snapList) {
      snapList.addEventListener("click", function (ev) {
        const rbBtn = ev.target.closest(".xt-rb-btn");
        if (rbBtn && !rbBtn.disabled) {
          const r = Number(rbBtn.dataset.round);
          openConfirmModal({
            title: "Roll back to Round " + r + "?",
            body: "Later rounds stay saved, but training will continue from Round " + r + ".",
            okLabel: "Roll back",
            showNameInput: false,
            onConfirm: async function () {
              const res = await fetch("/api/experimental/rollback", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ round: r }),
              });
              const data = await res.json();
              if (res.ok) {
                renderStatus(data);
                showToastMsg("Rolled back to Round " + r + ".");
              } else {
                showToastMsg(data.detail || "Roll back failed.");
              }
            },
          });
          return;
        }
        const useBtn = ev.target.closest(".xt-use-btn");
        if (useBtn && !useBtn.disabled) {
          const r = Number(useBtn.dataset.round);
          const base =
            (xtState.status && xtState.status.config && xtState.status.config.lora_base_name) ||
            "experimental";
          openConfirmModal({
            title: "Use Round " + r + "?",
            body: "Saves Round " + r + " as a new LoRA in your LoRA folder. Your original stays untouched.",
            okLabel: "Save LoRA",
            showNameInput: true,
            defaultName: base + "_r" + r,
            onConfirm: async function (nameVal) {
              const res = await fetch("/api/experimental/use-round", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ round: r, name: nameVal || "" }),
              });
              const data = await res.json();
              if (res.ok) {
                showToastMsg("Saved Round " + r + " as " + data.filename + ".");
              } else {
                showToastMsg(data.detail || "Could not save LoRA.");
              }
            },
          });
        }
      });
    }

    const okBtn = el("xtConfirmOkBtn");
    const cancelBtn = el("xtConfirmCancelBtn");
    if (cancelBtn) cancelBtn.addEventListener("click", closeConfirmModal);
    if (okBtn) {
      okBtn.addEventListener("click", async function () {
        const fn = xtState.confirmAction;
        const nameVal = el("xtConfirmNameInput") ? el("xtConfirmNameInput").value : "";
        closeConfirmModal();
        if (typeof fn === "function") await fn(nameVal);
      });
    }

    const pill = el("xtIndicatorPill");
    if (pill) {
      pill.addEventListener("click", function () {
        const tabBtn = el("xtTabBtn");
        if (tabBtn) tabBtn.click();
      });
    }

    window.addEventListener("resize", function () {
      renderCandidates();
    });
  }

  window.onExperimentalTabOpen = function () {
    refreshExperimentalData();
  };

  window.PlinthExperimental = {
    refresh: refreshExperimentalData,
    renderStatus: renderStatus,
    getState: function () { return xtState; },
  };

  function initExperimental() {
    bindEvents();
    const view = el("view-experimental");
    if (view && view.classList.contains("active")) {
      refreshExperimentalData();
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initExperimental);
  } else {
    initExperimental();
  }
})();

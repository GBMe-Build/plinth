/* ========================================================================
   PLINTH PHASE 2 — NATIVE MODELS TAB (CIVITAI BROWSER + MODEL MANAGER)
   ======================================================================== */

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const modelsState = {
    initialized: false,
    activeSubTab: "browse", // "browse" | "installed"
    civitaiItems: [],
    nextCursor: null,
    nextPage: null,
    currentPage: 1,
    searching: false,
    hasLoadedBrowse: false,
    detailModel: null,
    detailVersion: null,
    installedItems: [],
    installedCounts: {},
    installedCategory: "",
    installedSearch: "",
    editTarget: null,
    deleteTarget: null,
    downloadPollTimer: null,
    lastCompletedIds: new Set(),
    downloadsBaselined: false,
    downloadJobs: [],
    downloadsExpanded: false,
    recommendedUpscalers: [],
    hfItems: [],
    hfNextCursor: null,
    hfSearching: false,
    hasLoadedHfBrowse: false,
    hfTokenConfigured: false,
    hfTokenSource: "none",
    hfDetail: null,
  };

  function toast(msg) {
    if (typeof window.showToast === "function") {
      window.showToast(msg);
    } else {
      console.log("[Plinth Models]", msg);
    }
  }

  async function mApi(url, opts) {
    if (typeof window.api === "function") {
      return window.api(url, opts);
    }
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const fallbackErr = new Error(
        (data && typeof data.detail === "string" && data.detail) || "Request failed (" + res.status + ")"
      );
      fallbackErr.status = res.status;
      if (data && typeof data.error_code === "string") fallbackErr.errorCode = data.error_code;
      throw fallbackErr;
    }
    return data;
  }

  function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n >= 1024 ** 3) return (n / 1024 ** 3).toFixed(2) + " GB";
    if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
    return n + " B";
  }

  function formatNumber(n) {
    const num = Number(n) || 0;
    if (num >= 1_000_000) return (num / 1_000_000).toFixed(1) + "M";
    if (num >= 1_000) return (num / 1_000).toFixed(1) + "k";
    return String(num);
  }

  function formatEta(seconds) {
    if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "";
    const s = Math.round(seconds);
    if (s < 60) return s + "s left";
    const m = Math.floor(s / 60);
    const rem = s % 60;
    if (m < 60) return m + "m " + rem + "s left";
    const h = Math.floor(m / 60);
    return h + "h " + (m % 60) + "m left";
  }

  function thumbProxyUrl(rawUrl) {
    if (!rawUrl) return "";
    return "/api/civitai/thumb?url=" + encodeURIComponent(rawUrl);
  }

  async function copyText(text, label) {
    try {
      await navigator.clipboard.writeText(text);
      toast("Copied " + (label || "text") + " to clipboard.");
    } catch {
      toast("Could not access clipboard.");
    }
  }

  /* ----------------------------------------------------------------------
     SUB-TAB NAVIGATION
     ---------------------------------------------------------------------- */
  function syncUploadAcceptForCategory() {
    const catSel = $("modelUploadCategory");
    const inp = $("modelUploadInput");
    if (!catSel || !inp) return;
    inp.accept = catSel.value === "upscalers" ? ".safetensors,.pth,.pt" : ".safetensors,.pt,.bin";
  }

  window.openModelsCategory = function (category) {
    if (typeof window.setWorkspaceMode === "function") window.setWorkspaceMode("models");
    setModelsSubTab("installed");
    const cat = String(category || "");
    modelsState.installedCategory = cat;
    const pills = $("installedCategoryPills");
    if (pills) {
      pills.querySelectorAll(".chip").forEach((b) => {
        b.classList.toggle("active", (b.dataset.cat || "") === cat);
      });
    }
    const catSel = $("modelUploadCategory");
    if (catSel && cat && Array.from(catSel.options).some((o) => o.value === cat)) {
      catSel.value = cat;
      syncUploadAcceptForCategory();
    }
    loadInstalledModels();
  };

  function setModelsSubTab(tab) {
    modelsState.activeSubTab = tab;
    document.querySelectorAll(".models-subtab-btn").forEach((btn) => {
      const active = btn.dataset.modelsTab === tab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    const browsePanel = $("models-panel-browse");
    const hfPanel = $("models-panel-huggingface");
    const installedPanel = $("models-panel-installed");
    if (browsePanel) browsePanel.classList.toggle("active", tab === "browse");
    if (hfPanel) hfPanel.classList.toggle("active", tab === "huggingface");
    if (installedPanel) installedPanel.classList.toggle("active", tab === "installed");

    if (tab === "installed") {
      loadInstalledModels();
    } else if (tab === "browse" && !modelsState.hasLoadedBrowse) {
      runCivitaiSearch(false);
    } else if (tab === "huggingface") {
      refreshHfTokenStatus();
      if (!modelsState.hasLoadedHfBrowse) {
        runHfSearch(false);
      }
    }
  }

  /* ----------------------------------------------------------------------
     SESSION API KEY POPOVER
     ---------------------------------------------------------------------- */
  function wireApiKeyPopover() {
    const btn = $("modelsApiKeyBtn");
    const pop = $("modelsApiKeyPopover");
    const input = $("modelsApiKeyInput");
    const saveBtn = $("modelsApiKeySaveBtn");
    const clearBtn = $("modelsApiKeyClearBtn");
    const closeBtn = $("modelsApiKeyCloseBtn");
    if (!btn || !pop) return;

    btn.onclick = (e) => {
      e.stopPropagation();
      pop.classList.toggle("hidden");
      if (!pop.classList.contains("hidden") && input) input.focus();
    };
    if (closeBtn) closeBtn.onclick = () => pop.classList.add("hidden");

    document.addEventListener("click", (e) => {
      if (!pop.classList.contains("hidden") && !pop.contains(e.target) && e.target !== btn && !btn.contains(e.target)) {
        pop.classList.add("hidden");
      }
    });

    if (saveBtn) {
      saveBtn.onclick = async () => {
        const key = (input && input.value.trim()) || "";
        if (!key) return toast("Paste your CivitAI API key first.");
        try {
          await mApi("/api/session/civitai-key", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ api_key: key }),
          });
          if (input) input.value = "";
          if (typeof window.updateCivitaiBadge === "function") window.updateCivitaiBadge(true);
          pop.classList.add("hidden");
          toast("CivitAI API key stored in session RAM only.");
        } catch (err) {
          toast("Failed to save API key: " + err.message);
        }
      };
    }

    if (clearBtn) {
      clearBtn.onclick = async () => {
        try {
          await mApi("/api/session/civitai-key", { method: "DELETE" });
          if (input) input.value = "";
          if (typeof window.updateCivitaiBadge === "function") window.updateCivitaiBadge(false);
          pop.classList.add("hidden");
          toast("CivitAI API key cleared from memory.");
        } catch (err) {
          toast("Failed to clear API key: " + err.message);
        }
      };
    }
  }


  /* ----------------------------------------------------------------------
     SESSION HUGGING FACE TOKEN POPOVER
     ---------------------------------------------------------------------- */
  function updateHfTokenBadge(configured, source) {
    modelsState.hfTokenConfigured = Boolean(configured);
    modelsState.hfTokenSource = source || (configured ? "session" : "none");
    const badge = $("hfTokenStatus");
    if (badge) {
      if (modelsState.hfTokenConfigured) {
        badge.textContent = modelsState.hfTokenSource === "env" ? "Env Token" : "Active in RAM";
        badge.className = "badge emerald";
      } else {
        badge.textContent = "Public Mode";
        badge.className = "badge slate";
      }
    }
    // If HF detail modal is open, refresh gated warning / download button state
    if (modelsState.hfDetail && $("hfDetailModal") && !$("hfDetailModal").classList.contains("hidden")) {
      updateHfDetailGatedState(modelsState.hfDetail);
    }
  }

  async function refreshHfTokenStatus() {
    try {
      const data = await mApi("/api/session/hf-token");
      updateHfTokenBadge(Boolean(data.configured), data.source || "none");
    } catch {
      // ignore transient errors
    }
  }

  function wireHfTokenPopover() {
    const btn = $("hfTokenBtn");
    const pop = $("hfTokenPopover");
    const input = $("hfTokenInput");
    const saveBtn = $("hfTokenSaveBtn");
    const clearBtn = $("hfTokenClearBtn");
    const closeBtn = $("hfTokenCloseBtn");
    if (!btn || !pop) return;

    btn.onclick = (e) => {
      e.stopPropagation();
      pop.classList.toggle("hidden");
      if (!pop.classList.contains("hidden") && input) input.focus();
    };
    if (closeBtn) closeBtn.onclick = () => pop.classList.add("hidden");

    document.addEventListener("click", (e) => {
      if (!pop.classList.contains("hidden") && !pop.contains(e.target) && e.target !== btn && !btn.contains(e.target)) {
        pop.classList.add("hidden");
      }
    });

    if (saveBtn) {
      saveBtn.onclick = async () => {
        const tok = (input && input.value.trim()) || "";
        if (!tok) return toast("Paste your Hugging Face token first.");
        try {
          const res = await mApi("/api/session/hf-token", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ token: tok }),
          });
          if (input) input.value = "";
          updateHfTokenBadge(Boolean(res.configured), res.source || "session");
          pop.classList.add("hidden");
          toast("Hugging Face token stored in session RAM only.");
        } catch (err) {
          toast("Failed to save HF token: " + err.message);
        }
      };
    }

    if (clearBtn) {
      clearBtn.onclick = async () => {
        try {
          const res = await mApi("/api/session/hf-token", { method: "DELETE" });
          if (input) input.value = "";
          updateHfTokenBadge(Boolean(res.configured), res.source || "none");
          pop.classList.add("hidden");
          toast("Hugging Face token cleared from session memory.");
        } catch (err) {
          toast("Failed to clear HF token: " + err.message);
        }
      };
    }
  }

  /* ----------------------------------------------------------------------
     HUGGING FACE BROWSE & SEARCH
     ---------------------------------------------------------------------- */
  function showHfBrowseStatus(msg, isError) {
    const banner = $("hfStatusBanner");
    if (!banner) return;
    if (!msg) {
      banner.classList.add("hidden");
      banner.textContent = "";
      banner.classList.remove("error");
      return;
    }
    banner.textContent = msg;
    banner.classList.toggle("error", Boolean(isError));
    banner.classList.remove("hidden");
  }

  async function runHfSearch(append) {
    if (modelsState.hfSearching) return;
    modelsState.hfSearching = true;
    modelsState.hasLoadedHfBrowse = true;

    const grid = $("hfCardGrid");
    const btn = $("hfSearchBtn");
    const loadMoreBtn = $("hfLoadMoreBtn");

    if (!append) {
      modelsState.hfItems = [];
      modelsState.hfNextCursor = null;
      if (grid) {
        grid.innerHTML = '<div class="models-empty-state">Searching Hugging Face Hub…</div>';
      }
    }
    if (btn) btn.disabled = true;
    if (loadMoreBtn) loadMoreBtn.disabled = true;
    showHfBrowseStatus("", false);

    try {
      const q = ($("hfSearchInput") && $("hfSearchInput").value.trim()) || "";
      const type = ($("hfTypeFilter") && $("hfTypeFilter").value) || "";
      const base = ($("hfBaseFilter") && $("hfBaseFilter").value) || "";
      const sort = ($("hfSortFilter") && $("hfSortFilter").value) || "downloads";

      const params = new URLSearchParams();
      if (q) params.set("query", q);
      if (type) params.set("type", type);
      if (base) params.set("base", base);
      if (sort) params.set("sort", sort);
      params.set("limit", "20");
      if (append && modelsState.hfNextCursor) {
        params.set("cursor", modelsState.hfNextCursor);
      }

      const data = await mApi("/api/huggingface/search?" + params.toString());
      if (typeof data.token_configured === "boolean") {
        updateHfTokenBadge(data.token_configured, modelsState.hfTokenSource);
      }

      const newItems = Array.isArray(data.items) ? data.items : [];
      modelsState.hfItems = append ? modelsState.hfItems.concat(newItems) : newItems;
      modelsState.hfNextCursor = data.next_cursor || null;

      renderHfGrid();

      if (data.lookup_match && (data.detail || newItems.length === 1)) {
        openHfDetailModal(data.repo_id || newItems[0].repo_id, data.detail || null);
      } else if (modelsState.hfItems.length === 0) {
        if (grid) {
          grid.innerHTML =
            '<div class="models-empty-state">No compatible models matched your filters. Try clearing a filter, searching another keyword, or pasting a direct repo URL below.</div>';
        }
      }
    } catch (err) {
      showHfBrowseStatus("Hugging Face search failed: " + err.message, true);
      if (!append && grid) {
        grid.innerHTML = '<div class="models-empty-state">Could not load Hugging Face results.</div>';
      }
    } finally {
      modelsState.hfSearching = false;
      if (btn) btn.disabled = false;
      if (loadMoreBtn) loadMoreBtn.disabled = false;
    }
  }

  function renderHfGrid() {
    const grid = $("hfCardGrid");
    const pagRow = $("hfPaginationRow");
    if (!grid) return;
    grid.innerHTML = "";

    modelsState.hfItems.forEach((m) => {
      const card = document.createElement("article");
      card.className = "model-gallery-card clickable";
      card.onclick = () => openHfDetailModal(m.repo_id, null);

      const thumbWrap = document.createElement("div");
      thumbWrap.className = "model-card-thumb-wrap";

      const addPlaceholder = () => {
        const ph = document.createElement("div");
        ph.className = "model-card-thumb-placeholder";
        ph.textContent = m.type || "Model";
        thumbWrap.appendChild(ph);
      };

      if (m.preview_url && !m.gated) {
        const img = document.createElement("img");
        img.loading = "lazy";
        img.referrerPolicy = "no-referrer";
        img.alt = m.title || m.repo_id || "Model preview";
        img.src = m.preview_url;
        img.onerror = () => {
          img.remove();
          addPlaceholder();
        };
        thumbWrap.appendChild(img);
      } else {
        addPlaceholder();
      }

      const overlay = document.createElement("div");
      overlay.className = "model-card-badges-overlay";

      const leftBadges = document.createElement("div");
      const typePill = document.createElement("span");
      typePill.className = "model-card-pill";
      typePill.textContent = m.type || "Model";
      leftBadges.appendChild(typePill);
      overlay.appendChild(leftBadges);

      const rightBadges = document.createElement("div");
      if (m.base_model) {
        const basePill = document.createElement("span");
        basePill.className = "model-card-pill base";
        basePill.textContent = m.base_model;
        rightBadges.appendChild(basePill);
      }
      if (m.gated) {
        const gatedPill = document.createElement("span");
        gatedPill.className = "model-card-pill gated";
        gatedPill.textContent = "🔒 Gated";
        gatedPill.style.marginLeft = "4px";
        rightBadges.appendChild(gatedPill);
      }
      overlay.appendChild(rightBadges);
      thumbWrap.appendChild(overlay);
      card.appendChild(thumbWrap);

      const body = document.createElement("div");
      body.className = "model-card-body";

      const title = document.createElement("div");
      title.className = "model-card-title";
      title.title = m.repo_id || m.title || "";
      title.textContent = m.title || m.repo_id || "Untitled";
      body.appendChild(title);

      const meta = document.createElement("div");
      meta.className = "model-card-meta";
      const authorSpan = document.createElement("span");
      authorSpan.textContent = "by " + (m.author || "Unknown");
      const statsSpan = document.createElement("span");
      statsSpan.textContent = "↓ " + formatNumber(m.downloads || 0) + " · ♥ " + formatNumber(m.likes || 0);
      meta.appendChild(authorSpan);
      meta.appendChild(statsSpan);
      body.appendChild(meta);

      if (Array.isArray(m.tags) && m.tags.length > 0) {
        const tagsRow = document.createElement("div");
        tagsRow.className = "model-card-tags";
        m.tags.slice(0, 3).forEach((t) => {
          const pill = document.createElement("span");
          pill.className = "model-card-tag";
          pill.textContent = t;
          pill.title = t == null ? "" : String(t);
          tagsRow.appendChild(pill);
        });
        body.appendChild(tagsRow);
      }

      card.appendChild(body);
      grid.appendChild(card);
    });

    if (pagRow) {
      pagRow.classList.toggle("hidden", !modelsState.hfNextCursor || modelsState.hfItems.length === 0);
    }
  }

  /* ----------------------------------------------------------------------
     HUGGING FACE DETAIL / FILE-PICKER MODAL
     ---------------------------------------------------------------------- */
  function closeHfDetailModal() {
    const modal = $("hfDetailModal");
    if (modal) modal.classList.add("hidden");
  }

  function updateHfDetailGatedState(detail) {
    const warn = $("hfDetailGatedWarning");
    const dlBtn = $("hfDetailDownloadBtn");
    const blocked = Boolean(detail && detail.gated && !modelsState.hfTokenConfigured);
    if (warn) warn.classList.toggle("hidden", !blocked);
    if (dlBtn) {
      const noFiles = !detail || !Array.isArray(detail.files) || detail.files.length === 0;
      dlBtn.disabled = blocked || noFiles;
    }
  }

  function renderHfDetailModal(detail) {
    modelsState.hfDetail = detail;
    if (typeof detail.token_configured === "boolean") {
      updateHfTokenBadge(detail.token_configured, modelsState.hfTokenSource);
    }

    if ($("hfDetailTitle")) $("hfDetailTitle").textContent = detail.title || detail.repo_id;
    if ($("hfDetailSub")) {
      $("hfDetailSub").textContent =
        detail.repo_id +
        " · by " + (detail.author || "Unknown") +
        " · ↓ " + formatNumber(detail.downloads || 0) +
        " · ♥ " + formatNumber(detail.likes || 0);
    }
    if ($("hfDetailExternalLink")) {
      $("hfDetailExternalLink").href = detail.hf_url || ("https://huggingface.co/" + detail.repo_id);
    }

    const heroWrap = $("hfDetailHeroWrap");
    if (heroWrap) {
      heroWrap.innerHTML = "";
      if (detail.preview_url && !detail.gated) {
        const img = document.createElement("img");
        img.id = "hfDetailHero";
        img.alt = detail.title || "Model preview";
        img.referrerPolicy = "no-referrer";
        img.src = detail.preview_url;
        img.onerror = () => {
          heroWrap.innerHTML = '<div class="model-card-thumb-placeholder">' + (detail.type || "Model") + "</div>";
        };
        heroWrap.appendChild(img);
      } else {
        const ph = document.createElement("div");
        ph.className = "model-card-thumb-placeholder";
        ph.textContent = detail.type || "Model";
        heroWrap.appendChild(ph);
      }
    }

    const badges = $("hfDetailBadges");
    if (badges) {
      badges.innerHTML = "";
      const addBadge = (text, cls) => {
        const sp = document.createElement("span");
        sp.className = "badge " + cls;
        sp.textContent = text;
        badges.appendChild(sp);
      };
      if (detail.type) addBadge(detail.type, "primary");
      if (detail.base_model) addBadge(detail.base_model, "cobalt");
      if (detail.gated) addBadge("🔒 Gated", "amber");
    }

    // Revision select
    const revSel = $("hfDetailRevisionSelect");
    if (revSel) {
      revSel.innerHTML = "";
      const revs = Array.isArray(detail.revisions) && detail.revisions.length ? detail.revisions : ["main"];
      revs.forEach((r) => {
        const opt = document.createElement("option");
        opt.value = r;
        opt.textContent = r;
        revSel.appendChild(opt);
      });
      revSel.value = detail.revision || "main";
      revSel.onchange = () => openHfDetailModal(detail.repo_id, null, revSel.value);
    }

    // File select
    const fileSel = $("hfDetailFileSelect");
    const fileMeta = $("hfDetailFileMeta");
    const filenameInput = $("hfDetailFilename");
    const files = Array.isArray(detail.files) ? detail.files : [];

    const syncSelectedFileMeta = () => {
      const idx = fileSel ? Number(fileSel.value) || 0 : 0;
      const f = files[idx];
      if (!f) {
        if (fileMeta) fileMeta.textContent = "No compatible downloadable weight files found in this repo.";
        if (filenameInput) filenameInput.value = "";
        return;
      }
      if (fileMeta) {
        fileMeta.textContent =
          f.path + (f.size_bytes > 0 ? " · " + formatBytes(f.size_bytes) : "") + (f.recommended ? " · Recommended" : "");
      }
      if (filenameInput) filenameInput.value = f.filename || "";
    };

    if (fileSel) {
      fileSel.innerHTML = "";
      if (!files.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No compatible weight files (.safetensors / .pth)";
        fileSel.appendChild(opt);
      } else {
        files.forEach((f, idx) => {
          const opt = document.createElement("option");
          opt.value = String(idx);
          const sz = f.size_bytes > 0 ? " (" + formatBytes(f.size_bytes) + ")" : "";
          opt.textContent = (f.recommended ? "★ " : "") + f.path + sz;
          fileSel.appendChild(opt);
        });
        fileSel.value = "0";
      }
      fileSel.onchange = syncSelectedFileMeta;
    }
    syncSelectedFileMeta();

    // Destination category select
    const destSel = $("hfDetailDestSelect");
    if (destSel && detail.inferred_category) {
      if (Array.from(destSel.options).some((o) => o.value === detail.inferred_category)) {
        destSel.value = detail.inferred_category;
      }
    }

    // Trigger words
    const trigWrap = $("hfDetailTriggersWrap");
    const trigList = $("hfDetailTriggersList");
    const trigCopyBtn = $("hfDetailCopyTriggersBtn");
    const triggers = Array.isArray(detail.trigger_words) ? detail.trigger_words : [];
    if (trigWrap && trigList) {
      if (triggers.length > 0) {
        trigWrap.classList.remove("hidden");
        trigList.innerHTML = "";
        triggers.forEach((tw) => {
          const pill = document.createElement("button");
          pill.type = "button";
          pill.className = "trigger-pill";
          pill.textContent = tw;
          pill.title = "Click to copy";
          pill.onclick = () => copyText(tw, "trigger word");
          trigList.appendChild(pill);
        });
        if (trigCopyBtn) {
          trigCopyBtn.onclick = () => copyText(triggers.join(", "), "all trigger words");
        }
      } else {
        trigWrap.classList.add("hidden");
        trigList.innerHTML = "";
      }
    }

    updateHfDetailGatedState(detail);
  }

  async function openHfDetailModal(repoId, preloadedDetail, revision) {
    const modal = $("hfDetailModal");
    if (!modal) return;
    modal.classList.remove("hidden");

    if (preloadedDetail) {
      renderHfDetailModal(preloadedDetail);
      return;
    }

    if ($("hfDetailTitle")) $("hfDetailTitle").textContent = repoId || "Loading…";
    if ($("hfDetailSub")) $("hfDetailSub").textContent = "Fetching repository files and sizes…";
    if ($("hfDetailDownloadBtn")) $("hfDetailDownloadBtn").disabled = true;
    if ($("hfDetailFileSelect")) $("hfDetailFileSelect").innerHTML = "<option>Loading files…</option>";

    try {
      const rev = revision || "main";
      const encodedRepo = repoId.split("/").map(encodeURIComponent).join("/");
      const detail = await mApi("/api/huggingface/models/" + encodedRepo + "?revision=" + encodeURIComponent(rev));
      renderHfDetailModal(detail);
    } catch (err) {
      if ($("hfDetailSub")) $("hfDetailSub").textContent = "Failed to load model details: " + err.message;
      toast("Failed to load Hugging Face model: " + err.message);
    }
  }

  async function startHfDetailDownload() {
    const detail = modelsState.hfDetail;
    if (!detail) return;
    const files = Array.isArray(detail.files) ? detail.files : [];
    const fileSel = $("hfDetailFileSelect");
    const idx = fileSel ? Number(fileSel.value) || 0 : 0;
    const f = files[idx];
    if (!f) return toast("Select a file to download first.");

    const category = ($("hfDetailDestSelect") && $("hfDetailDestSelect").value) || detail.inferred_category || "checkpoints";
    const revision = ($("hfDetailRevisionSelect") && $("hfDetailRevisionSelect").value) || detail.revision || "main";
    const saveFilename = ($("hfDetailFilename") && $("hfDetailFilename").value.trim()) || f.filename;
    const dlBtn = $("hfDetailDownloadBtn");

    if (dlBtn) {
      dlBtn.disabled = true;
      dlBtn.textContent = "Starting…";
    }
    try {
      const job = await mApi("/api/models/huggingface/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          repo_id: detail.repo_id,
          filename: f.path,
          revision,
          category,
          save_filename: saveFilename || null,
          model_name: detail.title || detail.repo_id,
          expected_size_bytes: Number(f.size_bytes) || 0,
        }),
      });
      toast("Started downloading " + (job.filename || saveFilename) + " → " + category);
      closeHfDetailModal();
      await pollDownloads();
      startDownloadWatch();
    } catch (err) {
      toast("Hugging Face download failed: " + err.message);
    } finally {
      if (dlBtn) {
        dlBtn.disabled = false;
        dlBtn.textContent = "Download Model";
      }
    }
  }

  /* ----------------------------------------------------------------------
     CIVITAI BROWSE & SEARCH
     ---------------------------------------------------------------------- */
  function isCivitaiLegalBlockError(err) {
    if (!err) return false;
    if (Number(err.status) === 451) return true;
    if (err.errorCode === "civitai_unavailable_legal") return true;
    return /HTTP 451|unavailable for legal/i.test(String(err.message || ""));
  }

  function showCivitaiLegalNotice(show) {
    const notice = $("civitaiLegalNotice");
    if (notice) notice.classList.toggle("hidden", !show);
  }

  function showBrowseStatus(msg, isError) {
    const banner = $("civitaiStatusBanner");
    if (!banner) return;
    if (msg) showCivitaiLegalNotice(false);
    if (!msg) {
      banner.classList.add("hidden");
      banner.textContent = "";
      banner.classList.remove("error");
      return;
    }
    banner.textContent = msg;
    banner.classList.toggle("error", Boolean(isError));
    banner.classList.remove("hidden");
  }

  async function runCivitaiSearch(append) {
    if (modelsState.searching) return;
    modelsState.searching = true;
    modelsState.hasLoadedBrowse = true;

    const query = ($("civitaiSearchInput") && $("civitaiSearchInput").value.trim()) || "";
    const typeVal = ($("civitaiTypeFilter") && $("civitaiTypeFilter").value) || "";
    const baseVal = ($("civitaiBaseFilter") && $("civitaiBaseFilter").value) || "";
    const sortVal = ($("civitaiSortFilter") && $("civitaiSortFilter").value) || "Most Downloaded";
    const nsfw = Boolean($("civitaiNsfwToggle") && $("civitaiNsfwToggle").checked);

    const params = new URLSearchParams();
    if (query) params.set("query", query);
    if (typeVal) params.set("types", typeVal);
    if (baseVal) params.set("base_models", baseVal);
    params.set("sort", sortVal);
    params.set("nsfw", nsfw ? "true" : "false");
    params.set("limit", "20");
    if (append && modelsState.nextCursor) {
      params.set("cursor", modelsState.nextCursor);
    } else if (append && !query && modelsState.currentPage >= 1) {
      params.set("page", String(modelsState.currentPage + 1));
    }

    const searchBtn = $("civitaiSearchBtn");
    if (searchBtn) searchBtn.disabled = true;
    if (!append) {
      showCivitaiLegalNotice(false);
      showBrowseStatus("Searching CivitAI…", false);
    }

    try {
      const data = await mApi("/api/civitai/search?" + params.toString());
      showCivitaiLegalNotice(false);
      const items = Array.isArray(data.items) ? data.items : [];
      if (append) {
        modelsState.civitaiItems = modelsState.civitaiItems.concat(items);
        modelsState.currentPage += 1;
      } else {
        modelsState.civitaiItems = items;
        modelsState.currentPage = 1;
      }
      const meta = data.metadata || {};
      modelsState.nextCursor = meta.next_cursor || null;
      modelsState.nextPage = meta.next_page || null;

      if (modelsState.civitaiItems.length === 0) {
        showBrowseStatus("No CivitAI models matched your search filters.", false);
      } else {
        showBrowseStatus("", false);
      }
      renderCivitaiGrid();

      // If user pasted a direct URL/ID, open its detail modal automatically
      if (data.lookup_match && items.length === 1) {
        openCivitaiDetailModal(items[0]);
      }
    } catch (err) {
      if (isCivitaiLegalBlockError(err)) {
        showBrowseStatus("", false);
        showCivitaiLegalNotice(true);
        modelsState.civitaiItems = [];
        modelsState.nextCursor = null;
        modelsState.nextPage = null;
        renderCivitaiGrid();
      } else {
        showCivitaiLegalNotice(false);
        showBrowseStatus(err.message || "Could not load CivitAI models.", true);
        if (!append) {
          modelsState.civitaiItems = [];
          renderCivitaiGrid();
        }
      }
    } finally {
      modelsState.searching = false;
      if (searchBtn) searchBtn.disabled = false;
    }
  }

  function renderCivitaiGrid() {
    const grid = $("civitaiCardGrid");
    const pagRow = $("civitaiPaginationRow");
    if (!grid) return;
    grid.innerHTML = "";

    const nsfwEnabled = Boolean($("civitaiNsfwToggle") && $("civitaiNsfwToggle").checked);

    modelsState.civitaiItems.forEach((m) => {
      const card = document.createElement("article");
      card.className = "model-gallery-card clickable";
      card.onclick = () => openCivitaiDetailModal(m);

      const thumbWrap = document.createElement("div");
      thumbWrap.className = "model-card-thumb-wrap";
      if (m.preview_nsfw || (nsfwEnabled && m.nsfw)) {
        thumbWrap.classList.add("nsfw-blur");
      }

      if (m.preview_url) {
        const img = document.createElement("img");
        img.loading = "lazy";
        img.alt = m.name || "Model preview";
        img.src = thumbProxyUrl(m.preview_url);
        img.onerror = () => {
          img.remove();
          const ph = document.createElement("div");
          ph.className = "model-card-thumb-placeholder";
          ph.textContent = m.type || "Model";
          thumbWrap.appendChild(ph);
        };
        thumbWrap.appendChild(img);
      } else {
        const ph = document.createElement("div");
        ph.className = "model-card-thumb-placeholder";
        ph.textContent = m.type || "Model";
        thumbWrap.appendChild(ph);
      }

      const overlay = document.createElement("div");
      overlay.className = "model-card-badges-overlay";
      const leftBadges = document.createElement("div");
      const typePill = document.createElement("span");
      typePill.className = "model-card-pill";
      typePill.textContent = m.type || "Model";
      leftBadges.appendChild(typePill);
      overlay.appendChild(leftBadges);

      const rightBadges = document.createElement("div");
      if (m.base_model) {
        const basePill = document.createElement("span");
        basePill.className = "model-card-pill base";
        basePill.textContent = m.base_model;
        rightBadges.appendChild(basePill);
      }
      if (m.nsfw) {
        const nsfwPill = document.createElement("span");
        nsfwPill.className = "model-card-pill nsfw";
        nsfwPill.textContent = "NSFW";
        nsfwPill.style.marginLeft = "4px";
        rightBadges.appendChild(nsfwPill);
      }
      overlay.appendChild(rightBadges);
      thumbWrap.appendChild(overlay);
      card.appendChild(thumbWrap);

      const body = document.createElement("div");
      body.className = "model-card-body";

      const title = document.createElement("div");
      title.className = "model-card-title";
      title.textContent = m.name || "Untitled";
      body.appendChild(title);

      const meta = document.createElement("div");
      meta.className = "model-card-meta";
      const creatorSpan = document.createElement("span");
      creatorSpan.textContent = "by " + (m.creator || "Unknown");
      const statsSpan = document.createElement("span");
      const dlCount = (m.stats && m.stats.downloads) || 0;
      statsSpan.textContent = "↓ " + formatNumber(dlCount);
      meta.appendChild(creatorSpan);
      meta.appendChild(statsSpan);
      body.appendChild(meta);

      card.appendChild(body);
      grid.appendChild(card);
    });

    if (pagRow) {
      const hasMore = Boolean(modelsState.nextCursor || modelsState.nextPage);
      pagRow.classList.toggle("hidden", !hasMore || modelsState.civitaiItems.length === 0);
    }
  }

  /* ----------------------------------------------------------------------
     CIVITAI DETAIL MODAL
     ---------------------------------------------------------------------- */
  function openCivitaiDetailModal(model) {
    modelsState.detailModel = model;
    const modal = $("civitaiDetailModal");
    if (!modal) return;

    $("civitaiDetailTitle").textContent = model.name || "Model Details";
    $("civitaiDetailSub").textContent =
      "by " + (model.creator || "Unknown") + " · " + (model.type || "Model") +
      " · ↓ " + formatNumber((model.stats && model.stats.downloads) || 0);

    const extLink = $("civitaiDetailExternalLink");
    if (extLink) {
      extLink.href = model.url || "https://civitai.com";
    }

    const verSel = $("civitaiDetailVersionSelect");
    verSel.innerHTML = "";
    const versions = Array.isArray(model.versions) ? model.versions : [];
    versions.forEach((v, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = (v.name || "Version " + v.id) + (v.base_model ? " (" + v.base_model + ")" : "");
      verSel.appendChild(opt);
    });

    let startIdx = 0;
    if (model.selected_version_id) {
      const found = versions.findIndex((v) => String(v.id) === String(model.selected_version_id));
      if (found >= 0) startIdx = found;
    }
    verSel.value = String(startIdx);
    verSel.onchange = () => renderDetailVersion(Number(verSel.value));

    renderDetailVersion(startIdx);
    modal.classList.remove("hidden");
  }

  function closeCivitaiDetailModal() {
    const modal = $("civitaiDetailModal");
    if (modal) modal.classList.add("hidden");
  }

  function renderDetailVersion(versionIdx) {
    const model = modelsState.detailModel;
    if (!model) return;
    const versions = Array.isArray(model.versions) ? model.versions : [];
    const ver = versions[versionIdx] || versions[0] || null;
    modelsState.detailVersion = ver;

    // Badges
    const badgesEl = $("civitaiDetailBadges");
    badgesEl.innerHTML = "";
    const addBadge = (text, cls) => {
      if (!text) return;
      const b = document.createElement("span");
      b.className = "badge " + (cls || "slate");
      b.textContent = text;
      badgesEl.appendChild(b);
    };
    addBadge(model.type, "primary");
    if (ver && ver.base_model) addBadge(ver.base_model, "emerald");
    if (model.nsfw) addBadge("NSFW", "amber");

    // Images
    const heroImg = $("civitaiDetailHero");
    const thumbsEl = $("civitaiDetailThumbs");
    thumbsEl.innerHTML = "";
    const images = (ver && Array.isArray(ver.images) && ver.images.length)
      ? ver.images
      : (model.preview_url ? [{ url: model.preview_url }] : []);

    if (images.length > 0) {
      heroImg.src = thumbProxyUrl(images[0].url);
      heroImg.style.display = "block";
      images.forEach((im, i) => {
        const t = document.createElement("img");
        t.src = thumbProxyUrl(im.url);
        t.alt = "Preview " + (i + 1);
        if (i === 0) t.classList.add("active");
        t.onclick = () => {
          heroImg.src = thumbProxyUrl(im.url);
          thumbsEl.querySelectorAll("img").forEach((el) => el.classList.remove("active"));
          t.classList.add("active");
        };
        thumbsEl.appendChild(t);
      });
    } else {
      heroImg.style.display = "none";
    }

    // Files
    const fileSel = $("civitaiDetailFileSelect");
    fileSel.innerHTML = "";
    const files = (ver && Array.isArray(ver.files)) ? ver.files : [];
    files.forEach((f, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      const parts = [f.name || ("File " + f.id)];
      if (f.size_bytes) parts.push("(" + formatBytes(f.size_bytes) + ")");
      if (f.fp) parts.push("[" + f.fp + "]");
      opt.textContent = parts.join(" ");
      fileSel.appendChild(opt);
    });

    const updateFileFields = () => {
      const f = files[Number(fileSel.value)] || files[0] || null;
      const metaEl = $("civitaiDetailFileMeta");
      const fnInput = $("civitaiDetailFilename");
      if (f) {
        const bits = [];
        if (f.size_bytes) bits.push("Size: " + formatBytes(f.size_bytes));
        if (f.format) bits.push("Format: " + f.format);
        if (f.fp) bits.push("Precision: " + f.fp);
        if (f.sha256) bits.push("SHA256: " + f.sha256.slice(0, 12) + "…");
        metaEl.textContent = bits.join(" · ");
        if (fnInput) fnInput.value = f.name || "";
      } else {
        metaEl.textContent = "No files listed for this version.";
        if (fnInput) fnInput.value = "";
      }
    };
    fileSel.onchange = updateFileFields;
    updateFileFields();

    // Destination folder
    const destSel = $("civitaiDetailDestSelect");
    if (destSel) {
      destSel.value = (ver && ver.default_folder) || model.default_folder || "checkpoints";
    }

    // Trigger words
    const triggers = (ver && Array.isArray(ver.trained_words)) ? ver.trained_words : [];
    const trigWrap = $("civitaiDetailTriggersWrap");
    const trigList = $("civitaiDetailTriggersList");
    trigList.innerHTML = "";
    if (triggers.length > 0) {
      trigWrap.classList.remove("hidden");
      triggers.forEach((w) => {
        const pill = document.createElement("span");
        pill.className = "trigger-pill";
        pill.textContent = w;
        trigList.appendChild(pill);
      });
      $("civitaiDetailCopyTriggersBtn").onclick = () => copyText(triggers.join(", "), "trigger words");
    } else {
      trigWrap.classList.add("hidden");
    }

    // Notes
    const notesText = (ver && ver.description) || model.description || "";
    const notesWrap = $("civitaiDetailNotesWrap");
    if (notesText) {
      notesWrap.classList.remove("hidden");
      $("civitaiDetailNotes").textContent = notesText;
    } else {
      notesWrap.classList.add("hidden");
    }
  }

  async function startSelectedDownload() {
    const model = modelsState.detailModel;
    const ver = modelsState.detailVersion;
    if (!model || !ver) return toast("Select a model version first.");

    const files = Array.isArray(ver.files) ? ver.files : [];
    const fileIdx = Number($("civitaiDetailFileSelect").value) || 0;
    const file = files[fileIdx] || files[0] || null;
    const destFolder = $("civitaiDetailDestSelect").value || "checkpoints";
    const filename = ($("civitaiDetailFilename").value || "").trim() || (file && file.name) || "";
    const recWeightRaw = ($("civitaiDetailRecWeight").value || "").trim();
    const recWeight = recWeightRaw !== "" && Number.isFinite(Number(recWeightRaw)) ? Number(recWeightRaw) : null;
    const previewUrl = (ver.images && ver.images[0] && ver.images[0].url) || model.preview_url || "";

    const btn = $("civitaiDetailDownloadBtn");
    if (btn) btn.disabled = true;

    try {
      await mApi("/api/models/downloads", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version_id: ver.id ? String(ver.id) : null,
          file_id: file && file.id ? String(file.id) : null,
          download_url: (file && file.download_url) || ver.download_url || "",
          filename,
          category: destFolder,
          expected_sha256: (file && file.sha256) || "",
          expected_size_bytes: (file && file.size_bytes) || 0,
          model_name: model.name || "",
          version_name: ver.name || "",
          civitai_model_id: model.id || null,
          civitai_url: model.url || "",
          base_model: ver.base_model || model.base_model || "",
          trigger_words: ver.trained_words || [],
          recommended_weight: recWeight,
          preview_url: previewUrl,
        }),
      });
      closeCivitaiDetailModal();
      toast("Started downloading " + (filename || model.name) + " → " + destFolder);
      await pollDownloads();
      startDownloadWatch();
    } catch (err) {
      toast("Could not start download: " + err.message);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  /* ----------------------------------------------------------------------
     ACTIVE DOWNLOADS BAR & TOPBAR INDICATOR
     ---------------------------------------------------------------------- */
  async function pollDownloads() {
    try {
      const data = await mApi("/api/models/downloads");
      const jobs = Array.isArray(data.jobs) ? data.jobs : [];
      const activeCount = Number(data.active_count) || 0;
      modelsState.downloadJobs = jobs;
      renderDownloadsBar(jobs, activeCount);
      updateDownloadTopbarPill(jobs, activeCount);
      if (modelsState.activeSubTab === "installed" && modelsState.installedCategory === "upscalers") {
        renderRecommendedUpscalers();
      }

      // Detect newly completed downloads -> refresh local library & notify
      let anyNewComplete = false;
      jobs.forEach((j) => {
        if (j.status === "completed" && !modelsState.lastCompletedIds.has(j.job_id)) {
          modelsState.lastCompletedIds.add(j.job_id);
          anyNewComplete = true;
        }
      });
      if (anyNewComplete && modelsState.initialized) {
        if (typeof window.refreshLocalModels === "function") window.refreshLocalModels();
        if (modelsState.activeSubTab === "installed") loadInstalledModels();
      }
      if (anyNewComplete && modelsState.downloadsBaselined) {
        // A download just finished -> refresh Generate (and Merge) model dropdowns immediately
        if (typeof window.refreshForgeState === "function") {
          try {
            Promise.resolve(window.refreshForgeState()).catch(() => {});
          } catch {}
        }
        if (typeof window.refreshMergeModels === "function") {
          try {
            Promise.resolve(window.refreshMergeModels()).catch(() => {});
          } catch {}
        }
        if (window.PlinthUpscale && typeof window.PlinthUpscale.refreshUpscalers === "function") {
          try {
            Promise.resolve(window.PlinthUpscale.refreshUpscalers()).catch(() => {});
          } catch {}
        }
        loadRecommendedUpscalers();
      }
      modelsState.downloadsBaselined = true;
      return activeCount;
    } catch {
      return 0;
    }
  }

  function updateDownloadTopbarPill(jobs, activeCount) {
    const pill = $("downloadIndicatorPill");
    const label = $("downloadIndicatorLabel");
    if (!pill || !label) return;
    if (activeCount > 0) {
      const first = jobs.find((j) => ["queued", "downloading", "verifying"].includes(j.status));
      const pct = first && first.percent ? " " + Math.round(first.percent) + "%" : "";
      label.textContent = activeCount === 1 ? "Downloading" + pct : activeCount + " downloads";
      pill.classList.remove("hidden");
    } else {
      pill.classList.add("hidden");
    }
  }

  function buildJobActionButtons(job) {
    const frag = document.createDocumentFragment();
    const st = job.status || "queued";
    if (["queued", "downloading", "verifying"].includes(st)) {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn secondary sm";
      cancelBtn.textContent = "Cancel";
      cancelBtn.onclick = async () => {
        await mApi("/api/models/downloads/" + encodeURIComponent(job.job_id) + "/cancel", { method: "POST" });
        pollDownloads();
      };
      frag.appendChild(cancelBtn);
    } else {
      if (st === "cancelled" || st === "error") {
        const resumeBtn = document.createElement("button");
        resumeBtn.type = "button";
        resumeBtn.className = "btn primary sm";
        resumeBtn.textContent = "Resume";
        resumeBtn.onclick = async () => {
          await mApi("/api/models/downloads/" + encodeURIComponent(job.job_id) + "/resume", { method: "POST" });
          pollDownloads();
          startDownloadWatch();
        };
        frag.appendChild(resumeBtn);
      }
      const dismissBtn = document.createElement("button");
      dismissBtn.type = "button";
      dismissBtn.className = "btn ghost sm";
      dismissBtn.textContent = "Dismiss";
      dismissBtn.onclick = async () => {
        await mApi("/api/models/downloads/" + encodeURIComponent(job.job_id), { method: "DELETE" });
        pollDownloads();
      };
      frag.appendChild(dismissBtn);
    }
    return frag;
  }

  function renderDownloadsBar(jobs, activeCount) {
    const bar = $("modelsDownloadBar");
    const list = $("modelsDownloadList");
    const featuredEl = $("modelsDownloadFeatured");
    const badge = $("modelsDownloadCountBadge");
    const toggleBtn = $("modelsDownloadToggleBtn");
    const refreshBtn = $("modelsDownloadRefreshBtn");
    const clearFinishedBtn = $("modelsDownloadClearFinishedBtn");
    if (!bar || !list) return;

    if (!jobs.length) {
      bar.classList.add("hidden");
      bar.classList.remove("expanded");
      modelsState.downloadsExpanded = false;
      list.innerHTML = "";
      if (featuredEl) featuredEl.innerHTML = "";
      return;
    }

    bar.classList.remove("hidden");
    if (jobs.length <= 1) {
      modelsState.downloadsExpanded = false;
    }
    const expanded = Boolean(modelsState.downloadsExpanded);
    bar.classList.toggle("expanded", expanded);

    if (badge) {
      badge.textContent = activeCount > 0 ? activeCount + " active" : jobs.length + " recent";
      badge.className = "badge " + (activeCount > 0 ? "primary" : "slate");
    }

    const finishedJobs = jobs.filter((j) => !["queued", "downloading", "verifying"].includes(j.status || ""));
    if (toggleBtn) {
      toggleBtn.classList.toggle("hidden", jobs.length <= 1);
      toggleBtn.textContent = expanded ? "Show less ▴" : "Show all (" + jobs.length + ") ▾";
      toggleBtn.setAttribute("aria-expanded", expanded ? "true" : "false");
    }
    if (refreshBtn) {
      refreshBtn.classList.toggle("hidden", !expanded);
    }
    if (clearFinishedBtn) {
      clearFinishedBtn.classList.toggle("hidden", !expanded || finishedJobs.length === 0);
    }

    // Featured job (newest active queued/downloading/verifying, else jobs[0])
    const featured = jobs.find((j) => ["queued", "downloading", "verifying"].includes(j.status || "")) || jobs[0];
    if (featuredEl) {
      featuredEl.innerHTML = "";
      featuredEl.classList.toggle("hidden", expanded);
      if (!expanded && featured) {
        const st = featured.status || "queued";
        const isRunning = ["queued", "downloading", "verifying"].includes(st);

        const fn = document.createElement("span");
        fn.className = "models-download-featured-name";
        fn.title = featured.filename || featured.model_name || featured.job_id;
        fn.textContent = featured.filename || featured.model_name || featured.job_id;
        featuredEl.appendChild(fn);

        const catBadge = document.createElement("span");
        catBadge.className = "badge slate";
        catBadge.textContent = featured.category || "models";
        featuredEl.appendChild(catBadge);

        if (isRunning) {
          const progWrap = document.createElement("div");
          progWrap.className = "models-download-featured-prog";
          const track = document.createElement("div");
          track.className = "progress-track";
          const fill = document.createElement("div");
          fill.className = "progress-fill";
          fill.style.width = Math.max(0, Math.min(100, Number(featured.percent) || 0)) + "%";
          track.appendChild(fill);
          const pct = document.createElement("span");
          pct.className = "models-download-featured-pct";
          pct.textContent = Math.round(Number(featured.percent) || 0) + "%";
          progWrap.appendChild(track);
          progWrap.appendChild(pct);
          featuredEl.appendChild(progWrap);
        } else {
          const stBadge = document.createElement("span");
          stBadge.className =
            "badge " + (st === "completed" ? "emerald" : st === "error" ? "amber" : "slate");
          stBadge.textContent = st;
          featuredEl.appendChild(stBadge);
        }

        const inlineCtrls = document.createElement("div");
        inlineCtrls.className = "download-job-controls";
        inlineCtrls.appendChild(buildJobActionButtons(featured));
        featuredEl.appendChild(inlineCtrls);
      }
    }

    list.classList.toggle("hidden", !expanded);
    list.innerHTML = "";
    if (!expanded) return;

    jobs.forEach((job) => {
      const row = document.createElement("div");
      row.className = "download-job-row";

      const top = document.createElement("div");
      top.className = "download-job-top";

      const nameWrap = document.createElement("div");
      nameWrap.className = "download-job-name";
      const fn = document.createElement("span");
      fn.textContent = job.filename || job.model_name || job.job_id;
      const catBadge = document.createElement("span");
      catBadge.className = "badge slate";
      catBadge.textContent = job.category || "models";
      const stBadge = document.createElement("span");
      const st = job.status || "queued";
      stBadge.className =
        "badge " +
        (st === "completed" ? "emerald" : st === "error" ? "amber" : st === "cancelled" ? "slate" : "primary");
      stBadge.textContent = st;
      nameWrap.appendChild(fn);
      nameWrap.appendChild(catBadge);
      nameWrap.appendChild(stBadge);
      top.appendChild(nameWrap);

      const controls = document.createElement("div");
      controls.className = "download-job-controls";
      controls.appendChild(buildJobActionButtons(job));
      top.appendChild(controls);
      row.appendChild(top);

      // Progress bar
      const progWrap = document.createElement("div");
      progWrap.className = "progress-track";
      const progFill = document.createElement("div");
      progFill.className = "progress-fill";
      progFill.style.width = Math.max(0, Math.min(100, Number(job.percent) || 0)) + "%";
      progWrap.appendChild(progFill);
      row.appendChild(progWrap);

      const stats = document.createElement("div");
      stats.className = "download-job-stats";
      const dlPart = document.createElement("span");
      dlPart.textContent =
        formatBytes(job.downloaded_bytes) +
        (job.total_bytes ? " / " + formatBytes(job.total_bytes) : "") +
        " (" + Math.round(Number(job.percent) || 0) + "%)";
      stats.appendChild(dlPart);
      if (job.download_engine) {
        const engPill = document.createElement("span");
        const eng = String(job.download_engine);
        const engLabel = eng === "aria2c" ? "aria2c · 16x" : eng === "parallel_8" ? "8-thread" : "1-stream";
        const engTone = eng === "aria2c" ? "emerald" : eng === "parallel_8" ? "cobalt" : "amber";
        engPill.className = "badge " + engTone;
        engPill.textContent = engLabel + (job.speed_mbps > 0 && st === "downloading" ? " · " + Number(job.speed_mbps).toFixed(1) + " MB/s" : "");
        if (job.fallback_reason) engPill.title = job.fallback_reason;
        stats.appendChild(engPill);
      } else if (job.speed_mbps > 0 && st === "downloading") {
        const sp = document.createElement("span");
        sp.textContent = Number(job.speed_mbps).toFixed(1) + " MB/s";
        stats.appendChild(sp);
      }
      const etaText = formatEta(job.eta_seconds);
      if (etaText && st === "downloading") {
        const et = document.createElement("span");
        et.textContent = etaText;
        stats.appendChild(et);
      }
      row.appendChild(stats);

      if (job.error) {
        const errEl = document.createElement("div");
        errEl.className = "download-job-error";
        errEl.textContent = job.error;
        row.appendChild(errEl);
      }

      list.appendChild(row);
    });
  }

  function startDownloadWatch() {
    if (modelsState.downloadPollTimer) return;
    modelsState.downloadPollTimer = setInterval(async () => {
      const active = await pollDownloads();
      if (active === 0) {
        clearInterval(modelsState.downloadPollTimer);
        modelsState.downloadPollTimer = null;
      }
    }, 1500);
  }

  /* ----------------------------------------------------------------------
     HUGGING FACE DIRECT DOWNLOAD & RECOMMENDED UPSCALERS
     ---------------------------------------------------------------------- */
  async function startHuggingFaceFormDownload(e) {
    if (e) e.preventDefault();
    const urlInput = $("hfUrlInput");
    const repoInput = $("hfRepoInput");
    const fileInput = $("hfFilenameInput");
    const revInput = $("hfRevisionInput");
    const catSel = $("hfCategorySelect");
    const saveInput = $("hfSaveNameInput");
    const btn = $("hfDownloadBtn");
    const statusEl = $("hfFormStatus");

    const url = urlInput ? urlInput.value.trim() : "";
    const repo_id = repoInput ? repoInput.value.trim() : "";
    const filename = fileInput ? fileInput.value.trim() : "";
    const revision = (revInput ? revInput.value.trim() : "") || "main";
    const category = (catSel ? catSel.value : "checkpoints") || "checkpoints";
    const save_filename = saveInput ? saveInput.value.trim() : "";

    if (!url && (!repo_id || !filename)) {
      if (statusEl) statusEl.textContent = "Paste a Hugging Face file URL, or enter both Repo ID and File Path.";
      return;
    }

    if (btn) btn.disabled = true;
    if (statusEl) statusEl.textContent = "Starting download…";
    try {
      const payload = {
        url: url || null,
        repo_id: repo_id || null,
        filename: filename || null,
        revision,
        category,
        save_filename: save_filename || null,
      };
      const job = await mApi("/api/models/huggingface/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (statusEl) statusEl.textContent = "Queued " + (job.filename || "model") + " → " + category + ".";
      if ($("hfDirectSummaryText")) {
        $("hfDirectSummaryText").textContent = "Queued " + (job.filename || "model") + " → " + category;
      }
      toast("Started downloading " + (job.filename || "model") + " from Hugging Face → " + category);
      await pollDownloads();
      startDownloadWatch();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message || "Could not start download.";
      toast("Hugging Face download failed: " + err.message);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function findActiveJobForUpscaler(item) {
    const jobs = modelsState.downloadJobs || [];
    const targetUrl = (item.download_url || "").toLowerCase();
    const targetFile = (item.filename || "").toLowerCase();
    return jobs.find((j) => {
      if (!["queued", "downloading", "verifying"].includes(j.status)) return false;
      const ju = (j.download_url || "").toLowerCase();
      const jf = (j.filename || "").toLowerCase();
      return (targetUrl && ju === targetUrl) || (targetFile && jf === targetFile && j.category === "upscalers");
    });
  }

  async function startRecommendedUpscalerDownload(item, btnEl) {
    if (!item || !item.download_url) return;
    if (btnEl) {
      btnEl.disabled = true;
      btnEl.textContent = "Starting…";
    }
    try {
      await mApi("/api/models/huggingface/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: item.download_url,
          category: "upscalers",
          save_filename: item.filename,
          model_name: item.name,
          expected_size_bytes: item.size_bytes || 0,
        }),
      });
      toast("Downloading " + item.name + " → models/upscalers/");
      await pollDownloads();
      startDownloadWatch();
    } catch (err) {
      toast("Could not download " + item.name + ": " + err.message);
      renderRecommendedUpscalers();
    }
  }

  async function loadRecommendedUpscalers() {
    try {
      const data = await mApi("/api/models/upscalers/recommended");
      modelsState.recommendedUpscalers = Array.isArray(data.items) ? data.items : [];
      renderRecommendedUpscalers();
    } catch {
      // Non-fatal
    }
  }

  function renderRecommendedUpscalers() {
    const wrap = $("recommendedUpscalersSection");
    if (!wrap) return;
    const show = modelsState.installedCategory === "upscalers";
    wrap.classList.toggle("hidden", !show);
    if (!show) return;

    const items = modelsState.recommendedUpscalers || [];
    wrap.innerHTML = "";

    const head = document.createElement("div");
    head.className = "recommended-upscalers-head";
    const titleWrap = document.createElement("div");
    const h = document.createElement("h3");
    h.className = "card-title";
    h.style.margin = "0";
    h.textContent = "Recommended Photo Upscalers";
    const sub = document.createElement("p");
    sub.className = "muted small";
    sub.style.margin = "2px 0 0";
    sub.textContent = "One-click downloads from Hugging Face into models/upscalers/.";
    titleWrap.appendChild(h);
    titleWrap.appendChild(sub);

    const hfBtn = document.createElement("button");
    hfBtn.type = "button";
    hfBtn.className = "btn ghost sm";
    hfBtn.textContent = "Download custom HF URL →";
    hfBtn.onclick = () => {
      const catSel = $("hfCategorySelect");
      if (catSel) catSel.value = "upscalers";
      setModelsSubTab("huggingface");
      const drawer = $("hfDirectDownloadDetails");
      if (drawer) {
        drawer.open = true;
        drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      if ($("hfUrlInput")) $("hfUrlInput").focus();
    };

    head.appendChild(titleWrap);
    head.appendChild(hfBtn);
    wrap.appendChild(head);

    if (!items.length) {
      const loading = document.createElement("div");
      loading.className = "muted small";
      loading.textContent = "Loading recommended upscalers…";
      wrap.appendChild(loading);
      return;
    }

    const grid = document.createElement("div");
    grid.className = "recommended-upscalers-grid";

    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "recommended-upscaler-row";

      const info = document.createElement("div");
      info.className = "recommended-upscaler-info";

      const nameRow = document.createElement("div");
      nameRow.className = "recommended-upscaler-title";
      const strong = document.createElement("strong");
      strong.textContent = item.name;
      nameRow.appendChild(strong);
      if (item.architecture) {
        const arch = document.createElement("span");
        arch.className = "badge slate";
        arch.textContent = item.architecture;
        nameRow.appendChild(arch);
      }
      if (item.size_bytes) {
        const sz = document.createElement("span");
        sz.className = "muted small";
        sz.textContent = formatBytes(item.size_bytes);
        nameRow.appendChild(sz);
      }

      const desc = document.createElement("div");
      desc.className = "muted small";
      desc.textContent = item.description || item.filename;

      info.appendChild(nameRow);
      info.appendChild(desc);

      const actionWrap = document.createElement("div");
      actionWrap.className = "recommended-upscaler-action";

      const activeJob = findActiveJobForUpscaler(item);
      if (item.installed) {
        const doneBadge = document.createElement("span");
        doneBadge.className = "badge emerald";
        doneBadge.textContent = "Installed ✓";
        actionWrap.appendChild(doneBadge);
      } else if (activeJob) {
        const pct = Math.round(Number(activeJob.percent) || 0);
        const progBtn = document.createElement("button");
        progBtn.type = "button";
        progBtn.className = "btn secondary sm";
        progBtn.disabled = true;
        progBtn.textContent =
          activeJob.status === "verifying"
            ? "Verifying…"
            : pct > 0
              ? "Downloading… " + pct + "%"
              : "Downloading…";
        actionWrap.appendChild(progBtn);
      } else {
        const dlBtn = document.createElement("button");
        dlBtn.type = "button";
        dlBtn.className = "btn primary sm";
        dlBtn.textContent = "Download";
        dlBtn.onclick = () => startRecommendedUpscalerDownload(item, dlBtn);
        actionWrap.appendChild(dlBtn);
      }

      row.appendChild(info);
      row.appendChild(actionWrap);
      grid.appendChild(row);
    });

    wrap.appendChild(grid);
  }

  /* ----------------------------------------------------------------------
     INSTALLED MODELS LIBRARY
     ---------------------------------------------------------------------- */
  async function loadInstalledModels() {
    const params = new URLSearchParams();
    if (modelsState.installedCategory) params.set("category", modelsState.installedCategory);
    if (modelsState.installedSearch) params.set("search", modelsState.installedSearch);
    try {
      const data = await mApi("/api/models/library?" + params.toString());
      modelsState.installedItems = Array.isArray(data.items) ? data.items : [];
      modelsState.installedCounts = data.counts || {};
      const badge = $("modelsInstalledTotalBadge");
      if (badge) badge.textContent = String(data.total || 0);
      updateCategoryPillCounts(data.total || 0, data.counts || {});
      if (modelsState.installedCategory === "upscalers") {
        loadRecommendedUpscalers();
      } else {
        renderRecommendedUpscalers();
      }
      renderInstalledGrid();
    } catch (err) {
      toast("Could not load installed models: " + err.message);
    }
  }

  function updateCategoryPillCounts(total, counts) {
    const wrap = $("installedCategoryPills");
    if (!wrap) return;
    const labels = {
      "": "All",
      checkpoints: "Checkpoints",
      loras: "LoRAs",
      vae: "VAEs",
      text_encoder: "Text Encoders",
      embeddings: "Embeddings",
      upscalers: "Upscalers",
    };
    wrap.querySelectorAll(".chip").forEach((btn) => {
      const cat = btn.dataset.cat || "";
      const c = cat === "" ? total : (counts[cat] || 0);
      btn.textContent = labels[cat] + " (" + c + ")";
    });
  }

  function renderInstalledGrid() {
    const grid = $("installedCardGrid");
    if (!grid) return;
    grid.innerHTML = "";

    if (!modelsState.installedItems.length) {
      const empty = document.createElement("div");
      empty.className = "card empty-state-actionable";
      empty.style.gridColumn = "1 / -1";
      const heading = document.createElement("h3");
      const desc = document.createElement("p");
      const actions = document.createElement("div");
      actions.className = "empty-state-actions";

      if (modelsState.installedCategory === "upscalers") {
        heading.textContent = "No upscalers installed yet";
        desc.textContent = "Click Download on any recommended upscaler above, paste a Hugging Face link, or upload a local .pth / .safetensors file.";
        const uploadBtn = document.createElement("button");
        uploadBtn.type = "button";
        uploadBtn.className = "btn primary sm";
        uploadBtn.textContent = "Upload Upscaler…";
        uploadBtn.onclick = () => {
          const catSel = $("modelUploadCategory");
          if (catSel) {
            catSel.value = "upscalers";
            syncUploadAcceptForCategory();
          }
          const inp = $("modelUploadInput");
          if (inp) inp.click();
        };
        const hfBtn = document.createElement("button");
        hfBtn.type = "button";
        hfBtn.className = "btn secondary sm";
        hfBtn.textContent = "Hugging Face URL";
        hfBtn.onclick = () => {
          const catSel = $("hfCategorySelect");
          if (catSel) catSel.value = "upscalers";
          setModelsSubTab("huggingface");
          const drawer = $("hfDirectDownloadDetails");
          if (drawer) {
            drawer.open = true;
            drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
          }
          if ($("hfUrlInput")) $("hfUrlInput").focus();
        };
        const browseBtn = document.createElement("button");
        browseBtn.type = "button";
        browseBtn.className = "btn ghost sm";
        browseBtn.textContent = "Browse CivitAI";
        browseBtn.onclick = () => setModelsSubTab("browse");
        actions.appendChild(uploadBtn);
        actions.appendChild(hfBtn);
        actions.appendChild(browseBtn);
        empty.appendChild(heading);
        empty.appendChild(desc);
        empty.appendChild(actions);
      } else {
        heading.textContent = "No installed models match this view";
        desc.textContent = "Download checkpoints, LoRAs, or VAEs directly from CivitAI, or upload a local .safetensors file from your computer.";
        const browseBtn = document.createElement("button");
        browseBtn.type = "button";
        browseBtn.className = "btn primary sm";
        browseBtn.textContent = "Browse CivitAI";
        browseBtn.onclick = () => setModelsSubTab("browse");
        const uploadBtn = document.createElement("button");
        uploadBtn.type = "button";
        uploadBtn.className = "btn secondary sm";
        uploadBtn.textContent = "Upload Model…";
        uploadBtn.onclick = () => {
          const catSel = $("modelUploadCategory");
          const viewCat = modelsState.installedCategory || "";
          if (catSel && viewCat && Array.from(catSel.options).some((o) => o.value === viewCat)) {
            catSel.value = viewCat;
            syncUploadAcceptForCategory();
          }
          const inp = $("modelUploadInput");
          if (inp) inp.click();
        };
        actions.appendChild(browseBtn);
        actions.appendChild(uploadBtn);
        empty.appendChild(heading);
        empty.appendChild(desc);
        empty.appendChild(actions);
      }
      grid.appendChild(empty);
      return;
    }

    modelsState.installedItems.forEach((item) => {
      const card = document.createElement("article");
      card.className = "model-gallery-card";

      const thumbWrap = document.createElement("div");
      thumbWrap.className = "model-card-thumb-wrap";
      if (item.preview_url) {
        const img = document.createElement("img");
        img.loading = "lazy";
        img.alt = item.name || item.filename;
        img.src = item.preview_url;
        thumbWrap.appendChild(img);
      } else {
        const ph = document.createElement("div");
        ph.className = "model-card-thumb-placeholder";
        ph.textContent = item.category_label || item.category;
        thumbWrap.appendChild(ph);
      }

      const overlay = document.createElement("div");
      overlay.className = "model-card-badges-overlay";
      const catPill = document.createElement("span");
      catPill.className = "model-card-pill";
      catPill.textContent = item.category_label || item.category;
      overlay.appendChild(catPill);
      if (item.base_model) {
        const basePill = document.createElement("span");
        basePill.className = "model-card-pill base";
        basePill.textContent = item.base_model;
        overlay.appendChild(basePill);
      }
      thumbWrap.appendChild(overlay);
      card.appendChild(thumbWrap);

      const body = document.createElement("div");
      body.className = "model-card-body";

      const title = document.createElement("div");
      title.className = "model-card-title";
      title.textContent = item.name || item.filename;
      title.title = item.filename;
      body.appendChild(title);

      const meta = document.createElement("div");
      meta.className = "model-card-meta";
      const fnSpan = document.createElement("span");
      fnSpan.textContent = item.filename;
      fnSpan.style.overflow = "hidden";
      fnSpan.style.textOverflow = "ellipsis";
      fnSpan.style.whiteSpace = "nowrap";
      fnSpan.style.maxWidth = "165px";
      const sizeSpan = document.createElement("span");
      sizeSpan.textContent = formatBytes(item.size_bytes);
      meta.appendChild(fnSpan);
      meta.appendChild(sizeSpan);
      body.appendChild(meta);

      if (typeof item.recommended_weight === "number") {
        const wNote = document.createElement("div");
        wNote.className = "muted";
        wNote.style.fontSize = "11.5px";
        wNote.textContent = "Recommended weight: " + item.recommended_weight;
        body.appendChild(wNote);
      }

      if (Array.isArray(item.trigger_words) && item.trigger_words.length > 0) {
        const trigWrap = document.createElement("div");
        trigWrap.className = "model-card-triggers";
        item.trigger_words.slice(0, 4).forEach((w) => {
          const pill = document.createElement("span");
          pill.className = "trigger-pill";
          pill.textContent = w;
          trigWrap.appendChild(pill);
        });
        body.appendChild(trigWrap);
      }

      const actions = document.createElement("div");
      actions.className = "model-card-actions";

      if (item.category === "upscalers") {
        const useUpBtn = document.createElement("button");
        useUpBtn.type = "button";
        useUpBtn.className = "btn primary sm";
        useUpBtn.textContent = "Use in Upscale";
        useUpBtn.onclick = async () => {
          if (typeof window.setWorkspaceMode === "function") window.setWorkspaceMode("generate");
          if (window.PlinthNative && typeof window.PlinthNative.switchGenSubView === "function") {
            window.PlinthNative.switchGenSubView("upscale");
          }
          if (window.PlinthUpscale) {
            if (typeof window.PlinthUpscale.refreshUpscalers === "function") {
              await window.PlinthUpscale.refreshUpscalers();
            }
            if (typeof window.PlinthUpscale.selectUpscaler === "function") {
              window.PlinthUpscale.selectUpscaler(item.filename || item.name);
            }
          }
        };
        actions.appendChild(useUpBtn);
      } else if (["checkpoints", "loras", "vae", "text_encoder"].includes(item.category)) {
        const useBtn = document.createElement("button");
        useBtn.type = "button";
        useBtn.className = "btn primary sm";
        useBtn.textContent = "Use in Generate";
        useBtn.onclick = () => {
          if (typeof window.useModelInGenerate === "function") {
            window.useModelInGenerate(item.category, item);
          }
        };
        actions.appendChild(useBtn);
      }

      if (Array.isArray(item.trigger_words) && item.trigger_words.length > 0) {
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn secondary sm";
        copyBtn.textContent = "Copy Triggers";
        copyBtn.onclick = () => copyText(item.trigger_words.join(", "), "trigger words");
        actions.appendChild(copyBtn);
      }

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn secondary sm";
      editBtn.textContent = "Edit";
      editBtn.onclick = () => openLocalMetaModal(item);
      actions.appendChild(editBtn);

      const idBtn = document.createElement("button");
      idBtn.type = "button";
      idBtn.className = "btn ghost sm";
      idBtn.textContent = "Identify";
      idBtn.title = "Hash file and match on CivitAI to fill trigger words & preview";
      idBtn.onclick = async () => {
        idBtn.disabled = true;
        idBtn.textContent = "Hashing…";
        try {
          await mApi(
            "/api/models/library/" + encodeURIComponent(item.category) + "/" + encodeURIComponent(item.filename) + "/identify",
            { method: "POST" }
          );
          toast("Matched " + item.filename + " on CivitAI!");
          await loadInstalledModels();
        } catch (err) {
          toast("Identify failed: " + err.message);
        } finally {
          idBtn.disabled = false;
          idBtn.textContent = "Identify";
        }
      };
      actions.appendChild(idBtn);

      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "btn ghost sm";
      dlBtn.textContent = "Download";
      dlBtn.title = "Download " + item.filename + " to this computer";
      dlBtn.onclick = () => downloadLocalModel(item);
      actions.appendChild(dlBtn);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn ghost sm";
      delBtn.style.color = "var(--danger)";
      delBtn.textContent = "Delete";
      delBtn.onclick = () => openDeleteModal(item);
      actions.appendChild(delBtn);

      body.appendChild(actions);
      card.appendChild(body);
      grid.appendChild(card);
    });
  }

  /* ----------------------------------------------------------------------
     LOCAL MODEL DOWNLOAD (STREAMING) & CHUNKED UPLOAD
     ---------------------------------------------------------------------- */
  function downloadLocalModel(item) {
    // Direct navigation lets the browser stream the attachment straight to disk
    // (server sends Content-Disposition + Content-Length) instead of buffering in JS memory.
    const a = document.createElement("a");
    a.href =
      "/api/models/library/" + encodeURIComponent(item.category) + "/" + encodeURIComponent(item.filename) + "/download";
    a.download = item.filename;
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
    toast("Downloading " + item.filename + " (" + formatBytes(item.size_bytes) + ")…");
  }

  const uploadState = { active: false, cancelRequested: false, xhr: null, uploadId: null };

  function setUploadProgress(text, pct, visible) {
    const wrap = $("modelUploadProgressWrap");
    if (!wrap) return;
    wrap.classList.toggle("hidden", !visible);
    if ($("modelUploadProgressText")) $("modelUploadProgressText").textContent = text;
    const p = Math.max(0, Math.min(100, Math.round(pct || 0)));
    if ($("modelUploadProgressPct")) $("modelUploadProgressPct").textContent = p + "%";
    if ($("modelUploadProgressBar")) $("modelUploadProgressBar").style.width = p + "%";
    if ($("modelUploadCancelBtn")) $("modelUploadCancelBtn").classList.toggle("hidden", !visible);
  }

  async function uploadJson(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const d = data && data.detail;
      const err = new Error(typeof d === "string" ? d : (d && d.message) || "Request failed (" + res.status + ")");
      err.status = res.status;
      err.detail = d;
      throw err;
    }
    return data;
  }

  function putChunk(url, blob, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      uploadState.xhr = xhr;
      xhr.open("PUT", url, true);
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress(e.loaded);
      };
      xhr.onload = () => {
        uploadState.xhr = null;
        let data = {};
        try {
          data = JSON.parse(xhr.responseText || "{}");
        } catch (_) {}
        if (xhr.status >= 200 && xhr.status < 300) return resolve(data);
        const d = data && data.detail;
        const err = new Error(typeof d === "string" ? d : (d && d.message) || "Chunk upload failed (" + xhr.status + ")");
        err.status = xhr.status;
        err.detail = d;
        reject(err);
      };
      xhr.onerror = () => {
        uploadState.xhr = null;
        reject(new Error("Network error during upload"));
      };
      xhr.onabort = () => {
        uploadState.xhr = null;
        const err = new Error("Upload cancelled");
        err.cancelled = true;
        reject(err);
      };
      xhr.send(blob);
    });
  }

  async function cancelServerUpload(uploadId) {
    if (!uploadId) return;
    try {
      await fetch("/api/models/uploads/" + encodeURIComponent(uploadId), { method: "DELETE" });
    } catch (_) {}
  }

  async function uploadModelFile(file) {
    if (!file) return;
    if (uploadState.active) {
      toast("Another model upload is already in progress.");
      return;
    }
    const catSel = $("modelUploadCategory");
    const category = (catSel && catSel.value) || modelsState.installedCategory || "checkpoints";
    if (!file.size) {
      toast("Cannot upload an empty file.");
      return;
    }

    uploadState.active = true;
    uploadState.cancelRequested = false;
    uploadState.uploadId = null;
    const btn = $("modelUploadBtn");
    if (btn) btn.disabled = true;
    setUploadProgress("Preparing upload of " + file.name + "…", 0, true);

    const jsonHeaders = { "Content-Type": "application/json" };
    let overwrite = false;
    try {
      let init;
      try {
        init = await uploadJson("/api/models/uploads/init", {
          method: "POST",
          headers: jsonHeaders,
          body: JSON.stringify({ category, filename: file.name, size_bytes: file.size, overwrite: false }),
        });
      } catch (err) {
        if (err.status === 409 && err.detail && err.detail.exists) {
          if (!window.confirm(file.name + " already exists in " + category + ". Overwrite it?")) {
            setUploadProgress("", 0, false);
            return;
          }
          overwrite = true;
          init = await uploadJson("/api/models/uploads/init", {
            method: "POST",
            headers: jsonHeaders,
            body: JSON.stringify({ category, filename: file.name, size_bytes: file.size, overwrite: true }),
          });
        } else {
          throw err;
        }
      }

      const uploadId = init.upload_id;
      uploadState.uploadId = uploadId;
      const chunkSize = Number(init.chunk_size) || 16 * 1024 * 1024;
      let offset = 0;
      let failures = 0;

      while (offset < file.size) {
        if (uploadState.cancelRequested) {
          const e = new Error("Upload cancelled");
          e.cancelled = true;
          throw e;
        }
        const end = Math.min(file.size, offset + chunkSize);
        const blob = file.slice(offset, end);
        const base = offset;
        try {
          const res = await putChunk(
            "/api/models/uploads/" + encodeURIComponent(uploadId) + "/chunk?offset=" + base,
            blob,
            (loaded) => {
              const done = base + loaded;
              setUploadProgress(
                "Uploading " + file.name + " · " + formatBytes(done) + " / " + formatBytes(file.size),
                (done / file.size) * 100,
                true
              );
            }
          );
          offset = Number(res.received_bytes) || end;
          failures = 0;
        } catch (err) {
          if (err.cancelled) throw err;
          if (err.status === 409 && err.detail && typeof err.detail.received_bytes === "number") {
            // Server and client disagree on progress (e.g. a retried chunk landed) -> resync.
            offset = err.detail.received_bytes;
            continue;
          }
          failures += 1;
          if (failures > 3 || (err.status && err.status >= 400 && err.status < 500)) throw err;
          // Transient failure: ask the server how much it has and resume from there.
          setUploadProgress("Upload interrupted, retrying (" + failures + "/3)…", (offset / file.size) * 100, true);
          await new Promise((r) => setTimeout(r, 1000 * failures));
          try {
            const st = await uploadJson("/api/models/uploads/" + encodeURIComponent(uploadId));
            offset = Number(st.received_bytes) || 0;
          } catch (_) {}
        }
      }

      setUploadProgress("Finalizing " + file.name + "…", 100, true);
      const done = await uploadJson("/api/models/uploads/" + encodeURIComponent(uploadId) + "/complete", {
        method: "POST",
        headers: jsonHeaders,
        body: JSON.stringify({ overwrite }),
      });
      uploadState.uploadId = null;
      setUploadProgress("Uploaded " + done.filename, 100, true);
      const uploadCatLabels = {
        checkpoints: "Checkpoints",
        loras: "LoRAs",
        vae: "VAEs",
        text_encoder: "Text Encoders",
        embeddings: "Embeddings",
        upscalers: "Upscalers",
      };
      const catLabel = (c) => uploadCatLabels[c] || c;
      toast(
        "Uploaded " + done.filename + " → " + catLabel(done.category) + " (" + formatBytes(done.size_bytes) + ")" +
          (done.rerouted
            ? " — detected as " + catLabel(done.category) + ", saved there instead of " + catLabel(done.requested_category)
            : "")
      );
      // If the file was saved to a different category than the one being viewed, switch
      // the view (and the upload destination) so the new model is visible right away.
      if (
        done.category &&
        modelsState.installedCategory &&
        modelsState.installedCategory !== done.category
      ) {
        modelsState.installedCategory = done.category;
        const pills = $("installedCategoryPills");
        if (pills) {
          pills.querySelectorAll(".chip").forEach((b) => b.classList.toggle("active", (b.dataset.cat || "") === done.category));
        }
      }
      if (done.category && catSel && Array.from(catSel.options).some((o) => o.value === done.category)) {
        catSel.value = done.category;
        syncUploadAcceptForCategory();
      }
      await loadInstalledModels();
      if (typeof window.refreshLocalModels === "function") window.refreshLocalModels();
      if (window.PlinthUpscale && typeof window.PlinthUpscale.refreshUpscalers === "function") {
        Promise.resolve(window.PlinthUpscale.refreshUpscalers()).catch(() => {});
      }
      setTimeout(() => setUploadProgress("", 0, false), 2500);
    } catch (err) {
      await cancelServerUpload(uploadState.uploadId);
      uploadState.uploadId = null;
      setUploadProgress("", 0, false);
      if (err.cancelled || uploadState.cancelRequested) toast("Upload of " + file.name + " cancelled.");
      else toast("Upload failed: " + err.message);
    } finally {
      uploadState.active = false;
      uploadState.xhr = null;
      if (btn) btn.disabled = false;
      const input = $("modelUploadInput");
      if (input) input.value = "";
    }
  }


  /* ----------------------------------------------------------------------
     EDIT METADATA & DELETE MODALS
     ---------------------------------------------------------------------- */
  function openLocalMetaModal(item) {
    modelsState.editTarget = item;
    $("localMetaFileLabel").textContent = item.category + "/" + item.filename;
    $("localMetaName").value = item.name || "";
    $("localMetaBaseModel").value = item.base_model || "";
    $("localMetaRecWeight").value = typeof item.recommended_weight === "number" ? String(item.recommended_weight) : "";
    $("localMetaTriggers").value = (item.trigger_words || []).join(", ");
    $("localMetaNotes").value = item.notes || "";
    $("localMetaModal").classList.remove("hidden");
  }

  function closeLocalMetaModal() {
    $("localMetaModal").classList.add("hidden");
    modelsState.editTarget = null;
  }

  async function saveLocalMeta() {
    const item = modelsState.editTarget;
    if (!item) return;
    const triggers = ($("localMetaTriggers").value || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const rwRaw = ($("localMetaRecWeight").value || "").trim();
    const clearRw = rwRaw === "";
    const rw = !clearRw && Number.isFinite(Number(rwRaw)) ? Number(rwRaw) : null;

    try {
      await mApi(
        "/api/models/library/" + encodeURIComponent(item.category) + "/" + encodeURIComponent(item.filename) + "/metadata",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_name: $("localMetaName").value.trim(),
            base_model: $("localMetaBaseModel").value.trim(),
            trigger_words: triggers,
            recommended_weight: rw,
            clear_recommended_weight: clearRw,
            notes: $("localMetaNotes").value.trim(),
          }),
        }
      );
      closeLocalMetaModal();
      toast("Saved metadata for " + item.filename + ".");
      await loadInstalledModels();
    } catch (err) {
      toast("Could not save metadata: " + err.message);
    }
  }

  function openDeleteModal(item) {
    modelsState.deleteTarget = item;
    $("localDeleteTargetName").textContent = item.category + "/" + item.filename + " (" + formatBytes(item.size_bytes) + ")";
    $("localDeleteModal").classList.remove("hidden");
  }

  function closeDeleteModal() {
    $("localDeleteModal").classList.add("hidden");
    modelsState.deleteTarget = null;
  }

  async function confirmDeleteLocalModel() {
    const item = modelsState.deleteTarget;
    if (!item) return;
    const btn = $("localDeleteConfirmBtn");
    if (btn) btn.disabled = true;
    try {
      await mApi(
        "/api/models/library/" + encodeURIComponent(item.category) + "/" + encodeURIComponent(item.filename),
        { method: "DELETE" }
      );
      closeDeleteModal();
      toast("Deleted " + item.filename + ".");
      await loadInstalledModels();
      if (typeof window.refreshLocalModels === "function") window.refreshLocalModels();
    } catch (err) {
      toast("Delete failed: " + err.message);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  /* ----------------------------------------------------------------------
     INIT & EVENT WIRING
     ---------------------------------------------------------------------- */
  function initModelsTab() {
    if (modelsState.initialized) return;
    modelsState.initialized = true;

    wireApiKeyPopover();
    wireHfTokenPopover();

    document.querySelectorAll(".models-subtab-btn").forEach((btn) => {
      btn.onclick = () => setModelsSubTab(btn.dataset.modelsTab);
    });

    const searchForm = $("civitaiSearchForm");
    if (searchForm) {
      searchForm.onsubmit = (e) => {
        e.preventDefault();
        runCivitaiSearch(false);
      };
    }

    const hfForm = $("hfDownloadForm");
    if (hfForm) {
      hfForm.onsubmit = startHuggingFaceFormDownload;
    }

    const hfSearchForm = $("hfSearchForm");
    if (hfSearchForm) {
      hfSearchForm.onsubmit = (e) => {
        e.preventDefault();
        runHfSearch(false);
      };
    }

    ["hfTypeFilter", "hfBaseFilter", "hfSortFilter"].forEach((id) => {
      const el = $(id);
      if (el) el.onchange = () => runHfSearch(false);
    });

    if ($("hfLoadMoreBtn")) {
      $("hfLoadMoreBtn").onclick = () => runHfSearch(true);
    }

    if ($("hfDetailCloseBtn")) $("hfDetailCloseBtn").onclick = closeHfDetailModal;
    if ($("hfDetailDownloadBtn")) $("hfDetailDownloadBtn").onclick = startHfDetailDownload;
    if ($("hfDetailModal")) {
      $("hfDetailModal").onclick = (e) => {
        if (e.target === $("hfDetailModal")) closeHfDetailModal();
      };
    }

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if ($("hfDetailModal") && !$("hfDetailModal").classList.contains("hidden")) {
          closeHfDetailModal();
        }
      }
    });

    const syncDirectSummary = () => {
      const sum = $("hfDirectSummaryText");
      if (!sum) return;
      const u = ($("hfUrlInput") && $("hfUrlInput").value.trim()) || "";
      const r = ($("hfRepoInput") && $("hfRepoInput").value.trim()) || "";
      const f = ($("hfFilenameInput") && $("hfFilenameInput").value.trim()) || "";
      const cat = ($("hfCategorySelect") && $("hfCategorySelect").value) || "checkpoints";
      if (u) {
        sum.textContent = "URL ready → " + cat;
      } else if (r && f) {
        sum.textContent = r + "/" + f + " → " + cat;
      } else {
        sum.textContent = "Paste any /blob/ or /resolve/ link, or repo + file path";
      }
    };
    ["hfUrlInput", "hfRepoInput", "hfFilenameInput", "hfCategorySelect"].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("input", syncDirectSummary);
      if (el && el.tagName === "SELECT") el.addEventListener("change", syncDirectSummary);
    });

    ["civitaiTypeFilter", "civitaiBaseFilter", "civitaiSortFilter", "civitaiNsfwToggle"].forEach((id) => {
      const el = $(id);
      if (el) el.onchange = () => runCivitaiSearch(false);
    });

    if ($("civitaiLoadMoreBtn")) {
      $("civitaiLoadMoreBtn").onclick = () => runCivitaiSearch(true);
    }
    if ($("civitaiLegalSwitchHfBtn")) {
      $("civitaiLegalSwitchHfBtn").onclick = () => setModelsSubTab("huggingface");
    }

    if ($("civitaiDetailCloseBtn")) $("civitaiDetailCloseBtn").onclick = closeCivitaiDetailModal;
    if ($("civitaiDetailDownloadBtn")) $("civitaiDetailDownloadBtn").onclick = startSelectedDownload;
    if ($("civitaiDetailModal")) {
      $("civitaiDetailModal").onclick = (e) => {
        if (e.target === $("civitaiDetailModal")) closeCivitaiDetailModal();
      };
    }

    if ($("installedCategoryPills")) {
      $("installedCategoryPills").querySelectorAll(".chip").forEach((btn) => {
        btn.onclick = () => {
          modelsState.installedCategory = btn.dataset.cat || "";
          // Keep the "Upload to" destination in step with the category being viewed,
          // so uploading while browsing LoRAs targets the LoRA folder.
          const uploadSel = $("modelUploadCategory");
          const pillCat = btn.dataset.cat || "";
          if (uploadSel && pillCat && Array.from(uploadSel.options).some((o) => o.value === pillCat)) {
            uploadSel.value = pillCat;
            syncUploadAcceptForCategory();
          }
          $("installedCategoryPills").querySelectorAll(".chip").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          loadInstalledModels();
        };
      });
    }

    if ($("installedSearchInput")) {
      let searchDebounce = null;
      $("installedSearchInput").oninput = (e) => {
        clearTimeout(searchDebounce);
        searchDebounce = setTimeout(() => {
          modelsState.installedSearch = e.target.value.trim();
          loadInstalledModels();
        }, 200);
      };
    }

    if ($("installedRefreshBtn")) $("installedRefreshBtn").onclick = () => loadInstalledModels();
    if ($("modelUploadCategory")) {
      $("modelUploadCategory").onchange = syncUploadAcceptForCategory;
      syncUploadAcceptForCategory();
    }
    if ($("modelUploadBtn")) $("modelUploadBtn").onclick = () => $("modelUploadInput") && $("modelUploadInput").click();
    if ($("modelUploadInput")) {
      $("modelUploadInput").onchange = (e) => {
        const f = e.target.files && e.target.files[0];
        if (f) uploadModelFile(f);
      };
    }
    if ($("modelUploadCancelBtn")) {
      $("modelUploadCancelBtn").onclick = () => {
        uploadState.cancelRequested = true;
        if (uploadState.xhr) uploadState.xhr.abort();
      };
    }

    if ($("modelsDownloadRefreshBtn")) $("modelsDownloadRefreshBtn").onclick = () => pollDownloads();
    if ($("modelsDownloadToggleBtn")) {
      $("modelsDownloadToggleBtn").onclick = () => {
        modelsState.downloadsExpanded = !modelsState.downloadsExpanded;
        const activeCount = (modelsState.downloadJobs || []).filter((j) =>
          ["queued", "downloading", "verifying"].includes(j.status || "")
        ).length;
        renderDownloadsBar(modelsState.downloadJobs || [], activeCount);
      };
    }
    if ($("modelsDownloadClearFinishedBtn")) {
      $("modelsDownloadClearFinishedBtn").onclick = async () => {
        const finished = (modelsState.downloadJobs || []).filter(
          (j) => !["queued", "downloading", "verifying"].includes(j.status || "")
        );
        if (!finished.length) return;
        await Promise.all(
          finished.map((j) =>
            mApi("/api/models/downloads/" + encodeURIComponent(j.job_id), { method: "DELETE" }).catch(() => null)
          )
        );
        pollDownloads();
      };
    }

    if ($("localMetaCloseBtn")) $("localMetaCloseBtn").onclick = closeLocalMetaModal;
    if ($("localMetaCancelBtn")) $("localMetaCancelBtn").onclick = closeLocalMetaModal;
    if ($("localMetaSaveBtn")) $("localMetaSaveBtn").onclick = saveLocalMeta;

    if ($("localDeleteCloseBtn")) $("localDeleteCloseBtn").onclick = closeDeleteModal;
    if ($("localDeleteCancelBtn")) $("localDeleteCancelBtn").onclick = closeDeleteModal;
    if ($("localDeleteConfirmBtn")) $("localDeleteConfirmBtn").onclick = confirmDeleteLocalModel;

    if ($("downloadIndicatorPill")) {
      $("downloadIndicatorPill").onclick = () => {
        if (typeof window.setWorkspaceMode === "function") window.setWorkspaceMode("models");
      };
    }
  }

  window.onModelsTabOpen = async function () {
    initModelsTab();
    await pollDownloads();
    loadInstalledModels();
    refreshHfTokenStatus();
    if (modelsState.activeSubTab === "browse" && !modelsState.hasLoadedBrowse) {
      runCivitaiSearch(false);
    } else if (modelsState.activeSubTab === "huggingface" && !modelsState.hasLoadedHfBrowse) {
      runHfSearch(false);
    }
  };

  // On boot, check if any downloads are already running so the topbar indicator pill reattaches across reloads
  window.addEventListener("DOMContentLoaded", () => {
    const pill = $("downloadIndicatorPill");
    if (pill) {
      pill.onclick = () => {
        if (typeof window.setWorkspaceMode === "function") window.setWorkspaceMode("models");
      };
    }
    pollDownloads().then((active) => {
      if (active > 0) startDownloadWatch();
    });
  });
})();

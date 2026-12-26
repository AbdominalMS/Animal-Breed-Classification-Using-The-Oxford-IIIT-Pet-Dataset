(() => {
  const STORAGE_KEY = "petlens_api_base";

  const state = {
    apiBase: (localStorage.getItem(STORAGE_KEY) || "").replace(/\/+$/, ""),
    connected: false,
    health: null,
    breeds: [],
    currentFile: null,
    currentLabel: null,
    lastResult: null,
    camMode: "overlay",
    camTargetClass: null,
    activeStage: 1,
    patchMode: "rgb",
    history: [],
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const el = {
    tabs: document.querySelectorAll(".nav-tab"),
    panels: document.querySelectorAll(".tab-panel"),
    backendBtn: $("backendBtn"),
    statusDot: $("statusDot"),
    statusText: $("statusText"),
    backendModal: $("backendModal"),
    closeModalBtn: $("closeModalBtn"),
    apiUrlInput: $("apiUrlInput"),
    saveUrlBtn: $("saveUrlBtn"),
    resetUrlBtn: $("resetUrlBtn"),
    backendMeta: $("backendMeta"),
    dropZone: $("dropZone"),
    fileInput: $("fileInput"),
    dropEmpty: $("dropEmpty"),
    uploadPreview: $("uploadPreview"),
    ttaToggle: $("ttaToggle"),
    samplesGrid: $("samplesGrid"),
    resultEmpty: $("resultEmpty"),
    resultLoading: $("resultLoading"),
    resultError: $("resultError"),
    resultContent: $("resultContent"),
    latencyBadge: $("latencyBadge"),
    camBaseImg: $("camBaseImg"),
    camHeatImg: $("camHeatImg"),
    camOpacity: $("camOpacity"),
    camOpacityVal: $("camOpacityVal"),
    camTargetNote: $("camTargetNote"),
    speciesBadge: $("speciesBadge"),
    ttaNote: $("ttaNote"),
    topBreedName: $("topBreedName"),
    topBreedProb: $("topBreedProb"),
    topBreedLogit: $("topBreedLogit"),
    catProbLbl: $("catProbLbl"),
    dogProbLbl: $("dogProbLbl"),
    catBar: $("catBar"),
    top5List: $("top5List"),
    jumpToMathBtn: $("jumpToMathBtn"),
    historySection: $("historySection"),
    historyStrip: $("historyStrip"),
    clearHistoryBtn: $("clearHistoryBtn"),
    mathEmpty: $("mathEmpty"),
    mathContent: $("mathContent"),
    shapeTrail: $("shapeTrail"),
    stageRibbon: $("stageRibbon"),
    stageDetail: $("stageDetail"),
    goClassifyBtn: $("goClassifyBtn"),
    trainingPlotImg: $("trainingPlotImg"),
    trainingPlotFallback: $("trainingPlotFallback"),
    breedFilter: $("breedFilter"),
    breedGrid: $("breedGrid"),
  };

  function apiUrl(path) {
    return `${state.apiBase}${path}`;
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (m) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[m]));
  }

  // Navigation Tabs
  function switchTab(tabName) {
    el.tabs.forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    el.panels.forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "math" && state.lastResult) {
      renderMathLab();
    }
  }

  el.tabs.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  el.jumpToMathBtn.addEventListener("click", () => switchTab("math"));
  el.goClassifyBtn.addEventListener("click", () => switchTab("classify"));

  // Backend Health & Config
  async function checkBackend() {
    el.statusDot.className = "status-dot";
    el.statusText.textContent = "Connecting…";
    try {
      const res = await fetch(apiUrl("/api/health"), { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.connected = true;
      state.health = data;
      el.statusDot.className = "status-dot online";
      const devLabel = data.device === "cuda" ? "GPU" : "CPU";
      el.statusText.textContent = `${data.arch} · ${devLabel}`;
      el.backendMeta.classList.remove("hidden");
      el.backendMeta.textContent =
        `Connected: ${data.device_name} | ${data.params_m}M params | ` +
        `epoch ${data.epoch ?? "?"} | val ${(data.val_accuracy * 100).toFixed(2)}%`;

      // Load training plot + breeds
      el.trainingPlotImg.onload = () => {
        el.trainingPlotImg.classList.remove("hidden");
        el.trainingPlotFallback.classList.add("hidden");
      };
      el.trainingPlotImg.onerror = () => {
        el.trainingPlotImg.classList.add("hidden");
        el.trainingPlotFallback.classList.remove("hidden");
      };
      el.trainingPlotImg.src = apiUrl("/api/training-plot");

      await loadBreeds();
    } catch (_err) {
      state.connected = false;
      state.health = null;
      el.statusDot.className = "status-dot offline";
      el.statusText.textContent = "API Offline — Click";
      el.backendMeta.classList.remove("hidden");
      el.backendMeta.textContent =
        "Could not reach /api/health. Run `python api.py` locally or paste a Colab / HF Space URL above.";
      el.trainingPlotImg.classList.add("hidden");
      el.trainingPlotFallback.classList.remove("hidden");
    }
  }

  async function loadBreeds() {
    try {
      const res = await fetch(apiUrl("/api/breeds"));
      if (!res.ok) return;
      const data = await res.json();
      state.breeds = data.breeds || [];
      renderBreeds("all");
    } catch (_) {}
  }

  function renderBreeds(filterSpecies) {
    const list = filterSpecies === "all"
      ? state.breeds
      : state.breeds.filter((b) => b.species === filterSpecies);
    el.breedGrid.innerHTML = list.map((b) => `
      <span class="breed-chip ${b.species.toLowerCase()}">
        <span class="dot-sm"></span>${escapeHtml(b.name)}
      </span>
    `).join("");
  }

  el.breedFilter.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      el.breedFilter.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderBreeds(btn.dataset.species);
    });
  });

  // Modal controls
  el.backendBtn.addEventListener("click", () => {
    el.apiUrlInput.value = state.apiBase;
    el.backendModal.classList.remove("hidden");
  });
  el.closeModalBtn.addEventListener("click", () => el.backendModal.classList.add("hidden"));
  el.backendModal.addEventListener("click", (e) => {
    if (e.target === el.backendModal) el.backendModal.classList.add("hidden");
  });
  el.saveUrlBtn.addEventListener("click", () => {
    state.apiBase = el.apiUrlInput.value.trim().replace(/\/+$/, "");
    localStorage.setItem(STORAGE_KEY, state.apiBase);
    el.backendModal.classList.add("hidden");
    checkBackend();
  });
  el.resetUrlBtn.addEventListener("click", () => {
    state.apiBase = "";
    localStorage.removeItem(STORAGE_KEY);
    el.apiUrlInput.value = "";
    el.backendModal.classList.add("hidden");
    checkBackend();
  });

  // Upload handlers (click, drag-drop, Ctrl+V paste)
  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });
  el.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file, file.name);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("dragover");
    });
  });
  el.dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) handleFile(file, file.name);
  });

  document.addEventListener("paste", (e) => {
    if (e.target.tagName === "INPUT") return;
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) handleFile(blob, "Pasted image");
        break;
      }
    }
  });

  // Sample buttons
  el.samplesGrid.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await fetch(btn.dataset.sample);
        if (!res.ok) throw new Error("Sample not found");
        const blob = await res.blob();
        const file = new File([blob], btn.dataset.sample.split("/").pop(), { type: blob.type || "image/jpeg" });
        handleFile(file, btn.dataset.label);
      } catch (err) {
        showError(`Could not load sample image: ${err.message}`);
      }
    });
  });

  el.ttaToggle.addEventListener("change", () => {
    if (state.currentFile) runPrediction(state.currentFile, state.camTargetClass, false);
  });

  function handleFile(file, label) {
    state.currentFile = file;
    state.currentLabel = label;
    state.camTargetClass = null;

    const url = URL.createObjectURL(file);
    el.uploadPreview.src = url;
    el.uploadPreview.classList.remove("hidden");
    el.dropEmpty.classList.add("hidden");

    runPrediction(file, null, true);
  }

  function showError(msg) {
    el.resultEmpty.classList.add("hidden");
    el.resultLoading.classList.add("hidden");
    el.resultContent.classList.add("hidden");
    el.resultError.classList.remove("hidden");
    el.resultError.textContent = msg;
  }

  async function runPrediction(file, targetClass = null, addToHistory = true) {
    el.resultEmpty.classList.add("hidden");
    el.resultError.classList.add("hidden");
    el.resultContent.classList.add("hidden");
    el.resultLoading.classList.remove("hidden");

    const params = new URLSearchParams({ tta: String(el.ttaToggle.checked) });
    if (targetClass !== null) params.set("target_class", String(targetClass));

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(apiUrl(`/api/predict?${params.toString()}`), {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`API ${res.status}: ${text}`);
      }
      const data = await res.json();
      state.lastResult = data;
      state.camTargetClass = data.cam_target.class_index;
      renderResult(data);
      renderMathLab();

      if (addToHistory) {
        state.history.unshift({
          thumb: data.visuals.cropped,
          breed: data.top_prediction.breed,
          prob: data.top_prediction.probability,
          result: data,
        });
        if (state.history.length > 8) state.history.pop();
        renderHistory();
      }
    } catch (err) {
      showError(
        `Prediction failed (${err.message}). Make sure the backend API is running and click the status pill in the top-right to verify the URL.`
      );
    }
  }

  function updateCamDisplay() {
    if (!state.lastResult) return;
    const opacity = Number(el.camOpacity.value) / 100;
    el.camOpacityVal.textContent = `${Math.round(opacity * 100)}%`;

    if (state.camMode === "original") {
      el.camBaseImg.style.opacity = "1";
      el.camHeatImg.style.opacity = "0";
    } else if (state.camMode === "heatmap") {
      el.camBaseImg.style.opacity = "0";
      el.camHeatImg.style.opacity = "1";
    } else {
      el.camBaseImg.style.opacity = "1";
      el.camHeatImg.style.opacity = String(opacity);
    }
  }

  document.querySelectorAll("[data-cam-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-cam-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.camMode = btn.dataset.camMode;
      updateCamDisplay();
    });
  });
  el.camOpacity.addEventListener("input", updateCamDisplay);

  function renderResult(data) {
    el.resultLoading.classList.add("hidden");
    el.resultContent.classList.remove("hidden");

    el.latencyBadge.textContent = `${data.inference_ms.toFixed(0)} ms`;
    el.latencyBadge.classList.remove("hidden");

    el.camBaseImg.src = data.visuals.cropped;
    el.camHeatImg.src = data.visuals.gradcam_heatmap;
    el.camTargetNote.innerHTML = `Showing Grad-CAM for <strong>${escapeHtml(data.cam_target.breed)}</strong>`;
    updateCamDisplay();

    const top = data.top_prediction;
    el.topBreedName.textContent = top.breed;
    el.topBreedProb.textContent = `${(top.probability * 100).toFixed(1)}%`;
    el.topBreedLogit.textContent = `logit ${top.logit.toFixed(2)}`;
    el.speciesBadge.textContent = top.species;
    el.speciesBadge.className = `species-badge ${top.species.toLowerCase()}`;
    el.ttaNote.textContent = data.tta_enabled ? "Flip-TTA active" : "Single-crop";

    const catPct = data.species_probs.Cat * 100;
    const dogPct = data.species_probs.Dog * 100;
    el.catProbLbl.textContent = `${catPct.toFixed(1)}%`;
    el.dogProbLbl.textContent = `${dogPct.toFixed(1)}%`;
    el.catBar.style.width = `${catPct}%`;

    el.top5List.innerHTML = data.predictions.map((p) => {
      const isActive = p.class_index === data.cam_target.class_index;
      const pct = (p.probability * 100).toFixed(1);
      const dogClass = p.species === "Dog" ? "is-dog" : "";
      const delta = data.tta_enabled
        ? ` (1-crop ${(p.single_probability * 100).toFixed(1)}%)`
        : "";
      return `
        <button class="pred-row ${dogClass} ${isActive ? "cam-active" : ""}" data-class-idx="${p.class_index}">
          <div class="pred-row-top">
            <span class="pred-row-left">
              <span class="pred-rank">#${p.rank}</span>
              <span>${escapeHtml(p.breed)}</span>
            </span>
            <span class="mono">${pct}%<span class="mono-subtle">${delta}</span></span>
          </div>
          <div class="pred-bar-track">
            <div class="pred-bar-fill" style="width: ${Math.max(1.2, p.probability * 100)}%"></div>
          </div>
        </button>
      `;
    }).join("");

    el.top5List.querySelectorAll(".pred-row").forEach((row) => {
      row.addEventListener("click", () => {
        if (!state.currentFile) return;
        const idx = Number(row.dataset.classIdx);
        state.camTargetClass = idx;
        runPrediction(state.currentFile, idx, false);
      });
    });
  }

  function renderHistory() {
    if (!state.history.length) {
      el.historySection.classList.add("hidden");
      return;
    }
    el.historySection.classList.remove("hidden");
    el.historyStrip.innerHTML = state.history.map((h, i) => `
      <button class="history-item" data-hidx="${i}">
        <img src="${h.thumb}" alt="${escapeHtml(h.breed)}" />
        <div>
          <div class="history-item-breed">${escapeHtml(h.breed)}</div>
          <div class="history-item-prob">${(h.prob * 100).toFixed(1)}%</div>
        </div>
      </button>
    `).join("");

    el.historyStrip.querySelectorAll(".history-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const entry = state.history[Number(btn.dataset.hidx)];
        if (!entry) return;
        state.lastResult = entry.result;
        el.uploadPreview.src = entry.thumb;
        el.uploadPreview.classList.remove("hidden");
        el.dropEmpty.classList.add("hidden");
        renderResult(entry.result);
        renderMathLab();
      });
    });
  }

  el.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // =========================================================
  // LINEAR ALGEBRA LAB
  // =========================================================
  el.stageRibbon.querySelectorAll(".stage-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeStage = Number(btn.dataset.stage);
      el.stageRibbon.querySelectorAll(".stage-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderMathStage();
    });
  });

  function renderMathLab() {
    if (!state.lastResult) {
      el.mathEmpty.classList.remove("hidden");
      el.mathContent.classList.add("hidden");
      el.shapeTrail.innerHTML = "";
      return;
    }
    el.mathEmpty.classList.add("hidden");
    el.mathContent.classList.remove("hidden");

    const m = state.lastResult.math_trace;
    $("sh1").textContent = `${m.raw_shape[0]}×${m.raw_shape[1]}×3`;
    $("sh2").textContent = `${m.crop_shape[0]}×${m.crop_shape[1]}×3`;
    $("sh5").textContent = `${m.stem_shape[1]}×${m.stem_shape[2]}×${m.stem_shape[3]}`;

    const steps = [
      `[${m.raw_shape.join("×")}]`,
      `[${m.tensor_shape.join("×")}]`,
      `[${m.stem_shape.join("×")}]`,
      `[${m.last_conv_shape.join("×")}]`,
      `ℝ^${m.embedding_dim}`,
      `ℝ^${m.weight_matrix_shape[0]}`,
    ];
    el.shapeTrail.innerHTML = steps
      .map((s) => `<span class="shape-chip">${s}</span>`)
      .join(`<span class="shape-arrow">→</span>`);

    renderMathStage();
  }

  function buildPatchHtml(patch, mode) {
    const cells = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const [R, G, B] = patch.rgb_uint8[r][c];
        const luma = patch.luma_uint8[r][c];
        const textCol = luma > 138 ? "#0b0e14" : "#f8fafc";
        let label = "";
        if (mode === "rgb") {
          label = `[${R},${G},${B}]`;
        } else if (mode === "unit") {
          const [uR, uG, uB] = patch.unit_float[r][c];
          label = `${uR.toFixed(2)}\n${uG.toFixed(2)}\n${uB.toFixed(2)}`;
        } else if (mode === "norm") {
          const [nR, nG, nB] = patch.normalized[r][c];
          const fmt = (v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2));
          label = `${fmt(nR)}\n${fmt(nG)}\n${fmt(nB)}`;
        } else {
          label = `Y=${luma}`;
        }
        const bg = mode === "luma" ? `rgb(${luma},${luma},${luma})` : `rgb(${R},${G},${B})`;
        cells.push(
          `<div class="patch-cell" style="background:${bg};color:${textCol};white-space:pre;">${label}</div>`
        );
      }
    }
    return cells.join("");
  }

  function attachPatchModeHandlers() {
    el.stageDetail.querySelectorAll("[data-patch-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.patchMode = btn.dataset.patchMode;
        el.stageDetail.querySelectorAll("[data-patch-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const grid = $("patchGrid");
        if (grid && state.lastResult) {
          grid.innerHTML = buildPatchHtml(state.lastResult.math_trace.patch_4x4, state.patchMode);
        }
      });
    });
  }

  function patchSwitcherHtml(defaultMode) {
    const m = defaultMode || state.patchMode;
    return `
      <div class="seg-group">
        <button class="seg-btn ${m === "rgb" ? "active" : ""}" data-patch-mode="rgb">uint8 [0–255]</button>
        <button class="seg-btn ${m === "unit" ? "active" : ""}" data-patch-mode="unit">float [0–1]</button>
        <button class="seg-btn ${m === "norm" ? "active" : ""}" data-patch-mode="norm">z-score (X−μ)/σ</button>
        <button class="seg-btn ${m === "luma" ? "active" : ""}" data-patch-mode="luma">Gray Y</button>
      </div>
    `;
  }

  function renderMathStage() {
    const res = state.lastResult;
    if (!res) return;
    const v = res.visuals;
    const m = res.math_trace;
    const s = state.activeStage;

    if (s === 1) {
      el.stageDetail.innerHTML = `
        <div class="stage-head">
          <div>
            <h2>01 · Raw Image Matrix</h2>
            <p>To PyTorch, your photo is not a cat or dog — it is a 3D integer tensor of <strong>${(m.raw_shape[0] * m.raw_shape[1] * 3).toLocaleString()}</strong> unsigned 8-bit values in <code>[0, 255]</code>. Below is a real <strong>4×4 pixel patch</strong> sampled at center coordinates <code>(${m.patch_origin[0]}, ${m.patch_origin[1]})</code>.</p>
          </div>
          <div class="equation-box">I ∈ ℤ<sub>256</sub><sup>${m.raw_shape[0]}×${m.raw_shape[1]}×3</sup></div>
        </div>
        <div class="lab-grid-2">
          <div class="lab-img-card">
            <img src="${v.cropped}" alt="Cropped input image" />
            <div class="lab-img-caption">Center 4×4 patch sampled at (${m.patch_origin[0]}, ${m.patch_origin[1]})</div>
          </div>
          <div>
            <div class="patch-mode-bar">
              <strong>Live 4×4 Pixel Matrix Transformation</strong>
              ${patchSwitcherHtml("rgb")}
            </div>
            <div id="patchGrid" class="patch-grid">${buildPatchHtml(m.patch_4x4, "rgb")}</div>
            <p class="caption">Toggle the buttons above to watch the exact same 16 pixels transform from raw RGB integers → normalized unit floats → zero-centered ImageNet z-scores → luminance scalar <code>Y = 0.299R + 0.587G + 0.114B</code>.</p>
          </div>
        </div>
      `;
      state.patchMode = "rgb";
      attachPatchModeHandlers();
    } else if (s === 2) {
      el.stageDetail.innerHTML = `
        <div class="stage-head">
          <div>
            <h2>02 · Bilinear Resampling &amp; Unit Scaling</h2>
            <p>Matrix multiplication expects fixed dimensions. The image is resampled via bilinear interpolation (weighted linear combinations of 4 neighboring pixels) to <strong>${m.crop_shape[0]}×${m.crop_shape[1]}</strong>, then scaled linearly by <strong>1/255</strong> into floating-point tensors.</p>
          </div>
          <div class="equation-box">X = (1/255) · Crop(Resize(I)) ∈ [0,1]<sup>3×224×224</sup></div>
        </div>
        <div class="lab-grid-2">
          <div class="lab-img-card">
            <img src="${v.cropped}" alt="Resized 224x224 crop" />
            <div class="lab-img-caption">Shape: [224, 224, 3] → permute → [3, 224, 224]</div>
          </div>
          <div>
            <div class="patch-mode-bar">
              <strong>Same 4×4 Patch Scaled to [0.00, 1.00]</strong>
              ${patchSwitcherHtml("unit")}
            </div>
            <div id="patchGrid" class="patch-grid">${buildPatchHtml(m.patch_4x4, "unit")}</div>
            <p class="caption">Every RGB integer is divided by 255.0 so gradients and weights operate on well-conditioned numbers around [0, 1].</p>
          </div>
        </div>
      `;
      state.patchMode = "unit";
      attachPatchModeHandlers();
    } else if (s === 3) {
      const rows = m.channel_stats.map((c) => `
        <tr>
          <td><strong>${c.channel}</strong></td>
          <td class="num">${c.raw_mean}</td>
          <td class="num">${c.raw_std}</td>
          <td class="num">${c.unit_mean}</td>
          <td class="num">${c.imagenet_mean}</td>
          <td class="num">${c.imagenet_std}</td>
        </tr>
      `).join("");
      el.stageDetail.innerHTML = `
        <div class="stage-head">
          <div>
            <h2>03 · RGB Channel Matrix Decomposition</h2>
            <p>A color image splits into three separate <strong>224×224 scalar matrices</strong> (Red, Green, Blue) stacked along axis 0. Each convolutional kernel takes a 3D dot product across all three channels simultaneously.</p>
          </div>
          <div class="equation-box">X = [ X<sub>R</sub> ; X<sub>G</sub> ; X<sub>B</sub> ] ∈ ℝ<sup>3×224×224</sup></div>
        </div>
        <div class="channels-3">
          <div class="lab-img-card"><img src="${v.channel_r}" alt="Red channel" /><div class="lab-img-caption">Red Matrix (mean ${m.channel_stats[0].raw_mean})</div></div>
          <div class="lab-img-card"><img src="${v.channel_g}" alt="Green channel" /><div class="lab-img-caption">Green Matrix (mean ${m.channel_stats[1].raw_mean})</div></div>
          <div class="lab-img-card"><img src="${v.channel_b}" alt="Blue channel" /><div class="lab-img-caption">Blue Matrix (mean ${m.channel_stats[2].raw_mean})</div></div>
        </div>
        <div class="math-table-wrap" style="margin-top:18px;">
          <table class="math-table">
            <thead>
              <tr><th>Channel</th><th class="num">Raw Mean</th><th class="num">Raw Std</th><th class="num">Unit Mean</th><th class="num">ImageNet μ</th><th class="num">ImageNet σ</th></tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    } else if (s === 4) {
      const rows = m.channel_stats.map((c) => `
        <tr>
          <td><strong>${c.channel}′</strong></td>
          <td class="num">${c.norm_min}</td>
          <td class="num">${c.norm_max}</td>
          <td class="num">${c.norm_mean}</td>
          <td class="num">${c.norm_std}</td>
        </tr>
      `).join("");
      el.stageDetail.innerHTML = `
        <div class="stage-head">
          <div>
            <h2>04 · Affine Normalization (Z-Score)</h2>
            <p>Each channel undergoes an affine transformation using ImageNet mean (<strong>μ</strong>) and standard deviation (<strong>σ</strong>). <span class="accent-teal">Teal</span> values are negative (darker than average); <span class="accent-amber">amber</span> values are positive (brighter than average).</p>
          </div>
          <div class="equation-box">X′<sub>c</sub> = (X<sub>c</sub> − μ<sub>c</sub>) / σ<sub>c</sub></div>
        </div>
        <div class="lab-grid-2">
          <div class="lab-img-card">
            <img src="${v.normalized}" alt="Normalized z-score tensor" />
            <div class="lab-img-caption">Diverging z-score map (mean of R′, G′, B′)</div>
          </div>
          <div>
            <div class="patch-mode-bar">
              <strong>Same 4×4 Patch After (X − μ) / σ</strong>
              ${patchSwitcherHtml("norm")}
            </div>
            <div id="patchGrid" class="patch-grid">${buildPatchHtml(m.patch_4x4, "norm")}</div>
            <div class="math-table-wrap" style="margin-top:16px;">
              <table class="math-table">
                <thead>
                  <tr><th>Channel</th><th class="num">Min z</th><th class="num">Max z</th><th class="num">Mean z</th><th class="num">Std z</th></tr>
                </thead>
                <tbody>${rows}</tbody>
              </table>
            </div>
          </div>
        </div>
      `;
      state.patchMode = "norm";
      attachPatchModeHandlers();
    } else if (s === 5) {
      const filtersHtml = v.stem_filters.map((f) => `
        <div class="lab-img-card">
          <img src="${f.image}" alt="Conv filter ${f.channel}" />
          <div class="lab-img-caption">Filter #${f.channel} · σ=${f.std}</div>
        </div>
      `).join("");
      el.stageDetail.innerHTML = `
        <div class="stage-head">
          <div>
            <h2>05 · ConvNeXt Stem — Patchify Matrix Multiplication</h2>
            <p>The very first layer chops the 224×224 image into a <strong>56×56 grid of 4×4×3 patches</strong> (48 floats each) and multiplies every patch by <strong>96 learned weight vectors</strong>. That converts pixels into 96 edge, color-contrast, and texture channels via pure dot products.</p>
          </div>
          <div class="equation-box">H<sub>1</sub> = LayerNorm( W<sub>96×48</sub> · p<sub>48×1</sub> + b )</div>
        </div>
        <div class="filters-grid">
          <div class="lab-img-card">
            <img src="${v.stem_mean}" alt="Mean stem activation energy" />
            <div class="lab-img-caption">Mean |act| (96 filters)</div>
          </div>
          ${filtersHtml}
        </div>
        <div class="embed-strip-box" style="margin-top:18px;margin-bottom:0;">
          <div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:6px;">
            First 8 dot-product outputs at center patch <code>(28, 28)</code> of <code>[1, 96, 56, 56]</code>:
          </div>
          <div class="mono" style="font-size:0.84rem;color:var(--teal);">
            [ ${m.stem_dot_preview.map((x) => (x >= 0 ? `+${x.toFixed(3)}` : x.toFixed(3))).join(", ")} , … ]
          </div>
        </div>
      `;
    } else if (s === 6) {
      const predRows = res.predictions.map((p) => `
        <tr>
          <td>#${p.rank} <strong>${escapeHtml(p.breed)}</strong></td>
          <td class="num">${p.w_dot_z.toFixed(3)}</td>
          <td class="num">${p.bias >= 0 ? "+" : ""}${p.bias.toFixed(3)}</td>
          <td class="num"><strong>${p.logit.toFixed(3)}</strong></td>
          <td class="num">${p.exp_shifted.toFixed(4)}</td>
          <td class="num accent-teal"><strong>${(p.single_probability * 100).toFixed(2)}%</strong></td>
        </tr>
      `).join("");
      const es = m.embedding_stats;
      el.stageDetail.innerHTML = `
        <div class="stage-head">
          <div>
            <h2>06 · Linear Classifier Matrix (W z + b) &amp; Softmax</h2>
            <p>After 33 ConvNeXt blocks and global average pooling, your pet is compressed into a single <strong>768-dimensional vector z</strong>. Multiplying the <strong>37×768</strong> classifier matrix <strong>W</strong> by <strong>z</strong> computes one dot product (similarity score) per breed, then Softmax turns those logits into probabilities summing to 100%.</p>
          </div>
          <div class="equation-box">y = W<sub>37×768</sub> z<sub>768</sub> + b<sub>37</sub>  →  p<sub>i</sub> = e<sup>y<sub>i</sub>−y<sub>max</sub></sup> / Σe<sup>y<sub>j</sub>−y<sub>max</sub></sup></div>
        </div>
        <div class="embed-strip-box">
          <div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:8px;">
            Visualized <strong>768-dim embedding vector z</strong> (<span class="accent-teal">teal &lt; 0</span> · <span class="accent-amber">amber &gt; 0</span>):
          </div>
          <img src="${v.embedding_strip}" alt="768-dimensional embedding barcode" />
          <div class="embed-stats">
            <span>dim = ${m.embedding_dim}</span>
            <span>min = ${es.min}</span>
            <span>max = ${es.max}</span>
            <span>mean = ${es.mean}</span>
            <span>‖z‖₂ = ${es.l2_norm}</span>
          </div>
        </div>
        <div class="math-table-wrap">
          <table class="math-table">
            <thead>
              <tr>
                <th>Top-5 Breed</th>
                <th class="num">w<sub>i</sub> · z</th>
                <th class="num">+ b<sub>i</sub></th>
                <th class="num">= Logit y<sub>i</sub></th>
                <th class="num">e<sup>y<sub>i</sub>−${res.softmax_shift_max.toFixed(2)}</sup></th>
                <th class="num">Softmax p<sub>i</sub></th>
              </tr>
            </thead>
            <tbody>${predRows}</tbody>
          </table>
        </div>
        <p class="caption">Shifted Softmax denominator Σ e<sup>y<sub>j</sub> − y<sub>max</sub></sup> across all 37 breeds = <strong>${res.softmax_denom_shifted.toFixed(4)}</strong> (subtracting y<sub>max</sub> = ${res.softmax_shift_max.toFixed(2)} guarantees numerical stability without changing probabilities).</p>
      `;
    } else if (s === 7) {
      const maxAbs = Math.max(...m.gradcam_alphas.map((a) => Math.abs(a.weight)), 1e-6);
      const alphaHtml = m.gradcam_alphas.map((a) => {
        const pct = (Math.abs(a.weight) / maxAbs) * 100;
        const neg = a.weight < 0 ? "neg" : "";
        return `
          <div class="alpha-row">
            <span>A<sup>${a.channel}</sup></span>
            <div class="alpha-track"><div class="alpha-fill ${neg}" style="width:${pct}%"></div></div>
            <span style="text-align:right;color:${a.weight < 0 ? "var(--amber)" : "var(--teal)"}">${a.weight >= 0 ? "+" : ""}${a.weight.toFixed(4)}</span>
          </div>
        `;
      }).join("");
      el.stageDetail.innerHTML = `
        <div class="stage-head">
          <div>
            <h2>07 · Grad-CAM — Weighted Linear Combination of Feature Maps</h2>
            <p>Grad-CAM computes how strongly the target score <strong>y<sub>c</sub></strong> (${escapeHtml(res.cam_target.breed)}) changes with each of the 768 final feature maps <strong>A<sup>k</sup></strong> (7×7), averages each gradient into a scalar weight <strong>α<sub>k</sub></strong>, and takes a <strong>linear combination</strong> clipped by ReLU to reveal where the network looked.</p>
          </div>
          <div class="equation-box">L<sub>c</sub> = ReLU( Σ<sub>k=1</sub><sup>768</sup> α<sub>k</sub> A<sup>k</sup> )</div>
        </div>
        <div class="channels-3">
          <div class="lab-img-card"><img src="${v.cropped}" alt="Input crop" /><div class="lab-img-caption">Input [224×224×3]</div></div>
          <div class="lab-img-card"><img src="${v.gradcam_heatmap}" alt="Heatmap" /><div class="lab-img-caption">Linear Combo Heatmap</div></div>
          <div class="lab-img-card"><img src="${v.gradcam_overlay}" alt="Overlay" /><div class="lab-img-caption">Overlay (${escapeHtml(res.cam_target.breed)})</div></div>
        </div>
        <div style="margin-top:20px;">
          <h3 style="font-size:0.94rem;">Top-5 Largest-Magnitude α<sub>k</sub> Weights</h3>
          <p class="caption" style="margin-bottom:8px;">Global-average-pooled gradients ∂y<sub>c</sub>/∂A<sup>k</sup> driving the heatmap (<span class="accent-teal">positive</span> supports this breed, <span class="accent-amber">negative</span> opposes it).</p>
          <div class="alpha-bars">${alphaHtml}</div>
        </div>
      `;
    }
  }

  // Boot
  checkBackend();
})();

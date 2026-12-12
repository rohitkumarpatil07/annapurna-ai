const PALETTE = [
  "#C2592B", "#2C3E50", "#157347", "#D9822B",
  "#6B4E71", "#4A6B82", "#8C5E3C", "#52606D",
];

const GRAIN_PAGE_SIZE = 36;

let selectedFile = null;
let selectedSample = null;
let lastResult = null;
let samplesList = [];
let currentCertScanId = null;
let previewObjectUrl = null;

const $ = (id) => document.getElementById(id);

function showToast(msg, duration = 3000) {
  const toast = $("toast");
  toast.textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), duration);
}

/* ==================== INITIALIZATION ==================== */
async function init() {
  bindTabs();
  bindUpload();
  bindSaveForm();
  bindModals();
  $("refreshHistoryBtn").addEventListener("click", () => loadHistory(true));

  // Load badge count only on startup so hidden History images don't clog the tunnel
  await Promise.all([loadHealth(), loadSamples(), loadHistory(false)]);
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    $("modelDot").classList.toggle("ready", data.status === "ready");
    $("modelStatusText").textContent =
      data.status === "ready"
        ? `READY · ${(data.device || "cpu").toUpperCase()} (${data.num_classes} classes)`
        : "LOADING MODEL...";
  } catch {
    $("modelStatusText").textContent = "SERVER OFFLINE";
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    samplesList = data.samples || [];
    const sel = $("sampleSelect");
    sel.innerHTML =
      `<option value="">Load sample scan...</option>` +
      samplesList.map((s) => `<option value="${s.name}">${s.name}</option>`).join("");
  } catch {}
}

/* ==================== NAVIGATION TABS ==================== */
function bindTabs() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) =>
        b.classList.toggle("active", b.dataset.tab === target)
      );
      $("tab-classify").classList.toggle("hidden", target !== "classify");
      $("tab-history").classList.toggle("hidden", target !== "history");
      $("workspace").scrollIntoView({ behavior: "smooth" });
      if (target === "history") loadHistory(true);
    });
  });

  const consoleLink = document.querySelector('a[href="#workspace"]');
  if (consoleLink) {
    consoleLink.addEventListener("click", (e) => {
      e.preventDefault();
      const classifyTab = document.querySelector('.nav-tab[data-tab="classify"]');
      if (classifyTab) classifyTab.click();
    });
  }
}

/* ==================== UPLOAD & INFERENCE ==================== */
function bindUpload() {
  const dropZone = $("dropZone");
  const fileInput = $("fileInput");

  dropZone.addEventListener("click", () => fileInput.click());
  $("changeImageBtn").addEventListener("click", () => fileInput.click());

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFileSelect(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) handleFileSelect(fileInput.files[0]);
  });

  $("sampleSelect").addEventListener("change", () => {
    const name = $("sampleSelect").value;
    if (!name) return;
    const sample = samplesList.find((s) => s.name === name);
    selectedFile = null;
    selectedSample = name;
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    showPreview(sample.url, name);
  });

  $("runInferenceBtn").addEventListener("click", runInference);
}

function handleFileSelect(file) {
  selectedFile = file;
  selectedSample = null;
  $("sampleSelect").value = "";
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  showPreview(previewObjectUrl, file.name);
}

function showPreview(url, name) {
  lastResult = null;
  $("previewImage").src = url;
  $("previewImage").classList.remove("hidden");
  $("uploadPlaceholder").classList.add("hidden");
  $("changeImageBtn").classList.remove("hidden");
  $("runInferenceBtn").disabled = false;
  $("selectedFileName").textContent = name;
  $("inferenceStatusPill").className = "pill pill-ready";
  $("inferenceStatusPill").textContent = "READY";

  $("analysisEmpty").classList.remove("hidden");
  $("analysisResults").classList.add("hidden");
  $("saveCard").classList.add("hidden");
  $("grainsCard").classList.add("hidden");
  $("inferenceTimeBadge").classList.add("hidden");
}

async function runInference() {
  if (!selectedFile && !selectedSample) return;

  const formData = new FormData();
  if (selectedFile) formData.append("file", selectedFile);
  else formData.append("sample_name", selectedSample);

  $("runInferenceBtn").disabled = true;
  $("inferenceStatusPill").className = "pill pill-blended";
  $("inferenceStatusPill").textContent = "RUNNING";
  $("analysisEmpty").classList.add("hidden");
  $("analysisResults").classList.add("hidden");
  $("analysisLoading").classList.remove("hidden");
  $("saveCard").classList.add("hidden");
  $("grainsCard").classList.add("hidden");

  try {
    const res = await fetch("/api/classify", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Inference failed");
    }
    const data = await res.json();
    lastResult = data;
    renderResults(data);
  } catch (err) {
    showToast(`Error: ${err.message}`);
    $("analysisEmpty").classList.remove("hidden");
    $("inferenceStatusPill").className = "pill pill-muted";
    $("inferenceStatusPill").textContent = "ERROR";
  } finally {
    $("analysisLoading").classList.add("hidden");
    $("runInferenceBtn").disabled = false;
  }
}

function renderResults(data) {
  $("inferenceStatusPill").className = "pill pill-pure";
  $("inferenceStatusPill").textContent = "COMPLETE";

  $("inferenceTimeBadge").textContent = `${data.inference_time_sec}s`;
  $("inferenceTimeBadge").classList.remove("hidden");

  const pill = $("purityPill");
  pill.textContent = data.status;
  pill.className = `pill ${data.status === "PURE" ? "pill-pure" : "pill-blended"}`;

  $("kpiGrains").textContent = data.total_grains;
  $("kpiDominantPct").textContent = `${data.dominant_percentage}%`;
  $("dominantVarietyText").textContent = data.dominant_variety;

  const stacked = $("stackedBar");
  const list = $("breakdownList");
  stacked.innerHTML = "";
  list.innerHTML = "";

  data.breakdown.forEach((item, idx) => {
    const color = PALETTE[idx % PALETTE.length];

    const seg = document.createElement("div");
    seg.style.width = `${item.percentage}%`;
    seg.style.background = color;
    seg.title = `${item.variety}: ${item.percentage}%`;
    stacked.appendChild(seg);

    const row = document.createElement("div");
    row.className = "breakdown-row";
    row.innerHTML = `
      <div class="variety-label">
        <span class="color-dot" style="background:${color}"></span>
        <span>${item.variety}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${item.percentage}%;background:${color}"></div>
      </div>
      <div class="variety-stats">${item.count} grains (${item.percentage}%)</div>
    `;
    list.appendChild(row);
  });

  $("varietyName").value = data.dominant_variety;
  $("analysisResults").classList.remove("hidden");
  $("saveCard").classList.remove("hidden");

  if (data.grains && data.grains.length > 0) {
    $("grainsCard").classList.remove("hidden");
    renderGrainsSection(data.grains, data.breakdown, $("grainFilters"), $("grainsGrid"));
  }
}

function renderGrainsSection(grains, breakdown, filterContainer, gridContainer) {
  let activeFilter = "ALL";
  let filtered = [];
  let renderedCount = 0;
  const lowCount = grains.filter((g) => g.low_confidence).length;

  const tileHtml = (g) => `
    <div class="grain-tile ${g.low_confidence ? "low-conf" : ""}">
      <div class="grain-img-wrap">
        <img src="${g.crop_url || ""}" loading="lazy" decoding="async" alt="Grain ${g.grain_id}" />
      </div>
      <div class="grain-meta">
        <div class="grain-class" title="${g.predicted_class}">${g.predicted_class}</div>
        <div class="grain-conf">${(g.confidence * 100).toFixed(1)}%</div>
      </div>
    </div>
  `;

  const appendNextPage = () => {
    const oldBtn = gridContainer.querySelector(".load-more-wrap");
    if (oldBtn) oldBtn.remove();

    const nextSlice = filtered.slice(renderedCount, renderedCount + GRAIN_PAGE_SIZE);
    if (nextSlice.length) {
      gridContainer.insertAdjacentHTML("beforeend", nextSlice.map(tileHtml).join(""));
      renderedCount += nextSlice.length;
    }

    const remaining = filtered.length - renderedCount;
    if (remaining > 0) {
      const wrap = document.createElement("div");
      wrap.className = "load-more-wrap";
      wrap.style.cssText = "grid-column: 1 / -1; text-align: center; padding: 14px 0 4px;";
      wrap.innerHTML = `<button type="button" class="btn btn-secondary btn-sm">Load More Grains (${remaining} remaining)</button>`;
      wrap.querySelector("button").addEventListener("click", appendNextPage);
      gridContainer.appendChild(wrap);
    }
  };

  const drawGrid = () => {
    filtered = grains.filter((g) => {
      if (activeFilter === "ALL") return true;
      if (activeFilter === "LOW") return g.low_confidence;
      return g.predicted_class === activeFilter;
    });

    renderedCount = 0;
    gridContainer.innerHTML = "";

    if (!filtered.length) {
      gridContainer.innerHTML = `<p class="card-sub">No grains match this filter.</p>`;
      return;
    }

    appendNextPage();
  };

  const pills = [
    { key: "ALL", label: `All (${grains.length})` },
    ...breakdown.map((b) => ({ key: b.variety, label: `${b.variety} (${b.count})` })),
    { key: "LOW", label: `Low confidence (${lowCount})`, warn: true },
  ];

  filterContainer.innerHTML = pills
    .map(
      (p) =>
        `<button class="filter-pill ${p.key === "ALL" ? "active" : ""} ${
          p.warn ? "warn" : ""
        }" data-key="${p.key}">${p.label}</button>`
    )
    .join("");

  filterContainer.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      filterContainer.querySelectorAll(".filter-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.key;
      drawGrid();
    });
  });

  drawGrid();
}

/* ==================== SAVE CLASSIFICATION ==================== */
function bindSaveForm() {
  $("saveForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!lastResult) return;

    const btn = $("saveScanBtn");
    btn.disabled = true;
    btn.textContent = "Saving...";

    const payload = {
      run_id: lastResult.run_id,
      filename: lastResult.filename,
      image_url: lastResult.image_url,
      product_name: $("productName").value.trim(),
      variety_name: $("varietyName").value.trim(),
      batch_no: $("batchNo").value.trim(),
      order_no: $("orderNo").value.trim(),
      status: lastResult.status,
      total_grains: lastResult.total_grains,
      dominant_variety: lastResult.dominant_variety,
      dominant_percentage: lastResult.dominant_percentage,
      breakdown: lastResult.breakdown,
      metrics: lastResult.metrics || {},
      grains: lastResult.grains,
    };

    try {
      const res = await fetch("/api/scans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error("Failed to save scan");
      const out = await res.json();
      showToast(`Saved Scan #${out.scan_id} to History & Certificates.`);
      await loadHistory(!$("tab-history").classList.contains("hidden"));
    } catch (err) {
      showToast(`Error: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Save Classification";
    }
  });
}

/* ==================== HISTORY & MODALS ==================== */
async function loadHistory(renderRows = true) {
  try {
    const res = await fetch("/api/scans");
    const data = await res.json();
    const scans = data.scans || [];
    $("historyBadge").textContent = scans.length;

    if (!renderRows) return;

    const tbody = $("historyTableBody");
    if (!scans.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-row">No saved scans yet. Run inference and save a batch.</td></tr>`;
      return;
    }

    tbody.innerHTML = scans
      .map(
        (s) => `
      <tr>
        <td class="thumb-cell"><img src="${s.thumb_url || s.image_url}" loading="lazy" decoding="async" alt="${s.filename}" /></td>
        <td>
          <strong>${s.product_name || "—"}</strong>
          <div class="card-sub">${s.variety_name || "—"}</div>
        </td>
        <td>
          <div>${s.batch_no || "—"}</div>
          <div class="card-sub">${s.order_no || "—"}</div>
        </td>
        <td>
          <strong>${s.dominant_variety}</strong>
          <div class="card-sub">${s.dominant_percentage}%</div>
        </td>
        <td><span class="pill ${s.status === "PURE" ? "pill-pure" : "pill-blended"}">${s.status}</span></td>
        <td>${s.total_grains}</td>
        <td>${s.created_at}</td>
        <td>
          <div class="action-group">
            <button class="btn btn-secondary btn-sm" data-inspect="${s.id}">Grains</button>
            <button class="btn btn-primary btn-sm" data-cert="${s.id}">Certificate</button>
            <button class="btn btn-danger btn-sm" data-delete="${s.id}">Delete</button>
          </div>
        </td>
      </tr>
    `
      )
      .join("");

    tbody.querySelectorAll("[data-inspect]").forEach((btn) =>
      btn.addEventListener("click", () => openInspectModal(btn.dataset.inspect))
    );
    tbody.querySelectorAll("[data-cert]").forEach((btn) =>
      btn.addEventListener("click", () => openCertModal(btn.dataset.cert))
    );
    tbody.querySelectorAll("[data-delete]").forEach((btn) =>
      btn.addEventListener("click", () => deleteSavedScan(btn.dataset.delete))
    );
  } catch {}
}

async function openInspectModal(scanId) {
  try {
    const res = await fetch(`/api/scans/${scanId}`);
    const scan = await res.json();
    $("modalTitle").textContent = `Scan #${scan.id} — ${scan.dominant_variety} (${scan.dominant_percentage}%)`;
    $("modalSubtitle").textContent = `${scan.product_name || scan.filename} · Batch: ${scan.batch_no || "—"} · ${scan.total_grains} grains`;
    renderGrainsSection(scan.grains || [], scan.breakdown || [], $("modalFilters"), $("modalGrainsGrid"));
    $("inspectModal").classList.remove("hidden");
  } catch {
    showToast("Could not load grain details.");
  }
}

function openCertModal(scanId) {
  currentCertScanId = scanId;
  $("certIframe").src = `/certificate/${scanId}`;
  $("certModal").classList.remove("hidden");
}

async function deleteSavedScan(scanId) {
  if (!confirm("Delete this saved classification record?")) return;
  try {
    await fetch(`/api/scans/${scanId}`, { method: "DELETE" });
    showToast("Scan deleted.");
    loadHistory(true);
  } catch {
    showToast("Could not delete scan.");
  }
}

function bindModals() {
  const closeInspect = () => $("inspectModal").classList.add("hidden");
  $("closeModalBtn").addEventListener("click", closeInspect);
  $("closeModalBackdrop").addEventListener("click", closeInspect);

  const closeCert = () => {
    $("certModal").classList.add("hidden");
    $("certIframe").src = "about:blank";
    currentCertScanId = null;
  };
  $("certBackBtn").addEventListener("click", closeCert);
  $("certCancelBtn").addEventListener("click", closeCert);
  $("closeCertBackdrop").addEventListener("click", closeCert);

  $("certPrintBtn").addEventListener("click", () => {
    const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
    if (isMobile && currentCertScanId) {
      // Mobile browsers block iframe.print(); open standalone certificate tab with auto-print
      window.open(`/certificate/${currentCertScanId}?autoprint=1`, "_blank");
      return;
    }
    const frame = $("certIframe");
    if (frame && frame.contentWindow) {
      frame.contentWindow.focus();
      frame.contentWindow.print();
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeInspect();
      closeCert();
    }
  });
}

document.addEventListener("DOMContentLoaded", init);
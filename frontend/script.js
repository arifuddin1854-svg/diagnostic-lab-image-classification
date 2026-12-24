/**
 * Axlero Diagnostic Lab — Clinical Radiography Triage Dashboard Controller (Day 18)
 * Connects frontend interface to the FastAPI DenseNet-121 inference & Grad-CAM engine.
 */

(function () {
  'use strict';

  // --- API Configuration ---
  const API_BASE_URL = (function () {
    const origin = window.location.origin;
    if (origin && origin.startsWith("http")) {
      return origin;
    }
    return "http://localhost:8000";
  })();

  // --- State ---
  const state = {
    currentFile: null,
    currentDataUrl: null,
    apiHealthy: false,
    modelMetadata: null,
    lastPrediction: null,
    lastGradcam: null,
    activeViewMode: "overlay",
    triageQueue: [],
    queuedFiles: {},
    queueFilter: "ALL",
    queueSearchTerm: "",
    operatingThreshold: 0.57,
  };

  // --- DOM Elements ---
  const el = {
    // Nav & System
    apiStatusPill: document.getElementById("apiStatusPill"),
    apiStatusDot: document.getElementById("apiStatusDot"),
    apiStatusText: document.getElementById("apiStatusText"),
    modelArchText: document.getElementById("modelArchText"),
    btnOpenMetadata: document.getElementById("btnOpenMetadata"),
    metadataModal: document.getElementById("metadataModal"),
    btnCloseMetadata: document.getElementById("btnCloseMetadata"),
    btnDismissModal: document.getElementById("btnDismissModal"),

    // Ingestion
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    dropzoneEmpty: document.getElementById("dropzoneEmpty"),
    dropzonePreview: document.getElementById("dropzonePreview"),
    imagePreview: document.getElementById("imagePreview"),
    previewFilename: document.getElementById("previewFilename"),
    btnRemoveImage: document.getElementById("btnRemoveImage"),

    // Metadata Bar
    imageMetaBar: document.getElementById("imageMetaBar"),
    metaDimensions: document.getElementById("metaDimensions"),
    metaSize: document.getElementById("metaSize"),
    metaFormat: document.getElementById("metaFormat"),

    // Sample buttons
    sampleButtons: document.querySelectorAll(".btn-sample"),

    // Action Controls
    btnDualAnalyze: document.getElementById("btnDualAnalyze"),
    btnPredictOnly: document.getElementById("btnPredictOnly"),
    btnGradcamOnly: document.getElementById("btnGradcamOnly"),
    btnClearAll: document.getElementById("btnClearAll"),
    ttaToggle: document.getElementById("ttaToggle"),
    spinnerDual: document.getElementById("spinnerDual"),

    // Results / Triage
    scanShaBadge: document.getElementById("scanShaBadge"),
    qualityBadge: document.getElementById("qualityBadge"),
    latencyBadge: document.getElementById("latencyBadge"),
    triageDecisionBox: document.getElementById("triageDecisionBox"),
    borderlineBanner: document.getElementById("borderlineBanner"),
    borderlineText: document.getElementById("borderlineText"),
    triageTitle: document.getElementById("triageTitle"),
    triageRiskTier: document.getElementById("triageRiskTier"),
    probNormalVal: document.getElementById("probNormalVal"),
    probNormalFill: document.getElementById("probNormalFill"),
    probPneumoniaVal: document.getElementById("probPneumoniaVal"),
    probPneumoniaFill: document.getElementById("probPneumoniaFill"),

    // Grad-CAM Visualizer
    tabOverlay: document.getElementById("tabOverlay"),
    tabSideBySide: document.getElementById("tabSideBySide"),
    tabHeatmap: document.getElementById("tabHeatmap"),
    tabButtons: document.querySelectorAll(".tab-btn"),
    opacitySlider: document.getElementById("opacitySlider"),
    opacityLabel: document.getElementById("opacityLabel"),
    gradcamTargetSelect: document.getElementById("gradcamTargetSelect"),
    gradcamColormapSelect: document.getElementById("gradcamColormapSelect"),

    // Live Telemetry Modal Fields
    specWeightsSource: document.getElementById("specWeightsSource"),
    specTotalInferences: document.getElementById("specTotalInferences"),
    specUrgentRate: document.getElementById("specUrgentRate"),
    specAvgLatency: document.getElementById("specAvgLatency"),
    specP95Latency: document.getElementById("specP95Latency"),
    specTtaRequests: document.getElementById("specTtaRequests"),
    specBorderlineCases: document.getElementById("specBorderlineCases"),
    specSuboptimalIqa: document.getElementById("specSuboptimalIqa"),

    // Radiologist Sign-Off Controls
    concordanceSummaryPill: document.getElementById("concordanceSummaryPill"),
    btnExportFeedbackCsv: document.getElementById("btnExportFeedbackCsv"),
    reviewerIdInput: document.getElementById("reviewerIdInput"),
    verdictSelect: document.getElementById("verdictSelect"),
    finalLabelSelect: document.getElementById("finalLabelSelect"),
    reviewerNotesInput: document.getElementById("reviewerNotesInput"),
    btnSubmitFeedback: document.getElementById("btnSubmitFeedback"),
    feedbackStatusBanner: document.getElementById("feedbackStatusBanner"),
    priorScanAuditBanner: document.getElementById("priorScanAuditBanner"),

    // Optional Session API Key Controls
    apiKeyInput: document.getElementById("apiKeyInput"),
    btnSaveApiKey: document.getElementById("btnSaveApiKey"),
    apiKeyStatusText: document.getElementById("apiKeyStatusText"),

    // PACS Window/Level Display Controls
    pacsPresetSelect: document.getElementById("pacsPresetSelect"),
    pacsBrightnessSlider: document.getElementById("pacsBrightnessSlider"),
    pacsBrightnessVal: document.getElementById("pacsBrightnessVal"),
    pacsContrastSlider: document.getElementById("pacsContrastSlider"),
    pacsContrastVal: document.getElementById("pacsContrastVal"),
    btnZoomToggle: document.getElementById("btnZoomToggle"),
    btnInvertRadiograph: document.getElementById("btnInvertRadiograph"),
    btnResetPacsWindow: document.getElementById("btnResetPacsWindow"),

    viewOverlay: document.getElementById("viewOverlay"),
    viewSideBySide: document.getElementById("viewSideBySide"),
    viewHeatmap: document.getElementById("viewHeatmap"),
    viewerPlaceholder: document.getElementById("viewerPlaceholder"),
    blendedStage: document.getElementById("blendedStage"),
    overlayBaseImage: document.getElementById("overlayBaseImage"),
    overlayHeatmapImage: document.getElementById("overlayHeatmapImage"),

    sbsOriginal: document.getElementById("sbsOriginal"),
    sbsOverlay: document.getElementById("sbsOverlay"),
    sbsHeatmap: document.getElementById("sbsHeatmap"),
    sbsHeatmapLabel: document.getElementById("sbsHeatmapLabel"),
    rawHeatmapImage: document.getElementById("rawHeatmapImage"),

    saliencyMetricsBar: document.getElementById("saliencyMetricsBar"),
    salLaterality: document.getElementById("salLaterality"),
    salZone: document.getElementById("salZone"),
    salPattern: document.getElementById("salPattern"),
    salCoverage: document.getElementById("salCoverage"),

    btnPrintReport: document.getElementById("btnPrintReport"),
    btnDownloadCaseJson: document.getElementById("btnDownloadCaseJson"),
    btnCopyTriageSummary: document.getElementById("btnCopyTriageSummary"),
    btnDownloadOverlay: document.getElementById("btnDownloadOverlay"),

    // Batch Triage Queue
    batchFileInput: document.getElementById("batchFileInput"),
    btnBatchUpload: document.getElementById("btnBatchUpload"),
    queueTotalCount: document.getElementById("queueTotalCount"),
    queueUrgentCount: document.getElementById("queueUrgentCount"),
    queueStandardCount: document.getElementById("queueStandardCount"),
    triageQueueBody: document.getElementById("triageQueueBody"),
    queueFilterButtons: document.querySelectorAll(".btn-queue-filter"),
    queueSearchInput: document.getElementById("queueSearchInput"),
    btnExportCsv: document.getElementById("btnExportCsv"),
    btnExportQueueJson: document.getElementById("btnExportQueueJson"),
    btnClearQueue: document.getElementById("btnClearQueue"),

    // Threshold Simulation Control
    thresholdSlider: document.getElementById("thresholdSlider"),
    thresholdValueDisplay: document.getElementById("thresholdValueDisplay"),
    btnThresholdSweep: document.getElementById("btnThresholdSweep"),
    thresholdSweepResults: document.getElementById("thresholdSweepResults"),
    btnResetThreshold: document.getElementById("btnResetThreshold"),
  };

  function getApiHeaders(extraHeaders) {
    const headers = Object.assign({}, extraHeaders || {});
    try {
      const apiKey = (window.sessionStorage && window.sessionStorage.getItem("axlero_api_key")) || "";
      if (apiKey.trim()) {
        headers["X-API-Key"] = apiKey.trim();
      }
    } catch (_) {
      // Ignore storage errors in restricted environments
    }
    return headers;
  }

  // =========================================================================
  // 1. Initial Setup & Health Telemetry
  // =========================================================================

  async function checkApiHealth() {
    try {
      const resp = await fetch(`${API_BASE_URL}/health`);
      if (resp.ok) {
        const data = await resp.json();
        state.apiHealthy = true;
        el.apiStatusDot.className = "status-dot online";
        el.apiStatusText.textContent = `Online (${data.compute_device.toUpperCase()})`;
        if (data.architecture) {
          el.modelArchText.textContent = data.architecture;
        }
      } else {
        throw new Error(`Health status HTTP ${resp.status}`);
      }
    } catch (err) {
      console.warn("[Frontend] API Health Check Failed:", err);
      state.apiHealthy = false;
      el.apiStatusDot.className = "status-dot offline";
      el.apiStatusText.textContent = "API Offline";
    }
  }

  async function fetchModelMetadata() {
    try {
      const resp = await fetch(`${API_BASE_URL}/metadata`);
      if (resp.ok) {
        state.modelMetadata = await resp.json();
        if (el.specWeightsSource && state.modelMetadata.weights_source) {
          el.specWeightsSource.textContent = state.modelMetadata.weights_source;
        }
      }
    } catch (err) {
      console.warn("[Frontend] Failed to fetch model metadata:", err);
    }
  }

  async function fetchLiveMetrics() {
    try {
      const resp = await fetch(`${API_BASE_URL}/metrics`);
      if (!resp.ok) return;
      const m = await resp.json();
      if (el.specTotalInferences) el.specTotalInferences.textContent = String(m.total_inferences);
      if (el.specUrgentRate) el.specUrgentRate.textContent = `${m.urgent_triage_rate_pct}%`;
      if (el.specAvgLatency) el.specAvgLatency.textContent = `${m.avg_latency_ms} ms`;
      if (el.specP95Latency) el.specP95Latency.textContent = `${m.p95_latency_ms ?? 0} ms`;
      if (el.specTtaRequests) el.specTtaRequests.textContent = String(m.tta_requests ?? 0);
      if (el.specBorderlineCases) el.specBorderlineCases.textContent = String(m.borderline_flagged ?? 0);
      if (el.specSuboptimalIqa) el.specSuboptimalIqa.textContent = String(m.suboptimal_quality_count);
    } catch (err) {
      console.warn("[Frontend] Failed to fetch live metrics:", err);
    }
  }

  // =========================================================================
  // 2. Image Ingestion, Drag-and-Drop & Preview
  // =========================================================================

  function enableActionButtons(enable) {
    el.btnDualAnalyze.disabled = !enable;
    el.btnPredictOnly.disabled = !enable;
    el.btnGradcamOnly.disabled = !enable;
    if (el.btnThresholdSweep) el.btnThresholdSweep.disabled = !enable;
  }

  function handleImageFile(file) {
    if (!file) return;

    // Validate type (including TIFF / 16-bit PNG chest radiographs)
    const validTypes = ["image/jpeg", "image/png", "image/webp", "image/jpg", "image/tiff"];
    const lowerName = (file.name || "").toLowerCase();
    const hasTiffExt = lowerName.endsWith(".tif") || lowerName.endsWith(".tiff");
    if (!validTypes.includes(file.type) && !hasTiffExt) {
      alert("Unsupported image format. Please select a valid JPEG, PNG, TIFF, or WebP chest radiograph.");
      return;
    }

    // Validate size (15 MB)
    if (file.size > 15 * 1024 * 1024) {
      alert("File exceeds maximum allowed size of 15 MB.");
      return;
    }

    state.currentFile = file;

    const reader = new FileReader();
    reader.onload = function (e) {
      state.currentDataUrl = e.target.result;
      displayImagePreview(file.name, file.size, file.type, state.currentDataUrl);
      enableActionButtons(true);
    };
    reader.readAsDataURL(file);
  }

  function displayImagePreview(name, sizeBytes, mimeType, dataUrl) {
    el.imagePreview.src = dataUrl;
    el.previewFilename.textContent = name;
    el.dropzoneEmpty.classList.add("hidden");
    el.dropzonePreview.classList.remove("hidden");

    // Compute dimensions
    const tempImg = new Image();
    tempImg.onload = function () {
      el.metaDimensions.textContent = `${tempImg.naturalWidth} \u00d7 ${tempImg.naturalHeight} px`;
      el.metaSize.textContent = `${(sizeBytes / 1024).toFixed(1)} KB`;
      el.metaFormat.textContent = mimeType.replace("image/", "").toUpperCase();
      el.imageMetaBar.classList.remove("hidden");
    };
    tempImg.src = dataUrl;

    // Set base image on Grad-CAM views
    el.overlayBaseImage.src = dataUrl;
    el.sbsOriginal.src = dataUrl;
  }

  function clearActiveImage() {
    state.currentFile = null;
    state.currentDataUrl = null;
    state.lastPrediction = null;
    state.lastGradcam = null;

    el.fileInput.value = "";
    el.imagePreview.src = "";
    el.overlayBaseImage.src = "";
    el.overlayHeatmapImage.src = "";
    el.sbsOriginal.src = "";
    el.sbsOverlay.src = "";
    el.sbsHeatmap.src = "";
    el.rawHeatmapImage.src = "";

    el.dropzonePreview.classList.add("hidden");
    el.dropzoneEmpty.classList.remove("hidden");
    el.imageMetaBar.classList.add("hidden");

    enableActionButtons(false);
    resetTriageDisplay();
    resetGradcamDisplay();
  }

  function resetTriageDisplay() {
    el.triageDecisionBox.className = "triage-decision-box neutral";
    el.triageTitle.textContent = "Awaiting Radiograph Analysis";
    el.triageRiskTier.textContent = "Upload or select a chest X-ray to initiate DenseNet-121 inference";
    el.probNormalVal.textContent = "--%";
    el.probNormalFill.style.width = "0%";
    el.probPneumoniaVal.textContent = "--%";
    el.probPneumoniaFill.style.width = "0%";
    el.latencyBadge.textContent = "Latency: -- ms";
    if (el.scanShaBadge) {
      el.scanShaBadge.classList.add("hidden");
      el.scanShaBadge.textContent = "SHA: --";
      el.scanShaBadge.title = "Full SHA-256 scan fingerprint";
    }
    if (el.qualityBadge) {
      el.qualityBadge.className = "quality-badge hidden";
      el.qualityBadge.textContent = "Quality: --";
    }
    if (el.borderlineBanner) {
      el.borderlineBanner.classList.add("hidden");
    }
    if (el.btnDownloadCaseJson) {
      el.btnDownloadCaseJson.disabled = true;
    }
    if (el.btnCopyTriageSummary) {
      el.btnCopyTriageSummary.disabled = true;
    }
    if (el.btnSubmitFeedback) {
      el.btnSubmitFeedback.disabled = true;
    }
    if (el.feedbackStatusBanner) {
      el.feedbackStatusBanner.classList.add("hidden");
    }
    if (el.priorScanAuditBanner) {
      el.priorScanAuditBanner.classList.add("hidden");
      el.priorScanAuditBanner.textContent = "";
    }
    if (el.thresholdSweepResults) {
      el.thresholdSweepResults.classList.add("hidden");
      el.thresholdSweepResults.innerHTML = "";
    }
  }

  function resetGradcamDisplay() {
    el.viewerPlaceholder.classList.remove("hidden");
    el.blendedStage.classList.add("hidden");
    el.btnDownloadOverlay.disabled = true;
    if (el.saliencyMetricsBar) {
      el.saliencyMetricsBar.classList.add("hidden");
    }
  }

  // =========================================================================
  // 3. Quick-Load Clinical Cohort Samples
  // =========================================================================

  async function loadSampleRadiograph(filename) {
    try {
      // Look in local sample_images directory
      const sampleUrl = `sample_images/${filename}`;
      const response = await fetch(sampleUrl);
      if (!response.ok) {
        throw new Error(`Failed to load sample image: HTTP ${response.status}`);
      }
      const blob = await response.blob();
      const file = new File([blob], filename, { type: blob.type || "image/jpeg" });
      handleImageFile(file);
    } catch (err) {
      console.error("[Frontend] Sample load error:", err);
      alert(`Could not load sample radiograph: ${err.message}`);
    }
  }

  // =========================================================================
  // 4. API Invocation: /predict and /gradcam
  // =========================================================================

  async function runPredict() {
    if (!state.currentFile) return null;

    const formData = new FormData();
    formData.append("file", state.currentFile);

    try {
      const ttaEnabled = Boolean(el.ttaToggle && el.ttaToggle.checked);
      const qs = new URLSearchParams({
        threshold: state.operatingThreshold.toFixed(2),
        tta: ttaEnabled ? "true" : "false",
      });
      const resp = await fetch(`${API_BASE_URL}/predict?${qs.toString()}`, {
        method: "POST",
        headers: getApiHeaders(),
        body: formData,
      });

      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || `Predict failed with status ${resp.status}`);
      }

      const data = await resp.json();
      state.lastPrediction = data;
      renderPrediction(data);
      return data;
    } catch (err) {
      console.error("[Frontend] Predict error:", err);
      alert(`Classification Error: ${err.message}`);
      return null;
    }
  }

  function renderPrediction(data) {
    el.latencyBadge.textContent = `Latency: ${data.inference_time_ms} ms`;
    if (el.scanShaBadge && data.scan_sha256) {
      el.scanShaBadge.textContent = `SHA: ${data.scan_sha256.slice(0, 12)}`;
      el.scanShaBadge.title = `SHA-256: ${data.scan_sha256}`;
      el.scanShaBadge.classList.remove("hidden");
    }
    if (el.qualityBadge && data.quality_assessment) {
      const qa = data.quality_assessment;
      if (qa.quality_status === "OPTIMAL") {
        el.qualityBadge.className = "quality-badge optimal";
        el.qualityBadge.textContent = `Quality: OPTIMAL (Contrast ${qa.std_contrast})`;
      } else {
        el.qualityBadge.className = "quality-badge suboptimal";
        el.qualityBadge.textContent = `Quality: ${qa.warnings.join(", ")}`;
      }
    }

    const isPneumonia = data.prediction === "PNEUMONIA";
    const ttaSuffix = data.tta_applied
      ? ` \u2022 TTA Spread: ${(Number(data.tta_pneumonia_spread || 0) * 100).toFixed(1)}%`
      : "";
    if (isPneumonia) {
      el.triageDecisionBox.className = "triage-decision-box pneumonia";
      el.triageTitle.textContent = "PNEUMONIA DETECTED";
      el.triageRiskTier.textContent = `${data.risk_tier} \u2022 Calibrated Confidence: ${data.confidence_percentage}${ttaSuffix}`;
    } else {
      el.triageDecisionBox.className = "triage-decision-box normal";
      el.triageTitle.textContent = "NORMAL / NO INFILTRATE";
      el.triageRiskTier.textContent = `${data.risk_tier} \u2022 Calibrated Confidence: ${data.confidence_percentage}${ttaSuffix}`;
    }

    // Probability Bars
    const pNorm = (data.probabilities.NORMAL * 100).toFixed(1);
    const pPneu = (data.probabilities.PNEUMONIA * 100).toFixed(1);

    el.probNormalVal.textContent = `${pNorm}%`;
    el.probNormalFill.style.width = `${pNorm}%`;

    el.probPneumoniaVal.textContent = `${pPneu}%`;
    el.probPneumoniaFill.style.width = `${pPneu}%`;

    if (el.borderlineBanner && el.borderlineText) {
      if (data.borderline_flag) {
        el.borderlineText.textContent = data.clinical_advisory || "Probability near decision boundary; double-read recommended.";
        el.borderlineBanner.classList.remove("hidden");
      } else {
        el.borderlineBanner.classList.add("hidden");
      }
    }
    if (el.btnDownloadCaseJson) {
      el.btnDownloadCaseJson.disabled = false;
    }
    if (el.btnCopyTriageSummary) {
      el.btnCopyTriageSummary.disabled = false;
    }
    if (el.btnSubmitFeedback) {
      el.btnSubmitFeedback.disabled = false;
    }
    if (el.finalLabelSelect) {
      el.finalLabelSelect.value = data.prediction;
    }
    if (el.feedbackStatusBanner) {
      el.feedbackStatusBanner.classList.add("hidden");
    }

    if (data.scan_sha256) {
      checkPriorScanAudit(data.scan_sha256);
    }

    addToTriageQueue(data, state.currentFile);
  }

  async function checkPriorScanAudit(scanSha256) {
    if (!el.priorScanAuditBanner || !scanSha256) return;
    try {
      const resp = await fetch(`${API_BASE_URL}/audit/feedback?scan_sha256=${encodeURIComponent(scanSha256)}`);
      if (!resp.ok) return;
      const summary = await resp.json();
      if (summary.total_reviews > 0 && summary.recent_reviews && summary.recent_reviews.length > 0) {
        const latest = summary.recent_reviews[0];
        el.priorScanAuditBanner.textContent =
          `Prior Audit History (${summary.total_reviews} review(s)): Latest ${latest.clinician_verdict} -> ${latest.final_clinical_label} by ${latest.reviewer_id}`;
        el.priorScanAuditBanner.classList.remove("hidden");
      } else {
        el.priorScanAuditBanner.classList.add("hidden");
      }
    } catch (err) {
      console.warn("[Frontend] Prior scan audit lookup failed:", err);
    }
  }

  function addToTriageQueue(item, sourceFile) {
    const queueKey = `${item.filename}::${item.scan_sha256 || Date.now()}`;
    if (sourceFile) {
      state.queuedFiles[queueKey] = sourceFile;
    }
    state.triageQueue.push({
      queue_key: queueKey,
      timestamp: new Date().toISOString(),
      filename: item.filename,
      scan_sha256: item.scan_sha256 || "",
      prediction: item.prediction,
      risk_tier: item.risk_tier,
      prob_pneumonia: item.probabilities.PNEUMONIA,
      prob_normal: item.probabilities.NORMAL,
      calibrated_threshold: item.calibrated_threshold,
      tta_applied: Boolean(item.tta_applied),
      tta_pneumonia_spread: Number(item.tta_pneumonia_spread || 0),
      inference_time_ms: item.inference_time_ms,
    });
    // Sort urgent PNEUMONIA cases first by descending pneumonia probability
    state.triageQueue.sort((a, b) => {
      if (a.prediction !== b.prediction) {
        return a.prediction === "PNEUMONIA" ? -1 : 1;
      }
      return b.prob_pneumonia - a.prob_pneumonia;
    });
    renderTriageQueue();
  }

  function renderTriageQueue() {
    const queue = state.triageQueue;
    const urgentCount = queue.filter(q => q.prediction === "PNEUMONIA").length;
    const standardCount = queue.length - urgentCount;

    if (el.queueTotalCount) el.queueTotalCount.textContent = String(queue.length);
    if (el.queueUrgentCount) el.queueUrgentCount.textContent = String(urgentCount);
    if (el.queueStandardCount) el.queueStandardCount.textContent = String(standardCount);
    if (el.btnExportCsv) el.btnExportCsv.disabled = queue.length === 0;
    if (el.btnExportQueueJson) el.btnExportQueueJson.disabled = queue.length === 0;
    if (el.btnClearQueue) el.btnClearQueue.disabled = queue.length === 0;

    if (!el.triageQueueBody) return;
    if (queue.length === 0) {
      el.triageQueueBody.innerHTML = `<tr class="queue-empty-row"><td colspan="4">No radiographs logged in this session yet.</td></tr>`;
      return;
    }

    const searchTerm = (state.queueSearchTerm || "").trim().toLowerCase();
    const filteredQueue = queue.filter(row => {
      const matchesTier = state.queueFilter === "ALL" || row.prediction === state.queueFilter;
      if (!matchesTier) return false;
      if (!searchTerm) return true;
      const fname = String(row.filename || "").toLowerCase();
      const sha = String(row.scan_sha256 || "").toLowerCase();
      return fname.includes(searchTerm) || sha.includes(searchTerm);
    });

    if (filteredQueue.length === 0) {
      el.triageQueueBody.innerHTML = `<tr class="queue-empty-row"><td colspan="4">No radiographs match the active filter or search term.</td></tr>`;
      return;
    }

    el.triageQueueBody.innerHTML = filteredQueue.map(row => {
      const badgeCls = row.prediction === "PNEUMONIA" ? "pneumonia" : "normal";
      const pPct = (row.prob_pneumonia * 100).toFixed(1);
      const hasFile = Boolean(state.queuedFiles[row.queue_key]);
      const rowCls = hasFile ? "queue-row clickable" : "queue-row";
      const hashTitle = row.scan_sha256 ? ` (SHA256: ${row.scan_sha256.slice(0, 12)})` : "";
      const ttaTitle = row.tta_applied ? ` | TTA Spread: ${(Number(row.tta_pneumonia_spread || 0) * 100).toFixed(1)}%` : "";
      const ttaMark = row.tta_applied ? " [TTA]" : "";
      return `<tr class="${rowCls}" data-queue-key="${row.queue_key}">
        <td title="${row.filename}${hashTitle}${ttaTitle}">${row.filename}${ttaMark}</td>
        <td><span class="queue-badge ${badgeCls}">${row.prediction}</span></td>
        <td>${pPct}%</td>
        <td>${row.inference_time_ms} ms</td>
      </tr>`;
    }).join("");

    // Click queue row to jump directly to radiograph preview & Grad-CAM inspection
    el.triageQueueBody.querySelectorAll("tr.queue-row.clickable").forEach(tr => {
      tr.addEventListener("click", () => {
        const key = tr.dataset.queueKey;
        const cachedFile = state.queuedFiles[key];
        if (cachedFile) {
          handleImageFile(cachedFile);
          setTimeout(() => runDualAnalysis(), 60);
        }
      });
    });
  }

  async function runBatchTriage(fileList) {
    if (!fileList || fileList.length === 0) return;
    if (fileList.length > 20) {
      alert("Maximum 20 radiographs allowed per batch upload.");
      return;
    }

    const fileArr = Array.from(fileList);
    const fileMap = {};
    const formData = new FormData();
    fileArr.forEach(f => {
      formData.append("files", f);
      fileMap[f.name] = f;
    });

    el.btnBatchUpload.disabled = true;
    try {
      const ttaEnabled = Boolean(el.ttaToggle && el.ttaToggle.checked);
      const qs = new URLSearchParams({
        threshold: state.operatingThreshold.toFixed(2),
        tta: ttaEnabled ? "true" : "false",
      });
      const resp = await fetch(`${API_BASE_URL}/predict/batch?${qs.toString()}`, {
        method: "POST",
        headers: getApiHeaders(),
        body: formData,
      });
      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || `Batch triage failed (${resp.status})`);
      }
      const batchData = await resp.json();
      batchData.results.forEach(item => addToTriageQueue(item, fileMap[item.filename]));
      if (batchData.errors && batchData.errors.length > 0) {
        const errNames = batchData.errors.map(e => `${e.filename}: ${e.error}`).join("\n");
        alert(`Batch completed with ${batchData.failed_count} skipped file(s):\n${errNames}`);
      }
    } catch (err) {
      console.error("[Frontend] Batch triage error:", err);
      alert(`Batch Triage Error: ${err.message}`);
    } finally {
      el.btnBatchUpload.disabled = false;
      el.batchFileInput.value = "";
    }
  }

  function exportQueueCsv() {
    if (state.triageQueue.length === 0) return;
    const headers = [
      "timestamp",
      "filename",
      "scan_sha256",
      "prediction",
      "risk_tier",
      "prob_pneumonia",
      "prob_normal",
      "calibrated_threshold",
      "tta_applied",
      "tta_pneumonia_spread",
      "inference_time_ms",
    ];
    const rows = state.triageQueue.map(r => [
      r.timestamp,
      `"${String(r.filename).replace(/"/g, '""')}"`,
      r.scan_sha256 || "",
      r.prediction,
      `"${r.risk_tier}"`,
      r.prob_pneumonia,
      r.prob_normal,
      r.calibrated_threshold,
      Boolean(r.tta_applied),
      Number(r.tta_pneumonia_spread || 0).toFixed(4),
      r.inference_time_ms,
    ].join(","));
    const csvContent = [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `axlero_triage_queue_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function exportQueueJson() {
    if (state.triageQueue.length === 0) return;
    const urgentCount = state.triageQueue.filter(q => q.prediction === "PNEUMONIA").length;
    const payload = {
      exported_at: new Date().toISOString(),
      total_cases: state.triageQueue.length,
      urgent_pneumonia_count: urgentCount,
      standard_triage_count: state.triageQueue.length - urgentCount,
      queue: state.triageQueue,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `axlero_triage_queue_${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  async function runGradcam() {
    if (!state.currentFile) return null;

    const formData = new FormData();
    formData.append("file", state.currentFile);

    const ttaEnabled = Boolean(el.ttaToggle && el.ttaToggle.checked);
    const params = new URLSearchParams({
      threshold: state.operatingThreshold.toFixed(2),
      tta: ttaEnabled ? "true" : "false",
    });
    if (el.gradcamTargetSelect && el.gradcamTargetSelect.value) {
      params.set("target_class", el.gradcamTargetSelect.value);
    }
    if (el.gradcamColormapSelect && el.gradcamColormapSelect.value) {
      params.set("colormap", el.gradcamColormapSelect.value);
    }
    const qs = params.toString();
    const url = qs ? `${API_BASE_URL}/gradcam?${qs}` : `${API_BASE_URL}/gradcam`;

    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: getApiHeaders(),
        body: formData,
      });

      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || `Grad-CAM failed with status ${resp.status}`);
      }

      const data = await resp.json();
      state.lastGradcam = data;
      renderGradcam(data);
      return data;
    } catch (err) {
      console.error("[Frontend] Grad-CAM error:", err);
      alert(`Explainability Error: ${err.message}`);
      return null;
    }
  }

  function renderGradcam(data) {
    el.viewerPlaceholder.classList.add("hidden");
    el.blendedStage.classList.remove("hidden");

    // Populate Overlay View
    el.overlayHeatmapImage.src = data.heatmap_base64;
    el.overlayHeatmapImage.style.opacity = (el.opacitySlider.value / 100).toString();

    // Populate Side-by-Side View
    el.sbsOverlay.src = data.overlay_base64;
    el.sbsHeatmap.src = data.heatmap_base64;
    if (el.sbsHeatmapLabel) {
      el.sbsHeatmapLabel.textContent = `Activation Map (${String(data.colormap || "jet").toUpperCase()})`;
    }

    // Populate Standalone View
    el.rawHeatmapImage.src = data.heatmap_base64;

    // Populate Quantitative Saliency Localization Telemetry
    if (el.saliencyMetricsBar && data.saliency_metrics) {
      const sm = data.saliency_metrics;
      if (el.salLaterality) el.salLaterality.textContent = `${sm.laterality} (R:${sm.right_lung_share_pct}% / L:${sm.left_lung_share_pct}%)`;
      if (el.salZone) el.salZone.textContent = sm.vertical_zone;
      if (el.salPattern) el.salPattern.textContent = sm.focus_pattern;
      if (el.salCoverage) el.salCoverage.textContent = `${sm.hotspot_coverage_pct}%`;
      el.saliencyMetricsBar.classList.remove("hidden");
    }

    // Enable Download
    el.btnDownloadOverlay.disabled = false;
  }

  async function runDualAnalysis() {
    if (!state.currentFile) return;

    el.btnDualAnalyze.disabled = true;
    el.spinnerDual.classList.remove("hidden");

    try {
      // Execute predict and gradcam in parallel
      await Promise.all([runPredict(), runGradcam()]);
    } finally {
      el.btnDualAnalyze.disabled = false;
      el.spinnerDual.classList.add("hidden");
    }
  }

  // =========================================================================
  // 5. View Mode Switching & Opacity Control
  // =========================================================================

  function setViewMode(mode) {
    state.activeViewMode = mode;

    el.tabButtons.forEach(btn => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });

    el.viewOverlay.classList.toggle("hidden", mode !== "overlay");
    el.viewSideBySide.classList.toggle("hidden", mode !== "sideBySide");
    el.viewHeatmap.classList.toggle("hidden", mode !== "heatmap");

    // Hide only the opacity slider group outside overlay mode; keep target class selector active
    el.opacitySlider.parentElement.style.display = (mode === "overlay") ? "flex" : "none";
  }

  // =========================================================================
  // 6. Event Listeners Setup
  // =========================================================================

  function initEventListeners() {
    // Dropzone click
    el.dropzone.addEventListener("click", (e) => {
      if (e.target.closest("#btnRemoveImage")) return;
      el.fileInput.click();
    });

    el.fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleImageFile(e.target.files[0]);
      }
    });

    // Drag-and-drop
    ["dragenter", "dragover"].forEach(name => {
      el.dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        e.stopPropagation();
        el.dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach(name => {
      el.dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        e.stopPropagation();
        el.dropzone.classList.remove("dragover");
      });
    });

    el.dropzone.addEventListener("drop", (e) => {
      const dt = e.dataTransfer;
      if (dt && dt.files && dt.files[0]) {
        handleImageFile(dt.files[0]);
      }
    });

    // Remove image
    el.btnRemoveImage.addEventListener("click", (e) => {
      e.stopPropagation();
      clearActiveImage();
    });

    el.btnClearAll.addEventListener("click", clearActiveImage);

    // Sample buttons
    el.sampleButtons.forEach(btn => {
      btn.addEventListener("click", () => {
        const sampleFile = btn.dataset.sample;
        if (sampleFile) loadSampleRadiograph(sampleFile);
      });
    });

    // Action buttons
    el.btnDualAnalyze.addEventListener("click", runDualAnalysis);
    el.btnPredictOnly.addEventListener("click", async () => {
      el.btnPredictOnly.disabled = true;
      try { await runPredict(); }
      finally { el.btnPredictOnly.disabled = false; }
    });
    el.btnGradcamOnly.addEventListener("click", async () => {
      el.btnGradcamOnly.disabled = true;
      try { await runGradcam(); }
      finally { el.btnGradcamOnly.disabled = false; }
    });

    // Opacity Slider
    el.opacitySlider.addEventListener("input", (e) => {
      const val = e.target.value;
      el.opacityLabel.textContent = `${val}%`;
      el.overlayHeatmapImage.style.opacity = (val / 100).toString();
    });

    // Tab buttons
    el.tabButtons.forEach(btn => {
      btn.addEventListener("click", () => {
        setViewMode(btn.dataset.mode);
      });
    });

    // Counterfactual target class override, colormap & TTA live re-run
    if (el.gradcamTargetSelect) {
      el.gradcamTargetSelect.addEventListener("change", () => {
        if (state.currentFile && state.lastGradcam) {
          runGradcam();
        }
      });
    }
    if (el.gradcamColormapSelect) {
      el.gradcamColormapSelect.addEventListener("change", () => {
        if (state.currentFile && state.lastGradcam) {
          runGradcam();
        }
      });
    }
    if (el.ttaToggle) {
      el.ttaToggle.addEventListener("change", () => {
        if (state.currentFile && state.lastPrediction) {
          runDualAnalysis();
        }
      });
    }

    // Metadata Modal + live telemetry refresh
    el.btnOpenMetadata.addEventListener("click", () => {
      fetchModelMetadata();
      fetchLiveMetrics();
      el.metadataModal.classList.remove("hidden");
    });
    [el.btnCloseMetadata, el.btnDismissModal].forEach(btn => {
      btn.addEventListener("click", () => {
        el.metadataModal.classList.add("hidden");
      });
    });
    el.metadataModal.addEventListener("click", (e) => {
      if (e.target === el.metadataModal) {
        el.metadataModal.classList.add("hidden");
      }
    });

    // Print & Download
    el.btnPrintReport.addEventListener("click", () => {
      window.print();
    });

    el.btnDownloadOverlay.addEventListener("click", () => {
      if (!state.lastGradcam || !state.lastGradcam.overlay_base64) return;
      const link = document.createElement("a");
      link.download = `gradcam_overlay_${state.currentFile ? state.currentFile.name : 'xray'}.png`;
      link.href = state.lastGradcam.overlay_base64;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    });

    if (el.btnCopyTriageSummary) {
      el.btnCopyTriageSummary.addEventListener("click", async () => {
        const pred = state.lastPrediction;
        if (!pred) return;
        const sm = state.lastGradcam && state.lastGradcam.saliency_metrics;
        const saliencyLine = sm
          ? `Grad-CAM Region: ${sm.laterality}, ${sm.vertical_zone}, ${sm.focus_pattern} (${sm.hotspot_coverage_pct}% coverage)`
          : "Grad-CAM Region: Not run";
        const noteText = [
          "AXLERO DIAGNOSTIC LAB — RADIOLOGY TRIAGE NOTE (RESEARCH PROTOTYPE)",
          `Scan File: ${pred.filename || "uploaded_xray"}`,
          `SHA-256: ${pred.scan_sha256 || "N/A"}`,
          `AI Decision: ${pred.prediction} (${pred.risk_tier})`,
          `Probabilities: PNEUMONIA ${(pred.probabilities.PNEUMONIA * 100).toFixed(1)}% | NORMAL ${(pred.probabilities.NORMAL * 100).toFixed(1)}%`,
          `Cutoff: p >= ${pred.calibrated_threshold} | TTA: ${pred.tta_applied ? "2-View Flip" : "Single-Pass"} | Borderline: ${pred.borderline_flag ? "YES" : "NO"}`,
          saliencyLine,
        ].join("\n");
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(noteText);
          }
          const labelSpan = el.btnCopyTriageSummary.querySelector("span");
          if (labelSpan) {
            labelSpan.textContent = "Copied!";
            setTimeout(() => { labelSpan.textContent = "Copy Triage Note"; }, 1800);
          }
        } catch (err) {
          console.warn("[Frontend] Clipboard copy failed:", err);
        }
      });
    }

    if (el.btnDownloadCaseJson) {
      el.btnDownloadCaseJson.addEventListener("click", async () => {
        if (!state.lastPrediction) return;
        let payload = null;
        if (state.currentFile) {
          el.btnDownloadCaseJson.disabled = true;
          try {
            const formData = new FormData();
            formData.append("file", state.currentFile);
            const ttaEnabled = Boolean(el.ttaToggle && el.ttaToggle.checked);
            const alphaVal = el.opacitySlider ? (Number(el.opacitySlider.value) / 100).toFixed(2) : "0.45";
            const params = new URLSearchParams({
              threshold: state.operatingThreshold.toFixed(2),
              tta: ttaEnabled ? "true" : "false",
              alpha: alphaVal,
            });
            if (el.gradcamTargetSelect && el.gradcamTargetSelect.value) {
              params.set("target_class", el.gradcamTargetSelect.value);
            }
            if (el.gradcamColormapSelect && el.gradcamColormapSelect.value) {
              params.set("colormap", el.gradcamColormapSelect.value);
            }
            const resp = await fetch(`${API_BASE_URL}/report/clinical?${params.toString()}`, {
              method: "POST",
              headers: getApiHeaders(),
              body: formData,
            });
            if (resp.ok) {
              payload = await resp.json();
            }
          } catch (err) {
            console.warn("[Frontend] Backend /report/clinical unavailable, using client audit fallback:", err);
          } finally {
            el.btnDownloadCaseJson.disabled = false;
          }
        }
        if (!payload) {
          payload = {
            generated_at: new Date().toISOString(),
            triage_decision: state.lastPrediction,
            explainability_summary: state.lastGradcam ? {
              target_class_explained: state.lastGradcam.target_class_explained,
              blend_alpha: state.lastGradcam.blend_alpha,
              saliency_metrics: state.lastGradcam.saliency_metrics || null,
              inference_time_ms: state.lastGradcam.inference_time_ms,
            } : null,
          };
        }
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `clinical_audit_${state.lastPrediction.filename || 'case'}.json`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
      });
    }

    // Batch Triage & CSV Export
    if (el.btnBatchUpload && el.batchFileInput) {
      el.btnBatchUpload.addEventListener("click", () => el.batchFileInput.click());
      el.batchFileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files.length > 0) {
          runBatchTriage(e.target.files);
        }
      });
    }
    if (el.btnExportCsv) {
      el.btnExportCsv.addEventListener("click", exportQueueCsv);
    }
    if (el.btnExportQueueJson) {
      el.btnExportQueueJson.addEventListener("click", exportQueueJson);
    }
    if (el.queueFilterButtons && el.queueFilterButtons.length > 0) {
      el.queueFilterButtons.forEach(btn => {
        btn.addEventListener("click", () => {
          state.queueFilter = btn.dataset.filter || "ALL";
          el.queueFilterButtons.forEach(b => b.classList.toggle("active", b === btn));
          renderTriageQueue();
        });
      });
    }
    if (el.queueSearchInput) {
      el.queueSearchInput.addEventListener("input", (e) => {
        state.queueSearchTerm = e.target.value || "";
        renderTriageQueue();
      });
    }
    if (el.btnClearQueue) {
      el.btnClearQueue.addEventListener("click", () => {
        state.triageQueue = [];
        state.queuedFiles = {};
        renderTriageQueue();
      });
    }

    // Interactive operating threshold slider
    function updateThresholdDisplay(valInt) {
      const th = Number(valInt) / 100.0;
      state.operatingThreshold = th;
      if (el.thresholdValueDisplay) {
        const isLocked = Math.abs(th - 0.57) < 0.005;
        el.thresholdValueDisplay.classList.toggle("custom", !isLocked);
        el.thresholdValueDisplay.textContent = isLocked
          ? `p \u2265 ${th.toFixed(2)} (Locked Calibrated)`
          : `p \u2265 ${th.toFixed(2)} (Custom Simulation)`;
      }
    }

    if (el.thresholdSlider) {
      el.thresholdSlider.addEventListener("input", (e) => {
        updateThresholdDisplay(e.target.value);
      });
      el.thresholdSlider.addEventListener("change", () => {
        if (state.currentFile && state.lastPrediction) {
          runDualAnalysis();
        }
      });
    }

    if (el.btnResetThreshold && el.thresholdSlider) {
      el.btnResetThreshold.addEventListener("click", () => {
        el.thresholdSlider.value = "57";
        updateThresholdDisplay(57);
        if (state.currentFile && state.lastPrediction) {
          runDualAnalysis();
        }
      });
    }

    if (el.btnThresholdSweep) {
      el.btnThresholdSweep.addEventListener("click", async () => {
        if (!state.currentFile || !el.thresholdSweepResults) return;
        const formData = new FormData();
        formData.append("file", state.currentFile);
        const ttaEnabled = Boolean(el.ttaToggle && el.ttaToggle.checked);
        const qs = new URLSearchParams({
          thresholds: "0.45,0.57,0.70,0.85",
          tta: ttaEnabled ? "true" : "false",
        });
        el.btnThresholdSweep.disabled = true;
        try {
          const resp = await fetch(`${API_BASE_URL}/predict/sensitivity?${qs.toString()}`, {
            method: "POST",
            headers: getApiHeaders(),
            body: formData,
          });
          if (!resp.ok) {
            const errJson = await resp.json().catch(() => ({}));
            throw new Error(errJson.detail || `Sensitivity sweep failed (${resp.status})`);
          }
          const data = await resp.json();
          el.thresholdSweepResults.innerHTML = (data.sweep || []).map(pt => {
            const cls = pt.prediction === "PNEUMONIA" ? "pneumonia" : "normal";
            const tag = pt.borderline_flag ? " (Borderline)" : "";
            return `<span class="sweep-chip ${cls}">p\u2265${Number(pt.threshold).toFixed(2)}: ${pt.prediction}${tag}</span>`;
          }).join("");
          el.thresholdSweepResults.classList.remove("hidden");
        } catch (err) {
          console.error("[Frontend] Sensitivity sweep error:", err);
          alert(`Sensitivity Sweep Error: ${err.message}`);
        } finally {
          el.btnThresholdSweep.disabled = !state.currentFile;
        }
      });
    }

    // Radiologist Verification Sign-Off Submission
    async function refreshConcordanceSummary() {
      try {
        const resp = await fetch(`${API_BASE_URL}/audit/feedback`);
        if (!resp.ok) return;
        const summary = await resp.json();
        if (el.concordanceSummaryPill) {
          el.concordanceSummaryPill.textContent = summary.total_reviews > 0
            ? `Concordance: ${summary.concordance_rate_pct}% (${summary.total_reviews} reviews)`
            : "Concordance: -- (0 reviews)";
        }
      } catch (err) {
        console.warn("[Frontend] Failed to refresh concordance:", err);
      }
    }

    if (el.btnSubmitFeedback) {
      el.btnSubmitFeedback.addEventListener("click", async () => {
        if (!state.lastPrediction) return;
        const payload = {
          filename: state.lastPrediction.filename,
          scan_sha256: state.lastPrediction.scan_sha256 || "",
          ai_prediction: state.lastPrediction.prediction,
          clinician_verdict: el.verdictSelect ? el.verdictSelect.value : "AGREE",
          final_clinical_label: el.finalLabelSelect ? el.finalLabelSelect.value : state.lastPrediction.prediction,
          reviewer_id: (el.reviewerIdInput && el.reviewerIdInput.value.trim()) || "RAD-ON-CALL",
          notes: (el.reviewerNotesInput && el.reviewerNotesInput.value.trim()) || "",
        };

        el.btnSubmitFeedback.disabled = true;
        try {
          const resp = await fetch(`${API_BASE_URL}/audit/feedback`, {
            method: "POST",
            headers: getApiHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify(payload),
          });
          if (!resp.ok) {
            const errJson = await resp.json().catch(() => ({}));
            throw new Error(errJson.detail || `Sign-off failed (${resp.status})`);
          }
          const saved = await resp.json();
          if (el.feedbackStatusBanner) {
            el.feedbackStatusBanner.textContent =
              `Signed off (${saved.clinician_verdict} -> ${saved.final_clinical_label}) by ${saved.reviewer_id} [${saved.feedback_id.slice(0, 8)}]`;
            el.feedbackStatusBanner.classList.remove("hidden");
          }
          if (el.reviewerNotesInput) el.reviewerNotesInput.value = "";
          await refreshConcordanceSummary();
          if (state.lastPrediction && state.lastPrediction.scan_sha256) {
            await checkPriorScanAudit(state.lastPrediction.scan_sha256);
          }
        } catch (err) {
          console.error("[Frontend] Feedback error:", err);
          alert(`Sign-Off Error: ${err.message}`);
        } finally {
          el.btnSubmitFeedback.disabled = false;
        }
      });
    }

    if (el.btnExportFeedbackCsv) {
      el.btnExportFeedbackCsv.addEventListener("click", async () => {
        try {
          const resp = await fetch(`${API_BASE_URL}/audit/feedback/export`, {
            headers: getApiHeaders(),
          });
          if (!resp.ok) {
            const errJson = await resp.json().catch(() => ({}));
            throw new Error(errJson.detail || `CSV export failed (${resp.status})`);
          }
          const csvText = await resp.text();
          const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
          const url = URL.createObjectURL(blob);
          const link = document.createElement("a");
          link.href = url;
          link.download = `axlero_clinician_signoff_audit_${new Date().toISOString().slice(0, 10)}.csv`;
          document.body.appendChild(link);
          link.click();
          document.body.removeChild(link);
          URL.revokeObjectURL(url);
        } catch (err) {
          console.error("[Frontend] Sign-off CSV export error:", err);
          alert(`Export Error: ${err.message}`);
        }
      });
    }

    function syncApiKeyStatusUi() {
      try {
        const current = (window.sessionStorage && window.sessionStorage.getItem("axlero_api_key")) || "";
        if (el.apiKeyInput && current) {
          el.apiKeyInput.value = current;
        }
        if (el.apiKeyStatusText) {
          el.apiKeyStatusText.textContent = current
            ? "Session X-API-Key active (sending on protected requests)"
            : "No key configured (open mode)";
        }
      } catch (_) { }
    }

    if (el.btnSaveApiKey) {
      el.btnSaveApiKey.addEventListener("click", () => {
        try {
          const val = (el.apiKeyInput && el.apiKeyInput.value.trim()) || "";
          if (window.sessionStorage) {
            if (val) {
              window.sessionStorage.setItem("axlero_api_key", val);
            } else {
              window.sessionStorage.removeItem("axlero_api_key");
            }
          }
          syncApiKeyStatusUi();
        } catch (err) {
          alert(`Unable to update session API key: ${err.message}`);
        }
      });
    }

    syncApiKeyStatusUi();
    refreshConcordanceSummary();

    // PACS Window/Level Display Filters & Zoom (Client View Only)
    let invertActive = false;
    let zoomActive = false;
    function applyPacsWindowFilters() {
      const br = el.pacsBrightnessSlider ? el.pacsBrightnessSlider.value : "100";
      const ct = el.pacsContrastSlider ? el.pacsContrastSlider.value : "100";
      if (el.pacsBrightnessVal) el.pacsBrightnessVal.textContent = `${br}%`;
      if (el.pacsContrastVal) el.pacsContrastVal.textContent = `${ct}%`;

      const filterStr = `brightness(${br}%) contrast(${ct}%) invert(${invertActive ? 100 : 0}%)`;
      [el.overlayBaseImage, el.sbsOriginal, el.imagePreview].forEach(img => {
        if (img) img.style.filter = filterStr;
      });
    }

    function togglePacsInvert() {
      invertActive = !invertActive;
      if (el.btnInvertRadiograph) {
        el.btnInvertRadiograph.classList.toggle("btn-toggle-active", invertActive);
      }
      applyPacsWindowFilters();
    }

    function togglePacsZoom() {
      zoomActive = !zoomActive;
      if (el.btnZoomToggle) {
        el.btnZoomToggle.classList.toggle("btn-toggle-active", zoomActive);
        el.btnZoomToggle.textContent = zoomActive ? "Zoom 1x" : "Zoom 1.5x";
      }
      if (el.blendedStage) el.blendedStage.classList.toggle("viewer-zoomed", zoomActive);
      if (el.rawHeatmapImage) el.rawHeatmapImage.classList.toggle("viewer-zoomed", zoomActive);
    }

    const PACS_WL_PRESETS = {
      default: { brightness: "100", contrast: "100" },
      lung: { brightness: "110", contrast: "135" },
      infiltrate: { brightness: "92", contrast: "175" },
      mediastinum: { brightness: "80", contrast: "150" },
    };

    function resetPacsViewerControls() {
      invertActive = false;
      zoomActive = false;
      if (el.pacsPresetSelect) el.pacsPresetSelect.value = "default";
      if (el.pacsBrightnessSlider) el.pacsBrightnessSlider.value = "100";
      if (el.pacsContrastSlider) el.pacsContrastSlider.value = "100";
      if (el.btnInvertRadiograph) el.btnInvertRadiograph.classList.remove("btn-toggle-active");
      if (el.btnZoomToggle) {
        el.btnZoomToggle.classList.remove("btn-toggle-active");
        el.btnZoomToggle.textContent = "Zoom 1.5x";
      }
      if (el.blendedStage) el.blendedStage.classList.remove("viewer-zoomed");
      if (el.rawHeatmapImage) el.rawHeatmapImage.classList.remove("viewer-zoomed");
      applyPacsWindowFilters();
    }

    if (el.pacsPresetSelect) {
      el.pacsPresetSelect.addEventListener("change", (e) => {
        const preset = PACS_WL_PRESETS[e.target.value] || PACS_WL_PRESETS.default;
        if (el.pacsBrightnessSlider) el.pacsBrightnessSlider.value = preset.brightness;
        if (el.pacsContrastSlider) el.pacsContrastSlider.value = preset.contrast;
        applyPacsWindowFilters();
      });
    }
    if (el.pacsBrightnessSlider) {
      el.pacsBrightnessSlider.addEventListener("input", () => {
        if (el.pacsPresetSelect) el.pacsPresetSelect.value = "default";
        applyPacsWindowFilters();
      });
    }
    if (el.pacsContrastSlider) {
      el.pacsContrastSlider.addEventListener("input", () => {
        if (el.pacsPresetSelect) el.pacsPresetSelect.value = "default";
        applyPacsWindowFilters();
      });
    }
    if (el.btnZoomToggle) {
      el.btnZoomToggle.addEventListener("click", togglePacsZoom);
    }
    if (el.btnInvertRadiograph) {
      el.btnInvertRadiograph.addEventListener("click", togglePacsInvert);
    }
    if (el.btnResetPacsWindow) {
      el.btnResetPacsWindow.addEventListener("click", resetPacsViewerControls);
    }

    // Radiologist keyboard hotkeys: 'i' invert film, 'z' zoom 1.5x, '0' reset W/L & zoom, 'r' re-run analysis
    document.addEventListener("keydown", (event) => {
      const targetTag = event.target && event.target.tagName ? event.target.tagName.toLowerCase() : "";
      if (targetTag === "input" || targetTag === "select" || targetTag === "textarea") return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;

      const key = (event.key || "").toLowerCase();
      if (key === "i") {
        togglePacsInvert();
      } else if (key === "z") {
        togglePacsZoom();
      } else if (key === "0") {
        resetPacsViewerControls();
      } else if (key === "r" && state.currentFile) {
        runDualAnalysis();
      }
    });
  }

  // =========================================================================
  // 7. Initialization
  // =========================================================================

  document.addEventListener("DOMContentLoaded", () => {
    initEventListeners();
    checkApiHealth();
    fetchModelMetadata();
  });

})();

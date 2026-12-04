/*
  LeafCare – Detect page (plain JavaScript)

  Backend (Django, backend/detection/views/api.py). Needs a logged-in user;
  POST requests send Django's CSRF token in the X-CSRFToken header.

    POST /predict      form-data: image (file), second_of (optional)
      -> {
           status: "not_leaf" | "healthy" | "diseased",
           steps: { leaf: {...}, health: {...}, disease: {...} },
           predictions: [ { label: "Tomato___Early_blight", confidence: 0.92 }, ... ],
           demo: true/false,
           photos: 1 or 2, crop: "Tomato",
           heatmap_url: "/media/heatmaps/..." or null   (Grad-CAM, only for a disease)
           scan_id: 12, scan_url: "/history/12/"      (saved in the user's history)
         }
                       with second_of=<scan id>: the new photo is checked together with that scan's photo
    POST /api/advice   JSON { label } -> { about, cure[], prevention[], learn_more, model }

  Disease names and information come from the database and are put in the
  page as JSON (<script id="disease-data">).
*/

const CONFIG = window.LEAFCARE;
const DISEASES = JSON.parse(document.getElementById("disease-data").textContent);
const MAX_SIZE_MB = 10;
const LOW_CONFIDENCE = 0.6;

// ---------- Elements ----------
const $ = (id) => document.getElementById(id);

const dropzone    = $("dropzone");
const dzEmpty     = $("dzEmpty");
const dzPreview   = $("dzPreview");
const previewImg  = $("previewImg");
const removeBtn   = $("removeBtn");
const fileInput   = $("fileInput");
const cameraInput = $("cameraInput");
const errorMsg    = $("errorMsg");
const detectBtn   = $("detectBtn");

const resultEmpty   = $("resultEmpty");
const resultLoading = $("resultLoading");
const resultBody    = $("resultBody");

let currentFile = null;
let currentPreviewUrl = null;
let adviceRequest = 0;      // ignore old AI answers if a new photo was checked
let secondOf = CONFIG.secondOf;   // scan id while the user adds a second photo of the same plant
let lastResult = null;

// ---------- Helpers ----------
const ALL = Object.values(DISEASES);
const SICK = ALL.filter((d) => !d.healthy);

// Crop names: key = label prefix ("Pepper_bell"), name = "Pepper (bell)"
const CROP_NAMES = {};
SICK.filter((d) => d.crop_key !== "General").forEach((d) => (CROP_NAMES[d.crop_key] = d.crop));

const GENERAL_HEALTHY = {
  name: "Healthy", crop: "", scientific: "No disease found", healthy: true,
  short: "The leaf looks healthy.",
  cause: "No disease was found on this leaf.",
  symptoms: ["Green leaf with no spots, mould or curling"],
  treatment: { organic: ["No treatment needed"], chemical: [] },
  prevention: [
    "Keep checking the plants every week",
    "Water at the base of the plant, not on the leaves",
    "Remove weeds and old plant waste"
  ]
};

const pct = (x) => Math.round(x * 100) + "%";

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function listHtml(items) {
  if (!items || !items.length) return "";
  return "<ul>" + items.map((i) => `<li>${escapeHtml(i)}</li>`).join("") + "</ul>";
}

function infoFor(label) {
  if (DISEASES[label]) return DISEASES[label];
  const [crop, ...rest] = label.split("___");
  return {
    name: (rest.join(" ") || label).replace(/_/g, " "),
    crop: crop.replace(/_/g, " "),
    scientific: "",
    healthy: /healthy/i.test(label),
    short: "",
    cause: "We do not have details for this disease yet.",
    symptoms: [], treatment: { organic: [], chemical: [] }, prevention: []
  };
}

function healthyInfo(cropKey) {
  const info = cropKey && DISEASES[`${cropKey}___healthy`];
  if (info) return info;
  return { ...GENERAL_HEALTHY, crop: CROP_NAMES[cropKey] || "" };
}

let toastTimer;
function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), 3500);
}

function showError(message) {
  errorMsg.textContent = message;
  errorMsg.hidden = !message;
}

function showResultState(state) {
  resultEmpty.hidden   = state !== "empty";
  resultLoading.hidden = state !== "loading";
  resultBody.hidden    = state !== "result";
}

function goToLogin() {
  window.location.href = `${CONFIG.urls.login}?next=${encodeURIComponent(location.pathname)}`;
}

// ---------- File selection ----------
function setFile(file) {
  showError("");
  if (!file) return;

  if (!file.type.startsWith("image/")) {
    showError("Please choose an image file (JPG or PNG).");
    return;
  }
  if (file.size > MAX_SIZE_MB * 1024 * 1024) {
    showError(`This photo is too big. Please use a photo under ${MAX_SIZE_MB} MB.`);
    return;
  }

  currentFile = file;
  if (currentPreviewUrl) URL.revokeObjectURL(currentPreviewUrl);
  currentPreviewUrl = URL.createObjectURL(file);
  previewImg.src = currentPreviewUrl;

  dzEmpty.hidden = true;
  dzPreview.hidden = false;
  dropzone.classList.add("has-image");
  detectBtn.disabled = false;
}

function clearFile() {
  currentFile = null;
  if (currentPreviewUrl) URL.revokeObjectURL(currentPreviewUrl);
  currentPreviewUrl = null;
  previewImg.removeAttribute("src");
  fileInput.value = "";
  cameraInput.value = "";

  dzEmpty.hidden = false;
  dzPreview.hidden = true;
  dropzone.classList.remove("has-image");
  detectBtn.disabled = true;
  showError("");
}

fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
cameraInput.addEventListener("change", (e) => setFile(e.target.files[0]));

// ---------- Live camera ----------
// Shows the camera in a pop-up (getUserMedia). The browser asks the user to allow the camera.
// Browsers allow this only on https:// or http://127.0.0.1 / localhost; elsewhere (for example a
// phone opening http://<laptop-ip>:8000) the phone's own camera app is opened instead.
class LiveCamera {
  constructor(onPhoto) {
    this.onPhoto = onPhoto;
    this.dialog = $("cameraDialog");
    this.video = $("cameraVideo");
    this.shot = $("cameraShot");
    this.status = $("cameraStatus");
    this.stream = null;
    this.blob = null;
    this.cameras = [];          // deviceIds of all cameras
    this.cameraIndex = -1;

    $("cameraSnap").addEventListener("click", () => this.takePhoto());
    $("cameraRetake").addEventListener("click", () => this.showLive());
    $("cameraUse").addEventListener("click", () => this.usePhoto());
    $("cameraSwitch").addEventListener("click", () => this.switchCamera());
    $("cameraClose").addEventListener("click", () => this.dialog.close());
    this.dialog.addEventListener("close", () => this.stop());   // also on Esc
    window.addEventListener("pagehide", () => this.stop());
  }

  static get supported() {
    return window.isSecureContext && !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }

  async open() {
    this.showLive();
    this.dialog.showModal();
    await this.start();
  }

  async start(deviceId) {
    this.stop();
    this.setStatus("Starting the camera…");
    $("cameraSnap").disabled = true;
    const video = deviceId
      ? { deviceId: { exact: deviceId } }
      : { facingMode: { ideal: "environment" } };          // back camera on phones
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { ...video, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false,
      });
    } catch (err) {
      this.setStatus(LiveCamera.errorText(err));
      return;
    }
    if (!this.dialog.open) return this.stop();          // closed while waiting for permission
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => {});
    this.setStatus("");
    $("cameraSnap").disabled = false;
    await this.findCameras();
  }

  async findCameras() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    this.cameras = devices.filter((d) => d.kind === "videoinput").map((d) => d.deviceId);
    const current = this.stream.getVideoTracks()[0].getSettings().deviceId;
    this.cameraIndex = Math.max(0, this.cameras.indexOf(current));
    $("cameraSwitch").hidden = this.cameras.length < 2;
  }

  switchCamera() {
    this.cameraIndex = (this.cameraIndex + 1) % this.cameras.length;
    this.start(this.cameras[this.cameraIndex]);
  }

  static errorText(err) {
    switch (err && err.name) {
      case "NotAllowedError":
      case "SecurityError":
        return "Camera access was blocked. Allow the camera (camera icon in the address bar) and try again, or use Choose photo.";
      case "NotFoundError":
      case "OverconstrainedError":
        return "No camera was found on this device. Please use Choose photo.";
      case "NotReadableError":
        return "The camera is being used by another app. Close that app and try again.";
      default:
        return "Could not start the camera. Please use Choose photo.";
    }
  }

  setStatus(text) {
    this.status.textContent = text;
    this.status.hidden = !text;
  }

  takePhoto() {
    const { videoWidth: w, videoHeight: h } = this.video;
    if (!w || !h) return;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    canvas.getContext("2d").drawImage(this.video, 0, 0, w, h);
    canvas.toBlob((blob) => {
      if (!blob) return this.setStatus("Could not take the photo. Please try again.");
      this.blob = blob;
      if (this.shot.src) URL.revokeObjectURL(this.shot.src);
      this.shot.src = URL.createObjectURL(blob);
      this.showReview();
    }, "image/jpeg", 0.92);
  }

  showLive() {
    this.shot.hidden = true;
    this.video.hidden = false;
    $("cameraGuide").hidden = false;
    $("cameraLive").hidden = false;
    $("cameraReview").hidden = true;
  }

  showReview() {
    this.shot.hidden = false;
    this.video.hidden = true;
    $("cameraGuide").hidden = true;
    $("cameraLive").hidden = true;
    $("cameraReview").hidden = false;
  }

  usePhoto() {
    if (!this.blob) return;
    this.onPhoto(new File([this.blob], `leaf-${Date.now()}.jpg`, { type: "image/jpeg" }));
    this.dialog.close();
  }

  stop() {
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());   // camera light goes off
    this.stream = null;
    this.video.srcObject = null;
  }
}

const camera = new LiveCamera(setFile);
$("cameraBtn").addEventListener("click", () => {
  if (LiveCamera.supported) camera.open();
  else cameraInput.click();
});

removeBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  clearFile();
});

dropzone.addEventListener("click", () => {
  if (!currentFile) fileInput.click();
});
dropzone.addEventListener("keydown", (e) => {
  if ((e.key === "Enter" || e.key === " ") && !currentFile) {
    e.preventDefault();
    fileInput.click();
  }
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

// ---------- Talking to the backend ----------
class UserError extends Error {}

// Django blocks POST requests without the CSRF token
function csrfToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  if (meta && meta.content) return meta.content;
  const match = document.cookie.match(/(?:^|;\s*)csrftoken=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : "";
}

async function api(url, { method = "GET", json, form } = {}) {
  const headers = { "X-CSRFToken": csrfToken() };
  let body;
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  } else if (form) {
    body = form;
  }

  let res;
  try {
    res = await fetch(url, { method, headers, body, credentials: "same-origin" });
  } catch {
    throw new UserError("Could not reach the LeafCare server. Is it running?");
  }

  let data = {};
  try { data = await res.json(); } catch { /* not JSON */ }
  if (res.status === 401) {
    goToLogin();
    throw new UserError(data.error || "Please log in first.");
  }
  if (!res.ok) {
    const err = new UserError(data.error || "The server could not do this. Please try again.");
    err.status = res.status;
    throw err;
  }
  return data;
}

function predict(file) {
  const form = new FormData();
  form.append("image", file);
  if (secondOf) form.append("second_of", secondOf);
  return api(CONFIG.urls.predict, { method: "POST", form });
}

const fetchAdvice = (label) => api(CONFIG.urls.advice, { method: "POST", json: { label } });

// ---------- Detect button ----------
detectBtn.addEventListener("click", async () => {
  if (!currentFile) return;

  showError("");
  detectBtn.disabled = true;
  detectBtn.classList.add("loading");
  detectBtn.querySelector(".btn-label").textContent = "Checking…";
  showResultState("loading");
  if (window.innerWidth < 900) $("resultCard").scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const result = await predict(currentFile);
    renderResult(result, await makeThumbnail());
    setSecondMode(null);
  } catch (err) {
    showResultState("empty");
    showError(err instanceof UserError ? err.message : "Something went wrong. Please try again.");
    console.error(err);
  }

  detectBtn.disabled = false;
  detectBtn.classList.remove("loading");
  detectBtn.querySelector(".btn-label").textContent = "Detect disease";
});

// ---------- Showing the result ----------
function renderResult(result, thumbUrl) {
  const { status, steps } = result;
  adviceRequest++;
  lastResult = result;
  setSavedLinks(result.scan_url);
  $("photosNote").hidden = (result.photos || 1) < 2;
  showHeatmap(result);
  $("secondBox").hidden = true;

  $("demoBanner").hidden = !result.demo;
  $("resultThumb").src = thumbUrl || "";
  renderPipeline(result);

  // What to show for each status
  $("notLeafBox").hidden    = status !== "not_leaf";
  $("confidenceBox").hidden = status === "not_leaf";
  $("tabsBox").hidden       = status === "not_leaf";
  $("disclaimer").hidden    = status === "not_leaf";
  $("otherBox").hidden      = true;
  $("aiBox").hidden         = true;

  const badge = $("resultBadge");

  if (status === "not_leaf") {
    badge.className = "badge badge-warn";
    badge.textContent = "No leaf found";
    $("resultName").textContent = "This does not look like a leaf";
    $("resultSub").textContent = "Please upload a clear photo of one plant leaf.";
    $("resultThumb").alt = "Uploaded photo";
    showResultState("result");
    return;
  }

  let info, confidence;

  if (status === "healthy") {
    info = healthyInfo(result.crop);
    confidence = steps.health.confidence;
    badge.className = "badge badge-healthy";
    badge.textContent = "Healthy";
    $("resultName").textContent = info.crop ? `Healthy ${info.crop} leaf` : "Healthy leaf";
    $("resultSub").textContent = "No disease was found. Keep looking after your plants.";
  } else {
    const best = result.predictions[0];
    info = infoFor(best.label);
    confidence = best.confidence;
    badge.className = confidence < LOW_CONFIDENCE ? "badge badge-warn" : "badge badge-danger";
    badge.textContent = confidence < LOW_CONFIDENCE ? "Possible disease" : "Disease found";
    $("resultName").textContent = info.name;
    $("resultSub").innerHTML =
      escapeHtml(info.crop) + (info.scientific ? ` · <em>${escapeHtml(info.scientific)}</em>` : "");

    renderOthers(result.predictions.slice(1, 3));
    loadAdvice(best.label);
  }
  $("resultThumb").alt = `${info.crop || "Plant"} leaf`;

  // Confidence bar
  const bar = $("confBar").parentElement;
  bar.classList.remove("mid", "low");
  if (confidence < LOW_CONFIDENCE) bar.classList.add("low");
  else if (confidence < 0.8) bar.classList.add("mid");
  $("confValue").textContent = pct(confidence);
  $("confBar").style.width = "0";
  requestAnimationFrame(() => requestAnimationFrame(() => ($("confBar").style.width = pct(confidence))));
  $("lowConfNote").hidden = confidence >= LOW_CONFIDENCE;
  // Not sure? Offer a second photo (only once per check)
  $("secondBox").hidden = !(confidence < LOW_CONFIDENCE && result.scan_id && (result.photos || 1) < 2);

  renderTabs(info);
  showResultState("result");
}

function renderPipeline({ steps }) {
  const leaf = steps.leaf;
  const health = steps.health;
  const disease = steps.disease;

  const items = [];
  // "98% sure" = how sure the model is about the answer written before it
  items.push(leaf && leaf.is_leaf
    ? { cls: "pass", title: "Leaf check", text: `Leaf found · ${pct(leaf.confidence)} sure` }
    : { cls: "stop", title: "Leaf check", text: `Not a leaf · ${pct(leaf.confidence)} sure` });

  if (!health) items.push({ cls: "skip", title: "Health check", text: "Not checked" });
  else if (health.healthy) items.push({ cls: "done-healthy", title: "Health check", text: `Healthy · ${pct(health.confidence)} sure` });
  else items.push({ cls: "sick", title: "Health check", text: `Sick · ${pct(health.confidence)} sure` });

  if (!disease) items.push({ cls: "skip", title: "Disease check", text: health ? "Not needed (healthy)" : "Not checked" });
  else items.push({ cls: "pass", title: "Disease check", text: infoFor(disease.label).name });

  $("pipeline").innerHTML = items
    .map((i) => `<li class="${i.cls}"><strong>${i.title}</strong>${escapeHtml(i.text)}</li>`)
    .join("");
}

function renderOthers(others) {
  $("otherPreds").innerHTML = others
    .map((p) => {
      const o = infoFor(p.label);
      return `<li><span>${escapeHtml(`${o.name} (${o.crop})`)}</span>
        <div class="bar"><span style="width:${pct(p.confidence)}"></span></div>
        <span class="pct">${pct(p.confidence)}</span></li>`;
    })
    .join("");
  $("otherBox").hidden = others.length === 0;
}

function renderTabs(info) {
  $("panel-symptoms").innerHTML =
    `<div class="cause-box"><strong>Cause:</strong> ${escapeHtml(info.cause)}</div>` + listHtml(info.symptoms);

  const t = info.treatment || {};
  $("panel-treatment").innerHTML =
    (t.organic && t.organic.length ? "<h5>Natural / organic</h5>" + listHtml(t.organic) : "") +
    (t.chemical && t.chemical.length ? "<h5>Chemical</h5>" + listHtml(t.chemical) : "") ||
    "<p class='muted'>No treatment information yet.</p>";

  $("panel-prevention").innerHTML = listHtml(info.prevention) || "<p class='muted'>No information yet.</p>";
  selectTab("symptoms");
}

// AI advice from the LLM
async function loadAdvice(label) {
  const myRequest = adviceRequest;
  $("aiBox").hidden = false;
  $("aiLoading").hidden = false;
  $("aiContent").hidden = true;
  $("aiModel").textContent = "";

  try {
    const advice = await fetchAdvice(label);
    if (myRequest !== adviceRequest) return;   // user already checked another photo

    $("aiAbout").textContent = advice.about || "";
    $("aiCure").innerHTML = (advice.cure || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("");
    $("aiPrevention").innerHTML = (advice.prevention || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("");
    $("aiCure").previousElementSibling.hidden = !(advice.cure || []).length;
    $("aiPrevention").previousElementSibling.hidden = !(advice.prevention || []).length;
    $("aiLink").href = advice.learn_more || "#";
    $("aiLink").hidden = !advice.learn_more;
    $("aiModel").textContent = advice.model ? `by ${advice.model}` : "";
    $("aiLoading").hidden = true;
    $("aiContent").hidden = false;
  } catch (err) {
    if (myRequest === adviceRequest) $("aiBox").hidden = true;   // tabs still show the saved info
    console.warn("AI advice not available:", err.message);
  }
}

function selectTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === "panel-" + name);
  });
}
document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => selectTab(tab.dataset.tab))
);

$("newScanBtn").addEventListener("click", () => {
  adviceRequest++;
  setSecondMode(null);
  clearFile();
  showResultState("empty");
  $("detect").scrollIntoView({ behavior: "smooth" });
});

// ---------- Heatmap (Grad-CAM) ----------
function showHeatmap(result) {
  const box = $("heatmapBox");
  box.hidden = !result.heatmap_url;
  if (!result.heatmap_url) return;
  $("heatmapImg").src = result.heatmap_url;
  $("heatmapDemo").hidden = !(result.steps.disease && result.steps.disease.demo);
}

// ---------- Second photo of the same plant ----------
function setSecondMode(scanId, thumbUrl) {
  secondOf = scanId;
  $("secondBanner").hidden = !scanId;
  if (thumbUrl) $("secondThumb").src = thumbUrl;
  // drop ?second_of= from the address so a reload starts fresh
  if (!scanId && location.search) history.replaceState(null, "", location.pathname);
}

$("secondBtn").addEventListener("click", () => {
  setSecondMode(lastResult.scan_id, $("resultThumb").src);
  clearFile();
  showResultState("empty");
  $("detect").scrollIntoView({ behavior: "smooth" });
});
$("cancelSecond").addEventListener("click", () => setSecondMode(null));

// ---------- Links to the saved result (history page) ----------
function setSavedLinks(scanUrl) {
  $("fullResultLink").hidden = !scanUrl;
  $("reportLink").hidden = !scanUrl;
  if (scanUrl) {
    $("fullResultLink").href = scanUrl;
    $("reportLink").href = scanUrl + "#report";
  }
}

// ---------- Thumbnail (small copy of the photo for the result card) ----------
function makeThumbnail(size = 240) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = size / Math.max(img.width, img.height);
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL("image/jpeg", 0.75));
    };
    img.onerror = () => resolve("");
    img.src = currentPreviewUrl;
  });
}

// ---------- Start ----------
showResultState("empty");

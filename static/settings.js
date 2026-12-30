"use strict";
const fields = [...document.querySelectorAll("[data-key],[data-cal]")];
const CAL = { line_y_frac: "counting.line_y_frac", horizon_y_frac: "ppm.horizon_y_frac", reference_y_frac: "ppm.reference_y_frac",
  lane_width_px: "ppm.lane_width_px", lane_width_m: "ppm.lane_width_m", zoom: "ppm.zoom" };
const classBoxes = [...document.querySelectorAll("#classes input")];
let saved = {}, frame = [1280, 720], busy = false;

const dig = (o, path) => path.split(".").reduce((x, k) => (x == null ? x : x[k]), o);
const read = (el) => el.type === "checkbox" ? el.checked : el.type === "range" || "num" in el.dataset ? Number(el.value) : el.value;
const classes = () => classBoxes.filter((b) => b.checked).map((b) => Number(b.value));
const nameOf = (el) => el.dataset.key || el.dataset.cal;

function paint() {
  for (const el of fields) {
    const out = el.parentElement.querySelector("output");
    if (el.type === "range" && out) out.textContent = +(el.value * (el.dataset.scale || 1)).toFixed(2) + el.dataset.unit;
  }
  const at = (id, v) => { $(id).style.top = v * 100 + "%"; $(id).hidden = v < 0; };
  at("p-line", +$("line").value); at("p-hz", +$("hz").value); at("p-lane", +$("ref").value);
  $("p-lane").style.width = $("px").value / frame[0] * 100 + "%";
  $("save").classList.toggle("show", Object.keys(changes().all).length > 0);
}

function changes() {
  const set = {}, cal = {};
  for (const el of fields) {
    const v = read(el);
    if (v !== saved[nameOf(el)]) (el.dataset.key ? set : cal)[nameOf(el)] = v;
  }
  if (String(classes()) !== String(saved.classes)) set["detector.classes"] = classes();
  return { set, cal, all: { ...set, ...cal } };
}

async function load() {
  const [r, st] = await Promise.all([api("/api/settings"), api("/api/status")]);
  if (!r.ok) { showStatus(null); toast(r.error, true); return; }
  if (st.ok) { showStatus(st.data.system); if (st.data.system.frame_size[0]) frame = st.data.system.frame_size; }
  const s = r.data;
  for (const el of fields) {
    const v = dig(s, el.dataset.key || CAL[el.dataset.cal]);
    if (v == null) continue;
    if (el.type === "checkbox") el.checked = v;
    else {
      // never let a control silently clamp or drop a stored value
      if (el.type === "range") { el.min = Math.min(el.min, v); el.max = Math.max(el.max, v); }
      if (el.tagName === "SELECT" && ![...el.options].some((o) => o.value === String(v))) el.add(new Option(v, v));
      el.value = v;
    }
  }
  classBoxes.forEach((b) => { b.checked = s.detector.classes.includes(Number(b.value)); });
  saved = Object.fromEntries(fields.map((el) => [nameOf(el), read(el)]));
  saved.classes = classes();
  $("model").innerHTML = s.models.map((m) => `<option value="${esc(m)}">${esc(m.replace(".pt", "").replace("yolov8", "YOLOv8 ").replace("yolo11", "YOLO11 "))}</option>`).join("");
  $("model").value = s.model;
  saved.source = s.source; saved.model = s.model;
  $("snap").src = "/api/snapshot?t=" + Date.now();
  loadVideos();
  paint();
}

async function loadVideos() {
  const r = await api("/api/videos");
  if (!r.ok) return;
  $("vids").innerHTML = r.data.videos.map((v) => `<button type="button" data-path="${esc(v.path)}" aria-pressed="${v.path === saved.source}">${esc(v.name)}<small>${(v.size / 1048576).toFixed(1)} MB</small></button>`).join("");
}

async function setSource(source) {
  if (busy) return;
  busy = true;
  const r = await api("/api/source", { source });
  busy = false;
  toast(r.ok ? "Now playing " + fileName(source) : r.error, !r.ok);
  if (r.ok) setTimeout(load, 900);
}

$("vids").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setSource(b.dataset.path); });
$("btn-src").addEventListener("click", () => { const v = $("src").value.trim(); v ? setSource(v) : toast("Enter a camera number or address", true); });
$("btn-file").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", async () => {
  const f = $("file").files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  $("up-status").textContent = `Uploading ${f.name}`;
  $("btn-file").disabled = true;
  const r = await api("/api/upload", fd);
  $("btn-file").disabled = false;
  $("file").value = "";
  $("up-status").textContent = r.ok ? `${f.name} uploaded` : r.error;
  toast(r.ok ? "Now playing " + f.name : r.error, !r.ok);
  if (r.ok) setTimeout(load, 900);
});
$("model").addEventListener("change", async () => {
  const model = $("model").value;
  $("model").disabled = true;
  $("model-note").textContent = "Loading. The first use of a model downloads it.";
  const r = await api("/api/model", { model });
  $("model").disabled = false;
  $("model-note").textContent = "Larger models are more accurate and slower.";
  if (r.ok) saved.model = model; else $("model").value = saved.model;
  toast(r.ok ? "Model changed" : r.error, !r.ok);
});

$("form").addEventListener("input", (e) => {
  const low = $("low"), high = $("high");
  if (e.target === low && +high.value <= +low.value) high.value = +low.value + 1;
  if (e.target === high && +low.value >= +high.value) low.value = +high.value - 1;
  paint();
});
// slide the lane ruler sideways onto a real lane (only a visual aid)
$("preview").addEventListener("pointermove", (e) => {
  if (!e.buttons) return;
  const r = $("preview").getBoundingClientRect();
  $("p-lane").style.left = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * 100 + "%";
});
$("snap").draggable = false;
$("btn-undo").addEventListener("click", load);
$("btn-save").addEventListener("click", async () => {
  const { set, cal } = changes();
  if (set["detector.classes"] && !set["detector.classes"].length) { toast("Choose at least one vehicle type", true); return; }
  if ("density.low_max" in set || "density.high_min" in set) { set["density.low_max"] = +$("low").value; set["density.high_min"] = +$("high").value; }
  $("btn-save").disabled = true;
  for (const [url, body] of [["/api/settings", set], ["/api/calibration", cal]]) {
    if (!Object.keys(body).length) continue;
    const r = await api(url, body);
    if (!r.ok) { toast(r.error, true); $("btn-save").disabled = false; return; }
  }
  $("btn-save").disabled = false;
  toast("Settings saved");
  load();
});
load();
setInterval(async () => { if (!document.hidden) { const r = await api("/api/status"); showStatus(r.ok ? r.data.system : null); } }, 3000);

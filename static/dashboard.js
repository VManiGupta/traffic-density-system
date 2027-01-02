"use strict";
const css = getComputedStyle(document.documentElement);
const color = (n) => css.getPropertyValue("--" + n).trim();
const TYPES = [["car", "Cars"], ["motorcycle", "Motorcycles"], ["bus", "Buses"], ["truck", "Trucks"]];
const VIOLATION = { OVERSPEED: "Over speed limit", WRONG_WAY: "Wrong way", RED_LIGHT: "Red light" };
const cap = (s) => s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : "–";
let limits = { low_max: 8, high_min: 18 };
let history_ = [], lastViolations = "", wasConnected = false, paused = true;

async function loadLimits() {
  const r = await api("/api/settings");
  if (!r.ok) return;
  limits = r.data.density;
  const down = r.data.counting.in_direction !== "up";
  $("lab-in").textContent = down ? "Towards camera" : "Away from camera";
  $("lab-out").textContent = down ? "Away from camera" : "Towards camera";
}

function drawScale(count) {
  const max = Math.max(Math.round(limits.high_min * 1.5), limits.high_min + 2);
  const pct = (n) => Math.min(n / max, 1) * 100;
  $("z-low").style.flex = limits.low_max;
  $("z-med").style.flex = limits.high_min - limits.low_max;
  $("z-high").style.flex = max - limits.high_min;
  $("needle").style.left = pct(count) + "%";
  $("t-low").textContent = limits.low_max; $("t-low").style.left = pct(limits.low_max) + "%";
  $("t-high").textContent = limits.high_min; $("t-high").style.left = pct(limits.high_min) + "%";
}

async function refresh() {
  const r = await api("/api/stats");
  if (!r.ok) {
    showStatus(null);
    $("stage").classList.remove("live");
    $("stage-msg").textContent = r.error;
    wasConnected = false;
    return;
  }
  const s = r.data, sys = s.system;
  showStatus(sys);
  paused = sys.paused;
  $("btn-run").disabled = false;
  $("btn-run").textContent = !paused ? "Stop" : s.density_history.length ? "Continue" : "Start";
  const live = !paused && sys.connected && sys.mode !== "loading";
  const show = live || (paused && sys.has_frame);   // keep the last picture when stopped
  if (show && !wasConnected) $("feed").src = "/api/video_feed?t=" + Date.now();  // start or resume the stream
  wasConnected = show;
  $("stage").classList.toggle("live", show);
  $("stage-msg").textContent = sys.mode === "loading" ? "Loading the detection model" : paused ? "Stopped. Press Start to run." : "Waiting for video from " + fileName(sys.source);
  if (sys.frame_size[0]) $("stage").style.aspectRatio = sys.frame_size.join("/");
  $("notice").hidden = sys.mode !== "demo";
  if (sys.mode === "demo") $("notice").textContent = "These vehicles are simulated. Real detection could not start: " + (sys.message || "unknown reason") + ". Run: pip install -r requirements.txt";
  $("source").textContent = fileName(sys.source);
  $("perf").textContent = `${sys.model.replace(".pt", "")} on ${sys.device.startsWith("cuda") ? "GPU" : "CPU"}, ${Math.round(sys.fps)} fps`;

  $("level").textContent = s.density === "UNKNOWN" ? "–" : cap(s.density);
  $("level").style.setProperty("--c", color(s.density.toLowerCase()) || color("muted"));
  $("active").textContent = s.counts.active + (s.counts.active === 1 ? " vehicle" : " vehicles");
  drawScale(s.counts.active);

  for (const k of ["total", "in", "out"]) $(k).textContent = s.counts[k];
  $("speed").textContent = s.avg_speed_kmph ? Math.round(s.avg_speed_kmph) : "–";
  $("viol").textContent = s.violations_total;

  const sig = s.signal, manual = sig.mode === "manual";
  for (const [k, v] of [["a", sig.approach_A], ["b", sig.approach_B]]) {
    $("lamp-" + k).dataset.s = v;
    $("state-" + k).textContent = cap(v);
  }
  $("sig-mode").textContent = manual ? "Held manually" : "";
  $("sig-auto").setAttribute("aria-pressed", !manual);
  $("sig-a").setAttribute("aria-pressed", manual && sig.approach_A === "GREEN");
  $("sig-b").setAttribute("aria-pressed", manual && sig.approach_B === "GREEN");

  const top = Math.max(1, ...TYPES.map(([k]) => s.class_counts[k] || 0));
  $("types").innerHTML = TYPES.map(([k, label]) => {
    const n = s.class_counts[k] || 0;
    return `<li><span>${label}</span><span class="num">${n}</span><div class="rail"><i style="--c:var(--${k});width:${n / top * 100}%"></i></div></li>`;
  }).join("");

  history_ = s.density_history;
  drawChart();
}

function drawChart() {
  const c = $("chart"), dpr = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (!w) return;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  g.font = "14px Barlow, sans-serif";
  const L = 30, B = 24, T = 8, pw = w - L, ph = h - B - T, SPAN = 180;
  const max = Math.max(limits.high_min + 2, ...history_.map((p) => p.count));
  const y = (n) => T + ph - n / max * ph;
  g.textAlign = "right"; g.textBaseline = "middle";
  for (const n of [0, limits.low_max, limits.high_min]) {
    g.fillStyle = color("line"); g.fillRect(L, Math.round(y(n)), pw, 1);
    g.fillStyle = color("muted"); g.fillText(n, L - 8, y(n));
  }
  g.textBaseline = "alphabetic";
  for (const [t, label] of [[180, "3 min ago"], [90, "90 s"], [0, "now"]]) {
    g.textAlign = t === 180 ? "left" : t ? "center" : "right";
    g.fillText(label, L + pw * (1 - t / SPAN), h - 4);
  }
  if (!history_.length) return;
  const end = history_[history_.length - 1].ts, bw = pw / SPAN;
  for (const p of history_) {
    const x = L + pw - (end - p.ts + 1) * bw;
    if (x < L - 1) continue;
    g.fillStyle = color(p.density.toLowerCase()) || color("muted");
    const top = Math.min(y(p.count), y(0) - 2);
    g.fillRect(x, top, Math.max(bw - 1, 1), y(0) - top);
  }
}

async function refreshViolations() {
  const r = await api("/api/violations?limit=60");
  if (!r.ok) return;
  const list = r.data.violations, sig = list.map((v) => v.id).join();
  if (sig === lastViolations) return;
  lastViolations = sig;
  $("vempty").hidden = !!list.length;
  $("vlist").innerHTML = list.map((v) => {
    const speed = v.type === "OVERSPEED" ? `${Math.round(v.speed_kmph)} km/h in a ${Math.round(v.limit_kmph)} zone`
      : v.speed_kmph > 1 ? `${Math.round(v.speed_kmph)} km/h` : "";
    const img = v.has_image ? `<img src="/api/violations/${v.id}/image" alt="" loading="lazy">` : `<span class="noimg"></span>`;
    return `<li>${img}<div><strong>${esc(VIOLATION[v.type] || v.type)}</strong><p>${esc(speed)}</p><p class="muted">${esc(cap(v.vehicle || "vehicle"))} ${esc(v.track_id)}, ${esc(v.time)}</p></div></li>`;
  }).join("");
}

function on(id, url, body, msg) {
  $(id).addEventListener("click", async () => {
    const r = await api(url, body);
    toast(r.ok ? msg : r.error, !r.ok);
    refresh(); refreshViolations();
  });
}
$("btn-run").addEventListener("click", async () => {
  const r = await api("/api/run", { running: paused });
  if (!r.ok) toast(r.error, true);
  refresh();
});
on("sig-auto", "/api/signal", { mode: "auto" }, "Signals are automatic");
on("sig-a", "/api/signal", { mode: "manual", A: "GREEN", B: "RED" }, "Main road held on green");
on("sig-b", "/api/signal", { mode: "manual", A: "RED", B: "GREEN" }, "Side road held on green");
on("btn-clear", "/api/violations/clear", {}, "Violations cleared");
on("btn-reset", "/api/reset", {}, "Counts reset");
$("btn-full").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if ($("stage").requestFullscreen) $("stage").requestFullscreen().catch(() => {});
  else window.open("/api/video_feed", "_blank");       // iPhone has no element full screen
});
addEventListener("resize", drawChart);

async function loop(fn, ms) { if (!document.hidden) await fn(); setTimeout(() => loop(fn, ms), ms); }
loadLimits().then(() => { loop(refresh, 700); loop(refreshViolations, 1500); });

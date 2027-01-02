"use strict";
const $ = (id) => document.getElementById(id);

async function api(url, body) {
  const opts = body instanceof FormData ? { method: "POST", body }
    : body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : undefined;
  try {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => null);
    return { ok: res.ok, data, error: res.ok ? "" : (data && data.error) || "The server refused the request" };
  } catch (_) {
    return { ok: false, data: null, error: "Cannot reach the server. Is main.py still running?" };
  }
}

let toastTimer;
function toast(msg, bad) {
  const el = $("toast");
  el.textContent = msg;
  el.className = "toast show" + (bad ? " bad" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), bad ? 5000 : 2500);
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const fileName = (p) => String(p || "").split("/").pop();

function showStatus(sys) {
  const el = $("status");
  let text = "Offline", cls = "bad";
  if (sys) {
    if (sys.mode === "loading" || sys.mode === "initialising") [text, cls] = ["Loading model", "warn"];
    else if (sys.paused) [text, cls] = ["Stopped", "warn"];
    else if (!sys.connected) [text, cls] = ["No video", "bad"];
    else if (sys.mode === "demo") [text, cls] = ["Simulated", "warn"];
    else [text, cls] = ["Live", "ok"];
  }
  el.textContent = text;
  el.className = "status " + cls;
}

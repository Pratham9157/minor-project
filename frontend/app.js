/* PlantarView – dependency-free SPA. Token kept in sessionStorage (cleared when the tab closes).
   The server API still uses /api/patients for the person records; the interface calls them people. */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const app = $("#app");
const state = { token: sessionStorage.getItem("fa_token"), user: JSON.parse(sessionStorage.getItem("fa_user") || "null"), perms: [] };
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const esc = (v) => (v === null || v === undefined ? "" : String(v)).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, nd = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : typeof v === "number" ? v.toFixed(nd) : esc(v));
const dt = (s) => (s ? new Date(s).toLocaleString() : "–");
const initials = (name) => esc((name || "?").trim().split(/\s+/).filter((w) => /^[\p{L}\p{N}]/u.test(w)).slice(0, 2).map((w) => w[0]).join("").toUpperCase());
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const sideName = (s) => (s === "L" ? "Left" : s === "R" ? "Right" : esc(s));

function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = err ? "err" : ""; t.hidden = false;
  clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 4500);
}

async function api(path, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (state.token) headers.Authorization = "Bearer " + state.token;
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const r = await fetch(path, Object.assign({}, opts, { headers }));
  if (r.status === 401 && !path.endsWith("/auth/login")) { logout(); throw new Error("Your session has expired. Please sign in again."); }
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(msg);
  }
  if (opts.raw) return r;
  return r.status === 204 ? null : r.json();
}

const can = (p) => state.perms.includes(p) || state.perms.includes("*");

function logout() {
  sessionStorage.clear(); state.token = null; state.user = null; state.perms = [];
  location.hash = "#/login";
}

async function loadMe() {
  const info = await api("/api/system/info");
  state.perms = info.permissions; state.sys = info;
  $("#who").textContent = `${state.user.full_name} (${state.user.role})`;
  $("#avatar").innerHTML = initials(state.user.full_name);
  $$("[data-perm]").forEach((a) => (a.hidden = !can(a.dataset.perm)));
}

const head = (title, sub, actions = "") =>
  `<div class=page-head><div><h1>${title}</h1>${sub ? `<div class=sub>${sub}</div>` : ""}</div><span class=spacer></span><div class=row>${actions}</div></div>`;

function clickableRows(prefix) {
  $$("tr.click").forEach((tr) => {
    tr.tabIndex = 0;
    tr.onclick = () => (location.hash = prefix + tr.dataset.id);
    tr.onkeydown = (e) => { if (e.key === "Enter") tr.onclick(); };
  });
}

// ------------------------------------------------------------------ landing: animated pressure map
// A synthetic footprint drawn as plate sensor cells. Pressure builds from heel to toe the way a real
// step does, then the peak-pressure picture holds. Illustration only, not recorded data.
function heatFoot(cv) {
  const C = 26, R = 60, S = 11, G = 2;
  const dpr = window.devicePixelRatio || 1;
  cv.width = C * S * dpr; cv.height = R * S * dpr;
  const ctx = cv.getContext("2d"); ctx.scale(dpr, dpr);
  const k = R / C; // makes distances isotropic in sensor cells
  const E = (u, v, cx, cy, rx, ry) => ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2 <= 1;
  const inside = (u, v) => E(u, v, .5, .14, .3, .135) || E(u, v, .62, .42, .25, .22) || E(u, v, .5, .655, .41, .125) ||
    E(u, v, .25, .845, .13, .075) || E(u, v, .46, .835, .07, .05) || E(u, v, .59, .815, .065, .045) ||
    E(u, v, .71, .785, .06, .04) || E(u, v, .81, .75, .055, .035);
  // [u, v, amplitude, sigma in u units]
  const blobs = [[.5, .12, 1, .15], [.68, .42, .22, .12], [.3, .66, .75, .09], [.47, .67, .9, .09], [.66, .645, .5, .09],
    [.25, .85, .85, .08], [.46, .835, .3, .05], [.59, .815, .25, .045], [.71, .785, .2, .04]];
  const N = C * R, val = new Float32Array(N), vpos = new Float32Array(N), mask = new Uint8Array(N), peak = new Float32Array(N);
  let mx = 0;
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const i = r * C + c, u = (c + .5) / C, v = 1 - (r + .5) / R;
    vpos[i] = v;
    if (!inside(u, v)) continue;
    mask[i] = 1;
    let p = .07;
    for (const [bu, bv, a, s] of blobs) p += a * Math.exp(-(((u - bu) ** 2) + ((v - bv) * k) ** 2) / (2 * s * s));
    val[i] = p; mx = Math.max(mx, p);
  }
  for (let i = 0; i < N; i++) val[i] /= mx;
  const stops = [[0, [30, 53, 87]], [.3, [31, 122, 140]], [.55, [108, 179, 107]], [.78, [227, 165, 43]], [1, [200, 56, 44]]];
  const col = (x) => {
    x = Math.min(1, Math.max(0, x));
    for (let k = 1; k < stops.length; k++) if (x <= stops[k][0]) {
      const [a, ca] = stops[k - 1], [b, cb] = stops[k], f = (x - a) / (b - a);
      return `rgb(${ca.map((q, j) => Math.round(q + (cb[j] - q) * f)).join(",")})`;
    }
    return "rgb(200,56,44)";
  };
  const draw = (alpha) => {
    ctx.clearRect(0, 0, C * S, R * S);
    for (let i = 0; i < N; i++) {
      const x = (i % C) * S, y = Math.floor(i / C) * S;
      if (!mask[i]) { ctx.globalAlpha = 1; ctx.fillStyle = "rgba(255,255,255,.06)"; ctx.fillRect(x + S / 2 - 1, y + S / 2 - 1, 2, 2); continue; }
      const p = peak[i];
      ctx.globalAlpha = p < .04 ? 1 : alpha;
      ctx.fillStyle = p < .04 ? "rgba(255,255,255,.07)" : col(p);
      ctx.fillRect(x + G / 2, y + G / 2, S - G, S - G);
    }
    ctx.globalAlpha = 1;
  };
  if (reducedMotion()) { peak.set(val); draw(1); return; }
  const SWEEP = 2600, HOLD = 2800, FADE = 700, T = SWEEP + HOLD + FADE;
  const t0 = performance.now(); let cycle = -1;
  const tick = (now) => {
    if (!cv.isConnected) return;
    const el = now - t0, k = Math.floor(el / T), t = el % T;
    if (k !== cycle) { cycle = k; peak.fill(0); }
    if (t < SWEEP) {
      const c = -.15 + 1.3 * (t / SWEEP);
      for (let i = 0; i < N; i++) if (mask[i]) peak[i] = Math.max(peak[i], val[i] * Math.exp(-(((vpos[i] - c) / .16) ** 2)));
      draw(1);
    } else if (t < SWEEP + HOLD) draw(1);
    else draw(1 - (t - SWEEP - HOLD) / FADE);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function revealOnScroll() {
  const els = $$(".reveal");
  if (reducedMotion() || !("IntersectionObserver" in window)) return els.forEach((e) => e.classList.add("in"));
  const io = new IntersectionObserver((entries) => entries.forEach((en) => {
    if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); }
  }), { threshold: .2 });
  els.forEach((e) => io.observe(e));
}

// ------------------------------------------------------------------ views
const views = {};

views.login = () => {
  $("#topbar").hidden = true;
  app.innerHTML = `
  <section class=hero>
    <div>
      <div class=brand><span class=mark aria-hidden=true><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>PlantarView</div>
      <h1>See where the foot carries its load.</h1>
      <p class=lede>Upload a barefoot walk recorded on the OHM 3000 plate. You get a risk level with the reason for every point,
        a nine-region pressure breakdown set against 55 healthy adults, and an insole design in millimetres.</p>
      <div class="card signin">
        <h2>Sign in</h2>
        <form id=f><div class=fields>
          <div><label for=u>Email</label><input id=u name=username type=email autocomplete=username required></div>
          <div><label for=pw>Password</label><input id=pw name=password type=password autocomplete=current-password required></div></div>
          <button type=submit>Sign in</button></form>
        <p class=note>Research prototype. Not a medical device.</p>
      </div>
    </div>
    <figure class=plate>
      <canvas id=heat role=img aria-label="Illustration: plantar pressure building from heel to toe during one step"></canvas>
      <div class=legend><div class=bar></div><div class=ends><span>Low pressure</span><span>High</span></div></div>
      <figcaption class=caption>Illustration of one step on the plate: pressure builds from the heel to the toes.</figcaption>
    </figure>
    <button class=scroll-cue type=button id=more>How it works</button>
  </section>
  <section class=how id=how>
    <h2 class=reveal>From one step to an insole design</h2>
    <p class=reveal>A pressure plate records hundreds of frames per step. Nobody can read that by eye, so the software does the reading
      and shows its working at each stage.</p>
    <div class=steps>
      <div class="step reveal"><div class=num>1</div><h3>Clean the recording</h3>
        <p>Removes sensor artefacts, finds the step and turns every footprint to the same heel-to-toe position.</p></div>
      <div class="step reveal"><div class=num>2</div><h3>Measure each region</h3>
        <p>Splits the sole into nine regions and measures 120 quantities per foot, each compared with healthy adults.</p></div>
      <div class="step reveal"><div class=num>3</div><h3>Grade the risk</h3>
        <p>Applies the IWGDF 2023 categories and pressure rules, then gives Low, Moderate or High with its reasons.</p></div>
      <div class="step reveal"><div class=num>4</div><h3>Draft the insole</h3>
        <p>Turns the numbers into a removable-plug insole: size, arch fill, metatarsal support and the plugs to take out under each hotspot, checked with a small FE model.</p></div>
    </div>
    <div class="trace reveal">
      <div><h3>Every point has a reason</h3><p>The risk level lists what added to the score, so a clinician can check each step.</p></div>
      <div><h3>Roles and an audit log</h3><p>Technicians upload, clinicians review, admins manage staff. Every action is recorded.</p></div>
      <div><h3>Runs on one machine</h3><p>No internet connection is needed. Recordings stay on the computer that analyses them.</p></div>
    </div>
  </section>
  <footer class=landing-foot>PlantarView is a research prototype for plantar pressure screening. It supports, and does not replace, clinical judgement.</footer>`;
  heatFoot($("#heat"));
  revealOnScroll();
  $("#more").onclick = () => $("#how").scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth" });
  $("#f").onsubmit = async (e) => {
    e.preventDefault();
    try {
      const r = await api("/api/auth/login", { method: "POST", body: new URLSearchParams(new FormData(e.target)) });
      state.token = r.access_token; state.user = r.user;
      sessionStorage.setItem("fa_token", r.access_token); sessionStorage.setItem("fa_user", JSON.stringify(r.user));
      location.hash = "#/people";
    } catch (err) { toast(err.message, true); }
  };
};

views.people = async () => {
  app.innerHTML = head("People", "Everyone who has been recorded on the plate.",
      can("patient:write") ? '<a class=btn href="#/people/new">Add person</a>' : "") +
    `<div class=card><label for=q>Search</label><input id=q placeholder="Name or ID" autocomplete=off></div>
     <div class="card flush" id=list><p class=empty>Loading…</p></div>`;
  const load = async () => {
    const q = $("#q").value.trim();
    const r = await api("/api/patients" + (q ? "?q=" + encodeURIComponent(q) : ""));
    $("#list").innerHTML = r.items.length ? `<table><tr><th>Name</th><th>ID</th><th class=n>Age</th><th>Diabetes</th><th class=n>Assessments</th><th>Last risk</th><th>Updated</th></tr>
      ${r.items.map((p) => `<tr class=click data-id=${p.id}><td><span class=name-cell><span class=initials>${initials(p.full_name)}</span>${esc(p.full_name)}</span></td>
       <td>${esc(p.external_id || "–")}</td><td class=n>${fmt(p.age, 0)}</td>
       <td>${p.diabetes ? "Yes" : "No"}</td><td class=n>${p.n_assessments}</td><td>${p.last_risk ? `<span class="pill ${p.last_risk}">${p.last_risk}</span>` : "–"}</td>
       <td class="small muted">${dt(p.updated_at)}</td></tr>`).join("")}</table>
       <p class="muted small" style="padding:10px 24px;margin:0;border-top:1px solid var(--rule-soft)">${plural(r.total, "person", "people")}</p>`
      : `<p class=empty>${q ? "Nobody matches that search." : "No one has been added yet. Use Add person to start."}</p>`;
    clickableRows("#/people/");
  };
  let h; $("#q").oninput = () => { clearTimeout(h); h = setTimeout(load, 250); };
  await load();
};

const PERSON_FIELDS = [
  ["full_name", "Full name *", "text"], ["external_id", "ID or record number", "text"], ["date_of_birth", "Date of birth", "date"],
  ["sex", "Sex", "select:|female|male|other"], ["phone", "Phone", "text"], ["address", "Address", "text"],
  ["height_cm", "Height (cm)", "number"], ["weight_kg", "Weight (kg)", "number"], ["shoe_size_eu", "Shoe size (EU)", "number"],
  ["diabetes_type", "Diabetes type", "select:|type 1|type 2|other"], ["diabetes_years", "Years since diagnosis", "number"], ["hba1c", "HbA1c (%)", "number"],
];
const CLINICAL_FLAGS = [
  ["diabetes", "Diabetes mellitus"], ["lops", "Loss of protective sensation (monofilament)"], ["pad", "Peripheral artery disease"],
  ["deformity", "Foot deformity"], ["prior_ulcer", "History of foot ulcer"], ["prior_amputation", "Lower-extremity amputation"],
  ["esrd", "End-stage renal disease"],
];

function personForm(p = {}) {
  const field = ([k, lbl, type]) => {
    const v = p[k] ?? "";
    if (type.startsWith("select:")) {
      const opts = type.slice(7).split("|");
      return `<div><label for=f_${k}>${lbl}</label><select id=f_${k} name=${k}>${opts.map((o) => `<option ${o === v ? "selected" : ""} value="${esc(o)}">${esc(o || "–")}</option>`).join("")}</select></div>`;
    }
    return `<div><label for=f_${k}>${lbl}</label><input id=f_${k} name=${k} type=${type} ${type === "number" ? 'step="any"' : ""} value="${esc(v)}"></div>`;
  };
  return `<form id=pf><div class=card><h2>About this person</h2><div class=grid3>${PERSON_FIELDS.map(field).join("")}</div></div>
   <div class=card><h2>Health history</h2><p class=section-note>These answers set the IWGDF risk category, so fill in what is known.</p>
   <div class=grid2>${CLINICAL_FLAGS.map(([k, l]) => `<label class=check><input type=checkbox name=${k} ${p[k] ? "checked" : ""}>${l}</label>`).join("")}</div>
   <div style="margin-top:16px"><label for=f_oc>Other conditions</label><textarea id=f_oc name=other_conditions rows=2>${esc(p.other_conditions || "")}</textarea></div>
   <div style="margin-top:12px"><label for=f_notes>Notes</label><textarea id=f_notes name=notes rows=2>${esc(p.notes || "")}</textarea></div></div>
   <div class=row><button type=submit>${p.id ? "Save changes" : "Add person"}</button><a class="btn secondary" href="${p.id ? "#/people/" + p.id : "#/people"}">Cancel</a></div></form>`;
}

function readPersonForm(form) {
  const fd = new FormData(form), out = {};
  PERSON_FIELDS.forEach(([k, , type]) => {
    const v = (fd.get(k) || "").toString().trim();
    out[k] = v === "" ? null : type === "number" ? Number(v) : v;
  });
  CLINICAL_FLAGS.forEach(([k]) => (out[k] = fd.get(k) === "on"));
  out.other_conditions = fd.get("other_conditions") || null; out.notes = fd.get("notes") || null;
  return out;
}

views.personNew = () => {
  app.innerHTML = head("Add person", "Only the name is required. Health history can be added later.") + personForm();
  $("#pf").onsubmit = async (e) => {
    e.preventDefault();
    try { const p = await api("/api/patients", { method: "POST", json: readPersonForm(e.target) }); toast("Person added"); location.hash = "#/people/" + p.id; }
    catch (err) { toast(err.message, true); }
  };
};

views.personEdit = async (id) => {
  const p = await api("/api/patients/" + id);
  app.innerHTML = head("Edit " + esc(p.full_name)) + personForm(p);
  $("#pf").onsubmit = async (e) => {
    e.preventDefault();
    try { await api("/api/patients/" + id, { method: "PATCH", json: readPersonForm(e.target) }); toast("Changes saved"); location.hash = "#/people/" + id; }
    catch (err) { toast(err.message, true); }
  };
};

const ACCEPT = ".xlsx,.xlsm,.csv,.txt,.npy,.nii";
const dropZone = (name, title) => `<label class=drop data-drop>
  <input type=file name=${name} multiple accept="${ACCEPT}" aria-label="${title} recordings">
  <span class=side>${title}</span><span class=hint>Drop .xlsx recordings here or click to choose. Several trials are allowed.</span>
  <span class=files></span></label>`;

views.person = async (id) => {
  const [p, list] = await Promise.all([api("/api/patients/" + id), api(`/api/patients/${id}/assessments`)]);
  const flags = CLINICAL_FLAGS.filter(([k]) => p[k]).map(([, l]) => l);
  const sub = [p.external_id && "ID " + esc(p.external_id), p.age != null && `${fmt(p.age, 0)} years`, plural(list.length, "assessment", "assessments")].filter(Boolean).join(", ");
  app.innerHTML = head(esc(p.full_name), sub,
      (can("patient:write") ? `<a class="btn secondary" href="#/people/${id}/edit">Edit details</a>` : "") +
      (can("patient:delete") ? `<button class=danger id=del>Delete</button>` : "")) +
   `<div class=split><div class=card><h2>Details</h2><dl class=facts>
     <dt>Sex</dt><dd>${esc(p.sex || "–")}</dd>
     <dt>Height and weight</dt><dd>${fmt(p.height_cm, 0)} cm, ${fmt(p.weight_kg, 1)} kg</dd>
     <dt>Diabetes</dt><dd>${p.diabetes ? `Yes${p.diabetes_type ? ", " + esc(p.diabetes_type) : ""}${p.diabetes_years ? ", " + fmt(p.diabetes_years, 0) + " years" : ""}` : "No"}</dd>
     <dt>Risk factors</dt><dd>${flags.length ? flags.map(esc).join("; ") : "None recorded"}</dd>
     <dt>Notes</dt><dd>${esc(p.notes || "–")}</dd></dl></div>
   <div class=card><h2>New assessment</h2>${can("assessment:create") ? `
     <form id=af><div class=grid2>${dropZone("left", "Left foot")}${dropZone("right", "Right foot")}</div>
       <details><summary>Device settings</summary><p class=section-note style="margin:8px 0 10px">Defaults are for the OHM 3000 (7.04 mm sensors, 50 Hz, kPa). Change them only for another device.</p><div class=grid3>
         <div><label>Sensor pitch X (mm)</label><input name=pitch_x_mm type=number step=any placeholder="7.04"></div>
         <div><label>Sensor pitch Y (mm)</label><input name=pitch_y_mm type=number step=any placeholder="7.04"></div>
         <div><label>Frame rate (Hz)</label><input name=fps type=number step=any placeholder="50"></div>
         <div><label>Raw unit to kPa factor</label><input name=unit_to_kpa type=number step=any placeholder="1.0"></div>
         <label class=check style="align-self:end"><input type=checkbox name=calibrated>Device values confirmed</label></div></details>
       <div style="margin-top:14px"><label for=an>Notes</label><input id=an name=notes placeholder="Optional, for example footwear or walking aid"></div>
       <div class=row style="margin-top:16px"><button id=go type=submit>Upload and analyse</button><span class="muted small">Analysis takes about 20 s per foot.</span></div></form>`
     : '<p class=muted>Your role cannot create assessments.</p>'}</div></div>
   <div class="card flush"><div class=card-head><h2>Assessments</h2></div>${list.length ? `<table><tr><th>No.</th><th>Date</th><th>Files</th><th>Status</th><th>IWGDF</th><th>Overall risk</th><th>Reviewed</th></tr>
     ${list.map((a) => `<tr class=click data-id=${a.id}><td>#${a.id}</td><td>${dt(a.created_at)}</td><td class=small>${a.recordings.map((r) => sideName(r.side) + ": " + esc(r.original_filename)).join("<br>")}</td>
       <td><span class="pill ${a.status}">${a.status}</span></td><td>${a.iwgdf_category ?? "–"}</td>
       <td>${a.overall_level ? `<span class="pill ${a.overall_level}">${a.overall_level}</span>` : "–"}</td><td>${a.reviewed_at ? "Yes" : "–"}</td></tr>`).join("")}</table>`
     : '<p class=empty>No assessments yet. Upload a recording to start one.</p>'}</div>`;
  clickableRows("#/assessments/");
  $$("[data-drop]").forEach((z) => {
    const inp = $("input", z), out = $(".files", z);
    inp.onchange = () => { out.textContent = Array.from(inp.files).map((f) => f.name).join(", "); z.classList.toggle("has", inp.files.length > 0); };
    ["dragenter", "dragover"].forEach((ev) => z.addEventListener(ev, () => z.classList.add("over")));
    ["dragleave", "drop"].forEach((ev) => z.addEventListener(ev, () => z.classList.remove("over")));
  });
  if ($("#del")) $("#del").onclick = async () => {
    if (!confirm(`Delete ${p.full_name} and all their assessments? This cannot be undone.`)) return;
    try { await api("/api/patients/" + id, { method: "DELETE" }); toast("Deleted"); location.hash = "#/people"; } catch (err) { toast(err.message, true); }
  };
  if ($("#af")) $("#af").onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const picked = (k) => fd.getAll(k).filter((f) => f && f.size);
    if (!picked("left").length && !picked("right").length) return toast("Choose at least one recording for the left or right foot.", true);
    for (const k of ["left", "right"]) { const keep = picked(k); fd.delete(k); keep.forEach((f) => fd.append(k, f)); }
    for (const k of ["pitch_x_mm", "pitch_y_mm", "fps", "unit_to_kpa"]) if (!fd.get(k)) fd.delete(k);
    fd.set("calibrated", fd.get("calibrated") === "on" ? "true" : "false");
    $("#go").disabled = true; $("#go").textContent = "Uploading…";
    try { const a = await api(`/api/patients/${id}/assessments`, { method: "POST", body: fd }); location.hash = "#/assessments/" + a.id; }
    catch (err) { toast(err.message, true); $("#go").disabled = false; $("#go").textContent = "Upload and analyse"; }
  };
};

async function openAuthed(path, download) {
  const r = await api(path, { raw: true });
  const blob = await r.blob(); const url = URL.createObjectURL(blob);
  if (download) { const a = document.createElement("a"); a.href = url; a.download = download; a.click(); }
  else window.open(url, "_blank");
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

const stat = (k, v, unit = "") => `<div class=stat><div class=k>${k}</div><div class=v>${v}${unit ? `<small>${unit}</small>` : ""}</div></div>`;

function riskScale(score) {
  // Score points: Low 0-2, Moderate 3-5, High 6 and above. The bar shows 0-7 with the marker centred on the score.
  const pos = ((Math.min(Math.max(score, 0), 7) + .5) / 8) * 100;
  return `<div class=scale-wrap><div class=scale role=img aria-label="Risk score ${score}"><span></span><span></span><span></span>
    <div class=marker style="left:${pos}%"><b>Score ${score}</b><i></i></div></div>
    <div class=scale-labels><span>Low, 0 to 2</span><span>Moderate, 3 to 5</span><span>High, 6+</span></div></div>`;
}

function layersBlock(c) {
  if (!c) return "";
  const hv = c.hallux_valgus || {};
  return `<div class=layers><h3>Analysis layers</h3>
    <table><tr><th>Layer</th><th>Finding</th><th>Drives in the insole</th></tr>
    ${c.summary.map((r) => `<tr class="${r.flag ? "flag" : ""}"><td>${r.flag ? '<span class=dot aria-label=flagged></span>' : '<span class="dot off"></span>'}${esc(r.layer)}</td><td>${esc(r.finding)}</td><td class=small>${esc(r.insole)}</td></tr>`).join("")}</table>
    ${hv.available ? `<p class="muted small">${esc(hv.note)} Validation: error ${fmt(hv.validation.mae_deg, 1)}° (guessing the average: ${fmt(hv.validation.baseline_mae_deg, 1)}°), AUROC ${fmt(hv.validation.auroc_hva_ge_30, 2)} for an angle of 30° or more.${hv.outside_training_range ? " This foot is outside the range the model was trained on." : ""}</p>` : ""}
    ${c.anomalies && c.anomalies.available ? `<p class="muted small">Local anomalies: areas where this foot's load differs from ${esc(c.anomalies.reference)} by more than ${c.anomalies.z_threshold} SD over an area larger than expected by chance (about ${Math.round((c.anomalies.healthy_false_flag_rate || 0) * 100)}% of healthy feet are flagged).</p>` : ""}
  </div>`;
}

const isPlugSpec = (spec) => parseFloat(spec.spec_version || "0") >= 3;

function plugInsoleBlock(spec) {
  const ins = spec.insole, ar = ins.arch_support, met = ins.metatarsal_support || { type: "none" };
  const [top, plug] = ins.layers, att = ins.attachment_layer;
  const els = ins.offloading_elements;
  const removed = els.reduce((n, e) => n + e.removed_plugs_mm.length, 0);
  const layerRow = (l) => `<tr><td>${esc(l.layer)}</td><td>${esc(l.material)}</td><td class=n>${fmt(l.thickness_mm, 0)}</td><td class=n>${l.shore_a ?? "–"}</td></tr>`;
  const verdictPill = (v) => `<span class="pill ${v === "fail" ? "High" : "Low"}">${esc(v)}</span>`;
  const rows = els.map((e) => {
    const fc = e.fe_check;
    const check = fc ? `<td class=n>${fmt(fc.p_before, 0)} → ${fmt(fc.p_after, 0)}</td><td class=n>−${fc.reduction_pct}% <span class="muted small">(${fc.range_pct[0]}–${fc.range_pct[1]}%)</span></td><td>${verdictPill(fc.verdict)}<br><span class="muted small">target met in ${Math.round(fc.share_cases_meeting_target * 100)}% of ${fc.n_cases} tissue cases</span></td>`
      : `<td colspan=3 class="muted small">FE check off: Lin et al. 2013 design only</td>`;
    const warn = fc && fc.warning ? `<tr><td colspan=6 class="warn small">${esc(e.id)}: ${esc(fc.warning)}</td></tr>` : "";
    return `<tr><td><b>${esc(e.id)}</b> ${esc(e.label)}<br><span class="muted small">${esc(e.source.join(", "))}</span></td><td class=n>${e.removed_plugs_mm.length}</td>${check}<td class=small>${esc(e.method)}</td></tr>${warn}`;
  }).join("");
  return `<div class=insole><h3>Suggested insole</h3>
    <div class=stats>${stat("Insole length", fmt(ins.length_mm, 0), "mm")}${stat("Width", fmt(ins.width_mm, 0), "mm")}${stat("EU size", fmt(ins.shoe_size_eu_estimate, 1))}
      ${stat("Total thickness", fmt(ins.total_thickness_mm, 0), "mm")}${stat("Heel cup", fmt(ins.heel_cup_depth_mm, 0), "mm")}
      ${stat("Plugs", ins.plug_count ?? "–")}${stat("Plugs removed", removed)}</div>
    <div class=grid2><div><h4>Layers (top to bottom)</h4><table><tr><th>Layer</th><th>Material</th><th class=n>mm</th><th class=n>Shore A</th></tr>
      ${layerRow(top)}${layerRow({ ...att, shore_a: null })}${layerRow(plug)}</table>
      <p class="muted small">The plug layer is cut into ${fmt(ins.plug_size_mm, 0)} × ${fmt(ins.plug_size_mm, 0)} mm plugs that can be taken out (Lin et al. 2013). No wedge or post: wedges correct posture and raised rearfoot pressure in Bonanno et al. 2012; the rolling pattern is reported above.</p></div>
    <div><h4>Arch fill</h4><p class=small><b>${fmt(ar.height_mm, 0)} mm</b> (range ${ar.added_height_mm.join("–")} mm) over the inner midfoot, apex at (${ar.apex_mm.join(", ")}) mm, ${esc(ar.material)}. Arch type: <b>${esc(ar.arch_type)}</b>, reported for the orthotist; no source gives a height per arch type.</p>
      <h4>Metatarsal support</h4>${met.type === "none" ? `<p class="muted small">None (${esc(met.reason)}).</p>` :
      `<p class=small><b>${esc(met.type.replace(/_/g, " "))}</b>, ${esc(met.shape)}, centred at (${met.center_mm.join(", ")}) mm, ${met.size_mm.join(" × ")} mm, ${fmt(met.height_mm, 0)} mm high, ${esc(met.material)}.
       Front edge ${met.distal_edge_offset_proximal_to_metatarsal_head_mm} mm and apex ${met.apex_offset_proximal_to_metatarsal_head_mm} mm behind the metatarsal heads. Reason: ${esc(met.reason)}.</p>`}</div></div>
    <h4>Plugs removed and FE check</h4>${rows ? `<table><tr><th>Site</th><th class=n>Plugs out</th><th class=n>Peak kPa, barefoot → insole</th><th class=n>Reduction (5th–95th %)</th><th>Verdict</th><th>Method</th></tr>${rows}</table>
      <p class="muted small">Pass: at least 25% lower and below 400 kPa; optimum: also below 200 kPa (Liu et al. 2025, after Bus et al.). The FE model compares designs for the same load; it does not predict in-shoe pressure. Tissue stiffness, thickness and bone size are sampled because a plate cannot measure them.</p>`
      : '<p class="muted small">No hotspot or overload cluster: the base insole is used with every plug in place.</p>'}
    ${(spec.footwear_advice || []).length ? `<h4>Footwear</h4><ul class=findings>${spec.footwear_advice.map((x) => `<li class=small>${esc(x)}</li>`).join("")}</ul>` : ""}
    <p class="muted small">Targets after fitting: in-shoe peak below ${spec.targets.inshoe_peak_kpa_max} kPa and at least ${spec.targets.hotspot_reduction_pct_min}% lower at each hotspot (${esc(spec.targets.basis)}). Check by ${esc(spec.targets.verify_with || "re-recording with the insole")}.</p>
    <details><summary>Why these values</summary><ul>${spec.rationale.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></details>
    <details><summary>Where every number comes from</summary><table><tr><th>Parameter</th><th>Value</th><th>Kind</th><th>Source</th></tr>${(spec.parameter_sources || []).map((p) => `<tr><td class=small>${esc(p.parameter)}</td><td class=small>${esc(String(p.value))}</td><td class=small>${esc(p.kind)}</td><td class=small>${esc(p.source)}</td></tr>`).join("")}</table></details>
    <details><summary>Sources</summary><ul>${(spec.references || []).map((r) => `<li class=small>${esc(r)}</li>`).join("")}</ul></details>`;
}

function insoleBlock(spec) {
  if (isPlugSpec(spec)) return plugInsoleBlock(spec);
  if (!spec.insole.layers) return `<div class=insole><h3>Suggested insole</h3><p class="muted small">This assessment was made with an earlier version of the insole design. Use "Run again" to get the full design.</p>`;
  const ins = spec.insole, ar = ins.arch_support, met = ins.metatarsal_support || { type: "none" };
  const layers = (ins.layers || []).map((l) => `<tr><td>${esc(l.layer)}</td><td>${esc(l.material)}</td><td class=n>${fmt(l.thickness_mm, 0)}</td><td class=n>${l.shore_a} (${l.shore_a_range.join("–")})</td></tr>`).join("");
  const els = ins.offloading_elements.map((e) => `<tr><td><b>${esc(e.id)}</b> ${esc(e.label)}<br><span class="muted small">${esc(e.regions_addressed.map((r) => r.replace(/_/g, " ")).join(", "))}</span></td>
    <td>${esc(e.type.replace(/_/g, " "))}, ${esc(e.shape)}</td><td class=n>${e.center_mm[0]}, ${e.center_mm[1]}</td><td class=n>${e.size_mm[0]} × ${e.size_mm[1]}</td>
    <td class=n>${fmt(e.cutout_depth_mm, 0)}</td><td class=n>≤ ${e.padding_max_shore_a}</td><td class=small>${esc(e.source.join(", "))}</td></tr>`).join("");
  return `<div class=insole><h3>Suggested insole</h3>
    <div class=stats>${stat("Insole length", fmt(ins.length_mm, 0), "mm")}${stat("Width", fmt(ins.width_mm, 0), "mm")}${stat("EU size", fmt(ins.shoe_size_eu_estimate, 0))}
      ${stat("Total thickness", fmt(ins.total_thickness_mm, 0), "mm")}${stat("Heel cup", fmt(ins.heel_cup_depth_mm, 0), "mm")}
      ${stat("Medial post", fmt(ins.posting.medial_rearfoot_wedge_deg, 0), "°")}${stat("Lateral wedge", fmt(ins.posting.lateral_wedge_deg, 0), "°")}</div>
    <div class=grid2><div><h4>Layers</h4><table><tr><th>Layer</th><th>Material</th><th class=n>mm</th><th class=n>Shore A</th></tr>${layers}</table></div>
    <div><h4>Arch support</h4><p class=small><b>${esc(ar.type)}</b> (${esc(ar.arch_type)} arch). Start at <b>${fmt(ar.cad_starting_value_mm, 0)} mm</b> added height (range ${ar.added_height_mm.join("–")} mm), apex at (${ar.apex_mm.join(", ")}) mm, Shore A ${ar.shore_a}.</p>
      <h4>Metatarsal support</h4>${met.type === "none" ? `<p class="muted small">None (${esc(met.reason)}).</p>` :
      `<p class=small><b>${esc(met.type.replace(/_/g, " "))}</b>, ${esc(met.shape)}, centred at (${met.center_mm.join(", ")}) mm, ${fmt(met.height_mm, 0)} mm high, ${esc(met.material)}, Shore A ${met.shore_a}.
       Front edge ${met.distal_edge_offset_proximal_to_metatarsal_head_mm} mm and apex ${met.apex_offset_proximal_to_metatarsal_head_mm} mm behind the metatarsal heads. Reason: ${esc(met.reason)}.</p>`}</div></div>
    <h4>Offloading elements</h4>${els ? `<table><tr><th>Element</th><th>Type, shape</th><th class=n>Centre x, y (mm)</th><th class=n>Size (mm)</th><th class=n>Cut-out depth (mm)</th><th class=n>Fill Shore A</th><th>Found by</th></tr>${els}</table>` : '<p class="muted small">No offloading elements needed.</p>'}
    ${(spec.footwear_advice || []).length ? `<h4>Footwear</h4><ul class=findings>${spec.footwear_advice.map((x) => `<li class=small>${esc(x)}</li>`).join("")}</ul>` : ""}
    <p class="muted small">Targets after fitting: in-shoe peak below ${spec.targets.inshoe_peak_kpa_max} kPa and at least ${spec.targets.hotspot_reduction_pct_min}% lower at each hotspot (${esc(spec.targets.basis)}).</p>
    <details><summary>Why these values</summary><ul>${spec.rationale.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></details>
    <details><summary>Sources</summary><ul>${(spec.references || []).map((r) => `<li class=small>${esc(r)}</li>`).join("")}</ul></details>`;
}

views.assessment = async (id) => {
  const a = await api("/api/assessments/" + id);
  if (a.status === "pending" || a.status === "processing") {
    app.innerHTML = head(`Assessment #${id}`) + `<div class=card><p><span class="pill ${a.status}">${a.status}</span> Analysing the recordings. This page refreshes by itself.</p></div>`;
    setTimeout(() => { if (location.hash === "#/assessments/" + id) route(); }, 2500);
    return;
  }
  if (a.status === "failed") {
    app.innerHTML = head(`Assessment #${id}`) + `<div class=card><p><span class="pill failed">failed</span></p><p class=warn>${esc(a.error)}</p>
      <p class=muted>Check that the file is a pressure recording (one sheet per frame) and that it contains a foot contact.</p>
      <div class=row><a class="btn secondary" href="#/people/${a.patient_id}">Back to person</a>
      ${can("assessment:create") ? `<button id=rerun>Run again</button>` : ""}</div></div>`;
    if ($("#rerun")) $("#rerun").onclick = async () => { await api(`/api/assessments/${id}/rerun`, { method: "POST" }); route(); };
    return;
  }
  const [rep, person] = await Promise.all([api(`/api/assessments/${id}/report`), api("/api/patients/" + a.patient_id).catch(() => null)]);
  const ov = rep.overall_risk, iw = rep.iwgdf, acq = rep.acquisition;
  const feet = Object.entries(rep.feet).map(([side, f]) => {
    const ev = f.evidence, spec = f.insole_spec, g = f.geometry, gl = ev.global;
    const used = f.trials ? f.trials.trials.find((t) => t.used) : null;
    return `<div class=card><div class="card-head foot-head"><span class=side>${sideName(side)} foot</span><span class="muted small">${esc(f.file)}</span><span class=spacer></span>
      <button class=secondary data-spec="${side}">Download insole spec (JSON)</button>
      ${isPlugSpec(spec) ? `<button class=secondary data-stl="${side}">Download insole (STL)</button>` : ""}</div>
      <div class=stats>${stat("Foot length", fmt(g.foot_length_mm, 0), "mm")}${stat("Foot width", fmt(g.foot_width_mm, 0), "mm")}
        ${stat("Peak pressure", fmt(gl.peak_max_kpa, 0), "kPa")}${stat("Arch index", fmt(gl.arch_index, 3))}${stat("Stance time", fmt(gl.stance_time_s, 2), "s")}</div>
      ${f.figures && f.figures.maps ? `<img class=fig alt="Pressure maps of the ${sideName(side).toLowerCase()} foot" src="data:image/png;base64,${f.figures.maps}">` : ""}
      <div class=grid2><div><h3>Hotspots</h3><ul class=findings>${ev.hotspots.length ? ev.hotspots.map((h) => `<li><b>${esc(h.label)}</b> <span class="pill ${h.severity === "high" ? "High" : "Moderate"}">${h.severity}</span><br><span class=small>${esc(h.reasons.join("; "))}</span></li>`).join("") : "<li class=muted>None found</li>"}</ul>
        ${(ev.notes || []).length ? `<h3>Notes</h3><ul class=findings>${ev.notes.map((n) => `<li class=small>${esc(n)}</li>`).join("")}</ul>` : ""}
        ${ev.calibration_note ? `<p class="warn small">${esc(ev.calibration_note)}</p>` : ""}
        ${(f.quality_warnings || []).length ? `<h3>Recording quality</h3><ul class=findings>${f.quality_warnings.map((w) => `<li class="warn small">${esc(w)}</li>`).join("")}</ul>` : ""}
        ${f.trials ? `<h3>Trials</h3><p class=small>${f.trials.n} trials of this foot. Analysed: <b>${esc(used ? used.file : "–")}</b> (${esc(f.trials.selection)}). ${esc(f.trials.consistency_note)}</p>` : ""}
        <h3>Model findings</h3>${f.models.length ? `<table><tr><th>Model</th><th class=n>Prob.</th><th class=n>CV AUROC</th></tr>${f.models.map((m) => `<tr><td>${esc(m.name)}<br><span class="muted small">Pattern: ${esc(m.positive_class)}. ${m.used ? "Used." : "Not used: " + esc(m.why_not_used || m.error || "")}</span>${m.used && m.top_contributions ? `<br><span class="muted small">Main drivers: ${m.top_contributions.map((c) => `${esc(c.feature.replace(/__/g, " "))} (${c.contribution > 0 ? "+" : ""}${fmt(c.contribution, 2)})`).join(", ")}</span>` : ""}</td><td class=n>${fmt(m.probability, 2)}</td><td class=n>${fmt(m.cv_auroc, 2)}</td></tr>`).join("")}</table>` : '<p class="muted small">No trained models installed.</p>'}</div>
      <div><h3>Regional loading</h3><table><tr><th>Region</th><th class=n>Peak kPa</th><th class=n>Load %</th><th>Compared with healthy</th></tr>
        ${Object.values(ev.regions).map((r) => `<tr><td>${esc(r.label)}</td><td class=n>${fmt(r.peak_kpa, 0)}</td><td class=n>${fmt(r.impulse_pct)}</td><td class=small>${esc(r.normative_impulse || "–")}</td></tr>`).join("")}</table>
        ${f.figures && f.figures.force ? `<img class=fig alt="Force and centre of pressure over the step" src="data:image/png;base64,${f.figures.force}">` : ""}</div></div>
      ${layersBlock(f.conditions)}
      ${insoleBlock(spec)}
        <details><summary>Quality control data</summary><pre>${esc(JSON.stringify(f.qc, null, 1))}</pre></details></div></div>`;
  }).join("");
  const device = acq.device ? `Recorded on ${esc(acq.device)}, ${fmt(acq.pitch_x_mm, 2)} mm sensor pitch, ${fmt(acq.fps, 0)} Hz.` : "";
  app.innerHTML = head(`Assessment #${id}`, `${person ? esc(person.full_name) + ", " : ""}${dt(a.created_at)}`,
      `<a class="btn secondary" href="#/people/${a.patient_id}">Back to person</a><button id=print class=secondary>Printable report</button>
      ${can("assessment:create") ? `<button id=rerun class=secondary>Run again</button>` : ""}
      ${can("assessment:delete") ? `<button id=del class=danger>Delete</button>` : ""}`) +
    `<div class="card banner ${ov.level}"><div><div class=eyebrow>Overall DFU risk</div><div class=level>${esc(ov.level)}</div>
      <div>IWGDF category <b>${iw.category}, ${esc(iw.label)}</b> ${iw.applicable ? "(screening " + esc(iw.screening_frequency) + ")" : "(not applicable: no diabetes recorded)"}</div>
      <ul>${ov.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      ${device ? `<div class="small muted" style="margin-top:8px">${device}</div>` : ""}
      ${acq.assumed ? '<p class="warn small">Device values (pitch, frame rate, units) were entered without confirmation, so absolute pressure thresholds are not applied.</p>' : ""}</div>
      ${riskScale(ov.score ?? 0)}
      <div class=review-row>${a.reviewed_at ? `Reviewed ${dt(a.reviewed_at)}${a.review_comment ? ": " + esc(a.review_comment) : ""}` : '<span class=muted>Not yet reviewed.</span>'}
      ${can("assessment:review") && !a.reviewed_at ? `<input id=rc placeholder="Review comment (optional)"><button id=rev>Mark as reviewed</button>` : ""}</div></div>
    ${feet}<p class="muted small">${esc(rep.disclaimer)}</p>`;
  $$("[data-spec]").forEach((b) => (b.onclick = () => openAuthed(`/api/assessments/${id}/insole/${b.dataset.spec}`, `insole_spec_A${id}_${b.dataset.spec}.json`).catch((e) => toast(e.message, true))));
  $$("[data-stl]").forEach((b) => (b.onclick = () => openAuthed(`/api/assessments/${id}/insole/${b.dataset.stl}/stl`, `insole_stl_A${id}_${b.dataset.stl}.zip`).catch((e) => toast(e.message, true))));
  $("#print").onclick = () => openAuthed(`/api/assessments/${id}/report.html`).catch((e) => toast(e.message, true));
  if ($("#rerun")) $("#rerun").onclick = async () => { await api(`/api/assessments/${id}/rerun`, { method: "POST" }); route(); };
  if ($("#del")) $("#del").onclick = async () => { if (confirm("Delete this assessment? This cannot be undone.")) { await api("/api/assessments/" + id, { method: "DELETE" }); location.hash = "#/people/" + a.patient_id; } };
  if ($("#rev")) $("#rev").onclick = async () => { await api(`/api/assessments/${id}/review`, { method: "POST", json: { comment: $("#rc").value || null } }); toast("Marked as reviewed"); route(); };
};

views.users = async () => {
  const users = await api("/api/users");
  app.innerHTML = head("Users", "Staff accounts and what each role may do.") +
    `<div class="card flush"><table><tr><th>Name</th><th>Email</th><th>Role</th><th>Active</th><th>Last sign-in</th><th></th></tr>
    ${users.map((u) => `<tr><td><span class=name-cell><span class=initials>${initials(u.full_name)}</span>${esc(u.full_name)}</span></td><td>${esc(u.email)}</td>
      <td><select data-role=${u.id} aria-label="Role of ${esc(u.full_name)}">${["admin", "clinician", "technician"].map((r) => `<option ${r === u.role ? "selected" : ""}>${r}</option>`).join("")}</select></td>
      <td><input type=checkbox data-active=${u.id} ${u.is_active ? "checked" : ""} aria-label="Account active"></td><td class="small muted">${dt(u.last_login)}</td>
      <td><button class=secondary data-pw=${u.id}>Reset password</button></td></tr>`).join("")}</table></div>
    <div class=card><h2>Add user</h2><form id=uf><div class=grid3><div><label>Full name</label><input name=full_name required></div>
      <div><label>Email</label><input name=email type=email required></div><div><label>Role</label><select name=role><option>technician</option><option>clinician</option><option>admin</option></select></div>
      <div><label>Initial password (at least 8 characters)</label><input name=password type=password minlength=8 required></div></div>
      <div class=row style="margin-top:14px"><button type=submit>Create user</button></div></form>
      <p class="muted small" style="margin-bottom:0">A <b>technician</b> adds people and uploads recordings. A <b>clinician</b> can also review and delete. An <b>admin</b> can do everything, including managing users and reading the audit log.</p></div>`;
  const patch = async (uid, body) => { try { await api("/api/users/" + uid, { method: "PATCH", json: body }); toast("Updated"); } catch (e) { toast(e.message, true); views.users(); } };
  $$("[data-role]").forEach((s) => (s.onchange = () => patch(s.dataset.role, { role: s.value })));
  $$("[data-active]").forEach((c) => (c.onchange = () => patch(c.dataset.active, { is_active: c.checked })));
  $$("[data-pw]").forEach((b) => (b.onclick = () => { const pw = prompt("New password (at least 8 characters)"); if (pw) patch(b.dataset.pw, { password: pw }); }));
  $("#uf").onsubmit = async (e) => {
    e.preventDefault();
    try { await api("/api/users", { method: "POST", json: Object.fromEntries(new FormData(e.target)) }); toast("User created"); views.users(); } catch (err) { toast(err.message, true); }
  };
};

views.audit = async () => {
  const rows = await api("/api/audit?limit=300");
  app.innerHTML = head("Audit log", "The most recent 300 actions, newest first.") +
    `<div class="card flush"><table><tr><th>Time</th><th>User</th><th>Action</th><th>Record</th><th>Detail</th></tr>
    ${rows.map((r) => `<tr><td class="small muted">${dt(r.at)}</td><td>${r.user_id ?? "–"}</td><td>${esc(r.action)}</td><td>${esc(r.entity === "patient" ? "person" : r.entity)} ${r.entity_id ?? ""}</td><td class=small>${esc(r.detail ? JSON.stringify(r.detail).replace(/"patient_id"/g, '"person_id"') : "")}</td></tr>`).join("")}</table></div>`;
};

views.system = async () => {
  const s = await api("/api/system/info");
  app.innerHTML = head("System", "Installed models and your account.") +
    `<div class="card flush"><div class=card-head><h2>Installed models</h2></div>${s.models.length ? `<table><tr><th>Name</th><th>Task</th><th>Trained on</th><th class=n>CV AUROC</th><th>Input</th></tr>
    ${s.models.map((m) => `<tr><td>${esc(m.name)}</td><td>${esc(m.task)}</td><td class=small>${esc(m.trained_on)}</td><td class=n>${fmt(m.cv_auroc, 3)}</td><td class=small>${esc(m.input)}</td></tr>`).join("")}</table>` : '<p class=empty>No models installed. Analysis is rule-based only.</p>'}
    <p class=small style="padding:12px 24px;margin:0;border-top:1px solid var(--rule-soft)">Healthy reference loaded: <b>${s.normative_loaded ? "yes" : "no"}</b></p></div>
    <div class=card><h2>Change password</h2><form id=cp class=grid3><div><label>Current password</label><input name=old_password type=password required></div>
    <div><label>New password</label><input name=new_password type=password minlength=8 required></div><div style="align-self:end"><button type=submit>Change password</button></div></form></div>`;
  $("#cp").onsubmit = async (e) => { e.preventDefault(); try { await api("/api/auth/change-password", { method: "POST", json: Object.fromEntries(new FormData(e.target)) }); toast("Password changed"); e.target.reset(); } catch (err) { toast(err.message, true); } };
};

// ------------------------------------------------------------------ router
function markNav(h) {
  const key = h.startsWith("#/people") || h.startsWith("#/assessments") ? "people" : h === "#/admin/users" ? "users" : h === "#/admin/audit" ? "audit" : h === "#/system" ? "system" : "";
  $$("#topbar nav a").forEach((a) => (a.dataset.nav === key ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
}

async function route() {
  let h = location.hash || "#/people";
  if (h.startsWith("#/patients")) { location.replace(h.replace("#/patients", "#/people")); return; } // old links
  const landing = !state.token;
  document.body.classList.toggle("landing-mode", landing);
  if (landing) { if (h !== "#/login") location.hash = "#/login"; window.scrollTo(0, 0); return views.login(); }
  if (h === "#/login") { location.hash = "#/people"; return; }
  $("#topbar").hidden = false;
  markNav(h);
  try {
    if (!state.perms.length) await loadMe();
    let m;
    if (h === "#/people") await views.people();
    else if (h === "#/people/new") views.personNew();
    else if ((m = h.match(/^#\/people\/(\d+)\/edit$/))) await views.personEdit(m[1]);
    else if ((m = h.match(/^#\/people\/(\d+)$/))) await views.person(m[1]);
    else if ((m = h.match(/^#\/assessments\/(\d+)$/))) await views.assessment(m[1]);
    else if (h === "#/admin/users") await views.users();
    else if (h === "#/admin/audit") await views.audit();
    else if (h === "#/system") await views.system();
    else { location.hash = "#/people"; return; }
    Array.from(app.children).forEach((el) => el.classList.add("rise"));
  } catch (err) { app.innerHTML = `<div class=card><p class=warn>${esc(err.message)}</p></div>`; }
}
$("#logout").onclick = logout;
window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); });
route();

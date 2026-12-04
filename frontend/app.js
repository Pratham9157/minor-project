/* FootScan Analysis – dependency-free SPA. Token kept in sessionStorage (cleared when the tab closes). */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const app = $("#app");
const state = { token: sessionStorage.getItem("fa_token"), user: JSON.parse(sessionStorage.getItem("fa_user") || "null"), perms: [] };

const esc = (v) => (v === null || v === undefined ? "" : String(v)).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, nd = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : typeof v === "number" ? v.toFixed(nd) : esc(v));
const dt = (s) => (s ? new Date(s).toLocaleString() : "–");

function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = err ? "err" : ""; t.hidden = false;
  clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 4500);
}

async function api(path, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (state.token) headers.Authorization = "Bearer " + state.token;
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const r = await fetch(path, Object.assign({}, opts, { headers }));
  if (r.status === 401 && !path.endsWith("/auth/login")) { logout(); throw new Error("Session expired – please sign in again"); }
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
  $("#topbar").hidden = false;
  $("#who").textContent = `${state.user.full_name} (${state.user.role})`;
  document.querySelectorAll("[data-perm]").forEach((a) => (a.hidden = !can(a.dataset.perm)));
}

// ------------------------------------------------------------------ views
const views = {};

views.login = () => {
  $("#topbar").hidden = true;
  app.innerHTML = `<div class="card login"><h1>Sign in</h1>
   <form id=f><label>Email</label><input name=username autocomplete=username required>
   <label style="margin-top:10px">Password</label><input name=password type=password autocomplete=current-password required>
   <div class=row style="margin-top:16px"><button>Sign in</button></div></form>
   <p class="muted small">Research prototype – not a medical device.</p></div>`;
  $("#f").onsubmit = async (e) => {
    e.preventDefault();
    try {
      const r = await api("/api/auth/login", { method: "POST", body: new URLSearchParams(new FormData(e.target)) });
      state.token = r.access_token; state.user = r.user;
      sessionStorage.setItem("fa_token", r.access_token); sessionStorage.setItem("fa_user", JSON.stringify(r.user));
      location.hash = "#/patients";
    } catch (err) { toast(err.message, true); }
  };
};

views.patients = async () => {
  app.innerHTML = `<div class=row><h1>Patients</h1><span class=spacer></span>
    ${can("patient:write") ? '<a class=btn href="#/patients/new">+ New patient</a>' : ""}</div>
    <div class=card><input id=q placeholder="Search by name or patient ID"></div><div class=card id=list>Loading…</div>`;
  const load = async () => {
    const q = $("#q").value.trim();
    const r = await api("/api/patients" + (q ? "?q=" + encodeURIComponent(q) : ""));
    $("#list").innerHTML = r.items.length ? `<table><tr><th>Name</th><th>Patient ID</th><th>Age</th><th>Diabetes</th><th>Assessments</th><th>Last risk</th><th>Updated</th></tr>
      ${r.items.map((p) => `<tr class=click data-id=${p.id}><td>${esc(p.full_name)}</td><td>${esc(p.external_id)}</td><td>${fmt(p.age, 0)}</td>
       <td>${p.diabetes ? "yes" : "no"}</td><td class=n>${p.n_assessments}</td><td>${p.last_risk ? `<span class="pill ${p.last_risk}">${p.last_risk}</span>` : "–"}</td>
       <td class=small>${dt(p.updated_at)}</td></tr>`).join("")}</table><p class="muted small">${r.total} patient(s)</p>` : '<p class=muted>No patients yet.</p>';
    document.querySelectorAll("tr.click").forEach((tr) => (tr.onclick = () => (location.hash = "#/patients/" + tr.dataset.id)));
  };
  let h; $("#q").oninput = () => { clearTimeout(h); h = setTimeout(load, 250); };
  await load();
};

const PATIENT_FIELDS = [
  ["full_name", "Full name *", "text"], ["external_id", "Patient ID / MRN", "text"], ["date_of_birth", "Date of birth", "date"],
  ["sex", "Sex", "select:|female|male|other"], ["phone", "Phone", "text"], ["address", "Address", "text"],
  ["height_cm", "Height (cm)", "number"], ["weight_kg", "Weight (kg)", "number"], ["shoe_size_eu", "Shoe size (EU)", "number"],
  ["diabetes_type", "Diabetes type", "select:|type 1|type 2|other"], ["diabetes_years", "Years since diagnosis", "number"], ["hba1c", "HbA1c (%)", "number"],
];
const CLINICAL_FLAGS = [
  ["diabetes", "Diabetes mellitus"], ["lops", "Loss of protective sensation (monofilament)"], ["pad", "Peripheral artery disease"],
  ["deformity", "Foot deformity"], ["prior_ulcer", "History of foot ulcer"], ["prior_amputation", "Lower-extremity amputation"],
  ["esrd", "End-stage renal disease"],
];

function patientForm(p = {}) {
  const field = ([k, lbl, type]) => {
    const v = p[k] ?? "";
    if (type.startsWith("select:")) {
      const opts = type.slice(7).split("|");
      return `<div><label>${lbl}</label><select name=${k}>${opts.map((o) => `<option ${o === v ? "selected" : ""} value="${esc(o)}">${esc(o || "–")}</option>`).join("")}</select></div>`;
    }
    return `<div><label>${lbl}</label><input name=${k} type=${type} ${type === "number" ? 'step="any"' : ""} value="${esc(v)}"></div>`;
  };
  return `<form id=pf><div class=card><h2>Demographics</h2><div class=grid3>${PATIENT_FIELDS.map(field).join("")}</div></div>
   <div class=card><h2>Clinical history <span class="muted small">(drives IWGDF risk stratification)</span></h2>
   <div class=grid2>${CLINICAL_FLAGS.map(([k, l]) => `<label class=check><input type=checkbox name=${k} ${p[k] ? "checked" : ""}>${l}</label>`).join("")}</div>
   <div style="margin-top:12px"><label>Other conditions</label><textarea name=other_conditions rows=2>${esc(p.other_conditions || "")}</textarea></div>
   <div style="margin-top:8px"><label>Notes</label><textarea name=notes rows=2>${esc(p.notes || "")}</textarea></div></div>
   <div class=row><button>Save</button><a class="btn secondary" href="${p.id ? "#/patients/" + p.id : "#/patients"}">Cancel</a></div></form>`;
}

function readPatientForm(form) {
  const fd = new FormData(form), out = {};
  PATIENT_FIELDS.forEach(([k, , type]) => {
    const v = (fd.get(k) || "").toString().trim();
    out[k] = v === "" ? null : type === "number" ? Number(v) : v;
  });
  CLINICAL_FLAGS.forEach(([k]) => (out[k] = fd.get(k) === "on"));
  out.other_conditions = fd.get("other_conditions") || null; out.notes = fd.get("notes") || null;
  return out;
}

views.patientNew = () => {
  app.innerHTML = `<h1>New patient</h1>` + patientForm();
  $("#pf").onsubmit = async (e) => {
    e.preventDefault();
    try { const p = await api("/api/patients", { method: "POST", json: readPatientForm(e.target) }); toast("Patient created"); location.hash = "#/patients/" + p.id; }
    catch (err) { toast(err.message, true); }
  };
};

views.patientEdit = async (id) => {
  const p = await api("/api/patients/" + id);
  app.innerHTML = `<h1>Edit patient</h1>` + patientForm(p);
  $("#pf").onsubmit = async (e) => {
    e.preventDefault();
    try { await api("/api/patients/" + id, { method: "PATCH", json: readPatientForm(e.target) }); toast("Saved"); location.hash = "#/patients/" + id; }
    catch (err) { toast(err.message, true); }
  };
};

views.patient = async (id) => {
  const [p, list] = await Promise.all([api("/api/patients/" + id), api(`/api/patients/${id}/assessments`)]);
  const flags = CLINICAL_FLAGS.filter(([k]) => p[k]).map(([, l]) => l);
  app.innerHTML = `<div class=row><h1>${esc(p.full_name)}</h1><span class=muted>${esc(p.external_id || "")}</span><span class=spacer></span>
     ${can("patient:write") ? `<a class="btn secondary" href="#/patients/${id}/edit">Edit</a>` : ""}
     ${can("patient:delete") ? `<button class=danger id=del>Delete</button>` : ""}</div>
   <div class=grid2><div class=card><h2>Details</h2><table>
     <tr><td>Age</td><td>${fmt(p.age, 0)}</td></tr><tr><td>Sex</td><td>${esc(p.sex || "–")}</td></tr>
     <tr><td>Height / weight</td><td>${fmt(p.height_cm, 0)} cm / ${fmt(p.weight_kg, 1)} kg</td></tr>
     <tr><td>Diabetes</td><td>${p.diabetes ? `yes${p.diabetes_type ? " (" + esc(p.diabetes_type) + ")" : ""}${p.diabetes_years ? ", " + fmt(p.diabetes_years, 0) + " y" : ""}` : "no"}</td></tr>
     <tr><td>Risk factors</td><td>${flags.length ? flags.map(esc).join(", ") : "none recorded"}</td></tr>
     <tr><td>Notes</td><td>${esc(p.notes || "–")}</td></tr></table></div>
   <div class=card><h2>New assessment</h2>${can("assessment:create") ? `
     <form id=af><div class=grid2>
       <div><label>Left foot recording(s) (.xlsx frames; several trials allowed)</label><input type=file name=left multiple accept=".xlsx,.xlsm,.csv,.txt,.npy,.nii"></div>
       <div><label>Right foot recording(s)</label><input type=file name=right multiple accept=".xlsx,.xlsm,.csv,.txt,.npy,.nii"></div></div>
       <details style="margin-top:10px"><summary>Device settings <span class="muted small">(default: OHM 3000, 7.04 mm, 50 Hz, kPa; change only for another device)</span></summary><div class=grid3 style="margin-top:8px">
         <div><label>Sensor pitch X (mm)</label><input name=pitch_x_mm type=number step=any placeholder="7.04"></div>
         <div><label>Sensor pitch Y (mm)</label><input name=pitch_y_mm type=number step=any placeholder="7.04"></div>
         <div><label>Frame rate (Hz)</label><input name=fps type=number step=any placeholder="50"></div>
         <div><label>Raw unit → kPa factor</label><input name=unit_to_kpa type=number step=any placeholder="1.0"></div>
         <label class=check style="margin-top:20px"><input type=checkbox name=calibrated>Device values confirmed</label></div></details>
       <div style="margin-top:10px"><label>Notes</label><input name=notes></div>
       <div class=row style="margin-top:12px"><button id=go>Upload &amp; analyse</button><span class="muted small">Analysis takes ~20 s per foot.</span></div></form>` : '<p class=muted>Your role cannot create assessments.</p>'}</div></div>
   <div class=card><h2>Assessments</h2>${list.length ? `<table><tr><th>#</th><th>Date</th><th>Files</th><th>Status</th><th>IWGDF</th><th>Overall risk</th><th>Reviewed</th></tr>
     ${list.map((a) => `<tr class=click data-id=${a.id}><td>${a.id}</td><td>${dt(a.created_at)}</td><td class=small>${a.recordings.map((r) => r.side + ": " + esc(r.original_filename)).join("<br>")}</td>
       <td><span class="pill ${a.status}">${a.status}</span></td><td>${a.iwgdf_category ?? "–"}</td>
       <td>${a.overall_level ? `<span class="pill ${a.overall_level}">${a.overall_level}</span>` : "–"}</td><td>${a.reviewed_at ? "✓" : ""}</td></tr>`).join("")}</table>` : '<p class=muted>No assessments yet.</p>'}</div>`;
  document.querySelectorAll("tr.click").forEach((tr) => (tr.onclick = () => (location.hash = "#/assessments/" + tr.dataset.id)));
  if ($("#del")) $("#del").onclick = async () => {
    if (!confirm(`Delete ${p.full_name} and all their assessments? This cannot be undone.`)) return;
    try { await api("/api/patients/" + id, { method: "DELETE" }); toast("Deleted"); location.hash = "#/patients"; } catch (err) { toast(err.message, true); }
  };
  if ($("#af")) $("#af").onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const picked = (k) => fd.getAll(k).filter((f) => f && f.size);
    if (!picked("left").length && !picked("right").length) return toast("Choose at least one recording", true);
    for (const k of ["left", "right"]) { const keep = picked(k); fd.delete(k); keep.forEach((f) => fd.append(k, f)); }
    for (const k of ["pitch_x_mm", "pitch_y_mm", "fps", "unit_to_kpa"]) if (!fd.get(k)) fd.delete(k);
    fd.set("calibrated", fd.get("calibrated") === "on" ? "true" : "false");
    $("#go").disabled = true;
    try { const a = await api(`/api/patients/${id}/assessments`, { method: "POST", body: fd }); location.hash = "#/assessments/" + a.id; }
    catch (err) { toast(err.message, true); $("#go").disabled = false; }
  };
};

async function openAuthed(path, download) {
  const r = await api(path, { raw: true });
  const blob = await r.blob(); const url = URL.createObjectURL(blob);
  if (download) { const a = document.createElement("a"); a.href = url; a.download = download; a.click(); }
  else window.open(url, "_blank");
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

views.assessment = async (id) => {
  let a = await api("/api/assessments/" + id);
  if (a.status === "pending" || a.status === "processing") {
    app.innerHTML = `<div class=card><h1>Assessment #${id}</h1><p><span class="pill ${a.status}">${a.status}</span> Analysing recordings… this page refreshes automatically.</p></div>`;
    setTimeout(() => { if (location.hash === "#/assessments/" + id) route(); }, 2500);
    return;
  }
  if (a.status === "failed") {
    app.innerHTML = `<div class=card><h1>Assessment #${id}</h1><p><span class="pill failed">failed</span></p><p class=warn>${esc(a.error)}</p>
      <p class=muted>Check that the file is a pressure recording (one sheet per frame) containing a foot contact.</p>
      <div class=row><a class="btn secondary" href="#/patients/${a.patient_id}">Back to patient</a>
      ${can("assessment:create") ? `<button id=rerun>Re-run</button>` : ""}</div></div>`;
    if ($("#rerun")) $("#rerun").onclick = async () => { await api(`/api/assessments/${id}/rerun`, { method: "POST" }); route(); };
    return;
  }
  const rep = await api(`/api/assessments/${id}/report`);
  const ov = rep.overall_risk, iw = rep.iwgdf;
  const feet = Object.entries(rep.feet).map(([side, f]) => {
    const ev = f.evidence, spec = f.insole_spec, ins = spec.insole;
    return `<div class=card><div class=row><h2>${side === "L" ? "Left" : side === "R" ? "Right" : esc(side)} foot</h2><span class="muted small">${esc(f.file)}</span><span class=spacer></span>
      <button class=secondary data-spec="${side}">Download insole spec (JSON)</button></div>
      ${f.figures && f.figures.maps ? `<img class=fig src="data:image/png;base64,${f.figures.maps}">` : ""}
      <div class=grid2><div><h3>Hotspots</h3><ul>${ev.hotspots.length ? ev.hotspots.map((h) => `<li><b>${esc(h.label)}</b> <span class="pill ${h.severity === "high" ? "High" : "Moderate"}">${h.severity}</span><br><span class=small>${esc(h.reasons.join("; "))}</span></li>`).join("") : "<li>None detected</li>"}</ul>
        ${(ev.notes || []).length ? `<h3>Notes</h3><ul>${ev.notes.map((n) => `<li class=small>${esc(n)}</li>`).join("")}</ul>` : ""}
        ${ev.calibration_note ? `<p class="warn small">${esc(ev.calibration_note)}</p>` : ""}
        ${(f.quality_warnings || []).length ? `<h3>Recording quality</h3><ul>${f.quality_warnings.map((w) => `<li class="warn small">${esc(w)}</li>`).join("")}</ul>` : ""}
        ${f.trials ? `<h3>Trials</h3><p class=small>${f.trials.n} trials of this foot; analysed: <b>${esc(f.trials.trials.find((t) => t.used).file)}</b> (${esc(f.trials.selection)}). ${esc(f.trials.consistency_note)}</p>` : ""}
        <h3>Model findings</h3>${f.models.length ? `<table><tr><th>Model</th><th>Prob.</th><th>CV AUROC</th></tr>${f.models.map((m) => `<tr><td>${esc(m.name)}<br><span class="muted small">${esc(m.positive_class)} · ${m.used ? "used" : "not used: " + esc(m.why_not_used || m.error || "")}</span>${m.used && m.top_contributions ? `<br><span class="muted small">drivers: ${m.top_contributions.map((c) => `${esc(c.feature.replace(/__/g, " "))} (${c.contribution > 0 ? "+" : ""}${fmt(c.contribution, 2)})`).join(", ")}</span>` : ""}</td><td class=n>${fmt(m.probability, 2)}</td><td class=n>${fmt(m.cv_auroc, 2)}</td></tr>`).join("")}</table>` : '<p class="muted small">No trained models installed.</p>'}
        ${f.figures && f.figures.force ? `<img class=fig src="data:image/png;base64,${f.figures.force}">` : ""}</div>
      <div><h3>Regional loading</h3><table><tr><th>Region</th><th>Peak kPa</th><th>Load %</th><th>vs healthy</th></tr>
        ${Object.values(ev.regions).map((r) => `<tr><td>${esc(r.label)}</td><td class=n>${fmt(r.peak_kpa, 0)}</td><td class=n>${fmt(r.impulse_pct)}</td><td class=small>${esc(r.normative_impulse || "–")}</td></tr>`).join("")}</table>
        <h3>Geometry</h3><p class=small>Length ${fmt(f.geometry.foot_length_mm)} mm · width ${fmt(f.geometry.foot_width_mm)} mm · arch index ${fmt(ev.global.arch_index, 3)} · stance ${fmt(ev.global.stance_time_s, 2)} s</p></div></div>
      <h3>Suggested insole</h3><p>Length <b>${fmt(ins.length_mm)} mm</b> · est. EU size <b>${fmt(ins.shoe_size_eu_estimate)}</b> · arch <b>${esc(ins.arch_support.type)}</b> (${fmt(ins.arch_support.height_mm, 0)} mm) · heel cup ${fmt(ins.heel_cup_depth_mm, 0)} mm · medial post ${fmt(ins.posting.medial_rearfoot_wedge_deg, 0)}° · lateral wedge ${fmt(ins.posting.lateral_wedge_deg, 0)}°</p>
      <ul>${ins.offloading_elements.map((e) => `<li>${esc(e.type.replace(/_/g, " "))}${e.label ? " – " + esc(e.label) : ""}${e.center_mm ? ` at (${e.center_mm[0]}, ${e.center_mm[1]}) mm` : ""}${e.shore_a ? " · Shore A " + e.shore_a : ""}</li>`).join("") || "<li>No offloading elements</li>"}</ul>
      <details><summary>Rationale</summary><ul>${spec.rationale.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></details>
      <details><summary>Quality control</summary><pre>${esc(JSON.stringify(f.qc, null, 1))}</pre></details></div>`;
  }).join("");
  app.innerHTML = `<div class=row><h1>Assessment #${id}</h1><span class=muted>${dt(a.created_at)}</span><span class=spacer></span>
      <a class="btn secondary" href="#/patients/${a.patient_id}">Patient</a><button id=print class=secondary>Printable report</button>
      ${can("assessment:create") ? `<button id=rerun class=secondary>Re-run</button>` : ""}
      ${can("assessment:delete") ? `<button id=del class=danger>Delete</button>` : ""}</div>
    <div class="card banner ${ov.level}"><div class=level>Overall DFU risk: ${esc(ov.level)}</div>
      <div>IWGDF category <b>${iw.category} – ${esc(iw.label)}</b> ${iw.applicable ? "(screening " + esc(iw.screening_frequency) + ")" : "(not applicable: no diabetes recorded)"}</div>
      <ul>${ov.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      ${rep.acquisition.device ? `<div class=small>Device: ${esc(rep.acquisition.device)} · ${fmt(rep.acquisition.pitch_x_mm, 2)} mm pitch · ${fmt(rep.acquisition.fps, 0)} Hz</div>` : ""}
      ${rep.acquisition.assumed ? '<p class="warn small">Device values (pitch, frame rate, units) were entered without confirmation; absolute pressure thresholds are not applied.</p>' : ""}
      <div class=small>${a.reviewed_at ? `Reviewed ${dt(a.reviewed_at)}${a.review_comment ? ": " + esc(a.review_comment) : ""}` : "Not yet reviewed."}
      ${can("assessment:review") && !a.reviewed_at ? ` <input id=rc placeholder="Review comment" style="width:280px"> <button id=rev>Mark reviewed</button>` : ""}</div></div>
    ${feet}<p class="muted small">${esc(rep.disclaimer)}</p>`;
  document.querySelectorAll("[data-spec]").forEach((b) => (b.onclick = () => openAuthed(`/api/assessments/${id}/insole/${b.dataset.spec}`, `insole_spec_A${id}_${b.dataset.spec}.json`).catch((e) => toast(e.message, true))));
  $("#print").onclick = () => openAuthed(`/api/assessments/${id}/report.html`).catch((e) => toast(e.message, true));
  if ($("#rerun")) $("#rerun").onclick = async () => { await api(`/api/assessments/${id}/rerun`, { method: "POST" }); route(); };
  if ($("#del")) $("#del").onclick = async () => { if (confirm("Delete this assessment?")) { await api("/api/assessments/" + id, { method: "DELETE" }); location.hash = "#/patients/" + a.patient_id; } };
  if ($("#rev")) $("#rev").onclick = async () => { await api(`/api/assessments/${id}/review`, { method: "POST", json: { comment: $("#rc").value || null } }); toast("Marked reviewed"); route(); };
};

views.users = async () => {
  const users = await api("/api/users");
  app.innerHTML = `<h1>Users</h1><div class=card><table><tr><th>Name</th><th>Email</th><th>Role</th><th>Active</th><th>Last login</th><th></th></tr>
    ${users.map((u) => `<tr><td>${esc(u.full_name)}</td><td>${esc(u.email)}</td>
      <td><select data-role=${u.id}>${["admin", "clinician", "technician"].map((r) => `<option ${r === u.role ? "selected" : ""}>${r}</option>`).join("")}</select></td>
      <td><input type=checkbox data-active=${u.id} ${u.is_active ? "checked" : ""}></td><td class=small>${dt(u.last_login)}</td>
      <td><button class=secondary data-pw=${u.id}>Reset password</button></td></tr>`).join("")}</table></div>
    <div class=card><h2>Add user</h2><form id=uf><div class=grid3><div><label>Full name</label><input name=full_name required></div>
      <div><label>Email</label><input name=email type=email required></div><div><label>Role</label><select name=role><option>technician</option><option>clinician</option><option>admin</option></select></div>
      <div><label>Initial password (min 8)</label><input name=password type=password minlength=8 required></div></div>
      <div class=row style="margin-top:12px"><button>Create user</button></div></form>
      <p class="muted small">Roles: <b>technician</b> – patients &amp; uploads; <b>clinician</b> – + review, delete; <b>admin</b> – everything incl. users &amp; audit.</p></div>`;
  const patch = async (uid, body) => { try { await api("/api/users/" + uid, { method: "PATCH", json: body }); toast("Updated"); } catch (e) { toast(e.message, true); views.users(); } };
  document.querySelectorAll("[data-role]").forEach((s) => (s.onchange = () => patch(s.dataset.role, { role: s.value })));
  document.querySelectorAll("[data-active]").forEach((c) => (c.onchange = () => patch(c.dataset.active, { is_active: c.checked })));
  document.querySelectorAll("[data-pw]").forEach((b) => (b.onclick = () => { const pw = prompt("New password (min 8 characters)"); if (pw) patch(b.dataset.pw, { password: pw }); }));
  $("#uf").onsubmit = async (e) => {
    e.preventDefault();
    try { await api("/api/users", { method: "POST", json: Object.fromEntries(new FormData(e.target)) }); toast("User created"); views.users(); } catch (err) { toast(err.message, true); }
  };
};

views.audit = async () => {
  const rows = await api("/api/audit?limit=300");
  app.innerHTML = `<h1>Audit log</h1><div class=card><table><tr><th>Time</th><th>User</th><th>Action</th><th>Entity</th><th>Detail</th></tr>
    ${rows.map((r) => `<tr><td class=small>${dt(r.at)}</td><td>${r.user_id ?? "–"}</td><td>${esc(r.action)}</td><td>${esc(r.entity)} ${r.entity_id ?? ""}</td><td class=small>${esc(r.detail ? JSON.stringify(r.detail) : "")}</td></tr>`).join("")}</table></div>`;
};

views.system = async () => {
  const s = await api("/api/system/info");
  app.innerHTML = `<h1>System</h1><div class=card><h2>Installed models</h2>${s.models.length ? `<table><tr><th>Name</th><th>Task</th><th>Trained on</th><th>CV AUROC</th><th>Input</th></tr>
    ${s.models.map((m) => `<tr><td>${esc(m.name)}</td><td>${esc(m.task)}</td><td class=small>${esc(m.trained_on)}</td><td class=n>${fmt(m.cv_auroc, 3)}</td><td class=small>${esc(m.input)}</td></tr>`).join("")}</table>` : '<p class=muted>No models installed (rule-based analysis only).</p>'}
    <p>Normative reference loaded: <b>${s.normative_loaded ? "yes" : "no"}</b></p>
    <h2>Change password</h2><form id=cp class=grid3><div><label>Current password</label><input name=old_password type=password required></div>
    <div><label>New password</label><input name=new_password type=password minlength=8 required></div><div style="align-self:end"><button>Change</button></div></form></div>`;
  $("#cp").onsubmit = async (e) => { e.preventDefault(); try { await api("/api/auth/change-password", { method: "POST", json: Object.fromEntries(new FormData(e.target)) }); toast("Password changed"); e.target.reset(); } catch (err) { toast(err.message, true); } };
};

// ------------------------------------------------------------------ router
async function route() {
  const h = location.hash || "#/patients";
  if (!state.token) { if (h !== "#/login") location.hash = "#/login"; return views.login(); }
  if (h === "#/login") { location.hash = "#/patients"; return; }
  try {
    if (!state.perms.length) await loadMe();
    let m;
    if (h === "#/patients") return await views.patients();
    if (h === "#/patients/new") return views.patientNew();
    if ((m = h.match(/^#\/patients\/(\d+)\/edit$/))) return await views.patientEdit(m[1]);
    if ((m = h.match(/^#\/patients\/(\d+)$/))) return await views.patient(m[1]);
    if ((m = h.match(/^#\/assessments\/(\d+)$/))) return await views.assessment(m[1]);
    if (h === "#/admin/users") return await views.users();
    if (h === "#/admin/audit") return await views.audit();
    if (h === "#/system") return await views.system();
    location.hash = "#/patients";
  } catch (err) { app.innerHTML = `<div class=card><p class=warn>${esc(err.message)}</p></div>`; }
}
$("#logout").onclick = logout;
window.addEventListener("hashchange", route);
route();

"""Server-rendered, printable assessment report."""
from __future__ import annotations

from html import escape

LEVEL_COLOR = {"Low": "#2e7d6b", "Moderate": "#a8691a", "High": "#b3261e"}
LEVEL_BG = {"Low": "#e4f2ee", "Moderate": "#fbf0dd", "High": "#f9e3e1"}


def _fmt(v, nd=1):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return escape(str(v))


def _layers_html(c: dict | None) -> str:
    if not c:
        return ""
    rows = "".join(f"<tr><td>{'&#9679; ' if r['flag'] else ''}{escape(r['layer'])}</td><td>{escape(r['finding'])}</td>"
                   f"<td>{escape(r['insole'])}</td></tr>" for r in c.get("summary", []))
    hv = c.get("hallux_valgus") or {}
    note = (f"<p class=note>{escape(hv['note'])} Validation: error {hv['validation']['mae_deg']}° (guessing the average: "
            f"{hv['validation']['baseline_mae_deg']}°), AUROC {hv['validation']['auroc_hva_ge_30']} for 30° or more.</p>"
            if hv.get("available") else "")
    return (f"<h3>Analysis layers</h3><table><tr><th>Layer</th><th>Finding</th><th>Drives in the insole</th></tr>{rows}</table>{note}")


def _met_html(met: dict) -> str:
    if met["type"] == "none":
        return f"None ({escape(met.get('reason') or '')})."
    return (f"<b>{escape(met['type'].replace('_', ' '))}</b>, {escape(met['shape'])}, centre ({met['center_mm'][0]}, {met['center_mm'][1]}) mm, "
            f"size {met['size_mm'][0]} × {met['size_mm'][1]} mm, {_fmt(met['height_mm'],0)} mm high, {escape(met['material'])}, Shore A {met['shore_a']}. "
            f"Front edge {met['distal_edge_offset_proximal_to_metatarsal_head_mm']} mm and apex "
            f"{met['apex_offset_proximal_to_metatarsal_head_mm']} mm behind the metatarsal heads. Reason: {escape(met['reason'])}.")


def _plug_insole_html(spec: dict) -> str:
    """Removable-plug insole (spec 3.x): layer stack, arch fill, metatarsal support, removed plugs with FE check."""
    ins = spec["insole"]
    ar, met = ins["arch_support"], ins.get("metatarsal_support") or {"type": "none"}
    top, plug = ins["layers"]
    att = ins.get("attachment_layer") or {}
    lrow = lambda l, sh, mpa: (f"<tr><td>{escape(l['layer'])}</td><td>{escape(l['material'])}</td><td class=n>{_fmt(l['thickness_mm'],0)}</td>"
                               f"<td class=n>{sh}</td><td class=n>{mpa}</td></tr>")
    layers = (lrow(top, top["shore_a"], _fmt(top.get("young_modulus_mpa_approx"), 1)) + lrow(att, "–", "–")
              + lrow(plug, plug["shore_a"], _fmt(plug.get("young_modulus_mpa_approx"), 1)))
    rows, warns = "", ""
    for e in ins["offloading_elements"]:
        fc = e.get("fe_check")
        check = (f"<td class=n>{_fmt(fc['p_before'],0)} → {_fmt(fc['p_after'],0)}</td><td class=n>−{fc['reduction_pct']}% "
                 f"({fc['range_pct'][0]}–{fc['range_pct'][1]}%)</td><td>{escape(fc['verdict'])}; target met in "
                 f"{round(100 * fc['share_cases_meeting_target'])}% of {fc['n_cases']} tissue cases</td>") if fc else \
                "<td colspan=3>FE check off (Lin et al. 2013 design only)</td>"
        rows += (f"<tr><td><b>{escape(e['id'])}</b> {escape(e['label'])}</td><td class=n>{len(e['removed_plugs_mm'])}</td>"
                 f"{check}<td>{escape(', '.join(e['source']))}</td></tr>")
        if fc and fc.get("warning"):
            warns += f"<p class=note><b>{escape(e['id'])}:</b> {escape(fc['warning'])}</p>"
    removed = sum(len(e["removed_plugs_mm"]) for e in ins["offloading_elements"])
    els = (f"<table><tr><th>Site</th><th class=n>Plugs out</th><th class=n>Peak kPa, barefoot → insole</th>"
           f"<th class=n>Reduction (5th–95th %)</th><th>FE verdict</th><th>Found by</th></tr>{rows}</table>{warns}"
           f"<p class=note>Pass: at least 25% lower and below 400 kPa; optimum: also below 200 kPa (Liu et al. 2025, after Bus et al.). "
           f"The FE model compares designs for the same load and does not predict in-shoe pressure; tissue properties are sampled.</p>"
           ) if rows else "<p>No hotspot or overload cluster: the base insole is used with every plug in place.</p>"
    fw = "".join(f"<li>{escape(x)}</li>" for x in spec.get("footwear_advice", []))
    t = spec["targets"]
    return f"""
 <div class=stats><div><span>Insole length</span><b>{_fmt(ins['length_mm'])} mm</b></div><div><span>Insole width</span><b>{_fmt(ins['width_mm'])} mm</b></div>
 <div><span>EU size (est.)</span><b>{_fmt(ins['shoe_size_eu_estimate'])}</b></div><div><span>Total thickness</span><b>{_fmt(ins['total_thickness_mm'],0)} mm</b></div>
 <div><span>Heel cup</span><b>{_fmt(ins['heel_cup_depth_mm'],0)} mm</b></div>
 <div><span>Plugs (removed)</span><b>{ins.get('plug_count', '–')} ({removed})</b></div></div>
 <table><tr><th>Layer (top to bottom)</th><th>Material</th><th class=n>Thickness mm</th><th class=n>Shore A</th><th class=n>≈ MPa</th></tr>{layers}</table>
 <p class=note>Removable {_fmt(ins['plug_size_mm'],0)} × {_fmt(ins['plug_size_mm'],0)} mm plugs (Lin et al. 2013). No wedge or post: wedges correct posture and raised rearfoot pressure in Bonanno et al. 2012.</p>
 <p><b>Arch fill:</b> {_fmt(ar['height_mm'],0)} mm (range {ar['added_height_mm'][0]:.0f}–{ar['added_height_mm'][1]:.0f} mm) over the inner midfoot,
 apex at ({ar['apex_mm'][0]}, {ar['apex_mm'][1]}) mm, {escape(ar['material'])}. Arch type {escape(ar['arch_type'])}, reported for the orthotist.</p>
 <p><b>Metatarsal support:</b> {_met_html(met)}</p>
 <p><b>Plugs removed and FE check</b></p>{els}
 {'<p><b>Footwear</b></p><ul>' + fw + '</ul>' if fw else ''}
 <p class=note>Targets after fitting: in-shoe peak below {t['inshoe_peak_kpa_max']} kPa and at least {t['hotspot_reduction_pct_min']}% lower at each hotspot ({escape(t.get('basis', ''))}).
 The full design (outline, removed plug positions, sources of every number) is in the insole spec JSON; the STL files can be downloaded from the assessment page.</p>"""


def _insole_html(spec: dict) -> str:
    ins = spec["insole"]
    if float(spec.get("spec_version") or 0) >= 3:
        return _plug_insole_html(spec)
    if "layers" not in ins:
        return "<p class=note>Insole designed with an earlier version; run the assessment again for the full design.</p>"
    ar, met = ins["arch_support"], ins.get("metatarsal_support") or {"type": "none"}
    layers = "".join(f"<tr><td>{escape(l['layer'])}</td><td>{escape(l['material'])}</td><td class=n>{_fmt(l['thickness_mm'],0)}</td>"
                     f"<td class=n>{l['shore_a']} ({l['shore_a_range'][0]}–{l['shore_a_range'][1]})</td>"
                     f"<td class=n>{_fmt(l.get('young_modulus_mpa_approx'),1)}</td></tr>" for l in ins["layers"])
    els = "".join(f"<tr><td><b>{escape(e['id'])}</b> {escape(e['label'])}</td><td>{escape(', '.join(e['regions_addressed']).replace('_', ' '))}</td>"
                  f"<td>{escape(e['type'].replace('_', ' '))}, {escape(e['shape'])}</td><td class=n>{e['center_mm'][0]}, {e['center_mm'][1]}</td>"
                  f"<td class=n>{e['size_mm'][0]} × {e['size_mm'][1]}</td><td class=n>{_fmt(e['cutout_depth_mm'],0)}</td>"
                  f"<td class=n>{_fmt(e['padding_thickness_mm'],0)}</td><td class=n>≤ {e['padding_max_shore_a']}</td></tr>"
                  for e in ins["offloading_elements"])
    els = (f"<table><tr><th>Element</th><th>Regions</th><th>Type, shape</th><th class=n>Centre x, y mm</th><th class=n>Size mm</th>"
           f"<th class=n>Cut-out mm</th><th class=n>Padding mm</th><th class=n>Fill Shore A</th></tr>{els}</table>") if els else "<p>No offloading elements needed.</p>"
    if met["type"] == "none":
        mtxt = f"None ({escape(met.get('reason') or '')})."
    else:
        mtxt = (f"<b>{escape(met['type'].replace('_', ' '))}</b>, {escape(met['shape'])}, centre ({met['center_mm'][0]}, {met['center_mm'][1]}) mm, "
                f"size {met['size_mm'][0]} × {met['size_mm'][1]} mm, {_fmt(met['height_mm'],0)} mm high, {escape(met['material'])}, Shore A {met['shore_a']}. "
                f"Front edge {met['distal_edge_offset_proximal_to_metatarsal_head_mm']} mm and apex "
                f"{met['apex_offset_proximal_to_metatarsal_head_mm']} mm behind the metatarsal heads. Reason: {escape(met['reason'])}.")
    fw = "".join(f"<li>{escape(x)}</li>" for x in spec.get("footwear_advice", []))
    t = spec["targets"]
    return f"""
 <div class=stats><div><span>Insole length</span><b>{_fmt(ins['length_mm'])} mm</b></div><div><span>Insole width</span><b>{_fmt(ins['width_mm'])} mm</b></div>
 <div><span>EU size (est.)</span><b>{_fmt(ins['shoe_size_eu_estimate'])}</b></div><div><span>Total thickness</span><b>{_fmt(ins['total_thickness_mm'],0)} mm</b></div>
 <div><span>Heel cup</span><b>{_fmt(ins['heel_cup_depth_mm'],0)} mm</b></div>
 <div><span>Posting (medial / lateral)</span><b>{_fmt(ins['posting']['medial_rearfoot_wedge_deg'],0)}° / {_fmt(ins['posting']['lateral_wedge_deg'],0)}°</b></div></div>
 <table><tr><th>Layer</th><th>Material</th><th class=n>Thickness mm</th><th class=n>Shore A (range)</th><th class=n>≈ MPa</th></tr>{layers}</table>
 <p><b>Arch support:</b> {escape(ar['type'])} ({escape(ar['arch_type'])} arch); CAD starting value {_fmt(ar['cad_starting_value_mm'],0)} mm added height
 (range {ar['added_height_mm'][0]:.0f}–{ar['added_height_mm'][1]:.0f} mm), apex at ({ar['apex_mm'][0]}, {ar['apex_mm'][1]}) mm, Shore A {ar['shore_a']}.</p>
 <p><b>Metatarsal support:</b> {mtxt}</p>
 <p><b>Offloading elements</b></p>{els}
 {'<p><b>Footwear</b></p><ul>' + fw + '</ul>' if fw else ''}
 <p class=note>Targets after fitting: in-shoe peak below {t['inshoe_peak_kpa_max']} kPa and at least {t['hotspot_reduction_pct_min']}% lower at each hotspot ({escape(t.get('basis', ''))}).
 The full design, including the outline polygon and the Shore A hardness map, is in the insole spec JSON.</p>"""


def render_report_html(rep: dict, a, patient, reviewer) -> str:
    ov = rep["overall_risk"]
    iw = rep["iwgdf"]
    acq = rep["acquisition"]
    col = LEVEL_COLOR.get(ov["level"], "#333")
    bg = LEVEL_BG.get(ov["level"], "#f3f5f8")
    feet_html = []
    for side, f in rep["feet"].items():
        ev = f["evidence"]
        rows = "".join(
            f"<tr><td>{escape(r['label'])}</td><td class=n>{_fmt(r['peak_kpa'],0)}</td><td class=n>{_fmt(r['pti_kpas'])}</td>"
            f"<td class=n>{_fmt(r['impulse_pct'])}</td><td>{escape(r.get('band') or '')}</td>"
            f"<td>{escape(r.get('normative_impulse') or '–')}</td></tr>" for r in ev["regions"].values())
        hot = "".join(f"<li><b>{escape(h['label'])}</b> ({h['severity']}): {escape('; '.join(h['reasons']))}</li>"
                      for h in ev["hotspots"]) or "<li>None detected</li>"
        notes = ("<h3>Notes</h3><ul>" + "".join(f"<li>{escape(n)}</li>" for n in ev.get("notes", [])) + "</ul>"
                 if ev.get("notes") else "")
        models = "".join(
            f"<tr><td>{escape(m['name'])}</td><td>{escape(m['positive_class'])}</td>"
            f"<td class=n>{_fmt(m.get('probability'),2)}</td><td class=n>{_fmt(m.get('cv_auroc'),2)}</td>"
            f"<td>{'yes' if m.get('used') else 'no: ' + escape(m.get('why_not_used') or m.get('error') or '')}</td></tr>"
            for m in f["models"]) or "<tr><td colspan=5>No trained models installed</td></tr>"
        spec = f["insole_spec"]; ins = spec["insole"]
        rat = "".join(f"<li>{escape(r)}</li>" for r in spec["rationale"])
        g = f["geometry"]; gl = ev["global"]
        qc_warn = "".join(f"<li>{escape(k)}: {escape(str(v))}</li>" for k, v in f["qc"].items() if k.startswith("warning"))
        figs = f.get("figures", {})
        feet_html.append(f"""
<section class=foot>
 <h2>{'Left' if side == 'L' else 'Right' if side == 'R' else escape(side)} foot <small>{escape(f['file'])}</small></h2>
 {'<img src="data:image/png;base64,' + figs['maps'] + '">' if figs.get('maps') else ''}
 <div class=grid>
  <div><h3>Size and whole-foot measures</h3><table>
   <tr><td>Foot length</td><td class=n>{_fmt(g['foot_length_mm'])} mm</td></tr>
   <tr><td>Foot width (forefoot / heel)</td><td class=n>{_fmt(g['foot_width_mm'])} ({_fmt(g['forefoot_width_mm'])} / {_fmt(g['heel_width_mm'])}) mm</td></tr>
   <tr><td>Peak pressure</td><td class=n>{_fmt(gl.get('peak_max_kpa'),0)} kPa</td></tr>
   <tr><td>Arch index</td><td class=n>{_fmt(gl.get('arch_index'),3)}</td></tr>
   <tr><td>COP excursion index</td><td class=n>{_fmt(gl.get('cop_excursion_index'))}</td></tr>
   <tr><td>Medial–lateral load index</td><td class=n>{_fmt(gl.get('medial_lateral_impulse_index'),2)}</td></tr>
   <tr><td>Stance time</td><td class=n>{_fmt(gl.get('stance_time_s'),2)} s</td></tr></table>
   {'<p class=warn>QC:</p><ul>' + qc_warn + '</ul>' if qc_warn else ''}
   {('<p class=note>' + str(f['trials']['n']) + ' trials of this foot; analysed ' + escape(next(t['file'] for t in f['trials']['trials'] if t['used'])) + '. ' + escape(f['trials']['consistency_note']) + '</p>') if f.get('trials') else ''}
  </div>
  <div><h3>Hotspots</h3><ul>{hot}</ul>{notes}
   {'<p class=note>' + escape(ev['calibration_note']) + '</p>' if ev.get('calibration_note') else ''}</div>
 </div>
 <h3>Regional loading</h3>
 <table><tr><th>Region</th><th class=n>Peak kPa</th><th class=n>PTI kPa·s</th><th class=n>Load %</th><th>Band</th><th>Compared with healthy</th></tr>{rows}</table>
 <h3>Model findings</h3>
 <table><tr><th>Model</th><th>Pattern</th><th class=n>Prob.</th><th class=n>CV AUROC</th><th>Used</th></tr>{models}</table>
 {_layers_html(f.get("conditions"))}
 <h3>Suggested insole (for the insole maker)</h3>
 {_insole_html(spec)}
 <p><b>Why these values</b></p><ul>{rat}</ul>
</section>""")
    reasons = "".join(f"<li>{escape(r)}</li>" for r in ov["reasons"])
    asym = rep.get("asymmetry")
    asym_html = ""
    if asym:
        flagged = [f"{rep['region_labels'][k]} ({v['symmetry_index_pct']:+.0f}%)" for k, v in asym.items() if v["flag"]]
        asym_html = f"<p><b>Left/right asymmetry:</b> {escape(', '.join(flagged)) if flagged else 'no region above 25%'}</p>"
    review = (f"Reviewed by {escape(reviewer.full_name)} on {a.reviewed_at:%Y-%m-%d %H:%M}"
              f"{': ' + escape(a.review_comment) if a.review_comment else ''}") if reviewer else "Not yet reviewed"
    meta = [f"Person <b>{escape(patient.full_name)}</b>"]
    if patient.external_id:
        meta.append("ID " + escape(patient.external_id))
    if patient.age():
        meta.append(f"age {patient.age()}")
    meta += [f"assessment #{a.id}", f"{a.created_at:%Y-%m-%d %H:%M} UTC", review]
    device = (f"Device: {escape(acq.get('device', ''))}, sensor pitch {acq['pitch_x_mm']} by {acq['pitch_y_mm']} mm, {acq['fps']} Hz. "
              + ("Device values confirmed." if not acq.get("assumed")
                 else "<span class=warn>Device values not confirmed, so absolute thresholds were not applied.</span>"))
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><title>Foot assessment #{a.id}, {escape(patient.full_name)}</title>
<style>
body{{font:14px/1.5 "Segoe UI",system-ui,Arial,sans-serif;margin:0;color:#1f2833;background:#fff}}
.top{{background:linear-gradient(100deg,#0e1b2e,#1e3557);color:#fff;padding:22px 32px 20px;position:relative}}
.top:after{{content:"";position:absolute;left:0;right:0;bottom:0;height:3px;background:linear-gradient(90deg,#1e3557,#1f7a8c 30%,#6cb36b 55%,#e3a52b 78%,#c8382c)}}
.top h1{{font:600 24px Bahnschrift,"Segoe UI",sans-serif;margin:0 0 4px}} .top .meta{{color:#c6d1e1;font-size:13px}}
.wrap{{max-width:1080px;margin:0 auto;padding:8px 32px 32px}}
h2{{font:600 20px Bahnschrift,"Segoe UI",sans-serif;color:#0e1b2e;border-bottom:1px solid #dce2e8;padding-bottom:6px;margin-top:34px}}
h2 small{{color:#5f6b78;font:400 12px "Segoe UI",sans-serif;margin-left:8px}} h3{{font:600 15px Bahnschrift,"Segoe UI",sans-serif;color:#1e3557;margin:18px 0 6px}}
table{{border-collapse:collapse;width:100%;margin:6px 0}} td,th{{border-bottom:1px solid #edf0f4;padding:5px 7px;text-align:left;vertical-align:top}}
th{{font-size:12px;color:#5f6b78;background:#fafbfc;border-bottom:1px solid #dce2e8}} td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums}}
.banner{{border-left:6px solid {col};background:linear-gradient(100deg,{bg} 0%,#fff 60%);padding:16px 20px;margin:20px 0 12px;border-radius:6px}}
.banner .k{{font-size:12px;color:#5f6b78}} .level{{font:600 28px Bahnschrift,"Segoe UI",sans-serif;color:{col};margin-bottom:6px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:28px}} img{{max-width:100%}} .note,.warn{{color:#8a5a00;font-size:12px}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);border:1px solid #dce2e8;border-radius:6px;margin:8px 0}}
.stats div{{padding:8px 12px;border-bottom:1px solid #edf0f4}} .stats span{{display:block;font-size:12px;color:#5f6b78}} .stats b{{font:600 16px Bahnschrift,"Segoe UI",sans-serif;color:#0e1b2e}}
.meta2{{color:#5f6b78;font-size:13px}} .disc{{margin-top:32px;font-size:12px;color:#5f6b78;border-top:1px solid #dce2e8;padding-top:8px}}
@media print{{.top{{-webkit-print-color-adjust:exact;print-color-adjust:exact}} .banner,.stats{{-webkit-print-color-adjust:exact;print-color-adjust:exact}} .foot{{page-break-before:always}}}}
</style></head><body>
<div class=top><h1>Plantar pressure foot assessment</h1><div class=meta>{", ".join(meta)}</div></div>
<div class=wrap>
<div class=banner><div class=k>Overall DFU risk (score {ov.get('score', '–')})</div><div class=level>{escape(ov['level'])}</div>
<div>IWGDF: <b>category {iw['category']}, {escape(iw['label'])}</b>{' (screening ' + escape(iw['screening_frequency']) + ')' if iw['applicable'] else ' (not applicable: no diabetes recorded)'}</div>
<ul>{reasons}</ul>{asym_html}</div>
<p class=meta2>{device}</p>
{''.join(feet_html)}
<p class=disc>{escape(rep['disclaimer'])} Software version footcore {escape(rep['footcore_version'])}, generated {escape(rep['generated_at'])}.</p>
</div></body></html>"""

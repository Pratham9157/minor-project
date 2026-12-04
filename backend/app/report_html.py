"""Server-rendered, printable assessment report."""
from __future__ import annotations

from html import escape

LEVEL_COLOR = {"Low": "#1a7f37", "Moderate": "#b35900", "High": "#c62828"}


def _fmt(v, nd=1):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return escape(str(v))


def render_report_html(rep: dict, a, patient, reviewer) -> str:
    ov = rep["overall_risk"]
    iw = rep["iwgdf"]
    acq = rep["acquisition"]
    col = LEVEL_COLOR.get(ov["level"], "#333")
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
            f"<td>{'yes' if m.get('used') else 'no – ' + escape(m.get('why_not_used') or m.get('error') or '')}</td></tr>"
            for m in f["models"]) or "<tr><td colspan=5>No trained models installed</td></tr>"
        spec = f["insole_spec"]; ins = spec["insole"]
        elems = "".join(f"<li>{escape(e['type'].replace('_', ' '))}"
                        f"{' – ' + escape(e.get('label') or '') if e.get('label') else ''}"
                        f"{' at x=%s, y=%s mm' % tuple(e['center_mm']) if e.get('center_mm') else ''}"
                        f"{' · Shore A %s' % e['shore_a'] if e.get('shore_a') else ''}</li>" for e in ins["offloading_elements"]) or "<li>none</li>"
        rat = "".join(f"<li>{escape(r)}</li>" for r in spec["rationale"])
        g = f["geometry"]; gl = ev["global"]
        qc_warn = "".join(f"<li>{escape(k)}: {escape(str(v))}</li>" for k, v in f["qc"].items() if k.startswith("warning"))
        figs = f.get("figures", {})
        feet_html.append(f"""
<section class=foot>
 <h2>{'Left' if side == 'L' else 'Right' if side == 'R' else escape(side)} foot <small>{escape(f['file'])}</small></h2>
 {'<img src="data:image/png;base64,' + figs['maps'] + '">' if figs.get('maps') else ''}
 <div class=grid>
  <div><h3>Geometry &amp; global</h3><table>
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
 <table><tr><th>Region</th><th>Peak kPa</th><th>PTI kPa·s</th><th>Load %</th><th>Band</th><th>vs healthy</th></tr>{rows}</table>
 <h3>Model findings</h3>
 <table><tr><th>Model</th><th>Pattern</th><th>Prob.</th><th>CV AUROC</th><th>Used</th></tr>{models}</table>
 <h3>Suggested insole (hand-off to CAD)</h3>
 <p>Insole length <b>{_fmt(ins['length_mm'])} mm</b> · est. EU size <b>{_fmt(ins['shoe_size_eu_estimate'])}</b> ·
 arch support <b>{escape(ins['arch_support']['type'])}</b> ({_fmt(ins['arch_support']['height_mm'],0)} mm) ·
 heel cup {_fmt(ins['heel_cup_depth_mm'],0)} mm · medial post {_fmt(ins['posting']['medial_rearfoot_wedge_deg'],0)}° ·
 lateral wedge {_fmt(ins['posting']['lateral_wedge_deg'],0)}°</p>
 <ul>{elems}</ul><p><b>Rationale</b></p><ul>{rat}</ul>
</section>""")
    reasons = "".join(f"<li>{escape(r)}</li>" for r in ov["reasons"])
    asym = rep.get("asymmetry")
    asym_html = ""
    if asym:
        flagged = [f"{rep['region_labels'][k]} ({v['symmetry_index_pct']:+.0f}%)" for k, v in asym.items() if v["flag"]]
        asym_html = f"<p><b>Left/right asymmetry:</b> {escape(', '.join(flagged)) if flagged else 'no region above 25%'}</p>"
    review = (f"Reviewed by {escape(reviewer.full_name)} on {a.reviewed_at:%Y-%m-%d %H:%M}"
              f"{': ' + escape(a.review_comment) if a.review_comment else ''}") if reviewer else "Not yet reviewed by a clinician"
    return f"""<!doctype html><html><head><meta charset=utf-8><title>Foot assessment #{a.id} – {escape(patient.full_name)}</title>
<style>
body{{font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1100px;color:#222;padding:0 16px}}
h1{{margin:0 0 4px}} h2{{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:32px}} h2 small{{color:#777;font-weight:normal;font-size:12px}}
table{{border-collapse:collapse;width:100%;margin:6px 0}} td,th{{border-bottom:1px solid #eee;padding:4px 6px;text-align:left}} td.n{{text-align:right;font-variant-numeric:tabular-nums}}
.banner{{border-left:8px solid {col};background:#fafafa;padding:12px 16px;margin:16px 0}} .level{{font-size:22px;font-weight:700;color:{col}}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:24px}} img{{max-width:100%}} .note,.warn{{color:#8a5a00;font-size:12px}}
.meta{{color:#555;font-size:13px}} .disc{{margin-top:32px;font-size:12px;color:#666;border-top:1px solid #ddd;padding-top:8px}}
@media print{{body{{margin:0}} .foot{{page-break-before:always}}}}
</style></head><body>
<h1>Plantar pressure foot assessment</h1>
<div class=meta>Patient <b>{escape(patient.full_name)}</b>{' · ID ' + escape(patient.external_id) if patient.external_id else ''}
{' · age ' + str(patient.age()) if patient.age() else ''} · assessment #{a.id} · {a.created_at:%Y-%m-%d %H:%M} UTC · {review}</div>
<div class=banner><div class=level>Overall DFU risk: {escape(ov['level'])}</div>
<div>IWGDF: <b>category {iw['category']} – {escape(iw['label'])}</b>{' (screening ' + escape(iw['screening_frequency']) + ')' if iw['applicable'] else ' (not applicable: no diabetes recorded)'}</div>
<ul>{reasons}</ul>{asym_html}</div>
<p class=meta>Device: {escape(acq.get('device',''))} · pitch {acq['pitch_x_mm']}×{acq['pitch_y_mm']} mm · {acq['fps']} Hz ·
{'device values confirmed' if not acq.get('assumed') else '<span class=warn>device values not confirmed (absolute thresholds not applied)</span>'}</p>
{''.join(feet_html)}
<p class=disc>{escape(rep['disclaimer'])} · footcore {escape(rep['footcore_version'])} · generated {escape(rep['generated_at'])}</p>
</body></html>"""

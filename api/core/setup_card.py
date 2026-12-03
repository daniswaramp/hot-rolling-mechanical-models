"""Pure-Python printable A4 HTML Mill Setup Card and Schedule A/B comparison helpers."""

from datetime import datetime
import html as html_lib
import os
import sys

import numpy as np

APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app")
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import explainer  # noqa: E402
import model_loader as ml  # noqa: E402

from api.core.scoring import _scaled_interval, physical  # noqa: E402
from api.core.specs import BUILD, SPECS, TARGET_GROUPS, TARGET_LABEL  # noqa: E402

CARD_ACCENT = "#C81E1A"


def _fmt_spec_value(val, step):
    try:
        v = float(val)
    except (TypeError, ValueError):
        return html_lib.escape(str(val))
    if not np.isfinite(v):
        return "—"
    if step < 0.001:
        return f"{v:.4f}"
    if step < 0.01:
        return f"{v:.3f}"
    if step < 1.0:
        return f"{v:.2f}"
    return f"{v:.0f}"


def build_mill_setup_card_html(mill, raw, preds, ind=None, engine="Champion GBDT (Recommended)"):
    """Build a standalone, print-ready HTML Mill Setup Card for the active schedule."""
    raw = raw or {}
    preds = preds or {}
    ind = ind or physical(raw, mill)

    ar3_val = ind.get("ar3") if isinstance(ind, dict) else None
    cqr_mult, cqr_reason = explainer.adaptive_conformal_multiplier(mill, raw, ar3=ar3_val)
    warnings, notices = explainer.check_applicability_domain(mill, raw)

    frt_key = "FM_Finish_Temp" if mill == "Plate" else "Temp_FT_Avg_C"
    finish = float(raw.get(frt_key, 0.0) or 0.0)
    ar3_f = float(ar3_val) if ar3_val is not None and np.isfinite(ar3_val) else 0.0
    frt_margin = finish - ar3_f

    route_title = "Heavy Plate Mill" if mill == "Plate" else "Steckel Coil Mill (HRC)"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    status_cls = "warn" if warnings else "ok"
    status_txt = f"EXTRAPOLATION ({len(warnings)} OOD)" if warnings else "IN-DOMAIN SCHEDULE"

    setpoint_rows = []
    for group, key, label, unit, _lo, _hi, _default, step in SPECS[mill]:
        if group == "Chemistry":
            continue
        shown_unit = "°C" if unit == "C" else unit
        val_str = _fmt_spec_value(raw[key], step) if key in raw else "—"
        setpoint_rows.append(
            f"<tr><td>{html_lib.escape(group)}</td>"
            f"<td><b>{html_lib.escape(label)}</b></td>"
            f"<td class=\"num\">{val_str} <span class=\"u\">{html_lib.escape(shown_unit)}</span></td></tr>"
        )
    if mill == "Plate":
        if "Rolling_Type" in raw:
            setpoint_rows.append(
                f"<tr><td>Route</td><td><b>Physics rolling route</b></td>"
                f"<td class=\"num\">{html_lib.escape(str(raw.get('Rolling_Type', 'AR')))}</td></tr>"
            )
        if "Delivery_Condition" in raw:
            dc_label = "Normalised (AN)" if raw.get("Delivery_Condition") == "N" else "As-Rolled / TMCP (BN)"
            setpoint_rows.append(
                f"<tr><td>Route</td><td><b>Delivery condition</b></td>"
                f"<td class=\"num\">{html_lib.escape(dc_label)}</td></tr>"
            )

    chem_cells = []
    for group, key, label, unit, _lo, _hi, _default, step in SPECS[mill]:
        if group != "Chemistry":
            continue
        val_str = _fmt_spec_value(raw[key], step) if key in raw else "—"
        chem_cells.append(
            f"<div class=\"chem-item\"><span>{html_lib.escape(label)}</span>"
            f"<b>{val_str}%</b></div>"
        )

    physics_items = [
        ("Finishing margin (FRT − Ar3)", f"{frt_margin:+.1f} K", f"Ar3 {ar3_f:.1f} °C"),
        ("Andrews Ar1", f"{float(ind.get('ar1', 0.0)):.1f} °C", "equilibrium lower"),
        ("Pickering σ<sub>ss</sub>", f"{float(ind.get('sigma_ss', 0.0)):.1f} MPa", "solid solution"),
        ("CE<sub>IIW</sub>", f"{float(ind.get('ce_iiw', 0.0)):.3f}", "weldability index"),
        ("P<sub>cm</sub>", f"{float(ind.get('pcm', 0.0)):.3f}", "cold-cracking index"),
        ("True strain (ε)", f"{float(ind.get('true_strain', 0.0)):.2f}", "log thickness ratio"),
        ("Cooling rate proxy", f"{float(ind.get('cooling_rate', 0.0)):.2f}", "route proxy"),
    ]
    physics_html = "".join(
        f"<div class=\"phys-item\"><span>{lbl}</span><b>{val}</b><em>{sub}</em></div>"
        for lbl, val, sub in physics_items
    )

    prop_rows = []
    for group, keys in TARGET_GROUPS[mill]:
        group_rows = []
        for key in keys:
            res = preds.get(key)
            if not res or not np.isfinite(res.get("pred", np.nan)):
                continue
            label, unit = TARGET_LABEL[mill].get(key, (res.get("name", key), res.get("unit", "")))
            tol = ml.TARGET_CONFIG.get(mill, {}).get(key, {}).get("tol", 0.0)
            ci_lo, ci_hi = _scaled_interval(res, key, cqr_mult)
            fam = html_lib.escape(str(res.get("family", "") or ""))
            fam_tag = f"<span class=\"tag\">{fam}</span>" if fam else ""
            note = res.get("note", "")
            note_html = f"<div class=\"subnote\">{html_lib.escape(str(note))}</div>" if note else ""
            group_rows.append(
                f"<tr><td>{html_lib.escape(label)} {fam_tag}{note_html}</td>"
                f"<td class=\"num\"><b>{float(res['pred']):.1f}</b> <span class=\"u\">{html_lib.escape(unit)}</span></td>"
                f"<td class=\"num\">{ci_lo:.1f} – {ci_hi:.1f} <span class=\"u\">{html_lib.escape(unit)}</span></td>"
                f"<td class=\"num\">±{tol:g} {html_lib.escape(unit)}</td></tr>"
            )
        if group_rows:
            prop_rows.append(f"<tr class=\"grp\"><td colspan=\"4\">{html_lib.escape(group)}</td></tr>")
            prop_rows.extend(group_rows)

    warn_block = ""
    if warnings:
        items = "".join(
            f"<li><code>{html_lib.escape(str(w['param']))}</code> = {float(w['val']):.3g} "
            f"({html_lib.escape(str(w['direction']))}, bound {float(w['bound']):.3g})</li>"
            for w in warnings
        )
        warn_block = f"<div class=\"alert warn\"><b>Extrapolation warnings (P01–P99):</b><ul>{items}</ul></div>"

    notice_block = ""
    if notices:
        items = "".join(f"<li>{html_lib.escape(str(n).replace('**', ''))}</li>" for n in notices)
        notice_block = f"<div class=\"alert info\"><b>Domain notices:</b><ul>{items}</ul></div>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mill Setup Card — {html_lib.escape(route_title)}</title>
<style>
  @page {{ size: A4; margin: 12mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0b0d10; background: #fff; margin: 0; padding: 24px; line-height: 1.45; }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #0b0d10; padding-bottom: 12px; margin-bottom: 16px; }}
  .kicker {{ font-size: 11px; letter-spacing: .14em; text-transform: uppercase; color: {CARD_ACCENT}; font-weight: 700; }}
  h1 {{ margin: 4px 0; font-size: 22px; letter-spacing: -.02em; }}
  .meta {{ font-size: 12px; color: #4b5563; }}
  .pill {{ display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; padding: 4px 10px; border-radius: 4px; }}
  .pill.ok {{ background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }}
  .pill.warn {{ background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }}
  .print-btn {{ margin-top: 8px; font-size: 12px; padding: 5px 12px; border: 1px solid #d1d5db; border-radius: 4px; background: #f9fafb; cursor: pointer; }}
  .sec {{ font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: #4b5563; font-weight: 700; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; margin: 18px 0 10px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .08em; color: #6b7280; text-align: left; padding: 6px; border-bottom: 1px solid #e5e7eb; background: #fafbfc; }}
  th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #f1f2f4; vertical-align: middle; }}
  tr.grp td {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .1em; color: {CARD_ACCENT}; font-weight: 700; padding-top: 10px; background: #fff; border-bottom: 1px solid #e5e7eb; }}
  .u {{ color: #6b7280; font-size: 11px; font-weight: 400; }}
  .tag {{ display: inline-block; font-size: 10px; text-transform: uppercase; letter-spacing: .05em; padding: 1px 5px; border: 1px solid #e5e7eb; border-radius: 3px; color: #4b5563; margin-left: 4px; }}
  .subnote {{ font-size: 11px; color: #6b7280; }}
  .chem-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }}
  .chem-item, .phys-item {{ border: 1px solid #e5e7eb; border-radius: 4px; padding: 6px 8px; background: #fafbfc; }}
  .chem-item span, .phys-item span {{ display: block; font-size: 10.5px; color: #6b7280; text-transform: uppercase; letter-spacing: .05em; }}
  .chem-item b, .phys-item b {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 13px; color: #0b0d10; }}
  .phys-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
  .phys-item em {{ display: block; font-style: normal; font-size: 10.5px; color: #6b7280; }}
  .cqr-note {{ margin-top: 10px; padding: 8px 12px; border-left: 3px solid {CARD_ACCENT}; background: #f8fafc; font-size: 12.5px; }}
  .alert {{ margin-top: 10px; padding: 8px 12px; border-radius: 4px; font-size: 12px; }}
  .alert.warn {{ background: #fffbeb; border: 1px solid #fde68a; color: #92400e; }}
  .alert.info {{ background: #eff6ff; border: 1px solid #bfdbfe; color: #1e40af; }}
  .alert ul {{ margin: 4px 0 0 16px; padding: 0; }}
  .foot {{ margin-top: 16px; padding-top: 8px; border-top: 1px solid #e5e7eb; font-size: 11px; color: #6b7280; }}
  @media print {{
    body {{ padding: 0; }}
    .no-print {{ display: none !important; }}
    .card-block {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <div class="kicker">Mill Setup &amp; Certification Card</div>
      <h1>{html_lib.escape(route_title)} ({html_lib.escape(mill)})</h1>
      <div class="meta">Scoring engine: <b>{html_lib.escape(str(engine))}</b> &middot; Generated {html_lib.escape(stamp)}</div>
    </div>
    <div style="text-align:right;">
      <span class="pill {status_cls}">{html_lib.escape(status_txt)}</span><br>
      <button class="print-btn no-print" onclick="window.print()">Print / Save PDF</button>
    </div>
  </div>

  <div class="grid-2 card-block">
    <div>
      <div class="sec">Rolling &amp; Cooling Setpoints</div>
      <table>
        <thead><tr><th>Stage</th><th>Parameter</th><th class="num">Setpoint</th></tr></thead>
        <tbody>{''.join(setpoint_rows)}</tbody>
      </table>
    </div>
    <div>
      <div class="sec">Heat Chemistry (wt%)</div>
      <div class="chem-grid">{''.join(chem_cells)}</div>
    </div>
  </div>

  <div class="card-block">
    <div class="sec">Derived Physics Metrics</div>
    <div class="phys-grid">{physics_html}</div>
  </div>

  <div class="card-block">
    <div class="sec">Certified Property Predictions &amp; Adaptive 95% Conformal Intervals</div>
    <table>
      <thead><tr><th>Property</th><th class="num">Predicted</th><th class="num">95% Conformal Interval</th><th class="num">Cert. Tolerance</th></tr></thead>
      <tbody>{''.join(prop_rows)}</tbody>
    </table>
    <div class="cqr-note">
      <b>Adaptive Conformal Multiplier (CQR): {cqr_mult:.2f}&times;</b> &mdash; {html_lib.escape(cqr_reason)}.
      Nominal split-conformal half-widths are scaled by this factor to reflect local domain density and Ar<sub>3</sub> proximity.
    </div>
    {warn_block}
    {notice_block}
  </div>

  <div class="foot">Build: {html_lib.escape(BUILD)}</div>
</div>
</body>
</html>"""


def _schedule_compare_rows(mill, raw, preds, ind, baseline):
    b_raw = baseline.get("raw") or {}
    b_preds = baseline.get("preds") or {}
    b_ind = baseline.get("ind") or {}

    frt_key = "FM_Finish_Temp" if mill == "Plate" else "Temp_FT_Avg_C"
    cur_margin = float(raw.get(frt_key, 0.0)) - float(ind.get("ar3", 0.0))
    base_margin = float(b_raw.get(frt_key, 0.0)) - float(b_ind.get("ar3", 0.0))

    specs = [
        ("YS_BN", "Yield strength (YS_BN)", "MPa", ".1f",
         preds.get("YS_BN", {}).get("pred", np.nan), b_preds.get("YS_BN", {}).get("pred", np.nan)),
        ("TS_BN", "Tensile strength (TS_BN)", "MPa", ".1f",
         preds.get("TS_BN", {}).get("pred", np.nan), b_preds.get("TS_BN", {}).get("pred", np.nan)),
        ("EL_BN", "Elongation (EL_BN)", "%", ".1f",
         preds.get("EL_BN", {}).get("pred", np.nan), b_preds.get("EL_BN", {}).get("pred", np.nan)),
        ("CE_IIW", "Carbon equivalent (CE_IIW)", "", ".3f",
         ind.get("ce_iiw", np.nan), b_ind.get("ce_iiw", np.nan)),
        ("FRT_Ar3", "Finishing margin (FRT − Ar3)", "K", ".1f",
         cur_margin, base_margin),
    ]
    rows = []
    for key, label, unit, fmt, cur_val, base_val in specs:
        cur_f = float(cur_val) if cur_val is not None else np.nan
        base_f = float(base_val) if base_val is not None else np.nan
        delta = cur_f - base_f if (np.isfinite(cur_f) and np.isfinite(base_f)) else np.nan
        rows.append({
            "key": key, "label": label, "unit": unit, "fmt": fmt,
            "baseline": base_f, "current": cur_f, "delta": delta,
        })
    return rows

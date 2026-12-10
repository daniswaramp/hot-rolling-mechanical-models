"""Simulator tab: predictions with conformal intervals, derived metrics, the mill set-up card and
the schedule A/B comparison."""

import html as html_lib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from core import engines
from core import explainer
from core import model_loader as ml
from core import scoring
from core.mill_config import SPECS, TARGET_GROUPS, TARGET_LABEL
from views.theme import ACCENT, ACCENT_DARK, ACCENT_RAMP, MUTED
from views.ui import BUILD, section


def _scaled_interval(res, key, mult=1.0):
    """Scale a prediction's 95% conformal interval around `pred` by `mult`."""
    lo = float(res["ci_low"])
    hi = float(res["ci_high"])
    pred = float(res["pred"])
    mult = float(mult)
    if abs(mult - 1.0) < 1e-9 or not (np.isfinite(pred) and np.isfinite(lo) and np.isfinite(hi)):
        return lo, hi
    adj_lo = pred - max(0.0, pred - lo) * mult
    adj_hi = pred + max(0.0, hi - pred) * mult
    if key.startswith(("EL_", "Impact_", "Z_")):
        adj_lo = max(0.0, adj_lo)
    return round(adj_lo, 2), round(adj_hi, 2)


def targets_table(mill, predictions, extras=None, engine_label="Champion GBDT",
                  conformal_mult=1.0, conformal_reason=None):
    """Grouped property card: clean readable name, tabular numbers, model holdout uncertainty."""
    extras = extras or {}
    rows, total = [], 0
    span = 4 + len(extras)
    for group, keys in TARGET_GROUPS[mill]:
        rows.append(f'<tr class="grp"><td colspan="{span}">{group}</td></tr>')
        for key in keys:
            res = predictions.get(key)
            if not res or not np.isfinite(res.get("pred", np.nan)):
                continue
            total += 1
            label, unit = TARGET_LABEL[mill].get(key, (res["name"], res["unit"]))
            rmse_tol = ml.TARGET_CONFIG[mill][key]["tol"]
            ci_lo, ci_hi = _scaled_interval(res, key, conformal_mult)
            fam = res.get("family", "")
            fam_badge = f'<span class="tag" style="margin-left:.4rem;">{fam}</span>' if fam else ""
            if mill == "Plate" and key in ("YS_AN", "TS_AN", "EL_AN"):
                coupled_tip = res.get("note", "Coupled to blackplate via dynamic transformation kinetics")
                fam_badge += (f'<span class="tag" style="margin-left:.3rem; background:{ACCENT_RAMP[4]}; '
                              f'color:{ACCENT_DARK}; border:1px solid {ACCENT_RAMP[3]};" '
                              f'title="{coupled_tip}">coupled</span>')
            extra_cells = "".join(
                (f'<td class="alt">{extras[name][key]["pred"]:.1f}</td>'
                 if key in extras[name] and np.isfinite(extras[name][key].get("pred", np.nan)) else '<td class="alt muted">—</td>')
                for name in extras)
            rows.append(f"""<tr>
              <td class="name">{label}{fam_badge}</td>
              <td class="val">{res['pred']:.1f}<span class="unit">{unit}</span></td>
              <td class="rng">{ci_lo:.1f} – {ci_hi:.1f}</td>
              <td class="sub" style="font-family:monospace;">±{rmse_tol:g}&nbsp;{unit}</td>{extra_cells}</tr>""")
    cqr_note = ""
    if conformal_reason:
        cqr_note = (f" · Adaptive CQR: <b>{float(conformal_mult):.2f}&times;</b> "
                    f"({html_lib.escape(str(conformal_reason))})")
    html = (f"<div class=\"card\"><table class=\"ut\"><thead><tr><th>property</th><th>{engine_label.lower()}</th>"
            "<th>95% Split-Conformal Interval</th><th>Certification Tolerance</th>"
            + "".join(f"<th>{n}</th>" for n in extras)
            + "</tr></thead><tbody>" + "".join(rows)
            + f"</tbody></table><div class=\"foot\">{total} certified properties scored through "
              f"{mill} model layer ({engine_label}){cqr_note}.</div></div>")
    st.markdown("".join(line.strip() for line in html.splitlines()), unsafe_allow_html=True)


def _fmt_spec_value(val, step):
    """Format a schedule value cleanly using its spec step resolution."""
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


def build_mill_setup_card_html(mill, raw, preds, ind, engine="Champion GBDT (Recommended)"):
    """Build a standalone, print-ready HTML Mill Setup Card for the active schedule."""
    raw = raw or {}
    preds = preds or {}
    ind = ind or scoring.physical(raw, mill)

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

    # Rolling & cooling setpoints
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

    # Heat chemistry
    chem_cells = []
    for group, key, label, unit, _lo, _hi, _default, step in SPECS[mill]:
        if group != "Chemistry":
            continue
        val_str = _fmt_spec_value(raw[key], step) if key in raw else "—"
        chem_cells.append(
            f"<div class=\"chem-item\"><span>{html_lib.escape(label)}</span>"
            f"<b>{val_str}%</b></div>"
        )

    # Derived physics metrics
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

    # Certified property predictions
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
  .kicker {{ font-size: 11px; letter-spacing: .14em; text-transform: uppercase; color: {ACCENT}; font-weight: 700; }}
  h1 {{ margin: 4px 0; font-size: 22px; letter-spacing: -.02em; }}
  .meta {{ font-size: 12px; color: #4b5563; }}
  .pill {{ display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; padding: 4px 10px; border-radius: 4px; }}
  .pill.ok {{ background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }}
  .pill.warn {{ background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }}
  .print-btn {{ margin-top: 8px; font-size: 12px; padding: 5px 12px; border: 1px solid #d1d5db; border-radius: 4px; background: #f9fafb; cursor: pointer; }}
  .sec {{ font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: #4b5563; font-weight: 700; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; margin: 18px 0 10px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .08em; color: #6b7280; text-align: left; padding: 6px; border-bottom: 1px solid #e5e7eb; background: #fafbfc; }}
  th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #f1f2f4; vertical-align: middle; }}
  tr.grp td {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .1em; color: {ACCENT}; font-weight: 700; padding-top: 10px; background: #fff; border-bottom: 1px solid #e5e7eb; }}
  .u {{ color: #6b7280; font-size: 11px; font-weight: 400; }}
  .tag {{ display: inline-block; font-size: 10px; text-transform: uppercase; letter-spacing: .05em; padding: 1px 5px; border: 1px solid #e5e7eb; border-radius: 3px; color: #4b5563; margin-left: 4px; }}
  .subnote {{ font-size: 11px; color: #6b7280; }}
  .chem-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }}
  .chem-item, .phys-item {{ border: 1px solid #e5e7eb; border-radius: 4px; padding: 6px 8px; background: #fafbfc; }}
  .chem-item span, .phys-item span {{ display: block; font-size: 10.5px; color: #6b7280; text-transform: uppercase; letter-spacing: .05em; }}
  .chem-item b, .phys-item b {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 13px; color: #0b0d10; }}
  .phys-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
  .phys-item em {{ display: block; font-style: normal; font-size: 10.5px; color: #6b7280; }}
  .cqr-note {{ margin-top: 10px; padding: 8px 12px; border-left: 3px solid {ACCENT}; background: #f8fafc; font-size: 12.5px; }}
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
    """Build comparison rows (Schedule B current vs Schedule A pinned baseline)."""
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


def _render_schedule_compare_card(mill, raw, preds, ind, baseline):
    """Render the Schedule Compare (Current vs. Pinned Baseline) comparison card."""
    rows = _schedule_compare_rows(mill, raw, preds, ind, baseline)
    tr_html = []
    for r in rows:
        fmt = r["fmt"]
        unit = f'<span class="unit">{r["unit"]}</span>' if r["unit"] else ""
        base_s = f"{r['baseline']:{fmt}}{unit}" if np.isfinite(r["baseline"]) else "—"
        cur_s = f"{r['current']:{fmt}}{unit}" if np.isfinite(r["current"]) else "—"
        if np.isfinite(r["delta"]):
            sign = "+" if r["delta"] > 0 else ""
            d_color = ACCENT if abs(r["delta"]) > 1e-6 else MUTED
            delta_s = f'<span style="color:{d_color}; font-weight:600;">{sign}{r["delta"]:{fmt}}{unit}</span>'
        else:
            delta_s = "—"
        tr_html.append(
            f'<tr><td class="name">{r["label"]}</td>'
            f'<td class="rng">{base_s}</td>'
            f'<td class="val">{cur_s}</td>'
            f'<td class="val">{delta_s}</td></tr>'
        )
    b_raw = baseline.get("raw") or {}
    diffs = []
    for _grp, key, lbl, _u, _lo, _hi, _d, step in SPECS[mill]:
        if key in raw and key in b_raw:
            try:
                if abs(float(raw[key]) - float(b_raw[key])) > max(1e-9, step * 0.05):
                    diffs.append(f"{lbl}: {_fmt_spec_value(b_raw[key], step)} → {_fmt_spec_value(raw[key], step)}")
            except (TypeError, ValueError):
                continue
    diff_note = " · Changed inputs: " + ", ".join(diffs[:5]) + ("…" if len(diffs) > 5 else "") if diffs else " · Identical inputs to Schedule A."
    pinned_at = html_lib.escape(str(baseline.get("pinned_at", "")))
    pinned_eng = html_lib.escape(str(baseline.get("engine", "")))

    section("Schedule Compare (Current vs. Pinned Baseline)")
    card_html = (
        '<div class="card"><table class="ut">'
        '<thead><tr><th>Metric</th><th>Schedule A (Baseline)</th>'
        '<th>Schedule B (Current)</th><th>Delta (Current − Baseline)</th></tr></thead>'
        f'<tbody>{"".join(tr_html)}</tbody></table>'
        f'<div class="foot">Pinned at {pinned_at} ({pinned_eng}){html_lib.escape(diff_note)}</div></div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def view_simulator(mill, raw, engine="Champion GBDT (Recommended)"):
    # Applicability Domain Monitoring
    warnings, notices = explainer.check_applicability_domain(mill, raw)
    if warnings:
        warn_msg = "**Historical Extrapolation Alert**: The current schedule parameters fall outside the historical 98% mill envelope (P01–P99): " + "; ".join([f"`{w['param']}` = {w['val']:.1f} ({w['direction']})" for w in warnings[:3]])
        st.warning(warn_msg)
    for ntc in notices:
        st.info(ntc)

    section("predicted properties")
    preds = scoring.predict_selected_engine(mill, raw, engine)
    ind = scoring.physical(raw, mill)
    cqr_mult, cqr_reason = explainer.adaptive_conformal_multiplier(mill, raw, ar3=ind["ar3"])

    options = []
    if engines.linear_families(mill):
        options += ["OLS", "Ridge"]
    if engines.nlr_models(mill):
        options.append("NLR")
    if "Ensemble" not in engine:
        options.append("Ensemble (.joblib)")
    for family in ("xgb", "lgbm", "cat"):
        disp = {"xgb": "XGBoost", "lgbm": "LightGBM", "cat": "CatBoost"}[family]
        if disp != engine and family in engines.boosted_index(mill):
            options.append(disp)
    chosen = st.multiselect("Also fit", options, default=[],
                            help="Alternative models to compare side-by-side with the active scoring engine.",
                            key=f"fams_{mill}_{engine}")
    extras = {}
    for family in chosen:
        if family in ("OLS", "Ridge"):
            extras[family] = scoring.predict_linear(mill, raw, family)
        elif family == "NLR":
            extras[family] = scoring.predict_nlr(mill, raw)
        elif family == "Ensemble (.joblib)":
            extras[family] = scoring.predict_one(mill, raw)
        else:
            key = {"XGBoost": "xgb", "LightGBM": "lgbm", "CatBoost": "cat"}[family]
            extras[family] = scoring.predict_boosted(mill, raw, key)
    targets_table(mill, preds, extras, engine_label=engine,
                  conformal_mult=cqr_mult, conformal_reason=cqr_reason)
    if extras:
        parts = []
        for f in extras:
            r2s = [float(v["r2"]) for v in extras[f].values() if isinstance(v, dict) and "r2" in v and pd.notna(v.get("r2"))]
            if r2s:
                parts.append(f"{f} {np.nanmean(r2s):.2f}")
        if parts:
            st.caption("Holdout R² of the added families, averaged over targets: "
                       + ", ".join(parts)
                       + ". Where a linear fit is hopeless the number says so.")

    broken = {k: v["error"] for k, v in preds.items() if v.get("error")}
    if broken:
        with st.expander(f"{len(broken)} target(s) could not be scored", expanded=True):
            st.caption("The shipped artifact refused the feature frame. Paste this when reporting it.")
            for key, why in broken.items():
                st.code(f"{key}: {why[:400]}", language="text")

    # Schedule A vs. B Pinning & Printable Mill Setup Card toolbar
    st.markdown('<div class="breath"></div>', unsafe_allow_html=True)
    pin_key = f"pinned_baseline_{mill}"
    has_pin = pin_key in st.session_state
    tb_cols = st.columns([1.45, 1.05, 1.75, 1.75] if has_pin else [1.45, 1.75, 2.80])
    if tb_cols[0].button("Pin as Baseline (Schedule A)", key=f"pin_base_{mill}", use_container_width=True):
        st.session_state[pin_key] = {
            "raw": dict(raw),
            "preds": {k: dict(v) for k, v in preds.items()},
            "ind": dict(ind),
            "engine": engine,
            "pinned_at": datetime.now().strftime("%H:%M:%S"),
        }
    if has_pin:
        if tb_cols[1].button("Clear baseline", key=f"clear_base_{mill}", use_container_width=True):
            st.session_state.pop(pin_key, None)
        dl_col = tb_cols[2]
    else:
        dl_col = tb_cols[1]
    setup_html = build_mill_setup_card_html(mill, raw, preds, ind, engine)
    dl_col.download_button(
        "Download Mill Setup Card (.html)",
        data=setup_html.encode("utf-8"),
        file_name=f"{mill.lower()}_mill_setup_card.html",
        mime="text/html",
        key=f"dl_setup_card_{mill}",
        use_container_width=True,
    )

    pinned = st.session_state.get(pin_key)
    if pinned:
        st.markdown('<div class="breath"></div>', unsafe_allow_html=True)
        _render_schedule_compare_card(mill, raw, preds, ind, pinned)

    finish = raw.get("FM_Finish_Temp", raw.get("Temp_FT_Avg_C", 0.0))
    margin = finish - ind["ar3"]
    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    section("derived process metrics")
    st.markdown(f"""
<div class="facts">
  <div class="lead"><span>finishing margin above Ar3</span><b>{margin:+.0f}</b><em>K · Ar3 {ind['ar3']:.0f} °C</em></div>
  <div><span>Pickering σ<sub>ss</sub></span><b>{ind['sigma_ss']:.0f}</b><em>MPa</em></div>
  <div><span>CE IIW</span><b>{ind['ce_iiw']:.3f}</b></div>
  <div><span>Pcm</span><b>{ind['pcm']:.3f}</b></div>
  <div><span>true strain</span><b>{ind['true_strain']:.2f}</b></div>
</div>""", unsafe_allow_html=True)

    st.markdown(f'<div class="note">Finishing at {finish:.0f} °C sits {margin:+.0f} K above Ar3 '
                f'({ind["ar3"]:.0f} °C). Below zero the last passes are intercritical, which is where '
                f'properties start to scatter.</div>', unsafe_allow_html=True)

    # In-App Explainability
    st.markdown('<div class="breath"></div>', unsafe_allow_html=True)
    with st.expander("Feature contribution breakdown (TreeSHAP attribution)", expanded=False):
        tgt_choices = list(TARGET_LABEL[mill])
        def_idx = 1 if len(tgt_choices) > 1 else 0  # Default to TS_BN
        chosen_tgt = st.selectbox("Inspect target attribution", tgt_choices, index=def_idx,
                                  format_func=lambda k: TARGET_LABEL[mill][k][0], key=f"shap_tgt_{mill}")
        frame = scoring.prepare_frame(mill, pd.DataFrame([scoring.prepared(raw, mill)]))
        X_explain = scoring.feature_matrix(mill, frame)
        unit = TARGET_LABEL[mill][chosen_tgt][1]
        explainer.render_feature_contributions_ui(mill, chosen_tgt, X_explain, unit=unit,
                                                  family=(engines.champion_plan(mill).get(chosen_tgt) or {}).get("family"))

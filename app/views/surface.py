"""Response surface tab: 1-D slice, 2-D contour and 3-D surface with specification overlays."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import constraints as cons
from core import model_loader as ml
from core import response_surface
from core import scoring
from core import spec_checker as sc
from core import surface_deviations
from core import training_stats as ts
from core import trend_stats as tst
from core.mill_config import SPECS, TARGET_LABEL, axis_range, spec_map, surface_keys
from core.response_surface import HEADER_SWEEP_SIGN
from views.theme import ACCENT, CHART_SERIES, HAIR, INK, MUTED, rgba
from views.ui import prune_stale_widget_key


_SURFACE_DEV_MODE_MAP = {
    "Conservative lower bound (P05)": "p05",
    "Nominal (center)": "nominal",
    "Upper bound (P95)": "p95",
    "Uncertainty spread (P95 − P05)": "spread",
}


def view_surface(mill, raw, engine="Champion GBDT (Recommended)"):
    limits = cons.get_limits(mill, SPECS[mill])
    keys = surface_keys(mill)
    labels = {row[1]: row[2] for row in SPECS[mill]}
    axes = dict(showline=True, linecolor=HAIR, gridcolor="#f1f2f4", zeroline=False,
                tickfont=dict(size=10, color=MUTED), title_font=dict(size=11, color=INK))

    head = st.columns([1.6, 1.2, 1.4], vertical_alignment="bottom")
    view = head[0].radio("View", ["2D contour", "3D surface", "1D slice"],
                         horizontal=True, key=f"v_{mill}")
    head[2].caption(("Bounded by house limits: " + cons.describe(limits)) if limits
                    else f"Engine: {engine}. Rest of schedule held at sidebar values.")

    dev_on, dev_dict, dev_mode, dev_draws = surface_deviations.render_deviation_controls(
        mill, SPECS[mill]
    )
    active_devs = surface_deviations.active_deviations(dev_dict) if dev_on else {}
    couple_post = (mill == "Plate") and bool(st.session_state.get(f"{mill}_post_laminar_auto", True))

    if view == "1D slice":
        _surface_slice(mill, raw, engine, keys, labels, limits, axes,
                       dev_controls=(dev_on, active_devs, dev_draws))
        return

    if not keys:
        st.error("This route ships no sweepable inputs, so there is nothing to plot.")
        return
    left, mid, right = st.columns([1.2, 1.2, 1.6], vertical_alignment="bottom")
    x_key = left.selectbox("Horizontal axis", keys, index=0, key=f"x_{mill}",
                           format_func=lambda k: labels.get(k, k))
    y_opts = [k for k in keys if k != x_key]
    prune_stale_widget_key(f"y_{mill}", y_opts)
    y_key = mid.selectbox("Vertical axis", y_opts, index=min(1, len(y_opts) - 1), key=f"y_{mill}",
                          format_func=lambda k: labels.get(k, k))
    target = right.selectbox("Property", list(TARGET_LABEL[mill]),
                             format_func=lambda k: TARGET_LABEL[mill][k][0], key=f"t_{mill}")
    grid = st.slider("Grid", 15, 41, 25, step=2, key=f"g_{mill}")

    sx, sy = spec_map(mill)[x_key], spec_map(mill)[y_key]
    xs = np.linspace(*axis_range(mill, x_key, limits), grid)
    ys = np.linspace(*axis_range(mill, y_key, limits), grid)
    mode_key = _SURFACE_DEV_MODE_MAP.get(dev_mode, "p05") if active_devs else "nominal"

    if active_devs:
        grid_res = surface_deviations.score_grid_with_deviations(
            mill, raw, x_key, y_key, xs, ys, target, active_devs,
            engine=engine, n_draws=dev_draws, couple_post=couple_post,
        )
        if not np.isfinite(grid_res["nominal"]).any():
            st.error(f"{TARGET_LABEL[mill][target][0]} could not be scored on this route, so the "
                     f"surface has nothing to draw. Switch engine or check models/ for {mill}.")
            return
        z = grid_res[mode_key]
    else:
        frame = pd.DataFrame([dict(raw) for _ in range(grid * grid)])
        frame[x_key] = np.repeat(xs, grid)
        frame[y_key] = np.tile(ys, grid)
        response_surface._sync_tb_thickness_frame(mill, frame, (x_key, y_key), raw_has_ratio=("TB_Ratio" in raw))
        scored = scoring.score_frame(mill, frame, engine=engine)
        if target not in scored.columns:
            st.error(f"{TARGET_LABEL[mill][target][0]} could not be scored on this route, so the "
                     f"surface has nothing to draw. Switch engine or check models/ for {mill}.")
            return
        z = scored[target].values.reshape(grid, grid)

        # grid rows run along x (axis 0) and columns along y (axis 1), both ascending, so the
        # header guardrail is a running max/min along whichever axis carries the headers.
        if mill == "Plate" and target in HEADER_SWEEP_SIGN:
            hdr_axis = 0 if x_key == "ACC_Laminar_Header" else \
                (1 if y_key == "ACC_Laminar_Header" else None)
            if hdr_axis is not None:
                sign = HEADER_SWEEP_SIGN[target]
                z = (np.maximum.accumulate(z, axis=hdr_axis) if sign > 0
                     else np.minimum.accumulate(z, axis=hdr_axis))

    label, unit = TARGET_LABEL[mill][target]
    point = cons.clamp_raw(mill, raw, limits)[0]
    pt_dev = None
    if active_devs:
        pt_dev = surface_deviations.evaluate_point_with_deviations(
            mill, point, target, active_devs,
            engine=engine, n_draws=max(24, dev_draws), couple_post=couple_post,
        )
        here = pt_dev["nominal"]
        here_err = "missing prediction" if not np.isfinite(here) else None
    else:
        here, here_err = scoring.single_target(mill, point, engine, target)
    if not np.isfinite(here):
        st.error(f"The current schedule could not be scored for {label} with {engine}: {here_err}")
        return

    if view == "2D contour":
        # --- spec iso-line overlay (2D branch only): min-type mechanical requirements ------
        ovr_labels, _ovr_lookup = sc.spec_grade_options()
        overlay = st.selectbox("Overlay spec limit", ["None"] + ovr_labels, key=f"ovr_{mill}",
                               help="Draws the chosen tier's minimum requirement for the "
                                    "plotted property as a labelled contour line at the "
                                    "current gauge.")
        thickness = float(raw.get("Plate_T_mm" if mill == "Plate" else "Coil_T_mm",
                                  16.0 if mill == "Plate" else 6.0))
        is_spread = (mode_key == "spread")
        iso_val = (None if (overlay == "None" or is_spread)
                   else response_surface.iso_line_value(mill, overlay, target, thickness,
                                       rolling_type=str(raw.get("Delivery_Condition") or raw.get("Rolling_Type", "AR"))))
        iso_caption, ood_caption = None, None
        z_lbl = f"{label} spread" if is_spread else label

        fig = go.Figure()
        fig.add_trace(go.Contour(
            x=xs, y=ys, z=z, colorscale="Blues", contours=dict(showlabels=True,
            labelfont=dict(size=9, color="white")), line=dict(width=.4, color="rgba(255,255,255,.6)"),
            hovertemplate=f"{sx[2]}: %{{x:.1f}}<br>{sy[2]}: %{{y:.1f}}<br>{z_lbl}: %{{z:.1f}} {unit}<extra></extra>",
        ))
        if iso_val is not None:
            zf = z[np.isfinite(z)]
            z_lo, z_hi = (float(zf.min()), float(zf.max())) if zf.size else (None, None)
            if z_lo is not None and z_lo <= iso_val <= z_hi:
                # Constant-z contours never render (marching squares has no crossings in a
                # flat field), so draw the line from a +-eps band field: the contour level
                # iso_val then falls exactly where z crosses the requirement, and the
                # contour label still prints the required value.
                eps = max(1e-6, 1e-3 * abs(iso_val))
                band = np.where(z >= iso_val, iso_val + eps, iso_val - eps)
                fig.add_trace(go.Contour(
                    x=xs, y=ys, z=band,
                    contours=dict(start=iso_val, end=iso_val, size=eps, coloring="lines",
                                  showlabels=True, labelfont=dict(size=10, color=INK)),
                    line=dict(color="#b91c1c", width=2.2, dash="dash"),
                    showscale=False, hoverinfo="skip"))
                iso_caption = (f"Dashed red line: {overlay} minimum {label} ≥ {iso_val:.0f} "
                               f"{unit} at {thickness:.1f} mm gauge.")
            else:
                rng = (f"the plotted range ({z_lo:.0f}–{z_hi:.0f} {unit})"
                       if z_lo is not None else "the plotted range")
                iso_caption = (f"{overlay} requires {label} ≥ {iso_val:.0f} {unit}, which lies "
                               f"outside {rng}; no iso-line drawn.")
        elif overlay != "None":
            iso_caption = ("Spec iso-line is omitted in Uncertainty spread (P95 − P05) mode."
                           if is_spread else f"No requirement for this property in {overlay}.")

        # --- out-of-envelope shading (2D branch only) ---------------------------------------
        ood = response_surface.surface_ood_mask(mill, xs, ys, x_key, y_key, raw)
        if ood.any():
            xx = np.repeat(xs, grid).reshape(grid, grid)
            yy = np.tile(ys, grid).reshape(grid, grid)
            fig.add_trace(go.Scatter(x=xx[ood], y=yy[ood], mode="markers",
                                     name="outside historical envelope",
                                     marker=dict(size=4, color="#9ca3af", opacity=0.35),
                                     hoverinfo="skip"))
            ood_caption = ("grey points lie outside the mill's historical P01-P99 envelope; "
                           "treat them as extrapolation")

        if pt_dev is not None and np.isfinite(pt_dev.get("p05", np.nan)):
            pt_hover = (f"this schedule<br>Nominal: {pt_dev['nominal']:.1f} {unit}<br>"
                        f"P05: {pt_dev['p05']:.1f} {unit}<br>P95: {pt_dev['p95']:.1f} {unit}<extra></extra>")
            pt_ann = (f"<b>{pt_dev['nominal']:.1f} {unit}</b><br>"
                      f"<span style='font-size:9px'>P05 {pt_dev['p05']:.1f} · P95 {pt_dev['p95']:.1f}</span>")
        else:
            pt_hover = f"this schedule<br>{label}: {here:.1f} {unit}<extra></extra>"
            pt_ann = f"<b>{here:.1f} {unit}</b>"

        fig.add_trace(go.Scatter(x=[point[x_key]], y=[point[y_key]], mode="markers",
                                 marker=dict(size=13, color=INK, line=dict(color="white", width=2.5)),
                                 hovertemplate=pt_hover,
                                 showlegend=False))
        fig.add_annotation(x=point[x_key], y=point[y_key], text=pt_ann,
                           showarrow=True, arrowhead=0, ax=0, ay=-30, bgcolor="white",
                           bordercolor=INK, borderwidth=1, font=dict(size=11, family="JetBrains Mono"))
        fig.update_xaxes(title=sx[2], **axes); fig.update_yaxes(title=sy[2], **axes)
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white")
    else:
        pt_z = (pt_dev.get(mode_key, here) if pt_dev is not None and np.isfinite(pt_dev.get(mode_key, np.nan))
                else here)
        z_title = f"{label} spread [{unit}]" if mode_key == "spread" else f"{label} [{unit}]"
        pt_hover = (f"this schedule<br>Nominal: {pt_dev['nominal']:.1f} {unit}<br>"
                    f"P05: {pt_dev['p05']:.1f} {unit}<br>P95: {pt_dev['p95']:.1f} {unit}<extra></extra>"
                    if pt_dev is not None and np.isfinite(pt_dev.get("p05", np.nan))
                    else f"this schedule<br>{label}: {here:.1f} {unit}<extra></extra>")
        fig = go.Figure(go.Surface(x=xs, y=ys, z=z, colorscale="Blues", showscale=False,
                                   contours=dict(z=dict(show=True, usecolormap=True, project_z=True))))
        fig.add_trace(go.Scatter3d(x=[point[x_key]], y=[point[y_key]], z=[pt_z], mode="markers",
                                   marker=dict(size=5, color=INK), name="this schedule",
                                   hovertemplate=pt_hover))
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0),
                          scene=dict(xaxis=dict(title=sx[2], **axes), yaxis=dict(title=sy[2], **axes),
                                     zaxis=dict(title=z_title, **axes),
                                     camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0))),
                          paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": True})
    if view == "2D contour":
        for cap in (iso_caption, ood_caption):
            if cap:
                st.caption(cap)
    dev_note = ""
    if pt_dev is not None and np.isfinite(pt_dev.get("p05", np.nan)):
        dev_note = (f" Deviation mode: {dev_mode} ({len(active_devs)} perturbed input(s), "
                    f"{dev_draws} draws/node). Active schedule: Nominal {pt_dev['nominal']:.1f} {unit}, "
                    f"P05 {pt_dev['p05']:.1f} {unit}, P95 {pt_dev['p95']:.1f} {unit}.")
    st.markdown(f'<div class="note">Surface held on the mill\'s own feature engineering, not a proxy: '
                f'every node is a full pass through the {mill} pipeline. The marker is the current '
                f'schedule at {here:.1f} {unit}.{dev_note}</div>', unsafe_allow_html=True)


def _surface_slice(mill, raw, engine, keys, labels, limits, axes, dev_controls=None):
    """1D X-Y slice: X = any numeric input, Y = one or more properties."""
    c = st.columns([1.5, 2.6, 1.0], vertical_alignment="bottom")
    x_key = c[0].selectbox("X axis (independent)", keys, index=0, key=f"xs_{mill}",
                           format_func=lambda k: labels.get(k, k))
    y_keys = c[1].multiselect("Y axis (dependent)", list(TARGET_LABEL[mill]),
                              default=["YS_BN", "TS_BN"],
                              format_func=lambda k: TARGET_LABEL[mill][k][0], key=f"ys_{mill}")
    n = c[2].slider("Points", 11, 121, 41, step=5, key=f"np_{mill}")

    if not y_keys:
        st.info("Select at least one property for the Y axis.")
        return

    lo, hi = axis_range(mill, x_key, limits)
    xs = np.linspace(lo, hi, n)
    point = cons.clamp_raw(mill, raw, limits)[0]

    dev_on, active_devs, dev_draws = (dev_controls if dev_controls is not None else (False, {}, 12))
    use_devs = bool(dev_on and active_devs)
    couple_post = (mill == "Plate") and bool(st.session_state.get(f"{mill}_post_laminar_auto", True))

    slice_devs = {}
    try:
        if use_devs:
            slice_devs = surface_deviations.score_slice_with_deviations(
                mill, raw, x_key, xs, y_keys, active_devs,
                engine=engine, n_draws=dev_draws, couple_post=couple_post,
            )
            scores = pd.DataFrame({k: slice_devs[k]["nominal"] for k in slice_devs})
        else:
            scores = response_surface._slice_scores(mill, x_key, tuple(xs), engine,
                                   tuple(sorted(dict(raw).items())),
                                   couple_post=couple_post)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Sweep failed: {exc}")
        return

    conf = ml.get_conformal_intervals(mill)
    gauge = raw.get(ts.GEOMETRY[mill][0])
    observed = tst.bins_for(mill, x_key, gauge)

    missing = [k for k in y_keys if k not in scores.columns]
    if missing:
        st.warning("Not scored on this route: "
                   + ", ".join(TARGET_LABEL[mill][k][0] for k in missing))
        y_keys = [k for k in y_keys if k in scores.columns]
    if not y_keys:
        return

    def half_width(key):
        if conf is not None and not conf.empty and "Target" in conf.columns:
            row = conf[conf["Target"] == key]
            if not row.empty and "Conformal_Half_Width_95" in row.columns:
                return float(row["Conformal_Half_Width_95"].values[0])
        return None

    by_unit = {}
    for key in y_keys:
        by_unit.setdefault(TARGET_LABEL[mill][key][1], []).append(key)
    units = list(by_unit)

    fig = make_subplots(rows=len(units), cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[f"[{u}]" for u in units])
    palette = CHART_SERIES
    first_key, hw = y_keys[0], half_width(y_keys[0])

    for r, unit in enumerate(units, start=1):
        for i, key in enumerate(by_unit[unit]):
            label, _ = TARGET_LABEL[mill][key]
            y = scores[key].to_numpy(dtype=float)
            color = palette[i % len(palette)]
            if use_devs and key in slice_devs:
                p95 = np.asarray(slice_devs[key]["p95"], dtype=float)
                p05 = np.asarray(slice_devs[key]["p05"], dtype=float)
                fig.add_trace(go.Scatter(x=xs, y=p95, line=dict(width=0), hoverinfo="skip",
                                         showlegend=False), row=r, col=1)
                fig.add_trace(go.Scatter(x=xs, y=p05, line=dict(width=0), fill="tonexty",
                                         fillcolor=rgba(color, .14), hoverinfo="skip",
                                         name=f"{label} P05–P95 (±dev)"), row=r, col=1)
            elif key == first_key and hw:
                fig.add_trace(go.Scatter(x=xs, y=y + hw, line=dict(width=0), hoverinfo="skip",
                                         showlegend=False), row=r, col=1)
                fig.add_trace(go.Scatter(x=xs, y=y - hw, line=dict(width=0), fill="tonexty",
                                         fillcolor=rgba(ACCENT, .12), hoverinfo="skip",
                                         showlegend=False, name=f"{label} 95% band"), row=r, col=1)
            fig.add_trace(go.Scatter(
                x=xs, y=y, mode="lines", name=label, line=dict(color=color, width=2.2),
                hovertemplate=f"{labels.get(x_key, x_key)} %{{x:.2f}}<br>{label} %{{y:.1f}} {unit}<extra></extra>",
            ), row=r, col=1)

            points = [(b["x"], b["targets"][key]) for b in observed if key in b.get("targets", {})]
            if points:
                fig.add_trace(go.Scatter(
                    x=[p[0] for p in points], y=[p[1]["mean"] for p in points],
                    error_y=dict(type="data", array=[p[1]["se"] for p in points],
                                 thickness=1, width=3, color=MUTED),
                    mode="markers", name=f"{label} · observed, adjusted",
                    marker=dict(size=7, symbol="diamond-open", color=color),
                    customdata=[p[1]["n"] for p in points],
                    hovertemplate=(f"{labels.get(x_key, x_key)} %{{x:.1f}}<br>"
                                   f"observed {label} %{{y:.1f}} {unit}<br>n=%{{customdata}}"
                                   "<extra></extra>"),
                ), row=r, col=1)
        fig.update_yaxes(title=unit, row=r, col=1, **axes)
        if x_key in limits:
            for xv in limits[x_key]:
                fig.add_vline(x=xv, line=dict(color=MUTED, width=1, dash="dash"), row=r, col=1)

    op = scoring.predict_selected_engine(mill, point, engine)
    op_x = float(point.get(x_key, xs[len(xs) // 2]))
    for r, unit in enumerate(units, start=1):
        for key in by_unit[unit]:
            val = op.get(key, {}).get("pred")
            if val is not None and np.isfinite(val):
                fig.add_trace(go.Scatter(
                    x=[op_x], y=[float(val)], mode="markers", showlegend=False,
                    marker=dict(size=9, color=INK, line=dict(color="white", width=2)),
                    hovertemplate=f"this schedule<br>{TARGET_LABEL[mill][key][0]} {float(val):.1f} {unit}<extra></extra>",
                ), row=r, col=1)

    fig.update_xaxes(title=labels.get(x_key, x_key), row=len(units), col=1, **axes)
    fig.update_layout(height=280 * len(units) + 90, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="white", legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": True})
    if mill == "Plate" and x_key == "ACC_Laminar_Header" \
            and any(k in HEADER_SWEEP_SIGN for k in y_keys):
        st.caption("monotone physics guardrail applied to this header sweep (residual tree noise "
                   "removed); single-schedule predictions remain the raw model.")

    if use_devs:
        dev_rows = []
        for key in y_keys:
            pt_dev = surface_deviations.evaluate_point_with_deviations(
                mill, point, key, active_devs,
                engine=engine, n_draws=max(24, dev_draws), couple_post=couple_post,
            )
            nom_val = pt_dev.get("nominal")
            if nom_val is None or not np.isfinite(nom_val):
                nom_val = op.get(key, {}).get("pred")
            p05_val = pt_dev.get("p05")
            p95_val = pt_dev.get("p95")
            spr_val = pt_dev.get("spread")
            dev_rows.append({
                "Property": TARGET_LABEL[mill][key][0],
                "Unit": TARGET_LABEL[mill][key][1],
                labels.get(x_key, x_key): round(op_x, 3),
                "Nominal": round(float(nom_val), 2) if nom_val is not None and np.isfinite(nom_val) else None,
                "P05": round(float(p05_val), 2) if p05_val is not None and np.isfinite(p05_val) else None,
                "P95": round(float(p95_val), 2) if p95_val is not None and np.isfinite(p95_val) else None,
                "Spread (P95−P05)": round(float(spr_val), 2) if spr_val is not None and np.isfinite(spr_val) else None,
            })
        st.dataframe(pd.DataFrame(dev_rows), hide_index=True, use_container_width=True)
    else:
        show_row = {labels.get(x_key, x_key): round(op_x, 3)}
        for key in y_keys:
            val = op.get(key, {}).get("pred")
            show_row[TARGET_LABEL[mill][key][0]] = (round(float(val), 2) if val is not None and np.isfinite(val) else None)
        st.dataframe(pd.DataFrame([show_row]), hide_index=True, use_container_width=True)

    band_note = (
        f". Shaded bands show P05–P95 under {len(active_devs)} input deviation(s) ({dev_draws} draws/step)."
        if use_devs else
        (f". Shaded band is the 95% split-conformal interval for {TARGET_LABEL[mill][first_key][0]}." if hw else ".")
    )
    note = (f"Slice through the {mill} pipeline at the sidebar schedule; "
            f"{labels.get(x_key, x_key)} swept over {lo:g}-{hi:g}"
            + (", bounded by the house limits" if x_key in limits else "")
            + band_note)
    if observed:
        note += (" Open diamonds are population means from the cleaned training table, adjusted for "
                 "chemistry, gauge and cooling (partial residual) and narrowed to the entered "
                 "gauge band, not this exact schedule; bars are ±1 standard error. Where that "
                 "scatter is wider than the step you are reading, the step is not distinguishable.")
    st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)

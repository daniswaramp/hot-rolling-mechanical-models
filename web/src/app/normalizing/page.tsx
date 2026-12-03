"use client";

import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Flame, Loader2 } from "lucide-react";
import { apiPost } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { PlotlyChart, GRP_PLOTLY_COLORWAY, GRP_SEQUENTIAL_COLORSCALE } from "@/components/charts/PlotlyChart";
import {
  Callout,
  Card,
  Field,
  MetricTile,
  SectionLabel,
  StatusPill,
  SubTabs,
  inputCls,
  selectCls,
} from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

type NormTab = "overview" | "precip" | "window" | "calibration";

const REGIME_TONE: Record<string, "pass" | "warn" | "info" | "fail" | "neutral"> = {
  FULL_NORMALIZING: "pass",
  INTERCRITICAL: "warn",
  SUBCRITICAL_TEMPERING: "info",
  GRAIN_COARSENING: "fail",
};

export default function NormalizingPage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedules = useScheduleStore((s) => s.schedules);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);

  const [tab, setTab] = useState<NormTab>("overview");
  const [tSoakC, setTSoakC] = useState(910);
  const [residenceMin, setResidenceMin] = useState(35);
  const [heatingRate, setHeatingRate] = useState(1.2);
  const [coolingMode, setCoolingMode] = useState("still_air");

  const effectiveRaw = useMemo(
    () => getEffectiveRaw(mill),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [mill, schedules, postLaminarAuto, deliveryCondition]
  );

  const predQuery = useQuery<any>({
    queryKey: ["normalizing-predict", mill, engine, effectiveRaw, tSoakC, residenceMin, heatingRate, coolingMode],
    queryFn: () =>
      apiPost("/physics/normalizing/predict", {
        mill,
        raw: effectiveRaw,
        t_soak_c: tSoakC,
        residence_min: residenceMin,
        heating_rate_min_per_mm: heatingRate,
        cooling_mode: coolingMode,
        engine,
        include_curves: true,
      }),
  });

  const winQuery = useQuery<any>({
    queryKey: ["normalizing-window", mill, engine, effectiveRaw, heatingRate, coolingMode],
    enabled: tab === "window",
    queryFn: () =>
      apiPost("/physics/normalizing/window", {
        mill,
        raw: effectiveRaw,
        t_min: 780,
        t_max: 1020,
        r_min: 10,
        r_max: 180,
        nt: 21,
        nr: 21,
        heating_rate_min_per_mm: heatingRate,
        cooling_mode: coolingMode,
        engine,
      }),
  });

  const d = predQuery.data;
  const win = winQuery.data;

  const ysComps = useMemo(() => Object.entries<number>(d?.strength_components || {}), [d]);
  const tsComps = useMemo(() => Object.entries<number>(d?.ts_strength_components || {}), [d]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            Furnace Normalizing (+N) Physics &amp; Hybrid Anchor
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Austenite soak transformation (Ac1/Ac3), Zener-Ostwald grain growth, precipitate dissolution, and ML-anchored hybrid predictions.
          </p>
        </div>
        {(predQuery.isFetching || winQuery.isFetching) && (
          <span className="inline-flex items-center gap-1.5 text-xs font-mono text-[#64748B]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C81E1A]" />
            Computing furnace cycle...
          </span>
        )}
      </div>

      {/* Furnace Controls */}
      <Card className="p-4">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <Field label="Furnace Soak Temp (°C)">
            <input
              type="number"
              step={5}
              min={600}
              max={1150}
              value={tSoakC}
              onChange={(e) => setTSoakC(Number(e.target.value) || 910)}
              className={cn(inputCls, "font-mono")}
            />
          </Field>
          <Field label="Furnace Residence (min)">
            <input
              type="number"
              step={5}
              min={2}
              max={300}
              value={residenceMin}
              onChange={(e) => setResidenceMin(Number(e.target.value) || 35)}
              className={cn(inputCls, "font-mono")}
            />
          </Field>
          <Field label="Heating Rate (min/mm)">
            <input
              type="number"
              step={0.1}
              min={0.3}
              max={4.0}
              value={heatingRate}
              onChange={(e) => setHeatingRate(Number(e.target.value) || 1.2)}
              className={cn(inputCls, "font-mono")}
            />
          </Field>
          <Field label="Post-Furnace Cooling">
            <select
              value={coolingMode}
              onChange={(e) => setCoolingMode(e.target.value)}
              className={selectCls}
            >
              <option value="still_air">Still Air</option>
              <option value="forced_air">Forced Air</option>
              <option value="mist">Air / Mist</option>
            </select>
          </Field>
        </div>
      </Card>

      {predQuery.error && (
        <Callout tone="fail" title="Normalizing Simulation Error">
          {(predQuery.error as Error)?.message}
        </Callout>
      )}

      {predQuery.isLoading && !d && (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Computing furnace soak &amp; normalizing hybrid model...
        </Card>
      )}

      {d && (
        <>
          {/* Regime KPI Banner */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            <MetricTile
              label="Hybrid YS (+N)"
              value={`${formatNum(d.hybrid?.ys_hybrid_mpa, 1)} MPa`}
              sub={
                d.hybrid?.ys_ci_low != null
                  ? `CQR ${formatNum(d.hybrid.ys_ci_low, 0)}–${formatNum(d.hybrid.ys_ci_high, 0)}`
                  : `Phys ${formatNum(d.physics?.ys_phys_mpa, 0)}`
              }
            />
            <MetricTile
              label="Hybrid TS (+N)"
              value={`${formatNum(d.hybrid?.ts_hybrid_mpa, 1)} MPa`}
              sub={
                d.hybrid?.ts_ci_low != null
                  ? `CQR ${formatNum(d.hybrid.ts_ci_low, 0)}–${formatNum(d.hybrid.ts_ci_high, 0)}`
                  : `Phys ${formatNum(d.physics?.ts_phys_mpa, 0)}`
              }
            />
            <MetricTile
              label="Hybrid EL (+N)"
              value={`${formatNum(d.hybrid?.el_hybrid_pct, 1)} %`}
              sub={`Phys ${formatNum(d.physics?.el_phys_pct, 1)}%`}
            />
            <MetricTile
              label="Ferrite d_α / d_γ"
              value={`${formatNum(d.grain?.d_alpha_um, 1)} / ${formatNum(d.grain?.d_gamma_final_um, 1)} µm`}
              sub={`Pinning ${formatNum(d.grain?.pinning_ratio, 2)}`}
            />
            <MetricTile
              label="Ac1 / Ac3"
              value={`${formatNum(d.ac1_c, 0)} / ${formatNum(d.ac3_c, 0)} °C`}
              sub={`Effective soak ${formatNum(d.thermal?.t_eff_soak_min, 1)} min`}
            />
            <MetricTile
              label="Furnace Regime"
              value={d.grain?.regime_label || d.regime}
              badge={
                <StatusPill
                  tone={REGIME_TONE[d.regime] || "neutral"}
                  label={d.regime || "—"}
                />
              }
            />
          </div>

          {d.grain?.regime_note && (
            <Callout tone="info" title="Thermal Transformation Guidance">
              <div className="flex items-center gap-2">
                <Flame className="w-4 h-4 text-[#C81E1A] shrink-0" />
                <span>{d.grain.regime_note}</span>
              </div>
            </Callout>
          )}

          <SubTabs
            tabs={[
              { id: "overview", label: "Strength Breakdown & Soak Sensitivity" },
              { id: "precip", label: "Precipitates & Grain Kinetics" },
              { id: "window", label: "2D Operating Window (T × Residence)" },
              { id: "calibration", label: "ML Baseline & Calibration Audit" },
            ]}
            value={tab}
            onChange={setTab}
          />

          {/* Subtab 1: Strength Breakdown + 1D Sensitivity */}
          {tab === "overview" && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <PlotlyChart
                  height={350}
                  data={[
                    {
                      type: "bar",
                      x: ysComps.map(([k]) => k),
                      y: ysComps.map(([, v]) => v),
                      name: "YS Components",
                      marker: { color: "#1D4ED8" },
                    },
                    {
                      type: "bar",
                      x: tsComps.map(([k]) => k),
                      y: tsComps.map(([, v]) => v),
                      name: "TS Components",
                      marker: { color: "#0F766E" },
                    },
                  ]}
                  layout={{
                    title: { text: "Constitutive Strengthening Contributions (MPa)", font: { size: 13 } },
                    barmode: "group",
                    yaxis: { title: "Stress Contribution (MPa)" },
                  }}
                />

                <PlotlyChart
                  height={350}
                  data={[
                    {
                      type: "scatter",
                      mode: "lines",
                      x: d.sensitivity_t_soak?.t_soak_c || [],
                      y: d.sensitivity_t_soak?.hybrid_ys || [],
                      name: "Hybrid YS (MPa)",
                      line: { color: "#1D4ED8", width: 2.2 },
                    },
                    {
                      type: "scatter",
                      mode: "lines",
                      x: d.sensitivity_t_soak?.t_soak_c || [],
                      y: d.sensitivity_t_soak?.hybrid_ts || [],
                      name: "Hybrid TS (MPa)",
                      line: { color: "#0F766E", width: 2.2 },
                    },
                    {
                      type: "scatter",
                      mode: "lines",
                      x: d.sensitivity_t_soak?.t_soak_c || [],
                      y: d.sensitivity_t_soak?.physics_ys || [],
                      name: "Physics YS (MPa)",
                      line: { color: "#1D4ED8", dash: "dash", width: 1.5 },
                    },
                  ]}
                  layout={{
                    title: { text: "Soak Temperature Sensitivity (780–1020 °C)", font: { size: 13 } },
                    xaxis: { title: "Soak Temperature (°C)" },
                    yaxis: { title: "Strength (MPa)" },
                    shapes: [
                      { type: "line", x0: d.ac3_c, x1: d.ac3_c, y0: 0, y1: 1, yref: "paper", line: { color: "#C81E1A", dash: "dot", width: 1.8 } },
                    ],
                  }}
                />
              </div>

              <PlotlyChart
                height={330}
                data={[
                  {
                    type: "scatter",
                    mode: "lines",
                    x: d.sensitivity_residence?.residence_min || [],
                    y: d.sensitivity_residence?.hybrid_ys || [],
                    name: "Hybrid YS (MPa)",
                    line: { color: "#1D4ED8", width: 2.2 },
                  },
                  {
                    type: "scatter",
                    mode: "lines",
                    x: d.sensitivity_residence?.residence_min || [],
                    y: d.sensitivity_residence?.hybrid_ts || [],
                    name: "Hybrid TS (MPa)",
                    line: { color: "#0F766E", width: 2.2 },
                  },
                ]}
                layout={{
                  title: { text: "Furnace Residence Sensitivity (10–180 min)", font: { size: 13 } },
                  xaxis: { title: "Total Residence (min)" },
                  yaxis: { title: "Strength (MPa)" },
                }}
              />
            </div>
          )}

          {/* Subtab 2: Precipitates & Grain Kinetics */}
          {tab === "precip" && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <PlotlyChart
                height={360}
                data={Object.entries<any>(d.solubility_curves?.elements || {}).map(([m, el], idx) => ({
                  type: "scatter",
                  mode: "lines",
                  x: d.solubility_curves?.temps_c || [],
                  y: (el.bound_frac || []).map((v: number) => v * 100),
                  name: `${m} Bound (%)`,
                  line: { color: GRP_PLOTLY_COLORWAY[idx % GRP_PLOTLY_COLORWAY.length], width: 2 },
                }))}
                layout={{
                  title: { text: "Equilibrium Precipitate Bound Fraction vs Temp", font: { size: 13 } },
                  xaxis: { title: "Temperature (°C)" },
                  yaxis: { title: "Bound Fraction (%)" },
                }}
              />

              <PlotlyChart
                height={360}
                data={Object.entries<any>(d.kinetics_series?.elements || {}).map(([m, el], idx) => ({
                  type: "scatter",
                  mode: "lines",
                  x: d.kinetics_series?.time_min || [],
                  y: (el.bound_frac || []).map((v: number) => v * 100),
                  name: `${m} Kinetic (%)`,
                  line: { color: GRP_PLOTLY_COLORWAY[idx % GRP_PLOTLY_COLORWAY.length], width: 2 },
                }))}
                layout={{
                  title: { text: `Isothermal Kinetics @ ${tSoakC} °C`, font: { size: 13 } },
                  xaxis: { title: "Time (min)" },
                  yaxis: { title: "Bound Fraction (%)" },
                }}
              />

              <PlotlyChart
                height={350}
                data={[
                  {
                    type: "scatter",
                    mode: "lines",
                    x: d.grain?.soak_time_min || [],
                    y: d.grain?.d_gamma_um_series || [],
                    name: "Austenite Grain d_γ (µm)",
                    line: { color: "#1D4ED8", width: 2.3 },
                  },
                  {
                    type: "scatter",
                    mode: "lines",
                    x: d.grain?.soak_time_min || [],
                    y: d.grain?.d_lim_um_series || [],
                    name: "Zener Limiting d_lim (µm)",
                    line: { color: "#C81E1A", dash: "dash", width: 2 },
                  },
                ]}
                layout={{
                  title: { text: "Austenite Grain Growth vs Zener Pinning Limit", font: { size: 13 } },
                  xaxis: { title: "Effective Soak Time (min)" },
                  yaxis: { title: "Grain Size (µm)" },
                }}
              />

              <PlotlyChart
                height={350}
                data={[
                  {
                    type: "scatter",
                    mode: "lines",
                    x: d.grain?.soak_time_min || [],
                    y: d.grain?.r_ppt_nm_series || [],
                    name: "Mean Particle Radius r_ppt (nm)",
                    line: { color: "#6D28D9", width: 2.3 },
                  },
                ]}
                layout={{
                  title: { text: "Ostwald Ripening Precipitate Radius", font: { size: 13 } },
                  xaxis: { title: "Effective Soak Time (min)" },
                  yaxis: { title: "Radius (nm)" },
                }}
              />
            </div>
          )}

          {/* Subtab 3: 2D Operating Window */}
          {tab === "window" && (
            <div className="space-y-4">
              {winQuery.error && (
                <Callout tone="fail" title="Operating Window Error">
                  {(winQuery.error as Error)?.message}
                </Callout>
              )}
              {win ? (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <PlotlyChart
                    height={390}
                    data={[
                      {
                        type: "contour",
                        x: win.t_grid,
                        y: win.r_grid,
                        z: win.ys_grid,
                        colorscale: GRP_SEQUENTIAL_COLORSCALE,
                        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#0F172A" } },
                        colorbar: { title: "YS (MPa)" },
                      },
                    ]}
                    layout={{
                      title: { text: "Hybrid YS (+N) Operating Window", font: { size: 13 } },
                      xaxis: { title: "Soak Temp (°C)" },
                      yaxis: { title: "Residence (min)" },
                    }}
                  />
                  <PlotlyChart
                    height={390}
                    data={[
                      {
                        type: "contour",
                        x: win.t_grid,
                        y: win.r_grid,
                        z: win.ts_grid,
                        colorscale: GRP_SEQUENTIAL_COLORSCALE,
                        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#0F172A" } },
                        colorbar: { title: "TS (MPa)" },
                      },
                    ]}
                    layout={{
                      title: { text: "Hybrid TS (+N) Operating Window", font: { size: 13 } },
                      xaxis: { title: "Soak Temp (°C)" },
                      yaxis: { title: "Residence (min)" },
                    }}
                  />
                  <PlotlyChart
                    height={390}
                    data={[
                      {
                        type: "contour",
                        x: win.t_grid,
                        y: win.r_grid,
                        z: win.d_alpha_grid,
                        colorscale: GRP_SEQUENTIAL_COLORSCALE,
                        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#0F172A" } },
                        colorbar: { title: "d_α (µm)" },
                      },
                    ]}
                    layout={{
                      title: { text: "Transformed Ferrite Grain Size d_α (µm)", font: { size: 13 } },
                      xaxis: { title: "Soak Temp (°C)" },
                      yaxis: { title: "Residence (min)" },
                    }}
                  />
                  <PlotlyChart
                    height={390}
                    data={[
                      {
                        type: "contour",
                        x: win.t_grid,
                        y: win.r_grid,
                        z: win.pinning_ratio_grid,
                        colorscale: GRP_SEQUENTIAL_COLORSCALE,
                        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#0F172A" } },
                        colorbar: { title: "d_γ / d_lim" },
                      },
                    ]}
                    layout={{
                      title: { text: "Zener Pinning Ratio (d_γ / d_lim)", font: { size: 13 } },
                      xaxis: { title: "Soak Temp (°C)" },
                      yaxis: { title: "Residence (min)" },
                    }}
                  />
                </div>
              ) : !winQuery.error ? (
                <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
                  <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
                  Generating 21×21 T_soak × Residence operating window...
                </Card>
              ) : null}
            </div>
          )}

          {/* Subtab 4: ML Baseline & Calibration */}
          {tab === "calibration" && (
            <div className="space-y-4">
              <SectionLabel>Hybrid vs ML Baseline Comparison</SectionLabel>
              <Card className="overflow-hidden">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                    <thead>
                      <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                        <th className="py-2 px-4">Property</th>
                        <th className="py-2 px-3 text-right">ML As-Rolled (BN)</th>
                        <th className="py-2 px-3 text-right">ML Normalized (AN)</th>
                        <th className="py-2 px-3 text-right">Standalone Physics</th>
                        <th className="py-2 px-3 text-right">Anchored Hybrid</th>
                        <th className="py-2 px-4 text-right">Delta vs ML AN</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E6EC]">
                      <tr>
                        <td className="py-2 px-4 font-sans font-medium">Yield Strength (MPa)</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.ml_baseline?.YS_BN, 1)}</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.ml_baseline?.YS_AN, 1)}</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.physics?.ys_phys_mpa, 1)}</td>
                        <td className="py-2 px-3 text-right font-semibold text-[#1D4ED8]">{formatNum(d.hybrid?.ys_hybrid_mpa, 1)}</td>
                        <td className="py-2 px-4 text-right">{formatNum(d.hybrid?.ys_delta_mpa, 1)}</td>
                      </tr>
                      <tr>
                        <td className="py-2 px-4 font-sans font-medium">Tensile Strength (MPa)</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.ml_baseline?.TS_BN, 1)}</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.ml_baseline?.TS_AN, 1)}</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.physics?.ts_phys_mpa, 1)}</td>
                        <td className="py-2 px-3 text-right font-semibold text-[#1D4ED8]">{formatNum(d.hybrid?.ts_hybrid_mpa, 1)}</td>
                        <td className="py-2 px-4 text-right">{formatNum(d.hybrid?.ts_delta_mpa, 1)}</td>
                      </tr>
                      <tr>
                        <td className="py-2 px-4 font-sans font-medium">Elongation (%)</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.ml_baseline?.EL_BN, 1)}</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.ml_baseline?.EL_AN, 1)}</td>
                        <td className="py-2 px-3 text-right">{formatNum(d.physics?.el_phys_pct, 1)}</td>
                        <td className="py-2 px-3 text-right font-semibold text-[#1D4ED8]">{formatNum(d.hybrid?.el_hybrid_pct, 1)}</td>
                        <td className="py-2 px-4 text-right">{formatNum(d.hybrid?.el_delta_pct, 1)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </Card>

              <Callout tone="info" title="Calibration Provenance">
                Source: <code className="font-mono">{d.calibration_meta?.source}</code> · Reference cycle{" "}
                {formatNum(d.calibration_meta?.t_soak_ref_c, 0)} °C @{" "}
                {formatNum(d.calibration_meta?.soak_min_per_mm_ref, 2)} min/mm.
              </Callout>
            </div>
          )}
        </>
      )}
    </div>
  );
}

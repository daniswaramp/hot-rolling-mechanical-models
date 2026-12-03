"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Layers, Loader2 } from "lucide-react";
import { apiGet, apiPost } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { useMillSchema } from "@/hooks/useMillSchema";
import { PlotlyChart, GRP_PLOTLY_COLORWAY, GRP_SEQUENTIAL_COLORSCALE } from "@/components/charts/PlotlyChart";
import {
  Accordion,
  Callout,
  Card,
  Field,
  SectionLabel,
  StatusPill,
  inputCls,
  selectCls,
} from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

type SurfaceMode = "2d" | "3d" | "1d";

const DEV_PRESETS: Record<string, Record<string, number>> = {
  none: {},
  tight: {
    FM_Temp_Before_Rolling: 10,
    FM_Finish_Temp: 8,
    Temp_Transfer_Bar_C: 10,
    Temp_FT_Avg_C: 8,
    Temp_CT_Top_C: 10,
    Chem_C: 0.006,
    Chem_Mn: 0.02,
  },
  standard: {
    FM_Temp_Before_Rolling: 20,
    FM_Finish_Temp: 15,
    ACC_Laminar_Header: 1,
    Temp_Transfer_Bar_C: 20,
    Temp_FT_Avg_C: 15,
    Temp_CT_Top_C: 20,
    Chem_C: 0.012,
    Chem_Mn: 0.04,
    Chem_Si: 0.02,
  },
  wide: {
    FM_Temp_Before_Rolling: 35,
    FM_Finish_Temp: 25,
    ACC_Laminar_Header: 2,
    Temp_Transfer_Bar_C: 35,
    Temp_FT_Avg_C: 25,
    Temp_CT_Top_C: 30,
    Chem_C: 0.02,
    Chem_Mn: 0.06,
    Chem_Si: 0.03,
  },
};

function linspace(min: number, max: number, n: number): number[] {
  if (n <= 1) return [min];
  const step = (max - min) / (n - 1);
  return Array.from({ length: n }, (_, i) => Number((min + i * step).toFixed(4)));
}

export default function SurfacePage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedules = useScheduleStore((s) => s.schedules);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);

  const { data: schema } = useMillSchema(mill);
  const { data: specsData } = useQuery<{ options: { label: string }[] }>({
    queryKey: ["specs-catalog"],
    queryFn: () => apiGet("/specs"),
    staleTime: 30 * 60_000,
  });

  const [mode, setMode] = useState<SurfaceMode>("2d");
  const [xKey, setXKey] = useState("");
  const [yKey, setYKey] = useState("");
  const [target, setTarget] = useState("TS_BN");
  const [sliceTargets, setSliceTargets] = useState<string[]>(["YS_BN", "TS_BN"]);
  const [couplePost, setCouplePost] = useState(true);
  const [includeTrends, setIncludeTrends] = useState(true);
  const [specLabel, setSpecLabel] = useState("None");
  const [devPreset, setDevPreset] = useState<"none" | "tight" | "standard" | "wide">("none");
  const [deviations, setDeviations] = useState<Record<string, number>>({});
  const [nDraws, setNDraws] = useState(16);
  const [gridN, setGridN] = useState(25);

  const effectiveRaw = useMemo(
    () => getEffectiveRaw(mill),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [mill, schedules, postLaminarAuto, deliveryCondition]
  );

  // Sync defaults when mill changes
  useEffect(() => {
    if (!schema) return;
    const pref = schema.surface_preferred || [];
    const keys = schema.surface_keys || [];
    setXKey(pref[0] || keys[0] || (mill === "Plate" ? "FM_Finish_Temp" : "Temp_FT_Avg_C"));
    setYKey(pref[1] || keys[1] || (mill === "Plate" ? "Plate_T_mm" : "Coil_T_mm"));
    setTarget(schema.target_labels?.TS_BN ? "TS_BN" : Object.keys(schema.target_labels || {})[0] || "TS_BN");
    setSliceTargets(
      ["YS_BN", "TS_BN"].filter((k) => Boolean(schema.target_labels?.[k]))
    );
  }, [mill, schema]);

  const specMeta = useMemo(() => {
    const map: Record<string, { label: string; unit: string; min: number; max: number }> = {};
    for (const sp of schema?.specs || []) {
      map[sp.key] = sp;
    }
    return map;
  }, [schema?.specs]);

  const xs = useMemo(() => {
    const sp = specMeta[xKey];
    if (!sp) return linspace(700, 950, gridN);
    if (xKey === "ACC_Laminar_Header") {
      const lo = Math.max(0, Math.round(sp.min));
      const hi = Math.round(sp.max);
      return Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
    }
    return linspace(sp.min, sp.max, mode === "1d" ? 35 : gridN);
  }, [specMeta, xKey, gridN, mode]);

  const ys = useMemo(() => {
    const sp = specMeta[yKey];
    if (!sp) return linspace(6, 60, gridN);
    if (yKey === "ACC_Laminar_Header") {
      const lo = Math.max(0, Math.round(sp.min));
      const hi = Math.round(sp.max);
      return Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
    }
    return linspace(sp.min, sp.max, gridN);
  }, [specMeta, yKey, gridN]);

  const activeDevs = useMemo(() => {
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(deviations)) {
      if (Number(v) > 0) out[k] = Number(v);
    }
    return Object.keys(out).length ? out : null;
  }, [deviations]);

  const sliceQuery = useQuery<any>({
    queryKey: ["surface-slice", mill, engine, xKey, xs, sliceTargets, couplePost, includeTrends, activeDevs, nDraws, effectiveRaw],
    enabled: mode === "1d" && Boolean(xKey) && sliceTargets.length > 0,
    queryFn: () =>
      apiPost("/surface/slice", {
        mill,
        raw: effectiveRaw,
        x_key: xKey,
        xs,
        y_keys: sliceTargets,
        engine,
        couple_post: couplePost,
        deviations: activeDevs,
        n_draws: nDraws,
        include_trends: includeTrends,
      }),
  });

  const gridQuery = useQuery<any>({
    queryKey: ["surface-grid", mill, engine, xKey, yKey, xs, ys, target, couplePost, activeDevs, nDraws, specLabel, deliveryCondition, effectiveRaw],
    enabled: mode !== "1d" && Boolean(xKey && yKey && target && xKey !== yKey),
    queryFn: () =>
      apiPost("/surface/grid", {
        mill,
        raw: effectiveRaw,
        x_key: xKey,
        y_key: yKey,
        xs,
        ys,
        target,
        engine,
        couple_post: couplePost,
        deviations: activeDevs,
        n_draws: Math.min(24, nDraws),
        spec_label: specLabel === "None" ? null : specLabel,
        rolling_type: deliveryCondition === "N" ? "N" : "AR",
      }),
  });

  const applyPreset = (p: "none" | "tight" | "standard" | "wide") => {
    setDevPreset(p);
    setDeviations({ ...(DEV_PRESETS[p] || {}) });
  };

  const toggleSliceTarget = (k: string) => {
    setSliceTargets((prev) =>
      prev.includes(k) ? (prev.length > 1 ? prev.filter((x) => x !== k) : prev) : [...prev, k]
    );
  };

  const isFetching = mode === "1d" ? sliceQuery.isFetching : gridQuery.isFetching;
  const activeError = mode === "1d" ? sliceQuery.error : gridQuery.error;
  const activeLoading = mode === "1d" ? sliceQuery.isLoading : gridQuery.isLoading;
  const surfaceKeys = schema?.surface_keys || [];
  const allTargets = Object.entries(schema?.target_labels || {});

  // Build Plotly traces for 2D / 3D / 1D
  const chartData = useMemo(() => {
    if (mode === "1d" && sliceQuery.data?.series) {
      const s = sliceQuery.data;
      const traces: any[] = [];
      let ci = 0;
      for (const [k, obj] of Object.entries<any>(s.series)) {
        const col = GRP_PLOTLY_COLORWAY[ci % GRP_PLOTLY_COLORWAY.length];
        ci++;
        const name = `${obj.label} (${obj.unit})`;
        if (s.use_deviations && obj.p05 && obj.p95) {
          traces.push({
            type: "scatter",
            x: [...s.xs, ...[...s.xs].reverse()],
            y: [...obj.p95, ...[...obj.p05].reverse()],
            fill: "toself",
            fillcolor: `${col}22`,
            line: { color: "transparent" },
            name: `${name} P05–P95 (±dev)`,
            showlegend: true,
            hoverinfo: "skip",
          });
        } else if (obj.conformal_half_width) {
          const hw = Number(obj.conformal_half_width);
          traces.push({
            type: "scatter",
            x: [...s.xs, ...[...s.xs].reverse()],
            y: [
              ...obj.nominal.map((v: number) => v + hw),
              ...[...obj.nominal].reverse().map((v: number) => v - hw),
            ],
            fill: "toself",
            fillcolor: `${col}18`,
            line: { color: "transparent" },
            name: `${name} ±95% CQR`,
            showlegend: false,
            hoverinfo: "skip",
          });
        }
        traces.push({
          type: "scatter",
          mode: "lines",
          x: s.xs,
          y: obj.nominal,
          name,
          line: { color: col, width: 2.5 },
        });
        if (obj.operating_pred != null) {
          traces.push({
            type: "scatter",
            mode: "markers",
            x: [s.operating_x],
            y: [obj.operating_pred],
            name: `${k} Operating`,
            marker: { color: "#D97706", size: 10, symbol: "diamond", line: { color: "#0F172A", width: 1.5 } },
            showlegend: false,
          });
        }
        if (includeTrends && obj.observed_bins?.length) {
          traces.push({
            type: "scatter",
            mode: "markers",
            x: obj.observed_bins.map((b: any) => b.x),
            y: obj.observed_bins.map((b: any) => b.mean),
            error_y: { type: "data", array: obj.observed_bins.map((b: any) => b.se), visible: true },
            name: `${k} Hist. Mean±SE`,
            marker: { color: col, size: 6, symbol: "circle-open" },
          });
        }
      }
      return traces;
    }

    const g = gridQuery.data;
    if (!g || !g.nominal) return [];

    if (mode === "3d") {
      const traces: any[] = [
        {
          type: "surface",
          x: g.xs,
          y: g.ys,
          z: g.nominal,
          colorscale: GRP_SEQUENTIAL_COLORSCALE,
          colorbar: { title: `${g.label} (${g.unit})` },
          name: g.label,
        },
      ];
      if (g.operating_z != null) {
        traces.push({
          type: "scatter3d",
          mode: "markers",
          x: [g.operating_x],
          y: [g.operating_y],
          z: [g.operating_z],
          name: "Operating Point",
          marker: { size: 7, color: "#D97706", line: { color: "#0F172A", width: 1.5 } },
        });
      }
      return traces;
    }

    // 2D Contour
    const traces: any[] = [
      {
        type: "contour",
        x: g.xs,
        y: g.ys,
        z: g.nominal,
        colorscale: GRP_SEQUENTIAL_COLORSCALE,
        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#0F172A" } },
        colorbar: { title: `${g.label} (${g.unit})` },
        name: g.label,
      },
    ];
    if (g.iso_line != null) {
      traces.push({
        type: "contour",
        x: g.xs,
        y: g.ys,
        z: g.nominal,
        contours: {
          coloring: "none",
          start: g.iso_line,
          end: g.iso_line,
          size: 1,
          showlabels: true,
        },
        line: { color: "#C81E1A", width: 3, dash: "dash" },
        showscale: false,
        name: `Spec Floor (${formatNum(g.iso_line, 1)})`,
      });
    }
    if (g.ood_mask) {
      const oodX: number[] = [];
      const oodY: number[] = [];
      g.ood_mask.forEach((row: boolean[], yi: number) => {
        row.forEach((flag: boolean, xi: number) => {
          if (flag) {
            oodX.push(g.xs[xi]);
            oodY.push(g.ys[yi]);
          }
        });
      });
      if (oodX.length > 0) {
        traces.push({
          type: "scatter",
          mode: "markers",
          x: oodX,
          y: oodY,
          name: "Extrapolation (Outside P01–P99)",
          marker: { symbol: "x", size: 6, color: "rgba(15, 23, 42, 0.55)" },
        });
      }
    }
    traces.push({
      type: "scatter",
      mode: "markers",
      x: [g.operating_x],
      y: [g.operating_y],
      name: `Operating (${formatNum(g.operating_z, 1)} ${g.unit})`,
      marker: { size: 12, color: "#D97706", symbol: "diamond", line: { color: "#0F172A", width: 2 } },
    });
    return traces;
  }, [mode, sliceQuery.data, gridQuery.data, includeTrends]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            Response Surface &amp; Parametric Sweep
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Explore 1D multi-property slices, 2D contour maps with spec floors &amp; OOD masks, and 3D surfaces.
          </p>
        </div>
        {isFetching && (
          <span className="inline-flex items-center gap-1.5 text-xs font-mono text-[#64748B]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C81E1A]" />
            Computing surface...
          </span>
        )}
      </div>

      <Card className="p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex rounded-md border border-[#CBD5E1] bg-[#F7F8FA] p-0.5">
            {[
              { id: "2d", label: "2D Contour" },
              { id: "3d", label: "3D Surface" },
              { id: "1d", label: "1D Multi-Target Slice" },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setMode(m.id as SurfaceMode)}
                className={cn(
                  "px-3 py-1.5 text-xs font-semibold rounded transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                  mode === m.id ? "bg-[#C81E1A] text-white" : "text-[#475569] hover:text-[#0F172A]"
                )}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            {mill === "Plate" && (
              <label className="inline-flex items-center gap-1.5 text-[#334155] cursor-pointer">
                <input
                  type="checkbox"
                  checked={couplePost}
                  onChange={(e) => setCouplePost(e.target.checked)}
                  className="accent-[#C81E1A]"
                />
                <span>Couple post-laminar temp</span>
              </label>
            )}
            {mode === "1d" && (
              <label className="inline-flex items-center gap-1.5 text-[#334155] cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeTrends}
                  onChange={(e) => setIncludeTrends(e.target.checked)}
                  className="accent-[#C81E1A]"
                />
                <span>Overlay historical bins</span>
              </label>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <Field label="X Axis Variable">
            <select value={xKey} onChange={(e) => setXKey(e.target.value)} className={selectCls}>
              {surfaceKeys.map((k) => (
                <option key={k} value={k}>
                  {specMeta[k]?.label || k} ({k})
                </option>
              ))}
            </select>
          </Field>

          {mode !== "1d" && (
            <Field label="Y Axis Variable">
              <select value={yKey} onChange={(e) => setYKey(e.target.value)} className={selectCls}>
                {surfaceKeys.map((k) => (
                  <option key={k} value={k}>
                    {specMeta[k]?.label || k} ({k})
                  </option>
                ))}
              </select>
            </Field>
          )}

          {mode !== "1d" && (
            <Field label="Target Property">
              <select value={target} onChange={(e) => setTarget(e.target.value)} className={selectCls}>
                {allTargets.map(([k, m]) => (
                  <option key={k} value={k}>
                    {m.label} ({m.unit})
                  </option>
                ))}
              </select>
            </Field>
          )}

          {mode === "2d" && (
            <Field label="Spec Floor Overlay">
              <select value={specLabel} onChange={(e) => setSpecLabel(e.target.value)} className={selectCls}>
                <option value="None">None</option>
                {(specsData?.options || []).slice(0, 120).map((o) => (
                  <option key={o.label} value={o.label}>
                    {o.label}
                  </option>
                ))}
              </select>
            </Field>
          )}

          <Field label="Grid Density">
            <select
              value={gridN}
              onChange={(e) => setGridN(Number(e.target.value))}
              className={selectCls}
            >
              <option value={19}>Fast (19 × 19)</option>
              <option value={25}>Standard (25 × 25)</option>
              <option value={35}>Fine (35 × 35)</option>
            </select>
          </Field>
        </div>

        {mode === "1d" && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#64748B] mr-1">
              Slice Properties:
            </span>
            {allTargets.map(([k, m]) => {
              const active = sliceTargets.includes(k);
              return (
                <button
                  key={k}
                  type="button"
                  onClick={() => toggleSliceTarget(k)}
                  className={cn(
                    "px-2 py-1 rounded text-xs font-medium border cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                    active
                      ? "bg-[#C81E1A] text-white border-[#C81E1A]"
                      : "bg-white text-[#475569] border-[#CBD5E1]"
                  )}
                >
                  {m.label}
                </button>
              );
            })}
          </div>
        )}

        <Accordion
          title={
            <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide">
              <Layers className="w-3.5 h-3.5 text-[#C81E1A]" />
              ± Input Deviations (Monte Carlo Mill Aiming Spread)
            </span>
          }
          badge={
            activeDevs ? (
              <StatusPill tone="info" label={`ACTIVE (${Object.keys(activeDevs).length})`} />
            ) : undefined
          }
        >
          <div className="space-y-3 pt-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1.5">
                {(
                  [
                    ["none", "Nominal (None)"],
                    ["tight", "Tight Aim"],
                    ["standard", "Standard Plant"],
                    ["wide", "Wide Variation"],
                  ] as const
                ).map(([id, lbl]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => applyPreset(id)}
                    className={cn(
                      "px-2.5 py-1 rounded text-xs font-medium border cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                      devPreset === id
                        ? "bg-[#C81E1A] text-white border-[#C81E1A]"
                        : "bg-white text-[#475569] border-[#CBD5E1]"
                    )}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2 text-xs">
                <label htmlFor="surface-mc-draws" className="text-[#475569]">
                  MC Draws:
                </label>
                <input
                  id="surface-mc-draws"
                  type="number"
                  min={8}
                  max={36}
                  step={4}
                  value={nDraws}
                  onChange={(e) => setNDraws(Number(e.target.value) || 16)}
                  className={cn(inputCls, "w-20 min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                />
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2">
              {(mill === "Plate"
                ? ["FM_Temp_Before_Rolling", "FM_Finish_Temp", "ACC_Laminar_Header", "Plate_T_mm", "Chem_C", "Chem_Mn"]
                : ["Temp_Transfer_Bar_C", "Temp_FT_Avg_C", "Temp_CT_Top_C", "Coil_T_mm", "Chem_C", "Chem_Mn"]
              ).map((k) => (
                <Field key={k} label={`± ${specMeta[k]?.label || k}`}>
                  <input
                    type="number"
                    step={k.startsWith("Chem_") ? 0.005 : 1}
                    min={0}
                    value={deviations[k] ?? 0}
                    onChange={(e) =>
                      setDeviations((prev) => ({
                        ...prev,
                        [k]: Math.max(0, Number(e.target.value) || 0),
                      }))
                    }
                    className={cn(inputCls, "min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                  />
                </Field>
              ))}
            </div>
          </div>
        </Accordion>
      </Card>

      {mode !== "1d" && xKey === yKey && (
        <Callout tone="warn">Choose distinct X and Y variables to draw a 2D/3D surface.</Callout>
      )}

      {sliceQuery.data?.monotone_guardrail_applied && mode === "1d" && (
        <div className="flex items-center gap-2">
          <StatusPill tone="info" label="MONOTONE GUARDRAIL" />
          <span className="text-xs text-[#475569]">
            ACC laminar header sweep constrained monotonically via isotonic guardrail.
          </span>
        </div>
      )}

      <SectionLabel>
        {mode === "1d"
          ? `1D Parametric Slice vs ${specMeta[xKey]?.label || xKey}`
          : `${schema?.target_labels?.[target]?.label || target} (${mode.toUpperCase()})`}
      </SectionLabel>

      {activeError && (
        <Callout tone="fail" title="Response Surface Error">
          {(activeError as Error)?.message}
        </Callout>
      )}

      {activeLoading && chartData.length === 0 ? (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Computing {mode.toUpperCase()} response surface...
        </Card>
      ) : (
        <PlotlyChart
          height={480}
          data={chartData}
          layout={
            mode === "3d"
              ? {
                  scene: {
                    xaxis: { title: `${specMeta[xKey]?.label || xKey}` },
                    yaxis: { title: `${specMeta[yKey]?.label || yKey}` },
                    zaxis: { title: `${gridQuery.data?.label || target}` },
                  },
                  margin: { l: 10, r: 10, t: 30, b: 10 },
                }
              : {
                  xaxis: { title: `${specMeta[xKey]?.label || xKey} (${specMeta[xKey]?.unit || ""})` },
                  yaxis: {
                    title:
                      mode === "1d"
                        ? "Predicted Property"
                        : `${specMeta[yKey]?.label || yKey} (${specMeta[yKey]?.unit || ""})`,
                  },
                }
          }
        />
      )}
    </div>
  );
}

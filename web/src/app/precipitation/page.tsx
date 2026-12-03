"use client";

import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Atom, Loader2 } from "lucide-react";
import { apiPost } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { PlotlyChart, GRP_PLOTLY_COLORWAY, GRP_SEQUENTIAL_COLORSCALE } from "@/components/charts/PlotlyChart";
import { Callout, Card, Field, MetricTile, SectionLabel, StatusPill, inputCls, selectCls } from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

export default function PrecipitationPage() {
  const mill = useScheduleStore((s) => s.mill);
  const schedules = useScheduleStore((s) => s.schedules);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);

  const [ternaryMetal, setTernaryMetal] = useState<"Nb" | "Ti" | "V">("Nb");
  const [zenerRadiusNm, setZenerRadiusNm] = useState(20);
  const [drivingPressureMpa, setDrivingPressureMpa] = useState(1.0);
  const [holdTimeS, setHoldTimeS] = useState(600);

  const effectiveRaw = useMemo(
    () => getEffectiveRaw(mill),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [mill, schedules, postLaminarAuto, deliveryCondition]
  );

  const { data, isFetching, isLoading, error } = useQuery<any>({
    queryKey: ["precipitation", mill, effectiveRaw, ternaryMetal, zenerRadiusNm, drivingPressureMpa, holdTimeS],
    queryFn: () =>
      apiPost("/physics/precipitation", {
        mill,
        raw: effectiveRaw,
        ternary_metal: ternaryMetal,
        zener_radius_nm: zenerRadiusNm,
        driving_pressure_mpa: drivingPressureMpa,
        hold_time_s: holdTimeS,
      }),
  });

  const pzRatio = data?.zener ? data.zener.pz_mpa / Math.max(data.zener.driving_pressure_mpa, 1e-6) : 0;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            Microalloy Solubility &amp; Zener Pinning Physics
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Irvine/Turkdogan/Narita solubility products, equilibrium pancaking, ternary diagrams, Zener pinning vs driving pressure, and JMAK kinetics.
          </p>
        </div>
        {isFetching && (
          <span className="inline-flex items-center gap-1.5 text-xs font-mono text-[#64748B]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C81E1A]" />
            Computing thermodynamics...
          </span>
        )}
      </div>

      <Card className="p-4">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <Field label="Ternary Metal">
            <select value={ternaryMetal} onChange={(e) => setTernaryMetal(e.target.value as any)} className={selectCls}>
              <option value="Nb">Nb(C,N)</option>
              <option value="Ti">Ti(C,N)</option>
              <option value="V">V(C,N)</option>
            </select>
          </Field>
          <Field label="Precipitate Radius r (nm)">
            <input type="number" min={2} max={150} step={2} value={zenerRadiusNm} onChange={(e) => setZenerRadiusNm(Number(e.target.value) || 20)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Recryst. Driving P_d (MPa)">
            <input type="number" min={0.1} max={10} step={0.1} value={drivingPressureMpa} onChange={(e) => setDrivingPressureMpa(Number(e.target.value) || 1.0)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Isothermal Hold Time (s)">
            <input type="number" min={0} max={7200} step={60} value={holdTimeS} onChange={(e) => setHoldTimeS(Number(e.target.value) || 600)} className={cn(inputCls, "font-mono")} />
          </Field>
        </div>
      </Card>

      {error && (
        <Callout tone="fail" title="Thermodynamic Calculation Failed">
          {(error as Error)?.message}
        </Callout>
      )}

      {isLoading && !data && (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Computing solubility &amp; JMAK kinetics...
        </Card>
      )}

      {data && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {["NbC", "TiN", "VN", "AlN"].map((sys) => {
              const s = data.solution_temps?.[sys];
              return (
                <MetricTile
                  key={sys}
                  label={`${sys} Solution Temp`}
                  value={s?.t_sol_c != null ? `${formatNum(s.t_sol_c, 0)} °C` : "Traces = 0"}
                  badge={
                    s?.t_sol_c != null ? (
                      <StatusPill
                        tone={s.dissolved_at_frt ? "pass" : "warn"}
                        label={s.dissolved_at_frt ? "DISSOLVED @ FRT" : "UNDISSOLVED @ FRT"}
                      />
                    ) : undefined
                  }
                  sub={s?.source}
                />
              );
            })}
          </div>

          <Card className="p-3.5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs">
              <Atom className="w-4 h-4 text-[#C81E1A]" />
              <span>
                Zener Pinning Pressure <strong>P_z = {formatNum(data.zener.pz_mpa, 3)} MPa</strong> at r = {data.zener.radius_nm} nm (f_v = {(data.zener.total_volume_fraction * 1e4).toFixed(2)} × 10⁻⁴)
              </span>
            </div>
            <StatusPill
              tone={pzRatio >= 1 ? "pass" : "info"}
              label={pzRatio >= 1 ? `PINNING DOMINATES (${formatNum(pzRatio, 2)}× P_d)` : `GRAIN BOUNDARIES MOBILE (${formatNum(pzRatio, 2)}× P_d)`}
            />
          </Card>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <PlotlyChart
              height={370}
              data={Object.entries<any>(data.solubility_curves || {}).map(([lbl, c], idx) => ({
                type: "scatter",
                mode: "lines",
                x: c.x,
                y: c.y,
                name: lbl,
                line: { color: GRP_PLOTLY_COLORWAY[idx % GRP_PLOTLY_COLORWAY.length], width: 2 },
              }))}
              layout={{
                title: { text: "Solubility Product Lines (log10[M][X] vs 1000/T)", font: { size: 13 } },
                xaxis: { title: "1000 / T (K⁻¹)" },
                yaxis: { title: "log10([M][X])" },
              }}
            />

            <PlotlyChart
              height={370}
              data={Object.entries<any>(data.undissolved_curves || {}).map(([metal, c], idx) => ({
                type: "scatter",
                mode: "lines",
                x: c.t_c,
                y: c.fraction.map((v: number) => v * 100),
                name: `${metal}(C,N)`,
                line: { color: GRP_PLOTLY_COLORWAY[idx % GRP_PLOTLY_COLORWAY.length], width: 2.2 },
              }))}
              layout={{
                title: { text: "Equilibrium Undissolved Fraction vs Temperature", font: { size: 13 } },
                xaxis: { title: "Temperature (°C)" },
                yaxis: { title: "Undissolved Fraction (%)", range: [0, 105] },
              }}
            />

            <PlotlyChart
              height={380}
              data={[
                {
                  type: "scatterternary",
                  mode: "markers",
                  a: data.ternary.a,
                  b: data.ternary.b,
                  c: data.ternary.c,
                  marker: {
                    size: 7,
                    color: data.ternary.undissolved.map((v: number) => v * 100),
                    colorscale: GRP_SEQUENTIAL_COLORSCALE,
                    line: { color: "#475569", width: 0.4 },
                    showscale: true,
                    colorbar: { title: "% Undissolved" },
                  },
                  name: `${data.ternary.metal}-C-N`,
                },
              ]}
              layout={{
                title: { text: `Ternary ${data.ternary.metal}–C–N @ ${formatNum(data.ternary.temp_c, 0)} °C`, font: { size: 13 } },
                ternary: {
                  aaxis: { title: `${data.ternary.metal}` },
                  baxis: { title: "C" },
                  caxis: { title: "N" },
                },
              }}
            />

            <PlotlyChart
              height={380}
              data={[
                {
                  type: "scatter",
                  mode: "lines",
                  x: data.zener.radii,
                  y: data.zener.pz_curve,
                  name: "Zener Pressure P_z(r)",
                  line: { color: "#1D4ED8", width: 2.5 },
                },
                {
                  type: "scatter",
                  mode: "lines",
                  x: [data.zener.radii[0], data.zener.radii[data.zener.radii.length - 1]],
                  y: [data.zener.driving_pressure_mpa, data.zener.driving_pressure_mpa],
                  name: `Driving Pressure P_d = ${data.zener.driving_pressure_mpa} MPa`,
                  line: { color: "#C81E1A", width: 2, dash: "dash" },
                },
              ]}
              layout={{
                title: { text: "Zener Pinning Map (Log Scale)", font: { size: 13 } },
                xaxis: { title: "Precipitate Radius r (nm)" },
                yaxis: { title: "Pressure (MPa)", type: "log" },
              }}
            />
          </div>

          {/* 5th chart: JMAK Rolling Stage Path */}
          <SectionLabel>Multi-Stage Rolling Precipitation Path (JMAK)</SectionLabel>
          <PlotlyChart
            height={340}
            data={Object.entries<any>(data.paths || {}).map(([metal, pts], idx) => ({
              type: "scatter",
              mode: "lines+markers",
              x: pts.map((_p: any, i: number) => data.stages?.[i]?.label || `Stage ${i + 1}`),
              y: pts.map((p: any) => (p.fraction ?? p.precipitated ?? p.actual ?? 0) * 100),
              name: `${metal}(C,N)`,
              line: { color: GRP_PLOTLY_COLORWAY[idx % GRP_PLOTLY_COLORWAY.length], width: 2.2 },
            }))}
            layout={{
              title: { text: "Cumulative JMAK Precipitation Across Process Stages", font: { size: 13 } },
              yaxis: { title: "Precipitated Fraction (%)" },
            }}
          />
        </>
      )}
    </div>
  );
}

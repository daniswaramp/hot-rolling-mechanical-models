"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Download, GitCommitHorizontal, Loader2 } from "lucide-react";
import { apiPost } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import {
  Button,
  Callout,
  Card,
  Field,
  MetricTile,
  SectionLabel,
  StatusPill,
  inputCls,
  selectCls,
} from "@/components/ui";
import { cn, downloadTextFile, formatNum, rowsToCsv } from "@/lib/utils";

const REGIME_TONE = {
  DRX: "info",
  SRX: "pass",
  PRX: "warn",
  NRX: "fail",
} as const;

export default function PassSchedulePage() {
  const mill = useScheduleStore((s) => s.mill);
  const schedules = useScheduleStore((s) => s.schedules);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);

  const effectiveRaw = useMemo(
    () => getEffectiveRaw(mill),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [mill, schedules, postLaminarAuto, deliveryCondition]
  );

  const defaultGauge = Number(
    effectiveRaw[mill === "Plate" ? "Plate_T_mm" : "Coil_T_mm"] ?? (mill === "Plate" ? 16 : 6)
  );
  const defaultTb = Number(
    effectiveRaw.TB_Thickness_mm ??
      effectiveRaw.TB_Thick_mm ??
      (Number(effectiveRaw.TB_Ratio || 2.5) * defaultGauge)
  );

  const [tbMm, setTbMm] = useState(Number(Math.max(15, defaultTb).toFixed(1)));
  const [gaugeMm, setGaugeMm] = useState(defaultGauge);
  const [nPasses, setNPasses] = useState(mill === "Plate" ? 6 : 7);
  const [mode, setMode] = useState<"Equal drafting (mm)" | "Custom per-pass">(
    "Equal drafting (mm)"
  );
  const [customDrafts, setCustomDrafts] = useState<number[]>(Array(13).fill(3.0));
  const [t1C, setT1C] = useState(mill === "Plate" ? 985 : 940);
  const [dtC, setDtC] = useState(22);
  const [tIntS, setTIntS] = useState(8);
  const [passDurationS, setPassDurationS] = useState(0.5);
  const [rollRadiusMm, setRollRadiusMm] = useState(480);
  const [d0Um, setD0Um] = useState(110);

  useEffect(() => {
    setGaugeMm(defaultGauge);
    setTbMm(Number(Math.max(defaultGauge + 4, defaultTb).toFixed(1)));
  }, [mill, defaultGauge, defaultTb]);

  const equalDraft = useMemo(
    () => Number(Math.max((tbMm - gaugeMm) / Math.max(nPasses, 2), 0.1).toFixed(3)),
    [tbMm, gaugeMm, nPasses]
  );

  const { data, isFetching, isLoading, error } = useQuery<any>({
    queryKey: [
      "pass-schedule",
      mill,
      effectiveRaw,
      tbMm,
      gaugeMm,
      nPasses,
      mode,
      equalDraft,
      customDrafts.slice(0, Math.max(1, nPasses - 1)),
      t1C,
      dtC,
      tIntS,
      passDurationS,
      rollRadiusMm,
      d0Um,
    ],
    queryFn: () =>
      apiPost("/physics/pass-schedule", {
        mill,
        raw: effectiveRaw,
        tb_mm: tbMm,
        n_passes: nPasses,
        mode,
        equal_draft: equalDraft,
        custom_drafts:
          mode === "Custom per-pass" ? customDrafts.slice(0, Math.max(1, nPasses - 1)) : null,
        gauge_mm: gaugeMm,
        t1_c: t1C,
        dt_c: dtC,
        t_int_s: tIntS,
        pass_duration_s: passDurationS,
        roll_radius_mm: rollRadiusMm,
        d0_um: d0Um,
      }),
  });

  const passes: any[] = data?.passes || [];
  const summary = data?.summary;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            Multi-Pass Sellars Recrystallization &amp; Strain Penetration
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Pass-by-pass austenite conditioning (DRX/SRX/PRX/NRX), grain refinement, through-thickness penetration P, and ferrite YS_micro.
          </p>
        </div>
        {isFetching && (
          <span className="inline-flex items-center gap-1.5 text-xs font-mono text-[#64748B]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C81E1A]" />
            Solving passes...
          </span>
        )}
      </div>

      <Card className="p-4 space-y-4">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <Field label="Transfer Bar (mm)">
            <input type="number" step={0.5} min={5} max={200} value={tbMm} onChange={(e) => setTbMm(Number(e.target.value) || 40)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Final Gauge (mm)">
            <input type="number" step={0.5} min={4} max={150} value={gaugeMm} onChange={(e) => setGaugeMm(Number(e.target.value) || 16)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Pass Count (2–14)">
            <input type="number" min={2} max={14} value={nPasses} onChange={(e) => setNPasses(Math.min(14, Math.max(2, Number(e.target.value) || 6)))} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Drafting Mode">
            <select value={mode} onChange={(e) => setMode(e.target.value as any)} className={selectCls}>
              <option value="Equal drafting (mm)">Equal drafting</option>
              <option value="Custom per-pass">Custom per-pass</option>
            </select>
          </Field>
          <Field label="Pass 1 Temp (°C)">
            <input type="number" step={5} value={t1C} onChange={(e) => setT1C(Number(e.target.value) || 985)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="ΔT per Pass (°C)">
            <input type="number" step={2} value={dtC} onChange={(e) => setDtC(Number(e.target.value) || 20)} className={cn(inputCls, "font-mono")} />
          </Field>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <Field label="Interpass Time (s)">
            <input type="number" step={0.5} min={0.5} value={tIntS} onChange={(e) => setTIntS(Number(e.target.value) || 8)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Pass Bite Time (s)">
            <input type="number" step={0.1} min={0.05} value={passDurationS} onChange={(e) => setPassDurationS(Number(e.target.value) || 0.5)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Roll Radius (mm)">
            <input type="number" step={10} min={150} value={rollRadiusMm} onChange={(e) => setRollRadiusMm(Number(e.target.value) || 480)} className={cn(inputCls, "font-mono")} />
          </Field>
          <Field label="Initial Grain d0 (µm)">
            <input type="number" step={5} min={10} value={d0Um} onChange={(e) => setD0Um(Number(e.target.value) || 110)} className={cn(inputCls, "font-mono")} />
          </Field>
        </div>

        {mode === "Custom per-pass" && (
          <div className="pt-2 border-t border-[#E2E6EC]">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B] mb-2">
              Custom Drafts for Passes 1..{nPasses - 1} (mm — Pass {nPasses} absorbs remainder to {gaugeMm} mm)
            </div>
            <div className="grid grid-cols-3 sm:grid-cols-5 lg:grid-cols-7 gap-2">
              {Array.from({ length: Math.max(1, nPasses - 1) }, (_, idx) => (
                <Field key={idx} label={`Pass ${idx + 1}`}>
                  <input
                    type="number"
                    step={0.5}
                    min={0.2}
                    value={customDrafts[idx] ?? 3.0}
                    onChange={(e) => {
                      const val = Number(e.target.value) || 0.5;
                      setCustomDrafts((prev) => {
                        const next = [...prev];
                        next[idx] = val;
                        return next;
                      });
                    }}
                    className={cn(inputCls, "min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                  />
                </Field>
              ))}
            </div>
          </div>
        )}
      </Card>

      {error && <Callout tone="fail" title="Pass Schedule Error">{(error as Error)?.message}</Callout>}
      {isLoading && !data && (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Solving multi-pass Sellars recrystallization...
        </Card>
      )}
      {data?.error && <Callout tone="fail">{data.error}</Callout>}

      {summary && !data?.error && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-7 gap-3">
            <MetricTile label="Final Gauge" value={`${formatNum(summary.final_gauge, 2)} mm`} sub={`${formatNum(summary.total_reduction_pct, 1)}% red.`} />
            <MetricTile label="NRX Passes" value={`${summary.n_nrx} / ${summary.n_passes}`} sub="Pancaking regime" />
            <MetricTile label="Full Penetration" value={`${summary.n_full_pen} passes`} sub={summary.first_unpenetrated ? `First <0.5 @ P${summary.first_unpenetrated}` : "All P≥0.5"} />
            <MetricTile label="Nb T_sol" value={summary.t_sol_c != null ? `${formatNum(summary.t_sol_c, 0)} °C` : "0% Nb"} />
            <MetricTile label="Final d_γ" value={`${formatNum(summary.final_d_gamma_um, 1)} µm`} sub={`ε_ret ${formatNum(summary.retained_strain, 2)}`} />
            <MetricTile label="Ferrite d_α" value={`${formatNum(summary.d_alpha_um, 1)} µm`} sub="Sellars estimate" />
            <MetricTile label="YS Micro" value={`${formatNum(summary.ys_micro_mpa, 0)} MPa`} sub="Hall-Petch + σ_ss" />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <PlotlyChart
              height={340}
              data={[
                {
                  type: "scatter",
                  mode: "lines+markers",
                  x: passes.map((r) => `P${r.pass}`),
                  y: passes.map((r) => r.d0_out),
                  name: "Austenite d_γ (µm)",
                  line: { color: "#1D4ED8", width: 2.2 },
                },
              ]}
              layout={{
                title: { text: "Austenite Grain Size Evolution", font: { size: 13 } },
                yaxis: { title: "Grain Size d_γ (µm)" },
              }}
            />
            <PlotlyChart
              height={340}
              data={[
                {
                  type: "bar",
                  x: passes.map((r) => `P${r.pass}`),
                  y: passes.map((r) => r.eps),
                  name: "Pass True Strain ε",
                  marker: { color: "#0F766E" },
                },
                {
                  type: "scatter",
                  mode: "lines+markers",
                  x: passes.map((r) => `P${r.pass}`),
                  y: passes.map((r) => r.retained_strain),
                  name: "Cumulative Retained ε",
                  line: { color: "#C81E1A", width: 2 },
                },
              ]}
              layout={{
                title: { text: "Pass Strain & Retained Strain", font: { size: 13 } },
                yaxis: { title: "True Strain" },
              }}
            />
            <PlotlyChart
              height={340}
              data={[
                {
                  type: "scatter",
                  mode: "lines+markers",
                  x: passes.map((r) => `P${r.pass}`),
                  y: passes.map((r) => r.t_c),
                  name: "Pass Temp (°C)",
                  line: { color: "#6D28D9", width: 2.2 },
                },
                ...(summary.t_sol_c != null
                  ? [
                      {
                        type: "scatter",
                        mode: "lines",
                        x: [passes[0] ? `P${passes[0].pass}` : "P1", passes[passes.length - 1] ? `P${passes[passes.length - 1].pass}` : "P6"],
                        y: [summary.t_sol_c, summary.t_sol_c],
                        name: `Nb T_sol (${formatNum(summary.t_sol_c, 0)} °C)`,
                        line: { color: "#C81E1A", dash: "dash", width: 2 },
                      },
                    ]
                  : []),
              ]}
              layout={{
                title: { text: "Temperature vs Nb Dissolution", font: { size: 13 } },
                yaxis: { title: "Temperature (°C)" },
              }}
            />
          </div>

          <div className="flex items-center justify-between gap-3">
            <SectionLabel className="mb-0">
              <GitCommitHorizontal className="w-3.5 h-3.5" />
              Pass-by-Pass Softening &amp; Penetration Ledger
            </SectionLabel>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => downloadTextFile(rowsToCsv(passes), `pass_schedule_${mill}.csv`)}
            >
              <Download className="w-3.5 h-3.5" />
              Export Pass Table (CSV)
            </Button>
          </div>

          <Card className="overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                <thead>
                  <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                    <th className="py-2 px-3">Pass</th>
                    <th className="py-2 px-2 text-right">h_in → h_out</th>
                    <th className="py-2 px-2 text-right">Draft</th>
                    <th className="py-2 px-2 text-right">ε</th>
                    <th className="py-2 px-2 text-right">T (°C)</th>
                    <th className="py-2 px-2 text-right">X_drx</th>
                    <th className="py-2 px-2 text-right">X_srx</th>
                    <th className="py-2 px-2">Regime</th>
                    <th className="py-2 px-2 text-right">d_γ out</th>
                    <th className="py-2 px-2 text-right">ε_ret</th>
                    <th className="py-2 px-3 text-right">Penetration P</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E6EC]">
                  {passes.map((r) => (
                    <tr key={r.pass} className="hover:bg-[#F7F8FA]">
                      <td className="py-2 px-3 font-semibold">{r.pass}</td>
                      <td className="py-2 px-2 text-right">
                        {formatNum(r.h_in, 1)} → {formatNum(r.h_out, 1)}
                      </td>
                      <td className="py-2 px-2 text-right">{formatNum(r.draft, 2)}</td>
                      <td className="py-2 px-2 text-right">{formatNum(r.eps, 3)}</td>
                      <td className="py-2 px-2 text-right">{formatNum(r.t_c, 0)}</td>
                      <td className="py-2 px-2 text-right">{formatNum(r.x_drx, 3)}</td>
                      <td className="py-2 px-2 text-right">{formatNum(r.x_srx, 3)}</td>
                      <td className="py-2 px-2">
                        <StatusPill
                          tone={REGIME_TONE[r.regime as keyof typeof REGIME_TONE] || "neutral"}
                          label={r.regime}
                        />
                      </td>
                      <td className="py-2 px-2 text-right">{formatNum(r.d0_out, 1)} µm</td>
                      <td className="py-2 px-2 text-right">{formatNum(r.retained_strain, 3)}</td>
                      <td className="py-2 px-3 text-right">{formatNum(r.P, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}

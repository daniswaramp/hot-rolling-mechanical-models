"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Sliders, Download, Check, AlertTriangle, Compass } from "lucide-react";
import { apiGet } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { useGradeTemplates, useMillSchema } from "@/hooks/useMillSchema";
import { useAsyncJob } from "@/hooks/useAsyncJob";
import { PlotlyChart, GRP_SEQUENTIAL_COLORSCALE } from "@/components/charts/PlotlyChart";
import {
  Accordion,
  AsyncJobBanner,
  Button,
  Callout,
  Card,
  Field,
  SectionLabel,
  StatusPill,
  inputCls,
  selectCls,
} from "@/components/ui";
import { cn, downloadTextFile, formatNum, rowsToCsv } from "@/lib/utils";

type CalcMode = "best" | "pareto" | "robust";

interface SpecOption {
  label: string;
  spec: string;
  grade: string;
}

export default function OptimizerPage() {
  const mill = useScheduleStore((s) => s.mill);
  const schedules = useScheduleStore((s) => s.schedules);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);
  const setField = useScheduleStore((s) => s.setField);
  const setPostLaminarAuto = useScheduleStore((s) => s.setPostLaminarAuto);

  const { data: schema } = useMillSchema(mill);
  const { data: gradesData } = useGradeTemplates();
  const { data: specsData, error: specsError } = useQuery<{ available: boolean; options: SpecOption[] }>({
    queryKey: ["specs-catalog"],
    queryFn: () => apiGet("/specs"),
    staleTime: 30 * 60_000,
  });

  const gaugeKey = mill === "Plate" ? "Plate_T_mm" : "Coil_T_mm";
  const defaultThickness = Number(schedules[mill]?.[gaugeKey] ?? (mill === "Plate" ? 16 : 6));

  const [calcMode, setCalcMode] = useState<CalcMode>("best");
  const [specSearch, setSpecSearch] = useState("");
  const [specLabel, setSpecLabel] = useState("");
  const [thickness, setThickness] = useState(defaultThickness);
  const [rollingType, setRollingType] = useState<"AR" | "CR" | "TMCP" | "N">(
    deliveryCondition === "N" ? "N" : "TMCP"
  );
  const [slabChoice, setSlabChoice] = useState("__auto__");
  const [cooling, setCooling] = useState<"air" | "laminar" | "both">(
    mill === "Plate" ? "both" : "air"
  );
  const [entryMin, setEntryMin] = useState(920);
  const [entryMax, setEntryMax] = useState(1060);
  const [finishMin, setFinishMin] = useState(760);
  const [finishMax, setFinishMax] = useState(900);
  const [hdrMin, setHdrMin] = useState(0);
  const [hdrMax, setHdrMax] = useState(14);
  const [ctMin, setCtMin] = useState(520);
  const [ctMax, setCtMax] = useState(660);
  const [kFactor, setKFactor] = useState(1.0);
  const [step, setStep] = useState(10);
  const [alpha, setAlpha] = useState(0.1);
  const [nSamples, setNSamples] = useState(200);

  // Optional 7-field chemistry constraint gate
  const [ceMin, setCeMin] = useState("");
  const [ceMax, setCeMax] = useState("");
  const [pcmMin, setPcmMin] = useState("");
  const [pcmMax, setPcmMax] = useState("");
  const [nbMax, setNbMax] = useState("");
  const [vMax, setVMax] = useState("");
  const [tiMax, setTiMax] = useState("");
  const [appliedToast, setAppliedToast] = useState<string | null>(null);

  // Triage controls
  const [triageThickness, setTriageThickness] = useState(defaultThickness);
  const [triageK, setTriageK] = useState(1.0);

  // Seed ranges cleanly from schema.limits_default
  useEffect(() => {
    setThickness(defaultThickness);
    setTriageThickness(defaultThickness);
    if (!schema?.limits_default) return;
    const lim = schema.limits_default;
    if (mill === "Plate") {
      if (lim.FM_Temp_Before_Rolling) {
        setEntryMin(lim.FM_Temp_Before_Rolling[0]);
        setEntryMax(lim.FM_Temp_Before_Rolling[1]);
      }
      if (lim.FM_Finish_Temp) {
        setFinishMin(lim.FM_Finish_Temp[0]);
        setFinishMax(lim.FM_Finish_Temp[1]);
      }
      if (lim.ACC_Laminar_Header) {
        setHdrMin(lim.ACC_Laminar_Header[0]);
        setHdrMax(lim.ACC_Laminar_Header[1]);
      }
    } else {
      if (lim.Temp_Transfer_Bar_C) {
        setEntryMin(lim.Temp_Transfer_Bar_C[0]);
        setEntryMax(lim.Temp_Transfer_Bar_C[1]);
      }
      if (lim.Temp_FT_Avg_C) {
        setFinishMin(lim.Temp_FT_Avg_C[0]);
        setFinishMax(lim.Temp_FT_Avg_C[1]);
      }
      if (lim.Temp_CT_Top_C) {
        setCtMin(lim.Temp_CT_Top_C[0]);
        setCtMax(lim.Temp_CT_Top_C[1]);
      }
      setCooling("air");
    }
  }, [mill, schema?.limits_default, defaultThickness]);

  const filteredSpecs = useMemo(() => {
    const opts = specsData?.options || [];
    const q = specSearch.trim().toLowerCase();
    return (q ? opts.filter((o) => o.label.toLowerCase().includes(q)) : opts).slice(0, 200);
  }, [specsData?.options, specSearch]);

  useEffect(() => {
    if (!specLabel && filteredSpecs.length > 0) {
      const def =
        filteredSpecs.find((o) => o.label.includes("ASTM A 572") && o.grade === "50") ||
        filteredSpecs[0];
      if (def) setSpecLabel(def.label);
    }
  }, [filteredSpecs, specLabel]);

  const activeSpec = useMemo(
    () => (specsData?.options || []).find((o) => o.label === specLabel) || filteredSpecs[0],
    [specsData?.options, filteredSpecs, specLabel]
  );

  const optJob = useAsyncJob<any>(`optimizer:${mill}`);
  const triageJob = useAsyncJob<any>(`triage:${mill}`);

  const numOrNull = (s: string) => {
    const n = parseFloat(s);
    return Number.isFinite(n) ? n : null;
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setAppliedToast(null);
    const chemConstraints = {
      ce_min: numOrNull(ceMin),
      ce_max: numOrNull(ceMax),
      pcm_min: numOrNull(pcmMin),
      pcm_max: numOrNull(pcmMax),
      nb_max: numOrNull(nbMax),
      v_max: numOrNull(vMax),
      ti_max: numOrNull(tiMax),
    };
    const hasChem = Object.values(chemConstraints).some((v) => v !== null);

    const payload: Record<string, any> = {
      mill,
      raw: getEffectiveRaw(mill),
      thickness,
      spec: activeSpec?.spec ?? null,
      grade: activeSpec?.grade ?? null,
      rolling_type: rollingType,
      slab_choice: slabChoice,
      chem_constraints: hasChem ? chemConstraints : null,
      entry_range: [Math.min(entryMin, entryMax), Math.max(entryMin, entryMax)],
      finish_range: [Math.min(finishMin, finishMax), Math.max(finishMin, finishMax)],
      cooling: mill === "Plate" ? cooling : "air",
      headers_range: [Math.min(hdrMin, hdrMax), Math.max(hdrMin, hdrMax)],
      ct_range: mill === "HRC" ? [Math.min(ctMin, ctMax), Math.max(ctMin, ctMax)] : null,
      k: kFactor,
      step,
    };

    if (calcMode === "pareto") {
      optJob.runJson("/optimizer/pareto", { ...payload, max_points: 40 });
    } else if (calcMode === "robust") {
      optJob.runJson("/optimizer/robust", {
        ...payload,
        alpha,
        n_samples: nSamples,
        seed: 42,
        n_candidates: 40,
      });
    } else {
      optJob.runJson("/optimizer/recipe", payload);
    }
  };

  const applyRecipeToSimulator = (row: Record<string, any>) => {
    if (!row) return;
    setField(mill, gaugeKey, thickness);
    if (mill === "Plate") {
      if (row.FM_Temp_Before_Rolling != null) setField("Plate", "FM_Temp_Before_Rolling", Number(row.FM_Temp_Before_Rolling));
      if (row.FM_Finish_Temp != null) setField("Plate", "FM_Finish_Temp", Number(row.FM_Finish_Temp));
      const hdrs = row.ACC_Headers_n ?? row.ACC_Laminar_Header ?? row.headers;
      if (hdrs != null) setField("Plate", "ACC_Laminar_Header", Number(hdrs));
      if (row.ACC_Temp_Post_Laminar != null) {
        setPostLaminarAuto(false);
        setField("Plate", "ACC_Temp_Post_Laminar", Number(row.ACC_Temp_Post_Laminar));
      }
    } else {
      if (row.Temp_Transfer_Bar_C != null) setField("HRC", "Temp_Transfer_Bar_C", Number(row.Temp_Transfer_Bar_C));
      if (row.Temp_FT_Avg_C != null) setField("HRC", "Temp_FT_Avg_C", Number(row.Temp_FT_Avg_C));
      if (row.Temp_CT_Top_C != null) setField("HRC", "Temp_CT_Top_C", Number(row.Temp_CT_Top_C));
    }
    for (const [k, v] of Object.entries(row)) {
      if (k.startsWith("Chem_") && Number.isFinite(Number(v))) {
        setField(mill, k, Number(v));
      }
    }
    setAppliedToast("Recipe setpoints and chemistry synced to active schedule rail.");
  };

  const res = optJob.result;

  const formatSetpoints = (row: Record<string, any>) => {
    if (mill === "Plate") {
      const e = row.FM_Temp_Before_Rolling ?? row.entry;
      const f = row.FM_Finish_Temp ?? row.finish;
      const h = row.ACC_Headers_n ?? row.ACC_Laminar_Header ?? row.headers ?? 0;
      return `Entry ${formatNum(e, 0)} °C · FRT ${formatNum(f, 0)} °C · ${
        Number(h) <= 0 ? "Air cool" : `${formatNum(h, 0)} headers`
      }`;
    }
    const e = row.Temp_Transfer_Bar_C ?? row.entry;
    const f = row.Temp_FT_Avg_C ?? row.finish;
    const ct = row.Temp_CT_Top_C ?? row.ct;
    return `TB ${formatNum(e, 0)} °C · FT ${formatNum(f, 0)} °C · CT ${formatNum(ct, 0)} °C`;
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
          Inverse Process &amp; Chemistry Optimizer
        </h1>
        <p className="text-xs text-[#475569] mt-0.5">
          Sweeps permitted entry, finish, cooling, and ladle chemistry candidates against GRP limits at k×95% CQR certainty.
        </p>
      </div>

      {/* Main Solver Form */}
      {specsError && (
        <Callout tone="fail" title="Failed to Load Specification Catalog">
          {(specsError as Error)?.message}
        </Callout>
      )}
      <form onSubmit={handleSubmit}>
        <Card className="p-4 space-y-4">
          {/* Calculation Mode Toggle */}
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#E2E6EC]">
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: "best", label: "Best Recipe (Hottest Feasible)" },
                { id: "pareto", label: "Pareto Frontier (CE vs Finish)" },
                { id: "robust", label: "Robust (Downside CVaR)" },
              ].map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setCalcMode(m.id as CalcMode)}
                  className={cn(
                    "px-3 py-1.5 rounded-md text-xs font-semibold border transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                    calcMode === m.id
                      ? "bg-[#C81E1A] text-white border-[#C81E1A]"
                      : "bg-[#F7F8FA] text-[#334155] border-[#E2E6EC] hover:bg-[#F1F3F6]"
                  )}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <Button type="submit" variant="primary" disabled={optJob.isRunning}>
              <Sliders className="w-3.5 h-3.5" />
              {optJob.isRunning ? "Running on Modal..." : "Calculate Setpoints"}
            </Button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
            <div className="md:col-span-3">
              <Field label="Filter Specification">
                <input
                  type="text"
                  placeholder="Filter specs..."
                  value={specSearch}
                  onChange={(e) => setSpecSearch(e.target.value)}
                  className={inputCls}
                />
              </Field>
            </div>
            <div className="md:col-span-5">
              <Field label="Target Standard & Grade">
                <select
                  value={activeSpec?.label || ""}
                  onChange={(e) => setSpecLabel(e.target.value)}
                  className={selectCls}
                >
                  {filteredSpecs.map((o) => (
                    <option key={o.label} value={o.label}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
            <div className="md:col-span-2">
              <Field label="Thickness (mm)">
                <input
                  type="number"
                  step={mill === "Plate" ? 0.5 : 0.1}
                  value={thickness}
                  onChange={(e) => setThickness(Number(e.target.value) || defaultThickness)}
                  className={cn(inputCls, "font-mono")}
                />
              </Field>
            </div>
            <div className="md:col-span-2">
              <Field label="Delivery Route">
                <select
                  value={rollingType}
                  onChange={(e) => setRollingType(e.target.value as any)}
                  className={selectCls}
                >
                  <option value="TMCP">TMCP</option>
                  <option value="CR">CR</option>
                  <option value="AR">AR</option>
                  <option value="N">Normalized (N)</option>
                </select>
              </Field>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
            <Field label="Slab Chemistry">
              <select
                value={slabChoice}
                onChange={(e) => setSlabChoice(e.target.value)}
                className={selectCls}
              >
                <option value="__auto__">Auto (All templates)</option>
                {(gradesData?.grades || []).map((g) => (
                  <option key={g.name} value={g.name}>
                    {g.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Entry Min (°C)">
              <input type="number" step={10} value={entryMin} onChange={(e) => setEntryMin(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
            </Field>
            <Field label="Entry Max (°C)">
              <input type="number" step={10} value={entryMax} onChange={(e) => setEntryMax(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
            </Field>
            <Field label="Finish Min (°C)">
              <input type="number" step={10} value={finishMin} onChange={(e) => setFinishMin(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
            </Field>
            <Field label="Finish Max (°C)">
              <input type="number" step={10} value={finishMax} onChange={(e) => setFinishMax(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
            </Field>
            <Field label="Safety k (×CQR)" hint={`${kFactor.toFixed(1)}×`}>
              <input type="number" step={0.1} min={0} max={2.5} value={kFactor} onChange={(e) => setKFactor(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
            </Field>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
            {mill === "Plate" ? (
              <>
                <Field label="Cooling Mode">
                  <select value={cooling} onChange={(e) => setCooling(e.target.value as any)} className={selectCls}>
                    <option value="both">Air + Laminar ACC</option>
                    <option value="air">Air Only</option>
                    <option value="laminar">Laminar ACC Only</option>
                  </select>
                </Field>
                <Field label="Headers Min">
                  <input type="number" min={0} max={22} value={hdrMin} onChange={(e) => setHdrMin(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
                </Field>
                <Field label="Headers Max">
                  <input type="number" min={0} max={22} value={hdrMax} onChange={(e) => setHdrMax(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
                </Field>
              </>
            ) : (
              <>
                <Field label="CT Min (°C)">
                  <input type="number" step={10} value={ctMin} onChange={(e) => setCtMin(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
                </Field>
                <Field label="CT Max (°C)">
                  <input type="number" step={10} value={ctMax} onChange={(e) => setCtMax(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
                </Field>
              </>
            )}
            <Field label="Grid Step (°C)">
              <input type="number" step={5} min={5} max={40} value={step} onChange={(e) => setStep(Number(e.target.value) || 10)} className={cn(inputCls, "font-mono")} />
            </Field>
            {calcMode === "robust" && (
              <>
                <Field label="CVaR Tail α">
                  <input type="number" step={0.05} min={0.05} max={0.5} value={alpha} onChange={(e) => setAlpha(Number(e.target.value) || 0.1)} className={cn(inputCls, "font-mono")} />
                </Field>
                <Field label="Monte-Carlo Draws">
                  <input type="number" step={50} min={50} max={500} value={nSamples} onChange={(e) => setNSamples(Number(e.target.value) || 200)} className={cn(inputCls, "font-mono")} />
                </Field>
              </>
            )}
          </div>

          <Accordion title="Optional Ladle Chemistry & Weldability Caps (CE_IIW, Pcm, Nb, V, Ti)">
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5 pt-2">
              {[
                ["CE_IIW min", ceMin, setCeMin],
                ["CE_IIW max", ceMax, setCeMax],
                ["Pcm min", pcmMin, setPcmMin],
                ["Pcm max", pcmMax, setPcmMax],
                ["Nb max %", nbMax, setNbMax],
                ["V max %", vMax, setVMax],
                ["Ti max %", tiMax, setTiMax],
              ].map(([lbl, val, setter]: any) => (
                <Field key={lbl} label={lbl}>
                  <input
                    type="number"
                    step={0.005}
                    placeholder="—"
                    value={val}
                    onChange={(e) => setter(e.target.value)}
                    className={cn(inputCls, "min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                  />
                </Field>
              ))}
            </div>
          </Accordion>
        </Card>
      </form>

      <AsyncJobBanner
        status={optJob.status}
        elapsedSec={optJob.elapsedSec}
        error={optJob.error}
        onCancel={optJob.cancel}
        label={`Running ${calcMode} inverse search on Modal compute`}
      />

      {appliedToast && (
        <Callout tone="pass">
          <div className="flex items-center gap-1.5">
            <Check className="w-4 h-4 text-[#15803D]" />
            <span>{appliedToast}</span>
          </div>
        </Callout>
      )}

      {/* Results Area */}
      {res?.error && <Callout tone="fail" title="Optimizer Error">{res.error}</Callout>}

      {/* Mode 1: Best Recipe */}
      {res && res.mode === "best" && !res.error && (
        <div className="space-y-4">
          <SectionLabel>
            Best Feasible Schedule ({res.n_evaluated?.toLocaleString()} evaluated at k = {formatNum(res.k, 1)}×)
          </SectionLabel>

          {res.chosen ? (
            <Card className="p-4 border-l-[3px] border-l-[#15803D] space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <StatusPill tone="pass" label="RECOMMENDED" />
                    {res.chosen._extrapolated && (
                      <StatusPill tone="warn" label="EXTRAPOLATED" />
                    )}
                    <span className="font-semibold text-sm text-[#0F172A]">
                      {res.chosen.template || res.chosen.chemistry || "Custom chemistry"}
                    </span>
                  </div>
                  <div className="font-mono text-sm text-[#0F172A] mt-1">
                    {formatSetpoints(res.chosen)} · CE(IIW) {formatNum(res.chosen.ce_iiw, 3)}
                  </div>
                </div>
                <Button variant="primary" size="sm" onClick={() => applyRecipeToSimulator(res.chosen)}>
                  Apply to Simulator
                </Button>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono tabular-nums">
                {Object.entries(res.chosen)
                  .filter(([k]) => k.startsWith("pred_"))
                  .map(([k, v]) => (
                    <div key={k} className="p-2 rounded bg-[#F7F8FA] border border-[#E2E6EC]">
                      <div className="text-[11px] text-[#64748B]">{k.replace("pred_", "")}</div>
                      <div className="font-semibold text-[#0F172A]">{formatNum(Number(v), 1)}</div>
                    </div>
                  ))}
              </div>
            </Card>
          ) : (
            <Callout tone="warn" title="No Margin-Feasible Recipe Found">
              <ul className="list-disc pl-4 space-y-1 text-xs mt-1">
                {(res.rejected || []).map((n: string, i: number) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </Callout>
          )}

          {res.ladder?.length > 0 && (
            <Card className="overflow-hidden">
              <div className="px-4 py-2.5 bg-[#F7F8FA] border-b border-[#E2E6EC] text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
                Runner-Up Alternative Schedules
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-[#E2E6EC] text-[#64748B] uppercase text-[10px]">
                      <th className="py-2 px-4">Chemistry</th>
                      <th className="py-2 px-3">Setpoints</th>
                      <th className="py-2 px-3 text-right">CE(IIW)</th>
                      <th className="py-2 px-3 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC]">
                    {res.ladder.map((row: any, i: number) => (
                      <tr key={i}>
                        <td className="py-2 px-4 font-medium">{row.template || row.chemistry}</td>
                        <td className="py-2 px-3 font-mono">{formatSetpoints(row)}</td>
                        <td className="py-2 px-3 text-right font-mono">{formatNum(row.ce_iiw, 3)}</td>
                        <td className="py-2 px-3 text-right">
                          <button
                            type="button"
                            onClick={() => applyRecipeToSimulator(row)}
                            className="text-xs font-medium text-[#C81E1A] hover:underline cursor-pointer rounded px-1 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
                          >
                            Apply
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}

      {/* Mode 2: Pareto Frontier */}
      {res && res.mode === "pareto" && !res.error && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <SectionLabel className="mb-0">
              Pareto Frontier ({res.frontier?.length || 0} non-dominated of {res.n_feasible?.toLocaleString()} feasible)
            </SectionLabel>
            {res.frontier?.length > 0 && (
              <Button
                variant="secondary"
                size="sm"
                onClick={() => downloadTextFile(rowsToCsv(res.frontier), `pareto_${mill}.csv`)}
              >
                <Download className="w-3.5 h-3.5" />
                Export CSV
              </Button>
            )}
          </div>

          {res.frontier?.length > 0 ? (
            <>
              <PlotlyChart
                height={400}
                data={[
                  {
                    type: "scatter",
                    mode: "markers",
                    x: res.frontier.map((r: any) => r.ce_iiw),
                    y: res.frontier.map((r: any) => r.finish),
                    text: res.frontier.map(
                      (r: any) =>
                        `${r.chemistry || ""}<br>Entry ${r.entry}°C · Finish ${r.finish}°C<br>CE ${formatNum(r.ce_iiw, 3)} · Min margin ${formatNum(r.min_margin_interval, 2)}×`
                    ),
                    hoverinfo: "text",
                    marker: {
                      size: 11,
                      color: res.frontier.map((r: any) => r.min_margin_interval),
                      colorscale: GRP_SEQUENTIAL_COLORSCALE,
                      showscale: true,
                      colorbar: { title: "Min margin (×CQR)" },
                      line: { color: "#0F172A", width: 1 },
                    },
                  },
                ]}
                layout={{
                  xaxis: { title: "CE_IIW (leaner left)" },
                  yaxis: { title: mill === "Plate" ? "Finish Rolling Temp (°C)" : "Finishing Temp (°C)" },
                }}
              />

              <Card className="overflow-hidden">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-[#E2E6EC] bg-[#F7F8FA] text-[#64748B] uppercase text-[10px]">
                        <th className="py-2 px-4">Chemistry</th>
                        <th className="py-2 px-3">Setpoints</th>
                        <th className="py-2 px-3 text-right">CE(IIW)</th>
                        <th className="py-2 px-3 text-right">Microalloy %</th>
                        <th className="py-2 px-3 text-right">Min Margin</th>
                        <th className="py-2 px-3">Envelope</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E6EC]">
                      {res.frontier.slice(0, 20).map((r: any, i: number) => (
                        <tr key={i} className="hover:bg-[#F7F8FA]">
                          <td className="py-2 px-4 font-medium">{r.chemistry}</td>
                          <td className="py-2 px-3 font-mono">{formatSetpoints(r)}</td>
                          <td className="py-2 px-3 text-right font-mono">{formatNum(r.ce_iiw, 3)}</td>
                          <td className="py-2 px-3 text-right font-mono">{formatNum(r.microalloy_total, 4)}</td>
                          <td className="py-2 px-3 text-right font-mono font-semibold text-[#15803D]">
                            {formatNum(r.min_margin_interval, 2)}×
                          </td>
                          <td className="py-2 px-3">
                            <StatusPill tone={r.ood ? "warn" : "pass"} label={r.ood ? "EXTRAP" : "IN-DOMAIN"} />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          ) : (
            <Callout tone="warn">No feasible frontier candidates found for this window.</Callout>
          )}
        </div>
      )}

      {/* Mode 3: Robust CVaR */}
      {res && res.mode === "robust" && !res.error && (
        <div className="space-y-4">
          <SectionLabel>
            Robust CVaR Optimization ({res.n_candidates} shortlisted × {res.n_samples} MC draws)
          </SectionLabel>
          {res.message && <Callout tone="warn">{res.message}</Callout>}
          {res.chosen && (
            <Card className="p-4 border-l-[3px] border-l-[#0F766E] space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <StatusPill tone="pass" label="LOWEST DOWNSIDE RISK" />
                    <span className="text-sm font-semibold text-[#0F172A]">
                      {res.chosen.template || res.chosen.chemistry || "Custom"}
                    </span>
                  </div>
                  <div className="font-mono text-xs text-[#334155] mt-1">
                    {formatSetpoints(res.chosen)} · CVaR({Math.round((res.alpha || 0.1) * 100)}%) ={" "}
                    <strong>{formatNum(res.chosen.cvar_margin, 2)}×</strong> · Mean ={" "}
                    {formatNum(res.chosen.mean_margin, 2)}× · P(fail k=0) ={" "}
                    {formatNum((res.chosen.p_fail || 0) * 100, 1)}%
                  </div>
                </div>
                <Button variant="primary" size="sm" onClick={() => applyRecipeToSimulator(res.chosen)}>
                  Apply to Simulator
                </Button>
              </div>
              {res.noise_description && (
                <div className="text-[11px] font-mono text-[#64748B]">{res.noise_description}</div>
              )}
              {res.deterministic && !res.det_is_chosen && (
                <div className="text-xs text-[#B45309] flex items-center gap-1.5 pt-1">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  Beat deterministic hottest pick (CVaR {formatNum(res.deterministic.cvar_margin, 2)}×, P(fail){" "}
                  {formatNum((res.deterministic.p_fail || 0) * 100, 1)}%).
                </div>
              )}
            </Card>
          )}
        </div>
      )}

      {/* Outside-Form Ladle-in-Hand Spec Triage */}
      <div className="pt-2">
        <SectionLabel>Ladle-in-Hand Specification Triage</SectionLabel>
        <Card className="p-4 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="text-xs text-[#475569] max-w-2xl">
              Tests the active ladle chemistry from the left rail against top GRP specification tiers at the chosen thickness.
            </div>
            <div className="flex flex-wrap items-end gap-2">
              <Field label="Gauge (mm)" className="w-28">
                <input
                  type="number"
                  step={mill === "Plate" ? 0.5 : 0.1}
                  value={triageThickness}
                  onChange={(e) => setTriageThickness(Number(e.target.value) || defaultThickness)}
                  className={cn(inputCls, "min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                />
              </Field>
              <Field label="k (×CQR)" className="w-24">
                <input
                  type="number"
                  step={0.1}
                  value={triageK}
                  onChange={(e) => setTriageK(Number(e.target.value) || 1.0)}
                  className={cn(inputCls, "min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                />
              </Field>
              <Button
                variant="secondary"
                size="sm"
                disabled={triageJob.isRunning}
                onClick={() =>
                  triageJob.runJson("/optimizer/triage", {
                    mill,
                    raw: getEffectiveRaw(mill),
                    thickness: triageThickness,
                    k: triageK,
                    max_specs: 20,
                    step: 20,
                  })
                }
              >
                <Compass className="w-3.5 h-3.5" />
                {triageJob.isRunning ? "Scanning..." : "Scan Certifiable Specs"}
              </Button>
            </div>
          </div>

          <AsyncJobBanner
            status={triageJob.status}
            elapsedSec={triageJob.elapsedSec}
            error={triageJob.error}
            onCancel={triageJob.cancel}
            label="Scanning GRP specifications for active ladle"
          />

          {triageJob.result?.rows && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs text-[#475569]">
                <span>
                  Found {triageJob.result.rows.length} certifiable tiers at{" "}
                  {formatNum(triageJob.result.thickness, 1)} mm (CE_IIW{" "}
                  {formatNum(triageJob.result.ce_iiw, 3)})
                </span>
                {triageJob.result.rows.length > 0 && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() =>
                      downloadTextFile(
                        rowsToCsv(triageJob.result.rows),
                        `ladle_triage_${mill}.csv`
                      )
                    }
                  >
                    <Download className="w-3.5 h-3.5" />
                    CSV
                  </Button>
                )}
              </div>
              {triageJob.result.rows.length > 0 && (
                <div className="overflow-x-auto border border-[#E2E6EC] rounded-md">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] uppercase text-[#64748B]">
                        <th className="py-2 px-3">Spec</th>
                        <th className="py-2 px-3">Grade</th>
                        <th className="py-2 px-3">Supply</th>
                        <th className="py-2 px-3 text-right">Entry</th>
                        <th className="py-2 px-3 text-right">Finish</th>
                        <th className="py-2 px-3">Cooling</th>
                        <th className="py-2 px-3 text-right">Min Margin</th>
                        <th className="py-2 px-3">Verdict</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E6EC]">
                      {triageJob.result.rows.map((r: any, i: number) => (
                        <tr key={i} className="hover:bg-[#F7F8FA]">
                          <td className="py-2 px-3 font-medium">{r.spec}</td>
                          <td className="py-2 px-3 font-mono">{r.grade}</td>
                          <td className="py-2 px-3">{r.supply_condition}</td>
                          <td className="py-2 px-3 text-right font-mono">{formatNum(r.best_entry, 0)}</td>
                          <td className="py-2 px-3 text-right font-mono">{formatNum(r.best_finish, 0)}</td>
                          <td className="py-2 px-3">{r.best_cooling}</td>
                          <td className="py-2 px-3 text-right font-mono font-semibold text-[#15803D]">
                            {formatNum(r.min_margin_interval, 2)}×
                          </td>
                          <td className="py-2 px-3">
                            <StatusPill tone="pass" label={r.verdict || "PASS"} />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

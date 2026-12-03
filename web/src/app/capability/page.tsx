"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Gauge, Download, Play, Loader2 } from "lucide-react";
import { apiGet, apiPost } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { useMillSchema } from "@/hooks/useMillSchema";
import { PlotlyChart, GRP_PLOTLY_COLORWAY } from "@/components/charts/PlotlyChart";
import {
  Button,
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
import { cn, downloadTextFile, formatNum, rowsToCsv } from "@/lib/utils";

type CapTab = "single" | "ranged";

export default function CapabilityPage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedules = useScheduleStore((s) => s.schedules);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);

  const { data: schema } = useMillSchema(mill);
  const { data: specsData } = useQuery<{ options: { label: string; spec: string; grade: string }[] }>({
    queryKey: ["specs-catalog"],
    queryFn: () => apiGet("/specs"),
    staleTime: 30 * 60_000,
  });

  const [tab, setTab] = useState<CapTab>("single");

  // Single-target Cp/Cpk state
  const [singleTarget, setSingleTarget] = useState("TS_BN");
  const [lsl, setLsl] = useState(400);
  const [usl, setUsl] = useState(550);
  const [singleSamples, setSingleSamples] = useState(800);
  const [bands, setBands] = useState<Record<string, number>>({});
  const [singleResult, setSingleResult] = useState<any>(null);
  const [singleLoading, setSingleLoading] = useState(false);
  const [singleError, setSingleError] = useState<string | null>(null);

  // Ranged LHS feasibility state
  const [specLabel, setSpecLabel] = useState("");
  const [ysMin, setYsMin] = useState<string>("345");
  const [tsMin, setTsMin] = useState<string>("450");
  const [tsMax, setTsMax] = useState<string>("620");
  const [elMin, setElMin] = useState<string>("18");
  const [entryLo, setEntryLo] = useState(920);
  const [entryHi, setEntryHi] = useState(1040);
  const [finishLo, setFinishLo] = useState(780);
  const [finishHi, setFinishHi] = useState(880);
  const [hdrLo, setHdrLo] = useState(2);
  const [hdrHi, setHdrHi] = useState(10);
  const [ctLo, setCtLo] = useState(540);
  const [ctHi, setCtHi] = useState(640);
  const [rangedSamples, setRangedSamples] = useState(1000);
  const [includeConformal, setIncludeConformal] = useState(false);
  const [couplePost, setCouplePost] = useState(true);
  const [rangedResult, setRangedResult] = useState<any>(null);
  const [rangedLoading, setRangedLoading] = useState(false);
  const [rangedError, setRangedError] = useState<string | null>(null);

  const effectiveRaw = useMemo(
    () => getEffectiveRaw(mill),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [mill, schedules, postLaminarAuto, deliveryCondition]
  );

  useEffect(() => {
    if (mill === "Plate") {
      setBands({
        FM_Temp_Before_Rolling: 20,
        FM_Finish_Temp: 15,
        ACC_Laminar_Header: 1,
        Chem_C: 0.012,
        Chem_Mn: 0.04,
      });
    } else {
      setBands({
        Temp_Transfer_Bar_C: 20,
        Temp_FT_Avg_C: 15,
        Temp_CT_Top_C: 20,
        Chem_C: 0.012,
        Chem_Mn: 0.04,
      });
    }
    setSingleResult(null);
    setSingleError(null);
    setRangedResult(null);
    setRangedError(null);
  }, [mill]);

  useEffect(() => {
    if (singleTarget === "YS_BN") {
      setLsl(345);
      setUsl(500);
    } else if (singleTarget === "TS_BN") {
      setLsl(450);
      setUsl(620);
    } else if (singleTarget === "EL_BN") {
      setLsl(18);
      setUsl(45);
    }
  }, [singleTarget]);

  const fillFromSpec = async (label: string) => {
    setSpecLabel(label);
    const opt = (specsData?.options || []).find((o) => o.label === label);
    if (!opt) return;
    const t = Number(effectiveRaw[mill === "Plate" ? "Plate_T_mm" : "Coil_T_mm"] ?? 16);
    try {
      const res = await apiGet<{ matched: boolean; targets: any }>(
        `/specs/targets?spec=${encodeURIComponent(opt.spec)}&grade=${encodeURIComponent(opt.grade)}&thickness=${t}&mill=${mill}`
      );
      if (res.matched && res.targets) {
        setYsMin(res.targets.YS_BN_min != null ? String(res.targets.YS_BN_min) : "");
        setTsMin(res.targets.TS_BN_min != null ? String(res.targets.TS_BN_min) : "");
        setTsMax(res.targets.TS_BN_max != null ? String(res.targets.TS_BN_max) : "");
        setElMin(res.targets.EL_BN_min != null ? String(res.targets.EL_BN_min) : "");
      }
    } catch {
      // ignore
    }
  };

  const runSingle = async () => {
    setSingleError(null);
    setSingleLoading(true);
    try {
      const res = await apiPost("/capability/single", {
        mill,
        raw: effectiveRaw,
        target: singleTarget,
        lsl,
        usl,
        samples: singleSamples,
        bands,
        engine,
      });
      setSingleResult(res);
    } catch (err: any) {
      setSingleError(err?.message || "Capability calculation failed");
    } finally {
      setSingleLoading(false);
    }
  };

  const runRanged = async () => {
    setRangedError(null);
    setRangedLoading(true);
    try {
      const gaugeKey = mill === "Plate" ? "Plate_T_mm" : "Coil_T_mm";
      const gVal = Number(effectiveRaw[gaugeKey] ?? (mill === "Plate" ? 16 : 6));
      const processRanges: Record<string, [number, number]> =
        mill === "Plate"
          ? {
              FM_Temp_Before_Rolling: [entryLo, entryHi],
              FM_Finish_Temp: [finishLo, finishHi],
              ACC_Laminar_Header: [hdrLo, hdrHi],
            }
          : {
              Temp_Transfer_Bar_C: [entryLo, entryHi],
              Temp_FT_Avg_C: [finishLo, finishHi],
              Temp_CT_Top_C: [ctLo, ctHi],
            };
      const geometryRanges: Record<string, [number, number]> = {
        [gaugeKey]: [gVal, gVal],
      };
      const optNum = (s: string) => {
        const n = parseFloat(s);
        return Number.isFinite(n) ? n : null;
      };
      const res = await apiPost("/capability/ranged", {
        mill,
        raw: effectiveRaw,
        process_ranges: processRanges,
        geometry_ranges: geometryRanges,
        targets: {
          YS_BN_min: optNum(ysMin),
          TS_BN_min: optNum(tsMin),
          TS_BN_max: optNum(tsMax),
          EL_BN_min: optNum(elMin),
        },
        samples: rangedSamples,
        engine,
        include_conformal: includeConformal,
        couple_post: couplePost,
        seed: 42,
        include_samples: true,
      });
      setRangedResult(res);
    } catch (err: any) {
      setRangedError(err?.message || "Ranged LHS feasibility failed");
    } finally {
      setRangedLoading(false);
    }
  };

  const allTargets = Object.entries(schema?.target_labels || {});
  const specMetaMap = useMemo(() => {
    const m: Record<string, string> = {};
    for (const sp of schema?.specs || []) m[sp.key] = sp.label;
    return m;
  }, [schema?.specs]);

  // Precompute sensitivity rows for single-target scatter
  const singleScatterKey = Object.keys(bands).find((k) => (bands[k] ?? 0) > 0) || "";

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
          Process Capability &amp; Ranged Window Feasibility
        </h1>
        <p className="text-xs text-[#475569] mt-0.5">
          Single-target Cp/Cpk Monte Carlo spread and Latin-Hypercube multi-property joint compliance studies.
        </p>
      </div>

      <SubTabs
        tabs={[
          { id: "single", label: "Single-Target Cp / Cpk" },
          { id: "ranged", label: "Ranged Feasibility (LHS Monte Carlo)" },
        ]}
        value={tab}
        onChange={setTab}
      />

      {tab === "single" && (
        <div className="space-y-5">
          <Card className="p-4 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 items-end">
              <Field label="Target Property">
                <select
                  value={singleTarget}
                  onChange={(e) => setSingleTarget(e.target.value)}
                  className={selectCls}
                >
                  {allTargets.map(([k, m]) => (
                    <option key={k} value={k}>
                      {m.label} ({m.unit})
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Lower Spec Limit (LSL)">
                <input type="number" step={5} value={lsl} onChange={(e) => setLsl(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
              </Field>
              <Field label="Upper Spec Limit (USL)">
                <input type="number" step={5} value={usl} onChange={(e) => setUsl(Number(e.target.value))} className={cn(inputCls, "font-mono")} />
              </Field>
              <Field label="MC Samples">
                <input type="number" step={100} min={100} max={3000} value={singleSamples} onChange={(e) => setSingleSamples(Number(e.target.value) || 800)} className={cn(inputCls, "font-mono")} />
              </Field>
              <Button variant="primary" onClick={runSingle} disabled={singleLoading}>
                <Play className="w-3.5 h-3.5" />
                {singleLoading ? "Running..." : "Calculate Cp / Cpk"}
              </Button>
            </div>

            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B] mb-2">
                Process &amp; Chemistry Half-Widths (±3σ Bands)
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
                {Object.entries(bands).map(([k, v]) => (
                  <Field key={k} label={specMetaMap[k] || k}>
                    <input
                      type="number"
                      step={k.startsWith("Chem_") ? 0.002 : 1}
                      min={0}
                      value={v}
                      onChange={(e) => setBands((prev) => ({ ...prev, [k]: Math.max(0, Number(e.target.value) || 0) }))}
                      className={cn(inputCls, "min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                    />
                  </Field>
                ))}
              </div>
            </div>
          </Card>

          {singleError && <Callout tone="fail" title="Capability Calculation Failed">{singleError}</Callout>}
          {singleLoading && !singleResult && (
            <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
              Running {singleSamples} Monte Carlo capability draws...
            </Card>
          )}
          {singleResult?.error && <Callout tone="fail">{singleResult.error}</Callout>}

          {singleResult && !singleResult.error && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
                <MetricTile
                  label="Mean ± SD"
                  value={`${formatNum(singleResult.mean, 1)} ± ${formatNum(singleResult.sd, 1)}`}
                  sub={singleResult.unit}
                />
                <MetricTile
                  label="Process Cp"
                  value={formatNum(singleResult.cp, 2)}
                  sub="Spec width / 6σ"
                />
                <MetricTile
                  label="Process Cpk"
                  value={formatNum(singleResult.cpk, 2)}
                  badge={
                    <StatusPill
                      tone={singleResult.cpk >= 1.33 ? "pass" : singleResult.cpk >= 1.0 ? "warn" : "fail"}
                      label={singleResult.cpk >= 1.33 ? "CAPABLE" : singleResult.cpk >= 1.0 ? "MARGINAL" : "LOW"}
                    />
                  }
                />
                <MetricTile
                  label="Model-Inclusive Cpk"
                  value={formatNum(singleResult.cpk_total, 2)}
                  sub={`σ_model ${formatNum(singleResult.sigma_model, 1)}`}
                />
                <MetricTile
                  label="Out of Spec"
                  value={`${formatNum(singleResult.oos ?? 0, 2)}%`}
                  sub={`${singleResult.n_points} draws`}
                />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <PlotlyChart
                  height={380}
                  data={[
                    {
                      type: "histogram",
                      x: singleResult.scored,
                      nbinsx: 32,
                      marker: { color: "#1D4ED8", line: { color: "#FFFFFF", width: 0.6 } },
                      name: `${singleResult.target} (${singleResult.unit})`,
                    },
                  ]}
                  layout={{
                    title: { text: "Simulated Property Distribution", font: { size: 13 } },
                    xaxis: { title: `${singleResult.target} (${singleResult.unit})` },
                    yaxis: { title: "Count" },
                    shapes: [
                      { type: "line", x0: singleResult.lsl, x1: singleResult.lsl, y0: 0, y1: 1, yref: "paper", line: { color: "#C81E1A", width: 2, dash: "dash" } },
                      { type: "line", x0: singleResult.usl, x1: singleResult.usl, y0: 0, y1: 1, yref: "paper", line: { color: "#C81E1A", width: 2, dash: "dash" } },
                    ],
                  }}
                />
                {singleScatterKey && (
                  <PlotlyChart
                    height={380}
                    data={[
                      {
                        type: "scatter",
                        mode: "markers",
                        x: singleResult.points.map((p: any) => p[singleScatterKey]),
                        y: singleResult.scored,
                        marker: { color: "#0F766E", size: 5, opacity: 0.55 },
                        name: singleResult.target,
                      },
                    ]}
                    layout={{
                      title: { text: `Sensitivity vs ${specMetaMap[singleScatterKey] || singleScatterKey}`, font: { size: 13 } },
                      xaxis: { title: specMetaMap[singleScatterKey] || singleScatterKey },
                      yaxis: { title: `${singleResult.target} (${singleResult.unit})` },
                    }}
                  />
                )}
              </div>
            </>
          )}
        </div>
      )}

      {tab === "ranged" && (
        <div className="space-y-5">
          <Card className="p-4 space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
              <div className="md:col-span-4">
                <Field label="Pre-fill Targets from GRP Standard">
                  <select
                    value={specLabel}
                    onChange={(e) => fillFromSpec(e.target.value)}
                    className={selectCls}
                  >
                    <option value="">— Manual Limits —</option>
                    {(specsData?.options || []).slice(0, 150).map((o) => (
                      <option key={o.label} value={o.label}>
                        {o.label}
                      </option>
                    ))}
                  </select>
                </Field>
              </div>
              <div className="md:col-span-2">
                <Field label="YS min (MPa)"><input type="number" value={ysMin} onChange={(e) => setYsMin(e.target.value)} className={cn(inputCls, "font-mono")} /></Field>
              </div>
              <div className="md:col-span-2">
                <Field label="TS min (MPa)"><input type="number" value={tsMin} onChange={(e) => setTsMin(e.target.value)} className={cn(inputCls, "font-mono")} /></Field>
              </div>
              <div className="md:col-span-2">
                <Field label="TS max (MPa)"><input type="number" value={tsMax} onChange={(e) => setTsMax(e.target.value)} className={cn(inputCls, "font-mono")} /></Field>
              </div>
              <div className="md:col-span-2">
                <Field label="EL min (%)"><input type="number" value={elMin} onChange={(e) => setElMin(e.target.value)} className={cn(inputCls, "font-mono")} /></Field>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
              <Field label="Entry Min (°C)"><input type="number" value={entryLo} onChange={(e) => setEntryLo(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
              <Field label="Entry Max (°C)"><input type="number" value={entryHi} onChange={(e) => setEntryHi(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
              <Field label="Finish Min (°C)"><input type="number" value={finishLo} onChange={(e) => setFinishLo(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
              <Field label="Finish Max (°C)"><input type="number" value={finishHi} onChange={(e) => setFinishHi(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
              {mill === "Plate" ? (
                <>
                  <Field label="Headers Min"><input type="number" value={hdrLo} onChange={(e) => setHdrLo(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
                  <Field label="Headers Max"><input type="number" value={hdrHi} onChange={(e) => setHdrHi(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
                </>
              ) : (
                <>
                  <Field label="CT Min (°C)"><input type="number" value={ctLo} onChange={(e) => setCtLo(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
                  <Field label="CT Max (°C)"><input type="number" value={ctHi} onChange={(e) => setCtHi(Number(e.target.value))} className={cn(inputCls, "font-mono")} /></Field>
                </>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="flex flex-wrap items-center gap-4 text-xs text-[#334155]">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <span>LHS Draws:</span>
                  <input type="number" min={200} max={3000} step={200} value={rangedSamples} onChange={(e) => setRangedSamples(Number(e.target.value) || 1000)} className={cn(inputCls, "w-20 min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")} />
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input type="checkbox" checked={includeConformal} onChange={(e) => setIncludeConformal(e.target.checked)} className="accent-[#C81E1A]" />
                  <span>Require 95% CQR Margin</span>
                </label>
                {mill === "Plate" && (
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input type="checkbox" checked={couplePost} onChange={(e) => setCouplePost(e.target.checked)} className="accent-[#C81E1A]" />
                    <span>Couple Post-Laminar Temp</span>
                  </label>
                )}
              </div>

              <Button variant="primary" onClick={runRanged} disabled={rangedLoading}>
                <Gauge className="w-3.5 h-3.5" />
                {rangedLoading ? "Sampling..." : "Run LHS Feasibility"}
              </Button>
            </div>
          </Card>

          {rangedError && <Callout tone="fail" title="LHS Feasibility Failed">{rangedError}</Callout>}
          {rangedLoading && !rangedResult && (
            <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
              Running {rangedSamples} Latin-Hypercube feasibility draws...
            </Card>
          )}
          {rangedResult?.error && <Callout tone="fail">{rangedResult.error}</Callout>}

          {rangedResult?.summary && !rangedResult.error && (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <SectionLabel className="mb-0">
                  Joint Window Capability ({rangedResult.n_samples} LHS draws)
                </SectionLabel>
                {rangedResult.samples_df?.length > 0 && (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => downloadTextFile(rowsToCsv(rangedResult.samples_df), `lhs_feasibility_${mill}.csv`)}
                  >
                    <Download className="w-3.5 h-3.5" />
                    Export LHS Samples
                  </Button>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                <MetricTile label="Joint Pass Rate" value={`${formatNum(rangedResult.summary.joint_pass_rate_pct, 1)}%`} />
                <MetricTile label="YS Pass Rate" value={`${formatNum(rangedResult.summary.ys_pass_rate_pct, 1)}%`} />
                <MetricTile label="TS Pass Rate" value={`${formatNum(rangedResult.summary.ts_pass_rate_pct, 1)}%`} />
                <MetricTile label="EL Pass Rate" value={`${formatNum(rangedResult.summary.el_pass_rate_pct, 1)}%`} />
                <MetricTile label="Dominant Failure" value={rangedResult.summary.dominant_failure || "None"} />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <PlotlyChart
                  height={340}
                  data={[
                    {
                      type: "bar",
                      x: Object.keys(rangedResult.summary.failure_counts || {}),
                      y: Object.values(rangedResult.summary.failure_counts || {}),
                      marker: { color: GRP_PLOTLY_COLORWAY[0] },
                    },
                  ]}
                  layout={{
                    title: { text: "Failure Mode Breakdown", font: { size: 13 } },
                    yaxis: { title: "Draws" },
                  }}
                />
                <PlotlyChart
                  height={340}
                  data={[
                    {
                      type: "bar",
                      orientation: "h",
                      x: (rangedResult.sensitivity || []).map((s: any) => s.corr_worst_margin),
                      y: (rangedResult.sensitivity || []).map((s: any) => s.label),
                      marker: { color: "#0F766E" },
                    },
                  ]}
                  layout={{
                    title: { text: "Sensitivity Correlation to Worst Margin", font: { size: 13 } },
                    margin: { l: 150, r: 20, t: 36, b: 40 },
                    xaxis: { title: "Pearson r" },
                  }}
                />
              </div>

              {rangedResult.samples_df?.length > 0 && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <PlotlyChart
                    height={360}
                    data={[
                      {
                        type: "histogram",
                        x: rangedResult.samples_df.map((r: any) => r.TS_BN),
                        marker: { color: "#1D4ED8" },
                        name: "TS_BN",
                      },
                    ]}
                    layout={{
                      title: { text: "TS Distribution across Window", font: { size: 13 } },
                      xaxis: { title: "TS_BN (MPa)" },
                    }}
                  />
                  <PlotlyChart
                    height={360}
                    data={[
                      {
                        type: "scatter",
                        mode: "markers",
                        x: rangedResult.samples_df.map((r: any) => r[mill === "Plate" ? "FM_Finish_Temp" : "Temp_FT_Avg_C"]),
                        y: rangedResult.samples_df.map((r: any) => r.YS_BN),
                        marker: {
                          size: 6,
                          color: rangedResult.samples_df.map((r: any) => (r.joint_pass ? "#15803D" : "#C81E1A")),
                          opacity: 0.7,
                        },
                      },
                    ]}
                    layout={{
                      title: { text: "Finish Temp vs YS (Green=Pass, Red=Fail)", font: { size: 13 } },
                      xaxis: { title: "Finish Temp (°C)" },
                      yaxis: { title: "YS_BN (MPa)" },
                    }}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

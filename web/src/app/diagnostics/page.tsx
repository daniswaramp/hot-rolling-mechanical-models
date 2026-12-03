"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import katex from "katex";
import { Stethoscope, ShieldCheck, Loader2 } from "lucide-react";
import { apiGet } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import {
  Callout,
  Card,
  MetricTile,
  SectionLabel,
  StatusPill,
  SubTabs,
  selectCls,
} from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

type DiagTab = "leaderboard" | "conformal" | "parity" | "equations" | "nlr" | "weights";

const CONSTITUTIVE_EQUATIONS = [
  {
    name: "Pickering Solid-Solution Strengthening (MPa)",
    tex: String.raw`\sigma_{ss} = 32[\text{Mn}] + 84[\text{Si}] + 43[\text{Ni}] - 30[\text{Cr}] + 38[\text{Cu}] + 80[\text{Ti}] + 11[\text{Mo}] + 354[\text{N}]`,
  },
  {
    name: "Hall-Petch Grain Refinement & Cooling Proxy",
    tex: String.raw`YS = \sigma_0 + k_{ss}\sigma_{ss} + k_{hp}t^{-1/2} + k_\varepsilon\varepsilon^n - k_T(T_{\text{cool}} - 500)`,
  },
  {
    name: "Austenite Non-Recrystallization Temperature (Boratto)",
    tex: String.raw`T_{nr} = 887 + 464[\text{C}] + (6445[\text{Nb}] - 644\sqrt{[\text{Nb}]}) + (732[\text{V}] - 230\sqrt{[\text{V}]}) + 890[\text{Ti}] + 363[\text{Al}] - 357[\text{Si}]`,
  },
  {
    name: "Phase Transformation Ar3 (Ouchi) & Ar1",
    tex: String.raw`Ar_3 = 910 - 310[\text{C}] - 80[\text{Mn}] - 20[\text{Cu}] - 15[\text{Cr}] - 55[\text{Ni}] - 80[\text{Mo}]`,
  },
  {
    name: "Carbon Equivalents (IIW & Ito-Bessyo Pcm)",
    tex: String.raw`CE_{IIW} = \text{C} + \frac{\text{Mn}}{6} + \frac{\text{Cr}+\text{Mo}+\text{V}}{5} + \frac{\text{Ni}+\text{Cu}}{15}, \qquad P_{cm} = \text{C} + \frac{\text{Si}}{30} + \frac{\text{Mn}+\text{Cu}+\text{Cr}}{20} + \frac{\text{Ni}}{60} + \frac{\text{Mo}}{15} + \frac{\text{V}}{10} + 5\text{B}`,
  },
];

function KatexFormula({ tex }: { tex: string }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, { displayMode: true, throwOnError: false });
    } catch {
      return tex;
    }
  }, [tex]);
  return <div className="overflow-x-auto py-1" dangerouslySetInnerHTML={{ __html: html }} />;
}

export default function DiagnosticsPage() {
  const mill = useScheduleStore((s) => s.mill);
  const [tab, setTab] = useState<DiagTab>("leaderboard");
  const [parityTarget, setParityTarget] = useState("TS_BN");
  const [weightTarget, setWeightTarget] = useState("TS_BN");

  const { data: d, isFetching, isLoading, error } = useQuery<any>({
    queryKey: ["diagnostics", mill],
    queryFn: () => apiGet(`/diagnostics/${mill}`),
    staleTime: 10 * 60_000,
  });

  // Available parity targets from validation_predictions columns
  const parityTargets = useMemo(() => {
    const rows = d?.validation_predictions || [];
    if (!rows.length) return [];
    const cols = Object.keys(rows[0]);
    return cols
      .filter((c) => c.endsWith("_Actual"))
      .map((c) => c.replace(/_Actual$/, ""))
      .filter((t) => cols.includes(`${t}_Pred_Best`));
  }, [d?.validation_predictions]);

  const linearTargets = useMemo(() => Object.keys(d?.linear_families || {}), [d?.linear_families]);

  useEffect(() => {
    if (parityTargets.length && !parityTargets.includes(parityTarget)) {
      setParityTarget(parityTargets[0]);
    }
  }, [parityTargets, parityTarget]);

  useEffect(() => {
    if (linearTargets.length && !linearTargets.includes(weightTarget)) {
      setWeightTarget(linearTargets[0]);
    }
  }, [linearTargets, weightTarget]);

  const ciMap = useMemo(() => {
    const m: Record<string, any> = {};
    for (const r of d?.ci || []) {
      m[r.Target] = r;
    }
    return m;
  }, [d?.ci]);

  const topWeights = useMemo(() => {
    const spec = d?.linear_families?.[weightTarget];
    if (!spec?.features || !spec?.ols?.coef) return [];
    const pairs = spec.features.map((f: string, idx: number) => ({
      feature: d?.feature_labels?.[f] || f,
      coef: Number(spec.ols.coef[idx] || 0),
    }));
    const sorted = [...pairs].sort((a, b) => Math.abs(b.coef) - Math.abs(a.coef)).slice(0, 16);
    return sorted.reverse();
  }, [d?.linear_families, d?.feature_labels, weightTarget]);

  const paritySeries = useMemo(() => {
    const rows = d?.validation_predictions || [];
    const x: number[] = [];
    const y: number[] = [];
    for (const r of rows) {
      const a = Number(r[`${parityTarget}_Actual`]);
      const p = Number(r[`${parityTarget}_Pred_Best`]);
      if (Number.isFinite(a) && Number.isFinite(p)) {
        x.push(a);
        y.push(p);
      }
    }
    if (!x.length) return null;
    const minV = Math.min(...x, ...y);
    const maxV = Math.max(...x, ...y);
    return { x, y, minV, maxV };
  }, [d?.validation_predictions, parityTarget]);

  const audit = d?.audit || {};
  const asTrained = audit?.as_trained || {};
  const current = audit?.current || {};

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            Model Governance, Diagnostics &amp; Whitebox Equations
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            {mill} route audit manifest, Heat_ID GroupShuffleSplit validation metrics, SHA-256 checksums, conformal coverage, and constitutive fits.
          </p>
        </div>
        {isFetching && (
          <span className="inline-flex items-center gap-1.5 text-xs font-mono text-[#64748B]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C81E1A]" />
            Loading governance manifest...
          </span>
        )}
      </div>

      {error && (
        <Callout tone="fail" title="Diagnostics Load Error">
          {(error as Error)?.message}
        </Callout>
      )}

      {isLoading && !d && (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Loading governance manifest &amp; validation metrics...
        </Card>
      )}

      {d && (
        <>
          {/* Data Governance Audit Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricTile
              label="Total / Holdout Heats"
              value={`${asTrained.heats_total ?? "—"} / ${asTrained.heats_holdout ?? "—"}`}
              sub="Zero-leakage GroupShuffleSplit"
            />
            <MetricTile
              label="Sanitised Table Rows"
              value={current.usable_rows?.toLocaleString() ?? "—"}
              sub={`${current.unique_heats?.toLocaleString() ?? "—"} unique heats`}
            />
            <MetricTile
              label="Cells Rescaled / Blanked"
              value={`${current.cells_rescaled ?? 0} / ${current.cells_blanked ?? 0}`}
              sub="Automated ETL sanitiser"
            />
            <MetricTile
              label="Registry Release"
              value={d.registry_version || "v2.1"}
              badge={<StatusPill tone="pass" label={`${d.registry_models?.length || 0} MODELS`} />}
            />
          </div>

          <SubTabs
            tabs={[
              { id: "leaderboard", label: "Leaderboard & 95% CI" },
              { id: "conformal", label: "Conformal Coverage & Registry" },
              { id: "parity", label: "Validation Parity Plot" },
              { id: "equations", label: "Constitutive Equations" },
              { id: "nlr", label: "NLR Whitebox Fits" },
              { id: "weights", label: "OLS / Ridge Weights" },
            ]}
            value={tab}
            onChange={setTab}
          />

          {/* Tab 1: Leaderboard & CI */}
          {tab === "leaderboard" && (
            <Card className="overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                  <thead>
                    <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                      <th className="py-2.5 px-4">Target</th>
                      <th className="py-2.5 px-3">Selected Model</th>
                      <th className="py-2.5 px-3 text-right">Val R²</th>
                      <th className="py-2.5 px-3 text-right">95% Boot CI (R²)</th>
                      <th className="py-2.5 px-3 text-right">Val RMSE</th>
                      <th className="py-2.5 px-3 text-right">Hit Rate</th>
                      <th className="py-2.5 px-4 text-right">Samples</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC]">
                    {(d.leaderboard || []).map((r: any) => {
                      const ci = ciMap[r.Target];
                      return (
                        <tr key={r.Target} className="hover:bg-[#F7F8FA]">
                          <td className="py-2.5 px-4 font-sans font-medium text-[#0F172A]">
                            <div>{r.Target_Name || r.Target}</div>
                            <div className="font-mono text-[10px] text-[#64748B]">{r.Target}</div>
                          </td>
                          <td className="py-2.5 px-3">{r.Final_Selected_Model}</td>
                          <td className="py-2.5 px-3 text-right font-semibold">{formatNum(r.Final_Val_R2, 4)}</td>
                          <td className="py-2.5 px-3 text-right text-[#475569]">
                            {ci ? `[${formatNum(ci.R2_95_CI_Low, 3)}, ${formatNum(ci.R2_95_CI_High, 3)}]` : "—"}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {formatNum(r.Final_Val_RMSE, 2)} {r.Unit}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {r.Val_HitRate_20MPa != null ? `${formatNum(r.Val_HitRate_20MPa, 1)}%` : "—"}
                          </td>
                          <td className="py-2.5 px-4 text-right">{r.Samples?.toLocaleString?.() ?? r.Samples}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {/* Tab 2: Conformal & SHA-256 Registry */}
          {tab === "conformal" && (
            <div className="space-y-5">
              <SectionLabel>Adaptive Conformal Prediction Calibration</SectionLabel>
              <Card className="overflow-hidden">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                    <thead>
                      <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                        <th className="py-2 px-4">Target</th>
                        <th className="py-2 px-3">Champion</th>
                        <th className="py-2 px-3 text-right">±95% Half-Width</th>
                        <th className="py-2 px-3 text-right">95% Empirical Cov.</th>
                        <th className="py-2 px-3 text-right">Naive Width</th>
                        <th className="py-2 px-4 text-right">Naive Cov.</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E6EC]">
                      {(d.conformal || []).map((c: any) => (
                        <tr key={c.Target} className="hover:bg-[#F7F8FA]">
                          <td className="py-2 px-4 font-semibold">{c.Target} ({c.Unit})</td>
                          <td className="py-2 px-3">{c.Champion_Family}</td>
                          <td className="py-2 px-3 text-right">±{formatNum(c.Conformal_Half_Width_95, 2)}</td>
                          <td className="py-2 px-3 text-right font-semibold text-[#15803D]">
                            {formatNum(c.Coverage_95_Pct, 1)}%
                          </td>
                          <td className="py-2 px-3 text-right text-[#64748B]">±{formatNum(c.Old_Naive_Half_Width, 2)}</td>
                          <td className="py-2 px-4 text-right text-[#64748B]">
                            {formatNum(c.Old_Naive_Coverage_Pct, 1)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>

              <SectionLabel>
                <ShieldCheck className="w-3.5 h-3.5" />
                Artifact Integrity Registry (SHA-256)
              </SectionLabel>
              <Card className="overflow-hidden">
                <div className="overflow-x-auto max-h-80">
                  <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                    <thead className="sticky top-0 bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                      <tr>
                        <th className="py-2 px-4">Model ID</th>
                        <th className="py-2 px-3">Target</th>
                        <th className="py-2 px-3">Family</th>
                        <th className="py-2 px-3 text-right">Val R²</th>
                        <th className="py-2 px-4">SHA-256 Digest</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E6EC]">
                      {(d.registry_models || []).map((m: any) => (
                        <tr key={m.model_id}>
                          <td className="py-2 px-4 font-medium">{m.model_id}</td>
                          <td className="py-2 px-3">{m.target}</td>
                          <td className="py-2 px-3">{m.family}</td>
                          <td className="py-2 px-3 text-right">{formatNum(m.val_r2, 4)}</td>
                          <td className="py-2 px-4 text-[11px] text-[#475569]">{String(m.sha256).slice(0, 24)}…</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </div>
          )}

          {/* Tab 3: Validation Parity */}
          {tab === "parity" && (
            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <label htmlFor="parity-target-select" className="text-xs font-medium text-[#475569]">
                  Inspect Target:
                </label>
                <select
                  id="parity-target-select"
                  value={parityTarget}
                  onChange={(e) => setParityTarget(e.target.value)}
                  className={cn(selectCls, "w-56 min-h-9 sm:min-h-0 sm:h-8 text-xs")}
                >
                  {parityTargets.map((t) => (
                    <option key={t} value={t}>
                      {d.target_labels?.[t]?.label || t} ({t})
                    </option>
                  ))}
                </select>
              </div>
              {paritySeries ? (
                <PlotlyChart
                  height={440}
                  data={[
                    {
                      type: "scatter",
                      mode: "markers",
                      x: paritySeries.x,
                      y: paritySeries.y,
                      marker: { size: 5, color: "#1D4ED8", opacity: 0.55 },
                      name: "Held-Out Test Heats",
                    },
                    {
                      type: "scatter",
                      mode: "lines",
                      x: [paritySeries.minV, paritySeries.maxV],
                      y: [paritySeries.minV, paritySeries.maxV],
                      line: { color: "#C81E1A", width: 2, dash: "dash" },
                      name: "1:1 Parity",
                    },
                  ]}
                  layout={{
                    title: { text: `${parityTarget} Held-Out Parity`, font: { size: 13 } },
                    xaxis: { title: `Measured ${parityTarget}` },
                    yaxis: { title: `Predicted ${parityTarget}` },
                  }}
                />
              ) : (
                <div className="py-6 text-xs text-[#64748B]">No parity points available for this target.</div>
              )}
            </div>
          )}

          {/* Tab 4: Constitutive Equations */}
          {tab === "equations" && (
            <div className="space-y-3">
              {CONSTITUTIVE_EQUATIONS.map((eq) => (
                <Card key={eq.name} className="p-4">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#475569] mb-2">
                    {eq.name}
                  </div>
                  <KatexFormula tex={eq.tex} />
                </Card>
              ))}
            </div>
          )}

          {/* Tab 5: NLR Physics Fits */}
          {tab === "nlr" && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {Object.entries<any>(d.nlr_models || {}).map(([t, spec]) => (
                <Card key={t} className="p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold text-[#0F172A]">
                      {d.target_labels?.[t]?.label || t} ({t})
                    </span>
                    <StatusPill tone="info" label={`R² ${formatNum(spec.r2, 3)}`} />
                  </div>
                  <div className="font-mono text-xs text-[#475569]">
                    Intercept: <strong className="text-[#0F172A]">{formatNum(spec.intercept, 3)}</strong>
                  </div>
                  <div className="overflow-x-auto border border-[#E2E6EC] rounded">
                    <table className="w-full text-left text-[11px] font-mono border-collapse">
                      <tbody className="divide-y divide-[#E2E6EC]">
                        {Object.entries<any>(spec.terms || {}).map(([term, val]) => (
                          <tr key={term}>
                            <td className="py-1 px-2.5 text-[#475569]">{term}</td>
                            <td className="py-1 px-2.5 text-right font-semibold">
                              {typeof val === "number" ? formatNum(val, 4) : JSON.stringify(val)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              ))}
            </div>
          )}

          {/* Tab 6: OLS / Ridge Weights */}
          {tab === "weights" && (
            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <Stethoscope className="w-4 h-4 text-[#C81E1A]" />
                <label htmlFor="weight-target-select" className="text-xs font-medium text-[#475569]">
                  Linear Family Target:
                </label>
                <select
                  id="weight-target-select"
                  value={weightTarget}
                  onChange={(e) => setWeightTarget(e.target.value)}
                  className={cn(selectCls, "w-56 min-h-9 sm:min-h-0 sm:h-8 text-xs")}
                >
                  {linearTargets.map((t) => (
                    <option key={t} value={t}>
                      {d.target_labels?.[t]?.label || t} ({t})
                    </option>
                  ))}
                </select>
              </div>
              {topWeights.length > 0 && (
                <PlotlyChart
                  height={440}
                  data={[
                    {
                      type: "bar",
                      orientation: "h",
                      x: topWeights.map((w) => w.coef),
                      y: topWeights.map((w) => w.feature),
                      marker: {
                        color: topWeights.map((w) => (w.coef >= 0 ? "#1D4ED8" : "#C81E1A")),
                      },
                    },
                  ]}
                  layout={{
                    title: { text: `${weightTarget} Top OLS Coefficients (+/-)`, font: { size: 13 } },
                    margin: { l: 190, r: 20, t: 36, b: 40 },
                    xaxis: { title: "Coefficient Weight" },
                  }}
                />
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

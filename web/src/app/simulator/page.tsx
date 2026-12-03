"use client";

import React, { useMemo, useState } from "react";
import { Pin, PinOff, Download, ChevronDown, Sparkles, Loader2 } from "lucide-react";
import { useScheduleStore } from "@/store/scheduleStore";
import { useDebouncedPredict } from "@/hooks/useDebouncedPredict";
import { useMillSchema } from "@/hooks/useMillSchema";
import { computeClientPhysicsPreview } from "@/lib/physics-preview";
import { apiDownloadPost } from "@/lib/api-client";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import {
  Button,
  Callout,
  Card,
  MetricTile,
  SectionLabel,
  StatusPill,
} from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

const ALSO_FIT_OPTIONS = [
  "XGBoost",
  "LightGBM",
  "CatBoost",
  "Ensemble (.joblib)",
  "NLR",
  "Ridge",
  "OLS",
];

export default function SimulatorPage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedules = useScheduleStore((s) => s.schedules);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);
  const pinned = useScheduleStore((s) => s.pinnedBaseline[s.mill]);
  const pinBaseline = useScheduleStore((s) => s.pinBaseline);
  const clearBaseline = useScheduleStore((s) => s.clearBaseline);

  const [alsoFit, setAlsoFit] = useState<string[]>([]);
  const [shapOpen, setShapOpen] = useState(false);
  const [shapTarget, setShapTarget] = useState<string>("");
  const [downloadingCard, setDownloadingCard] = useState(false);
  const [setupCardError, setSetupCardError] = useState<string | null>(null);

  const { data: schema } = useMillSchema(mill);
  const effectiveTarget =
    shapTarget && schema?.target_labels?.[shapTarget]
      ? shapTarget
      : mill === "Plate"
      ? "TS_BN"
      : "TS_BN";

  const { data: predictData, isFetching, error } = useDebouncedPredict(
    alsoFit,
    shapOpen,
    effectiveTarget
  );

  // Compute instant 0ms physics preview while server prediction updates
  const effectiveRaw = useMemo(
    () => getEffectiveRaw(mill),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [mill, schedules, postLaminarAuto, deliveryCondition]
  );
  const clientPreview = useMemo(
    () => computeClientPhysicsPreview(mill, effectiveRaw),
    [mill, effectiveRaw]
  );

  const ind = predictData?.physical_indicators ?? {
    sigma_ss: clientPreview.sigma_ss,
    ce_iiw: clientPreview.ce_iiw,
    pcm: clientPreview.pcm,
    ar3: clientPreview.ar3,
    ar1: clientPreview.ar1,
    cooling_rate: 0,
    true_strain: clientPreview.true_strain,
  };

  const targetGroups = useMemo(
    () => predictData?.target_groups ?? schema?.target_groups ?? [],
    [predictData?.target_groups, schema?.target_groups]
  );
  const preds = useMemo(
    () => predictData?.predictions ?? {},
    [predictData?.predictions]
  );

  const toggleAlsoFit = (opt: string) => {
    setAlsoFit((prev) => (prev.includes(opt) ? prev.filter((x) => x !== opt) : [...prev, opt]));
  };

  const handlePin = () => {
    if (!predictData) return;
    pinBaseline(mill, {
      raw: { ...effectiveRaw },
      preds: predictData.predictions,
      ind: predictData.physical_indicators,
      engine: predictData.engine,
      pinnedAt: new Date().toLocaleTimeString(),
    });
  };

  const handleDownloadSetupCard = async () => {
    setSetupCardError(null);
    setDownloadingCard(true);
    try {
      await apiDownloadPost(
        "/setup-card/html",
        { mill, raw: effectiveRaw, engine },
        `${mill.toLowerCase()}_mill_setup_card.html`
      );
    } catch (err: any) {
      setSetupCardError(err?.message || "Failed to generate setup card");
    } finally {
      setDownloadingCard(false);
    }
  };

  // TreeSHAP charts data
  const shapCharts = useMemo(() => {
    const shap = predictData?.shap;
    if (!shap || shap.error || !shap.features) return null;
    const groupedEntries = Object.entries(shap.grouped || {}).sort(
      (a, b) => Math.abs(b[1]) - Math.abs(a[1])
    );
    const featEntries = Object.entries(shap.features)
      .filter(([, v]) => Math.abs(v) > 1e-4)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 12)
      .reverse();
    return { shap, groupedEntries, featEntries };
  }, [predictData?.shap]);

  const allTargets = useMemo(() => {
    const list: { key: string; label: string }[] = [];
    for (const grp of targetGroups) {
      for (const k of grp.keys) {
        const lbl = schema?.target_labels?.[k]?.label || preds[k]?.name || k;
        list.push({ key: k, label: lbl });
      }
    }
    return list;
  }, [targetGroups, schema?.target_labels, preds]);

  return (
    <div className="space-y-5">
      {/* Header row */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            {mill === "Plate" ? "Heavy Plate" : "Steckel Mill HRC"} Mechanical Property Simulator
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Live multi-target scoring with adaptive CQR 95% confidence bounds and physical metallurgy indicators.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {isFetching && (
            <span className="inline-flex items-center gap-1.5 text-xs font-mono text-[#64748B] px-2">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C81E1A]" />
              Scoring
            </span>
          )}
          {pinned ? (
            <Button variant="secondary" size="sm" onClick={() => clearBaseline(mill)}>
              <PinOff className="w-3.5 h-3.5" />
              Unpin Baseline
            </Button>
          ) : (
            <Button variant="secondary" size="sm" onClick={handlePin} disabled={!predictData}>
              <Pin className="w-3.5 h-3.5" />
              Pin Schedule A
            </Button>
          )}
          <Button
            variant="primary"
            size="sm"
            onClick={handleDownloadSetupCard}
            disabled={downloadingCard}
          >
            <Download className="w-3.5 h-3.5" />
            {downloadingCard ? "Preparing..." : "Mill Setup Card"}
          </Button>
        </div>
      </div>

      {/* Notices & OOD alerts */}
      {error && (
        <Callout tone="fail" title="Prediction Error">
          {error}
        </Callout>
      )}

      {setupCardError && (
        <Callout tone="fail" title="Setup Card Export Failed">
          {setupCardError}
        </Callout>
      )}

      {predictData && predictData.ood_warnings?.length > 0 && (
        <Callout tone="warn" title="Outside Training Domain (P01–P99)">
          <div className="flex flex-wrap gap-1.5 mt-1">
            {predictData.ood_warnings.map((w) => (
              <span
                key={w.param}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-white border border-[#FDE68A] font-mono text-[11px] text-[#B45309]"
              >
                {w.param}: {formatNum(w.val, 3)} ({w.direction}{" "}
                {formatNum(w.bound ?? (w.direction?.startsWith("below") ? w.p01 : w.p99), 3)})
              </span>
            ))}
          </div>
        </Callout>
      )}

      {predictData?.domain_notices?.map((msg, i) => {
        const match = msg.match(/^\*\*(.+?)\*\*:\s*(.*)$/);
        return (
          <Callout key={i} tone="info" title={match ? match[1] : undefined}>
            {match ? match[2] : msg.replace(/\*\*/g, "")}
          </Callout>
        );
      })}

      {/* Derived Physics Strip (0ms instant preview + server confirmed) */}
      <div>
        <SectionLabel>Derived Metallurgical Indicators</SectionLabel>
        <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5 gap-3">
          <MetricTile
            label="Pickering σ_ss"
            value={`${formatNum(ind.sigma_ss, 1)} MPa`}
            sub="Solid solution"
          />
          <MetricTile
            label="CE (IIW)"
            value={formatNum(ind.ce_iiw, 3)}
            sub={`Pcm ${formatNum(ind.pcm, 3)}`}
          />
          <MetricTile
            label="Ar3 / Ar1"
            value={`${formatNum(ind.ar3, 0)} / ${formatNum(ind.ar1, 0)} °C`}
            sub={`Boratto Tnr ${formatNum(clientPreview.tnr, 0)} °C`}
          />
          <MetricTile
            label="True Strain ε"
            value={formatNum(ind.true_strain, 2)}
            sub={`CR ${formatNum(ind.cooling_rate, 1)} °C/mm`}
          />
          <MetricTile
            label="CQR Multiplier"
            value={predictData ? `${formatNum(predictData.conformal_multiplier, 2)}×` : "—"}
            sub={
              predictData?.conformal_reason
                ? predictData.conformal_reason.slice(0, 32)
                : mill === "Plate"
                ? `Route ${clientPreview.route}`
                : "Steckel coil"
            }
          />
        </div>
      </div>

      {/* Schedule A vs B Pinning Delta Card */}
      {pinned && predictData && (
        <Card className="p-3.5 border-l-[3px] border-l-[#1E40AF]">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div className="flex items-center gap-2">
              <StatusPill tone="info" label="A/B COMPARE" />
              <span className="text-xs font-medium text-[#0F172A]">
                Current Schedule vs Pinned Baseline ({pinned.pinnedAt}, {pinned.engine})
              </span>
            </div>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono tabular-nums">
            {["YS_BN", "TS_BN", "EL_BN", "CVN_0C"].map((k) => {
              const cur = preds[k]?.pred;
              const base = pinned.preds[k]?.pred;
              if (cur == null || base == null) return null;
              const diff = cur - base;
              const label = schema?.target_labels?.[k]?.label || k;
              const unit = preds[k]?.unit || "";
              return (
                <div key={k} className="p-2 rounded bg-[#F7F8FA] border border-[#E2E6EC]">
                  <div className="text-[11px] text-[#64748B] font-sans truncate">{label}</div>
                  <div className="flex items-baseline gap-1.5 mt-0.5">
                    <span className="font-semibold text-[#0F172A]">
                      {formatNum(cur, 1)} {unit}
                    </span>
                    <span
                      className={cn(
                        "text-[11px] font-semibold",
                        diff > 0.05
                          ? "text-[#15803D]"
                          : diff < -0.05
                          ? "text-[#7F1D1D]"
                          : "text-[#64748B]"
                      )}
                    >
                      ({diff >= 0 ? "+" : ""}
                      {formatNum(diff, 1)})
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </Card>
      )}

      {/* Also-Fit Multi-Engine Selector */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-[#64748B]">
          Also fit:
        </span>
        {ALSO_FIT_OPTIONS.map((opt) => {
          const active = alsoFit.includes(opt);
          return (
            <button
              key={opt}
              type="button"
              onClick={() => toggleAlsoFit(opt)}
              className={cn(
                "px-2.5 py-1 rounded text-xs font-medium border transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                active
                  ? "bg-[#C81E1A] text-white border-[#C81E1A]"
                  : "bg-white text-[#475569] border-[#CBD5E1] hover:bg-[#F1F3F6]"
              )}
            >
              {opt}
            </button>
          );
        })}
      </div>

      {/* Grouped Mechanical Predictions Table */}
      <div className="space-y-4">
        <SectionLabel>Predicted Mechanical Properties</SectionLabel>
        {!predictData && isFetching && !targetGroups.length && (
          <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
            Scoring {mill} schedule on Modal compute...
          </Card>
        )}
        {targetGroups.map((grp) => (
          <Card key={grp.group} className="overflow-hidden">
            {isFetching && <div className="grp-indeterminate" aria-hidden="true" />}
            <div className="px-4 py-2.5 bg-[#F7F8FA] border-b border-[#E2E6EC] flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
                {grp.group}
              </span>
              <span className="font-mono text-[11px] text-[#64748B]">{engine}</span>
            </div>
            <div
              className={cn(
                "overflow-x-auto transition-opacity duration-150",
                isFetching && predictData && "opacity-60"
              )}
            >
              <table className="w-full text-left border-collapse text-sm">
                <thead>
                  <tr className="border-b border-[#E2E6EC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                    <th className="py-2.5 px-4">Target</th>
                    <th className="py-2.5 px-3 text-right">Predicted</th>
                    <th className="py-2.5 px-3 text-right">Adaptive 95% CQR</th>
                    <th className="py-2.5 px-3 text-right">Model R²</th>
                    {alsoFit.map((af) => (
                      <th key={af} className="py-2.5 px-3 text-right">
                        {af}
                      </th>
                    ))}
                    <th className="py-2.5 px-4">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E6EC]">
                  {grp.keys.map((k) => {
                    const p = preds[k];
                    const meta = schema?.target_labels?.[k];
                    const lo = p?.scaled_ci_low ?? p?.ci_low;
                    const hi = p?.scaled_ci_high ?? p?.ci_high;
                    return (
                      <tr key={k} className="hover:bg-[#F7F8FA]">
                        <td className="py-2.5 px-4 font-medium text-[#0F172A]">
                          <div>{p?.name || meta?.label || k}</div>
                          <div className="font-mono text-[11px] text-[#64748B]">{k}</div>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono font-semibold text-[#0F172A] tabular-nums whitespace-nowrap">
                          {p?.pred != null
                            ? `${formatNum(p.pred, 1)} ${p.unit || meta?.unit || ""}`
                            : "—"}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-xs text-[#475569] tabular-nums whitespace-nowrap">
                          {lo != null && hi != null
                            ? `${formatNum(lo, 1)} – ${formatNum(hi, 1)}`
                            : "—"}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-xs text-[#475569] tabular-nums">
                          {p?.r2 != null ? formatNum(p.r2, 3) : p?.family || "—"}
                        </td>
                        {alsoFit.map((af) => {
                          const ap = predictData?.also_fit_predictions?.[af]?.[k];
                          return (
                            <td
                              key={af}
                              className="py-2.5 px-3 text-right font-mono text-xs text-[#1E40AF] tabular-nums whitespace-nowrap"
                            >
                              {ap?.pred != null ? formatNum(ap.pred, 1) : "—"}
                            </td>
                          );
                        })}
                        <td className="py-2.5 px-4 text-xs text-[#475569]">
                          {p?.note ? (
                            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#EFF6FF] text-[#1E40AF] border border-[#BFDBFE] font-mono text-[10px]">
                              {p.note}
                            </span>
                          ) : p?.family ? (
                            <span className="font-mono text-[11px] text-[#64748B]">
                              {p.family}
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        ))}
      </div>

      {/* Collapsible TreeSHAP Attribution */}
      <div className="border border-[#E2E6EC] rounded-lg bg-white overflow-hidden">
        <button
          type="button"
          onClick={() => setShapOpen((o) => !o)}
          className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-[#F7F8FA] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#C81E1A]"
          aria-expanded={shapOpen}
        >
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[#C81E1A]" />
            <span className="text-sm font-semibold text-[#0F172A]">
              TreeSHAP Feature Attribution (Local Schedule Explanation)
            </span>
          </div>
          <ChevronDown
            className={cn(
              "w-4 h-4 text-[#64748B] transition-transform duration-150",
              shapOpen && "rotate-180"
            )}
          />
        </button>

        {shapOpen && (
          <div className="p-4 border-t border-[#E2E6EC] space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <label htmlFor="shap-target-select" className="text-xs font-medium text-[#475569]">
                  Explain Target:
                </label>
                <select
                  id="shap-target-select"
                  value={effectiveTarget}
                  onChange={(e) => setShapTarget(e.target.value)}
                  className="min-h-9 sm:min-h-0 sm:h-8 px-2.5 text-xs bg-white border border-[#CBD5E1] rounded-md cursor-pointer focus:outline-none focus:border-[#C81E1A] focus-visible:ring-2 focus-visible:ring-[#C81E1A]"
                >
                  {allTargets.map((t) => (
                    <option key={t.key} value={t.key}>
                      {t.label} ({t.key})
                    </option>
                  ))}
                </select>
              </div>
              {shapCharts?.shap && (
                <div className="text-xs font-mono text-[#475569] tabular-nums">
                  Base E[f(x)] ={" "}
                  <strong className="text-[#0F172A]">{formatNum(shapCharts.shap.base_val, 1)}</strong>
                  {" → "}
                  f(x) ={" "}
                  <strong className="text-[#0F172A]">{formatNum(shapCharts.shap.pred_val, 1)}</strong>{" "}
                  ({shapCharts.shap.family})
                </div>
              )}
            </div>

            {predictData?.shap?.error ? (
              <Callout tone="warn">{predictData.shap.error}</Callout>
            ) : shapCharts ? (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {/* 4-bucket grouped contribution */}
                <PlotlyChart
                  height={320}
                  data={[
                    {
                      type: "bar",
                      orientation: "h",
                      x: shapCharts.groupedEntries.map(([, v]) => v),
                      y: shapCharts.groupedEntries.map(([k]) => k),
                      marker: {
                        color: shapCharts.groupedEntries.map(([, v]) =>
                          v >= 0 ? "#1D4ED8" : "#C81E1A"
                        ),
                      },
                    },
                  ]}
                  layout={{
                    title: { text: "4-Bucket Attribution Group Sum", font: { size: 13 } },
                    margin: { l: 130, r: 20, t: 36, b: 40 },
                    xaxis: { title: "SHAP Contribution" },
                  }}
                />
                {/* Top feature drivers */}
                <PlotlyChart
                  height={320}
                  data={[
                    {
                      type: "bar",
                      orientation: "h",
                      x: shapCharts.featEntries.map(([, v]) => v),
                      y: shapCharts.featEntries.map(
                        ([k]) => schema?.feature_labels?.[k] || k
                      ),
                      marker: {
                        color: shapCharts.featEntries.map(([, v]) =>
                          v >= 0 ? "#1D4ED8" : "#C81E1A"
                        ),
                      },
                    },
                  ]}
                  layout={{
                    title: { text: "Top Feature Drivers (+/-)", font: { size: 13 } },
                    margin: { l: 165, r: 20, t: 36, b: 40 },
                    xaxis: { title: "SHAP Contribution" },
                  }}
                />
              </div>
            ) : (
              <div className="text-xs font-mono text-[#64748B] py-4">
                Computing TreeSHAP attribution...
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

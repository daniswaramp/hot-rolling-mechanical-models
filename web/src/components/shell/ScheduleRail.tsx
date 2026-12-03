"use client";

import React, { useMemo, useState } from "react";
import { RotateCcw, BarChart3, CheckCircle2, Info, X } from "lucide-react";
import { useScheduleStore } from "@/store/scheduleStore";
import { useGradeTemplates, useMillSchema } from "@/hooks/useMillSchema";
import { computeClientPhysicsPreview } from "@/lib/physics-preview";
import { apiGet, apiPost } from "@/lib/api-client";
import { Accordion, Button, Callout, ModalDialog, StatusPill, inputCls, selectCls } from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";
import type { SpecField } from "@/lib/types";

export function ScheduleRail() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedules = useScheduleStore((s) => s.schedules);
  const gradeTemplate = useScheduleStore((s) => s.gradeTemplate);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const setEngine = useScheduleStore((s) => s.setEngine);
  const setGradeTemplate = useScheduleStore((s) => s.setGradeTemplate);
  const setField = useScheduleStore((s) => s.setField);
  const applyGradeChemistry = useScheduleStore((s) => s.applyGradeChemistry);
  const setPostLaminarAuto = useScheduleStore((s) => s.setPostLaminarAuto);
  const setDeliveryCondition = useScheduleStore((s) => s.setDeliveryCondition);
  const resetSchedule = useScheduleStore((s) => s.resetSchedule);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);
  const setMobileRailOpen = useScheduleStore((s) => s.setMobileRailOpen);

  const { data: schema } = useMillSchema(mill);
  const { data: gradesData } = useGradeTemplates();

  const [clippedNotice, setClippedNotice] = useState<string[]>([]);
  const [statsOpen, setStatsOpen] = useState(false);
  const [statsKey, setStatsKey] = useState<string>("Plate_T_mm");
  const [statsData, setStatsData] = useState<any>(null);
  const [statsLoading, setStatsLoading] = useState(false);

  const [healthOpen, setHealthOpen] = useState(false);
  const [healthData, setHealthData] = useState<any>(null);
  const [healthLoading, setHealthLoading] = useState(false);

  const currentRaw = schedules[mill];
  const effectiveRaw = getEffectiveRaw(mill);
  const preview = useMemo(() => computeClientPhysicsPreview(mill, effectiveRaw), [mill, effectiveRaw]);

  const groupedSpecs = useMemo(() => {
    const specs = schema?.specs || [];
    const groups: { name: string; fields: SpecField[] }[] = [];
    const seen: Record<string, SpecField[]> = {};
    for (const sp of specs) {
      if (!seen[sp.group]) {
        seen[sp.group] = [];
        groups.push({ name: sp.group, fields: seen[sp.group] });
      }
      seen[sp.group].push(sp);
    }
    return groups;
  }, [schema]);

  const fieldBoundsMap = useMemo(() => {
    const map: Record<string, [number, number]> = {};
    for (const sp of schema?.specs || []) {
      map[sp.key] = [sp.min, sp.max];
    }
    return map;
  }, [schema]);

  const handleGradeChange = (name: string) => {
    if (!name || name === "Custom") {
      setGradeTemplate(mill, "Custom");
      setClippedNotice([]);
      return;
    }
    const g = gradesData?.grades.find((x) => x.name === name);
    if (!g) return;
    const clipped = applyGradeChemistry(mill, name, g.chemistry, fieldBoundsMap);
    setClippedNotice(clipped);
  };

  const openStats = async (key?: string) => {
    const targetKey = key || schema?.specs?.[0]?.key || (mill === "Plate" ? "Plate_T_mm" : "Coil_T_mm");
    setStatsKey(targetKey);
    setStatsOpen(true);
    setStatsLoading(true);
    try {
      const res = await apiPost<{ stats: any }>("/stats/variable", {
        mill,
        key: targetKey,
        raw: effectiveRaw,
      });
      setStatsData(res.stats);
    } catch {
      setStatsData(null);
    } finally {
      setStatsLoading(false);
    }
  };

  const runSelfTest = async () => {
    setHealthOpen(true);
    setHealthLoading(true);
    try {
      const res = await apiGet("/health?quick=false");
      setHealthData(res);
    } catch (e: any) {
      setHealthData({ error: e?.message || "Health check failed" });
    } finally {
      setHealthLoading(false);
    }
  };

  const engines = schema?.engines || [
    "Champion GBDT (Recommended)",
    "CatBoost",
    "XGBoost",
    "LightGBM",
    "Ensemble (.joblib)",
    "OLS / Linear",
  ];

  return (
    <div className="flex flex-col h-full bg-white">
      {/* Rail Header */}
      <div className="px-4 py-3 border-b border-[#E2E6EC] flex items-center justify-between">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
            {mill === "Plate" ? "Plate Schedule" : "Steckel HRC Schedule"}
          </div>
          <div className="text-[11px] font-mono text-[#64748B]">
            Build {schema?.build || "2026.1"}
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              resetSchedule(mill);
              setClippedNotice([]);
            }}
            className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium border border-[#CBD5E1] rounded text-[#475569] hover:text-[#0F172A] hover:bg-[#F1F3F6] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
            title="Reset to default heat schedule"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            onClick={() => setMobileRailOpen(false)}
            className="lg:hidden p-1 rounded text-[#64748B] hover:bg-[#F1F3F6] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
            aria-label="Close schedule rail"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto px-3.5 py-3 space-y-3">
        {/* Mobile engine selector */}
        <div className="md:hidden">
          <label
            htmlFor="rail-mobile-engine"
            className="block text-[11px] font-semibold uppercase tracking-wider text-[#64748B] mb-1"
          >
            Scoring Engine
          </label>
          <select
            id="rail-mobile-engine"
            value={engine}
            onChange={(e) => setEngine(e.target.value)}
            className={selectCls}
          >
            {engines.map((eng) => (
              <option key={eng} value={eng}>
                {eng}
              </option>
            ))}
          </select>
        </div>

        {/* Grade Template Loader */}
        <div className="p-2.5 rounded-md border border-[#E2E6EC] bg-[#F7F8FA] space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
              Grade Chemistry Preset
            </span>
            <span className="font-mono text-[11px] text-[#64748B]">
              {gradeTemplate[mill]}
            </span>
          </div>
          <select
            aria-label="Load grade chemistry template"
            value={gradeTemplate[mill]}
            onChange={(e) => handleGradeChange(e.target.value)}
            className={selectCls}
          >
            <option value="Custom">— Custom / Current —</option>
            {(gradesData?.grades || []).map((g) => (
              <option key={g.name} value={g.name}>
                {g.name}
              </option>
            ))}
          </select>
          {clippedNotice.length > 0 && (
            <div className="text-[11px] text-[#B45309] leading-snug">
              Clipped to valid range: {clippedNotice.join(", ")}
            </div>
          )}
        </div>

        {/* Live Boratto Tnr & Rolling Route */}
        <div className="p-2.5 rounded-md border border-[#E2E6EC] bg-white space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#475569]">Boratto Tnr</span>
            <span className="font-mono font-semibold text-[#0F172A] tabular-nums">
              {formatNum(preview.tnr, 1)} °C
            </span>
          </div>
          {mill === "Plate" && (
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#475569]">Inferred Route</span>
              <StatusPill
                tone={
                  preview.route === "TMCP"
                    ? "pass"
                    : preview.route === "CR"
                    ? "info"
                    : "neutral"
                }
                label={preview.route || "AR"}
              />
            </div>
          )}
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#475569]">CE(IIW) / Pcm</span>
            <span className="font-mono text-[#0F172A] tabular-nums">
              {formatNum(preview.ce_iiw, 3)} / {formatNum(preview.pcm, 3)}
            </span>
          </div>
        </div>

        {/* Plate Delivery Condition & Post-Laminar Auto */}
        {mill === "Plate" && (
          <div className="p-2.5 rounded-md border border-[#E2E6EC] bg-white space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
              Plate Delivery &amp; Cooling
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {[
                { id: "AR", label: "As-Rolled / TMCP" },
                { id: "N", label: "Normalized (+N)" },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setDeliveryCondition(opt.id as "AR" | "N")}
                  className={cn(
                    "px-2 py-1.5 text-[11px] font-medium rounded border transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                    deliveryCondition === opt.id
                      ? "bg-[#C81E1A] text-white border-[#C81E1A]"
                      : "bg-[#F7F8FA] text-[#475569] border-[#E2E6EC] hover:text-[#0F172A]"
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <label className="flex items-start gap-2 text-xs text-[#334155] cursor-pointer pt-1">
              <input
                type="checkbox"
                checked={postLaminarAuto}
                onChange={(e) => setPostLaminarAuto(e.target.checked)}
                className="mt-0.5 accent-[#C81E1A] cursor-pointer"
              />
              <span>
                Couple post-laminar temp to FRT − 176·headers/t
              </span>
            </label>
          </div>
        )}

        {/* Parameter Groups */}
        {groupedSpecs.map((grp, idx) => (
          <Accordion
            key={grp.name}
            title={<span className="text-xs font-semibold uppercase tracking-wide">{grp.name}</span>}
            badge={<span className="font-mono text-[11px] text-[#64748B]">{grp.fields.length}</span>}
            defaultOpen={idx < 2}
          >
            <div className="space-y-2.5 pt-1">
              {grp.fields.map((sp) => {
                const isPostLaminarDisabled =
                  mill === "Plate" && sp.key === "ACC_Temp_Post_Laminar" && postLaminarAuto;
                const val = isPostLaminarDisabled
                  ? effectiveRaw[sp.key]
                  : currentRaw[sp.key] ?? sp.default;
                const dom = schema?.applicability_domain?.[sp.key];
                const isOod =
                  dom?.p01 != null &&
                  dom?.p99 != null &&
                  Number.isFinite(Number(val)) &&
                  (Number(val) < dom.p01 || Number(val) > dom.p99);

                return (
                  <div key={sp.key} className="space-y-1">
                    <div className="flex items-center justify-between gap-1">
                      <label
                        htmlFor={`rail-${mill}-${sp.key}`}
                        className="text-[11px] font-medium text-[#334155] truncate"
                        title={`${sp.label} (${sp.key})`}
                      >
                        {sp.label}
                        {sp.unit ? <span className="text-[#64748B]"> ({sp.unit})</span> : null}
                      </label>
                      <div className="flex items-center gap-1 shrink-0">
                        {isOod && (
                          <span
                            title={`Outside P01–P99 (${dom?.p01?.toFixed(3)}–${dom?.p99?.toFixed(3)})`}
                            className="text-[10px] font-mono font-semibold text-[#B45309] bg-[#FFFBEB] px-1 rounded border border-[#FDE68A]"
                          >
                            OOD
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={() => openStats(sp.key)}
                          className="p-0.5 text-[#64748B] hover:text-[#0F172A] cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
                          title="Inspect training distribution"
                          aria-label={`Inspect training distribution for ${sp.label}`}
                        >
                          <BarChart3 className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                    <input
                      id={`rail-${mill}-${sp.key}`}
                      type="number"
                      step={sp.step}
                      min={sp.min}
                      max={sp.max}
                      disabled={isPostLaminarDisabled}
                      value={Number.isFinite(Number(val)) ? val : sp.default}
                      onChange={(e) => {
                        const parsed = parseFloat(e.target.value);
                        if (Number.isFinite(parsed)) {
                          setField(mill, sp.key, parsed);
                        }
                      }}
                      className={cn(
                        inputCls,
                        "min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs tabular-nums",
                        isPostLaminarDisabled && "bg-[#F1F3F6] text-[#64748B]",
                        isOod && "border-[#B45309]"
                      )}
                    />
                  </div>
                );
              })}
            </div>
          </Accordion>
        ))}

        {/* Footer actions */}
        <div className="pt-1 pb-4 flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            className="flex-1 text-xs"
            onClick={() => openStats()}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            Training Stats
          </Button>
          <Button
            variant="secondary"
            size="sm"
            className="flex-1 text-xs"
            onClick={runSelfTest}
          >
            <CheckCircle2 className="w-3.5 h-3.5" />
            Self-Test
          </Button>
        </div>
      </div>

      {/* Training Stats Popover Modal */}
      <ModalDialog
        open={statsOpen}
        onClose={() => setStatsOpen(false)}
        title={`Training Envelope — ${mill} Route`}
      >
        <div className="space-y-3">
          <select
            aria-label="Select parameter for training distribution"
            value={statsKey}
            onChange={(e) => openStats(e.target.value)}
            className={selectCls}
          >
            {(schema?.specs || []).map((sp) => (
              <option key={sp.key} value={sp.key}>
                {sp.label} ({sp.key})
              </option>
            ))}
          </select>

          {statsLoading ? (
            <div className="py-6 text-xs text-[#64748B] font-mono">Loading quantile summary...</div>
          ) : statsData ? (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono tabular-nums">
              {[
                ["Rows", statsData.rows],
                ["Band", statsData.band],
                ["Min", formatNum(statsData.min, 3)],
                ["Q1 (25%)", formatNum(statsData.q1, 3)],
                ["Median", formatNum(statsData.median, 3)],
                ["Mean", formatNum(statsData.mean, 3)],
                ["Q3 (75%)", formatNum(statsData.q3, 3)],
                ["Max", formatNum(statsData.max, 3)],
              ].map(([k, v]) => (
                <div key={String(k)} className="p-2.5 rounded border border-[#E2E6EC] bg-[#F7F8FA]">
                  <div className="text-[10px] text-[#64748B] uppercase">{k}</div>
                  <div className="text-sm font-semibold text-[#0F172A] mt-0.5">{v ?? "—"}</div>
                </div>
              ))}
            </div>
          ) : (
            <Callout tone="info">No training distribution summary available for this parameter.</Callout>
          )}
        </div>
      </ModalDialog>

      {/* Self-Test Modal */}
      <ModalDialog
        open={healthOpen}
        onClose={() => setHealthOpen(false)}
        title="Backend Build & Smoke Self-Test"
      >
        {healthLoading ? (
          <div className="py-6 text-xs text-[#64748B] font-mono">
            Running full Plate + HRC inference smoke check...
          </div>
        ) : healthData?.error ? (
          <Callout tone="fail" title="Health Check Failed">
            {healthData.error}
          </Callout>
        ) : healthData ? (
          <div className="space-y-3 text-xs">
            <div className="flex items-center gap-2">
              <StatusPill tone="pass" label={String(healthData.status || "ok")} />
              <span className="font-mono text-[#64748B]">Build {healthData.build}</span>
            </div>
            <pre className="p-3 rounded bg-[#F7F8FA] border border-[#E2E6EC] font-mono text-[11px] overflow-x-auto">
              {JSON.stringify(healthData, null, 2)}
            </pre>
          </div>
        ) : (
          <div className="flex items-center gap-2 text-xs text-[#64748B]">
            <Info className="w-4 h-4" /> Click Self-Test to inspect backend state.
          </div>
        )}
      </ModalDialog>
    </div>
  );
}

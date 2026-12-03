"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Search, Flame, Loader2 } from "lucide-react";
import { apiGet, apiPost } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import {
  Callout,
  Card,
  SectionLabel,
  StatusPill,
  verdictToTone,
  inputCls,
  selectCls,
} from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

interface SpecOption {
  label: string;
  spec: string;
  grade: string;
}

export default function SpecCheckPage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedules = useScheduleStore((s) => s.schedules);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);

  const gaugeKey = mill === "Plate" ? "Plate_T_mm" : "Coil_T_mm";
  const scheduleThickness = Number(schedules[mill]?.[gaugeKey] ?? (mill === "Plate" ? 16 : 6));

  const [search, setSearch] = useState("");
  const [selectedLabel, setSelectedLabel] = useState("");
  const [thicknessOverride, setThicknessOverride] = useState<number | null>(null);
  const [charpyTemp, setCharpyTemp] = useState<number>(-10);
  const [charpyDir, setCharpyDir] = useState<"TR" | "LG">("TR");

  const effectiveThickness = thicknessOverride ?? scheduleThickness;
  const effectiveRaw = useMemo(
    () => getEffectiveRaw(mill),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [mill, schedules, postLaminarAuto, deliveryCondition]
  );

  const { data: specsData, isLoading: specsLoading, error: specsError } = useQuery<{
    available: boolean;
    options: SpecOption[];
    specs: string[];
  }>({
    queryKey: ["specs-catalog"],
    queryFn: () => apiGet("/specs"),
    staleTime: 30 * 60_000,
  });

  const filteredOptions = useMemo(() => {
    const opts = specsData?.options || [];
    const q = search.trim().toLowerCase();
    const list = q ? opts.filter((o) => o.label.toLowerCase().includes(q)) : opts;
    return list.slice(0, 250);
  }, [specsData?.options, search]);

  useEffect(() => {
    if (!selectedLabel && filteredOptions.length > 0) {
      const def =
        filteredOptions.find((o) => o.label.includes("ASTM A 572") && o.grade === "50") ||
        filteredOptions.find((o) => o.label.includes("SS 400")) ||
        filteredOptions[0];
      if (def) setSelectedLabel(def.label);
    }
  }, [filteredOptions, selectedLabel]);

  const activeOption = useMemo(
    () => (specsData?.options || []).find((o) => o.label === selectedLabel) || filteredOptions[0],
    [specsData?.options, filteredOptions, selectedLabel]
  );

  const { data: checkRes, isFetching, isLoading: checkLoading, error: checkError } = useQuery<any>({
    queryKey: ["spec-check", mill, engine, activeOption?.spec, activeOption?.grade, effectiveThickness, effectiveRaw],
    enabled: Boolean(activeOption?.spec && activeOption?.grade),
    queryFn: () =>
      apiPost("/spec-check", {
        mill,
        spec: activeOption!.spec,
        grade: activeOption!.grade,
        thickness: effectiveThickness,
        raw: effectiveRaw,
        engine,
      }),
  });

  const { data: charpyProbe } = useQuery<{ result: any }>({
    queryKey: ["charpy-dbtt", checkRes?.predictions, charpyTemp, charpyDir],
    enabled: mill === "Plate" && Boolean(checkRes?.predictions),
    queryFn: () =>
      apiPost("/charpy/dbtt", {
        predictions: checkRes.predictions,
        temperature: charpyTemp,
        direction: charpyDir,
      }),
  });

  const gauge = checkRes?.gauge;
  const chem = checkRes?.chemistry;
  const mech = checkRes?.mechanical;

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            GRP Specification &amp; Grade Compliance Checker
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Evaluates current {mill} schedule against GRP standard tiers (thickness, chemistry, mechanical &amp; Charpy).
          </p>
        </div>
        {isFetching && (
          <span className="inline-flex items-center gap-1.5 text-xs font-mono text-[#64748B]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C81E1A]" />
            Evaluating...
          </span>
        )}
      </div>

      {/* Selector Bar */}
      <Card className="p-4">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-4">
            <label htmlFor="spec-filter-input" className="block text-xs font-medium text-[#334155] mb-1">
              Filter Standard / Grade
            </label>
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-2.5 top-2.5" />
              <input
                id="spec-filter-input"
                type="text"
                placeholder="e.g. ASTM A 572, JIS G 3101, EN 10025..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className={cn(inputCls, "pl-8")}
              />
            </div>
          </div>

          <div className="md:col-span-5">
            <label htmlFor="spec-select" className="block text-xs font-medium text-[#334155] mb-1">
              Specification &amp; Grade ({filteredOptions.length} shown)
            </label>
            <select
              id="spec-select"
              value={activeOption?.label || ""}
              onChange={(e) => setSelectedLabel(e.target.value)}
              disabled={specsLoading}
              className={selectCls}
            >
              {filteredOptions.map((o) => (
                <option key={o.label} value={o.label}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-3">
            <div className="flex items-center justify-between mb-1">
              <label htmlFor="spec-thickness-input" className="text-xs font-medium text-[#334155]">
                Target Thickness (mm)
              </label>
              {thicknessOverride !== null && (
                <button
                  type="button"
                  onClick={() => setThicknessOverride(null)}
                  className="text-[11px] text-[#C81E1A] hover:underline cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
                >
                  Sync rail ({scheduleThickness})
                </button>
              )}
            </div>
            <input
              id="spec-thickness-input"
              type="number"
              step={mill === "Plate" ? 0.5 : 0.1}
              min={1.0}
              max={150.0}
              value={effectiveThickness}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (Number.isFinite(v)) setThicknessOverride(v);
              }}
              className={cn(inputCls, "font-mono tabular-nums")}
            />
          </div>
        </div>
      </Card>

      {(specsError || checkError) && (
        <Callout tone="fail" title="Specification Evaluation Error">
          {((specsError || checkError) as Error)?.message}
        </Callout>
      )}

      {(specsLoading || checkLoading) && !checkRes && (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Evaluating GRP specification compliance...
        </Card>
      )}

      {checkRes && !checkRes.matched && (
        <Callout tone="warn" title="No Matching Specification Tier">
          {checkRes.message}
        </Callout>
      )}

      {checkRes?.matched && (
        <div className={cn("space-y-5 transition-opacity duration-150", isFetching && "opacity-60")}>
          {/* 4-cell Executive Compliance Strip */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
            <Card className="p-3.5">
              <div className="flex items-center justify-between mb-1">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Gauge Tier
                </span>
                <StatusPill tone={verdictToTone(gauge?.verdict)} label={gauge?.verdict || "—"} />
              </div>
              <div className="font-mono text-base font-semibold text-[#0F172A] tabular-nums">
                {formatNum(effectiveThickness, 1)} mm
              </div>
              <div className="text-[11px] text-[#475569] mt-0.5 line-clamp-2">{gauge?.message}</div>
            </Card>

            <Card className="p-3.5">
              <div className="flex items-center justify-between mb-1">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Chemistry &amp; CE
                </span>
                <StatusPill tone={verdictToTone(chem?.status)} label={chem?.status || "—"} />
              </div>
              <div className="font-mono text-base font-semibold text-[#0F172A] tabular-nums">
                {chem?.pass_count ?? 0} pass · {chem?.fail_count ?? 0} fail
              </div>
              <div className="text-[11px] text-[#475569] mt-0.5">
                {chem?.unverifiable?.length ? `${chem.unverifiable.length} route-unverifiable` : "All specified elements checked"}
              </div>
            </Card>

            <Card className="p-3.5">
              <div className="flex items-center justify-between mb-1">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Mechanical &amp; Impact
                </span>
                <StatusPill tone={verdictToTone(mech?.status)} label={mech?.status || "—"} />
              </div>
              <div className="font-mono text-base font-semibold text-[#0F172A] tabular-nums">
                {mech?.pass_count ?? 0} pass · {mech?.risk_count ?? 0} risk · {mech?.fail_count ?? 0} fail
              </div>
              <div className="text-[11px] text-[#475569] mt-0.5">
                {mech?.is_normalised ? "Normalised (+N) targets" : "As-Rolled / TMCP targets"}
              </div>
            </Card>

            <Card className="p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B] mb-1">
                Standard Metadata
              </div>
              <div className="text-sm font-semibold text-[#0F172A] truncate">
                {checkRes.spec_type || "-"} · {checkRes.supply_condition || "-"}
              </div>
              <div className="text-[11px] text-[#475569] mt-0.5 truncate">
                {checkRes.general_purpose || "General structural"}
              </div>
            </Card>
          </div>

          {checkRes.notes && (
            <Callout tone="info" title="GRP Workbook Standard Notes">
              {checkRes.notes}
            </Callout>
          )}

          {/* Mechanical Compliance Table */}
          <div>
            <SectionLabel>Mechanical &amp; Impact Toughness Requirements</SectionLabel>
            <Card className="overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-[#E2E6EC] bg-[#F7F8FA] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                      <th className="py-2.5 px-4">Property</th>
                      <th className="py-2.5 px-3">Requirement</th>
                      <th className="py-2.5 px-3 text-right">Predicted</th>
                      <th className="py-2.5 px-3 text-right">95% Interval</th>
                      <th className="py-2.5 px-3 text-right">Margin</th>
                      <th className="py-2.5 px-3">Verdict</th>
                      <th className="py-2.5 px-4">Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC]">
                    {(mech?.checks || []).map((c: any, idx: number) => (
                      <tr key={`${c.property}-${idx}`} className="hover:bg-[#F7F8FA]">
                        <td className="py-2.5 px-4 font-medium text-[#0F172A]">{c.property}</td>
                        <td className="py-2.5 px-3 font-mono text-xs text-[#334155]">{c.req_label}</td>
                        <td className="py-2.5 px-3 text-right font-mono font-semibold text-[#0F172A] tabular-nums">
                          {c.pred != null ? `${formatNum(c.pred, 1)} ${c.unit || ""}` : "—"}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-xs text-[#475569] tabular-nums">
                          {c.ci_low != null && c.ci_high != null
                            ? `${formatNum(c.ci_low, 1)} – ${formatNum(c.ci_high, 1)}`
                            : "—"}
                        </td>
                        <td
                          className={cn(
                            "py-2.5 px-3 text-right font-mono text-xs font-semibold tabular-nums",
                            c.margin == null
                              ? "text-[#64748B]"
                              : c.margin >= 0
                              ? "text-[#15803D]"
                              : "text-[#7F1D1D]"
                          )}
                        >
                          {c.margin != null ? `${c.margin >= 0 ? "+" : ""}${formatNum(c.margin, 1)}` : "—"}
                        </td>
                        <td className="py-2.5 px-3">
                          <StatusPill tone={verdictToTone(c.verdict)} label={c.verdict} />
                        </td>
                        <td className="py-2.5 px-4 text-xs text-[#475569]">{c.note || "—"}</td>
                      </tr>
                    ))}
                    {!(mech?.checks || []).length && (
                      <tr>
                        <td colSpan={7} className="py-6 text-center text-xs text-[#64748B]">
                          No mechanical limits stated for this specification tier.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>

          {/* Plate Charpy DBTT Probe */}
          {mill === "Plate" && (
            <Card className="p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Flame className="w-4 h-4 text-[#C81E1A]" />
                  <div>
                    <div className="text-sm font-semibold text-[#0F172A]">
                      Charpy V-Notch DBTT Curve Interpolator
                    </div>
                    <div className="text-xs text-[#475569]">
                      Estimate CVN absorbed energy at any non-anchor test temperature (from 0 °C, −20 °C, −40 °C models).
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    step={5}
                    min={-60}
                    max={40}
                    value={charpyTemp}
                    onChange={(e) => setCharpyTemp(Number(e.target.value) || 0)}
                    className={cn(inputCls, "w-24 min-h-9 sm:min-h-0 sm:h-8 font-mono text-xs")}
                    aria-label="Charpy probe temperature"
                  />
                  <select
                    aria-label="Charpy test direction"
                    value={charpyDir}
                    onChange={(e) => setCharpyDir(e.target.value as "TR" | "LG")}
                    className={cn(selectCls, "w-20 min-h-9 sm:min-h-0 sm:h-8 text-xs")}
                  >
                    <option value="TR">TR</option>
                    <option value="LG">LG</option>
                  </select>
                  {charpyProbe?.result && (
                    <div className="px-3 py-1 rounded border border-[#E2E6EC] bg-[#F7F8FA] font-mono text-xs font-semibold text-[#0F172A] tabular-nums">
                      {formatNum(charpyProbe.result.pred, 1)} J ({charpyProbe.result.note || "DBTT"})
                    </div>
                  )}
                </div>
              </div>
            </Card>
          )}

          {/* Chemical Composition & CE Checks */}
          <div>
            <SectionLabel>Chemical Composition &amp; Weldability Limits</SectionLabel>
            <Card className="overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-[#E2E6EC] bg-[#F7F8FA] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                      <th className="py-2.5 px-4">Element / Index</th>
                      <th className="py-2.5 px-3 text-right">Actual (wt%)</th>
                      <th className="py-2.5 px-3 text-right">Min</th>
                      <th className="py-2.5 px-3 text-right">Max</th>
                      <th className="py-2.5 px-3 text-right">Margin / Headroom</th>
                      <th className="py-2.5 px-3">Status</th>
                      <th className="py-2.5 px-4">Footnote</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC]">
                    {(chem?.active_checks || []).map((c: any) => (
                      <tr key={c.key} className="hover:bg-[#F7F8FA]">
                        <td className="py-2 px-4 font-medium text-[#0F172A]">{c.label}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">
                          {formatNum(c.actual, 4)}
                        </td>
                        <td className="py-2 px-3 text-right font-mono text-xs text-[#64748B] tabular-nums">
                          {c.min != null ? formatNum(c.min, 4) : "—"}
                        </td>
                        <td className="py-2 px-3 text-right font-mono text-xs text-[#64748B] tabular-nums">
                          {c.max != null ? formatNum(c.max, 4) : "—"}
                        </td>
                        <td
                          className={cn(
                            "py-2 px-3 text-right font-mono text-xs font-semibold tabular-nums",
                            c.status === "PASS" ? "text-[#15803D]" : "text-[#7F1D1D]"
                          )}
                        >
                          {c.margin != null ? `${c.margin >= 0 ? "+" : ""}${formatNum(c.margin, 4)}` : "—"}
                        </td>
                        <td className="py-2 px-3">
                          <StatusPill
                            tone={c.status === "PASS" ? "pass" : "fail"}
                            label={c.status}
                          />
                        </td>
                        <td className="py-2 px-4 text-xs text-[#475569]">{c.notes || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {chem?.unconstrained?.length > 0 && (
                <div className="px-4 py-3 border-t border-[#E2E6EC] bg-[#F7F8FA] flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B] mr-1">
                    Unconstrained traces:
                  </span>
                  {chem.unconstrained.map((u: any) => (
                    <span
                      key={u.key}
                      className="px-2 py-0.5 rounded bg-white border border-[#E2E6EC] font-mono text-[11px] text-[#475569]"
                    >
                      {u.label}: {formatNum(u.actual, 4)}
                    </span>
                  ))}
                </div>
              )}
            </Card>

            {chem?.unverifiable?.length > 0 && (
              <Callout tone="warn" title="Route-Unverifiable Elements" className="mt-3">
                {chem.unverifiable
                  .map(
                    (u: any) =>
                      `${u.label} (${u.min ?? "–"}..${u.max ?? "–"}): ${u.notes}`
                  )
                  .join(" · ")}
              </Callout>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

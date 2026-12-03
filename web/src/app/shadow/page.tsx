"use client";

import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { GitCompare, Download, UploadCloud, Loader2 } from "lucide-react";
import { apiGet, apiPost, proxyDownloadUrl } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { useMillSchema } from "@/hooks/useMillSchema";
import { useAsyncJob } from "@/hooks/useAsyncJob";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import {
  AsyncJobBanner,
  Button,
  Callout,
  Card,
  Field,
  SectionLabel,
  StatusPill,
  selectCls,
} from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

export default function ShadowPage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);
  const { data: schema } = useMillSchema(mill);

  const [file, setFile] = useState<File | null>(null);
  const [scope, setScope] = useState("Global route bias");

  const shadowQuery = useQuery<any>({
    queryKey: ["shadow-record", mill],
    queryFn: () => apiGet(`/shadow/${mill}`),
  });

  const updateJob = useAsyncJob<any>(`shadow:${mill}`);
  const activeState = updateJob.result?.exists ? updateJob.result : shadowQuery.data;
  const rec = activeState?.record;

  const gradeOptions = useMemo(() => {
    const keys = Object.keys(rec?.by_grade || {}).sort();
    return ["Global route bias", ...keys];
  }, [rec?.by_grade]);

  const previewQuery = useQuery<any>({
    queryKey: ["shadow-preview", mill, scope, engine, rec?.timestamp, getEffectiveRaw(mill)],
    enabled: Boolean(activeState?.exists),
    queryFn: () =>
      apiPost(`/shadow/${mill}/preview`, {
        raw: getEffectiveRaw(mill),
        scope,
        engine,
      }),
  });

  const handleUpload = (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    const fd = new FormData();
    fd.append("mill", mill);
    fd.append("engine", engine);
    fd.append("file", file);
    updateJob.runForm("/shadow/update", fd);
  };

  const calEntries = useMemo(() => {
    const cal = rec?.calibration || {};
    return Object.entries<any>(cal).sort(
      (a, b) => Math.abs(b[1]?.bias || 0) - Math.abs(a[1]?.bias || 0)
    );
  }, [rec?.calibration]);

  const gradeEntries = useMemo(() => {
    const rows: any[] = [];
    for (const [grade, block] of Object.entries<any>(rec?.by_grade || {})) {
      for (const [target, s] of Object.entries<any>(block || {})) {
        rows.push({ grade, target, ...s });
      }
    }
    return rows;
  }, [rec?.by_grade]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            Digital Shadow Calibration &amp; Drift Monitor
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Compare predicted vs measured mill results (Measured − Predicted), track EWMA drift, and preview display-only works bias compensation.
          </p>
        </div>

        <a
          href={proxyDownloadUrl(`/shadow/template/${mill}`)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#CBD5E1] bg-white text-xs font-medium text-[#0F172A] hover:bg-[#F1F3F6] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
        >
          <Download className="w-3.5 h-3.5" />
          Measured-Results Template (.csv)
        </a>
      </div>

      <form onSubmit={handleUpload}>
        <Card className="p-4 flex flex-wrap items-end justify-between gap-3">
          <div className="flex-1 min-w-[240px]">
            <Field label="Upload Measured Campaign Results (.csv)">
              <label className="flex items-center gap-2 h-9 px-3 rounded-md border border-[#CBD5E1] bg-[#F7F8FA] text-xs font-medium text-[#0F172A] hover:bg-[#F1F3F6] cursor-pointer focus-within:border-[#C81E1A] focus-within:ring-2 focus-within:ring-[#C81E1A]">
                <UploadCloud className="w-4 h-4 text-[#64748B] shrink-0" />
                <span className="truncate">{file ? file.name : "Select shadow CSV..."}</span>
                <input
                  type="file"
                  accept=".csv"
                  className="sr-only"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) setFile(f);
                  }}
                />
              </label>
            </Field>
          </div>
          <Button type="submit" variant="primary" disabled={!file || updateJob.isRunning}>
            <GitCompare className="w-3.5 h-3.5" />
            {updateJob.isRunning ? "Calibrating..." : "Update Digital Shadow"}
          </Button>
        </Card>
      </form>

      <AsyncJobBanner
        status={updateJob.status}
        elapsedSec={updateJob.elapsedSec}
        error={updateJob.error}
        onCancel={updateJob.cancel}
        label="Scoring shadow sheet and computing residuals on Modal"
      />

      {shadowQuery.error && (
        <Callout tone="fail" title="Failed to Load Digital Shadow">
          {(shadowQuery.error as Error)?.message}
        </Callout>
      )}

      {shadowQuery.isLoading && !activeState && (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Loading {mill} digital shadow record...
        </Card>
      )}

      {!shadowQuery.isLoading && !shadowQuery.error && !activeState?.exists && !updateJob.isRunning && (
        <Callout tone="info" title={`No ${mill} Digital Shadow Stored`}>
          Download the CSV template above, populate <code className="font-mono">Measured_*</code> columns, and upload to establish a works calibration baseline.
        </Callout>
      )}

      {activeState?.exists && rec && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <StatusPill tone="pass" label="CALIBRATED" />
            <span className="font-mono text-[#475569]">
              {rec.n_rows?.toLocaleString()} rows · {rec.engine} · {rec.timestamp}
            </span>
          </div>

          {calEntries.length > 0 && (
            <>
              <PlotlyChart
                height={340}
                data={[
                  {
                    type: "bar",
                    x: calEntries.map(([t]) => schema?.target_labels?.[t]?.label || t),
                    y: calEntries.map(([, s]) => s.bias),
                    error_y: {
                      type: "data",
                      symmetric: false,
                      array: calEntries.map(([, s]) => Math.max(0, (s.p90 ?? s.bias) - s.bias)),
                      arrayminus: calEntries.map(([, s]) => Math.max(0, s.bias - (s.p10 ?? s.bias))),
                    },
                    marker: {
                      color: calEntries.map(([, s]) =>
                        s.drift_alert ? "#C81E1A" : "#1D4ED8"
                      ),
                    },
                    name: "Median Residual (p10–p90)",
                  },
                ]}
                layout={{
                  title: { text: "Measured − Predicted Residual Bias (p10–p90 Spread)", font: { size: 13 } },
                  yaxis: { title: "Residual Bias" },
                }}
              />

              <SectionLabel>Global Route Residual Ledger</SectionLabel>
              <Card className="overflow-hidden">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                    <thead>
                      <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                        <th className="py-2 px-4">Property</th>
                        <th className="py-2 px-3 text-right">Bias (Median)</th>
                        <th className="py-2 px-3 text-right">EWMA</th>
                        <th className="py-2 px-3 text-right">p10</th>
                        <th className="py-2 px-3 text-right">p90</th>
                        <th className="py-2 px-3 text-right">n</th>
                        <th className="py-2 px-4">Drift</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E6EC]">
                      {calEntries.map(([t, s]) => (
                        <tr key={t} className="hover:bg-[#F7F8FA]">
                          <td className="py-2 px-4 font-sans font-medium text-[#0F172A]">
                            {schema?.target_labels?.[t]?.label || t} ({schema?.target_labels?.[t]?.unit || ""})
                          </td>
                          <td className="py-2 px-3 text-right font-semibold">{formatNum(s.bias, 2)}</td>
                          <td className="py-2 px-3 text-right">{s.ewma != null ? formatNum(s.ewma, 2) : "—"}</td>
                          <td className="py-2 px-3 text-right">{formatNum(s.p10, 2)}</td>
                          <td className="py-2 px-3 text-right">{formatNum(s.p90, 2)}</td>
                          <td className="py-2 px-3 text-right">{s.n}</td>
                          <td className="py-2 px-4">
                            <StatusPill
                              tone={s.drift_alert ? "warn" : "pass"}
                              label={s.drift_status || (s.drift_alert ? "DRIFT_ALERT" : "STABLE")}
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}

          {/* Session Display-Only Corrected Preview */}
          <Card className="p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-sm font-semibold text-[#0F172A]">
                  Session Works-Bias Preview (Display Only)
                </div>
                <div className="text-xs text-[#475569]">
                  Applies stored residual median bias to your active rail schedule without modifying model files.
                </div>
              </div>
              <select
                aria-label="Works-bias preview scope"
                value={scope}
                onChange={(e) => setScope(e.target.value)}
                className={cn(selectCls, "w-56 min-h-9 sm:min-h-0 sm:h-8 text-xs")}
              >
                {gradeOptions.map((g) => (
                  <option key={g} value={g}>
                    {g}
                  </option>
                ))}
              </select>
            </div>

            {previewQuery.error && (
              <Callout tone="fail" title="Preview Calculation Error">
                {(previewQuery.error as Error)?.message}
              </Callout>
            )}

            {previewQuery.data?.rows && (
              <div className="overflow-x-auto border border-[#E2E6EC] rounded-md">
                <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                  <thead>
                    <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                      <th className="py-2 px-3">Property</th>
                      <th className="py-2 px-3 text-right">Model</th>
                      <th className="py-2 px-3 text-right">Stored Bias</th>
                      <th className="py-2 px-3 text-right">Corrected</th>
                      <th className="py-2 px-3 text-right">n</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC]">
                    {previewQuery.data.rows.map((r: any, i: number) => (
                      <tr key={i}>
                        <td className="py-2 px-3 font-sans font-medium">
                          {r.Property} ({r.Unit})
                        </td>
                        <td className="py-2 px-3 text-right">{r.Model != null ? formatNum(r.Model, 2) : "—"}</td>
                        <td className="py-2 px-3 text-right">{r.Bias != null ? formatNum(r.Bias, 2) : "—"}</td>
                        <td className="py-2 px-3 text-right font-semibold text-[#1D4ED8]">
                          {r["Corrected (display only)"] != null ? formatNum(r["Corrected (display only)"], 2) : "—"}
                        </td>
                        <td className="py-2 px-3 text-right">{r.n}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>

          {gradeEntries.length > 0 && (
            <Card className="overflow-hidden">
              <div className="px-4 py-2.5 bg-[#F7F8FA] border-b border-[#E2E6EC] text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
                Per-Grade Residual Breakdown
              </div>
              <div className="overflow-x-auto max-h-72">
                <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                  <thead className="sticky top-0 bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                    <tr>
                      <th className="py-2 px-3">Grade</th>
                      <th className="py-2 px-3">Target</th>
                      <th className="py-2 px-3 text-right">Bias</th>
                      <th className="py-2 px-3 text-right">p10–p90</th>
                      <th className="py-2 px-3 text-right">n</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC]">
                    {gradeEntries.map((r, i) => (
                      <tr key={i}>
                        <td className="py-2 px-3 font-sans font-medium">{r.grade}</td>
                        <td className="py-2 px-3">{r.target}</td>
                        <td className="py-2 px-3 text-right font-semibold">{formatNum(r.bias, 2)}</td>
                        <td className="py-2 px-3 text-right">
                          {formatNum(r.p10, 1)} .. {formatNum(r.p90, 1)}
                        </td>
                        <td className="py-2 px-3 text-right">{r.n}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}

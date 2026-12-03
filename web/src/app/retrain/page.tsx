"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { RefreshCw, Download, UploadCloud } from "lucide-react";
import { apiGet, proxyDownloadUrl } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { useMillSchema } from "@/hooks/useMillSchema";
import { useAsyncJob } from "@/hooks/useAsyncJob";
import {
  AsyncJobBanner,
  Button,
  Callout,
  Card,
  Field,
  MetricTile,
  SectionLabel,
  StatusPill,
  selectCls,
} from "@/components/ui";
import { downloadTextFile, formatNum, rowsToCsv } from "@/lib/utils";

const REFIT_FAMILIES = ["Ridge", "Random forest", "XGBoost"];

export default function RetrainPage() {
  const mill = useScheduleStore((s) => s.mill);
  const { data: schema } = useMillSchema(mill);

  const [file, setFile] = useState<File | null>(null);
  const [target, setTarget] = useState("TS_BN");
  const [family, setFamily] = useState("Ridge");
  const [testShare, setTestShare] = useState(0.2);

  const targets = useMemo(
    () => Object.entries(schema?.target_labels || {}),
    [schema?.target_labels]
  );

  useEffect(() => {
    if (targets.length && !targets.some(([k]) => k === target)) {
      setTarget(targets[0][0]);
    }
  }, [targets, target]);

  const logQuery = useQuery<{ rows?: any[]; log?: any[] }>({
    queryKey: ["retrain-log"],
    queryFn: () => apiGet("/retrain/log"),
  });

  const job = useAsyncJob<any>(`retrain:${mill}`);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    const fd = new FormData();
    fd.append("mill", mill);
    fd.append("target", target);
    fd.append("family", family);
    fd.append("test_share", String(testShare));
    fd.append("file", file);
    job.runForm("/retrain", fd);
  };

  const res = job.result;
  const historyRows = res?.log ?? logQuery.data?.rows ?? logQuery.data?.log ?? [];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            On-Demand Model Refit &amp; Experiment Log
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Fits a custom Ridge / Random forest / XGBoost regressor on plant campaign data (up to 50k rows) with Heat_ID GroupShuffleSplit when ≥50 heats are present.
          </p>
        </div>

        <a
          href={proxyDownloadUrl(`/retrain/template/${mill}`)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#CBD5E1] bg-white text-xs font-medium text-[#0F172A] hover:bg-[#F1F3F6] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
        >
          <Download className="w-3.5 h-3.5" />
          {mill} Refit Template (.xlsx)
        </a>
      </div>

      <form onSubmit={handleSubmit}>
        <Card className="p-4 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
            <Field label="Target Property">
              <select value={target} onChange={(e) => setTarget(e.target.value)} className={selectCls}>
                {targets.map(([k, m]) => (
                  <option key={k} value={k}>
                    {m.label} ({k})
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Model Family">
              <select value={family} onChange={(e) => setFamily(e.target.value)} className={selectCls}>
                {REFIT_FAMILIES.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Validation Holdout Share">
              <select
                value={testShare}
                onChange={(e) => setTestShare(Number(e.target.value))}
                className={selectCls}
              >
                <option value={0.15}>15% Holdout</option>
                <option value={0.2}>20% Holdout</option>
                <option value={0.25}>25% Holdout</option>
                <option value={0.3}>30% Holdout</option>
              </select>
            </Field>
            <Field label="Campaign File (.xlsx / .csv)">
              <label className="flex items-center justify-center gap-1.5 h-9 px-3 rounded-md border border-[#CBD5E1] bg-[#F7F8FA] text-xs font-medium text-[#0F172A] hover:bg-[#F1F3F6] cursor-pointer truncate focus-within:border-[#C81E1A] focus-within:ring-2 focus-within:ring-[#C81E1A]">
                <UploadCloud className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">{file ? file.name : "Choose file..."}</span>
                <input
                  type="file"
                  accept=".xlsx,.csv"
                  className="sr-only"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) setFile(f);
                  }}
                />
              </label>
            </Field>
          </div>

          <div className="flex justify-end">
            <Button type="submit" variant="primary" disabled={!file || job.isRunning}>
              <RefreshCw className="w-3.5 h-3.5" />
              {job.isRunning ? "Fitting on Modal..." : "Run Group-Split Refit"}
            </Button>
          </div>
        </Card>
      </form>

      <AsyncJobBanner
        status={job.status}
        elapsedSec={job.elapsedSec}
        error={job.error}
        onCancel={job.cancel}
        label="Training custom refit model on Modal"
      />

      {res && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <SectionLabel className="mb-0">
              Refit Result — {res.mill} {res.target} ({res.model})
            </SectionLabel>
            {res.artifact_id && (
              <a
                href={proxyDownloadUrl(`/artifacts/${res.artifact_id}`)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#C81E1A] text-white text-xs font-medium hover:bg-[#9E1613] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
              >
                <Download className="w-3.5 h-3.5" />
                Download Refit Bundle (.joblib)
              </a>
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            <MetricTile label="Validation R²" value={formatNum(res.r2, 4)} />
            <MetricTile label="Validation RMSE" value={formatNum(res.rmse, 2)} />
            <MetricTile label="Reference Champion R²" value={formatNum(res.ref_r2, 4)} />
            <MetricTile label="Usable Rows / Heats" value={`${res.rows} / ${res.melts}`} />
            <MetricTile
              label="Split Protocol"
              value={res.split}
              badge={
                <StatusPill
                  tone={String(res.split || "").includes("heat") ? "pass" : "warn"}
                  label={String(res.split || "").includes("heat") ? "GROUPED" : "RANDOM"}
                />
              }
            />
          </div>

          {res.dropped_outliers > 0 && (
            <Callout tone="info">
              Filtered {res.dropped_outliers} target outlier rows outside physical bounds ({res.outlier_bounds}).
            </Callout>
          )}
        </div>
      )}

      {/* Training Log */}
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-3">
          <SectionLabel className="mb-0">Recent Retraining Experiment Log</SectionLabel>
          {historyRows.length > 0 && (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => downloadTextFile(rowsToCsv(historyRows), "retrain_history.csv")}
            >
              <Download className="w-3.5 h-3.5" />
              Export Log CSV
            </Button>
          )}
        </div>

        {logQuery.error && (
          <Callout tone="fail" title="Failed to Load Refit Log">
            {(logQuery.error as Error)?.message}
          </Callout>
        )}

        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
              <thead>
                <tr className="bg-[#F7F8FA] border-b border-[#E2E6EC] text-[10px] font-sans uppercase text-[#64748B]">
                  <th className="py-2 px-3">Timestamp</th>
                  <th className="py-2 px-3">Mill</th>
                  <th className="py-2 px-3">Target</th>
                  <th className="py-2 px-3">Family</th>
                  <th className="py-2 px-3 text-right">Rows / Melts</th>
                  <th className="py-2 px-3 text-right">R²</th>
                  <th className="py-2 px-3 text-right">RMSE</th>
                  <th className="py-2 px-3">Split</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E6EC]">
                {historyRows.map((r: any, i: number) => (
                  <tr key={i} className="hover:bg-[#F7F8FA]">
                    <td className="py-2 px-3">{r.when}</td>
                    <td className="py-2 px-3">{r.mill}</td>
                    <td className="py-2 px-3 font-semibold">{r.target}</td>
                    <td className="py-2 px-3">{r.model}</td>
                    <td className="py-2 px-3 text-right">
                      {r.rows} / {r.melts}
                    </td>
                    <td className="py-2 px-3 text-right font-semibold">{formatNum(r.r2, 4)}</td>
                    <td className="py-2 px-3 text-right">{formatNum(r.rmse, 2)}</td>
                    <td className="py-2 px-3 font-sans">{r.split}</td>
                  </tr>
                ))}
                {!historyRows.length && (
                  <tr>
                    <td colSpan={8} className="py-6 text-center font-sans text-[#64748B]">
                      {logQuery.isLoading ? "Loading experiment log..." : "No refit runs recorded in this environment yet."}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
}

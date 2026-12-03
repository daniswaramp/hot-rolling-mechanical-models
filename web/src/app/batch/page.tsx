"use client";

import React, { useState } from "react";
import { UploadCloud, Download, FileSpreadsheet } from "lucide-react";
import { proxyDownloadUrl } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { useAsyncJob } from "@/hooks/useAsyncJob";
import {
  AsyncJobBanner,
  Button,
  Callout,
  Card,
  SectionLabel,
  StatusPill,
} from "@/components/ui";
import { cn, formatNum } from "@/lib/utils";

export default function BatchPage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const [file, setFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const job = useAsyncJob<any>(`batch:${mill}`);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    const fd = new FormData();
    fd.append("mill", mill);
    fd.append("engine", engine);
    fd.append("file", file);
    job.runForm("/batch/score", fd);
  };

  const res = job.result;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            Batch Coil &amp; Plate Schedule Scoring
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Upload `.xlsx` or `.csv` schedules (up to 20,000 rows) to compute mechanical property predictions and 95% CQR bounds.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <a
            href={proxyDownloadUrl(`/batch/template/${mill}?format=xlsx`)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#CBD5E1] bg-white text-xs font-medium text-[#0F172A] hover:bg-[#F1F3F6] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
          >
            <Download className="w-3.5 h-3.5" />
            {mill} Template (.xlsx)
          </a>
          <a
            href={proxyDownloadUrl(`/batch/template/${mill}?format=csv`)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#CBD5E1] bg-white text-xs font-medium text-[#0F172A] hover:bg-[#F1F3F6] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
          >
            <Download className="w-3.5 h-3.5" />
            CSV Template
          </a>
        </div>
      </div>

      <form onSubmit={handleSubmit}>
        <Card className="p-4 space-y-4">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const f = e.dataTransfer.files?.[0];
              if (f) setFile(f);
            }}
            className={cn(
              "border-2 border-dashed rounded-lg p-6 text-center transition-colors",
              dragActive
                ? "border-[#C81E1A] bg-[#FEF2F2]"
                : "border-[#CBD5E1] bg-[#F7F8FA]"
            )}
          >
            <UploadCloud className="w-7 h-7 text-[#64748B] mx-auto mb-2" />
            <div className="text-sm font-medium text-[#0F172A]">
              {file ? file.name : `Drop ${mill} schedule Excel (.xlsx) or CSV file here`}
            </div>
            <div className="text-xs text-[#64748B] mt-1">
              {file
                ? `${(file.size / 1024).toFixed(1)} KB selected`
                : "Max 20,000 rows · Missing required schema columns are rejected before scoring"}
            </div>
            <label className="inline-block mt-3 px-3 py-1.5 rounded-md border border-[#CBD5E1] bg-white text-xs font-medium text-[#0F172A] hover:bg-[#F1F3F6] cursor-pointer focus-within:ring-2 focus-within:ring-[#C81E1A] focus-within:ring-offset-2">
              Browse file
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
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="text-xs text-[#475569]">
              Active engine: <strong className="font-mono text-[#0F172A]">{engine}</strong>
            </span>
            <Button type="submit" variant="primary" disabled={!file || job.isRunning}>
              <FileSpreadsheet className="w-3.5 h-3.5" />
              {job.isRunning ? "Scoring batch..." : "Calculate Batch Scores"}
            </Button>
          </div>
        </Card>
      </form>

      <AsyncJobBanner
        status={job.status}
        elapsedSec={job.elapsedSec}
        error={job.error}
        onCancel={job.cancel}
        label="Scoring uploaded schedule batch on Modal"
      />

      {res && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 flex-1 min-w-0">
              <SectionLabel className="mb-0">
                Scored Output ({res.n_rows?.toLocaleString()} rows)
              </SectionLabel>
              <StatusPill tone="pass" label={res.engine} />
            </div>
            {res.artifact_id && (
              <a
                href={proxyDownloadUrl(`/artifacts/${res.artifact_id}`)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#C81E1A] text-white text-xs font-medium hover:bg-[#9E1613] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
              >
                <Download className="w-3.5 h-3.5" />
                Download Scored Excel (.xlsx)
              </a>
            )}
          </div>

          {(res.notes || []).map((n: any, idx: number) => (
            <Callout
              key={idx}
              tone={
                n.level === "warning"
                  ? "warn"
                  : n.level === "error"
                  ? "fail"
                  : "info"
              }
            >
              {n.text}
            </Callout>
          ))}

          {res.preview_rows?.length > 0 && (
            <Card className="overflow-hidden">
              <div className="px-4 py-2.5 bg-[#F7F8FA] border-b border-[#E2E6EC] text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
                Preview (first {res.preview_rows.length} rows)
              </div>
              <div className="overflow-x-auto max-h-[460px]">
                <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                  <thead className="sticky top-0 bg-[#F7F8FA] border-b border-[#E2E6EC]">
                    <tr>
                      {(res.columns || []).slice(0, 14).map((col: string) => (
                        <th key={col} className="py-2 px-2.5 font-sans text-[10px] uppercase text-[#64748B] whitespace-nowrap">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC]">
                    {res.preview_rows.slice(0, 100).map((row: any, ri: number) => (
                      <tr key={ri} className="hover:bg-[#F7F8FA]">
                        {(res.columns || []).slice(0, 14).map((col: string) => {
                          const val = row[col];
                          return (
                            <td key={col} className="py-1.5 px-2.5 whitespace-nowrap">
                              {typeof val === "number" ? formatNum(val, 2) : String(val ?? "—")}
                            </td>
                          );
                        })}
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

"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Map, Download, RefreshCw, Loader2 } from "lucide-react";
import { apiGet, apiPost } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";
import { useAsyncJob } from "@/hooks/useAsyncJob";
import { PlotlyChart, GRP_SEQUENTIAL_COLORSCALE } from "@/components/charts/PlotlyChart";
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
import { cn, downloadTextFile, rowsToCsv } from "@/lib/utils";

export default function AtlasPage() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedules = useScheduleStore((s) => s.schedules);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);

  const metaQuery = useQuery<any>({
    queryKey: ["atlas-meta", mill],
    queryFn: () => apiGet(`/atlas/${mill}/meta`),
  });

  const buildJob = useAsyncJob<any>(`atlas-build:${mill}`);
  const meta = buildJob.result?.exists ? buildJob.result : metaQuery.data;

  const [target, setTarget] = useState("TS_BN");
  const [xAxis, setXAxis] = useState("");
  const [yAxis, setYAxis] = useState("");
  const [fixed, setFixed] = useState<Record<string, number>>({});
  const [viewMode, setViewMode] = useState<"2d" | "3d">("2d");

  useEffect(() => {
    if (!meta?.exists) return;
    const axes: string[] = meta.axes || [];
    if (axes.length >= 2) {
      setXAxis((prev) => (axes.includes(prev) ? prev : axes[0]));
      setYAxis((prev) => (axes.includes(prev) && prev !== axes[0] ? prev : axes[1]));
    }
    const targets: { key: string }[] = meta.targets || [];
    if (targets.length && !targets.some((t) => t.key === target)) {
      setTarget(targets[0].key);
    }
    const initFixed: Record<string, number> = {};
    for (const ax of axes) {
      const vals: number[] = meta.grid?.[ax] || [];
      if (vals.length) {
        initFixed[ax] = vals[Math.floor(vals.length / 2)];
      }
    }
    setFixed(initFixed);
  }, [meta, target]);

  const heldAxes = useMemo(
    () => (meta?.axes || []).filter((a: string) => a !== xAxis && a !== yAxis),
    [meta?.axes, xAxis, yAxis]
  );

  const sliceQuery = useQuery<any>({
    queryKey: ["atlas-slice", mill, meta?.atlas_id, target, xAxis, yAxis, fixed],
    enabled: Boolean(meta?.exists && xAxis && yAxis && xAxis !== yAxis && target),
    queryFn: () =>
      apiPost(`/atlas/${mill}/slice`, {
        target,
        x_axis: xAxis,
        y_axis: yAxis,
        fixed: Object.fromEntries(heldAxes.map((a: string) => [a, fixed[a] ?? 0])),
        n: 60,
      }),
  });

  const handleBuild = () => {
    buildJob.runJson("/atlas/build", {
      mill,
      raw: getEffectiveRaw(mill),
      engine,
    });
  };

  const handleExportSlice = () => {
    const s = sliceQuery.data;
    if (!s?.xs || !s?.ys || !s?.z) return;
    const rows: Record<string, number>[] = [];
    s.ys.forEach((yv: number, yi: number) => {
      s.xs.forEach((xv: number, xi: number) => {
        rows.push({
          [s.x_axis]: xv,
          [s.y_axis]: yv,
          [s.target]: s.z[yi]?.[xi],
        });
      });
    });
    downloadTextFile(rowsToCsv(rows), `atlas_slice_${mill}_${s.target}.csv`);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
            4D Precomputed Process Atlas
          </h1>
          <p className="text-xs text-[#475569] mt-0.5">
            Builds a compact 4D interpolated cube around your active chemistry/gauge for instant 60×60 2D &amp; 3D slicing.
          </p>
        </div>

        <Button variant="primary" onClick={handleBuild} disabled={buildJob.isRunning}>
          <RefreshCw className="w-3.5 h-3.5" />
          {buildJob.isRunning
            ? "Building Atlas..."
            : meta?.exists
            ? `Rebuild ${mill} Atlas`
            : `Build ${mill} Atlas`}
        </Button>
      </div>

      <AsyncJobBanner
        status={buildJob.status}
        elapsedSec={buildJob.elapsedSec}
        error={buildJob.error}
        onCancel={buildJob.cancel}
        label="Precomputing 4D response cube on Modal"
      />

      {metaQuery.error && (
        <Callout tone="fail" title="Failed to Load Atlas Metadata">
          {(metaQuery.error as Error)?.message}
        </Callout>
      )}

      {metaQuery.isLoading && !meta && (
        <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
          Loading {mill} process atlas metadata...
        </Card>
      )}

      {!metaQuery.isLoading && !metaQuery.error && !meta?.exists && !buildJob.isRunning && (
        <Callout tone="info" title={`No ${mill} Atlas Built Yet`}>
          Click <strong>Build {mill} Atlas</strong> above to precompute the 4D process lattice around the active {schedules[mill] ? "schedule" : "defaults"}.
        </Callout>
      )}

      {meta?.exists && (
        <div className="space-y-4">
          <Card className="p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#E2E6EC]">
              <div className="flex items-center gap-2 text-xs">
                <StatusPill tone="pass" label="ATLAS LOADED" />
                <span className="font-mono text-[#475569]">
                  {meta.n_nodes?.toLocaleString()} nodes · ID {String(meta.atlas_id || "").slice(0, 8)}
                </span>
              </div>
              <div className="flex items-center gap-2">
                {(["2d", "3d"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setViewMode(m)}
                    className={cn(
                      "px-2.5 py-1 rounded text-xs font-semibold border cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                      viewMode === m
                        ? "bg-[#C81E1A] text-white border-[#C81E1A]"
                        : "bg-white text-[#475569] border-[#CBD5E1]"
                    )}
                  >
                    {m.toUpperCase()}
                  </button>
                ))}
                {sliceQuery.data && (
                  <Button variant="secondary" size="sm" onClick={handleExportSlice}>
                    <Download className="w-3.5 h-3.5" />
                    Slice CSV
                  </Button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <Field label="Target Property">
                <select value={target} onChange={(e) => setTarget(e.target.value)} className={selectCls}>
                  {(meta.targets || []).map((t: any) => (
                    <option key={t.key} value={t.key}>
                      {t.label} ({t.unit})
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="X Axis">
                <select value={xAxis} onChange={(e) => setXAxis(e.target.value)} className={selectCls}>
                  {(meta.axes || []).map((a: string) => (
                    <option key={a} value={a}>
                      {meta.axis_labels?.[a] || a}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Y Axis">
                <select value={yAxis} onChange={(e) => setYAxis(e.target.value)} className={selectCls}>
                  {(meta.axes || []).map((a: string) => (
                    <option key={a} value={a}>
                      {meta.axis_labels?.[a] || a}
                    </option>
                  ))}
                </select>
              </Field>
            </div>

            {heldAxes.length > 0 && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                {heldAxes.map((ax: string) => {
                  const vals: number[] = meta.grid?.[ax] || [0, 100];
                  const minV = vals[0];
                  const maxV = vals[vals.length - 1];
                  return (
                    <div key={ax} className="p-2.5 rounded border border-[#E2E6EC] bg-[#F7F8FA]">
                      <div className="flex items-center justify-between text-xs mb-1">
                        <span className="font-medium text-[#334155]">
                          Held {meta.axis_labels?.[ax] || ax} ({meta.axis_units?.[ax] || ""})
                        </span>
                        <span className="font-mono font-semibold text-[#0F172A]">
                          {Number(fixed[ax] ?? minV).toFixed(1)}
                        </span>
                      </div>
                      <input
                        type="range"
                        aria-label={`Held ${meta.axis_labels?.[ax] || ax}`}
                        min={minV}
                        max={maxV}
                        step={meta.axis_steps?.[ax] || 1}
                        value={fixed[ax] ?? minV}
                        onChange={(e) =>
                          setFixed((prev) => ({ ...prev, [ax]: Number(e.target.value) }))
                        }
                        className="w-full accent-[#C81E1A] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
                      />
                    </div>
                  );
                })}
              </div>
            )}
          </Card>

          {xAxis === yAxis && (
            <Callout tone="warn">Select two distinct axes for X and Y slicing.</Callout>
          )}

          {sliceQuery.error && (
            <Callout tone="fail" title="Atlas Slice Error">
              {(sliceQuery.error as Error)?.message}
            </Callout>
          )}

          {sliceQuery.isLoading && !sliceQuery.data && xAxis !== yAxis && (
            <Card className="p-6 text-xs font-mono text-[#64748B] flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-[#C81E1A]" />
              Interpolating 60×60 atlas slice...
            </Card>
          )}

          {sliceQuery.data && xAxis !== yAxis && (
            <>
              <SectionLabel>
                <Map className="w-3.5 h-3.5" />
                {sliceQuery.data.label} ({sliceQuery.data.unit}) — 60×60 Slice
              </SectionLabel>
              <PlotlyChart
                height={470}
                data={[
                  viewMode === "3d"
                    ? {
                        type: "surface",
                        x: sliceQuery.data.xs,
                        y: sliceQuery.data.ys,
                        z: sliceQuery.data.z,
                        colorscale: GRP_SEQUENTIAL_COLORSCALE,
                        colorbar: { title: sliceQuery.data.unit },
                      }
                    : {
                        type: "contour",
                        x: sliceQuery.data.xs,
                        y: sliceQuery.data.ys,
                        z: sliceQuery.data.z,
                        colorscale: GRP_SEQUENTIAL_COLORSCALE,
                        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#0F172A" } },
                        colorbar: { title: sliceQuery.data.unit },
                      },
                ]}
                layout={
                  viewMode === "3d"
                    ? {
                        scene: {
                          xaxis: { title: meta.axis_labels?.[xAxis] || xAxis },
                          yaxis: { title: meta.axis_labels?.[yAxis] || yAxis },
                          zaxis: { title: sliceQuery.data.unit },
                        },
                      }
                    : {
                        xaxis: { title: meta.axis_labels?.[xAxis] || xAxis },
                        yaxis: { title: meta.axis_labels?.[yAxis] || yAxis },
                      }
                }
              />
            </>
          )}
        </div>
      )}
    </div>
  );
}

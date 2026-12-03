"use client";

import React, { useEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";

export const GRP_SEQUENTIAL_COLORSCALE: [number, string][] = [
  [0, "#F8FAFC"],
  [0.35, "#BFDBFE"],
  [0.7, "#2563EB"],
  [1, "#1E3A8A"],
];

export const GRP_PLOTLY_COLORWAY = [
  "#1D4ED8", // Engineering Blue (Primary ML / Predicted)
  "#0F766E", // Metallurgical Teal (Physics / Secondary)
  "#6D28D9", // Steel Violet (Alternative / Tertiary)
  "#B45309", // Amber (Mean / Residual / Warning)
  "#334155", // Slate (Reference / Measured)
  "#0369A1", // Sky Dark
];

export const GRP_PLOTLY_LAYOUT: Record<string, any> = {
  paper_bgcolor: "#FFFFFF",
  plot_bgcolor: "#FFFFFF",
  font: {
    family: "IBM Plex Sans, system-ui, sans-serif",
    size: 12,
    color: "#0F172A",
  },
  colorway: GRP_PLOTLY_COLORWAY,
  margin: { l: 56, r: 24, t: 40, b: 48 },
  xaxis: {
    gridcolor: "#E2E6EC",
    linecolor: "#CBD5E1",
    zerolinecolor: "#CBD5E1",
    tickfont: { size: 11, color: "#475569" },
  },
  yaxis: {
    gridcolor: "#E2E6EC",
    linecolor: "#CBD5E1",
    zerolinecolor: "#CBD5E1",
    tickfont: { size: 11, color: "#475569" },
  },
  legend: {
    orientation: "h",
    yanchor: "bottom",
    y: 1.02,
    xanchor: "left",
    x: 0,
    font: { size: 11 },
  },
  hoverlabel: {
    bgcolor: "#0F172A",
    font: { color: "#FFFFFF", size: 11 },
  },
};

export interface PlotlyChartProps {
  data: any[];
  layout?: Record<string, any>;
  config?: Record<string, any>;
  height?: number;
  className?: string;
}

export function PlotlyChart({
  data,
  layout = {},
  config = {},
  height = 380,
  className,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [chartReady, setChartReady] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let observer: ResizeObserver | null = null;
    let plotlyInstance: any = null;
    const el = containerRef.current;

    async function renderPlot() {
      if (!el) return;
      const mod = await import("plotly.js-dist-min");
      if (cancelled || !el) return;
      plotlyInstance = mod.default || mod;

      const mergedLayout = {
        ...GRP_PLOTLY_LAYOUT,
        ...layout,
        height,
        xaxis: { ...GRP_PLOTLY_LAYOUT.xaxis, ...(layout.xaxis || {}) },
        yaxis: { ...GRP_PLOTLY_LAYOUT.yaxis, ...(layout.yaxis || {}) },
        margin: { ...GRP_PLOTLY_LAYOUT.margin, ...(layout.margin || {}) },
        legend: { ...GRP_PLOTLY_LAYOUT.legend, ...(layout.legend || {}) },
      };

      const mergedConfig = {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d"],
        ...config,
      };

      await plotlyInstance.react(el, data, mergedLayout, mergedConfig);
      if (!cancelled) {
        setChartReady(true);
      }

      observer = new ResizeObserver(() => {
        if (el && plotlyInstance?.Plots?.resize) {
          plotlyInstance.Plots.resize(el);
        }
      });
      observer.observe(el);
    }

    renderPlot();

    return () => {
      cancelled = true;
      if (observer) observer.disconnect();
      if (el && plotlyInstance?.purge) {
        plotlyInstance.purge(el);
      }
    };
  }, [data, layout, config, height]);

  return (
    <div
      className={cn(
        "relative w-full bg-white border border-[#E2E6EC] rounded-lg p-2 overflow-hidden",
        className
      )}
      style={{ minHeight: height + 16 }}
    >
      {!chartReady && (
        <div
          aria-hidden="true"
          className="absolute inset-2 rounded bg-[#F7F8FA] border border-[#E2E6EC] flex items-center justify-center text-xs font-mono text-[#64748B] animate-pulse"
        >
          Rendering plot...
        </div>
      )}
      <div ref={containerRef} style={{ width: "100%", height }} />
    </div>
  );
}

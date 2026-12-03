"use client";

import React from "react";
import Image from "next/image";
import { Menu, RefreshCw, Flame } from "lucide-react";
import { useScheduleStore } from "@/store/scheduleStore";
import { useMillSchema } from "@/hooks/useMillSchema";
import { useModalWarmup } from "@/hooks/useModalWarmup";
import type { MillRoute } from "@/lib/types";
import { cn } from "@/lib/utils";

const FALLBACK_ENGINES = [
  "Champion GBDT (Recommended)",
  "CatBoost",
  "XGBoost",
  "LightGBM",
  "Ensemble (.joblib)",
  "OLS / Linear",
];

export function AppHeader() {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const setMill = useScheduleStore((s) => s.setMill);
  const setEngine = useScheduleStore((s) => s.setEngine);
  const setMobileRailOpen = useScheduleStore((s) => s.setMobileRailOpen);

  const { data: schema } = useMillSchema(mill);
  const { computeStatus, computeError, retry } = useModalWarmup();

  const engines = schema?.engines?.length ? schema.engines : FALLBACK_ENGINES;

  return (
    <header className="sticky top-0 z-30 bg-white border-b border-[#E2E6EC]">
      {/* Brand top accent line */}
      <div className="h-[3px] w-full bg-[#F4342E]" />

      <div className="px-4 lg:px-6 h-14 flex items-center justify-between gap-3">
        {/* Left: mobile menu + brand mark + title */}
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={() => setMobileRailOpen(true)}
            className="lg:hidden p-1.5 rounded-md border border-[#E2E6EC] text-[#334155] hover:bg-[#F1F3F6] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
            aria-label="Open schedule inputs"
          >
            <Menu className="w-4 h-4" />
          </button>

          <Image
            src="/grp.png"
            alt="PT Gunung Raja Paksi (GRP)"
            width={338}
            height={152}
            priority
            className="h-7 w-auto shrink-0 object-contain"
          />

          <div className="min-w-0">
            <div className="text-sm font-semibold text-[#0F172A] truncate leading-tight">
              Mechanical Property Platform
            </div>
            <div className="text-[11px] font-mono text-[#64748B] truncate leading-tight hidden sm:block">
              GRP Heavy Plate &amp; Steckel HRC · Zero-Leakage Heat Split
            </div>
          </div>
        </div>

        {/* Right: Route segmented switch + Engine dropdown + Compute status */}
        <div className="flex items-center gap-2.5 shrink-0">
          {/* Mill Route Toggle */}
          <div
            className="inline-flex rounded-md border border-[#CBD5E1] bg-[#F7F8FA] p-0.5"
            role="group"
            aria-label="Mill product route"
          >
            {(["Plate", "HRC"] as MillRoute[]).map((route) => {
              const active = mill === route;
              return (
                <button
                  key={route}
                  type="button"
                  onClick={() => setMill(route)}
                  className={cn(
                    "px-2.5 py-1 text-xs font-semibold rounded transition-colors duration-150 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]",
                    active
                      ? "bg-[#C81E1A] text-white"
                      : "text-[#475569] hover:text-[#0F172A]"
                  )}
                >
                  {route === "Plate" ? "Plate" : "Steckel HRC"}
                </button>
              );
            })}
          </div>

          {/* Scoring Engine selector */}
          <div className="hidden md:flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[#64748B] uppercase tracking-wider">
              Engine
            </span>
            <select
              aria-label="Scoring engine"
              value={engine}
              onChange={(e) => setEngine(e.target.value)}
              className="min-h-8 h-8 px-2 text-xs font-medium bg-white border border-[#CBD5E1] rounded-md text-[#0F172A] focus:outline-none focus:border-[#C81E1A] focus-visible:ring-2 focus-visible:ring-[#C81E1A] cursor-pointer max-w-[205px]"
            >
              {engines.map((eng) => (
                <option key={eng} value={eng}>
                  {eng}
                </option>
              ))}
            </select>
          </div>

          {/* Compute Status Pill */}
          <div className="flex items-center gap-1.5" aria-live="polite">
            {computeStatus === "warm" ? (
              <span
                title="Modal API container warm"
                className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md border border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D] font-mono text-[11px] font-semibold"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-[#15803D]" />
                <span className="hidden sm:inline">COMPUTE READY</span>
                <span className="sm:hidden">READY</span>
              </span>
            ) : computeStatus === "error" ? (
              <button
                type="button"
                onClick={retry}
                title={computeError || "Click to wake Modal API"}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md border border-[#FECDD3] bg-[#FFF1F2] text-[#7F1D1D] font-mono text-[11px] font-semibold hover:bg-[#FFE4E6] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
              >
                <RefreshCw className="w-3 h-3" />
                <span>RETRY WAKE</span>
              </button>
            ) : (
              <span
                title="Waking serverless Modal worker (~10-20s on cold start)"
                className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md border border-[#FDE68A] bg-[#FFFBEB] text-[#B45309] font-mono text-[11px] font-semibold"
              >
                <Flame className="w-3 h-3 animate-pulse" />
                <span className="hidden sm:inline">WAKING COMPUTE</span>
                <span className="sm:hidden">WAKING</span>
              </span>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}

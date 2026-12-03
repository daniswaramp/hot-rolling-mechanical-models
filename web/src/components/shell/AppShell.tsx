"use client";

import React, { useEffect } from "react";
import { useScheduleStore } from "@/store/scheduleStore";
import { AppHeader } from "./AppHeader";
import { NavBar } from "./NavBar";
import { ScheduleRail } from "./ScheduleRail";

export function AppShell({ children }: { children: React.ReactNode }) {
  const mobileRailOpen = useScheduleStore((s) => s.mobileRailOpen);
  const setMobileRailOpen = useScheduleStore((s) => s.setMobileRailOpen);

  useEffect(() => {
    if (!mobileRailOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileRailOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mobileRailOpen, setMobileRailOpen]);

  return (
    <div className="min-h-screen flex flex-col bg-[#F7F8FA]">
      <AppHeader />
      <NavBar />

      <div className="flex-1 flex min-w-0">
        {/* Desktop persistent Schedule Rail (320px) */}
        <aside className="hidden lg:block w-[320px] shrink-0 border-r border-[#E2E6EC] bg-white sticky top-[105px] h-[calc(100vh-105px)] overflow-hidden">
          <ScheduleRail />
        </aside>

        {/* Mobile / Tablet Slide-over Schedule Drawer */}
        {mobileRailOpen && (
          <div
            className="fixed inset-0 z-40 lg:hidden flex"
            role="dialog"
            aria-modal="true"
            aria-label="Schedule parameters"
          >
            <div
              className="fixed inset-0 bg-slate-900/45"
              onClick={() => setMobileRailOpen(false)}
            />
            <aside className="relative z-10 w-[310px] max-w-[85vw] h-full bg-white border-r border-[#E2E6EC] shadow-xl">
              <ScheduleRail />
            </aside>
          </div>
        )}

        {/* Main Workspace Canvas */}
        <main className="flex-1 min-w-0 p-4 lg:p-6 max-w-[1440px]">
          {children}
        </main>
      </div>
    </div>
  );
}

"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  ShieldCheck,
  Sliders,
  Layers,
  Gauge,
  Atom,
  GitCommitHorizontal,
  Flame,
  FileSpreadsheet,
  Map,
  GitCompare,
  RefreshCw,
  Stethoscope,
  BookOpen,
} from "lucide-react";
import { cn } from "@/lib/utils";

const NAV_GROUPS = [
  {
    group: "Operations",
    items: [
      { href: "/simulator", label: "Simulator", icon: Activity },
      { href: "/spec-check", label: "Spec Check", icon: ShieldCheck },
      { href: "/optimizer", label: "Inverse Optimizer", icon: Sliders },
    ],
  },
  {
    group: "Analysis",
    items: [
      { href: "/surface", label: "Surface", icon: Layers },
      { href: "/capability", label: "Capability", icon: Gauge },
      { href: "/precipitation", label: "Precipitation", icon: Atom },
      { href: "/pass-schedule", label: "Pass Schedule", icon: GitCommitHorizontal },
      { href: "/normalizing", label: "Normalizing", icon: Flame },
    ],
  },
  {
    group: "Plant Ops",
    items: [
      { href: "/batch", label: "Batch", icon: FileSpreadsheet },
      { href: "/atlas", label: "Atlas", icon: Map },
      { href: "/shadow", label: "Shadow", icon: GitCompare },
      { href: "/retrain", label: "Retrain", icon: RefreshCw },
    ],
  },
  {
    group: "Governance",
    items: [
      { href: "/diagnostics", label: "Diagnostics", icon: Stethoscope },
      { href: "/about", label: "About", icon: BookOpen },
    ],
  },
];

export function NavBar() {
  const pathname = usePathname();

  return (
    <nav
      aria-label="Primary sections"
      className="sticky top-[60px] z-20 bg-white border-b border-[#E2E6EC] px-4 lg:px-6 overflow-x-auto"
    >
      <div className="flex items-center gap-4 min-w-max h-11">
        {NAV_GROUPS.map((grp, gi) => (
          <div key={grp.group} className="flex items-center gap-1">
            {gi > 0 && <div className="h-4 w-px bg-[#E2E6EC] mr-3" />}
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[#475569] mr-1 hidden xl:inline">
              {grp.group}
            </span>
            {grp.items.map((item) => {
              const active = pathname === item.href || pathname.startsWith(`${item.href}/`);
              const Icon = item.icon;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  className={cn(
                    "inline-flex items-center gap-1.5 px-2.5 py-2 text-xs font-medium border-b-2 transition-colors duration-150 whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#C81E1A]",
                    active
                      ? "border-[#C81E1A] text-[#0F172A] font-semibold"
                      : "border-transparent text-[#475569] hover:text-[#0F172A] hover:border-[#CBD5E1]"
                  )}
                >
                  <Icon
                    className={cn("w-3.5 h-3.5", active ? "text-[#C81E1A]" : "text-[#64748B]")}
                  />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </div>
        ))}
      </div>
    </nav>
  );
}

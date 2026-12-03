"use client";

import React from "react";
import {
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Info,
  ChevronDown,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";

/* ── Button ── */
interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "ghost" | "danger";
  size?: "sm" | "md" | "lg";
}

export function Button({
  variant = "secondary",
  size = "md",
  className,
  children,
  ...props
}: ButtonProps) {
  const base =
    "inline-flex items-center justify-center gap-1.5 font-medium rounded-md transition-colors duration-150 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]";
  const variants = {
    primary: "bg-[#C81E1A] text-white hover:bg-[#9E1613] border border-transparent",
    secondary: "bg-white text-[#0F172A] border border-[#CBD5E1] hover:bg-[#F1F3F6]",
    ghost: "bg-transparent text-[#475569] hover:bg-[#F1F3F6] hover:text-[#0F172A] border border-transparent",
    danger: "bg-[#7F1D1D] text-white hover:bg-[#651515] border border-transparent",
  };
  const sizes = {
    sm: "text-xs px-2.5 py-1.5",
    md: "text-sm px-3.5 py-2",
    lg: "text-sm px-4 py-2.5",
  };
  return (
    <button className={cn(base, variants[variant], sizes[size], className)} {...props}>
      {children}
    </button>
  );
}

/* ── Card ── */
export function Card({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className={cn(
        "bg-white border border-[#E2E6EC] rounded-lg shadow-[0_1px_2px_rgba(15,23,42,0.04)]",
        className
      )}
    >
      {children}
    </div>
  );
}

/* ── SectionLabel ── */
export function SectionLabel({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return <h2 className={cn("grp-section-label", className)}>{children}</h2>;
}

/* ── StatusPill (never uses brand #F4342E/#C81E1A) ── */
export type PillTone = "pass" | "warn" | "fail" | "info" | "neutral";

export function StatusPill({
  tone,
  label,
  className,
}: {
  tone: PillTone;
  label: string;
  className?: string;
}) {
  const styles: Record<PillTone, string> = {
    pass: "bg-[#F0FDF4] text-[#15803D] border-[#BBF7D0]",
    warn: "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]",
    fail: "bg-[#FFF1F2] text-[#7F1D1D] border-[#FECDD3]",
    info: "bg-[#EFF6FF] text-[#1E40AF] border-[#BFDBFE]",
    neutral: "bg-[#F1F3F6] text-[#475569] border-[#E2E6EC]",
  };
  const Icon =
    tone === "pass"
      ? CheckCircle2
      : tone === "warn"
      ? AlertTriangle
      : tone === "fail"
      ? XCircle
      : Info;

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 px-2 py-0.5 rounded border font-mono text-[11px] font-semibold uppercase tracking-wide whitespace-nowrap",
        styles[tone],
        className
      )}
    >
      <Icon className="w-3 h-3 shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function verdictToTone(verdict?: string | null): PillTone {
  const v = (verdict || "").toUpperCase();
  if (v === "PASS" || v === "OK" || v === "WITHIN" || v === "EXACT") return "pass";
  if (v === "FAIL" || v === "OOD" || v === "OUT_OF_RANGE") return "fail";
  if (v.includes("WARN") || v.includes("RISK") || v.includes("MARGINAL") || v.includes("EXTRAP")) return "warn";
  if (v.includes("UNVERIFIABLE") || v.includes("N/A") || v === "INFO") return "neutral";
  return "info";
}

/* ── Callout ── */
export function Callout({
  tone = "brand",
  title,
  children,
  className,
}: {
  tone?: "brand" | "warn" | "info" | "fail" | "pass";
  title?: string;
  children: React.ReactNode;
  className?: string;
}) {
  const borderColors = {
    brand: "border-l-[#C81E1A] bg-white",
    warn: "border-l-[#B45309] bg-[#FFFBEB]",
    info: "border-l-[#1E40AF] bg-[#EFF6FF]",
    fail: "border-l-[#7F1D1D] bg-[#FFF1F2]",
    pass: "border-l-[#15803D] bg-[#F0FDF4]",
  };
  return (
    <div
      className={cn(
        "border border-[#E2E6EC] border-l-[3px] rounded-r-md px-3.5 py-2.5 text-[13px] leading-relaxed text-[#334155]",
        borderColors[tone],
        className
      )}
    >
      {title && <div className="font-semibold text-[#0F172A] mb-0.5">{title}</div>}
      <div>{children}</div>
    </div>
  );
}

/* ── MetricTile ── */
export function MetricTile({
  label,
  value,
  sub,
  badge,
}: {
  label: string;
  value: React.ReactNode;
  sub?: React.ReactNode;
  badge?: React.ReactNode;
}) {
  return (
    <Card className="p-3.5">
      <div className="flex items-center justify-between gap-2 mb-1">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
          {label}
        </span>
        {badge}
      </div>
      <div className="font-mono text-xl font-semibold text-[#0F172A] tabular-nums">
        {value}
      </div>
      {sub && <div className="text-xs text-[#64748B] mt-0.5 font-mono tabular-nums">{sub}</div>}
    </Card>
  );
}

/* ── SubTabs ── */
export function SubTabs<T extends string>({
  tabs,
  value,
  onChange,
  className,
}: {
  tabs: { id: T; label: string }[];
  value: T;
  onChange: (id: T) => void;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex items-center gap-1 border-b border-[#E2E6EC] overflow-x-auto",
        className
      )}
      role="tablist"
    >
      {tabs.map((t) => {
        const active = t.id === value;
        return (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(t.id)}
            className={cn(
              "px-3 py-2 text-sm font-medium whitespace-nowrap border-b-2 transition-colors duration-150 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#C81E1A]",
              active
                ? "border-[#C81E1A] text-[#0F172A]"
                : "border-transparent text-[#475569] hover:text-[#0F172A] hover:border-[#CBD5E1]"
            )}
          >
            {t.label}
          </button>
        );
      })}
    </div>
  );
}

/* ── Accordion ── */
export function Accordion({
  title,
  badge,
  defaultOpen = false,
  children,
  className,
}: {
  title: React.ReactNode;
  badge?: React.ReactNode;
  defaultOpen?: boolean;
  children: React.ReactNode;
  className?: string;
}) {
  const [open, setOpen] = React.useState(defaultOpen);
  return (
    <div className={cn("border border-[#E2E6EC] rounded-lg bg-white", className)}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between gap-2 px-3.5 py-2.5 text-left text-sm font-medium text-[#0F172A] hover:bg-[#F7F8FA] transition-colors rounded-lg cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
        aria-expanded={open}
      >
        <span className="flex items-center gap-2 min-w-0">{title}</span>
        <span className="flex items-center gap-2 shrink-0">
          {badge}
          <ChevronDown
            className={cn("w-4 h-4 text-[#64748B] transition-transform duration-150", open && "rotate-180")}
          />
        </span>
      </button>
      {open && <div className="px-3.5 pb-3.5 pt-1 border-t border-[#E2E6EC]">{children}</div>}
    </div>
  );
}

/* ── Field Label + Input / Select ── */
export function Field({
  label,
  hint,
  children,
  className,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <label className={cn("block", className)}>
      <div className="flex items-baseline justify-between gap-2 mb-1">
        <span className="text-xs font-medium text-[#334155]">{label}</span>
        {hint && <span className="text-[11px] font-mono text-[#64748B]">{hint}</span>}
      </div>
      {children}
    </label>
  );
}

export const inputCls =
  "w-full h-9 px-2.5 text-sm bg-white border border-[#CBD5E1] rounded-md text-[#0F172A] focus:outline-none focus:border-[#C81E1A] focus:ring-1 focus:ring-[#C81E1A]";

export const selectCls =
  "w-full h-9 px-2.5 text-sm bg-white border border-[#CBD5E1] rounded-md text-[#0F172A] focus:outline-none focus:border-[#C81E1A] focus:ring-1 focus:ring-[#C81E1A] cursor-pointer";

/* ── ModalDialog ── */
export function ModalDialog({
  open,
  onClose,
  title,
  children,
  maxWidth = "max-w-2xl",
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  children: React.ReactNode;
  maxWidth?: string;
}) {
  const titleId = React.useId();

  React.useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onClick={onClose}
    >
      <div
        className={cn("w-full bg-white rounded-lg border border-[#E2E6EC] shadow-xl overflow-hidden", maxWidth)}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-4 py-3 border-b border-[#E2E6EC] bg-[#F7F8FA]">
          <h3 id={titleId} className="text-sm font-semibold text-[#0F172A]">{title}</h3>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded text-[#64748B] hover:text-[#0F172A] hover:bg-[#E2E6EC] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
            aria-label="Close modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="p-4 max-h-[80vh] overflow-y-auto">{children}</div>
      </div>
    </div>
  );
}

/* ── Async Job Progress Bar ── */
export function AsyncJobBanner({
  status,
  elapsedSec,
  error,
  onCancel,
  label = "Calculating on Modal compute",
}: {
  status: "idle" | "pending" | "running" | "succeeded" | "failed";
  elapsedSec: number;
  error?: string | null;
  onCancel?: () => void;
  label?: string;
}) {
  if (status === "pending" || status === "running") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="border border-[#E2E6EC] bg-white rounded-lg overflow-hidden"
      >
        <div className="grp-indeterminate" />
        <div className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-xs">
          <div className="flex items-center gap-2 text-[#334155]">
            <span className="inline-block w-2 h-2 rounded-full bg-[#C81E1A] animate-pulse" />
            <span className="font-medium">{label}</span>
            <span className="font-mono text-[#64748B] tabular-nums">({elapsedSec}s)</span>
          </div>
          {onCancel && (
            <button
              type="button"
              onClick={onCancel}
              className="text-xs font-medium text-[#64748B] hover:text-[#0F172A] cursor-pointer rounded px-1.5 py-0.5 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C81E1A]"
            >
              Cancel
            </button>
          )}
        </div>
      </div>
    );
  }
  if (status === "failed" && error) {
    return <Callout tone="fail" title="Execution failed">{error}</Callout>;
  }
  return null;
}

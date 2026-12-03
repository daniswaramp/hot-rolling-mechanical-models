# UI/UX Design System — GRP Mechanical Property Platform

> **Usage by Executing Agent:** Copy the token & rules specification below into `web/design-system/MASTER.md` at the start of Phase 1 and enforce every rule across all 14 tabs.

---

## 1. Aesthetic Direction: "Swiss Industrial Precision"

Inspired by the **PT Gunung Raja Paksi (GRP)** mark (`assets/grp.png` → `web/public/grp.png`)—whose geometric stencil lettering is sliced by a crisp 30° diagonal cut in pure **Signal Red (`#F4342E`)**—the interface adopts a **high-precision light-first engineering laboratory aesthetic** (referencing Leica, Hilti, Mettler-Toledo, and SBB Swiss technical systems):

* **Crisp White Canvas, Zero Visual Clutter:** Pure white (`#FFFFFF`) elevated cards resting on a cool alabaster workbench (`#F7F8FA`), separated by razor-sharp `1px` architectural hairlines (`#E2E6EC`). No heavy drop shadows, no purple gradients, no glassmorphism mush.
* **GRP Signal Red as Surgical Precision:** Red is the brand signature—never background noise. It anchors the **3px top structural brand rule**, the GRP logo, active navigation indicators, primary action CTAs, and active route pills.
* **Tabular Data Supremacy:** Metallurgists scan dozens of MPa, °C, wt%, and $C_{pk}$ numbers per screen. Every numeric value renders in **JetBrains Mono** with `font-variant-numeric: tabular-nums` so decimal points align vertically down every table and KPI strip.
* **Signature Motif:** A subtle `3px` GRP Signal Red (`#F4342E`) top edge bar across the application shell and a crisp `3px` red left accent bar on primary executive verdict/recipe cards, echoing the clean geometric authority of the GRP logo.

---

## 2. Color System & WCAG AA Contrast Audit

> [!IMPORTANT]
> **Critical Contrast & Semantic Separation Rule**
> Exact GRP Logo Red (`#F4342E`) achieves **3.88:1** contrast on `#FFFFFF`—compliant for large graphics, icons, borders, and the logo mark, but **below WCAG AA (4.5:1)** for small text or button labels.
> Furthermore, because the brand color is **red**, **brand red must never be confused with specification failure**. Follow the strict role separation below without exception.

### 2.1 Core Brand & Neutral Tokens

| Token | Hex | Contrast on `#FFFFFF` | Strict Usage Role |
|---|---|---:|---|
| `--grp-red-brand` | `#F4342E` | 3.88:1 *(large/graphic)* | Exact GRP logo mark, 3px top shell rule, 2px active tab underline, non-text graphic accents |
| `--grp-red-600` | `#C81E1A` | **5.86:1 (AA+)** | **Primary CTA button fill** (`#FFFFFF` label), active link text, active route pill, focus ring |
| `--grp-red-700` | `#9E1613` | **8.21:1 (AAA)** | Primary CTA hover/active fill, pressed states |
| `--grp-red-50` | `#FEF2F2` | — | Subtle selected tab tint, active sidebar pill tint |
| `--grp-red-100` | `#FEE2E2` | — | Hover tint on red ghost buttons, subtle highlight borders |
| `--bg-canvas` | `#F7F8FA` | — | Main viewport background (cool alabaster) |
| `--bg-surface` | `#FFFFFF` | — | Primary cards, data tables, sidebar rail, modals |
| `--bg-subtle` | `#F1F3F6` | — | Table group headers, code blocks, disabled inputs |
| `--border-hairline` | `#E2E6EC` | — | Default `1px` card/table borders |
| `--border-strong` | `#CBD5E1` | — | Input borders, interactive hover borders |
| `--ink-primary` | `#0F172A` | **17.4:1 (AAA)** | Primary headings, numerical values, table body |
| `--ink-secondary` | `#475569` | **7.58:1 (AAA)** | Field labels, unit labels, secondary metadata |
| `--ink-muted` | `#64748B` | **4.76:1 (AA)** | Captions, footnotes, placeholder text *(minimum floor—never lighter!)* |

### 2.2 Semantic Compliance Status Tokens (Distinct from Brand Red)

Rule: **Color is NEVER the sole indicator.** Every status pill pairs a distinct hue + border + Lucide SVG icon + uppercase monospace label:

| State | Text / Icon | Background | Border | Mandatory Icon & Label |
|---|---|---|---|---|
| **Compliant / Pass / Stable** | `#15803D` *(5.1:1)* | `#F0FDF4` | `#BBF7D0` | `CheckCircle2` + `COMPLIANT` / `PASS` / `IN-DOMAIN` |
| **Marginal / Extrapolation / Warning** | `#B45309` *(5.0:1)* | `#FFFBEB` | `#FDE68A` | `AlertTriangle` + `MARGINAL` / `EXTRAPOLATION` |
| **Non-Compliant / Fail / Drift Alert** | `#7F1D1D` *(10.2:1)* | `#FEF2F2` | `#FCA5A5` | `XCircle` + `FAIL` / `OUT OF SPEC` / `DRIFT ALERT` |
| **Informational / Coupled / Neutral** | `#1E40AF` *(8.6:1)* | `#EFF6FF` | `#BFDBFE` | `Info` + `COUPLED` / `INFO` |
| **Not Verifiable / Disabled** | `#475569` *(7.6:1)* | `#F1F5F9` | `#CBD5E1` | `MinusCircle` + `N/A` / `NOT VERIFIABLE` |

### 2.3 Data Visualization Palette (Plotly.js — Colorblind-Safe)

To prevent brand red from competing with scientific plots, charts use an **Engineering Cool-Primary + Warm-Alert** palette on pure white (`#FFFFFF`) plot backgrounds:

| Chart Role | Hex | Notes |
|---|---|---|
| Primary Series (Predicted / Nominal) | `#1D4ED8` | Deep Steel Blue (distinct from GRP chrome) |
| Secondary Series (Schedule B / Comparison) | `#0F766E` | Industrial Teal |
| Tertiary Series (3rd Property / Family) | `#6D28D9` | Muted Violet |
| Conformal / ± Deviation Shaded Band | `rgba(29, 78, 216, 0.14)` | Translucent steel blue ribbon |
| Spec Limit / Threshold Iso-Line | `#C81E1A` (dashed `dash: "dash"`) | GRP Crimson dashed line + inline annotation |
| Champion / Active Operating Point Marker | `#D97706` (Amber star/dot, `#0F172A` outline) | Pops unambiguously against blue contours |
| TreeSHAP Strengthening (+) vs Softening (−) | `#1D4ED8` (+) vs `#C81E1A` (−) | Diverging metallurgical drivers |
| 2D/3D Contour Colorscale | Sequential Steel-Slate (`#F8FAFC` → `#BFDBFE` → `#3B82F6` → `#1E3A8A`) | High readability with red dashed spec overlays |
| OOD / Extrapolation Mask | `rgba(100, 116, 139, 0.28)` hatched/stippled markers | Never obscures underlying contour numbers |

---

## 3. Typography System

* **Display & UI Sans:** `IBM Plex Sans` (`400`, `500`, `600`, `700`) — engineered precision, crisp small-size legibility, non-generic industrial heritage.
* **Numeric & Code Mono:** `JetBrains Mono` (`400`, `500`, `600`) — all predicted values, tolerances, chemistry wt%, temperatures, $C_{pk}$, SHA-256 hashes, and status pills.
* Loaded via `next/font/google` in `web/app/layout.tsx` (zero layout shift, self-hosted by Next.js).

```css
/* web/app/globals.css — Tailwind v4 @theme tokens */
@theme inline {
  --font-sans: var(--font-ibm-plex-sans), system-ui, sans-serif;
  --font-mono: var(--font-jetbrains-mono), ui-monospace, monospace;

  --color-grp-brand: #F4342E;
  --color-grp-primary: #C81E1A;
  --color-grp-primary-hover: #9E1613;
  --color-grp-tint: #FEF2F2;
  --color-canvas: #F7F8FA;
  --color-surface: #FFFFFF;
  --color-hairline: #E2E6EC;
  --color-ink: #0F172A;
  --color-ink-muted: #475569;
}
```

### Type Scale
* **Page Title (`H1`):** `22px` / `600` / tracking `-0.02em` (compact—maximizes above-the-fold data density)
* **Section Eyebrow:** `11px` / `600` / `UPPERCASE` / tracking `0.08em` / `--ink-muted` paired with `1px` right-extending hairline rule
* **KPI Lead Figure:** `24px–28px` / `JetBrains Mono` `600` / `tabular-nums`
* **Data Table Value:** `13.5px` / `JetBrains Mono` `500` / `tabular-nums` / right-aligned
* **Body & Input Labels:** `13.5px` / `IBM Plex Sans` `400–500` (mobile inputs ≥ `16px` under `640px` to prevent iOS zoom)

---

## 4. Application Shell & Layout Architecture

Instead of Streamlit's 14 cramped horizontal tabs that overflow and wrap unpredictably, use a **3-zone Engineering Workbench**:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ━━━ 3px GRP Signal Red (#F4342E) Top Brand Rule ━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
│ [GRP Logo]  Mechanical Property Platform   [Heavy Plate | Steckel Coil]      │
│             Engine: [Champion GBDT ▾]      ● Compute Ready / Waking (8s)...  │
├──────────────────────┬───────────────────────────────────────────────────────┤
│  PERSISTENT          │  GROUPED WORKSPACE NAVIGATION (Sticky Sub-Header)     │
│  SCHEDULE RAIL       │  OPERATIONS: [Simulator] [Spec Check] [Optimizer]     │
│  (320px collapsible  │  ANALYSIS:   [Surface] [Capability] [Precip] [Pass]   │
│   drawer on <1024px) │  PLANT OPS:  [Normalizing] [Batch] [Atlas] [Shadow]   │
│                      │  GOVERNANCE: [Retrain] [Diagnostics] [About]          │
│  • Chem Template ▾   ├───────────────────────────────────────────────────────┤
│  • Route Readout     │                                                       │
│    (TMCP / CR / AR)  │   MAIN WORKSPACE CANVAS (#F7F8FA, max-w-[1400px])     │
│  • Delivery (BN/AN)  │                                                       │
│  ▸ Geometry (4)      │   • Domain / OOD Notice Strip (if triggered)          │
│  ▾ Finishing Mill(3) │   • Compact KPI / Derived Metrics Ribbon (5 cards)    │
│  ▸ Cooling (2+auto)  │   • Primary Card(s): Tables / Controls / Plotly       │
│  ▸ Chemistry (14-15) │   • Collapsible TreeSHAP / Details Drawers            │
│  ▸ Training Stats    │                                                       │
│  • Reset Defaults    │                                                       │
└──────────────────────┴───────────────────────────────────────────────────────┘
```

### Navigation Grouping Rationale
All **14 tabs** remain 1-click accessible via a clean grouped navigation bar (or compact pill-bar with 4 semantic dividers: **Operations**, **Analysis**, **Plant Ops**, **Governance**) and clean URL routes (`/simulator`, `/spec-check`, `/optimizer`, `/surface`, `/capability`, `/precipitation`, `/pass-schedule`, `/normalizing`, `/batch`, `/atlas`, `/shadow`, `/retrain`, `/diagnostics`, `/about`) so engineers can bookmark/share any tab directly while keeping the Schedule Rail persistent across route transitions.

---

## 5. Cold-Start & Long-Job UX Choreography (Critical for Scale-to-Zero Modal)

Because Modal is configured **scale-to-zero always**, the first API call after idle takes **5–15 seconds**. The UI must make this feel intentional, smooth, and trustworthy—never frozen or broken:

1. **Silent Pre-Warm on App Mount:** On initial page load, `web/` fires a non-blocking `GET /api/health` request through the Next.js BFF to wake the Modal ASGI container while the user is reading/adjusting inputs.
2. **Header Compute Status Pill:**
   * `Warm` → Green dot + `Engine Warm` (cached in client for 4 min after last response)
   * `Waking` → Subtle pulsing amber ring + `Waking compute engine… (~5–15s)`
   * `Error` → Crimson dot + `Engine Offline` + `Retry` button
3. **Instant Client-Side Derived Physics Preview (0 ms):** While waiting for Modal ML inference on input changes, pure closed-form display formulas (`TB_Thickness`, `Boratto Tnr`, `Rolling Route AR/CR/TMCP`, `CE_IIW`, `P_cm`, `Ar3`, `σ_ss`, `true strain`, and client-cached `P01–P99` OOD check from `/api/v1/schema/{mill}`) update **instantly at 0 ms** in TypeScript (display-only—ML predictions always come from Modal).
4. **Debounced Live Scoring + Stale-While-Revalidating:** Simulator/Spec Check numeric inputs debounce at **350 ms** before calling `POST /api/v1/predict`. During re-scoring, keep previous prediction numbers visible at `opacity-60` with a slim red indeterminant progress bar along the top of the table (`animate-pulse` skeletons only on first empty load).
5. **Async Heavy Job Progress Bar:** Optimizer, Batch, Atlas, Shadow, and Retrain return `202 { job_id }` and poll `GET /api/v1/jobs/{job_id}` every `1.5 s` with an inline elapsed timer (`Running on Modal… 12s elapsed`), disabled submit button (`disabled={isPending}` to prevent double-submit), and graceful cancel/reset option.

---

## 6. Component & Accessibility Pre-Delivery Checklist

Every implemented page and component MUST pass:
- [ ] **Zero emoji icons** — strictly `lucide-react` (`16px` / `20px` consistent stroke `1.75`)
- [ ] **GRP Logo** rendered crisply from `web/public/grp.png` with explicit `alt="PT Gunung Raja Paksi (GRP)"` and aspect-ratio lock
- [ ] **`cursor-pointer`** on all clickable controls, tabs, accordion triggers, and selectable table rows
- [ ] **No layout-shifting hover transforms** — color/border transitions only (`transition-colors duration-150`)
- [ ] **Contrast verified:** Every body/table/muted label $\ge 4.5:1$ on `#FFFFFF` and `#F7F8FA`; primary red CTA uses `#C81E1A` (never `#F4342E`) with `#FFFFFF` text
- [ ] **Visible keyboard focus rings** (`focus-visible:ring-2 focus-visible:ring-[#C81E1A] focus-visible:ring-offset-2`)
- [ ] **Tabular numbers** (`font-mono tabular-nums`) on every numeric input, metric card, and table cell
- [ ] **Plotly.js loaded dynamically** (`next/dynamic` with `{ ssr: false }`) using a shared `GRP_PLOTLY_LAYOUT` white-surface template, responsive container sizing, and accessible fallback summary/CSV download
- [ ] **Responsive verification** at `375px` (drawer sidebar, stacked cards, no horizontal overflow), `768px`, `1024px`, and `1440px`
- [ ] **`prefers-reduced-motion`** disables pulse/shimmer animations

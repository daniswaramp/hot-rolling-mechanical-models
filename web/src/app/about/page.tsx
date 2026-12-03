import React from "react";
import { BookOpen, Layers, ShieldAlert, Cpu } from "lucide-react";
import { Callout, Card, SectionLabel } from "@/components/ui";

export default function AboutPage() {
  return (
    <div className="space-y-5 max-w-4xl">
      <div>
        <h1 className="text-xl font-semibold text-[#0F172A] tracking-tight">
          About the Dual-Mill Mechanical Property Platform
        </h1>
        <p className="text-xs text-[#475569] mt-0.5">
          Architecture, metallurgical modeling methodology, validation guarantees, and operational caveats.
        </p>
      </div>

      <Card className="p-5 space-y-3 text-sm leading-relaxed text-[#334155]">
        <div className="flex items-center gap-2 font-semibold text-[#0F172A]">
          <BookOpen className="w-4 h-4 text-[#C81E1A]" />
          <span>Dual-Route Scope</span>
        </div>
        <p>
          The platform predicts room-temperature tensile properties (Yield Strength, Tensile Strength,
          Elongation), Charpy V-Notch impact energy (0 °C, −20 °C, −40 °C plus DBTT interpolation),
          Through-Thickness Z-Test reduction of area, and normalized heat-treatment response across
          two production routes:
        </p>
        <ul className="list-disc pl-5 space-y-1 text-xs">
          <li>
            <strong>Heavy Plate Sequential Mill</strong>: 23,845 plates spanning 6 mm – 120 mm across As-Rolled,
            Control-Rolled, TMCP (ACC laminar cooling), and furnace Normalized (+N) delivery conditions.
          </li>
          <li>
            <strong>Steckel Mill HRC</strong>: 19,116 cleaned coils spanning 1.8 mm – 16 mm through reversing Steckel
            roughing/finishing, Runout Table cooling, and coiling.
          </li>
        </ul>
      </Card>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <Card className="p-4 space-y-2 text-xs leading-relaxed text-[#334155]">
          <div className="flex items-center gap-2 font-semibold text-sm text-[#0F172A]">
            <Layers className="w-4 h-4 text-[#C81E1A]" />
            <span>Pure Chemistry &amp; Process Features</span>
          </div>
          <p>
            Commercial specification strings are deliberately excluded from model inputs to prevent label
            leakage. Models learn strictly from slab/ladle chemistry, gauge and transfer-bar geometry,
            rolling temperatures, deformation strains, cooling intensity, Pickering solid-solution
            strengthening (σ_ss), Boratto T_nr, and phase boundaries (Ar_3, Ar_1).
          </p>
        </Card>

        <Card className="p-4 space-y-2 text-xs leading-relaxed text-[#334155]">
          <div className="flex items-center gap-2 font-semibold text-sm text-[#0F172A]">
            <Cpu className="w-4 h-4 text-[#C81E1A]" />
            <span>Zero-Leakage &amp; Conformal Uncertainty</span>
          </div>
          <p>
            All train/validation splits enforce <code className="font-mono">GroupShuffleSplit</code> by{" "}
            <code className="font-mono">Heat_ID</code> so sister plates/coils from the same melt never leak
            across splits. Adaptive Conformal Quantile Regression (CQR) widens 95% intervals automatically
            when rolling near Ar_3 or outside P01–P99 historical support.
          </p>
        </Card>
      </div>

      <SectionLabel>Caveats &amp; Certification Notice</SectionLabel>
      <Callout tone="warn" title="Decision-Support Advisory — Non-Endorsement">
        <div className="flex items-start gap-2 text-xs">
          <ShieldAlert className="w-4 h-4 text-[#B45309] shrink-0 mt-0.5" />
          <div>
            Predicted mechanical values, conformal intervals, and inverse-optimizer recipes are engineering
            decision aids only. Release certification to ASTM, JIS, EN, API, or customer specifications remains
            governed by physical coupon testing and authorized metallurgist sign-off. Model weights and inference
            runtimes are split cleanly between Next.js (Vercel BFF) and Modal serverless Python containers
            running the authoritative mill feature modules.
          </div>
        </div>
      </Callout>
    </div>
  );
}

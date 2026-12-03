import type { MillRoute, OodWarning } from "./types";

const num = (raw: Record<string, any>, key: string, fallback: number): number => {
  const v = Number(raw[key]);
  return Number.isFinite(v) ? v : fallback;
};

export function borattoTnr(raw: Record<string, any>): number {
  const c = Math.max(0, num(raw, "Chem_C", 0));
  const nb = Math.max(0, num(raw, "Chem_Nb", 0));
  const v = Math.max(0, num(raw, "Chem_V", 0));
  const ti = Math.max(0, num(raw, "Chem_Ti", 0));
  const al = Math.max(0, num(raw, "Chem_Al", 0));
  const si = Math.max(0, num(raw, "Chem_Si", 0));
  return (
    887.0 +
    464.0 * c +
    (6445.0 * nb - 644.0 * Math.sqrt(nb)) +
    (732.0 * v - 230.0 * Math.sqrt(v)) +
    890.0 * ti +
    363.0 * al -
    357.0 * si
  );
}

export function inferRollingRoute(raw: Record<string, any>): "TMCP" | "CR" | "AR" {
  const tnr = borattoTnr(raw);
  const hdr = num(raw, "ACC_Laminar_Header", num(raw, "ACC_Headers_n", 0));
  const frt = num(raw, "FM_Finish_Temp", 832);
  const entry = num(raw, "FM_Temp_Before_Rolling", 985);
  if (hdr > 0 && frt <= Math.max(tnr, 850)) return "TMCP";
  if (hdr <= 0 && (frt <= Math.max(tnr - 20, 860) || entry <= 960)) return "CR";
  return "AR";
}

export function postLaminarTemp(frt: number, headers: number, plateT: number): number {
  const t = frt - (176.0 * Math.max(headers, 0)) / Math.max(plateT, 1.0);
  return Math.min(850.0, Math.max(200.0, Math.round(t)));
}

export function computeClientPhysicsPreview(mill: MillRoute, raw: Record<string, any>) {
  const c = num(raw, "Chem_C", 0.17);
  const mn = num(raw, "Chem_Mn", 0.6);
  const si = num(raw, "Chem_Si", 0.15);
  const ni = num(raw, "Chem_Ni", 0.02);
  const cr = num(raw, "Chem_Cr", 0.04);
  const cu = num(raw, "Chem_Cu", 0.02);
  const ti = num(raw, "Chem_Ti", 0.002);
  const mo = num(raw, "Chem_Mo", 0.01);
  const v = num(raw, "Chem_V", 0.004);
  const n = num(raw, "Chem_N", 0.004);
  const b = num(raw, "Chem_B", 0.0);

  const sigma_ss =
    32 * mn + 84 * si + 43 * ni - 30 * cr + 38 * cu + 80 * ti + 11 * mo + 354 * n;
  const ce_iiw = c + mn / 6 + (cr + mo + v) / 5 + (ni + cu) / 15;
  const pcm = c + si / 30 + (mn + cu + cr) / 20 + ni / 60 + mo / 15 + v / 10 + 5 * b;
  const ar3 = 910 - 310 * c - 80 * mn - 20 * cu - 15 * cr - 55 * ni - 80 * mo;
  const ar1 = 723 - 10.7 * mn - 16.9 * ni + 29.1 * si + 16.9 * cr;

  const gauge = mill === "Plate" ? Math.max(num(raw, "Plate_T_mm", 16), 1) : Math.max(num(raw, "Coil_T_mm", 6), 1);
  const tbRatio = num(raw, "TB_Ratio", mill === "Plate" ? 2.56 : 4.13);
  const tbThick = tbRatio * gauge;
  const frt = mill === "Plate" ? num(raw, "FM_Finish_Temp", 832) : num(raw, "Temp_FT_Avg_C", 835);
  const tnr = borattoTnr(raw);
  const route = mill === "Plate" ? inferRollingRoute(raw) : null;
  const true_strain =
    mill === "Plate"
      ? Math.log(Math.max(num(raw, "Slab_T_mm", 218), gauge) / gauge)
      : Math.log(Math.max(tbThick, gauge) / gauge);

  return {
    sigma_ss,
    ce_iiw,
    pcm,
    ar3,
    ar1,
    frt_minus_ar3: frt - ar3,
    tnr,
    route,
    tb_thick_mm: tbThick,
    true_strain,
  };
}

export function checkClientOod(
  mill: MillRoute,
  raw: Record<string, any>,
  domain: Record<string, { p01?: number; p99?: number }> | undefined
): OodWarning[] {
  if (!domain) return [];
  const eff = { ...raw };
  if (mill === "Plate" && eff.TB_Ratio !== undefined) {
    eff.TB_Thickness_mm = num(eff, "TB_Ratio", 2.56) * num(eff, "Plate_T_mm", 16);
  } else if (mill === "HRC" && eff.TB_Ratio !== undefined) {
    eff.TB_Thick_mm = num(eff, "TB_Ratio", 4.13) * num(eff, "Coil_T_mm", 6);
  }
  const out: OodWarning[] = [];
  for (const [param, b] of Object.entries(domain)) {
    if (!(param in eff) || b.p01 == null || b.p99 == null) continue;
    const val = Number(eff[param]);
    if (!Number.isFinite(val)) continue;
    if (val < b.p01) out.push({ param, val, direction: "below P01", bound: b.p01, p01: b.p01, p99: b.p99 });
    else if (val > b.p99) out.push({ param, val, direction: "above P99", bound: b.p99, p01: b.p01, p99: b.p99 });
  }
  return out;
}

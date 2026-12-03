import { create } from "zustand";
import type { MillRoute, PredictResponse } from "@/lib/types";
import { inferRollingRoute, postLaminarTemp } from "@/lib/physics-preview";

export const DEFAULT_PLATE_RAW: Record<string, number | string> = {
  Slab_T_mm: 218.0,
  Plate_T_mm: 16.0,
  Plate_W_mm: 1889.0,
  TB_Ratio: 2.56,
  FM_Temp_Before_Rolling: 985.0,
  FM_Finish_Temp: 832.0,
  FM_Last_Pass_Drafting: 4.0,
  ACC_Laminar_Header: 8.0,
  ACC_Temp_Post_Laminar: 744.0,
  Chem_C: 0.177,
  Chem_Mn: 0.613,
  Chem_Si: 0.151,
  Chem_P: 0.0121,
  Chem_S: 0.005,
  Chem_Al: 0.03,
  Chem_Nb: 0.002,
  Chem_V: 0.0039,
  Chem_Ti: 0.002,
  Chem_Cu: 0.0175,
  Chem_Ni: 0.02,
  Chem_Cr: 0.043,
  Chem_Mo: 0.01,
  Chem_N: 0.0042,
};

export const DEFAULT_HRC_RAW: Record<string, number> = {
  Coil_T_mm: 6.0,
  Coil_W_mm: 1200.0,
  TB_Ratio: 4.13,
  Temp_Transfer_Bar_C: 937.0,
  Temp_FT_Avg_C: 835.0,
  Temp_CT_Top_C: 595.0,
  Temp_CT_Bot_C: 558.0,
  Chem_C: 0.176,
  Chem_Mn: 0.581,
  Chem_Si: 0.127,
  Chem_P: 0.015,
  Chem_S: 0.005,
  Chem_Al: 0.036,
  Chem_Nb: 0.001,
  Chem_V: 0.004,
  Chem_Ti: 0.002,
  Chem_Cu: 0.02,
  Chem_Ni: 0.02,
  Chem_Cr: 0.03,
  Chem_Mo: 0.005,
  Chem_N: 0.004,
  Chem_B: 0.0,
};

export interface PinnedBaseline {
  raw: Record<string, any>;
  preds: PredictResponse["predictions"];
  ind: PredictResponse["physical_indicators"];
  engine: string;
  pinnedAt: string;
}

interface ScheduleState {
  mill: MillRoute;
  engine: string;
  schedules: Record<MillRoute, Record<string, number>>;
  gradeTemplate: Record<MillRoute, string>;
  postLaminarAuto: boolean;
  deliveryCondition: "AR" | "N";
  pinnedBaseline: Record<MillRoute, PinnedBaseline | null>;
  mobileRailOpen: boolean;
  computeStatus: "idle" | "waking" | "warm" | "error";
  computeError: string | null;
  lastWarmAt: number | null;
  tabCache: Record<string, any>;

  setMill: (mill: MillRoute) => void;
  setEngine: (engine: string) => void;
  setGradeTemplate: (mill: MillRoute, templateName: string) => void;
  setField: (mill: MillRoute, key: string, value: number) => void;
  applyGradeChemistry: (mill: MillRoute, templateName: string, chem: Record<string, number>, bounds: Record<string, [number, number]>) => string[];
  setPostLaminarAuto: (auto: boolean) => void;
  setDeliveryCondition: (cond: "AR" | "N") => void;
  resetSchedule: (mill: MillRoute) => void;
  pinBaseline: (mill: MillRoute, baseline: PinnedBaseline) => void;
  clearBaseline: (mill: MillRoute) => void;
  setMobileRailOpen: (open: boolean) => void;
  setComputeStatus: (status: "idle" | "waking" | "warm" | "error", error?: string | null) => void;
  setTabCache: (key: string, val: any) => void;
  getEffectiveRaw: (mill?: MillRoute) => Record<string, any>;
}

export const useScheduleStore = create<ScheduleState>((set, get) => ({
  mill: "Plate",
  engine: "Champion GBDT (Recommended)",
  schedules: {
    Plate: { ...(DEFAULT_PLATE_RAW as Record<string, number>) },
    HRC: { ...DEFAULT_HRC_RAW },
  },
  gradeTemplate: {
    Plate: "Custom",
    HRC: "Custom",
  },
  postLaminarAuto: true,
  deliveryCondition: "AR",
  pinnedBaseline: { Plate: null, HRC: null },
  mobileRailOpen: false,
  computeStatus: "idle",
  computeError: null,
  lastWarmAt: null,
  tabCache: {},

  setMill: (mill) => set({ mill }),
  setEngine: (engine) => set({ engine }),
  setGradeTemplate: (mill, templateName) =>
    set((s) => ({ gradeTemplate: { ...s.gradeTemplate, [mill]: templateName } })),
  setField: (mill, key, value) =>
    set((s) => {
      const next = { ...s.schedules[mill], [key]: value };
      if (
        mill === "Plate" &&
        s.postLaminarAuto &&
        (key === "FM_Finish_Temp" || key === "ACC_Laminar_Header" || key === "Plate_T_mm")
      ) {
        next.ACC_Temp_Post_Laminar = postLaminarTemp(
          Number(next.FM_Finish_Temp),
          Number(next.ACC_Laminar_Header),
          Number(next.Plate_T_mm)
        );
      }
      return { schedules: { ...s.schedules, [mill]: next } };
    }),

  applyGradeChemistry: (mill, templateName, chem, bounds) => {
    const clipped: string[] = [];
    set((s) => {
      const next = { ...s.schedules[mill] };
      for (const [k, v] of Object.entries(chem)) {
        if (!(k in next)) continue;
        const [lo, hi] = bounds[k] || [-Infinity, Infinity];
        const clamped = Math.min(Math.max(Number(v), lo), hi);
        if (Math.abs(clamped - Number(v)) > 1e-9) {
          clipped.push(k.replace("Chem_", ""));
        }
        next[k] = clamped;
      }
      return {
        schedules: { ...s.schedules, [mill]: next },
        gradeTemplate: { ...s.gradeTemplate, [mill]: templateName },
      };
    });
    return clipped;
  },

  setPostLaminarAuto: (auto) =>
    set((s) => {
      if (!auto) return { postLaminarAuto: false };
      const plate = { ...s.schedules.Plate };
      plate.ACC_Temp_Post_Laminar = postLaminarTemp(
        Number(plate.FM_Finish_Temp),
        Number(plate.ACC_Laminar_Header),
        Number(plate.Plate_T_mm)
      );
      return { postLaminarAuto: true, schedules: { ...s.schedules, Plate: plate } };
    }),

  setDeliveryCondition: (deliveryCondition) => set({ deliveryCondition }),

  resetSchedule: (mill) =>
    set((s) => ({
      schedules: {
        ...s.schedules,
        [mill]: mill === "Plate" ? { ...(DEFAULT_PLATE_RAW as Record<string, number>) } : { ...DEFAULT_HRC_RAW },
      },
      gradeTemplate: { ...s.gradeTemplate, [mill]: "Custom" },
      ...(mill === "Plate" ? { postLaminarAuto: true, deliveryCondition: "AR" as const } : {}),
    })),

  pinBaseline: (mill, baseline) =>
    set((s) => ({ pinnedBaseline: { ...s.pinnedBaseline, [mill]: baseline } })),

  clearBaseline: (mill) =>
    set((s) => ({ pinnedBaseline: { ...s.pinnedBaseline, [mill]: null } })),

  setMobileRailOpen: (mobileRailOpen) => set({ mobileRailOpen }),

  setComputeStatus: (computeStatus, computeError = null) =>
    set((s) => ({
      computeStatus,
      computeError,
      lastWarmAt: computeStatus === "warm" ? Date.now() : s.lastWarmAt,
    })),

  setTabCache: (key, val) =>
    set((s) => ({ tabCache: { ...s.tabCache, [key]: val } })),

  getEffectiveRaw: (millArg) => {
    const s = get();
    const m = millArg || s.mill;
    const raw: Record<string, any> = { ...s.schedules[m] };
    if (m === "Plate") {
      raw.TB_Thickness_mm = Number(raw.TB_Ratio) * Number(raw.Plate_T_mm);
      if (s.postLaminarAuto) {
        raw.ACC_Temp_Post_Laminar = postLaminarTemp(
          Number(raw.FM_Finish_Temp),
          Number(raw.ACC_Laminar_Header),
          Number(raw.Plate_T_mm)
        );
      }
      raw.Rolling_Type = inferRollingRoute(raw);
      raw.Delivery_Condition = s.deliveryCondition;
    } else {
      raw.TB_Thick_mm = Number(raw.TB_Ratio) * Number(raw.Coil_T_mm);
    }
    return raw;
  },
}));

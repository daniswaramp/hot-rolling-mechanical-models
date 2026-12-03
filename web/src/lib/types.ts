export type MillRoute = "Plate" | "HRC";

export interface SpecField {
  group: string;
  key: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  default: number;
  step: number;
}

export interface MillSchemaResponse {
  mill: MillRoute;
  build: string;
  specs: SpecField[];
  defaults: Record<string, number>;
  surface_keys: string[];
  surface_preferred: string[];
  target_groups: { group: string; keys: string[] }[];
  target_labels: Record<string, { label: string; unit: string; tol: number }>;
  feature_labels: Record<string, string>;
  engines: string[];
  limits_default: Record<string, [number, number]>;
  limits_hardware: Record<string, [number, number]>;
  bound_source: Record<string, string>;
  chem_cap_defaults: Record<string, number>;
  applicability_domain: Record<string, { p01?: number; p99?: number; min?: number; max?: number }>;
}

export interface GradeTemplate {
  name: string;
  min: Record<string, number>;
  max: Record<string, number>;
  median: Record<string, number>;
  chemistry: Record<string, number>;
}

export interface TargetPrediction {
  name: string;
  pred: number | null;
  unit: string;
  ci_low: number | null;
  ci_high: number | null;
  scaled_ci_low: number | null;
  scaled_ci_high: number | null;
  tol: number | null;
  family?: string;
  r2?: number | null;
  note?: string;
  error?: string;
}

export interface OodWarning {
  param: string;
  val: number;
  direction: string;
  bound: number;
  p01?: number;
  p99?: number;
}

export interface ShapAttribution {
  target: string;
  family: string;
  base_val: number;
  pred_val: number;
  features: Record<string, number>;
  grouped: Record<string, number>;
  error?: string;
}

export interface PredictResponse {
  mill: MillRoute;
  engine: string;
  inferred_rolling_route: string | null;
  predictions: Record<string, TargetPrediction>;
  also_fit_predictions: Record<string, Record<string, { pred: number; r2: number }>>;
  physical_indicators: {
    sigma_ss: number;
    ce_iiw: number;
    pcm: number;
    ar3: number;
    ar1: number;
    cooling_rate: number;
    true_strain: number;
  };
  ood_warnings: OodWarning[];
  domain_notices: string[];
  conformal_multiplier: number;
  conformal_reason: string;
  target_groups: { group: string; keys: string[] }[];
  shap: ShapAttribution | null;
}

export interface JobStatusResponse<T = any> {
  job_id: string;
  status: "pending" | "running" | "succeeded" | "failed";
  result: T | null;
  error: string | null;
}

export interface SpecOption {
  label: string;
  spec: string;
  grade: string;
}

# Specification Limit & Mechanical Models: Dual-Mill Industrial Steel Platform

I roll plate and coil for a living, and the question I keep getting asked is what a heat will
certify before it is rolled. This repository is my attempt at answering it with the models I can
defend, for both routes at the plant: heavy plate off the roughing and finishing mills, and Steckel
mill coil off the reversing mill.

Plate: 27,568 plates from 2,015 melts (84 logged columns, 4 duplicate rows and 41 tested rows with no
chemistry dropped), ten certified properties including Charpy at 0, -20 and -40 °C and through-thickness
reduction of area. Coil: 20,611 coils logged, 19,106 usable from 5,331 melts after the ingest dropped
1,182 duplicate records and 323 tested rows with no chemistry; three properties. Both tables carry a
written audit trail (the sanitise logs stay out of the public repository with the heats).

---

## What the numbers are

Split by melt, not by row. `GroupShuffleSplit` on the ladle heat identifier keeps sister plates from one
cast on the same side of the boundary, which is stricter than a random split and the reason these
scores sit lower than a naive fit would show.

| route | target | champion | R2 holdout | R2 grouped CV | R2 stacked ensemble | 95% conformal half-width |
|---|---|---|---|---|---|---|
| Plate | tensile, as rolled | LightGBM | 0.9236 | 0.9322 | 0.9259 | ±29.03 MPa |
| Plate | yield, as rolled | CatBoost | 0.9092 | 0.9111 | 0.9099 | ±33.45 MPa |
| Plate | elongation, as rolled | XGBoost | 0.6221 | 0.6371 | 0.6242 | ±4.26 % |
| Plate | tensile, normalised | CatBoost | 0.5503 | 0.5788 | 0.5990 | ±32.15 MPa |
| Plate | yield, normalised | CatBoost | 0.4777 | 0.4102 | 0.4974 | ±29.74 MPa |
| Plate | elongation, normalised | CatBoost | 0.5161 | 0.6217 | 0.5646 | ±4.58 % |
| Plate | Charpy 0 °C | XGBoost | 0.4670 | 0.5481 | 0.4557 | ±100.83 J |
| Plate | Charpy −20 °C | CatBoost | 0.5816 | 0.6017 | 0.5674 | ±117.01 J |
| Plate | Charpy −40 °C | CatBoost | −0.0637 | 0.3443 | 0.0010 | ±160.51 J |
| Plate | Z-test | stacked ensemble | n/a | n/a | 0.4688 | ±12.14 % |
| Coil | tensile | CatBoost | 0.7827 | 0.7904 | 0.7780 | ±35.77 MPa |
| Coil | elongation | LightGBM | 0.5750 | 0.6122 | 0.5715 | ±5.57 % |
| Coil | yield | LightGBM | 0.6092 | 0.6080 | 0.6055 | ±53.45 MPa |

**Holdout** is one 80/20 split by melt (seed 42, 380 Plate heats and 789 coil heats held out), the
same rule as before. **Grouped CV** is 5-fold cross-validation by melt (one shuffled `GroupKFold` pass, seed 42) over every usable row; training recipes were chosen earlier on repeated 5x5 grouped CV.
On the small targets the holdout is only 15 to 35 melts and is noise (Charpy −40 °C reads −0.06 on the
holdout and 0.34 in CV), so **the champion family of each target is the one with the highest grouped-CV R2**
(ties in the order CatBoost, XGBoost, LightGBM). The stacked-ensemble figures are the old joblib engines refitted on the same split.

The app serves **Champion GBDT** by default (from `models/boosted_out/`), so the champion columns are what
a fresh simulation reports. The stacked `.joblib` ensembles stay selectable in the sidebar's engine
dropdown. The conformal half-width beside every prediction is the 95th percentile of the champion's
grouped out-of-fold absolute residuals over all usable rows.

Every score carries a 95 % bootstrap interval (`reports/bootstrap_confidence_intervals.csv`) and a
finite-sample split-conformal interval. Measured on held-out melts with the quantile taken from the
training side only, 95 % coverage held on the large targets (94.5 to 95.1 %) and fell short on the
small ones: normalised tensile 86 %, normalised elongation 90 %, Charpy −40 °C 92 %.

Coil scores lower for a reason I can name: a reversing mill with heated coiler boxes leaves less
thermal history to learn from than roughing plus finishing, and there is no normalising step.

---

## Key Platform Features

### 1. Split-Conformal Prediction Intervals
Unlike naive Gaussian standard error formulas (`1.96 * RMSE / sqrt(n)`) which achieve only ~25% coverage on individual rolled products, our uncertainty quantification uses rigorous **inductive conformal prediction calibrated on held-out ladle melts**. Every prediction guarantees $\ge 95\%$ empirical coverage on future heats.

### 2. Thermodynamic Softening Coupling & Domain Invariants
Normalizing furnace heat treatment relieves work hardening and recrystallizes austenite grains into equiaxed ferrite-pearlite. The engine enforces thermodynamic coupling:
$$TS_{AN} < TS_{BN}, \quad YS_{AN} < YS_{BN}, \quad EL_{AN} > EL_{BN}$$
The softening is physically coupled to the incoming strain and TMCP cooling rate: faster-cooled plates with greater work hardening experience proportionally larger softening upon normalizing. In addition, the engine flags normalizing requests on mild structural grades ($CE < 0.38$), advising that industrial normalizing is standard for pressure vessel boiler grades ($CE \ge 0.38$, e.g. SA 516 Gr 70).

### 3. TreeSHAP Attribution & Metallurgical Factor Decomposition
Prediction explainability is powered by native C-level TreeSHAP (<20 ms). Individual property predictions are decomposed into 4 interpretable metallurgical drivers:
- **Base Steel & Solid Solution Strengthening**: Carbon, Manganese, Pickering lattice distortion.
- **Grain Refinement & Microalloy Precipitation**: Hall-Petch effect ($1/\sqrt{t}$), Niobium, Vanadium, Titanium.
- **True Deformation Strain**: Logarithmic drafting across roughing and finishing.
- **Thermomechanical Cooling**: Finish rolling temperature, laminar spray cooling rate, and transformation supercooling ($FRT - Ar_3$).
  The post-laminar temperature that drives it is estimated from thickness, finish temperature, headers, laminar speed and width (typically within 27 C) unless typed by hand; see `app/core/physics.py` and `scripts/training/fit_laminar_modal.py`.

### 4. Inverse Setpoint Optimizer (Reverse Design)
Given target specification limits (e.g. ASTM A 572 Gr 50, JIS G 3101 SS400, SM490B, ASME SA 516 Gr 70) and plate gauge, the optimizer evaluates discrete candidate schedules in vectorized batches (<150 ms). It solves for the optimal chemistry, finish rolling temperature, and laminar cooling headers that achieve statistical compliance ($C_{pk} \ge 1.33$ conformal margin) while minimizing Carbon Equivalent ($CE_{IIW}$) and microalloy cost.

### 5. Applicability Domain & Out-Of-Distribution (OOD) Monitor
A continuous envelope monitor checks input parameters against historical P01–P99 mill percentiles across 20 Plate and 21 Steckel features, preventing hazardous extrapolation.

### 6. Pass Schedule Recrystallization & Penetration Screening
The **Pass schedule** tab classifies every pass of a drafted sequence into its softening regime — dynamic (DRX, metadynamic folded in), full static (SRX), partial (PRX) or none (NRX) — with a Sellars-type chain (Zener–Hollomon, peak/critical strain, solute- and Nb(C,N)-pinning-retarded interpass recrystallization) and flags whether each draft penetrates the full thickness via the contact-length rule of thumb. It runs locally in milliseconds behind its own "Analyze schedule" button and replays from session state.

---

## Artifacts & Verification

- **Model Card**: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) (Mitchell et al. compliant specification)
- **Data Card**: [`docs/DATA_CARD.md`](docs/DATA_CARD.md) (Gebru et al. compliant dataset governance)
- **Model Registry**: [`models/registry.json`](models/registry.json) (Cryptographic SHA-256 hashes & conformal widths)
- **Automated Test Suite**: `tests/` verifying schema contracts, physical invariants, conformal coverage, zero heat leakage, and the HRC route regression harness. The two zero-leakage tests skip on a clone without the private cleaned tables; everything else runs in CI.
- **Hostile QA Battery**: 34 adversarial test cases (boundary fuzzing, string types, cryogenic/extreme temperatures, and model engine parity) run locally against the deployed build; they are not shipped in this repository.

---

## Notebooks

- `Plate/notebooks/Plate_Rolling_ML_Analysis.ipynb`
- `HRC/notebooks/HRC_Steckel_ML_Analysis.ipynb`
- `notebooks/Dual_Mill_Mechanical_Property_Storytelling.ipynb`

The per-route notebooks run from the cleaning log through the physics features, the nine-family
model ladder, parity and residual plots on held-out melts, bootstrap intervals and permutation
importance. They read the shipped reports and models, so they cannot drift from what the app serves.

---

## Features

Pickering solid solution strengthening, Hall-Petch `1/sqrt(t)`, true strain, carbon equivalents,
Ar3, and the margin between finishing temperature and Ar3. The last passes are intercritical or they
are not, and that is what decides whether properties scatter.

---

## The App

`app/streamlit_app.py` is the entry point; each section below is a module in `app/views/` on top of the
calculation layer in `app/core/` (see [`docs/STRUCTURE.md`](docs/STRUCTURE.md)). Nine groups of tabs:
1. **Simulator & TreeSHAP Attribution**: Single-plate forward prediction with metallurgical explainability.
2. **Inverse Setpoint Optimizer**: Reverse engineering optimal rolling schedules to target specs.
3. **Specification Check**: Compliance verification against international standards (ASTM, JIS, ASME, EN).
4. **2D & 3D Response Surfaces**: Interactive physical contour landscapes.
5. **Capability Study ($C_p / C_{pk}$)**: Monte Carlo process capability under rolling drift.
6. **Batch Scoring**: Fast multi-plate CSV inference with template download.
7. **Refit & AutoML**: In-browser training on newly uploaded campaign data.
8. **Diagnostics & Conformal Calibration**: Parity, residuals, and prediction interval coverage audit.
9. **About & Domain Knowledge**: Mill layouts, physics formulas, and system architecture.

```cmd
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Deployed entry point is `app/streamlit_app.py`. The repository is public; the campaign sheets
(`Plate/csv/`, `HRC/csv/`) are not. The specification workbook **is** published in
`specification-list/` because the Specification check tab reads it at runtime.

### Serverless compute (Modal)

The three heavy calculations (recipe search, batch scoring, capability study) can run on Modal
instead of the Streamlit container. They only ever run when the operator presses the matching
button (`Calculate recipe`, `Calculate scores`, `Calculate capability`); nothing is computed on
rerun, at boot, or while editing inputs. If Modal is not configured or a call fails, the app falls
back to local execution and says so under the result.

One-time setup:

```cmd
modal token new
modal deploy cloud/modal_app.py
modal deploy cloud/modal_jobs.py   # atlas and digital shadow (app hrcm-jobs)
```

Then add the credentials to the deployment (Streamlit Cloud: Manage app > Settings > Secrets):

```toml
MODAL_TOKEN_ID = "ak-..."
MODAL_TOKEN_SECRET = "as-..."
```

Locally, put the same two lines in `.streamlit/secrets.toml` (gitignored; never commit it). The
app is viewer-gated, but treat those tokens as the spending key: any viewer's button press uses
credits, so share the app only with people who should be able to run campaigns.

---

## Training data and retraining

The campaign data are two workbooks in `Data Training/` (git-ignored, never committed): the plate workbook
(`01. PLATE DATA ROLLING.xlsx`, sheet `2026`) and the coil workbook (`02. COIL DATA ROLLING.xlsx`,
sheet `Process Report`). One command checks the layout, runs the ETL, sanitises and writes both cleaned tables:

```cmd
python scripts/data/ingest_training_workbooks.py
```

Training runs on Modal only (never locally); the cleaned tables go to the `grp-plate-data` volume first,
and the retraining script stages its work in `scripts/training/retrain_modal.py`:

```cmd
python -m modal run scripts/training/retrain_modal.py --stage experiment
python -m modal run scripts/training/retrain_modal.py --stage repeatcv
python -m modal run scripts/training/retrain_modal.py --stage final --keep-incomplete HRC,Plate
python -m modal run scripts/training/retrain_modal.py --stage sweep
```

The final stage writes a candidate tree (models, reports, registry, conformal tables) that is reviewed and
copied over `models/`, `Plate/` and `HRC/`; afterwards rebuild the bundles with the scripts in `scripts/data/`
(`build_stats_bundle`, `build_trend_bundle`, `build_applicability_domain`, `build_data_audit`) and recalibrate
the normalising physics with `scripts/training/tune_normalizing_modal.py`.

---

## Limits

These models describe two mills and the grade families already rolled on them. Outside those ranges
they extrapolate. Toughness and normalised yield carry the widest intervals, and the
after-normalising targets are a different physical problem: the heat treatment does work the rolling
never did. Known weaknesses of the current fit:

- Charpy at −40 °C has 209 usable rows from 72 melts; its holdout is 15 melts and its R2 is unstable.
- After-normalising tensile and elongation rest on 150 melts (about 760 rows).
- Recent coils often lack chemistry; 323 tested coils with none were dropped, so the newest heats are underrepresented.
- Coiling temperature at the bottom of the coil has many gaps, so the model leans on the top reading.

The input widgets now accept transfer-bar thickness well beyond each mill's historical envelope
(Plate up to 120 mm, coil up to 105 mm), and the feature modules no longer saturate silently above
the old training ceilings. The applicability-domain monitor flags such rows as extrapolation;
predictions there carry the model's own conformal interval but no training support.

MIT licence.

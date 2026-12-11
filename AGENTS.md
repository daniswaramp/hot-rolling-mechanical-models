# AGENTS.md — Autonomous Agent Knowledge Base & Architecture Guide
## Dual-Mill Steel Mechanical Property Modeling: Heavy Plate & Steckel Mill HRC

> [!IMPORTANT]
> **To Any Future AI Agent Reading This File**:
> This document defines the exact architecture, data contracts, domain metallurgy physics, zero-leakage validation constraints, and execution workflows of this repository. Follow all rules and invariants outlined below without exception.

---

## 1. Repository Identity & High-Level Scope

This repository is an industrial machine learning platform designed to predict room-temperature mechanical tensile properties (**Yield Strength $YS$**, **Tensile Strength $TS$**, **Elongation $EL$**), **Impact Toughness** (Charpy V-Notch at 0 °C, −20 °C, −40 °C), and **Through-Thickness Reduction of Area ($Z$-Test)** from slab chemistry, rolling schedules, and thermal cooling regimes.

The platform is partitioned into two distinct steel rolling product routes:
1. **`Plate\` (Heavy Plate Sequential Rolling)**:
   - **Product**: Thick structural, pressure vessel, and offshore steel plates (gauge $6\text{ mm} - 120\text{ mm}$).
   - **Process**: Reheating furnace $\rightarrow$ Roughing mill $\rightarrow$ Finishing mill $\rightarrow$ Accelerated Cooling (ACC Laminar headers) $\rightarrow$ As-Rolled / TMCP (Before Normalizing) and optional furnace heat treatment (After Normalizing).
   - **Active Dataset** (2026-12 campaign): 27,568 usable plates from 2,015 melts, ingested from
     `Data Training\01. PLATE DATA ROLLING.xlsx` (sheet `2026`) (27,613 rows; 4 duplicates and 41 tested rows with no chemistry dropped).
2. **`HRC\` (Steckel Mill Hot Rolled Coil)**:
   - **Product**: Continuous hot-rolled strip coiled into coils (gauge $2.5\text{ mm} - 16\text{ mm}$).
   - **Process**: Reheating furnace $\rightarrow$ Plate/Roughing mill $\rightarrow$ 4-high reversing Steckel Mill (with heated mandrel coiler boxes) $\rightarrow$ Runout Table (ROT) laminar spray cooling $\rightarrow$ Downcoiler.
   - **Active Dataset** (2026-12 campaign): 19,106 usable coils from 5,331 melts, ingested from
     `Data Training\02. COIL DATA ROLLING.xlsx` (sheet `Process Report`) (20,611 rows; 1,182 duplicates and 323 tested rows with no chemistry dropped).

One surface sits on top of those pipelines:

- **`app\`** is the operator-facing Streamlit application (deployed from this repository's `main`
  branch to Streamlit Community Cloud). It scores a schedule through the mill's own feature module,
  checks it against the GRP specification workbook, inverts the model to propose setpoints, and draws
  response surfaces. It never reimplements feature engineering. Its layout is mapped in
  [`docs/STRUCTURE.md`](docs/STRUCTURE.md).


---

## 2. Inviolable Architectural Invariants

Whenever modifying or extending this codebase, maintain these design constraints:

1. **Root Directory Discipline**:
   - The root holds a fixed tree: `app/`, `cloud/`, `scripts/`, `Plate/`, `HRC/`, `models/`, `docs/`,
     `tests/`, `specification-list/`, `assets/`, `notebooks/`, `.streamlit/`, and the top-level
     `AGENTS.md`, `CLAUDE.md`, `README.md`, `requirements.txt` and `pytest.ini`.
   - `app/streamlit_app.py` (the entry file), `requirements.txt` and `.streamlit/` must stay where
     they are: Streamlit Community Cloud deploys `main` from exactly those paths.
   - Do not drop loose Python scripts, temporary `.joblib` files, or CSVs in the root. Scratch work
     belongs in a subfolder or a temp directory.
2. **Python Code Placement**:
   - Plate Python scripts strictly reside in [`Plate\script\`](Plate/script) and HRC Python scripts in
     [`HRC\script\`](HRC/script). Those feature modules are frozen and the shipped pickles import
     `script.ml...` (see `docs/HANDOFF.md`, traps 3 and 7): do not move or rename them.
   - App code lives in `app\core\` (calculation, no page code, never imports `views` or the entry
     script) and `app\views\` (one module per tab). Offline builders are in `scripts\data\`,
     Modal training scripts in `scripts\training\`, Modal deployments in `cloud\`.
3. **No Excel COM**:
   - All Excel operations are 100% pure Python using `python-calamine` (Rust-based Excel parser, ~8-14s extraction for 24,000 rows) with fallback to `openpyxl`.
   - Never import `win32com.client`.
4. **Cloud Compute Delegation (Modal Cloud)**:
   - Heavy training, hyperparameter optimization, and 100-iteration bootstrapping must **NEVER run on the local machine**.
   - Cloud execution is handled via `python -m modal run <module>\script\ml\modal_runner.py` (spawning remote Debian containers with 4-8 vCPUs and up to 16 GB RAM). The extra Modal training scripts (`scripts\training\`) follow the same rule.
   - Local fallback is disabled to protect local CPU/RAM.
   - The **app's** heavy calculations (recipe search, Pareto frontier, robust CVaR study, batch
     scoring, capability study) take a second,
     separate Modal path: `cloud\modal_app.py` deploys the app `hrcm-compute`, `app\core\remote_compute.py`
     dispatches to it (`cloud\modal_jobs.py` deploys `hrcm-jobs` for the atlas and the shadow; keep both
     app names, the deployed functions are looked up by them). Those calls are spent only from an explicit button press ("Calculate",
     "Calculate scores", "Calculate capability") — never on a rerun and never at boot — and they fall
     back to local compute whenever the package, the credentials or the deployed app is missing, so
     the public demo keeps working. Per-keystroke simulator predictions stay local.
5. **Zero Data Leakage Group Splitting**:
   - Multiple plates or coils are cut from the same melt heat.
   - **Never use random k-fold or train_test_split**.
   - Always use `GroupShuffleSplit` on `Heat_ID` so all sister plates/coils from the same heat remain exclusively in Train or Validation.
   - Known exception: the in-app refit (`app\views\retrain.py`, `view_retrain`) falls back to a random row
     split when the uploaded sheet carries 50 or fewer distinct `Heat_ID` values. Treat those R² figures
     as optimistic, and prefer a sheet with real heat identifiers.
6. **Training Data Ingest (2026-12)**:
   - The two campaign workbooks live in `Data Training\` (git-ignored, never committed). `python scripts\data\ingest_training_workbooks.py` verifies their layout, runs the ETL, sanitises and writes `Plate\csv\plate_rolling_2026_cleaned.csv` and `HRC\csv\steckel_mill_cleaned.csv` (idempotent; prints aggregates only; logs go to `Data Training\ingest_logs\`). It needs `python-calamine`.
   - Retraining is Modal only: `python -m modal run scripts\training\retrain_modal.py --stage experiment|repeatcv|final|sweep` (`--keep-incomplete HRC,Plate`), then copy the candidate tree over `models\`, `Plate\{models,reports}`, `HRC\{models,reports}` and rebuild the bundles. Modal images that mount the repo must ignore `Data Training`, `**/csv` and `web` (see `IMAGE_IGNORE`).
   - **Champion rule**: per target, the family with the highest grouped-CV R2 (`cv_r2`, 4 decimals, ties in cat, xgb, lgbm order); holdout R2 only when a family lacks `cv_r2`. `engines.champion_plan` implements it and `tests\test_conformal.py` ties it to the conformal tables.
   - Older note on the sanitising pass:
   - The ETL runners verify the modification timestamp of raw Excel files (`raw\*.xlsx`) against cleaned CSVs (`csv\*.csv`).
   - If raw Excel has changed, fast ETL automatically executes to refresh the CSV before cloud upload.
   - The `run_*_etl.bat` launchers of the author's workspace (they are not part of this repository) end with `scripts\data\sanitise_training_tables.py`, which rewrites the CSV in place: decimal-shift typos are rescaled by 10/100/1000 when the result lands inside `PHYSICAL_BOUNDS` (otherwise blanked), exact duplicate rows are dropped, and every change is written to `<route>\reports\sanitise_log.csv` (kept out of the repository — it carries batch identifiers). Training applies the same rule internally. Re-run `scripts\data\build_stats_bundle.py`, `scripts\data\build_trend_bundle.py` and `scripts\data\build_data_audit.py` after it — the last one regenerates the governance manifest (`models/data_audit.json`) that the Diagnostics tab reads.
7. **Public Repository, Private Data**:
   - This repository is what GitHub and Streamlit Community Cloud serve (`daniswaramp/hot-rolling-mechanical-models`, branch `main`).
     The campaign workbooks (`Data Training\`, `raw\`), the cleaned CSVs (`csv\`), the sanitise logs and any credentials stay out of it:
     `.gitignore` covers `Data Training/`, `Plate/csv/`, `HRC/csv/`, `.env`, `.streamlit/secrets.toml` and `.modal.toml`.
   - Never commit a credential. The Modal tokens live in Streamlit secrets or the environment only.
8. **Target Outlier Invariant & Decimal Rescaling**:
   - In `Plate/script/ml/data_prep.py`, `prepare_target_dataset` validates all targets against `PHYSICAL_BOUNDS` and auto-rescales $100\times$ decimal typos ($41,205 \rightarrow 412.05\text{ MPa}$, $28,205 \rightarrow 282.05\text{ MPa}$).
9. **Champion GBDT Default & Model Engine Toggle**:
   - The deployed Streamlit app defaults to native Champion GBDT models (`models/boosted_out/`), providing $<1$ second startup time and champion holdout accuracy ($R^2 = 0.924$ Plate TS, $0.783$ HRC TS; grouped CV $0.932$ and $0.790$).
   - Operators can toggle scoring engines (`[Champion GBDT, CatBoost, XGBoost, LightGBM, Ensemble (.joblib), OLS / Linear]`) directly in the UI.
   - `models/boosted_out/`, `models/linear_families.json` and `models/nlr_models.json` must ship with the
     checkout. When they are missing the selector silently falls back to the joblib ensembles and the
     champion R² drops to a placeholder, so check `models/` before trusting an engine label.
10. **House Limits Come From the Training Envelope**:
   - `app\core\constraints.py` seeds the permitted entry, exit and cooling bands from
     `models/applicability_domain.json` (P01-P99), not from the mill hardware range.
   - A band may be widened past the trained envelope, but the UI must warn that predictions there are
     extrapolation. Never clamp silently. Entries in the domain file that are unusable (a laminar header
     range of 671-1469, coiling temperatures with a P01 of zero) fall back to the mill envelope and the
     row says which source it used.
11. **No Raw Heats in the Public Repository**:
   - The cleaned CSVs are never committed. The sidebar statistics read `models/training_stats.json`,
     a compact summary regenerated by `scripts\data\build_stats_bundle.py` from both cleaned tables.
   - Re-run that script whenever the cleaned CSVs change, and commit the refreshed bundle, or the deployed
     app shows stale figures.
12. **Impact Compliance Coverage**:
   - `app\core\spec_checker.py` evaluates Charpy at 0 °C, -20 °C and -40 °C only. The GRP workbook carries 18 impact
     columns; 156 of its 1,494 rows state a limit in a column the checker does not read. Extend the
     `impact_map` table before claiming a specification is fully covered.

13. **Post-Laminar Temperature Is a Fitted Formula, Laminar Speed Is Not a Feature**:
   - `core\physics.py::post_laminar_temp(frt, headers, plate_t, width, speed)` estimates the post-laminar temperature as
     `30 + (FRT - 30) * exp(-y)`, `y = 0.0929 (20/T)^0.529 + 0.0181 H^0.970 (1800/W)^0.613 (90/v)^0.283`, clipped to
     [30, FRT]. It was fitted on 17,182 plates (grouped-CV MAE 17.5 C, 80 % within 27 C, 95 % within 50 C) by
     `scripts\training\fit_laminar_modal.py` (Modal only); the old rule `FRT - 176 H / T` ran 87 C too hot.
     Valid range: T 10-80 mm, W 1300-3050 mm, H 1-10, FRT 765-948 C, v 60-120. No headers (air cooling) gives FRT, as in training. A missing width is 1800
     mm, a missing speed is the gauge standard (120 / 90 / 60 up to 19 / 30 mm / above).
   - Laminar speed (`ACC_Laminar_Speed`) feeds that formula only. It is not a model feature: `scoring.prepared` and
     `prepare_frame` drop it, it is absent from `SPECS`, the applicability envelope and every feature list. It was
     logged on about 500 plates and tracks thickness, so its effect is small and poorly identified.
   - Keep `app\core\physics.py` and the Vercel repo's `app/physics.py` identical, and change the coefficients only by refitting.
---

## 3. System Architecture & Knowledge Graph

### 3.1 Application modules (`app\`)

`app\streamlit_app.py` is a thin entry script: page config, sidebar, routing of the 14 tabs. Calculations
live in `app\core\` (importable without a page, so tests and the Modal containers use them directly);
each tab is one module in `app\views\`. `core` never imports `views` or the entry script.

| Module | Responsibility |
| --- | --- |
| `core\mill_config.py` | The per-mill input specification rows (`SPECS`), target labels/groups, `defaults`, `spec_map`. The single source of widget ranges. |
| `core\scoring.py` | The scoring layer: `score_frame`, `predict_selected_engine`, `predict_champion`, feature frames, conformal half-widths, `boot_check`. Applies the normalising coupling in exactly one frame site and one dict site. |
| `core\engines.py` | Loaders for the OLS/Ridge families, the NLR equations, the native boosted GBDT models and the Champion plan/importances. |
| `core\model_loader.py` | Loads the per-target joblib bundles, reads the conformal and bootstrap reports, computes the physical indicators. |
| `core\spec_checker.py` | Reads `specification-list\SPECIFICATION LIST.xlsx`, matches a spec/grade/thickness tier, and evaluates gauge, chemistry and mechanical compliance. |
| `core\optimizer.py` | Inverse setpoint solver. Sweeps a discretised schedule inside the permitted window, keeps candidates that clear the spec at the 95 % conformal bound, and ranks the survivors with one or more objectives. One form drives three calculations behind one "Calculate" button: **best recipe** (`run_recipe_search`/`select_recipe`), the **Pareto frontier** (`pareto_frontier`/`pareto_rows`/`nondominated_mask`, non-dominated over CE_IIW, cooling intensity and comfort) and **robust (CVaR)** (`robust_recipe`, a Monte-Carlo re-rank of the shortlist over the historical aiming noise). All three share `_scored_candidates`, so they rank the same grid. The form and result cards are `views\optimizer.py`. |
| `core\remote_compute.py` | Dispatches the five heavy calculations (recipe search, Pareto frontier, robust CVaR, batch scoring, capability study) to the Modal app `hrcm-compute` when it is configured, and to this process otherwise. Imports `modal` lazily; every call returns `(result, source)` so the UI can caption where the numbers came from. Deployed by `cloud\modal_app.py`. `core\remote_jobs.py` does the same for the atlas and shadow (`hrcm-jobs`, `cloud\modal_jobs.py`). |
| `core\capability.py`, `core\response_surface.py`, `core\surface_deviations.py`, `core\feasibility.py` | Capability (Cp/Cpk) resampling, the response-surface helpers (slice scorer, OOD mask, header-sweep guardrail), deviation propagation and the ranged Monte-Carlo feasibility study. |
| `core\pass_schedule.py`, `core\precipitation.py`, `core\normalizing_physics.py`, `core\physics.py` | Recrystallisation chain, precipitation/solubility, furnace-normalizing physics, and the single source of the formulas the derived-metrics card displays, including the fitted `post_laminar_temp` (invariant 13). |
| `core\atlas.py`, `core\shadow.py` | What-if grid maths and measured-minus-predicted calibration maths. |
| `core\constraints.py`, `core\grade_templates.py`, `core\training_stats.py`, `core\trend_stats.py`, `core\explainer.py` | Permitted window (P01-P99 envelope) plus CE/Pcm caps; grade templates; sidebar statistics (cleaned CSV when on disk, `models\training_stats.json` otherwise); TreeSHAP attribution and the applicability-domain monitor. |
| `core\paths.py` | Every repository path, computed once. Modules do not build paths from `__file__` themselves. |
| `views\*.py` | One module per tab (`simulator`, `spec_check`, `optimizer`, `surface`, `precipitation`, `capability` (+ `feasibility`), `batch`, `retrain`, `diagnostics`, `atlas`, `shadow`, `pass_schedule`, `normalizing`, `about`), plus `sidebar`, `theme` (palette and CSS) and `ui` (build stamp, section rules, header). |

Offline builders (`scripts\data\build_*.py`, `sanitise_training_tables.py`, `parse_nlr.py`) regenerate the
`models\*.json` bundles; run `build_stats_bundle.py` after any ETL refresh.

The inverse optimizer exposes these objectives, filtered per route: minimum CE_IIW, minimum P_cm,
minimum alloy cost, maximum safety margin, minimum TS overshoot, maximise finish temperature,
maximise entry temperature, maximise post-laminar temperature (plate), maximise coiling temperature
(coil). Several can be selected at once; each is normalised across the compliant set and averaged.

The Inverse Optimizer tab itself offers three calculations, all gated behind the one form submit
and all replayed from `st.session_state["opt_result_<mill>"]` on later reruns:

- **Best recipe** — `run_recipe_search` scores the entry × finish × cooling × chemistry grid and
  `select_recipe` picks the hottest feasible schedule (margin ≥ k × 95 % interval, overpower
  deprioritised), with a rejection ladder.
- **Pareto frontier** — `pareto_frontier` keeps the same margin-feasible pool and returns the
  non-dominated set over minimum CE_IIW, minimum cooling intensity (headers; air = 0) and maximum
  comfort (the deepest margin in units of its conformal interval), as a table, a Plotly scatter and
  a CSV. The filter is `nondominated_mask`, a sort-and-sweep that collapses the first two
  objectives and prunes a 2-D staircase, so it stays fast on a 120k-row grid.
- **Robust (CVaR)** — `robust_recipe` takes the top 40 ranked candidates, draws 200 Monte-Carlo
  perturbations each (entry/finish ±20 °C, headers ±1, chemistry ±10 % of the grade band width or
  ±5 % relative, gauge ±1 spec step) into one long frame, scores it in a single pass, and re-ranks
  on the mean of the worst 10 % of the per-sample worst-property margin (CVaR), reporting
  P(fail at k = 0) and the deterministic pick it beat.

The Mermaid chart below visualizes the entire system topology, from raw Excel ingestion to cloud training and local report delivery:

```mermaid
flowchart TD
    subgraph Root["Author workspace launchers (not in this repository)"]
        BAT_P_TRAIN["run_plate_train.bat"]
        BAT_P_TUNE["run_plate_tune.bat"]
        BAT_P_ETL["run_plate_etl.bat"]
        BAT_H_TRAIN["run_hrc_train.bat"]
        BAT_H_TUNE["run_hrc_tune.bat"]
        BAT_H_ETL["run_hrc_etl.bat"]
    end

    subgraph Plate_Pipeline["Plate Subsystem (Plate/)"]
        P_RAW["Data Training/01. PLATE DATA ROLLING.xlsx<br>(27,613 records)"]
        P_SCHEMA["Plate/script/column_schema.py<br>(84 columns)"]
        P_ETL["Plate/script/extract_rolling_data.py"]
        P_CSV["Plate/csv/plate_rolling_2026_cleaned.csv"]
        P_PREP["Plate/script/ml/data_prep.py<br>(Decimal shift fix & GroupSplit)"]
        P_FEAT["Plate/script/ml/features.py<br>(Hall-Petch, Pickering, Ar3)"]
        P_MODELS["Plate/script/ml/models.py<br>(OLS, NLR, Ridge, GBDT)"]
        P_EVAL["Plate/script/ml/evaluate.py"]
        P_MODAL["Plate/script/ml/modal_runner.py"]
    end

    subgraph HRC_Pipeline["HRC Subsystem (HRC/)"]
        H_RAW["Data Training/02. COIL DATA ROLLING.xlsx<br>(20,611 records)"]
        H_SCHEMA["HRC/script/column_schema.py<br>(35 columns)"]
        H_ETL["HRC/script/extract_steckel_data.py"]
        H_CSV["HRC/csv/steckel_mill_cleaned.csv"]
        H_PREP["HRC/script/ml/data_prep.py<br>(Decimal shift fix & GroupSplit)"]
        H_FEAT["HRC/script/ml/features.py<br>(Steckel strain, ROT CR, Pickering)"]
        H_MODELS["HRC/script/ml/models.py<br>(OLS, NLR, Ridge, GBDT)"]
        H_EVAL["HRC/script/ml/evaluate.py"]
        H_MODAL["HRC/script/ml/modal_runner.py"]
    end

    subgraph Modal_Cloud["Modal Serverless Cloud (Debian Container)"]
        CLOUD_EXEC["Multi-Model Training & Tuning<br>4-8 vCPUs / 16GB RAM"]
        BASE_TRAIN["train_baseline.py<br>(6 Model Families)"]
        TUNE_BOOT["tune_bootstrap.py<br>(Stacking & 100-Iter Bootstrap)"]
        NB_GEN["notebook_generator.py<br>(Automated Jupyter Rendering)"]
    end

    subgraph Artifacts["Downloaded Artifacts"]
        MODELS_OUT["models/*.joblib<br>(Best & Tuned Ensembles)"]
        REPORTS_OUT["reports/*.csv & formulas.txt<br>(Leaderboards & 95% CIs)"]
        NB_OUT["notebooks/*.ipynb<br>(Executed Visual Analytics)"]
    end

    %% Trigger connections
    BAT_P_TRAIN --> P_ETL --> P_MODAL
    BAT_P_TUNE --> P_ETL --> P_MODAL
    BAT_P_ETL --> P_ETL
    BAT_H_TRAIN --> H_ETL --> H_MODAL
    BAT_H_TUNE --> H_ETL --> H_MODAL
    BAT_H_ETL --> H_ETL

    %% ETL Flow
    P_RAW --> P_ETL
    P_SCHEMA -.-> P_ETL
    P_ETL --> P_CSV --> P_MODAL

    H_RAW --> H_ETL
    H_SCHEMA -.-> H_ETL
    H_ETL --> H_CSV --> H_MODAL

    %% Cloud dispatch
    P_MODAL ==> CLOUD_EXEC
    H_MODAL ==> CLOUD_EXEC

    CLOUD_EXEC --> BASE_TRAIN
    CLOUD_EXEC --> TUNE_BOOT
    CLOUD_EXEC --> NB_GEN

    %% Outputs
    CLOUD_EXEC ==> MODELS_OUT
    CLOUD_EXEC ==> REPORTS_OUT
    CLOUD_EXEC ==> NB_OUT

    subgraph Operator_App["Streamlit App (app/)"]
        APP_MAIN["streamlit_app.py + views/<br>entry, sidebar, one module per tab"]
        APP_FEAT["core/model_loader.py, core/scoring.py<br>mill feature module, joblib bundles, engines"]
        APP_SPEC["core/spec_checker.py<br>GRP specification workbook"]
        APP_OPT["core/optimizer.py<br>inverse setpoints, objectives"]
        APP_LIM["core/constraints.py<br>trained window + CE/Pcm caps"]
        APP_STATS["core/training_stats.py<br>sidebar distributions"]
    end

    subgraph App_Data["Artefacts the app reads"]
        SPECBOOK["specification-list/<br>SPECIFICATION LIST.xlsx"]
        DOMAIN["models/applicability_domain.json<br>(P01-P99)"]
        STATSJSON["models/training_stats.json<br>(built from the cleaned CSVs)"]
    end

    APP_MAIN --> APP_FEAT --> MODELS_OUT
    APP_MAIN --> APP_SPEC --> SPECBOOK
    APP_MAIN --> APP_OPT --> APP_LIM --> DOMAIN
    APP_MAIN --> APP_STATS
    APP_STATS --> STATSJSON
    P_CSV -.-> STATSJSON
    H_CSV -.-> STATSJSON
    MODELS_OUT ==> APP_FEAT
```

---

## 4. Metallurgy Domain Physics & Feature Engineering

Both pipelines integrate physical metallurgical principles into machine learning feature matrices:

### 4.1 Pickering Solid Solution Strengthening ($\sigma_{ss}$)
Solid solution elements distort the ferrite lattice, impeding dislocation glide:
$$\sigma_{ss}\text{ (MPa)} = 32 [\%Mn] + 84 [\%Si] + 43 [\%Ni] - 30 [\%Cr] + 38 [\%Cu] + 80 [\%Ti] + 11 [\%Mo] + 354 [\%N]$$

### 4.2 Hall-Petch Grain Size Proxy ($d_\alpha^{-1/2}$)
Grain boundaries act as strong obstacles to dislocation movement ($YS = \sigma_0 + k_y d_\alpha^{-1/2}$):
- For Heavy Plate: $1 / \sqrt{Plate\_T\_mm}$ and cooling rate proxy $CR = \frac{FRT - Post\_Laminar\_Temp}{Plate\_T\_mm}$.
- For Steckel Mill HRC: $1 / \sqrt{Coil\_T\_mm}$ and ROT cooling rate $CR_{ROT} = \frac{FT - CT_{\text{avg}}}{Coil\_T\_mm}$.

### 4.3 True Deformation Strain ($\varepsilon$)
Logarithmic true strain accumulated across reduction passes:
- **Plate**: $\varepsilon_{\text{total}} = \ln\left(\frac{Slab\_T}{Plate\_T}\right)$, $\varepsilon_{FM} = \ln\left(\frac{TB\_Thick}{Plate\_T}\right)$, and $\varepsilon_{\text{last}} = \ln\left(\frac{h_{n-1}}{Plate\_T}\right)$.
- **HRC**: $\varepsilon_{STM} = \ln\left(\frac{TB\_Thick}{Coil\_T}\right)$ and reduction draft ratio $R = \frac{TB\_Thick - Coil\_T}{TB\_Thick}$.

### 4.4 Phase Transformation Boundaries ($Ar_3$, $Ar_1$)
Governs whether final drafting occurs in the unrecrystallized austenite, intercritical $(\gamma + \alpha)$, or ferrite phase:
$$Ar_3\ (^\circ\text{C}) = 910 - 310 [\%C] - 80 [\%Mn] - 20 [\%Cu] - 15 [\%Cr] - 55 [\%Ni] - 80 [\%Mo]$$
$$Ar_1\ (^\circ\text{C}) = 723 - 10.7 [\%Mn] - 16.9 [\%Ni] + 29.1 [\%Si] + 16.9 [\%Cr]$$
Features computed: $(FRT - Ar_3)$, $(CT - Ar_1)$, and supercooling $\Delta T_{\text{sub}} = \max(0, Ar_3 - FRT)$.

### 4.5 Carbon Equivalents & Weldability
- $CE_{IIW} = [\%C] + \frac{[\%Mn]}{6} + \frac{[\%Cr]+[\%Mo]+[\%V]}{5} + \frac{[\%Ni]+[\%Cu]}{15}$
- $P_{cm} = [\%C] + \frac{[\%Si]}{30} + \frac{[\%Mn]+[\%Cu]+[\%Cr]}{20} + \frac{[\%Ni]}{60} + \frac{[\%Mo]}{15} + \frac{[\%V]}{10} + 5[\%B]$

---

## 5. Machine Learning Models & Ensembling Strategy

Each target property is evaluated against **six fitted model families**, then two validation layers:

1. **Ordinary Least Squares (OLS)** *(Whitebox)*:
   Linear regression with median imputation and standardized z-score scaling. Produces verifiable linear coefficients.
2. **Non-Linear Metallurgical Constitutive Fit (NLR)** *(Whitebox)*:
   Fits physics parameters via Levenberg-Marquardt / Trust Region Reflective `scipy.optimize.curve_fit`:
   $$YS = \sigma_0 + k_{ss} \cdot \sigma_{ss} + k_{hp} \cdot \frac{1}{\sqrt{t}} + k_\varepsilon \cdot \varepsilon^n - k_T \cdot (T_{\text{cool}} - 500)$$
3. **Ridge Regression** *(Whitebox)*:
   Regularized L2 linear model with cross-validated penalty parameter $\alpha$.
4. **XGBoost Regressor**:
   Gradient boosted trees with histogram-based split finding and column subsampling.
5. **LightGBM Regressor**:
   Fast leaf-wise tree growth with categorical feature handling.
6. **CatBoost Regressor**:
   Symmetric tree structure with ordered boosting to resist overfitting.
7. **Stacking Meta-Learner (Ensemble)**:
   A meta-learner (RidgeCV) that blends out-of-fold predictions from Ridge, XGBoost, LightGBM, and CatBoost.
8. **100-Iteration Heat-Level Bootstrapping**:
   Resamples test heats with replacement to produce empirical 95% Confidence Intervals for $R^2$ and RMSE.

---

## 6. Empirical Performance Reference

### Plate Pipeline (`Plate\`) — 2026-12 retrain (champion by grouped CV; holdout = 380 heats for the yield target)
- **TS Before Normalizing**: LightGBM, holdout $R^2 = \mathbf{0.9236}$ (RMSE 15.01 MPa), grouped CV 0.9322, 95% conformal half-width 29.03 MPa.
- **YS Before Normalizing**: CatBoost, holdout 0.9092 (RMSE 16.95 MPa), CV 0.9111, half-width 33.45 MPa.
- **EL Before Normalizing**: XGBoost, holdout 0.6221 (RMSE 2.13 %), CV 0.6371, half-width 4.26 %.
- **TS / YS / EL After Normalizing** (150 melts): CatBoost, holdout 0.5503 / 0.4777 / 0.5161, CV 0.5788 / 0.4102 / 0.6217, half-widths 32.15 MPa / 29.74 MPa / 4.58 %.
- **Charpy 0 / -20 / -40 C**: XGBoost / CatBoost / CatBoost, holdout 0.4670 / 0.5816 / -0.0637, CV 0.5481 / 0.6017 / 0.3443, half-widths 100.83 / 117.01 / 160.51 J.
- **Z-Test**: joblib stacking ensemble only, holdout 0.4688, half-width 12.14 %.

### HRC Steckel Pipeline (`HRC\`) — holdout = 789 heats (Pure Metallurgy, No Specification Bias)
> [!NOTE]
> Specification names/codes are intentionally omitted from features. In physical metallurgy, properties are governed strictly by chemical composition and thermomechanical rolling history, not commercial specification labels. This ensures zero label leakage and maximum generalization to unclassified or custom steel grades.

- **Tensile Strength (`TS_BN`)**: CatBoost, holdout $R^2 = \mathbf{0.7827}$ (RMSE 17.37 MPa), CV 0.7904, half-width 35.77 MPa.
- **Yield Strength (`YS_BN`)**: LightGBM, holdout 0.6092 (RMSE 26.55 MPa), CV 0.6080, half-width 53.45 MPa.
- **Elongation (`EL_BN`)**: LightGBM, holdout 0.5750 (RMSE 2.74 %), CV 0.6122, half-width 5.57 %.

Known weaknesses: Charpy at -40 C (209 rows, 72 melts), after-normalising targets (150 melts), recent coils lacking chemistry, coil bottom coiling-temperature gaps. Full tables: `docs/MODEL_CARD.md`.

---

## 7. Operational Run Guide (For Future Agents)

### Running the app and the checks

```cmd
pip install -r requirements.txt
streamlit run app/streamlit_app.py
python -m pytest tests -q
python scripts/dev/smoke_apptest.py     :: loads the app for both mills, prints tabs and exceptions
```

The `run_plate_*.bat` / `run_hrc_*.bat` launchers (ETL, train, tune) belong to the author's local
workspace and are not part of this repository; the equivalent direct commands are below.

### Running Directly via Python & Modal
Ensure environment variables are set on Windows:
```powershell
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"

# Plate cloud execution
python -m modal run Plate\script\ml\modal_runner.py --action baseline
python -m modal run Plate\script\ml\modal_runner.py --action tune

# HRC cloud execution
python -m modal run HRC\script\ml\modal_runner.py --action baseline
python -m modal run HRC\script\ml\modal_runner.py --action tune
```

---

## 8. Graphify Knowledge Graph & MCP Agent Traversal

An optional structural graph of this codebase can be generated locally into `graphify-out\` (not tracked
in this repository). Scope: `app\` plus the `Plate\` and `HRC\` scripts. Regenerate it with the AST path
(no LLM, no cost):

```bash
python -c "from pathlib import Path; from graphify.extract import extract; \
import json; r=extract(sorted(Path('app').rglob('*.py')), cache_root=Path('.')); \
json.dump(r, open('graphify-out/.graphify_ast.json','w'))"
```

Then merge the new nodes into `.graphify_extract.json` and rebuild `graph.json`, `graph.html`, `graph.svg` and
`GRAPH_REPORT.md` from it. Any agent can query the result live over the Model Context Protocol:

```bash
python -m graphify.serve graphify-out/graph.json
```

Exposed tools include `query_graph`, `get_node`, `get_neighbors`, `get_community`, `god_nodes`, `graph_stats`, and `shortest_path`.

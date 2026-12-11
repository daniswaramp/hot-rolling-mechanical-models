# Handoff

For whoever picks this up next. `AGENTS.md` holds the invariants; this file holds the state, the
reasons and the traps.

## Layout

`docs/STRUCTURE.md` is the map. In one line: `app/streamlit_app.py` is a thin entry, `app/core/`
holds the calculations (no page code), `app/views/` one module per tab, `cloud/` the Modal apps,
`scripts/` the offline builders and Modal training scripts.

## Run it

```cmd
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Startup is instant (<1 second) thanks to native Champion GBDT models (`models/boosted_out/`). Nothing reads the
campaign sheets at runtime, so the app runs on a fresh clone with no data.

Sheets live in `Plate/csv/` and `HRC/csv/` (git-ignored); they are written by
`python scripts/data/ingest_training_workbooks.py` from the two workbooks in `Data Training/` (also git-ignored). The specification workbook is published in
`specification-list/` on purpose: the Specification check tab reads it at runtime, so removing it
would break that tab on Streamlit Cloud. Only the raw campaign heats stay private.

## Deployment

Streamlit Community Cloud, repo `daniswaramp/hot-rolling-mechanical-models`, branch `main`, entry
`app/streamlit_app.py`. The sidebar prints a build stamp and an instant boot self-test (`Plate: 10/10`,
`HRC: 3/3`). Check it before believing a bug report; a stale container has caused every false alarm
so far.

## Decisions

- Melt-grouped split. Costs two to three points of R2 against a row split and it is the only number
  worth quoting.
- Nine model families per target, chosen by leaderboard.
- **Champion = highest grouped-CV R2** (`cv_r2` in `boosted_metrics.json`, 4 decimals, ties in cat, xgb,
  lgbm order), else holdout R2 when a family has no `cv_r2`. The small-n holdouts (15 to 35 melts) are noise:
  the old rule picked XGBoost for Charpy at -40 C on a holdout R2 of -0.011. `engines.champion_plan` keeps
  returning holdout `r2`/`rmse` and adds `cv_r2`; `tests/test_conformal.py` checks the `Champion_Family`
  column of each `conformal_intervals.csv` against it. Shipped scores before 2026-12 were selection-biased.
- Conformal half-widths of the 2026-12 release come from the champion's grouped out-of-fold residuals over all
  usable rows (not from the holdout alone).
- Default to **Champion GBDT**: Native CatBoost (`.cbm`), XGBoost (`.ubj`), and LightGBM (`.txt`)
  models in `models/boosted_out/` provide faster execution, eliminate unpickling version warnings,
  and match/beat stacked meta-learners on holdout metrics.
- Sidebar Model Engine selector allows toggling between Champion GBDT, CatBoost, XGBoost, LightGBM,
  Ensemble (.joblib), and OLS/Linear.
- Bootstrap intervals by melt, shown beside every prediction instead of a bare R2.
- Training CLIs and batch launchers are not in this repository (maintained locally in the author's
  workspace); the Modal training scripts that are tracked live in `scripts/training/`.
- Campaign sheets withheld. The history was squashed to one commit, because making the repo public
  alone would still have served the old blobs.
- Specification workbook published in `specification-list/` (see above: the app reads it at runtime).
- `app/core/physics.py` is the single source for the formulas the derived-metrics card displays. The
  feature modules are frozen and intentionally differ from it in places (see trap 7).
- Post-laminar temperature is the fitted formula in `app/core/physics.py` (`post_laminar_temp(frt, headers, plate_t, width, speed)`), replacing `FRT - 176 H / T`: grouped-CV MAE 17.5 C on 17,182 plates (80 % within 27 C, 95 % within 50 C) against 87 C too hot for the old rule. The fit script is `scripts/training/fit_laminar_modal.py` (Streamlit repository, Modal only). Laminar speed is an optional Plate input to that formula only (default: gauge standard 120/90/60); it is never a model feature. It was logged on ~500 plates and tracks thickness, so its effect is a conservative lower bound. A typical Tpost error moves YS/TS by 1-4 MPa. H = 0 (air cooling) returns FRT, as the training sheet stores it.
- Normalizing coupling is applied in exactly one dict site (`scoring.predict_selected_engine`) and one
  frame site (`score_frame`, both in `app/core/scoring.py`); the loader's `predict_single_sample` no longer couples, it only
  clamps a finite prediction.
- The OOD envelope in `models/applicability_domain.json` was computed from the raw logged columns.
  Rebuild it from the cleaned tables with `python scripts/data/build_applicability_domain.py` where the
  campaign sheets live; its `_caveats` block lists what is dropped and why.

## Retraining (2026-12 state)

Campaign data: the plate and coil workbooks in `Data Training/` -> ingest script -> `Plate/csv/`, `HRC/csv/` ->
upload to the `grp-plate-data` volume under `/campaign_2026_12/` (the old tables stay at the volume root).
Training is Modal only: `python -m modal run scripts/training/retrain_modal.py --stage experiment|repeatcv|final|sweep`
(`--keep-incomplete HRC,Plate` keeps rows with missing process inputs; a drop test found no CV gain from
excluding them). The final stage writes a candidate tree; copy `models/`, `Plate/{models,reports}` and
`HRC/{models,reports}` from it, then rebuild `training_stats`, `trend_stats`, `applicability_domain`, `data_audit`
and re-run `scripts/training/tune_normalizing_modal.py`. Modal images that mount the repo ignore `Data Training`,
`**/csv` and `web` (`IMAGE_IGNORE`).

Current counts: Plate 27,568 usable plates / 2,015 melts, coil 19,106 coils / 5,331 melts. Weak spots: Charpy
at -40 C (209 rows, 72 melts, CV R2 0.34, holdout -0.06), after-normalising properties (150 melts), recent coils
without chemistry (323 tested coils dropped), coil bottom coiling-temperature gaps.
`Plate/reports/validation_predictions.csv` and `HRC/reports/hrc_validation_predictions.csv`, which the
Diagnostics parity plot reads, are still the 2026-10 holdout files.

## Traps

1. Streamlit's header is absolutely positioned and 60 px tall. Less than about 4.4 rem of container
   padding and the first line looks cropped.
2. `st.logo()` is the only reliable place for the mark. Image tags inside markdown got clipped.
3. The shipped pickles reference `script.ml.tune_bootstrap.StackingEnsemble`, and both mills use that
   name with different internals. Delete the shim and every model fails to load; assume one layout
   and the coil route dies.
4. Normalised targets were fitted on feature subsets. Plate bundles carry `features` (25 columns on
   YS_AN/TS_AN/EL_AN), HRC bundles carry `feature_names` (40). Always resolve through
   `ml.bundle_feature_columns(bundle, X)` — feeding the full engineered frame raises a
   feature-name mismatch, and a bare `except` used to turn that into a plausible-looking
   substituted number.
5. Target outlier trap (resolved): `data_prep.py` now enforces `PHYSICAL_BOUNDS` and automatically
   rescales $100\times$ decimal omission errors (41,205 -> 412.05).
6. LightGBM `.txt` models require UNIX LF line endings for binary byte offset alignment; `.gitattributes`
   enforces `eol=lf` to prevent Windows CRLF conversions.
7. The fitted Plate `sigma_ss` is 32.3 Mn + 83.2 Si + **354 P** + 38 Cu + **33 Ni** + 11 Mo − 30 Cr,
   with no Ti or N term, and its Ar3 carries a gauge term. The fitted HRC and documented Pickering
   forms differ (43 Ni, 80 Ti, 354 N, no gauge term). These are what the models were trained on, so
   they are frozen; the card uses `app/core/physics.py`. Changing a feature module without retraining
   silently shifts every prediction for that mill.
8. A selectbox whose options shrink while its widget key persists (response-surface Y axis, engine
   dropdown, spec grade) raises StreamlitAPIException on a stale value. `prune_stale_widget_key`
   clears it; use it whenever an options list is computed from another widget.
9. Widget bounds must come from the mill's own spec table. The optimizer's gauge input used to
   hardcode min 3.0 mm and crashed the Steckel tab on thin coil.

10. Monkeypatching: tests replace `scoring.score_frame` and `engines.boosted_index`. Every caller must
    reach them through the module (`scoring.score_frame(...)`), never `from core.scoring import
    score_frame`, or the patch silently stops applying and the test passes against the real model.
11. `core` must not import `views` or `streamlit_app`, and nothing may look the running script up in
    `sys.modules`. Under `streamlit run` the script is `__main__`, not `streamlit_app`, so such a
    lookup falls back silently (this is what the old `app_ref` / `_gauge_spec` code did). The layering
    guards in `tests/test_atlas_shadow.py` enforce it.
12. `core/model_loader.py` swallows an `ImportError` on the mill feature modules and sets
    `engineer_*_features = None`. After moving anything under `Plate/` or `HRC/script/`, or editing the
    path setup in `core/paths.py`, check both are not `None`; the smoke script does not catch it.

## Not done

- CV entry for this project.
- The old Streamlit app and its subdomain.
- Capability samples a box of independent inputs, where real schedules correlate.

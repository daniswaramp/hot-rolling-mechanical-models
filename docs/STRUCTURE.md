# Repository map

One page on where things live. `AGENTS.md` holds the invariants, `docs/HANDOFF.md` the state,
decisions and traps.

```
app/                       the Streamlit app (Streamlit Cloud entry: app/streamlit_app.py)
  streamlit_app.py         thin entry: page config, sidebar, tab routing, nothing else
  core/                    calculation layer. No page code, imports nothing from views/
    paths.py               every repo path (models/, reports, spec workbook, logo), one place
    mill_config.py         per-mill input specification rows, target labels, defaults
    scoring.py             feature frames, every engine behind score_frame / predict_selected_engine
    engines.py             Champion GBDT / OLS / NLR artifacts and the Champion plan
    model_loader.py        joblib bundles, mill feature modules, conformal + bootstrap reports
    spec_checker.py        GRP specification workbook: gauge, chemistry, mechanical compliance
    optimizer.py           inverse setpoint search (best recipe, Pareto, robust CVaR)
    feasibility.py         ranged Monte-Carlo process feasibility
    capability.py          Cp / Cpk resampling study
    response_surface.py    slice scorer, OOD mask, iso-lines, header-sweep monotone guardrail
    surface_deviations.py  chemistry / process deviation propagation (+ its small control panel)
    pass_schedule.py       Sellars-type recrystallisation chain per pass
    precipitation.py       Nb/V/Ti solubility, precipitation and Zener pinning
    normalizing_physics.py furnace normalizing physics and its Modal-calibrated parameters
    atlas.py, shadow.py    what-if grid maths and measured-minus-predicted calibration maths
    remote_compute.py      Modal dispatch (app hrcm-compute) with local fallback
    remote_jobs.py         Modal dispatch (app hrcm-jobs) with local fallback
    constraints.py, explainer.py, physics.py, grade_templates.py,
    training_stats.py, trend_stats.py   supporting calculation modules
  views/                   one module per tab; imports core, never the other way round
    theme.py, ui.py        palette + CSS, page furniture shared by the tabs
    sidebar.py             route, schedule inputs, engine selector, build self-test
    simulator.py spec_check.py optimizer.py surface.py precipitation.py capability.py
    feasibility.py batch.py retrain.py diagnostics.py atlas.py shadow.py pass_schedule.py
    normalizing.py about.py
cloud/                     Modal deployment (does not run at import): modal_app.py, modal_jobs.py
scripts/
  data/                    ingest_training_workbooks.py (the two campaign workbooks -> cleaned CSVs), table
                           sanitiser, offline builders for models/*.json bundles, NLR parser
  training/                Modal training / ablation / fitting scripts (never run locally); retrain_modal.py
                           is the 2026-12 retrain (experiment, repeatcv, final, sweep stages)
  dev/smoke_apptest.py     AppTest smoke check: loads the app for both mills, lists the tabs
Plate/  HRC/               per-mill pipelines: script/ (ETL + ml/), models/, reports/, notebooks/;
                           csv/ holds the cleaned tables (git-ignored)
Data Training/             the two campaign workbooks and the ingest logs (git-ignored, never committed)
models/                    served artifacts (boosted_out/, *.json); never delete
specification-list/        the GRP specification workbook the Specification check tab reads
tests/                     pytest suite (pytest.ini sets the import path)
docs/                      HANDOFF, MODEL_CARD, DATA_CARD, this file
assets/  notebooks/  .streamlit/  .github/  .devcontainer/
```

## Rules that keep it this shape

- `core` never imports `views` or `streamlit_app`; no module looks the running script up in
  `sys.modules` (guard tests in `tests/test_atlas_shadow.py`).
- Call a function that tests or other modules monkeypatch through its module
  (`scoring.score_frame(...)`, `engines.boosted_index(...)`), never `from x import name`, or the
  patch silently stops applying.
- Paths come from `core/paths.py`, not `__file__` arithmetic in each module.
- `Plate/` and `HRC/` feature modules are frozen and the pickles import `script.ml...` (see
  `docs/HANDOFF.md`, traps 3 and 7). Do not move or rename them.
- `requirements.txt` and `.streamlit/` stay at the root, `app/streamlit_app.py` stays the entry
  file: Streamlit Cloud deploys `main` from exactly those.

## Common commands

```cmd
streamlit run app/streamlit_app.py
python -m pytest tests -q
python scripts/dev/smoke_apptest.py            :: loads the app for both mills, prints tabs and errors
modal deploy cloud/modal_app.py                :: app hrcm-compute (recipe, Pareto, robust, batch, capability)
modal deploy cloud/modal_jobs.py               :: app hrcm-jobs (atlas, shadow)
python scripts/data/ingest_training_workbooks.py :: workbooks in Data Training/ -> Plate/csv, HRC/csv
python scripts/data/build_stats_bundle.py      :: after any ETL refresh (needs the cleaned CSVs); then build_trend_bundle,
                                               :: build_applicability_domain, build_data_audit
python -m modal run scripts/training/retrain_modal.py --stage final --keep-incomplete HRC,Plate
```

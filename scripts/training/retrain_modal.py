"""Campaign retrain on Modal: fair comparison against the shipped models, then the full refit.

Standard retrain entry point after `scripts/data/ingest_training_workbooks.py`. Nothing here trains
on the local machine; the local entrypoint only dispatches, collects aggregates and writes files.

    # 0. once per campaign: the cleaned tables go to the data volume under a NEW folder
    modal volume put grp-plate-data Plate/csv/plate_rolling_2026_cleaned.csv /campaign_2026_12/plate_rolling_2026_cleaned.csv
    modal volume put grp-plate-data HRC/csv/steckel_mill_cleaned.csv        /campaign_2026_12/steckel_mill_cleaned.csv

    # a. shipped models vs candidates A (shipped recipe) and B (Optuna-tuned) on heats no model trained on
    python -m modal run scripts/training/retrain_modal.py --stage experiment
    # b. chosen recipe: 80/20 holdout, grouped OOF conformal, 100 % refit, linear/NLR, joblib ensembles
    python -m modal run scripts/training/retrain_modal.py --stage final
    # c. sanity sweeps and a scoring check with the repo's own scoring code (local, scoring only)
    python -m modal run scripts/training/retrain_modal.py --stage sweep

Everything lands under `--candidate-dir` mirroring the repository (models/, Plate/models, HRC/models,
Plate/reports, HRC/reports); promotion into the repository is a separate, deliberate step. Results are
also kept on the Modal volume `grp-retrain-2026-12`.

Design notes
 * Evaluation set E (per target): rows of the NEW table whose melt (Heat_ID normalised: strip, upper,
   no trailing ".0") is in (the old 80/20 holdout heats) MINUS (every heat that has a row on the old
   training side), plus the heats absent from the old table. The OLD split is reproduced from the old
   table on the volume with the RAW ids, exactly as the shipped recipe did, so ids that differ only
   by ".0" leak across it; those melts are removed from E. Candidates train on the NEW table minus
   every heat in E, so neither the shipped models nor the candidates have seen E.
 * Recipes are picked by grouped cross-validation on the training part only (fresh folds, not the
   folds the Optuna search used), never by E.
 * Training rows must carry the inputs the feature modules would otherwise silently default (finish
   temperature, coiling temperature, thickness, chemistry, post-laminar temperature when headers are
   on). Coil CT_Top / CT_Bot: when only one is logged the other is estimated from it with the median
   top-bottom offset of the rows that have both.
"""

import hashlib
import io
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone

import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REMOTE_ROOT = "/root/repo"
TODAY = "2026-12-10"
REGISTRY_VERSION = "3.0.0"

CAMPAIGN_DIR = "/data/campaign_2026_12"
OLD_PLATE = "/data/plate_rolling_2026_cleaned.csv"
OLD_HRC = "/data/steckel_mill_cleaned.csv"
NEW_PLATE = f"{CAMPAIGN_DIR}/plate_rolling_2026_cleaned.csv"
NEW_HRC = f"{CAMPAIGN_DIR}/steckel_mill_cleaned.csv"

DEFAULT_CANDIDATE_DIR = os.path.join(
    os.path.expanduser("~"), "AppData", "Local", "Temp", "claude", "s", "480382353238",
    "scratchpad", "candidate")

PLATE_TARGETS = {
    "YS_BN": "YS_Before_N_MPa", "TS_BN": "TS_Before_N_MPa", "EL_BN": "EL_Before_N_pct",
    "YS_AN": "YS_After_N_MPa", "TS_AN": "TS_After_N_MPa", "EL_AN": "EL_After_N_pct",
    "Impact_0C": "Impact_0C_E_Avg_J", "Impact_m20C": "Impact_m20C_E_Avg_J",
    "Impact_m40C": "Impact_m40C_E_Avg_J",
}
PLATE_JOBLIB_ONLY = {"Z_Test": "Z_Test_Avg_pct"}
HRC_TARGETS = {"YS_BN": "YS_BN_MPa", "TS_BN": "TS_BN_MPa", "EL_BN": "EL_BN_pct"}
UNITS = {"YS": "MPa", "TS": "MPa", "EL": "%", "Impact": "J", "Z_Test": "%"}
FAMILIES = ("cat", "xgb", "lgbm")
FAMILY_EXT = {"xgb": "ubj", "lgbm": "txt", "cat": "cbm"}
BOUNDS = {"Impact": (0, 500), "EL": (0, 70), "Z_": (0, 100), "default": (100, 1500)}
ROUTE_COLS = ["is_AR", "is_CR", "is_TMCP"]

# joblib bundles as shipped: kind and feature set per target
PLATE_AN_25 = ["Plate_T_mm", "inv_sqrt_t", "Plate_W_mm", "W_over_T", "Chem_C", "Chem_Mn", "Chem_Si",
               "Chem_Al", "Chem_S", "Chem_P", "Chem_Nb", "Chem_V", "Chem_Mo", "Chem_Ti", "Chem_Cu",
               "Chem_Ni", "Chem_Cr", "Chem_N", "CE_IIW", "P_cm", "sigma_ss", "Microalloy_Total",
               "Nb_eff", "Ti_to_N_ratio", "Ar3"]
PLATE_JOBLIB = {
    "YS_BN": ("stacking", None, True), "TS_BN": ("stacking", None, True),
    "EL_BN": ("stacking", None, False), "YS_AN": ("bagged_ridge", PLATE_AN_25, False),
    "TS_AN": ("bagged_xgb", PLATE_AN_25, False), "EL_AN": ("bagged_xgb", PLATE_AN_25, False),
    "Impact_0C": ("stacking", None, False), "Impact_m20C": ("bagged_xgb", None, False),
    "Impact_m40C": ("stacking", None, False), "Z_Test": ("stacking", None, False),
}
HRC_JOBLIB = {"YS_BN": True, "TS_BN": True, "EL_BN": True}   # value: also writes best_model

A_PARAMS = {
    "xgb": dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.85),
    "lgbm": dict(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.85,
                 colsample_bytree=0.85),
    "cat": dict(iterations=400, depth=6, learning_rate=0.05),
}

app = modal.App("hrcm-retrain-2026-12")
_IGNORE = ["**/__pycache__/**", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "pandas<3", "scipy", "scikit-learn==1.9.1", "xgboost==3.3.0",
                 "lightgbm==4.7.0", "catboost==1.2.10", "optuna", "joblib")
    .add_local_dir(os.path.join(REPO_ROOT, "Plate", "script"), f"{REMOTE_ROOT}/Plate/script", ignore=_IGNORE)
    .add_local_dir(os.path.join(REPO_ROOT, "HRC", "script"), f"{REMOTE_ROOT}/HRC/script", ignore=_IGNORE)
    .add_local_dir(os.path.join(REPO_ROOT, "models", "boosted_out"), f"{REMOTE_ROOT}/models/boosted_out")
    .add_local_dir(os.path.join(REPO_ROOT, "Plate", "models"), f"{REMOTE_ROOT}/Plate/models")
    .add_local_dir(os.path.join(REPO_ROOT, "HRC", "models"), f"{REMOTE_ROOT}/HRC/models")
)
data_volume = modal.Volume.from_name("grp-plate-data")
out_volume = modal.Volume.from_name("grp-retrain-2026-12", create_if_missing=True)
FN = dict(image=image, cpu=8.0, memory=16384, volumes={"/data": data_volume, "/out": out_volume})


# ============================================================================================
# shared helpers (run inside the containers)
# ============================================================================================
def _root():
    return REMOTE_ROOT if os.path.isdir(REMOTE_ROOT) else REPO_ROOT


def _enter_repo():
    root = _root()
    for p in (os.path.join(root, "Plate"), os.path.join(root, "HRC", "script")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


def targets_for(mill):
    return PLATE_TARGETS if mill == "Plate" else HRC_TARGETS


def unit_for(key):
    return UNITS["Z_Test"] if key == "Z_Test" else UNITS[key.split("_")[0]]


def bounds_for(key):
    prefix = key.split("_")[0]
    if key.startswith("Z_"):
        return (0, 100)
    return BOUNDS.get(prefix if prefix in BOUNDS else "default", BOUNDS["default"])


def norm_heat(series):
    import pandas as pd
    text = series.astype("string").str.strip().str.upper().str.replace(r"\.0+$", "", regex=True)
    return text.where(text.notna() & (text != "") & (text != "NAN")).astype(object)


def parse_laminar_columns(frame):
    """ACC_Active, ACC_Headers_n, ACC_Temp_Post_Laminar via the training parser (as the shipped Plate recipe)."""
    import numpy as np
    import pandas as pd
    _enter_repo()
    from script.ml.data_prep import parse_laminar_header
    n = len(frame)
    hdrs = frame["ACC_Laminar_Header"].tolist() if "ACC_Laminar_Header" in frame else [np.nan] * n
    tmps = frame["ACC_Temp_Post_Laminar"].tolist() if "ACC_Temp_Post_Laminar" in frame else [np.nan] * n
    frts = frame["FM_Finish_Temp"].tolist() if "FM_Finish_Temp" in frame else [np.nan] * n
    act_l, cnt_l, tmp_l = [], [], []
    for h, t, f in zip(hdrs, tmps, frts):
        act, cnt, tmp = parse_laminar_header(h, t)
        if pd.isna(tmp) and act == 0:
            tmp = f
        act_l.append(act)
        cnt_l.append(cnt)
        tmp_l.append(tmp)
    out = frame.copy()
    out["ACC_Active"], out["ACC_Headers_n"], out["ACC_Temp_Post_Laminar"] = act_l, cnt_l, tmp_l
    return out


def read_table(mill, path, new):
    """OLD table: read exactly as the shipped recipe did. NEW table: Heat_ID as text, input repairs."""
    import numpy as np
    import pandas as pd
    if not new:
        df = pd.read_csv(path, low_memory=False)
    else:
        df = pd.read_csv(path, low_memory=False, dtype={"Heat_ID": str})
    df["Heat_norm"] = norm_heat(df["Heat_ID"])
    if mill == "HRC" and new:
        top = pd.to_numeric(df["Temp_CT_Top_C"], errors="coerce")
        bot = pd.to_numeric(df["Temp_CT_Bot_C"], errors="coerce")
        both = top.notna() & bot.notna()
        offset = float((top[both] - bot[both]).median()) if both.any() else 0.0
        df["Temp_CT_Bot_C"] = bot.where(bot.notna(), top - offset)
        df["Temp_CT_Top_C"] = top.where(top.notna(), bot + offset)
        df.attrs["ct_offset"] = offset
    return df


def incomplete_breakdown(mill, df):
    """Why rows fail the completeness rule: counts per failed input (aggregate only)."""
    import pandas as pd
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    checks = {"chemistry C or Mn missing/zero": ~((num("Chem_C") > 0) & (num("Chem_Mn") > 0))}
    if mill == "Plate":
        checks["Plate_T_mm missing"] = num("Plate_T_mm").isna()
        checks["Slab_T_mm missing"] = num("Slab_T_mm").isna()
        checks["FM_Finish_Temp missing"] = num("FM_Finish_Temp").isna()
        hdr = parse_laminar_columns(df[["ACC_Laminar_Header", "ACC_Temp_Post_Laminar", "FM_Finish_Temp"]])
        checks["headers on but no post-laminar temp"] = (hdr["ACC_Active"] == 1) & hdr["ACC_Temp_Post_Laminar"].isna()
    else:
        checks["Coil_T_mm missing"] = num("Coil_T_mm").isna()
        checks["TB_Thick_mm missing"] = num("TB_Thick_mm").isna()
        checks["Temp_FT_Avg_C missing"] = num("Temp_FT_Avg_C").isna()
        checks["Temp_CT_Top_C missing (after top/bot estimate)"] = num("Temp_CT_Top_C").isna()
        checks["Temp_CT_Bot_C missing (after top/bot estimate)"] = num("Temp_CT_Bot_C").isna()
    return {k: v.fillna(True).to_numpy() for k, v in checks.items()}


def training_rows_ok(mill, df, strict=True):
    """Rows whose key inputs are real (the feature modules would otherwise default them silently).
    strict=False keeps every row (the feature module fills the gaps with its fixed defaults)."""
    import numpy as np
    if not strict:
        return np.ones(len(df), dtype=bool)
    import pandas as pd
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    ok = (num("Chem_C") > 0) & (num("Chem_Mn") > 0)
    if mill == "Plate":
        ok &= num("Plate_T_mm").notna() & num("Slab_T_mm").notna() & num("FM_Finish_Temp").notna()
        hdr = parse_laminar_columns(df[["ACC_Laminar_Header", "ACC_Temp_Post_Laminar", "FM_Finish_Temp"]])
        ok &= ~((hdr["ACC_Active"] == 1) & hdr["ACC_Temp_Post_Laminar"].isna())
    else:
        ok &= (num("Coil_T_mm").notna() & num("TB_Thick_mm").notna() & num("Temp_FT_Avg_C").notna()
               & num("Temp_CT_Top_C").notna() & num("Temp_CT_Bot_C").notna())
    return ok.fillna(False).to_numpy()


def feature_frame(mill, df):
    """The engineered matrix the shipped models were trained on, median-filled over the table."""
    _enter_repo()
    if mill == "Plate":
        from script.ml.features import compute_metallurgical_features
        x = compute_metallurgical_features(parse_laminar_columns(df))
    else:
        from ml.features import engineer_hrc_features
        x, _ = engineer_hrc_features(df, is_train=True)
    return x.fillna(x.median())


def usable_mask(df, col, key, rows_ok=None):
    import pandas as pd
    y = pd.to_numeric(df[col], errors="coerce")
    lo, hi = bounds_for(key)
    ok = y.between(lo, hi).fillna(False).to_numpy()
    return ok if rows_ok is None else ok & rows_ok


def metrics_of(y, p, groups=None):
    import numpy as np
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        nan = float("nan")
        return {"n": 0, "r2": nan, "rmse": nan, "mae": nan, "bias": nan, "min_pred": nan, "max_pred": nan,
                "heats": 0}
    err = y - p
    sst = float(((y - y.mean()) ** 2).sum())
    out = {
        "n": int(len(y)),
        "r2": float(1.0 - (err ** 2).sum() / sst) if sst > 1e-12 else float("nan"),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(p - y)),
        "min_pred": float(p.min()),
        "max_pred": float(p.max()),
    }
    if groups is not None:
        out["heats"] = int(len(set(groups)))
    return out


def build_model(family, params, n_jobs=8):
    if family == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method="hist", n_jobs=n_jobs, random_state=42, **params)
    if family == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_jobs=n_jobs, random_state=42, verbose=-1, **params)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(thread_count=n_jobs, random_seed=42, verbose=False,
                             allow_writing_files=False, **params)


def serialize_model(model, family, stem):
    """Native artefact bytes (LightGBM text with LF endings, as the loaders require)."""
    ext = FAMILY_EXT[family]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"{stem}.{ext}")
        if family == "lgbm":
            model.booster_.save_model(path)
        else:
            model.save_model(path)
        with open(path, "rb") as fh:
            raw = fh.read()
    if family == "lgbm":
        raw = raw.replace(b"\r\n", b"\n")
    return f"{stem}.{ext}", raw


def load_shipped(mill, key, family):
    path = os.path.join(_root(), "models", "boosted_out", f"{mill}_{key}_{family}.{FAMILY_EXT[family]}")
    if family == "xgb":
        from xgboost import XGBRegressor
        m = XGBRegressor()
        m.load_model(path)
        return m
    if family == "lgbm":
        import lightgbm as lgb
        return lgb.Booster(model_file=path)
    from catboost import CatBoostRegressor
    m = CatBoostRegressor()
    m.load_model(path)
    return m


def shipped_table():
    with open(os.path.join(_root(), "models", "boosted_out", "boosted_metrics.json"), encoding="utf-8") as fh:
        return json.load(fh)


def pick_champion(per_family):
    """The app's rule: highest rounded score (grouped-CV R2 for the new models), ties in cat, xgb, lgbm order."""
    best, best_r2 = None, -1e9
    for fam in FAMILIES:
        if fam in per_family and per_family[fam] is not None:
            r2 = round(float(per_family[fam]), 4)
            if r2 > best_r2:
                best, best_r2 = fam, r2
    return best


def split_80_20(groups, n_rows, seed=42):
    """Shipped rule: GroupShuffleSplit(0.2, 42) when there are more than 50 heats, else sequential."""
    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit
    if len(set(groups)) > 50:
        return next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                    .split(np.zeros((n_rows, 1)), np.zeros(n_rows), groups))
    cut = int(n_rows * 0.8)
    return np.arange(cut), np.arange(cut, n_rows)


def group_folds(groups, k=5, shuffle=False, seed=0):
    import numpy as np
    from sklearn.model_selection import GroupKFold
    n_splits = max(2, min(k, len(set(groups))))
    kf = GroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)
    return list(kf.split(np.zeros((len(groups), 1)), groups=np.asarray(groups)))


def oof_predict(family, params, x, y, groups, shuffle=True, seed=42):
    import numpy as np
    oof = np.zeros(len(y))
    for tr, va in group_folds(groups, 5, shuffle, seed):
        m = build_model(family, params)
        m.fit(x[tr], y[tr])
        oof[va] = np.asarray(m.predict(x[va])).ravel()
    return oof


# ---- hyper-parameter search -----------------------------------------------------------------
def suggest(family, trial, n_rows):
    small = n_rows < 1500
    if family == "xgb":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 150, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 5 if small else 8),
            min_child_weight=trial.suggest_float("min_child_weight", 3.0 if small else 1.0,
                                                 30.0 if small else 20.0, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4 if small else 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 3.0 if small else 0.5, 60.0 if small else 30.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        )
    if family == "lgbm":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 150, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 6, 24 if small else 96, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 15 if small else 5, 80 if small else 60),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4 if small else 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 3.0 if small else 0.5, 60.0 if small else 30.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        )
    return dict(
        iterations=trial.suggest_int("iterations", 200, 600, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
        depth=trial.suggest_int("depth", 4, 6 if small else 8),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 3.0 if small else 1.0, 40.0 if small else 30.0, log=True),
    )


def tune(family, x, y, groups, n_trials, timeout_s):
    """Optuna TPE, GroupKFold(5) by heat on the candidate-train rows only, pooled squared error."""
    import numpy as np
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = group_folds(groups, 5, shuffle=False)

    def objective(trial):
        params = suggest(family, trial, len(y))
        sse, cnt = 0.0, 0
        for step, (tr, va) in enumerate(folds):
            m = build_model(family, params)
            m.fit(x[tr], y[tr])
            p = np.asarray(m.predict(x[va])).ravel()
            sse += float(((y[va] - p) ** 2).sum())
            cnt += len(va)
            trial.report(sse / cnt, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return sse / cnt

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s, gc_after_trial=True)
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    best = dict(study.best_trial.params)
    if family == "lgbm":
        best["subsample_freq"] = 1
    return best, float(study.best_value), len(study.trials), len(done)


# ============================================================================================
# stage a: experiment (one container per mill x target x family)
# ============================================================================================
def build_context(mill, key):
    """Everything that depends on mill+target only: old split, E, candidate-train rows."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit
    _enter_repo()
    cols_map = targets_for(mill)
    col = cols_map[key]
    old_path, new_path = (OLD_PLATE, NEW_PLATE) if mill == "Plate" else (OLD_HRC, NEW_HRC)

    # ---- old table: reproduce the shipped split with RAW ids --------------------------------
    old = read_table(mill, old_path, new=False)
    x_old_all = feature_frame(mill, old)
    y_old = pd.to_numeric(old[col], errors="coerce")
    ok_old = usable_mask(old, col, key)
    g_old = old["Heat_ID"]
    if mill == "Plate" and g_old.isna().any():
        g_old = g_old.fillna(-1 if pd.api.types.is_numeric_dtype(g_old) else "UNKNOWN_HEAT")
    g_ok = g_old[ok_old]
    n_ok = int(ok_old.sum())
    if g_ok.nunique() > 50:
        tr_o, te_o = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                          .split(np.zeros((n_ok, 1)), np.zeros(n_ok), g_ok))
    else:
        cut = int(n_ok * 0.8)
        tr_o, te_o = np.arange(cut), np.arange(cut, n_ok)
    norm_ok = old["Heat_norm"][ok_old].reset_index(drop=True)
    train_heats = set(norm_ok.iloc[tr_o].dropna())
    hold_heats = set(norm_ok.iloc[te_o].dropna())
    raw_leak = set(g_ok.iloc[tr_o].astype(str)) & set(g_ok.iloc[te_o].astype(str))
    norm_leak = train_heats & hold_heats
    all_old_heats = set(old["Heat_norm"].dropna())

    # ---- new table ---------------------------------------------------------------------------
    new = read_table(mill, new_path, new=True)
    x_new_all = feature_frame(mill, new)
    rows_ok = training_rows_ok(mill, new)
    ok_new = usable_mask(new, col, key, rows_ok)
    heat_new = new["Heat_norm"]
    e_heats = (hold_heats - train_heats) | (set(heat_new[ok_new].dropna()) - all_old_heats)
    only_new_heats = set(heat_new[ok_new].dropna()) - all_old_heats
    in_e = heat_new.isin(e_heats).to_numpy() & ok_new
    in_new_only = heat_new.isin(only_new_heats).to_numpy() & ok_new
    train_new = ok_new & ~heat_new.isin(e_heats).to_numpy()
    ctx = dict(
        old=dict(x=x_old_all, y=y_old, ok=ok_old, te=te_o, tr=tr_o, n_ok=n_ok),
        new=dict(x=x_new_all, y=pd.to_numeric(new[col], errors="coerce"), heat=heat_new,
                 ok=ok_new, e=in_e, e_new_only=in_new_only, train=train_new),
        info=dict(
            old_rows=n_ok, old_train_rows=int(len(tr_o)), old_holdout_rows=int(len(te_o)),
            old_heats_raw=int(g_ok.nunique()), old_heats_norm=int(norm_ok.nunique()),
            raw_split_leaked_raw_ids=int(len(raw_leak)), leaked_heats_after_norm=int(len(norm_leak)),
            new_usable_rows=int(ok_new.sum()), new_usable_heats=int(heat_new[ok_new].nunique()),
            rows_dropped_for_missing_inputs=int((~rows_ok & usable_mask(new, col, key)).sum()),
            e_rows=int(in_e.sum()), e_heats=int(heat_new[in_e].nunique()),
            e_old_holdout_rows=int((in_e & ~in_new_only).sum()),
            e_old_holdout_heats=int(heat_new[in_e & ~in_new_only].nunique()),
            e_new_only_rows=int(in_new_only.sum()), e_new_only_heats=int(heat_new[in_new_only].nunique()),
            train_rows=int(train_new.sum()), train_heats=int(heat_new[train_new].nunique()),
            old_holdout_heats_removed_for_leak=int(len(hold_heats & train_heats)),
        ),
    )
    return ctx


@app.function(timeout=7200, **FN)
def experiment_task(mill, key, family, n_trials=50, timeout_min=22):
    import numpy as np
    t0 = time.time()
    ctx = build_context(mill, key)
    shipped = shipped_table()[f"{mill}|{key}|{family}"]
    cols = shipped["features"]
    res = dict(mill=mill, target=key, family=family, info=ctx["info"], shipped_json=dict(
        r2=shipped["r2"], rmse=shipped["rmse"]))

    # ---- shipped model: sanity on the OLD holdout, then on E ---------------------------------
    model = load_shipped(mill, key, family)
    o = ctx["old"]
    xo = o["x"][cols].to_numpy(dtype=float)[o["ok"]]
    yo = o["y"].to_numpy(dtype=float)[o["ok"]]
    po = np.asarray(model.predict(xo[o["te"]])).ravel()
    res["shipped_old_holdout"] = metrics_of(yo[o["te"]], po)
    n = ctx["new"]
    xn = n["x"][cols].to_numpy(dtype=float)
    yn = n["y"].to_numpy(dtype=float)
    heat = n["heat"].to_numpy()
    for tag, mask in (("E", n["e"]), ("E_new_only", n["e_new_only"])):
        p = np.asarray(model.predict(xn[mask])).ravel() if mask.any() else np.zeros(0)
        res[f"shipped_{tag}"] = metrics_of(yn[mask], p, heat[mask])

    # ---- candidates on the identical column set / rows ------------------------------------------
    xt, yt, gt = xn[n["train"]], yn[n["train"]], heat[n["train"]]
    xe = {"E": (xn[n["e"]], yn[n["e"]], heat[n["e"]]),
          "E_new_only": (xn[n["e_new_only"]], yn[n["e_new_only"]], heat[n["e_new_only"]])}

    def evaluate(params):
        m = build_model(family, params)
        m.fit(xt, yt)
        out = {}
        for tag, (xx, yy, gg) in xe.items():
            out[tag] = metrics_of(yy, np.asarray(m.predict(xx)).ravel() if len(yy) else np.zeros(0), gg)
        oof = oof_predict(family, params, xt, yt, gt, shuffle=True, seed=7)
        mt = metrics_of(yt, oof)
        out["cv_r2"], out["cv_rmse"] = mt["r2"], mt["rmse"]
        return out

    res["A"] = dict(params=A_PARAMS[family], **evaluate(A_PARAMS[family]))
    t1 = time.time()
    best, hpo_mse, n_tr, n_done = tune(family, xt, yt, gt, n_trials, timeout_min * 60)
    res["B"] = dict(params=best, hpo_cv_rmse=math.sqrt(hpo_mse), trials=n_tr, completed=n_done,
                    hpo_seconds=round(time.time() - t1, 1), **evaluate(best))
    res["recipe"] = "B" if res["B"]["cv_r2"] > res["A"]["cv_r2"] + 0.002 else "A"
    res["seconds"] = round(time.time() - t0, 1)
    print(f"{mill} {key} {family}: shipped E r2 {res['shipped_E']['r2']:.4f} | A {res['A']['E']['r2']:.4f} "
          f"(cv {res['A']['cv_r2']:.4f}) | B {res['B']['E']['r2']:.4f} (cv {res['B']['cv_r2']:.4f}) -> {res['recipe']}")
    return res


# ============================================================================================
# stage b: final refit
# ============================================================================================
def _hw(abs_err, level):
    import numpy as np
    n = len(abs_err)
    q = min(1.0, math.ceil((n + 1) * level) / n)
    return float(np.quantile(abs_err, q))


@app.function(timeout=7200, **FN)
def final_boosted_task(mill, key, recipes, strict=True):
    """recipes: {family: {"recipe": "A"/"B", "params": {...}}}. 80/20 holdout, grouped OOF, 100 % refit."""
    import numpy as np
    t0 = time.time()
    col = targets_for(mill)[key]
    new_path = NEW_PLATE if mill == "Plate" else NEW_HRC
    df = read_table(mill, new_path, new=True)
    x_frame = feature_frame(mill, df)
    shipped_cols = shipped_table()[f"{mill}|{key}|cat"]["features"]
    ok = usable_mask(df, col, key, training_rows_ok(mill, df, strict))
    x = x_frame[shipped_cols].to_numpy(dtype=float)[ok]
    import pandas as pd
    y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)[ok]
    g = df["Heat_norm"].fillna("UNKNOWN_HEAT").to_numpy()[ok]
    tr, te = split_80_20(g, len(y))
    out = dict(mill=mill, target=key, n_rows=int(len(y)), n_heats=int(len(set(g))),
               n_train=int(len(tr)), n_holdout=int(len(te)), n_holdout_heats=int(len(set(g[te]))), families={})
    files = {}
    oof_all = {}
    for fam in FAMILIES:
        params = recipes[fam]["params"]
        m = build_model(fam, params)
        m.fit(x[tr], y[tr])
        ph = np.asarray(m.predict(x[te])).ravel()
        hold = metrics_of(y[te], ph)
        oof = oof_predict(fam, params, x, y, g, shuffle=True, seed=42)
        cv = metrics_of(y, oof)
        # honest coverage check: half-width from the OOF residuals of the train rows only,
        # tested on the holdout rows scored by the holdout-fit model
        hw_tr = _hw(np.abs((y - oof)[tr]), 0.95)
        cov_hold = float(np.mean(np.abs(y[te] - ph) <= hw_tr) * 100.0)
        full = build_model(fam, params)
        full.fit(x, y)
        fname, blob = serialize_model(full, fam, f"{mill}_{key}_{fam}")
        files[fname] = blob
        out["families"][fam] = dict(recipe=recipes[fam]["recipe"], params=params, holdout=hold, cv=cv,
                                    holdout_coverage_95_from_train_oof=cov_hold, holdout_hw95_from_train_oof=hw_tr,
                                    sha256=hashlib.sha256(blob).hexdigest(), size=len(blob))
        oof_all[fam] = oof
    # Champion = highest grouped-CV R2 (every family carries it); the 80/20 holdout is noise on the small-n
    # targets. Same rule as engines.champion_plan / api.core.scoring.champion_plan; ties keep cat, xgb, lgbm.
    champ = pick_champion({f: out["families"][f]["cv"]["r2"] for f in FAMILIES})
    out["champion"] = champ
    err = np.abs(y - oof_all[champ])
    n = len(err)
    naive = 1.96 * math.sqrt(float(np.mean((y - oof_all[champ]) ** 2))) / math.sqrt(50.0)
    out["conformal"] = dict(
        Mill=mill, Target=key, Unit=unit_for(key), Champion_Family=champ, Val_N=int(n),
        Val_RMSE=round(float(np.sqrt(np.mean(err ** 2))), 3), Val_MAE=round(float(np.mean(err)), 3),
        Conformal_Half_Width_95=round(_hw(err, 0.95), 2),
        Coverage_95_Pct=round(float(np.mean(err <= round(_hw(err, 0.95), 2)) * 100), 1),
        Conformal_Half_Width_90=round(_hw(err, 0.90), 2),
        Coverage_90_Pct=round(float(np.mean(err <= round(_hw(err, 0.90), 2)) * 100), 1),
        Old_Naive_Half_Width=round(naive, 2),
        Old_Naive_Coverage_Pct=round(float(np.mean(err <= round(naive, 2)) * 100), 1))
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(f"/out/boosted_out", exist_ok=True)
    for fname, blob in files.items():
        with open(f"/out/boosted_out/{fname}", "wb") as fh:
            fh.write(blob)
    out_volume.commit()
    print(f"{mill} {key}: champion {champ} holdout r2 {out['families'][champ]['holdout']['r2']:.4f} "
          f"cv r2 {out['families'][champ]['cv']['r2']:.4f} hw95 {out['conformal']['Conformal_Half_Width_95']}")
    return out, files


# ---- OLS / Ridge families and the NLR equation --------------------------------------------------
def _fit_linear(x, y, groups):
    import numpy as np
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, te = split_80_20(groups, len(y))
    mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0)
    sd[sd == 0] = 1.0
    xs = (x - mu) / sd
    fit_s = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), xs[tr]]), y[tr], rcond=None)[0]
    coef = fit_s[1:] / sd
    ols_fit = np.concatenate([[fit_s[0] - float(np.dot(coef, mu))], coef])
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 20)))
    ridge.fit(x[tr], y[tr])

    def score(pred):
        sst = ((y[te] - y[te].mean()) ** 2).sum()
        return round(float(1 - ((y[te] - pred) ** 2).sum() / sst), 4), round(float(np.sqrt(((y[te] - pred) ** 2).mean())), 3)

    ols_pred = np.column_stack([np.ones(len(te)), x[te]]) @ ols_fit
    r_pred = ridge.predict(x[te])
    return {
        "ols": {"intercept": float(ols_fit[0]), "coef": [round(float(c), 10) for c in ols_fit[1:]],
                "r2": score(ols_pred)[0], "rmse": score(ols_pred)[1]},
        "ridge": {"scaler_mean": [round(float(v), 6) for v in ridge[0].mean_],
                  "scaler_scale": [round(float(v), 6) for v in ridge[0].scale_],
                  "coef": [round(float(v), 8) for v in ridge[1].coef_],
                  "intercept": float(ridge[1].intercept_), "alpha": float(ridge[1].alpha_),
                  "r2": score(r_pred)[0], "rmse": score(r_pred)[1]},
    }


def _nlr_terms(df, parsed):
    """FROZEN term definitions (scripts/data/parse_nlr.py::term_values; app: scoring._nlr_scores)."""
    import numpy as np
    import pandas as pd
    num = lambda c, d: pd.to_numeric(df[c], errors="coerce").fillna(d)
    thick = num("Plate_T_mm", 16.0).clip(lower=1.0)
    slab = num("Slab_T_mm", 218.0).clip(lower=1.0)
    headers = pd.to_numeric(parsed["ACC_Headers_n"], errors="coerce").fillna(0.0)
    c, mn, si = num("Chem_C", .16), num("Chem_Mn", .9), num("Chem_Si", .2)
    cu, ni, cr, mo, v = (num("Chem_Cu", .02), num("Chem_Ni", .02), num("Chem_Cr", .02),
                         num("Chem_Mo", .01), num("Chem_V", .005))
    return np.column_stack([
        thick ** -0.5,
        32 * mn + 84 * si + 38 * cu + 32 * ni,
        c + mn / 6 + (cr + mo + v) / 5 + (ni + cu) / 15,
        (headers + 0.1) / thick ** 1.5,
        np.log(slab / thick),
    ]).astype(float)


@app.function(timeout=3600, **FN)
def linear_nlr_task(mill, strict=True):
    import numpy as np
    import pandas as pd
    from scipy.optimize import curve_fit
    _enter_repo()
    new_path = NEW_PLATE if mill == "Plate" else NEW_HRC
    df = read_table(mill, new_path, new=True)
    x_frame = feature_frame(mill, df)
    cols = list(x_frame.columns)
    rows_ok = training_rows_ok(mill, df)
    families, nlr, lines = {}, {}, []
    all_targets = (PLATE_TARGETS | PLATE_JOBLIB_ONLY) if mill == "Plate" else HRC_TARGETS
    for key, col in all_targets.items():
        ok = usable_mask(df, col, key, rows_ok)
        if ok.sum() < 150:
            continue
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)[ok]
        g = df["Heat_norm"].fillna("UNKNOWN_HEAT").to_numpy()[ok]
        families[key] = {"features": cols, **_fit_linear(x_frame.to_numpy(dtype=float)[ok], y, g)}
        if mill == "Plate" and key in ("YS_BN", "TS_BN"):
            from script.ml.models import MetallurgicalNLRModel
            parsed = parse_laminar_columns(df)
            terms = _nlr_terms(df, parsed)[ok]
            tr, te = split_80_20(g, len(y))
            p0 = [150.0, 50.0, 1.0, 300.0, 1.0, 5.0, 0.3, 20.0]
            bounds = ([0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.05, -50.0], [500.0, 300.0, 5.0, 1500.0, 2.0, 50.0, 1.0, 200.0])
            popt, _ = curve_fit(MetallurgicalNLRModel.constitutive_func, terms[tr], y[tr], p0=p0,
                                bounds=bounds, maxfev=10000)
            s0, c_hp, c_ss, c_ce, p1, c_cr, p2, c_eps = [float(v) for v in popt]
            p1c, p2c = float(np.clip(p1, 0.5, 2.0)), float(np.clip(p2, 0.1, 1.0))
            # round as printed, then score the PRINTED equation the way the app evaluates it
            r = lambda v, d: round(v, d)
            coefs = dict(s0=r(s0, 2), hp=r(c_hp, 2), ss=r(c_ss, 3), ce=r(c_ce, 2), p1=r(p1c, 2),
                         cr=r(c_cr, 2), p2=r(p2c, 2), eps=r(c_eps, 2))

            def evaluate(t):
                return (coefs["s0"] + coefs["hp"] * t[:, 0] + coefs["ss"] * t[:, 1]
                        + coefs["ce"] * np.maximum(0.01, t[:, 2]) ** coefs["p1"]
                        + coefs["cr"] * np.maximum(0.0, t[:, 3]) ** coefs["p2"]
                        + coefs["eps"] * np.maximum(0.01, t[:, 4]))
            pred = evaluate(terms[te])
            sst = ((y[te] - y[te].mean()) ** 2).sum()
            nlr[key] = dict(coefs=coefs, r2=round(float(1 - ((y[te] - pred) ** 2).sum() / sst), 4),
                            rmse=round(float(np.sqrt(((y[te] - pred) ** 2).mean())), 3), n_holdout=int(len(te)))
            name = {"YS_BN": "Yield Strength (Before Normalizing)",
                    "TS_BN": "Tensile Strength (Before Normalizing)"}[key]
            lines.append(f"Target [{key}] ({name}):\n  Stress = {coefs['s0']:.2f} + {coefs['hp']:.2f}*(t^-0.5) + "
                         f"{coefs['ss']:.3f}*(sigma_ss) + {coefs['ce']:.2f}*(CE^{coefs['p1']:.2f}) + "
                         f"{coefs['cr']:.2f}*(CoolingRate^{coefs['p2']:.2f}) + {coefs['eps']:.2f}*(eps_total)\n")
        print(f"{mill} {key}: OLS {families[key]['ols']['r2']:.3f} Ridge {families[key]['ridge']['r2']:.3f}"
              + (f" NLR {nlr[key]['r2']:.3f}" if key in nlr else ""))
    return dict(mill=mill, families=families, nlr=nlr, nlr_text="\n".join(lines))


# ---- joblib ensembles ---------------------------------------------------------------------------

def dump_portable(obj, compress=3):
    """joblib bytes whose XGBoost boosters travel as UBJ model bytes.

    XGBoost's own pickle state (XGBoosterSerializeToBuffer) is platform specific: a buffer written in this
    Linux container is rejected by the same xgboost version on Windows ("input stream corrupted"). A
    Booster rebuilt from save_raw("ubj") loads anywhere, and the pickle still only references importable
    classes (xgboost.core.Booster), so the existing loaders and shims need no change."""
    import copyreg
    import joblib
    from xgboost import core as xcore

    def reduce_booster(b):
        return xcore.Booster, (None, None, bytearray(b.save_raw("ubj")))

    copyreg.pickle(xcore.Booster, reduce_booster)
    try:
        buf = io.BytesIO()
        joblib.dump(obj, buf, compress=compress)
    finally:
        copyreg.dispatch_table.pop(xcore.Booster, None)
    return buf.getvalue()


def _calc_metrics(y, p):
    _enter_repo()
    from script.ml.evaluate import calculate_metrics
    return calculate_metrics(y, p)


def _heat_bootstrap(y, p, groups, iters=100, seed=42):
    """100-iteration heat-level bootstrap of the holdout: resample melts with replacement."""
    import numpy as np
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    index = {u: np.where(groups == u)[0] for u in uniq}
    r2s, rmses = [], []
    for _ in range(iters):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[u] for u in pick])
        yy, pp = y[idx], p[idx]
        sst = ((yy - yy.mean()) ** 2).sum()
        r2s.append(1 - ((yy - pp) ** 2).sum() / sst if sst > 0 else np.nan)
        rmses.append(np.sqrt(np.mean((yy - pp) ** 2)))
    q = lambda a: (round(float(np.nanpercentile(a, 2.5)), 4), round(float(np.nanpercentile(a, 97.5)), 4))
    return q(r2s), q(rmses)


def _pipeline(mill, name):
    _enter_repo()
    if mill == "Plate":
        from script.ml.models import get_model_pipeline
    else:
        from ml.models import get_model_pipeline
    return get_model_pipeline(name)


def _fit_stack(mill, X_df, y_s, groups):
    """The shipped stacking layouts. Plate: the real StackingEnsemble (grouped OOF meta, six bases).
    HRC: the shipped layout (list of ml.models wrappers, `meta_model`) with the meta-learner fitted on
    grouped out-of-fold predictions instead of in-sample ones."""
    import numpy as np
    from sklearn.linear_model import RidgeCV
    _enter_repo()
    from script.ml.tune_bootstrap import StackingEnsemble
    X_df, y_s = X_df.reset_index(drop=True), y_s.reset_index(drop=True)
    if mill == "Plate":
        ens = StackingEnsemble(model_names=["OLS", "Ridge", "XGBoost", "LightGBM", "NLR", "CatBoost"])
        ens.fit(X_df, y_s, groups)
        return ens
    names = ["Ridge", "XGBoost", "LightGBM", "CatBoost"]
    oof = np.zeros((len(X_df), len(names)))
    for tr, va in group_folds(groups, 5, shuffle=False):
        for j, nm in enumerate(names):
            m = _pipeline(mill, nm)
            m.fit(X_df.iloc[tr], y_s.iloc[tr])
            oof[va, j] = m.predict(X_df.iloc[va])
    base = []
    for nm in names:
        m = _pipeline(mill, nm)
        m.fit(X_df, y_s)
        base.append(m)
    meta = RidgeCV(alphas=np.logspace(-3, 3, 20)).fit(oof, y_s)
    ens = StackingEnsemble.__new__(StackingEnsemble)
    ens.__dict__.update({"base_model_names": names, "fitted_base_models": base, "meta_model": meta})
    return ens


def _bases(ens):
    stored = ens.fitted_base_models
    if isinstance(stored, dict):
        return dict(stored)
    return dict(zip(ens.base_model_names, stored))


def _fit_kind(mill, kind, X_df, y_s, groups):
    """kind: 'stacking' or a single base name ('Ridge', 'XGBoost', 'LightGBM', 'CatBoost')."""
    if kind == "stacking":
        return _fit_stack(mill, X_df, y_s, groups)
    m = _pipeline(mill, kind)
    m.fit(X_df.reset_index(drop=True), y_s.reset_index(drop=True))
    return m


@app.function(timeout=7200, **FN)
def joblib_task(mill, key, strict=True):
    """Holdout fit (metrics, bootstrap CI, baseline leaderboard rows), OOF for Z_Test conformal,
    then the 100 % refit pickled in the shipped bundle layout."""
    import joblib
    import numpy as np
    import pandas as pd
    _enter_repo()
    t0 = time.time()
    col = (PLATE_TARGETS | PLATE_JOBLIB_ONLY)[key] if mill == "Plate" else HRC_TARGETS[key]
    new_path = NEW_PLATE if mill == "Plate" else NEW_HRC
    df = read_table(mill, new_path, new=True)
    x_frame = feature_frame(mill, df)
    ok = usable_mask(df, col, key, training_rows_ok(mill, df, strict))
    subset = PLATE_JOBLIB[key][1] if mill == "Plate" else None
    X_all = x_frame.loc[ok].reset_index(drop=True)
    cols = list(subset) if subset else list(X_all.columns)
    Xs = X_all[cols]
    y_s = pd.to_numeric(df.loc[ok, col], errors="coerce").reset_index(drop=True)
    y = y_s.to_numpy(dtype=float)
    g = df["Heat_norm"].fillna("UNKNOWN_HEAT").to_numpy()[ok]
    tr, te = split_80_20(g, len(y))
    res = dict(mill=mill, target=key, n_rows=int(len(y)), n_heats=int(len(set(g))), n_holdout=int(len(te)))
    target_name = {"YS_BN": "Yield Strength (Before Normalizing)", "TS_BN": "Tensile Strength (Before Normalizing)",
                   "EL_BN": "Elongation (Before Normalizing)", "YS_AN": "Yield Strength (After Normalizing)",
                   "TS_AN": "Tensile Strength (After Normalizing)", "EL_AN": "Elongation (After Normalizing)",
                   "Impact_0C": "Impact Energy at 0 °C", "Impact_m20C": "Impact Energy at -20 °C",
                   "Impact_m40C": "Impact Energy at -40 °C",
                   "Z_Test": "Through-Thickness Reduction of Area (Z-Test)"}[key]
    tol = 2.5 if key.startswith("EL") else 20.0

    def r2_rmse_mae(yt, pp):
        m = metrics_of(yt, pp)
        return m["r2"], m["rmse"], m["mae"]

    def hit(yt, pp, t):
        return round(float(np.mean(np.abs(yt - pp) <= t) * 100.0), 1)

    # ---- holdout fit on the train rows: stacking + every base ----
    ens_h = _fit_stack(mill, Xs.iloc[tr], y_s.iloc[tr], g[tr])
    ph_stack = np.asarray(ens_h.predict(Xs.iloc[te])).ravel()
    stack_m = dict(zip(("r2", "rmse", "mae"), r2_rmse_mae(y[te], ph_stack)))
    bases = _bases(ens_h)
    pred_te, pred_tr = {}, {}
    for nm in ("OLS", "NLR", "Ridge", "XGBoost", "LightGBM", "CatBoost"):
        mdl = bases.get(nm)
        if mdl is None:
            mdl = _pipeline(mill, nm)
            mdl.fit(Xs.iloc[tr].reset_index(drop=True), y_s.iloc[tr].reset_index(drop=True))
            bases[nm] = mdl
        pred_te[nm] = np.asarray(mdl.predict(Xs.iloc[te])).ravel()
        pred_tr[nm] = np.asarray(mdl.predict(Xs.iloc[tr])).ravel()
    baseline = []
    for nm in ("OLS", "NLR", "Ridge", "XGBoost", "LightGBM", "CatBoost"):
        a = r2_rmse_mae(y[tr], pred_tr[nm])
        b = r2_rmse_mae(y[te], pred_te[nm])
        mm = _calc_metrics(y[te], pred_te[nm])
        if mill == "Plate":
            baseline.append(dict(Model=nm, Train_R2=a[0], Val_R2=b[0], Train_RMSE=a[1], Val_RMSE=b[1],
                                 Train_MAE=a[2], Val_MAE=b[2], Val_MAPE_pct=mm["MAPE_pct"],
                                 Val_HitRate_20MPa=mm["HitRate_20MPa_pct"], Train_Samples=int(len(tr)),
                                 Val_Samples=int(len(te))))
        else:
            baseline.append(dict(Model=nm, Train_R2=a[0], Val_R2=b[0], Val_RMSE=b[1], Val_MAE=b[2],
                                 Val_MAPE=mm["MAPE_pct"], Val_HitRate_Tol=hit(y[te], pred_te[nm], tol),
                                 Samples=int(len(te))))
    res["baseline"] = baseline
    singles = ("Ridge", "XGBoost", "LightGBM", "CatBoost")
    best_single = max(singles, key=lambda k: r2_rmse_mae(y[te], pred_te[k])[0])
    single_m = dict(zip(("r2", "rmse", "mae"), r2_rmse_mae(y[te], pred_te[best_single])))
    kind = "stacking" if stack_m["r2"] >= single_m["r2"] - 0.002 else best_single
    ph = ph_stack if kind == "stacking" else pred_te[best_single]
    final_m = stack_m if kind == "stacking" else single_m
    res.update(stacking_holdout=stack_m, bagged_mean_holdout=single_m, final_kind=kind,
               final_holdout=final_m, best_single=best_single)
    metrics = _calc_metrics(y[te], ph)
    boot = _heat_bootstrap(y[te], ph, g[te])
    res["bootstrap"] = dict(Val_R2=round(final_m["r2"], 4), R2_95_CI_Low=boot[0][0], R2_95_CI_High=boot[0][1],
                            Val_RMSE=round(final_m["rmse"], 2), RMSE_95_CI_Low=boot[1][0], RMSE_95_CI_High=boot[1][1])
    res["hit"] = hit(y[te], ph, tol)

    # ---- Z_Test (no native models): grouped OOF of the chosen model for the conformal row ----
    if key == "Z_Test":
        oof = np.zeros(len(y))
        for a, b in group_folds(g, 5, shuffle=True, seed=42):
            e = _fit_kind(mill, kind, Xs.iloc[a], y_s.iloc[a], g[a])
            oof[b] = np.asarray(e.predict(Xs.iloc[b])).ravel()
        err = np.abs(y - oof)
        naive = 1.96 * math.sqrt(float(np.mean((y - oof) ** 2))) / math.sqrt(50.0)
        hw95, hw90 = round(_hw(err, 0.95), 2), round(_hw(err, 0.90), 2)
        res["conformal"] = dict(
            Mill="Plate", Target="Z_Test", Unit="%", Champion_Family="joblib_bundle", Val_N=int(len(err)),
            Val_RMSE=round(float(np.sqrt(np.mean(err ** 2))), 3), Val_MAE=round(float(np.mean(err)), 3),
            Conformal_Half_Width_95=hw95, Coverage_95_Pct=round(float(np.mean(err <= hw95) * 100), 1),
            Conformal_Half_Width_90=hw90, Coverage_90_Pct=round(float(np.mean(err <= hw90) * 100), 1),
            Old_Naive_Half_Width=round(naive, 2),
            Old_Naive_Coverage_Pct=round(float(np.mean(err <= round(naive, 2)) * 100), 1))

    # ---- 100 % refit in the shipped bundle layouts ----
    files = {}
    final = _fit_kind(mill, kind, Xs, y_s, g)
    model_type = "Stacking_Ensemble" if kind == "stacking" else "Bagged_Ensemble"
    best_nm = max(("XGBoost", "LightGBM", "CatBoost"), key=lambda k: r2_rmse_mae(y[te], pred_te[k])[0])
    if mill == "Plate":
        bundle = dict(target=key, target_name=target_name, model_type=model_type, model=final, metrics=metrics,
                      bootstrap_ci={"r2_ci": boot[0], "rmse_ci": boot[1]}, features=list(cols))
        dest = f"Plate/models/{key}_tuned_ensemble.joblib"
    else:
        bundle = dict(model=final, model_name="Bagged_Ensemble" if kind == "stacking" else kind, target_key=key,
                      val_r2=round(final_m["r2"], 4), feature_names=list(cols), spec_map=None)
        dest = f"HRC/models/{key}_tuned_ensemble.joblib"
    files[dest] = dump_portable(bundle)
    res["tuned"] = dict(model_type=model_type, kind=kind)
    if (mill == "Plate" and PLATE_JOBLIB[key][2]) or mill == "HRC":
        best_final = _fit_kind(mill, best_nm, Xs, y_s, g)
        bm = r2_rmse_mae(y[te], pred_te[best_nm])
        if mill == "Plate":
            mm = _calc_metrics(y[te], pred_te[best_nm])
            a = r2_rmse_mae(y[tr], pred_tr[best_nm])
            bundle_b = dict(target=key, target_name=target_name, unit=unit_for(key), model_family=best_nm,
                            model=best_final, features=list(cols), metrics={
                                "Target": key, "Target_Name": target_name, "Unit": unit_for(key), "Model": best_nm,
                                "Train_R2": a[0], "Val_R2": bm[0], "Train_RMSE": a[1], "Val_RMSE": bm[1],
                                "Train_MAE": a[2], "Val_MAE": bm[2], "Val_MAPE_pct": mm["MAPE_pct"],
                                "Val_HitRate_20MPa": mm["HitRate_20MPa_pct"], "Train_Samples": int(len(tr)),
                                "Val_Samples": int(len(te))})
            dest_b = f"Plate/models/{key}_best_model.joblib"
        else:
            bundle_b = dict(model=best_final, model_name=best_nm, target_key=key, val_r2=round(bm[0], 4),
                            feature_names=list(cols), spec_map=None)
            dest_b = f"HRC/models/{key}_best_model.joblib"
        files[dest_b] = dump_portable(bundle_b)
        res["best_model"] = dict(model_family=best_nm, val_r2=round(bm[0], 4))
    res["seconds"] = round(time.time() - t0, 1)
    for rel, blob in files.items():
        dst = os.path.join("/out", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as fh:
            fh.write(blob)
    out_volume.commit()
    print(f"{mill} {key}: joblib {model_type}/{kind}, holdout r2 {final_m['r2']:.4f} in {res['seconds']}s")
    return res, files



# ============================================================================================
# stage a2: repeated grouped CV (A vs B) and the incomplete-row ablation
# ============================================================================================
@app.function(timeout=7200, **FN)
def repeatcv_task(mill, key, family, params_a, params_b, repeats=5):
    """5 x 5 grouped CV (different shuffle seeds) on the candidate-train rows: fold-level R2 mean and sd."""
    import numpy as np
    t0 = time.time()
    ctx = build_context(mill, key)
    n = ctx["new"]
    cols = shipped_table()[f"{mill}|{key}|{family}"]["features"]
    x = n["x"][cols].to_numpy(dtype=float)[n["train"]]
    y = n["y"].to_numpy(dtype=float)[n["train"]]
    g = n["heat"].to_numpy()[n["train"]]
    out = {"mill": mill, "target": key, "family": family, "n_train": int(len(y)), "A": {"folds": [], "pooled": []},
           "B": {"folds": [], "pooled": []}}
    for rep in range(repeats):
        folds = group_folds(g, 5, shuffle=True, seed=100 + rep)
        for tag, params in (("A", params_a), ("B", params_b)):
            oof = np.zeros(len(y))
            for tr, va in folds:
                m = build_model(family, params)
                m.fit(x[tr], y[tr])
                oof[va] = np.asarray(m.predict(x[va])).ravel()
                out[tag]["folds"].append(metrics_of(y[va], oof[va])["r2"])
            out[tag]["pooled"].append(metrics_of(y, oof)["r2"])
    for tag in ("A", "B"):
        f = np.array(out[tag]["folds"])
        out[tag].update(mean=float(f.mean()), sd=float(f.std(ddof=1)), pooled_mean=float(np.mean(out[tag]["pooled"])),
                        pooled_sd=float(np.std(out[tag]["pooled"], ddof=1)))
    out["seconds"] = round(time.time() - t0, 1)
    print(f"{mill} {key} {family}: A {out['A']['mean']:.4f}+-{out['A']['sd']:.4f}  B {out['B']['mean']:.4f}+-{out['B']['sd']:.4f}")
    return out


@app.function(timeout=7200, **FN)
def droptest_task(mill, key, repeats=3):
    """Do rows that lack inputs hurt? Grouped CV (shipped recipe, xgb), scored on rows with complete inputs only,
    training with the incomplete rows removed (strict) versus kept (feature-module defaults fill the gaps)."""
    import numpy as np
    _enter_repo()
    col = (PLATE_TARGETS | PLATE_JOBLIB_ONLY)[key] if mill == "Plate" else HRC_TARGETS[key]
    df = read_table(mill, NEW_PLATE if mill == "Plate" else NEW_HRC, new=True)
    x_frame = feature_frame(mill, df)
    cols = shipped_table()[f"{mill}|{key}|xgb"]["features"] if f"{mill}|{key}|xgb" in shipped_table() else list(x_frame.columns)
    use = usable_mask(df, col, key)
    complete = training_rows_ok(mill, df, True)
    bd = incomplete_breakdown(mill, df)
    inc = use & ~complete
    breakdown = {k: int((v & use).sum()) for k, v in bd.items()}
    import pandas as pd
    raw_ct = None
    if mill == "HRC":
        raw = pd.read_csv(NEW_HRC, usecols=["Temp_CT_Top_C", "Temp_CT_Bot_C", "Temp_Transfer_Bar_C"], low_memory=False)
        t, b = (pd.to_numeric(raw[c], errors="coerce") for c in ("Temp_CT_Top_C", "Temp_CT_Bot_C"))
        tb = pd.to_numeric(raw["Temp_Transfer_Bar_C"], errors="coerce")
        raw_ct = {"neither_CT": int((use & t.isna().to_numpy() & b.isna().to_numpy()).sum()),
                  "transfer_bar_missing_among_usable": int((use & tb.isna().to_numpy()).sum())}
    x = x_frame[cols].to_numpy(dtype=float)[use]
    y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)[use]
    g = df["Heat_norm"].fillna("UNKNOWN_HEAT").to_numpy()[use]
    comp = complete[use]
    res = {"mill": mill, "target": key, "usable_rows": int(use.sum()), "incomplete_rows": int(inc.sum()),
           "breakdown_rows_failing_each_check": breakdown, "extra": raw_ct, "strict": [], "keep": []}
    for rep in range(repeats):
        for tr, va in group_folds(g, 5, shuffle=True, seed=200 + rep):
            va_c = va[comp[va]]
            for tag, tr_use in (("strict", tr[comp[tr]]), ("keep", tr)):
                m = build_model("xgb", A_PARAMS["xgb"])
                m.fit(x[tr_use], y[tr_use])
                res[tag].append(metrics_of(y[va_c], np.asarray(m.predict(x[va_c])).ravel())["r2"])
    for tag in ("strict", "keep"):
        f = np.array(res[tag])
        res[tag] = dict(mean=float(f.mean()), sd=float(f.std(ddof=1)), n=int(len(f)))
    print(f"{mill} {key}: strict {res['strict']['mean']:.4f} keep {res['keep']['mean']:.4f}; incomplete {res['incomplete_rows']}")
    return res

# ============================================================================================
# local side: reports, assembly, sweeps
# ============================================================================================
def _fmt(m, keys=("n", "heats", "r2", "rmse", "mae", "bias", "min_pred")):
    if m is None:
        return "-"
    return " ".join(f"{k}={m[k]:.4g}" if isinstance(m.get(k), float) else f"{k}={m.get(k)}" for k in keys)


def render_experiment(results):
    """Tables per target: champion rows (E set and new-heats-only) plus per-family detail."""
    lines = []
    by = {}
    for r in results:
        by.setdefault((r["mill"], r["target"]), {})[r["family"]] = r
    summary = []
    lines.append("EXPERIMENT: shipped vs candidate A (shipped recipe, new data) vs candidate B (Optuna), "
                 "on heats no model trained on")
    for (mill, key), fams in by.items():
        any_r = next(iter(fams.values()))
        info = any_r["info"]
        ship_pick = pick_champion({f: fams[f]["shipped_json"]["r2"] for f in fams})
        a_pick = max(fams, key=lambda f: fams[f]["A"]["cv_r2"])
        b_pick = max(fams, key=lambda f: fams[f]["B"]["cv_r2"])
        chosen = {f: fams[f][fams[f]["recipe"]] for f in fams}
        c_pick = max(fams, key=lambda f: chosen[f]["cv_r2"])
        lines.append("")
        lines.append(f"--- {mill} {key} ---")
        lines.append(f"  old split: {info['old_rows']} usable rows, {info['old_heats_raw']} raw ids / {info['old_heats_norm']} "
                     f"melts; raw ids shared by train and holdout: {info['raw_split_leaked_raw_ids']}; "
                     f"melts on both sides after normalising: {info['leaked_heats_after_norm']}")
        lines.append(f"  E: {info['e_rows']} rows / {info['e_heats']} heats (old-holdout part {info['e_old_holdout_rows']} / "
                     f"{info['e_old_holdout_heats']}, new-heats-only {info['e_new_only_rows']} / {info['e_new_only_heats']}); "
                     f"candidate train {info['train_rows']} rows / {info['train_heats']} heats; "
                     f"{info['rows_dropped_for_missing_inputs']} usable rows dropped for missing inputs")
        sh = fams[ship_pick]
        lines.append(f"  shipped champion {ship_pick}: json r2 {sh['shipped_json']['r2']:.4f}; on its OLD holdout "
                     f"r2 {sh['shipped_old_holdout']['r2']:.4f} rmse {sh['shipped_old_holdout']['rmse']:.3f}")
        for tag in ("E", "E_new_only"):
            lines.append(f"  [{tag}] shipped {ship_pick}: " + _fmt(sh[f"shipped_{tag}"]))
            lines.append(f"  [{tag}] A champ {a_pick}: " + _fmt(fams[a_pick]["A"][tag]) + f" cv_r2={fams[a_pick]['A']['cv_r2']:.4f}")
            lines.append(f"  [{tag}] B champ {b_pick}: " + _fmt(fams[b_pick]["B"][tag]) + f" cv_r2={fams[b_pick]['B']['cv_r2']:.4f}")
            lines.append(f"  [{tag}] chosen {c_pick}/{fams[c_pick]['recipe']}: " + _fmt(chosen[c_pick][tag]))
        for f in FAMILIES:
            if f not in fams:
                continue
            r = fams[f]
            lines.append(f"    {f:5} shipped E r2 {r['shipped_E']['r2']:.4f} | A E r2 {r['A']['E']['r2']:.4f} cv {r['A']['cv_r2']:.4f} "
                         f"| B E r2 {r['B']['E']['r2']:.4f} cv {r['B']['cv_r2']:.4f} ({r['B']['completed']}/{r['B']['trials']} trials) "
                         f"-> {r['recipe']}")
        summary.append(dict(mill=mill, target=key, info=info, shipped_champion=ship_pick, a_champion=a_pick,
                            b_champion=b_pick, chosen_champion=c_pick, recipes={f: fams[f]["recipe"] for f in fams}))
    return "\n".join(lines), summary


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=float)
        fh.write("\n")


def write_bytes(path, blob):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(blob)


def _read_repo_json(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as fh:
        return json.load(fh)


def assemble(cand, boosted, joblibs, linears):
    """Write the candidate tree: native models, metrics, registry, conformal, bootstrap, leaderboards."""
    import pandas as pd
    boosted_dir = os.path.join(cand, "models", "boosted_out")
    metrics = {}
    conformal = {"Plate": [], "HRC": []}
    champion_stats = {}
    for (mill, key), (res, files) in boosted.items():
        for fname, blob in files.items():
            write_bytes(os.path.join(boosted_dir, fname), blob)
        feats = _read_repo_json("models", "boosted_out", "boosted_metrics.json")[f"{mill}|{key}|cat"]["features"]
        for fam in FAMILIES:
            f = res["families"][fam]
            metrics[f"{mill}|{key}|{fam}"] = {
                "r2": round(f["holdout"]["r2"], 4), "rmse": round(f["holdout"]["rmse"], 3),
                "mae": round(f["holdout"]["mae"], 3), "features": feats,
                "cv_r2": round(f["cv"]["r2"], 4), "cv_rmse": round(f["cv"]["rmse"], 3),
                "n_rows": res["n_rows"], "n_heats": res["n_heats"], "recipe": f["recipe"], "params": f["params"],
            }
        conformal[mill].append(res["conformal"])
        champion_stats[(mill, key)] = res
    # keep the shipped key order (Plate then HRC, targets as before)
    shipped_order = list(_read_repo_json("models", "boosted_out", "boosted_metrics.json").keys())
    write_json(os.path.join(boosted_dir, "boosted_metrics.json"), {k: metrics[k] for k in shipped_order if k in metrics})

    for (mill, key), (res, files) in joblibs.items():
        for rel, blob in files.items():
            write_bytes(os.path.join(cand, *rel.split("/")), blob)
        if res.get("conformal"):
            conformal[mill].append(res["conformal"])

    cols = ["Mill", "Target", "Unit", "Champion_Family", "Val_N", "Val_RMSE", "Val_MAE", "Conformal_Half_Width_95",
            "Coverage_95_Pct", "Conformal_Half_Width_90", "Coverage_90_Pct", "Old_Naive_Half_Width", "Old_Naive_Coverage_Pct"]
    order = {"Plate": list(PLATE_TARGETS) + ["Z_Test"], "HRC": list(HRC_TARGETS)}
    for mill, rows in conformal.items():
        rows.sort(key=lambda r: order[mill].index(r["Target"]))
        os.makedirs(os.path.join(cand, mill, "reports"), exist_ok=True)
        pd.DataFrame(rows, columns=cols).to_csv(os.path.join(cand, mill, "reports", "conformal_intervals.csv"),
                                                index=False, lineterminator="\n")

    # bootstrap CSVs
    boot_cols = ["Target", "Model", "Val_R2", "R2_95_CI_Low", "R2_95_CI_High", "Val_RMSE", "RMSE_95_CI_Low", "RMSE_95_CI_High"]
    for mill in ("Plate", "HRC"):
        rows = []
        for key in order[mill]:
            item = joblibs.get((mill, key))
            if item:
                rows.append(dict(Target=key, Model="Bagged_Bootstrap", **item[0]["bootstrap"]))
        name = "bootstrap_confidence_intervals.csv" if mill == "Plate" else "hrc_bootstrap_confidence_intervals.csv"
        pd.DataFrame(rows, columns=boot_cols).to_csv(os.path.join(cand, mill, "reports", name), index=False, lineterminator="\n")

    # leaderboards
    for mill in ("Plate", "HRC"):
        tune_rows, base_rows = [], []
        for key in order[mill]:
            item = joblibs.get((mill, key))
            if not item:
                continue
            r = item[0]
            name_ = {"YS_BN": "Yield Strength (Before Normalizing)", "TS_BN": "Tensile Strength (Before Normalizing)",
                     "EL_BN": "Elongation (Before Normalizing)", "YS_AN": "Yield Strength (After Normalizing)",
                     "TS_AN": "Tensile Strength (After Normalizing)", "EL_AN": "Elongation (After Normalizing)",
                     "Impact_0C": "Impact Energy at 0 °C", "Impact_m20C": "Impact Energy at -20 °C",
                     "Impact_m40C": "Impact Energy at -40 °C", "Z_Test": "Through-Thickness Reduction of Area (Z-Test)"}[key]
            sel = r["tuned"]["model_type"]
            st, bg, final = r["stacking_holdout"], r["bagged_mean_holdout"], r["final_holdout"]
            row = dict(Target=key, Target_Name=name_, Unit=unit_for(key), Stacking_R2=round(st["r2"], 4),
                       Stacking_RMSE=round(st["rmse"], 2), Bagged_R2=round(bg["r2"], 4), Bagged_RMSE=round(bg["rmse"], 2),
                       Final_Selected_Model=sel, Final_Val_R2=round(final["r2"], 4), Final_Val_RMSE=round(final["rmse"], 2))
            row["Val_HitRate_20MPa" if mill == "Plate" else "Val_HitRate_Tol"] = r["hit"]
            row["Samples"] = r["n_rows"] if mill == "Plate" else r["n_holdout"]
            tune_rows.append(row)
            for b in r.get("baseline", []):
                base_rows.append(dict(Target=key, Target_Name=name_, Unit=unit_for(key), **b))
        if mill == "Plate":
            pd.DataFrame(tune_rows).to_csv(os.path.join(cand, mill, "reports", "tuning_and_ensemble_leaderboard.csv"), index=False, lineterminator="\n")
            pd.DataFrame(base_rows).to_csv(os.path.join(cand, mill, "reports", "baseline_leaderboard.csv"), index=False, lineterminator="\n")
        else:
            pd.DataFrame(tune_rows).to_csv(os.path.join(cand, mill, "reports", "hrc_tuning_leaderboard.csv"), index=False, lineterminator="\n")
            pd.DataFrame(base_rows).to_csv(os.path.join(cand, mill, "reports", "hrc_baseline_leaderboard.csv"), index=False, lineterminator="\n")

    # linear families / NLR
    lin = {}
    nlr_json = {"Plate": {}, "HRC": {}}
    for mill, res in linears.items():
        lin[mill] = res["families"]
        if res["nlr"]:
            for key, info in res["nlr"].items():
                c = info["coefs"]
                nlr_json[mill][key] = {"intercept": c["s0"], "terms": [
                    {"coef": c["hp"], "var": "t", "power": -0.5}, {"coef": c["ss"], "var": "sigma_ss", "power": 1.0},
                    {"coef": c["ce"], "var": "CE", "power": c["p1"]}, {"coef": c["cr"], "var": "CoolingRate", "power": c["p2"]},
                    {"coef": c["eps"], "var": "eps_total", "power": 1.0}], "r2": info["r2"]}
            os.makedirs(os.path.join(cand, mill, "reports"), exist_ok=True)
            with open(os.path.join(cand, mill, "reports", "nlr_constitutive_formulas.txt"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(res["nlr_text"])
    with open(os.path.join(cand, "models", "linear_families.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(lin, fh, separators=(",", ":"))
    write_json(os.path.join(cand, "models", "nlr_models.json"), nlr_json)

    # registry
    reg = _read_repo_json("models", "registry.json")
    reg["registry_version"] = REGISTRY_VERSION
    reg["updated_at"] = f"{TODAY}T00:00:00Z"
    models = []
    for old_entry in reg["models"]:
        mill, key, fam = old_entry["mill"], old_entry["target"], old_entry["family"]
        res = boosted[(mill, key)][0]
        f = res["families"][fam]
        conf = res["conformal"]
        entry = dict(old_entry)
        entry.update(model_id=f"{mill}_{key}_{fam}_v3.0", sha256=f["sha256"], val_r2=round(f["holdout"]["r2"], 4),
                     val_rmse=round(f["holdout"]["rmse"], 3), conformal_half_width_95=conf["Conformal_Half_Width_95"],
                     empirical_coverage_95_pct=conf["Coverage_95_Pct"],
                     num_features=len(metrics[f"{mill}|{key}|{fam}"]["features"]))
        models.append(entry)
    reg["models"] = models
    reg["total_models"] = len(models)
    write_json(os.path.join(cand, "models", "registry.json"), reg)


def collect_volume(candidate_dir):
    """Not needed for the run itself (results are returned), kept to pull the volume on demand."""
    os.system(f'python -m modal volume get grp-retrain-2026-12 / "{candidate_dir}/_volume" --force')


def parse_targets(spec):
    """'Plate:TS_BN,HRC:TS_BN' -> set of (mill, target); empty -> everything."""
    if not spec:
        return None
    return {tuple(item.split(":")) for item in spec.split(",") if item}


@app.local_entrypoint()
def main(stage: str = "experiment", trials: int = 50, candidate_dir: str = "", only: str = "",
         experiment_json: str = "", timeout_min: int = 22, keep_incomplete: str = ""):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cand = candidate_dir or DEFAULT_CANDIDATE_DIR
    os.makedirs(cand, exist_ok=True)
    only_set = parse_targets(only)
    exp_path = experiment_json or os.path.join(cand, "experiment_results.json")

    all_boosted = [(m, k) for m, d in (("Plate", PLATE_TARGETS), ("HRC", HRC_TARGETS)) for k in d]
    todo = [mk for mk in all_boosted if only_set is None or mk in only_set]

    if stage in ("experiment", "all"):
        args = [(m, k, f, trials, timeout_min) for (m, k) in todo for f in FAMILIES]
        print(f"experiment: {len(args)} containers ({trials} Optuna trials each)")
        t0 = time.time()
        results = []
        for out in experiment_task.starmap(args, return_exceptions=True):
            if isinstance(out, Exception):
                print("FAILED:", repr(out)[:300])
                continue
            results.append(out)
        print(f"experiment finished in {(time.time() - t0) / 60:.1f} min, {len(results)}/{len(args)} ok")
        write_json(exp_path, results)
        text, summary = render_experiment(results)
        with open(os.path.join(cand, "experiment_report.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        write_json(os.path.join(cand, "experiment_summary.json"), summary)
        print(text)

    rep_path = os.path.join(cand, "repeatcv_results.json")
    if stage in ("repeatcv", "all"):
        with open(exp_path, encoding="utf-8") as fh:
            exp = json.load(fh)
        args = [(r["mill"], r["target"], r["family"], r["A"]["params"], r["B"]["params"]) for r in exp
                if only_set is None or (r["mill"], r["target"]) in only_set]
        t0 = time.time()
        rep = []
        for out in repeatcv_task.starmap(args, return_exceptions=True):
            if isinstance(out, Exception):
                print("FAILED repeatcv:", repr(out)[:300])
                continue
            rep.append(out)
        write_json(rep_path, rep)
        print(f"repeatcv finished in {(time.time() - t0) / 60:.1f} min, {len(rep)}/{len(args)} ok")
        dargs = [(m, k) for (m, k) in todo if m == "HRC" or k in ("YS_BN", "TS_BN", "EL_BN")]
        drops = []
        for out in droptest_task.starmap(dargs, return_exceptions=True):
            if isinstance(out, Exception):
                print("FAILED droptest:", repr(out)[:300])
                continue
            drops.append(out)
        write_json(os.path.join(cand, "droptest_results.json"), drops)
        print(f"droptest finished, {len(drops)}/{len(dargs)} ok")

    if stage in ("final", "all"):
        with open(exp_path, encoding="utf-8") as fh:
            exp = json.load(fh)
        rule = {}
        if os.path.exists(rep_path):
            with open(rep_path, encoding="utf-8") as fh:
                for r in json.load(fh):
                    rule[(r["mill"], r["target"], r["family"])] = r
        keep_set = {m for m in keep_incomplete.split(",") if m}
        chosen = {}
        for r in exp:
            rc = r["recipe"]
            rr = rule.get((r["mill"], r["target"], r["family"]))
            if rr is not None:
                gain = rr["B"]["mean"] - rr["A"]["mean"]
                small = r["info"]["train_rows"] < 1500
                if small:
                    rc = "B" if gain > rr["A"]["sd"] else "A"      # small n: B must beat A by more than 1 fold-sd
                else:
                    rc = "B" if gain > 0.002 else "A"
            chosen.setdefault((r["mill"], r["target"]), {})[r["family"]] = {
                "recipe": rc, "params": r[rc]["params"]}
        t0 = time.time()
        calls = []
        for (m, k) in todo:
            rec = chosen.get((m, k))
            if rec is None or any(f not in rec for f in FAMILIES):
                print(f"no complete experiment result for {m} {k}; using recipe A")
                rec = {f: {"recipe": "A", "params": A_PARAMS[f]} for f in FAMILIES}
            calls.append((m, k, rec))
        handles = [final_boosted_task.spawn(*c, strict=(c[0] not in keep_set)) for c in calls]
        j_keys = [("Plate", k) for k in list(PLATE_TARGETS) + ["Z_Test"]] + [("HRC", k) for k in HRC_TARGETS]
        j_keys = [mk for mk in j_keys if only_set is None or mk in only_set]
        j_handles = [joblib_task.spawn(m, k, strict=(m not in keep_set)) for (m, k) in j_keys]
        l_handles = [linear_nlr_task.spawn(m, strict=(m not in keep_set)) for m in ("Plate", "HRC")]
        boosted = {}
        for c, h in zip(calls, handles):
            try:
                boosted[(c[0], c[1])] = h.get()
            except Exception as exc:
                print("FAILED final boosted", c[:2], repr(exc)[:300])
        joblibs = {}
        for mk, h in zip(j_keys, j_handles):
            try:
                joblibs[mk] = h.get()
            except Exception as exc:
                print("FAILED joblib", mk, repr(exc)[:300])
        linears = {}
        for m, h in zip(("Plate", "HRC"), l_handles):
            try:
                linears[m] = h.get()
            except Exception as exc:
                print("FAILED linear", m, repr(exc)[:300])
        print(f"final stage finished in {(time.time() - t0) / 60:.1f} min")
        write_json(os.path.join(cand, "final_results.json"),
                   {"boosted": {f"{m}|{k}": v[0] for (m, k), v in boosted.items()},
                    "joblib": {f"{m}|{k}": v[0] for (m, k), v in joblibs.items()},
                    "linear": {m: {kk: vv for kk, vv in v.items() if kk != "families"} for m, v in linears.items()}})
        if only_set is None and len(boosted) == len(all_boosted) and len(linears) == 2:
            assemble(cand, boosted, joblibs, linears)
            print("candidate tree written to", cand)
        else:
            print("partial run: candidate tree not assembled")

    if stage in ("sweep", "all"):
        import subprocess
        subprocess.run([sys.executable, os.path.abspath(__file__), "--local-sweep", cand], check=False)


# ============================================================================================
# local scoring checks and sweeps (no training): overlay the candidate on a copy of the repo
# ============================================================================================
def _overlay_repo(cand):
    import shutil
    tmp = os.path.join(cand, "_overlay_repo")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    for d in ("app", "Plate", "HRC", "models"):
        src = os.path.join(REPO_ROOT, d)
        dst = os.path.join(tmp, d)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("csv", "__pycache__", "raw", "notebooks"))
    for rel in ("models", os.path.join("Plate", "models"), os.path.join("Plate", "reports"),
                os.path.join("HRC", "models"), os.path.join("HRC", "reports")):
        src = os.path.join(cand, rel)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(tmp, rel), dirs_exist_ok=True)
    return tmp


_SWEEP_DRIVER = r'''
import json, os, sys, warnings
warnings.filterwarnings("ignore")
root, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(root, "app"))
import numpy as np, pandas as pd
from core import scoring
ENGINES = ["Champion GBDT (Recommended)", "CatBoost", "XGBoost", "LightGBM", "Ensemble (.joblib)", "OLS / Linear", "NLR"]
spec = json.load(open(sys.argv[4]))
res = {"verify": {}, "sweeps": {}}
for mill, base in spec["base"].items():
    frame = pd.DataFrame([base])
    for eng in ENGINES:
        try:
            out_df = scoring.score_frame(mill, frame, eng)
            res["verify"][f"{mill}|{eng}"] = {k: (float(out_df[k].iloc[0]) if k in out_df.columns else None) for k in
                                              (spec["targets"][mill])}
        except Exception as exc:
            res["verify"][f"{mill}|{eng}"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    for var, grid in spec["grids"][mill].items():
        rows = []
        for v in grid:
            r = dict(base)
            if var == "CT":
                r["Temp_CT_Top_C"] = v
                r["Temp_CT_Bot_C"] = v - spec["ct_offset"]
            elif var == "ACC_Laminar_Header":
                r[var] = v
                r["ACC_Temp_Post_Laminar"] = r["FM_Finish_Temp"] - (spec["acc_drop"] if v > 0 else 0.0)
            elif var == "FM_Finish_Temp":
                r[var] = v
                r["ACC_Temp_Post_Laminar"] = v - spec["acc_drop"]
            else:
                r[var] = v
            rows.append(r)
        sc = scoring.score_frame(mill, pd.DataFrame(rows), "Champion GBDT (Recommended)")
        res["sweeps"][f"{mill}|{var}"] = {"grid": [float(v) for v in grid],
                                          **{k: [float(x) for x in sc[k]] for k in ("TS_BN", "YS_BN") if k in sc.columns}}
json.dump(res, open(out, "w"), indent=1)
'''


def local_sweep(cand):
    """Verify every engine scores finite on a median row with the candidate overlaid, then sweep one
    input at a time (P10..P90 of the tested rows) for shipped vs candidate champions."""
    import subprocess
    import numpy as np
    import pandas as pd
    for p in (os.path.join(REPO_ROOT, "Plate"), os.path.join(REPO_ROOT, "HRC", "script")):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = {"base": {}, "grids": {}, "targets": {}, "ct_offset": 15.0}
    tested = {"Plate": ["YS_Before_N_MPa", "TS_Before_N_MPa"], "HRC": ["YS_BN_MPa", "TS_BN_MPa"]}
    for mill, path in (("Plate", os.path.join(REPO_ROOT, "Plate", "csv", "plate_rolling_2026_cleaned.csv")),
                       ("HRC", os.path.join(REPO_ROOT, "HRC", "csv", "steckel_mill_cleaned.csv"))):
        df = pd.read_csv(path, low_memory=False, dtype={"Heat_ID": str})
        df = df[df[tested[mill]].notna().any(axis=1)]
        if mill == "Plate":
            df = parse_laminar_columns(df)
            cols = ["Slab_T_mm", "Plate_T_mm", "Plate_W_mm", "Chem_C", "Chem_Mn", "Chem_Si", "Chem_Al", "Chem_S",
                    "Chem_P", "Chem_Nb", "Chem_V", "Chem_Mo", "Chem_Ti", "Chem_Cu", "Chem_Ni", "Chem_Cr", "Chem_N",
                    "Chem_CE", "TB_Ratio", "FM_Temp_Before_Rolling", "FM_Finish_Temp", "FM_Last_Pass_Drafting",
                    "ACC_Temp_Post_Laminar"]
            base = {c: float(pd.to_numeric(df[c], errors="coerce").median()) for c in cols}
            base["ACC_Laminar_Header"] = 2.0
            base["Rolling_Type"] = "AR"
            lam = df[df["ACC_Active"] == 1]
            spec["acc_drop"] = float((pd.to_numeric(lam["FM_Finish_Temp"], errors="coerce")
                                      - pd.to_numeric(lam["ACC_Temp_Post_Laminar"], errors="coerce")).median())
            base["ACC_Temp_Post_Laminar"] = base["FM_Finish_Temp"] - spec["acc_drop"]
            grid_vars = {"Chem_C": "Chem_C", "Chem_Mn": "Chem_Mn", "Chem_Nb": "Chem_Nb", "Plate_T_mm": "Plate_T_mm",
                         "FM_Finish_Temp": "FM_Finish_Temp"}
            grids = {v: list(np.round(np.nanpercentile(pd.to_numeric(df[c], errors="coerce"), np.linspace(10, 90, 9)), 4))
                     for v, c in grid_vars.items()}
            grids["ACC_Laminar_Header"] = [0, 1, 2, 3, 4, 5, 6, 8]
            spec["targets"][mill] = list(PLATE_TARGETS) + ["Z_Test"]
        else:
            cols = ["Coil_T_mm", "Coil_W_mm", "TB_Thick_mm", "Temp_Transfer_Bar_C", "Temp_FT_Avg_C", "Temp_CT_Top_C",
                    "Temp_CT_Bot_C", "Chem_C", "Chem_Si", "Chem_Mn", "Chem_P", "Chem_S", "Chem_Nb", "Chem_Cu",
                    "Chem_Cr", "Chem_Ni", "Chem_Mo", "Chem_V", "Chem_Al", "Chem_Ti", "Chem_N", "Chem_B", "Chem_CE"]
            base = {c: float(pd.to_numeric(df[c], errors="coerce").median()) for c in cols}
            both = df["Temp_CT_Top_C"].notna() & df["Temp_CT_Bot_C"].notna()
            spec["ct_offset"] = float((df.loc[both, "Temp_CT_Top_C"] - df.loc[both, "Temp_CT_Bot_C"]).median())
            base["Temp_CT_Bot_C"] = base["Temp_CT_Top_C"] - spec["ct_offset"]
            grid_vars = {"Chem_C": "Chem_C", "Chem_Mn": "Chem_Mn", "Chem_Nb": "Chem_Nb", "Coil_T_mm": "Coil_T_mm",
                         "Temp_FT_Avg_C": "Temp_FT_Avg_C"}
            grids = {v: list(np.round(np.nanpercentile(pd.to_numeric(df[c], errors="coerce"), np.linspace(10, 90, 9)), 4))
                     for v, c in grid_vars.items()}
            grids["CT"] = list(np.round(np.nanpercentile(pd.to_numeric(df["Temp_CT_Top_C"], errors="coerce"),
                                                         np.linspace(10, 90, 9)), 1))
            spec["targets"][mill] = list(HRC_TARGETS)
        spec["base"][mill] = base
        spec["grids"][mill] = grids
    spec_path = os.path.join(cand, "_sweep_spec.json")
    write_json(spec_path, spec)
    driver = os.path.join(cand, "_sweep_driver.py")
    with open(driver, "w", encoding="utf-8") as fh:
        fh.write(_SWEEP_DRIVER)
    results = {}
    for tag, root in (("shipped", REPO_ROOT), ("candidate", _overlay_repo(cand))):
        out = os.path.join(cand, f"_sweep_{tag}.json")
        proc = subprocess.run([sys.executable, driver, root, out, tag, spec_path], capture_output=True, text=True,
                              cwd=root, env={**os.environ, "PYTHONUTF8": "1"})
        if proc.returncode != 0:
            print(f"[{tag}] driver failed:\n{proc.stderr[-1500:]}")
            continue
        with open(out, encoding="utf-8") as fh:
            results[tag] = json.load(fh)
    lines = ["SCORING CHECK (median tested schedule, every engine; candidate overlaid on a copy of the repo)"]
    for tag, res in results.items():
        bad = 0
        for k, v in res["verify"].items():
            if "error" in v:
                lines.append(f"  [{tag}] {k}: ERROR {v['error']}")
                bad += 1
                continue
            nonfinite = [t for t, x in v.items() if x is None or not np.isfinite(x)]
            if nonfinite and not (k.endswith("NLR") or k.endswith("OLS / Linear")):
                bad += 1
                lines.append(f"  [{tag}] {k}: not finite -> {nonfinite}")
        lines.append(f"  [{tag}] {len(res['verify'])} mill/engine combinations, {bad} with a problem "
                     "(NLR/OLS legitimately skip targets they do not carry)")
    if "shipped" in results and "candidate" in results:
        lines.append("\nSWEEPS (champion engine, median tested schedule, one input at a time, P10 -> P90)")
        lines.append(f"{'mill/var':26} {'tgt':6} {'shipped d/total':>16} {'new d/total':>14}  verdict")
        for key in results["candidate"]["sweeps"]:
            s_old, s_new = results["shipped"]["sweeps"][key], results["candidate"]["sweeps"][key]
            for tgt in ("TS_BN", "YS_BN"):
                if tgt not in s_old or tgt not in s_new:
                    continue
                a, b = np.array(s_old[tgt]), np.array(s_new[tgt])
                da, db = a[-1] - a[0], b[-1] - b[0]
                span = max(abs(da), abs(db), 1e-9)
                mono_a = np.mean(np.diff(a) >= -1e-9) if len(a) > 1 else 1
                mono_b = np.mean(np.diff(b) >= -1e-9) if len(b) > 1 else 1
                flag = []
                if da * db < 0 and span > 3:
                    flag.append("DIRECTION CHANGED")
                if abs(db - da) > max(15.0, 0.5 * abs(da)):
                    flag.append("magnitude differs")
                lines.append(f"{key:26} {tgt:6} {da:+9.1f}/{a.mean():6.0f} {db:+9.1f}/{b.mean():6.0f}  "
                             f"{'; '.join(flag) or 'ok'} (monotone share old {mono_a:.0%}, new {mono_b:.0%}; "
                             f"range {s_new['grid'][0]:g}..{s_new['grid'][-1]:g})")
    text = "\n".join(lines)
    with open(os.path.join(cand, "sweep_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--local-sweep":
        local_sweep(sys.argv[2])

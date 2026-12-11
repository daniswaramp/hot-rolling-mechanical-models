"""Modal deployment for the app's heavy calculations (called by ``app/core/remote_compute.py``).

Deploy once from anywhere, with Modal credentials in the environment::

    modal deploy cloud/modal_app.py

App name: ``hrcm-compute``. Five functions, each invoked only by an explicit user action in
the Streamlit UI ("Calculate", "Calculate scores", "Calculate capability"):

    recipe_search(mill, raw, thickness, requirements, chemistries, entry_range,
                  finish_range, cooling, headers_range, ct_range, k)
        -> the dict ``optimizer.run_recipe_search`` returns

    pareto_frontier(mill, raw, thickness, requirements, chemistries, entry_range,
                    finish_range, cooling, headers_range, ct_range, k, step, max_points)
        -> the dict ``optimizer.pareto_frontier`` returns

    robust_recipe(mill, raw, thickness, requirements, chemistries, entry_range,
                  finish_range, cooling, headers_range, ct_range, k, step, alpha,
                  n_samples, seed, n_candidates)
        -> the dict ``optimizer.robust_recipe`` returns

    score_batch(mill, payload, engine)
        -> scored frame as parquet bytes (payload is the uploaded frame as parquet bytes)

    capability(payload)
        -> the dict ``core.capability.capability_resample`` returns (payload is the small
           argument dict: mill, raw, target, lsl, usl, samples, bands, engine)

The image is the repository's own requirements.txt plus the repository itself, mounted at
/root/repo, so the remote code is byte-identical to the checkout that was deployed: the
same feature modules, the same model artifacts and the same selection math. Nothing in
this file runs at import time beyond declaring the app and the image; the containers only
start when one of the five functions is called.

Do not put credentials in this file or anywhere in the repository. The Modal client reads
MODAL_TOKEN_ID / MODAL_TOKEN_SECRET from the environment of the deploying machine, and the
Streamlit app reads them from st.secrets or its own environment.
"""

import os
import sys

import modal

# This file lives in cloud/; the mounted repository root is its parent.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE_REPO = "/root/repo"
REMOTE_APP_DIR = "/root/repo/app"

# The mount carries the repo, not the workshop: no history, no caches, no scratch output.
IMAGE_IGNORE = [
    ".git", ".git/**",
    "**/.git/**",
    "**/__pycache__/**", "**/*.pyc", "**/*.pyo",
    ".pytest_cache/**", "**/.pytest_cache/**",
    "tests", "tests/**",
    "notebooks", "notebooks/**",
    "docs", "docs/**",
    "graphify-out", "graphify-out/**",
    "push-to-GH", "push-to-GH/**",
    ".devcontainer", ".devcontainer/**",
    ".github", ".github/**",
    ".commandcode", ".commandcode/**",
    # training data and the web app never belong in a compute image (the repo is public)
    "Data Training", "Data Training/**",
    "**/csv", "**/csv/**",
    "web", "web/**",
]

app = modal.App("hrcm-compute")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(os.path.join(REPO_ROOT, "requirements.txt"))
    .add_local_dir(REPO_ROOT, remote_path=REMOTE_REPO, ignore=IMAGE_IGNORE)
)


_WARMED = False


def _enter_repo():
    """Make the shipped app importable and the repository the working directory.

    The app's packages (``core``, ``views``) live under app/, so app/ must be on
    sys.path; the model artifacts and the specification workbook are located relative to
    the repository root, so the working directory has to be /root/repo. The chdir is
    guarded so a local in-process run (``Function.local``) also works off a checkout.
    """
    for path in (REMOTE_REPO, REMOTE_APP_DIR):
        if path not in sys.path:
            sys.path.insert(0, path)
    if os.path.isdir(REMOTE_REPO):
        os.chdir(REMOTE_REPO)
    else:
        for path in (REPO_ROOT, os.path.join(REPO_ROOT, "app")):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)


def _warm_models():
    """Pre-load boosted metadata for both routes once per container process (idempotent)."""
    global _WARMED
    if _WARMED:
        return
    from core import engines  # noqa: PLC0415 - resolved after _enter_repo puts app/ on sys.path

    engines.boosted_index("Plate")
    engines.boosted_index("HRC")
    _WARMED = True


# cpu / memory / timeout as documented in the repo plan; the idle window before a container
# scales down is `scaledown_window` in modal 1.x (the 0.x name `container_idle_timeout` is
# rejected by the installed client, so the deploy would fail with a TypeError).
@app.function(image=image, cpu=2.0, memory=2048, timeout=600, scaledown_window=600)
def recipe_search(mill, raw, thickness, requirements, chemistries, entry_range,
                  finish_range, cooling="air", headers_range=(4, 8), ct_range=None,
                  k=1.0):
    """The inverse-optimizer recipe search, running the local selection math verbatim."""
    _enter_repo()
    _warm_models()
    from core import optimizer  # noqa: PLC0415 - imported after sys.path is set up

    return optimizer.run_recipe_search(
        mill, raw, thickness, requirements, chemistries, entry_range, finish_range,
        cooling=cooling, headers_range=headers_range, ct_range=ct_range, k=k)


@app.function(image=image, cpu=2.0, memory=2048, timeout=600, scaledown_window=600)
def pareto_frontier(mill, raw, thickness, requirements, chemistries, entry_range,
                    finish_range, cooling="air", headers_range=(4, 8), ct_range=None,
                    k=1.0, step=10.0, max_points=40):
    """The non-dominated recipe frontier, running the local frontier math verbatim."""
    _enter_repo()
    _warm_models()
    from core import optimizer  # noqa: PLC0415 - imported after sys.path is set up

    return optimizer.pareto_frontier(
        mill, raw, thickness, requirements, chemistries, entry_range, finish_range,
        cooling=cooling, headers_range=headers_range, ct_range=ct_range, k=k, step=step,
        max_points=max_points)


@app.function(image=image, cpu=2.0, memory=2048, timeout=600, scaledown_window=600)
def robust_recipe(mill, raw, thickness, requirements, chemistries, entry_range,
                  finish_range, cooling="air", headers_range=(4, 8), ct_range=None,
                  k=1.0, step=10.0, alpha=0.10, n_samples=200, seed=42, n_candidates=40):
    """The robust (Monte-Carlo CVaR) recipe, running the local study math verbatim."""
    _enter_repo()
    _warm_models()
    from core import optimizer  # noqa: PLC0415 - imported after sys.path is set up

    return optimizer.robust_recipe(
        mill, raw, thickness, requirements, chemistries, entry_range, finish_range,
        cooling=cooling, headers_range=headers_range, ct_range=ct_range, k=k, step=step,
        alpha=alpha, n_samples=n_samples, seed=seed, n_candidates=n_candidates)


@app.function(image=image, cpu=2.0, memory=2048, timeout=600, scaledown_window=600)
def score_batch(mill, payload, engine="Champion GBDT (Recommended)"):
    """Score an uploaded sheet: parquet bytes in, parquet bytes out.

    The scoring layer is imported inside the function (it pulls in the models and pandas)
    rather than at container import time, which keeps the cold start of the cheap functions
    short.
    """
    import io

    import pandas as pd

    _enter_repo()
    _warm_models()
    from core.scoring import score_frame  # noqa: PLC0415

    frame = pd.read_parquet(io.BytesIO(payload))
    return score_frame(mill, frame, engine=engine).to_parquet(index=False)


@app.function(image=image, cpu=2.0, memory=2048, timeout=600, scaledown_window=600)
def capability(payload):
    """The Monte-Carlo capability study, through the same pure helper the local path uses."""
    _enter_repo()
    _warm_models()
    from core.capability import capability_resample  # noqa: PLC0415

    return capability_resample(
        payload["mill"], payload["raw"], payload["target"], payload["lsl"],
        payload["usl"], payload["samples"], payload["bands"], engine=payload["engine"])

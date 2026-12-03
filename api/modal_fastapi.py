"""Unified Modal deployment for the Dual-Mill FastAPI backend + async workers.

Deploy with:
    modal secret create hrcm-api-key HRCM_API_KEY="<strong-random-secret>"
    modal deploy api/modal_fastapi.py

App name: ``hrcm-api`` (scale-to-zero always: min_containers=0, scaledown_window=300).
"""

import os
import sys

for _thread_cap in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_cap, "2")

import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE_REPO = "/root/repo"

IMAGE_IGNORE = [
    ".git", ".git/**", "**/.git/**",
    "**/__pycache__/**", "**/*.pyc", "**/*.pyo",
    ".pytest_cache/**", "**/.pytest_cache/**",
    "tests", "tests/**",
    "notebooks", "notebooks/**",
    "docs", "docs/**",
    "graphify-out", "graphify-out/**",
    "push-to-GH", "push-to-GH/**",
    "web", "web/**",
    "node_modules", "**/node_modules/**",
    ".next", "**/.next/**",
    ".devcontainer", ".devcontainer/**",
    ".github", ".github/**",
    ".commandcode", ".commandcode/**",
    ".env", ".env.*", "**/.env", "**/.env.*",
    ".modal.toml", "**/.modal.toml",
    ".streamlit/secrets.toml",
    ".vercel", ".vercel/**", "**/.vercel", "**/.vercel/**",
    "Plate/csv", "Plate/csv/**", "Plate/raw", "Plate/raw/**",
    "HRC/csv", "HRC/csv/**", "HRC/raw", "HRC/raw/**",
    "catboost_info", "catboost_info/**", "**/catboost_info/**",
]

app = modal.App("hrcm-api")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(os.path.join(REPO_ROOT, "api", "requirements.txt"))
    .add_local_dir(REPO_ROOT, remote_path=REMOTE_REPO, ignore=IMAGE_IGNORE)
)

ATLAS_VOL = modal.Volume.from_name("hrcm-atlas", create_if_missing=True)
SHADOW_VOL = modal.Volume.from_name("hrcm-shadow", create_if_missing=True)
ARTIFACTS_VOL = modal.Volume.from_name("hrcm-artifacts", create_if_missing=True)

VOLUMES = {
    "/data/atlas": ATLAS_VOL,
    "/data/shadow": SHADOW_VOL,
    "/data/artifacts": ARTIFACTS_VOL,
}


def _enter_repo():
    base = REMOTE_REPO if os.path.isdir(REMOTE_REPO) else REPO_ROOT
    app_dir = os.path.join(base, "app")
    for p in (app_dir, base):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(base)


@app.function(
    image=image,
    cpu=2.0,
    memory=2048,
    min_containers=0,
    scaledown_window=300,
    secrets=[modal.Secret.from_name("hrcm-api-key")],
    volumes=VOLUMES,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def fastapi_app():
    _enter_repo()
    from api.main import create_app
    return create_app()


@app.function(image=image, cpu=2.0, memory=2048, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_recipe(payload: dict) -> dict:
    _enter_repo()
    from api.routers.optimizer import run_recipe_worker
    return run_recipe_worker(payload)


@app.function(image=image, cpu=2.0, memory=2048, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_pareto(payload: dict) -> dict:
    _enter_repo()
    from api.routers.optimizer import run_pareto_worker
    return run_pareto_worker(payload)


@app.function(image=image, cpu=4.0, memory=4096, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_robust(payload: dict) -> dict:
    _enter_repo()
    from api.routers.optimizer import run_robust_worker
    return run_robust_worker(payload)


@app.function(image=image, cpu=2.0, memory=2048, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_triage(payload: dict) -> dict:
    _enter_repo()
    from api.routers.optimizer import run_triage_worker
    return run_triage_worker(payload)


@app.function(image=image, cpu=2.0, memory=2048, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_batch(mill: str, content: bytes, filename: str, engine: str) -> dict:
    _enter_repo()
    from api.routers.operations import run_batch_worker
    return run_batch_worker(mill, content, filename, engine)


@app.function(image=image, cpu=2.0, memory=2048, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_atlas(payload: dict) -> dict:
    _enter_repo()
    from api.routers.operations import run_atlas_worker
    return run_atlas_worker(payload)


@app.function(image=image, cpu=2.0, memory=2048, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_shadow(mill: str, csv_bytes: bytes, engine: str) -> dict:
    _enter_repo()
    from api.routers.operations import run_shadow_worker
    return run_shadow_worker(mill, csv_bytes, engine)


@app.function(image=image, cpu=4.0, memory=4096, timeout=900, scaledown_window=300, volumes=VOLUMES)
def worker_retrain(mill: str, content: bytes, filename: str, target: str, family: str, test_share: float) -> dict:
    _enter_repo()
    from api.routers.operations import run_retrain_worker
    return run_retrain_worker(mill, content, filename, target, family, test_share)

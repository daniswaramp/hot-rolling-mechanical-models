"""Unified async job dispatcher and volume storage adapter (Modal + local dev fallback)."""

from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
import tempfile
import time
import uuid
from typing import Any, Callable

from api.core.json_sanitize import sanitize_json

_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hrcm-job")
_LOCAL_JOBS: dict[str, Future] = {}

_LOCAL_VOL_ROOT = os.path.join(tempfile.gettempdir(), "hrcm_local_volumes")

ATLAS_DIR = "/data/atlas" if os.environ.get("MODAL_ENVIRONMENT") else os.path.join(_LOCAL_VOL_ROOT, "atlas")
SHADOW_DIR = "/data/shadow" if os.environ.get("MODAL_ENVIRONMENT") else os.path.join(_LOCAL_VOL_ROOT, "shadow")
ARTIFACTS_DIR = "/data/artifacts" if os.environ.get("MODAL_ENVIRONMENT") else os.path.join(_LOCAL_VOL_ROOT, "artifacts")

_ARTIFACT_TTL_S = 24 * 3600


def is_modal_runtime() -> bool:
    return bool(os.environ.get("MODAL_ENVIRONMENT"))


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _commit_volume(vol_name: str):
    if not is_modal_runtime():
        return
    try:
        import modal  # noqa: PLC0415
        vol = modal.Volume.from_name(vol_name, create_if_missing=True)
        vol.commit()
    except Exception:
        pass


def _reload_volume(vol_name: str):
    if not is_modal_runtime():
        return
    try:
        import modal  # noqa: PLC0415
        vol = modal.Volume.from_name(vol_name, create_if_missing=True)
        vol.reload()
    except Exception:
        pass


def save_artifact(data: bytes, filename: str, media_type: str) -> str:
    """Persist downloadable binary artifact (.xlsx, .joblib) and prune >24h old files."""
    _ensure_dir(ARTIFACTS_DIR)
    now = time.time()
    for fname in os.listdir(ARTIFACTS_DIR):
        if fname == "training_log.json":
            continue
        fpath = os.path.join(ARTIFACTS_DIR, fname)
        try:
            if os.path.isfile(fpath) and (now - os.path.getmtime(fpath)) > _ARTIFACT_TTL_S:
                os.remove(fpath)
        except OSError:
            pass

    artifact_id = uuid.uuid4().hex
    ext = os.path.splitext(filename)[1] or ".bin"
    blob_path = os.path.join(ARTIFACTS_DIR, f"{artifact_id}{ext}")
    meta_path = os.path.join(ARTIFACTS_DIR, f"{artifact_id}.meta.json")
    with open(blob_path, "wb") as fh:
        fh.write(data)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            {"artifact_id": artifact_id, "filename": filename, "media_type": media_type,
             "blob": os.path.basename(blob_path), "created_at": now},
            fh,
        )
    _commit_volume("hrcm-artifacts")
    return artifact_id


def load_artifact(artifact_id: str) -> tuple[bytes, str, str] | None:
    """Return (bytes, filename, media_type) or None."""
    safe_id = "".join(ch for ch in artifact_id if ch.isalnum())
    if not safe_id or safe_id != artifact_id:
        return None
    _reload_volume("hrcm-artifacts")
    meta_path = os.path.join(ARTIFACTS_DIR, f"{safe_id}.meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    blob_path = os.path.join(ARTIFACTS_DIR, meta["blob"])
    if not os.path.exists(blob_path):
        return None
    with open(blob_path, "rb") as fh:
        return fh.read(), meta["filename"], meta["media_type"]


def read_training_log() -> list[dict]:
    _reload_volume("hrcm-artifacts")
    path = os.path.join(ARTIFACTS_DIR, "training_log.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return []


def append_training_log(entry: dict) -> list[dict]:
    _ensure_dir(ARTIFACTS_DIR)
    rows = read_training_log()
    rows.append(entry)
    path = os.path.join(ARTIFACTS_DIR, "training_log.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    _commit_volume("hrcm-artifacts")
    return rows


def save_atlas_bytes(mill: str, payload: bytes):
    _ensure_dir(ATLAS_DIR)
    path = os.path.join(ATLAS_DIR, f"{mill}.parquet")
    with open(path, "wb") as fh:
        fh.write(payload)
    _commit_volume("hrcm-atlas")


def load_atlas_bytes(mill: str) -> bytes | None:
    _reload_volume("hrcm-atlas")
    path = os.path.join(ATLAS_DIR, f"{mill}.parquet")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return fh.read()


def save_shadow_record(mill: str, record: dict):
    _ensure_dir(SHADOW_DIR)
    path = os.path.join(SHADOW_DIR, f"{mill}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(sanitize_json(record), fh)
    _commit_volume("hrcm-shadow")


def load_shadow_record(mill: str) -> dict | None:
    _reload_volume("hrcm-shadow")
    path = os.path.join(SHADOW_DIR, f"{mill}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def submit_job(modal_fn_name: str, local_fn: Callable[..., Any], *args, **kwargs) -> str:
    """Spawn on Modal when running in Modal environment, else run in local ThreadPoolExecutor."""
    if is_modal_runtime():
        try:
            import modal  # noqa: PLC0415
            fn = modal.Function.from_name("hrcm-api", modal_fn_name)
            call = fn.spawn(*args, **kwargs)
            return str(call.object_id)
        except Exception:
            # Fall through to in-container executor if Modal spawn lookup fails
            pass

    job_id = f"local-{uuid.uuid4().hex}"
    _LOCAL_JOBS[job_id] = _EXECUTOR.submit(local_fn, *args, **kwargs)
    return job_id


def get_job_status(job_id: str) -> dict[str, Any]:
    """Poll job status for either local ThreadPoolExecutor jobs or Modal FunctionCalls."""
    if job_id.startswith("local-"):
        fut = _LOCAL_JOBS.get(job_id)
        if fut is None:
            return {"job_id": job_id, "status": "failed", "result": None, "error": "Unknown job_id"}
        if not fut.done():
            return {"job_id": job_id, "status": "running" if fut.running() else "pending", "result": None, "error": None}
        try:
            res = fut.result()
            return {"job_id": job_id, "status": "succeeded", "result": sanitize_json(res), "error": None}
        except Exception as exc:
            return {"job_id": job_id, "status": "failed", "result": None, "error": f"{type(exc).__name__}: {exc}"}

    if is_modal_runtime():
        try:
            import modal  # noqa: PLC0415
            call = modal.FunctionCall.from_id(job_id)
            try:
                res = call.get(timeout=0)
                return {"job_id": job_id, "status": "succeeded", "result": sanitize_json(res), "error": None}
            except TimeoutError:
                return {"job_id": job_id, "status": "running", "result": None, "error": None}
        except Exception as exc:
            return {"job_id": job_id, "status": "failed", "result": None, "error": f"{type(exc).__name__}: {exc}"}

    return {"job_id": job_id, "status": "failed", "result": None, "error": "Job not found"}

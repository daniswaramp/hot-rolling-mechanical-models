"""FastAPI application factory for the Dual-Mill Mechanical Property Platform."""

from contextlib import asynccontextmanager
import hmac
import os
import sys

for _thread_cap in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_cap, "2")

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_APP_DIR = os.path.join(_REPO_ROOT, "app")
for _p in (_APP_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import explainer  # noqa: E402
import grade_templates as gt  # noqa: E402
import spec_checker as sc  # noqa: E402
from api.core.scoring import boosted_index  # noqa: E402
from api.core.specs import BUILD  # noqa: E402
from api.routers import (  # noqa: E402
    capability,
    health,
    jobs,
    operations,
    optimizer,
    physics,
    predict,
    surface,
)


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    """Enforce shared secret X-API-Key whenever HRCM_API_KEY is configured."""
    expected = os.environ.get("HRCM_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(
        x_api_key.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm lightweight JSON metadata and spec workbook at container startup
    try:
        boosted_index("Plate")
        boosted_index("HRC")
        sc.load_specifications()
        gt.load()
        explainer.get_applicability_domain()
    except Exception:
        pass
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="GRP Dual-Mill Mechanical Property API",
        version="2.1.0",
        description=f"FastAPI + Modal compute backend ({BUILD})",
        lifespan=lifespan,
    )

    origins_env = os.environ.get("ALLOWED_ORIGINS", "*")
    allow_origins = [o.strip() for o in origins_env.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    auth_deps = [Depends(verify_api_key)]
    for r in (
        health.router,
        predict.router,
        optimizer.router,
        surface.router,
        capability.router,
        physics.router,
        operations.router,
        jobs.router,
    ):
        app.include_router(r, prefix="/api/v1", dependencies=auth_deps)

    return app


app = create_app()

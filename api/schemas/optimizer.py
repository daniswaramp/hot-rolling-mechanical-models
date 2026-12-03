"""Pydantic schemas for Inverse Optimizer endpoints."""

from typing import Any, Optional

from pydantic import BaseModel, Field

from api.schemas.common import MillRoute, RawSchedule


class ChemConstraints(BaseModel):
    ce_min: Optional[float] = None
    ce_max: Optional[float] = None
    pcm_min: Optional[float] = None
    pcm_max: Optional[float] = None
    nb_max: Optional[float] = None
    v_max: Optional[float] = None
    ti_max: Optional[float] = None


class OptimizerBaseRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    thickness: float
    spec: Optional[str] = None
    grade: Optional[str] = None
    preset_spec: Optional[str] = None
    rolling_type: str = "AR"
    slab_choice: str = "__auto__"
    requirements: Optional[list[dict[str, Any]]] = None
    chem_constraints: Optional[ChemConstraints] = None
    entry_range: tuple[float, float]
    finish_range: tuple[float, float]
    cooling: str = "air"
    headers_range: tuple[int, int] = (4, 8)
    ct_range: Optional[tuple[float, float]] = None
    k: float = Field(default=1.0, ge=0.0, le=3.0)
    step: float = Field(default=10.0, gt=0.0)


class OptimizerRecipeRequest(OptimizerBaseRequest):
    pass


class OptimizerParetoRequest(OptimizerBaseRequest):
    max_points: int = Field(default=40, ge=1, le=200)


class OptimizerRobustRequest(OptimizerBaseRequest):
    alpha: float = Field(default=0.10, ge=0.05, le=0.50)
    n_samples: int = Field(default=200, ge=20, le=1000)
    seed: int = 42
    n_candidates: int = Field(default=40, ge=5, le=100)


class OptimizerTriageRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    thickness: Optional[float] = None
    k: float = Field(default=1.0, ge=0.0, le=3.0)
    max_specs: int = Field(default=20, ge=1, le=100)
    step: float = Field(default=20.0, gt=0.0)

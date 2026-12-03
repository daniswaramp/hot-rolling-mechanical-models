"""Pydantic schemas for Response Surface, Capability, Atlas, and Shadow endpoints."""

from typing import Optional

from pydantic import BaseModel, Field

from api.schemas.common import MillRoute, RawSchedule


class SurfaceSliceRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    x_key: str
    xs: list[float]
    y_keys: list[str]
    engine: str = "Champion GBDT (Recommended)"
    couple_post: bool = True
    deviations: Optional[dict[str, float]] = None
    n_draws: int = Field(default=16, ge=4, le=48)
    seed: int = 42
    include_trends: bool = True
    limits: Optional[dict[str, tuple[float, float]]] = None


class SurfaceGridRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    x_key: str
    y_key: str
    xs: list[float]
    ys: list[float]
    target: str
    engine: str = "Champion GBDT (Recommended)"
    couple_post: bool = True
    deviations: Optional[dict[str, float]] = None
    n_draws: int = Field(default=12, ge=4, le=48)
    seed: int = 42
    spec_label: Optional[str] = None
    rolling_type: str = "AR"


class CapabilitySingleRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    target: str
    lsl: float
    usl: float
    samples: int = Field(default=800, ge=50, le=5000)
    bands: dict[str, float] = Field(default_factory=dict)
    engine: str = "Champion GBDT (Recommended)"


class CapabilityRangedRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    process_ranges: dict[str, tuple[float, float]]
    geometry_ranges: dict[str, tuple[float, float]]
    targets: dict[str, Optional[float]]
    samples: int = Field(default=1000, ge=100, le=5000)
    engine: str = "Champion GBDT (Recommended)"
    include_conformal: bool = False
    couple_post: bool = True
    seed: int = 42
    include_samples: bool = True


class AtlasBuildRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    axes: Optional[list[str]] = None
    grid_sizes: Optional[list[int]] = None
    engine: str = "Champion GBDT (Recommended)"


class AtlasSliceRequest(BaseModel):
    target: str
    x_axis: str
    y_axis: str
    fixed: dict[str, float]
    n: int = Field(default=60, ge=15, le=120)


class ShadowPreviewRequest(BaseModel):
    raw: RawSchedule
    scope: str = "Global route bias"
    engine: str = "Champion GBDT (Recommended)"

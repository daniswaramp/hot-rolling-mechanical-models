"""Pydantic schemas for Precipitation, Pass Schedule, and Furnace Normalizing endpoints."""

from typing import Optional

from pydantic import BaseModel, Field

from api.schemas.common import MillRoute, RawSchedule


class PrecipitationRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    ternary_metal: str = "Nb"
    ternary_temp_c: Optional[float] = None
    zener_radius_nm: float = Field(default=20.0, ge=1.0, le=200.0)
    driving_pressure_mpa: float = Field(default=1.0, ge=0.05, le=10.0)
    hold_time_s: float = Field(default=600.0, ge=0.0)
    hold_temp_c: Optional[float] = None
    stages: Optional[list[tuple[str, float, float]]] = None


class PassScheduleRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    tb_mm: float = Field(ge=5.0, le=200.0)
    n_passes: int = Field(ge=2, le=15)
    mode: str = "Equal drafting (mm)"
    equal_draft: Optional[float] = None
    custom_drafts: Optional[list[float]] = None
    gauge_mm: float = Field(ge=1.0, le=150.0)
    t1_c: float = Field(ge=650.0, le=1300.0)
    dt_c: float = Field(ge=0.0, le=120.0)
    t_int_s: float = Field(ge=0.5, le=600.0)
    pass_duration_s: float = Field(ge=0.05, le=10.0)
    roll_radius_mm: float = Field(ge=150.0, le=800.0)
    d0_um: float = Field(ge=10.0, le=500.0)


class NormalizingPredictRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    t_soak_c: float = Field(default=910.0, ge=600.0, le=1150.0)
    residence_min: float = Field(default=30.0, ge=2.0, le=300.0)
    heating_rate_min_per_mm: float = 1.2
    cooling_mode: str = "still_air"
    engine: str = "Champion GBDT (Recommended)"
    include_curves: bool = True


class NormalizingWindowRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    t_min: float = 780.0
    t_max: float = 1020.0
    r_min: float = 10.0
    r_max: float = 180.0
    nt: int = Field(default=21, ge=7, le=41)
    nr: int = Field(default=21, ge=7, le=41)
    heating_rate_min_per_mm: float = 1.2
    cooling_mode: str = "still_air"
    engine: str = "Champion GBDT (Recommended)"

"""Pydantic schemas for Simulator, Explainability, Spec Check, and Training Stats endpoints."""

from typing import Optional

from pydantic import BaseModel, Field

from api.schemas.common import MillRoute, RawSchedule


class PredictRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    engine: str = "Champion GBDT (Recommended)"
    also_fit: list[str] = Field(default_factory=list)
    include_shap: bool = False
    shap_target: Optional[str] = None


class ShapRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    target: str
    engine: str = "Champion GBDT (Recommended)"


class SpecCheckRequest(BaseModel):
    mill: MillRoute
    spec: str
    grade: str
    thickness: float
    raw: RawSchedule
    engine: str = "Champion GBDT (Recommended)"
    predictions: Optional[dict] = None


class CharpyDbttRequest(BaseModel):
    predictions: dict
    temperature: float
    direction: str = "TR"


class SetupCardRequest(BaseModel):
    mill: MillRoute
    raw: RawSchedule
    engine: str = "Champion GBDT (Recommended)"


class VariableStatsRequest(BaseModel):
    mill: MillRoute
    key: str
    raw: RawSchedule
    step: Optional[float] = None

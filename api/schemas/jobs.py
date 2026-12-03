"""Pydantic schemas for async job submission and status polling."""

from typing import Any, Literal, Optional

from pydantic import BaseModel


class JobSubmittedResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running"] = "pending"


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running", "succeeded", "failed"]
    result: Optional[Any] = None
    error: Optional[str] = None

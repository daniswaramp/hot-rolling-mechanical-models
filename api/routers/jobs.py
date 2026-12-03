"""Async job status polling endpoint."""

from fastapi import APIRouter

from api.job_runner import get_job_status
from api.schemas.jobs import JobStatusResponse

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobStatusResponse)
def poll_job(job_id: str):
    return get_job_status(job_id)

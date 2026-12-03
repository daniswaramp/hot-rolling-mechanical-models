"""Common Pydantic v2 schema types."""

from typing import Any, Literal

MillRoute = Literal["Plate", "HRC"]
RawSchedule = dict[str, Any]

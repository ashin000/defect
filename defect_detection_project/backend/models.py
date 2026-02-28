"""Pydantic models for API requests and responses."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Bounding box coordinates in xyxy format."""

    x1: float = Field(..., description="Top-left X coordinate")
    y1: float = Field(..., description="Top-left Y coordinate")
    x2: float = Field(..., description="Bottom-right X coordinate")
    y2: float = Field(..., description="Bottom-right Y coordinate")


class DetectionResult(BaseModel):
    """Single detection result."""

    defect_type: str
    confidence: float
    bounding_box: BoundingBox


class PredictResponse(BaseModel):
    """Response payload for prediction endpoint."""

    success: bool = True
    timestamp: datetime
    image_path: str
    detections: List[DetectionResult]
    processing_time_ms: float


class LogEntry(BaseModel):
    """Database log entry model."""

    id: int
    timestamp: datetime
    defect_type: str
    confidence: float
    image_path: str
    batch_id: Optional[str] = None


class StatsResponse(BaseModel):
    """Aggregated defect counts for dashboard charts."""

    success: bool = True
    total_detections: int
    defect_frequency: dict[str, int]


class ErrorResponse(BaseModel):
    """Standard error response schema."""

    success: bool = False
    detail: str

"""Data models for the RAG pipeline."""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class SampledFrame(BaseModel):
    """A frame sampled from CCTV footage."""

    frame_id: str = Field(..., description="Unique identifier for this frame")
    camera_id: str = Field(..., description="Camera identifier")
    timestamp: datetime = Field(..., description="Frame timestamp")
    image_path: str = Field(..., description="Path to image file (local or S3)")
    raw_bytes: Optional[bytes] = Field(
        None, description="JPEG bytes (populated when image_path is not accessible)"
    )

    class Config:
        arbitrary_types_allowed = True


class AnnotatedFrame(SampledFrame):
    """A frame enriched with detection and anomaly analysis."""

    detected_objects: list[str] = Field(
        default_factory=list, description="List of detected object classes"
    )
    object_captions: list[str] = Field(
        default_factory=list, description="Detailed captions for each object"
    )
    anomaly_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Anomaly probability (0=normal, 1=highly anomalous)",
    )
    anomaly_tags: list[str] = Field(
        default_factory=list, description="Tags like 'fight', 'unattended_bag', etc."
    )
    description: str = Field(
        default="", description="Natural language description of frame content"
    )
    embedding_id: Optional[str] = Field(
        None, description="ID in vector database"
    )

    @property
    def is_anomalous(self) -> bool:
        """Return True if anomaly_score exceeds threshold."""
        from config import ANOMALY_THRESHOLD
        return self.anomaly_score >= ANOMALY_THRESHOLD


class UserQuery(BaseModel):
    """A user query about CCTV footage."""

    text: str = Field(..., description="Natural language query")
    camera_ids: Optional[list[str]] = Field(
        None, description="Filter by camera IDs"
    )
    anomaly_only: bool = Field(
        False, description="Only return anomalous frames"
    )
    start_time: Optional[datetime] = Field(None, description="Time range start")
    end_time: Optional[datetime] = Field(None, description="Time range end")


class FilterResult(BaseModel):
    """Result of frame filtering (initial vector search)."""

    matched_frame_ids: list[str] = Field(..., description="Frame IDs from search")
    scores: list[float] = Field(..., description="Relevance scores (0-1)")
    metadata: list[dict] = Field(
        default_factory=list, description="Frame metadata"
    )


class RetrievalResult(BaseModel):
    """Result of frame retrieval (final ranked set)."""

    frames: list[AnnotatedFrame] = Field(..., description="Retrieved frames")
    scores: list[float] = Field(..., description="Relevance scores")


class Candidate(BaseModel):
    """A candidate answer from one perspective."""

    frame: AnnotatedFrame = Field(..., description="Supporting frame")
    reasoning: str = Field(..., description="Why this frame is relevant")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence (0-1)")


class QAResult(BaseModel):
    """Final answer to a user query."""

    question: str = Field(..., description="The original question")
    answer: str = Field(..., description="Natural language answer")
    supporting_frames: list[AnnotatedFrame] = Field(
        default_factory=list, description="Frames used for the answer"
    )
    confidence: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Answer confidence (0-1)"
    )
    details: dict = Field(
        default_factory=dict, description="Additional details/reasoning"
    )

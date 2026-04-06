"""RAG Pipeline - Fresh Implementation.

Complete re-implementation with improved detection and anomaly models.
"""

from models import AnnotatedFrame, SampledFrame, UserQuery, QAResult
from pipelines import IngestPipeline, QueryPipeline
from services import (
    FrameSamplingService,
    ObjectDetectionService,
    AnomalyDetectionService,
    VectorDBService,
    EmbeddingService,
)

__version__ = "2.0.0"
__all__ = [
    "AnnotatedFrame",
    "SampledFrame",
    "UserQuery",
    "QAResult",
    "IngestPipeline",
    "QueryPipeline",
    "FrameSamplingService",
    "ObjectDetectionService",
    "AnomalyDetectionService",
    "VectorDBService",
    "EmbeddingService",
]

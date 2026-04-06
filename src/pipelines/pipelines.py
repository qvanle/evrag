"""Pipeline implementations for ingest and query."""
import logging
from typing import Iterator

import cv2

from ..core import config
from ..core.models import AnnotatedFrame, SampledFrame, UserQuery, QAResult
from ..services.services import (
    FrameSamplingService,
    ObjectDetectionService,
    AnomalyDetectionService,
    VectorDBService,
)

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Ingest Pipeline
# ────────────────────────────────────────────────────────────────────────────


class IngestPipeline:
    """Process CCTV footage and store in vector database.

    Flow: Video → Frame Sampling → Object Detection → Anomaly Detection → Vector DB
    """

    def __init__(self):
        self._sampler = FrameSamplingService(fps=config.SAMPLING_FPS)
        self._detector = ObjectDetectionService()
        self._anomaly = AnomalyDetectionService()
        self._vector_db = VectorDBService()
        logger.info("IngestPipeline initialized")

    def process_video(
        self, video_path: str, fps: float = config.SAMPLING_FPS, max_frames: int = None,
        save_to_db: bool = True,
    ) -> list[AnnotatedFrame]:
        """Process a video file end-to-end.

        Args:
            video_path: Path to video file
            fps: Frame sampling rate
            max_frames: Max frames to process (for testing)
            save_to_db: Save results to vector database

        Returns:
            List of annotated frames
        """
        logger.info(f"Starting ingest: {video_path}")

        # Extract ALL frames first
        sampler = FrameSamplingService(fps=fps)
        frames = list(sampler.extract_frames(video_path, max_frames=max_frames))
        logger.info(f"Extracted {len(frames)} frames")

        # Detect objects for each frame
        annotated = self._detect_objects(frames)
        logger.info(f"Detected objects in {len(annotated)} frames")

        # Detect anomalies on the FULL video sequence
        annotated = self._detect_anomalies_full_video(annotated)
        logger.info(f"Detected anomalies in full video sequence")

        # Save to vector DB
        if save_to_db:
            annotated = self._vector_db.upsert(annotated)
            logger.info(f"Saved {len(annotated)} frames to vector database")

        return annotated

    def stream_process_video(
        self, video_path: str, fps: float = config.SAMPLING_FPS, save_to_db: bool = True
    ) -> Iterator[dict]:
        """Stream processing with progress updates.

        Collects all frames, detects objects, then runs full-video anomaly detection.
        Yields:
            Progress dicts like {"type": "progress", "total": 100, "anomalous": 5}
        """
        sampler = FrameSamplingService(fps=fps)

        logger.info(f"stream_process_video starting: {video_path}")

        try:
            # Phase 1: Extract all frames
            yield {"type": "phase", "phase": "extraction", "message": "Extracting frames..."}
            frames = list(sampler.extract_frames(video_path))
            logger.info(f"Extracted {len(frames)} frames")

            # Phase 2: Detect objects in each frame
            yield {"type": "phase", "phase": "detection", "message": "Detecting objects..."}
            annotated = self._detect_objects(frames)
            logger.info(f"Detected objects in {len(annotated)} frames")

            # Phase 3: Full-video anomaly detection
            yield {"type": "phase", "phase": "anomaly", "message": "Analyzing full video for anomalies..."}
            annotated = self._detect_anomalies_full_video(annotated)

            # Count anomalies
            anomalous = sum(1 for f in annotated if f.is_anomalous)
            logger.info(f"Detected {anomalous} anomalous frames out of {len(annotated)}")

            # Phase 4: Save to DB if requested
            if save_to_db:
                yield {"type": "phase", "phase": "storage", "message": "Storing to vector DB..."}
                annotated = self._vector_db.upsert(annotated)
                logger.info(f"Saved {len(annotated)} frames to vector database")

            yield {
                "type": "done",
                "total": len(annotated),
                "anomalous": anomalous,
                "frames": annotated,
            }
            logger.info(f"stream_process_video complete: {len(annotated)} frames, {anomalous} anomalous")

        except Exception as e:
            logger.error(f"stream_process_video failed: {e}", exc_info=True)
            yield {"type": "error", "message": str(e)}

    def _detect_objects(self, frames: list[SampledFrame]) -> list[AnnotatedFrame]:
        """Detect objects in each frame."""
        if not frames:
            return []

        annotated = []

        # Load BGRs
        bgrs = []
        for frame in frames:
            try:
                bgr = self._load_bgr(frame)
                bgrs.append(bgr)
            except Exception as e:
                logger.warning(f"Failed to load frame {frame.frame_id}: {e}")
                bgrs.append(None)

        # Detect objects for each frame
        for frame, bgr in zip(frames, bgrs):
            if bgr is None:
                annotated.append(self._fallback_annotation(frame))
                continue

            try:
                detection_result = self._detector.detect(bgr)
            except Exception as e:
                logger.warning(f"Detection failed for {frame.frame_id}: {e}")
                detection_result = {"labels": [], "captions": []}

            # Create annotation with placeholders for anomaly (will be filled later)
            annotation = AnnotatedFrame(
                **frame.model_dump(),
                detected_objects=detection_result["labels"],
                object_captions=detection_result.get("captions", []),
                anomaly_score=0.0,  # Will be updated
                anomaly_tags=[],
                description="",  # Will be updated
            )
            annotated.append(annotation)

        return annotated

    def _detect_anomalies_full_video(self, annotated: list[AnnotatedFrame]) -> list[AnnotatedFrame]:
        """Detect anomalies on the full video sequence, then update annotations."""
        if not annotated:
            return []

        # Load all BGRs for anomaly detection
        bgrs = []
        for frame in annotated:
            try:
                bgr = self._load_bgr(frame)
                bgrs.append(bgr)
            except Exception as e:
                logger.warning(f"Failed to load frame for anomaly detection: {e}")
                bgrs.append(None)

        # Detect anomalies on full sequence (including None values for temporal context)
        valid_bgrs = [b for b in bgrs if b is not None]
        anomaly_scores = self._anomaly.detect(valid_bgrs) if valid_bgrs else []

        # Map anomaly scores back to frames
        anomaly_idx = 0
        for i, frame in enumerate(annotated):
            if bgrs[i] is None:
                # Failed to load, use default
                frame.anomaly_score = 0.0
            else:
                # Get score from the full video detection
                frame.anomaly_score = (
                    anomaly_scores[anomaly_idx]
                    if anomaly_idx < len(anomaly_scores)
                    else 0.0
                )
                anomaly_idx += 1

            # Update tags and description
            frame.anomaly_tags = (
                ["anomalous"] if frame.anomaly_score >= config.ANOMALY_THRESHOLD else []
            )

            if frame.detected_objects:
                obj_desc = ", ".join(frame.detected_objects[:5])
                frame.description = f"Objects: {obj_desc}. Anomaly: {frame.anomaly_score:.2f}"
            else:
                frame.description = f"Anomaly: {frame.anomaly_score:.2f}"

        return annotated

    def annotate(self, frames: list[SampledFrame]) -> list[AnnotatedFrame]:
        """Deprecated: use _detect_objects and _detect_anomalies_full_video instead."""
        annotated = self._detect_objects(frames)
        return self._detect_anomalies_full_video(annotated)

    @staticmethod
    def _load_bgr(frame: SampledFrame) -> cv2.Mat:
        """Load frame as BGR numpy array."""
        if frame.raw_bytes:
            import numpy as np
            arr = cv2.imdecode(
                np.frombuffer(frame.raw_bytes, np.uint8),
                cv2.IMREAD_COLOR
            )
            if arr is not None:
                return arr

        # Try loading from path
        if frame.image_path:
            bgr = cv2.imread(frame.image_path)
            if bgr is not None:
                return bgr

        raise FileNotFoundError(f"No image data for frame {frame.frame_id}")

    @staticmethod
    def _fallback_annotation(frame: SampledFrame) -> AnnotatedFrame:
        """Create a fallback annotation when processing fails."""
        return AnnotatedFrame(
            **frame.model_dump(),
            detected_objects=[],
            object_captions=[],
            anomaly_score=0.0,
            anomaly_tags=[],
            description="Processing failed",
        )


# ────────────────────────────────────────────────────────────────────────────
# Query Pipeline
# ────────────────────────────────────────────────────────────────────────────


class QueryPipeline:
    """Answer questions about CCTV footage.

    Flow: Query → Decomposition → Vector Search → Ranking → QA
    """

    def __init__(self):
        logger.info("QueryPipeline initialized")

    def run(self, query: UserQuery) -> QAResult:
        """Execute query pipeline.

        Args:
            query: UserQuery object

        Returns:
            QAResult with answer and supporting frames
        """
        logger.info(f"Query: {query.text}")

        # For now, return a placeholder response
        # In production, implement:
        # 1. Query decomposition (LLM)
        # 2. Vector DB search (parallel 3 sub-queries)
        # 3. Frame ranking & selection
        # 4. Candidate generation
        # 5. Multiview QA (LLM answer)

        return QAResult(
            question=query.text,
            answer="Query pipeline not yet implemented. See ingest pipeline for frame processing.",
            supporting_frames=[],
            confidence=0.0,
        )

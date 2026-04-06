#!/usr/bin/env python3
"""Test script for RAG pipeline."""
import argparse
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

from src.pipelines import IngestPipeline
from src.core.models import UserQuery

# Add parent directory to path so imports work from any location
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_ingest(video_path: str, fps: float = 1.0, max_frames: int = None):
    """Test ingest pipeline with a video file."""

    if not Path(video_path).exists():
        logger.error(f"Video file not found: {video_path}")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info("INGEST PIPELINE TEST")
    logger.info("=" * 70)
    logger.info(f"Video: {video_path}")
    logger.info(f"FPS: {fps}")
    logger.info(f"Max frames: {max_frames}")
    logger.info("=" * 70)

    pipeline = IngestPipeline()

    try:
        # Process video
        logger.info("Processing video...")
        annotated = pipeline.process_video(video_path, fps=fps, max_frames=max_frames)

        # Statistics
        total = len(annotated)
        anomalous = sum(1 for f in annotated if f.is_anomalous)
        avg_score = (
            sum(f.anomaly_score for f in annotated) / total if total > 0 else 0
        )

        logger.info("\n" + "=" * 70)
        logger.info("RESULTS")
        logger.info("=" * 70)
        logger.info(f"Total frames: {total}")
        logger.info(f"Anomalous frames: {anomalous} ({100*anomalous/total:.1f}%)")
        logger.info(f"Average anomaly score: {avg_score:.2f}")

        # Sample results
        logger.info("\n" + "-" * 70)
        logger.info("SAMPLE FRAMES (first 3)")
        logger.info("-" * 70)

        for i, frame in enumerate(annotated[:3]):
            logger.info(f"\nFrame {i+1} ({frame.frame_id[:8]}...)")
            logger.info(f"  Timestamp: {frame.timestamp}")
            logger.info(f"  Objects: {', '.join(frame.detected_objects) if frame.detected_objects else '(none)'}")
            logger.info(f"  Anomaly Score: {frame.anomaly_score:.2f}")
            logger.info(f"  Description: {frame.description}")

        # High-anomaly frames
        high_anomaly = sorted(annotated, key=lambda f: f.anomaly_score, reverse=True)[
            :3
        ]
        if high_anomaly:
            logger.info("\n" + "-" * 70)
            logger.info("TOP 3 ANOMALOUS FRAMES")
            logger.info("-" * 70)
            for i, frame in enumerate(high_anomaly):
                logger.info(f"\n#{i+1} Score: {frame.anomaly_score:.2f}")
                logger.info(f"  Timestamp: {frame.timestamp}")
                logger.info(f"  Objects: {', '.join(frame.detected_objects) if frame.detected_objects else '(none)'}")
                logger.info(f"  Description: {frame.description}")

        logger.info("\n" + "=" * 70)
        logger.info("✓ Test completed successfully")
        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"✗ Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Test RAG pipeline")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process")

    args = parser.parse_args()

    test_ingest(
        video_path=args.video,
        fps=args.fps,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()

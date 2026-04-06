#!/usr/bin/env python3
"""Ingest all CCTV videos from raw_data/ into vector database."""
import logging
from pathlib import Path
from src.pipelines import IngestPipeline
import sys

# Add parent directory to path so imports work from any location
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def ingest_all_videos(raw_data_dir: str = "raw_data", fps: float = 0.5):
    """Recursively ingest all video files from raw_data/ directory.

    Args:
        raw_data_dir: Root directory containing video files
        fps: Sampling rate for frame extraction
    """
    raw_path = Path(raw_data_dir)

    if not raw_path.exists():
        logger.error(f"Directory not found: {raw_data_dir}")
        return

    # Find all .avi files recursively
    video_files = sorted(raw_path.glob("**/*.avi"))

    if not video_files:
        logger.warning(f"No .avi files found in {raw_data_dir}")
        return

    logger.info(f"Found {len(video_files)} video files to process")
    logger.info("=" * 70)

    pipeline = IngestPipeline()
    total_frames = 0
    total_anomalous = 0
    processed_videos = 0
    failed_videos = []

    for idx, video_path in enumerate(video_files, 1):
        try:
            logger.info(f"\n[{idx}/{len(video_files)}] Processing: {video_path.relative_to(raw_path)}")

            # Process video
            annotated = pipeline.process_video(
                str(video_path),
                fps=fps,
                save_to_db=True
            )

            # Count results
            num_frames = len(annotated)
            num_anomalous = sum(1 for f in annotated if f.is_anomalous)

            total_frames += num_frames
            total_anomalous += num_anomalous
            processed_videos += 1

            logger.info(f"  ✓ Processed {num_frames} frames ({num_anomalous} anomalous)")

        except Exception as e:
            logger.error(f"  ✗ Failed: {e}")
            failed_videos.append((str(video_path), str(e)))

    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("INGEST COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Videos processed: {processed_videos}/{len(video_files)}")
    logger.info(f"Total frames ingested: {total_frames}")
    logger.info(f"Total anomalous frames: {total_anomalous}")

    if failed_videos:
        logger.warning(f"\n{len(failed_videos)} videos failed:")
        for video_path, error in failed_videos:
            logger.warning(f"  - {video_path}: {error[:100]}")

    logger.info("\nAll data saved to vector database at: data/vector_db/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest all CCTV videos into vector database")
    parser.add_argument(
        "--raw-data",
        default="raw_data",
        help="Path to raw_data directory (default: raw_data)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.5,
        help="Frame sampling rate (default: 0.5)"
    )

    args = parser.parse_args()

    ingest_all_videos(raw_data_dir=args.raw_data, fps=args.fps)

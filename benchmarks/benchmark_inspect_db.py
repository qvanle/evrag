#!/usr/bin/env python3
"""Inspect vector database to understand available data for benchmarking."""
import json
import logging
from pathlib import Path
from collections import defaultdict
from datetime import datetime

from src.core import config
from src.services import VectorDBService
import sys

# Add parent directory to path so imports work from any location
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatabaseInspector:
    """Analyze ChromaDB contents for benchmark generation."""

    def __init__(self):
        self.db = VectorDBService()
        self.stats = {
            "total_frames": 0,
            "anomalous_frames": 0,
            "normal_frames": 0,
            "cameras": defaultdict(int),
            "objects_distribution": defaultdict(int),
            "anomaly_scores": [],
            "time_range": {"min": None, "max": None},
            "frames_per_camera": defaultdict(list),
            "anomalous_frames_sample": [],
            "normal_frames_sample": [],
        }

    def inspect(self):
        """Run full database inspection."""
        logger.info("=" * 70)
        logger.info("VECTOR DATABASE INSPECTION")
        logger.info("=" * 70)

        if not self.db._collection:
            logger.error("Vector DB not available. Make sure ChromaDB is installed.")
            return None

        try:
            # Get all frames from the collection
            all_data = self.db._collection.get(include=["metadatas", "documents"])

            if not all_data["ids"]:
                logger.warning("Vector DB is empty. Run ingest_all_fast.py first.")
                return None

            self.total_frames = len(all_data["ids"])
            logger.info(f"Found {self.total_frames} frames in database")

            # Process each frame's metadata
            for idx, (frame_id, metadata) in enumerate(zip(all_data["ids"], all_data["metadatas"])):
                self._process_frame_metadata(frame_id, metadata)

                if (idx + 1) % max(1, self.total_frames // 10) == 0:
                    logger.info(f"  Processed {idx + 1}/{self.total_frames}...")

            self._finalize_stats()
            self._print_summary()
            self._save_results()

            return self.stats

        except Exception as e:
            logger.error(f"Inspection failed: {e}", exc_info=True)
            return None

    def _process_frame_metadata(self, frame_id: str, metadata: dict):
        """Process single frame's metadata."""
        try:
            # Count frames
            self.stats["total_frames"] += 1

            # Anomaly status
            is_anomalous = metadata.get("is_anomalous", False)
            anomaly_score = float(metadata.get("anomaly_score", 0.0))

            if is_anomalous:
                self.stats["anomalous_frames"] += 1
            else:
                self.stats["normal_frames"] += 1

            self.stats["anomaly_scores"].append(anomaly_score)

            # Camera
            camera_id = metadata.get("camera_id", "unknown")
            self.stats["cameras"][camera_id] += 1

            # Objects
            objects = metadata.get("detected_objects", [])
            if isinstance(objects, str):
                objects = json.loads(objects) if objects.startswith("[") else []

            for obj in objects:
                self.stats["objects_distribution"][obj] += 1

            # Time range
            timestamp_str = metadata.get("timestamp", None)
            if timestamp_str:
                try:
                    ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                    if self.stats["time_range"]["min"] is None or ts < self.stats["time_range"]["min"]:
                        self.stats["time_range"]["min"] = ts.isoformat()
                    if self.stats["time_range"]["max"] is None or ts > self.stats["time_range"]["max"]:
                        self.stats["time_range"]["max"] = ts.isoformat()
                except Exception:
                    pass

            # Sample frames
            frame_info = {
                "frame_id": frame_id,
                "camera_id": camera_id,
                "timestamp": timestamp_str,
                "detected_objects": objects,
                "anomaly_score": anomaly_score,
                "is_anomalous": is_anomalous,
            }

            if is_anomalous and len(self.stats["anomalous_frames_sample"]) < 10:
                self.stats["anomalous_frames_sample"].append(frame_info)
            elif not is_anomalous and len(self.stats["normal_frames_sample"]) < 10:
                self.stats["normal_frames_sample"].append(frame_info)

            self.stats["frames_per_camera"][camera_id].append({
                "frame_id": frame_id,
                "timestamp": timestamp_str,
                "anomaly_score": anomaly_score,
            })

        except Exception as e:
            logger.warning(f"Failed to process frame {frame_id}: {e}")

    def _finalize_stats(self):
        """Compute final statistics."""
        # Convert defaultdicts to regular dicts
        self.stats["cameras"] = dict(self.stats["cameras"])
        self.stats["objects_distribution"] = dict(self.stats["objects_distribution"])

        # Sort objects by frequency
        self.stats["objects_distribution"] = dict(
            sorted(
                self.stats["objects_distribution"].items(),
                key=lambda x: x[1],
                reverse=True
            )
        )

        # Anomaly statistics
        if self.stats["anomaly_scores"]:
            import statistics
            self.stats["anomaly_stats"] = {
                "mean": statistics.mean(self.stats["anomaly_scores"]),
                "median": statistics.median(self.stats["anomaly_scores"]),
                "stdev": statistics.stdev(self.stats["anomaly_scores"]) if len(self.stats["anomaly_scores"]) > 1 else 0,
                "min": min(self.stats["anomaly_scores"]),
                "max": max(self.stats["anomaly_scores"]),
            }

        # Remove anomaly_scores list (too large for JSON)
        del self.stats["anomaly_scores"]

        # Clean up frames_per_camera (convert to dict)
        self.stats["frames_per_camera"] = {
            k: {
                "count": len(v),
                "sample_frames": v[:5]  # Keep only 5 samples per camera
            }
            for k, v in self.stats["frames_per_camera"].items()
        }

    def _print_summary(self):
        """Print human-readable summary."""
        logger.info("\n" + "=" * 70)
        logger.info("DATABASE SUMMARY")
        logger.info("=" * 70)

        logger.info(f"\nFrame Counts:")
        logger.info(f"  Total frames: {self.stats['total_frames']}")
        logger.info(f"  Anomalous: {self.stats['anomalous_frames']} ({100*self.stats['anomalous_frames']/max(1, self.stats['total_frames']):.1f}%)")
        logger.info(f"  Normal: {self.stats['normal_frames']} ({100*self.stats['normal_frames']/max(1, self.stats['total_frames']):.1f}%)")

        logger.info(f"\nCameras:")
        for camera, count in sorted(self.stats["cameras"].items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {camera}: {count} frames")

        logger.info(f"\nTop 10 Detected Objects:")
        for obj, count in list(self.stats["objects_distribution"].items())[:10]:
            logger.info(f"  {obj}: {count} occurrences")

        if "anomaly_stats" in self.stats:
            logger.info(f"\nAnomaly Score Distribution:")
            logger.info(f"  Mean: {self.stats['anomaly_stats']['mean']:.3f}")
            logger.info(f"  Median: {self.stats['anomaly_stats']['median']:.3f}")
            logger.info(f"  Min: {self.stats['anomaly_stats']['min']:.3f}")
            logger.info(f"  Max: {self.stats['anomaly_stats']['max']:.3f}")

        logger.info(f"\nTime Range:")
        logger.info(f"  Min: {self.stats['time_range']['min']}")
        logger.info(f"  Max: {self.stats['time_range']['max']}")

        logger.info("\n" + "=" * 70)

    def _save_results(self):
        """Save statistics to JSON."""
        output_dir = Path(config.DATA_DIR) / "benchmarks"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "database_stats.json"

        # Convert datetime objects to strings for JSON
        stats_copy = self.stats.copy()

        with open(output_file, "w") as f:
            json.dump(stats_copy, f, indent=2, default=str)

        logger.info(f"\nStatistics saved to: {output_file}")


if __name__ == "__main__":
    inspector = DatabaseInspector()
    inspector.inspect()

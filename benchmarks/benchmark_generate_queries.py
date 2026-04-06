#!/usr/bin/env python3
"""Generate benchmark test cases from database contents."""
import json
import logging
import random
from pathlib import Path
from datetime import datetime, timedelta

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


class TestQueryGenerator:
    """Generate ground-truth test queries from database."""

    def __init__(self):
        self.db = VectorDBService()
        self.test_cases = []
        self.all_frames = []

    def generate(self, num_queries: int = 30):
        """Generate test queries."""
        logger.info("=" * 70)
        logger.info("TEST QUERY GENERATION")
        logger.info("=" * 70)

        if not self.db._collection:
            logger.error("Vector DB not available.")
            return []

        # Load all frames
        logger.info("Loading all frames from database...")
        self._load_all_frames()

        if not self.all_frames:
            logger.error("No frames found in database.")
            return []

        logger.info(f"Loaded {len(self.all_frames)} frames")

        # Generate different types of queries
        num_per_type = num_queries // 4

        logger.info(f"\nGenerating {num_per_type} queries of each type...")
        self.test_cases.extend(self._generate_object_queries(num_per_type))
        self.test_cases.extend(self._generate_anomaly_queries(num_per_type))
        self.test_cases.extend(self._generate_temporal_queries(num_per_type))
        self.test_cases.extend(self._generate_descriptive_queries(num_queries - 3 * num_per_type))

        # Save test cases
        self._save_test_cases()

        return self.test_cases

    def _load_all_frames(self):
        """Load all frames from database."""
        all_data = self.db._collection.get(include=["metadatas"])

        for frame_id, metadata in zip(all_data["ids"], all_data["metadatas"]):
            objects = metadata.get("detected_objects", [])
            if isinstance(objects, str):
                try:
                    objects = json.loads(objects)
                except:
                    objects = []

            self.all_frames.append({
                "frame_id": frame_id,
                "camera_id": metadata.get("camera_id", "unknown"),
                "timestamp": metadata.get("timestamp", ""),
                "detected_objects": objects,
                "anomaly_score": float(metadata.get("anomaly_score", 0.0)),
                "is_anomalous": metadata.get("is_anomalous", False),
                "description": metadata.get("description", ""),
            })

    def _generate_object_queries(self, count: int):
        """Generate queries about detected objects."""
        queries = []

        # Get all unique objects
        all_objects = set()
        for frame in self.all_frames:
            all_objects.update(frame["detected_objects"])

        all_objects = list(all_objects)

        for i in range(count):
            if not all_objects:
                break

            obj = random.choice(all_objects)
            camera = random.choice(list({f["camera_id"] for f in self.all_frames}))

            # Find frames with this object in this camera
            matching_frames = [
                f for f in self.all_frames
                if obj in f["detected_objects"] and f["camera_id"] == camera
            ]

            if not matching_frames:
                continue

            question = f"What {obj}s are detected in camera {camera}?"
            query_case = {
                "id": f"q_object_{i+1:03d}",
                "question": question,
                "category": "object_detection",
                "difficulty": "easy",
                "query_params": {
                    "text": question,
                    "camera_ids": [camera],
                    "anomaly_only": False,
                },
                "ground_truth": {
                    "supporting_frame_ids": [f["frame_id"] for f in matching_frames[:5]],
                    "expected_answer_keywords": [obj, camera],
                    "frame_count_range": [len(matching_frames), len(matching_frames)],
                }
            }
            queries.append(query_case)

        return queries[:count]

    def _generate_anomaly_queries(self, count: int):
        """Generate queries about anomalies."""
        queries = []

        anomalous = [f for f in self.all_frames if f["is_anomalous"]]

        if not anomalous:
            logger.warning("No anomalous frames in database")
            return queries

        for i in range(count):
            # Find frames with high anomaly scores
            high_anomaly = [f for f in anomalous if f["anomaly_score"] > 0.7]

            if not high_anomaly:
                high_anomaly = anomalous

            sample = random.sample(high_anomaly, min(3, len(high_anomaly)))
            camera = sample[0]["camera_id"]

            question = f"Show me anomalous events in camera {camera}"
            query_case = {
                "id": f"q_anomaly_{i+1:03d}",
                "question": question,
                "category": "anomaly_detection",
                "difficulty": "medium",
                "query_params": {
                    "text": question,
                    "camera_ids": [camera],
                    "anomaly_only": True,
                },
                "ground_truth": {
                    "supporting_frame_ids": [f["frame_id"] for f in sample],
                    "expected_answer_keywords": ["anomalous", "unusual", camera],
                    "min_anomaly_score": 0.5,
                    "frame_count_range": [1, len([f for f in anomalous if f["camera_id"] == camera])],
                }
            }
            queries.append(query_case)

        return queries[:count]

    def _generate_temporal_queries(self, count: int):
        """Generate queries about time ranges."""
        queries = []

        # Get time range
        timestamps = [f["timestamp"] for f in self.all_frames if f["timestamp"]]
        if not timestamps:
            return queries

        timestamps.sort()
        min_time = datetime.fromisoformat(timestamps[0].replace("Z", "+00:00"))
        max_time = datetime.fromisoformat(timestamps[-1].replace("Z", "+00:00"))

        for i in range(count):
            # Pick a random time window
            duration = (max_time - min_time) / (count + 1)
            start = min_time + duration * (i + 1) - timedelta(seconds=duration.total_seconds() / 2)
            end = start + timedelta(seconds=60)  # 1-minute window

            # Find frames in this window
            matching = [
                f for f in self.all_frames
                if start.isoformat() <= f["timestamp"] <= end.isoformat()
            ]

            if not matching:
                continue

            question = f"What happened between {start.strftime('%H:%M:%S')} and {end.strftime('%H:%M:%S')}?"
            query_case = {
                "id": f"q_temporal_{i+1:03d}",
                "question": question,
                "category": "temporal_reasoning",
                "difficulty": "medium",
                "query_params": {
                    "text": question,
                },
                "ground_truth": {
                    "supporting_frame_ids": [f["frame_id"] for f in matching[:5]],
                    "expected_answer_keywords": ["time", "event", start.strftime("%H:%M")],
                    "time_window": {
                        "start": start.isoformat(),
                        "end": end.isoformat()
                    },
                    "frame_count_range": [len(matching), len(matching)],
                }
            }
            queries.append(query_case)

        return queries[:count]

    def _generate_descriptive_queries(self, count: int):
        """Generate open-ended descriptive queries."""
        queries = []

        cameras = list({f["camera_id"] for f in self.all_frames})

        for i in range(count):
            camera = random.choice(cameras)

            # Find diverse frames from this camera
            camera_frames = [f for f in self.all_frames if f["camera_id"] == camera]

            if not camera_frames:
                continue

            sample = random.sample(camera_frames, min(5, len(camera_frames)))

            question = f"Describe the scene from camera {camera}"
            query_case = {
                "id": f"q_describe_{i+1:03d}",
                "question": question,
                "category": "scene_understanding",
                "difficulty": "hard",
                "query_params": {
                    "text": question,
                    "camera_ids": [camera],
                },
                "ground_truth": {
                    "supporting_frame_ids": [f["frame_id"] for f in sample],
                    "expected_answer_keywords": ["scene", "camera", "objects"],
                    "frame_count_range": [1, len(sample)],
                }
            }
            queries.append(query_case)

        return queries[:count]

    def _save_test_cases(self):
        """Save test cases to JSON."""
        output_dir = Path(config.DATA_DIR) / "benchmarks"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "test_queries.json"

        with open(output_file, "w") as f:
            json.dump(self.test_cases, f, indent=2, default=str)

        logger.info(f"\nGenerated {len(self.test_cases)} test queries")
        logger.info(f"Saved to: {output_file}")

        # Print summary
        logger.info("\nTest Case Summary:")
        for category in set(q["category"] for q in self.test_cases):
            count = sum(1 for q in self.test_cases if q["category"] == category)
            logger.info(f"  {category}: {count}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate benchmark test queries")
    parser.add_argument("--num-queries", type=int, default=30, help="Number of test queries to generate")
    args = parser.parse_args()

    generator = TestQueryGenerator()
    generator.generate(num_queries=args.num_queries)

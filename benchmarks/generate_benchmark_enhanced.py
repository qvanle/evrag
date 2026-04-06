#!/usr/bin/env python3
"""Enhanced benchmark dataset generation with camera-specific characteristics."""
import json
import logging
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import statistics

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


class CameraProfile:
    """Analyze and store characteristics of a camera location."""

    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self.dominant_objects = []
        self.object_freq = {}
        self.anomaly_rate = 0.0
        self.location_type = "unknown"
        self.keywords = []
        self.question_templates = []

    def analyze(self, frames):
        """Analyze frames to determine camera profile."""
        if not frames:
            return

        # Count objects
        object_counts = defaultdict(int)
        for f in frames:
            for obj in f["objects"]:
                object_counts[obj] += 1

        self.object_freq = dict(sorted(object_counts.items(), key=lambda x: x[1], reverse=True))
        self.dominant_objects = list(self.object_freq.keys())[:5]

        # Calculate anomaly rate
        anomalous = sum(1 for f in frames if f["is_anomalous"])
        self.anomaly_rate = anomalous / len(frames) if frames else 0.0

        # Infer location type from dominant objects
        self._infer_location_type()
        self._set_keywords_and_templates()

    def _infer_location_type(self):
        """Infer location type from dominant objects."""
        objs = set(self.dominant_objects)

        if any(x in objs for x in ["doctor", "nurse", "patient", "medical_equipment"]):
            self.location_type = "hospital"
        elif any(x in objs for x in ["student", "teacher", "classroom", "playground", "desk"]):
            self.location_type = "school"
        elif any(x in objs for x in ["passenger", "bus_interior", "driver", "seat"]):
            self.location_type = "bus"
        elif any(x in objs for x in ["car", "vehicle", "entrance", "parking"]):
            self.location_type = "parking"
        elif any(x in objs for x in ["person", "person_standing", "person_walking"]):
            self.location_type = "public_space"
        else:
            self.location_type = "unknown"

    def _set_keywords_and_templates(self):
        """Set location-specific keywords and question templates."""

        templates_by_type = {
            "hospital": {
                "keywords": ["medical", "staff", "patient", "equipment", "movement"],
                "templates": [
                    "What medical activities are happening at {camera}?",
                    "How many people are present at {camera}?",
                    "What is the traffic pattern of medical staff at {camera}?",
                    "What equipment or procedures are visible at {camera}?",
                    "Are there any unusual gatherings or behaviors at {camera}?",
                ]
            },
            "school": {
                "keywords": ["students", "classroom", "activity", "gathering", "learning"],
                "templates": [
                    "What are the students doing at {camera}?",
                    "How crowded is {camera} during this period?",
                    "What classroom activities are happening at {camera}?",
                    "Are there any unusual activities at {camera}?",
                    "How many people are in the scene at {camera}?",
                ]
            },
            "bus": {
                "keywords": ["passengers", "movement", "vehicle", "boarding", "capacity"],
                "templates": [
                    "What is the passenger activity at {camera}?",
                    "How full is the bus at {camera}?",
                    "What boarding/alighting activities occur at {camera}?",
                    "Are there any unusual behaviors on {camera}?",
                    "What is the occupancy level at {camera}?",
                ]
            },
            "parking": {
                "keywords": ["vehicles", "movement", "parking", "entrance", "traffic"],
                "templates": [
                    "What vehicles are present at {camera}?",
                    "How much traffic is happening at {camera}?",
                    "Are there any unusual vehicle activities at {camera}?",
                    "What is the parking situation at {camera}?",
                    "What movement patterns do you see at {camera}?",
                ]
            },
            "public_space": {
                "keywords": ["people", "movement", "interaction", "gathering", "pattern"],
                "templates": [
                    "How many people are present at {camera}?",
                    "What are the movement patterns at {camera}?",
                    "Are there any unusual gatherings at {camera}?",
                    "What kind of activity is happening at {camera}?",
                    "Describe the scene and people at {camera}?",
                ]
            },
            "unknown": {
                "keywords": ["scene", "objects", "activity", "movement"],
                "templates": [
                    "What is happening at {camera}?",
                    "What objects are visible at {camera}?",
                    "Describe the scene at {camera}?",
                ]
            }
        }

        config = templates_by_type.get(self.location_type, templates_by_type["unknown"])
        self.keywords = config["keywords"]
        self.question_templates = config["templates"]


class EnhancedBenchmarkGenerator:
    """Generate characteristic-aware benchmark test cases."""

    def __init__(self):
        self.db = VectorDBService()
        self.all_frames = []
        self.frames_by_camera = defaultdict(list)
        self.camera_profiles = {}
        self.test_cases = []

    def generate(self):
        """Generate enhanced benchmark dataset."""
        logger.info("=" * 70)
        logger.info("ENHANCED BENCHMARK GENERATION")
        logger.info("=" * 70)

        if not self.db._collection:
            logger.error("Vector DB not available")
            return

        # Phase 1: Load frames
        logger.info("\n[Phase 1] Loading frames from ChromaDB...")
        self._load_frames()

        if not self.all_frames:
            logger.error("No frames found in database")
            return

        logger.info(f"Loaded {len(self.all_frames)} frames across {len(self.frames_by_camera)} cameras")

        # Phase 2: Analyze camera profiles
        logger.info("\n[Phase 2] Analyzing camera characteristics...")
        self._analyze_camera_profiles()
        self._print_camera_profiles()

        # Phase 3: Generate queries with characteristics
        logger.info("\n[Phase 3] Generating characteristic-aware queries...")
        self._generate_characteristic_queries()

        logger.info(f"Generated {len(self.test_cases)} test cases")

        # Phase 4: Save results
        logger.info("\n[Phase 4] Saving enhanced benchmark dataset...")
        self._save_results()

        logger.info("\n" + "=" * 70)
        logger.info("ENHANCED BENCHMARK GENERATION COMPLETE")
        logger.info("=" * 70)

    def _load_frames(self):
        """Load all frames from ChromaDB."""
        all_data = self.db._collection.get(include=["metadatas", "documents"])

        for emb_id, metadata, document in zip(all_data["ids"], all_data["metadatas"], all_data["documents"]):
            try:
                # Parse objects
                objects_str = metadata.get("objects", "[]")
                if isinstance(objects_str, str):
                    try:
                        objects = json.loads(objects_str)
                    except:
                        objects = []
                else:
                    objects = objects_str if isinstance(objects_str, list) else []

                # Parse timestamp
                timestamp_str = metadata.get("timestamp", "")
                try:
                    timestamp = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                except:
                    timestamp = None

                # Parse anomaly
                is_anomalous = float(metadata.get("is_anomalous", 0.0)) >= 0.5
                anomaly_score = float(metadata.get("anomaly_score", 0.0))

                frame = {
                    "embedding_id": emb_id,
                    "camera_id": metadata.get("camera_id", "unknown"),
                    "timestamp": timestamp,
                    "timestamp_str": timestamp_str,
                    "objects": objects,
                    "is_anomalous": is_anomalous,
                    "anomaly_score": anomaly_score,
                    "document": document,
                }

                self.all_frames.append(frame)
                self.frames_by_camera[frame["camera_id"]].append(frame)

            except Exception as e:
                logger.warning(f"Failed to parse frame {emb_id}: {e}")

        # Sort frames by timestamp
        for camera_id in self.frames_by_camera:
            self.frames_by_camera[camera_id].sort(key=lambda f: f["timestamp"] or datetime.min)

    def _analyze_camera_profiles(self):
        """Analyze characteristics of each camera."""
        for camera_id, frames in self.frames_by_camera.items():
            profile = CameraProfile(camera_id)
            profile.analyze(frames)
            self.camera_profiles[camera_id] = profile

    def _print_camera_profiles(self):
        """Print analyzed camera profiles."""
        logger.info("\nCamera Profiles:")
        for camera_id in sorted(self.camera_profiles.keys()):
            profile = self.camera_profiles[camera_id]
            logger.info(f"\n  {camera_id}:")
            logger.info(f"    Type: {profile.location_type}")
            logger.info(f"    Dominant objects: {profile.dominant_objects}")
            logger.info(f"    Anomaly rate: {profile.anomaly_rate:.2%}")
            logger.info(f"    Keywords: {profile.keywords}")

    def _generate_characteristic_queries(self):
        """Generate queries using camera-specific characteristics."""
        case_id = 0

        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            profile = self.camera_profiles[camera_id]

            if not frames or not profile.question_templates:
                continue

            # Divide frames into time windows
            time_divisions = 5
            frames_per_division = len(frames) // time_divisions

            for div in range(time_divisions):
                start_idx = div * frames_per_division
                end_idx = start_idx + frames_per_division if div < time_divisions - 1 else len(frames)

                if end_idx - start_idx < 3:
                    continue

                division_frames = frames[start_idx:end_idx]

                # Sample frames
                step = max(1, len(division_frames) // 3)
                sample_frames = division_frames[::step][:3]

                # Count objects in this window
                object_counts = defaultdict(int)
                for f in division_frames:
                    for obj in f["objects"]:
                        object_counts[obj] += 1

                top_objects = sorted(object_counts.items(), key=lambda x: x[1], reverse=True)[:2]
                top_objects_str = ", ".join([obj for obj, _ in top_objects]) if top_objects else "no objects"

                n_anomalous = sum(1 for f in division_frames if f["is_anomalous"])

                # Generate multiple question variations using templates
                for template_idx, template in enumerate(profile.question_templates[:3]):
                    question = template.format(camera=camera_id)

                    answer = (
                        f"At {camera_id} around {division_frames[0]['timestamp_str'][:16]}: "
                        f"{top_objects_str}. {n_anomalous}/{len(division_frames)} frames show anomalies."
                    )

                    case = {
                        "id": f"q_{camera_id}_{div:02d}_{template_idx:02d}",
                        "category": f"{profile.location_type}_scene",
                        "difficulty": "medium",
                        "question": question,
                        "ground_truth_answer": answer,
                        "ground_truth_frame_ids": [f["embedding_id"] for f in sample_frames],
                        "query_params": {
                            "text": question,
                            "camera_ids": [camera_id],
                            "anomaly_only": False,
                        },
                        "ground_truth": {
                            "supporting_frame_ids": [f["embedding_id"] for f in sample_frames],
                            "expected_answer_keywords": profile.keywords + [camera_id],
                            "frame_count_range": [len(sample_frames), len(sample_frames)]
                        }
                    }

                    self.test_cases.append(case)
                    case_id += 1

    def _save_results(self):
        """Save benchmark dataset."""
        output_dir = Path("data/benchmarks")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save test queries
        queries_file = output_dir / "test_queries_enhanced.json"
        with open(queries_file, "w") as f:
            json.dump(self.test_cases, f, indent=2, default=str)

        logger.info(f"Saved {len(self.test_cases)} queries to {queries_file}")

        # Save camera profiles
        profiles_file = output_dir / "camera_profiles.json"
        profiles_data = {
            camera_id: {
                "location_type": profile.location_type,
                "dominant_objects": profile.dominant_objects,
                "anomaly_rate": profile.anomaly_rate,
                "keywords": profile.keywords,
            }
            for camera_id, profile in self.camera_profiles.items()
        }
        with open(profiles_file, "w") as f:
            json.dump(profiles_data, f, indent=2)

        logger.info(f"Saved camera profiles to {profiles_file}")


if __name__ == "__main__":
    generator = EnhancedBenchmarkGenerator()
    generator.generate()

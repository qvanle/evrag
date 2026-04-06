#!/usr/bin/env python3
"""Generate benchmark dataset using BLIP frame captions."""
import json
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import from new src structure
from src.services.blip_captioning import BLIPCaptioningService
from src.services import VectorDBService
from src.core import config
from PIL import Image
import io
import base64

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BLIPFrameCaptioner:
    """Generate captions for all frames in the database."""

    def __init__(self):
        self.db = VectorDBService()
        self.blip = BLIPCaptioningService()
        self.all_frames = []
        self.frames_by_camera = defaultdict(list)
        self.frame_captions = {}
        self.camera_profiles = {}

    def generate_captions(self):
        """Generate captions for all frames in database."""
        logger.info("=" * 70)
        logger.info("BLIP FRAME CAPTIONING")
        logger.info("=" * 70)

        # Load frames
        logger.info("\n[Phase 1] Loading frames from ChromaDB...")
        self._load_frames()

        if not self.all_frames:
            logger.error("No frames found in database")
            return

        logger.info(f"Loaded {len(self.all_frames)} frames")

        # Generate captions
        logger.info("\n[Phase 2] Generating BLIP captions for all frames...")
        self._generate_all_captions()

        # Analyze captions
        logger.info("\n[Phase 3] Analyzing captions to build camera profiles...")
        self._analyze_camera_profiles()
        self._print_camera_profiles()

        # Save results
        logger.info("\n[Phase 4] Saving caption data...")
        self._save_captions()

        logger.info("\n" + "=" * 70)
        logger.info("CAPTIONING COMPLETE")
        logger.info("=" * 70)

    def _load_frames(self):
        """Load all frames from ChromaDB."""
        all_data = self.db._collection.get(include=["metadatas", "documents"])

        for emb_id, metadata, document in zip(all_data["ids"], all_data["metadatas"], all_data["documents"]):
            try:
                # Parse timestamp
                timestamp_str = metadata.get("timestamp", "")
                try:
                    timestamp = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                except:
                    timestamp = None

                frame = {
                    "embedding_id": emb_id,
                    "camera_id": metadata.get("camera_id", "unknown"),
                    "timestamp": timestamp,
                    "timestamp_str": timestamp_str,
                    "document": document,
                    "metadata": metadata,
                }

                self.all_frames.append(frame)
                self.frames_by_camera[frame["camera_id"]].append(frame)

            except Exception as e:
                logger.warning(f"Failed to parse frame {emb_id}: {e}")

        # Sort by timestamp
        for camera_id in self.frames_by_camera:
            self.frames_by_camera[camera_id].sort(key=lambda f: f["timestamp"] or datetime.min)

    def _generate_all_captions(self):
        """Generate captions for all frames."""
        total = len(self.all_frames)

        for idx, frame in enumerate(self.all_frames, 1):
            try:
                # Try to extract image from document (if stored as base64)
                caption = self._caption_frame(frame)

                if caption:
                    self.frame_captions[frame["embedding_id"]] = caption
                    if idx % 100 == 0:
                        logger.info(f"  [{idx}/{total}] Captioned frames")

            except Exception as e:
                logger.warning(f"Failed to caption frame {frame['embedding_id']}: {e}")

        logger.info(f"✓ Generated {len(self.frame_captions)} captions")

    def _caption_frame(self, frame: dict) -> str:
        """Generate caption for a single frame.

        Args:
            frame: Frame metadata and document

        Returns:
            Caption string
        """
        # Try to decode image from document if it's base64
        try:
            doc = frame["document"]
            if doc and doc.startswith("data:image"):
                # Parse data URI
                header, data = doc.split(",", 1)
                image_bytes = base64.b64decode(data)
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                caption = self.blip.caption_image(image)
                return caption
        except Exception as e:
            logger.debug(f"Could not decode image from document: {e}")

        return ""

    def _analyze_camera_profiles(self):
        """Analyze captions to build camera-specific profiles."""
        for camera_id, frames in self.frames_by_camera.items():
            profile = {
                "camera_id": camera_id,
                "frame_count": len(frames),
                "captions": [],
                "keywords": defaultdict(int),
                "has_people": 0,
                "anomaly_indicators": 0,
            }

            for frame in frames:
                caption = self.frame_captions.get(frame["embedding_id"], "")
                if caption:
                    profile["captions"].append(caption)

                    # Extract characteristics
                    chars = self.blip.extract_characteristics(caption)
                    if chars["has_people"]:
                        profile["has_people"] += 1
                    if chars["has_anomaly_indicators"]:
                        profile["anomaly_indicators"] += 1

                    for kw in chars["keywords"]:
                        profile["keywords"][kw] += 1

            # Sort keywords by frequency
            profile["top_keywords"] = sorted(
                profile["keywords"].items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]

            profile["people_ratio"] = profile["has_people"] / len(frames) if frames else 0
            profile["anomaly_ratio"] = profile["anomaly_indicators"] / len(frames) if frames else 0

            # Infer location type from keywords
            profile["location_type"] = self._infer_location_type(profile["top_keywords"])

            self.camera_profiles[camera_id] = profile

    def _infer_location_type(self, keywords: list) -> str:
        """Infer location type from keywords."""
        keyword_names = [kw for kw, _ in keywords]
        keyword_str = " ".join(keyword_names).lower()

        type_indicators = {
            "hospital": ["patient", "bed", "medical", "doctor", "hospital"],
            "school": ["student", "classroom", "school", "desk", "whiteboard"],
            "bus": ["bus", "passenger", "seat", "driver", "interior"],
            "parking": ["car", "vehicle", "parking", "lot", "entrance"],
            "public_space": ["people", "person", "crowd", "gathering"],
        }

        for loc_type, indicators in type_indicators.items():
            if any(ind in keyword_str for ind in indicators):
                return loc_type

        return "unknown"

    def _print_camera_profiles(self):
        """Print camera profiles."""
        logger.info("\nCamera Profiles from BLIP Captions:")
        for camera_id in sorted(self.camera_profiles.keys()):
            profile = self.camera_profiles[camera_id]
            logger.info(f"\n  {camera_id}:")
            logger.info(f"    Type: {profile['location_type']}")
            logger.info(f"    Frames: {profile['frame_count']}")
            logger.info(f"    Captioned: {len(profile['captions'])}")
            logger.info(f"    People ratio: {profile['people_ratio']:.1%}")
            logger.info(f"    Anomaly indicators: {profile['anomaly_ratio']:.1%}")
            logger.info(f"    Top keywords: {', '.join([kw for kw, _ in profile['top_keywords'][:5]])}")

    def _save_captions(self):
        """Save caption data."""
        output_dir = Path("data/benchmarks")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save frame captions
        captions_file = output_dir / "frame_captions.json"
        with open(captions_file, "w") as f:
            json.dump(self.frame_captions, f, indent=2)
        logger.info(f"Saved frame captions to {captions_file}")

        # Save camera profiles
        profiles_file = output_dir / "camera_profiles_blip.json"
        profiles_data = {}
        for camera_id, profile in self.camera_profiles.items():
            profiles_data[camera_id] = {
                "location_type": profile["location_type"],
                "frame_count": profile["frame_count"],
                "captioned_frames": len(profile["captions"]),
                "people_ratio": profile["people_ratio"],
                "anomaly_ratio": profile["anomaly_ratio"],
                "top_keywords": profile["top_keywords"],
                "sample_captions": profile["captions"][:5],
            }

        with open(profiles_file, "w") as f:
            json.dump(profiles_data, f, indent=2)
        logger.info(f"Saved camera profiles to {profiles_file}")


class BLIPBenchmarkGenerator:
    """Generate benchmark queries using BLIP captions."""

    def __init__(self, frame_captions_file: str = "data/benchmarks/frame_captions.json"):
        self.frame_captions_file = Path(frame_captions_file)
        self.db = VectorDBService()
        self.frame_captions = {}
        self.all_frames = []
        self.frames_by_camera = defaultdict(list)
        self.test_cases = []

    def generate(self):
        """Generate benchmark queries using BLIP captions."""
        logger.info("=" * 70)
        logger.info("BLIP-BASED BENCHMARK GENERATION")
        logger.info("=" * 70)

        # Load captions
        logger.info("\n[Phase 1] Loading frame captions...")
        if not self._load_captions():
            logger.error("No captions found")
            return

        # Load frames
        logger.info("\n[Phase 2] Loading frames from ChromaDB...")
        self._load_frames()

        if not self.all_frames:
            logger.error("No frames found")
            return

        logger.info(f"Loaded {len(self.all_frames)} frames")

        # Generate queries
        logger.info("\n[Phase 3] Generating BLIP-based queries...")
        self._generate_caption_based_queries()

        logger.info(f"Generated {len(self.test_cases)} test cases")

        # Save
        logger.info("\n[Phase 4] Saving benchmark dataset...")
        self._save_results()

        logger.info("\n" + "=" * 70)
        logger.info("BENCHMARK GENERATION COMPLETE")
        logger.info("=" * 70)

    def _load_captions(self) -> bool:
        """Load frame captions."""
        if not self.frame_captions_file.exists():
            logger.warning(f"Captions file not found: {self.frame_captions_file}")
            return False

        with open(self.frame_captions_file) as f:
            self.frame_captions = json.load(f)

        logger.info(f"Loaded {len(self.frame_captions)} captions")
        return len(self.frame_captions) > 0

    def _load_frames(self):
        """Load all frames from ChromaDB."""
        all_data = self.db._collection.get(include=["metadatas", "documents"])

        for emb_id, metadata, document in zip(all_data["ids"], all_data["metadatas"], all_data["documents"]):
            try:
                timestamp_str = metadata.get("timestamp", "")
                try:
                    timestamp = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                except:
                    timestamp = None

                frame = {
                    "embedding_id": emb_id,
                    "camera_id": metadata.get("camera_id", "unknown"),
                    "timestamp": timestamp,
                    "timestamp_str": timestamp_str,
                }

                self.all_frames.append(frame)
                self.frames_by_camera[frame["camera_id"]].append(frame)

            except Exception as e:
                logger.warning(f"Failed to parse frame {emb_id}: {e}")

        for camera_id in self.frames_by_camera:
            self.frames_by_camera[camera_id].sort(key=lambda f: f["timestamp"] or datetime.min)

    def _generate_caption_based_queries(self):
        """Generate queries using caption insights."""
        case_id = 0

        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            if not frames:
                continue

            # Sample frames with captions
            captioned_frames = [f for f in frames if f["embedding_id"] in self.frame_captions]
            if not captioned_frames:
                continue

            # Generate queries from different time windows
            time_divisions = 3
            frames_per_div = len(captioned_frames) // time_divisions

            for div in range(time_divisions):
                start_idx = div * frames_per_div
                end_idx = start_idx + frames_per_div if div < time_divisions - 1 else len(captioned_frames)

                if end_idx - start_idx < 2:
                    continue

                div_frames = captioned_frames[start_idx:end_idx]
                sample_frames = div_frames[::max(1, len(div_frames) // 2)][:2]

                # Extract unique captions and keywords
                captions = [self.frame_captions[f["embedding_id"]] for f in div_frames if f["embedding_id"] in self.frame_captions]
                if not captions:
                    continue

                merged_caption = ". ".join(captions[:3])

                # Generate question from caption
                question = f"What's happening at {camera_id}? Describe based on: {merged_caption[:60]}..."

                answer = f"At {camera_id} around {div_frames[0]['timestamp_str'][:16]}: {merged_caption}"

                case = {
                    "id": f"q_blip_{camera_id}_{div:02d}",
                    "category": "blip_caption",
                    "difficulty": "medium",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [f["embedding_id"] for f in sample_frames],
                    "captions": captions[:5],
                    "query_params": {
                        "text": question,
                        "camera_ids": [camera_id],
                    },
                    "ground_truth": {
                        "supporting_frame_ids": [f["embedding_id"] for f in sample_frames],
                        "expected_answer_keywords": self._extract_caption_keywords(merged_caption),
                    }
                }

                self.test_cases.append(case)
                case_id += 1

    def _extract_caption_keywords(self, caption: str, top_n: int = 5) -> list:
        """Extract keywords from caption."""
        stop_words = {
            "a", "an", "the", "is", "are", "in", "on", "at", "to", "of", "and", "or",
            "with", "by", "for", "as", "from", "that", "this", "it", "be"
        }

        words = caption.lower().split()
        keywords = [w for w in words if len(w) > 3 and w not in stop_words]
        return list(dict.fromkeys(keywords))[:top_n]

    def _save_results(self):
        """Save benchmark results."""
        output_dir = Path("data/benchmarks")
        output_dir.mkdir(parents=True, exist_ok=True)

        queries_file = output_dir / "test_queries_blip.json"
        with open(queries_file, "w") as f:
            json.dump(self.test_cases, f, indent=2, default=str)

        logger.info(f"Saved {len(self.test_cases)} queries to {queries_file}")


if __name__ == "__main__":
    # Step 1: Generate captions for all frames
    captioner = BLIPFrameCaptioner()
    captioner.generate_captions()

    # Step 2: Generate benchmark queries using captions
    benchmark_gen = BLIPBenchmarkGenerator()
    benchmark_gen.generate()

#!/usr/bin/env python3
"""Generate benchmark dataset with ground truth <question, answer, frames> triples."""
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


class BenchmarkGenerator:
    """Generate benchmark test cases from ChromaDB."""

    def __init__(self):
        self.db = VectorDBService()
        self.all_frames = []
        self.frames_by_camera = defaultdict(list)
        self.test_cases = []

    def generate(self):
        """Generate full benchmark dataset."""
        logger.info("=" * 70)
        logger.info("BENCHMARK GENERATION FROM VECTOR DATABASE")
        logger.info("=" * 70)

        if not self.db._collection:
            logger.error("Vector DB not available")
            return

        # Load all frames
        logger.info("\n[Phase 1] Loading frames from ChromaDB...")
        self._load_frames()

        if not self.all_frames:
            logger.error("No frames found in database")
            return

        logger.info(f"Loaded {len(self.all_frames)} frames across {len(self.frames_by_camera)} cameras")

        # Generate test cases
        logger.info("\n[Phase 2] Generating ground truth test cases...")
        self._generate_type_a_general_scene()      # ~30 easy
        self._generate_type_b_anomaly_events()     # ~30 medium
        self._generate_type_c_time_windows()       # ~60 medium
        self._generate_type_d_camera_evidence()    # ~90 hard
        self._generate_type_e_cross_camera()       # ~30 hard
        self._generate_type_f_object_timeline()    # ~45 medium
        self._generate_type_g_absence()            # ~15 hard

        logger.info(f"Generated {len(self.test_cases)} test cases (target: 300+)")

        # Baseline evaluation
        logger.info("\n[Phase 3] Running baseline vector search evaluation...")
        self._evaluate_baseline()

        # Aggregate metrics
        logger.info("\n[Phase 4] Computing aggregate metrics...")
        aggregate = self._compute_aggregates()

        # Save results
        logger.info("\n[Phase 5] Saving benchmark dataset...")
        self._save_results(aggregate)

        logger.info("\n" + "=" * 70)
        logger.info("BENCHMARK GENERATION COMPLETE")
        logger.info("=" * 70)

    def _load_frames(self):
        """Load all frames from ChromaDB."""
        all_data = self.db._collection.get(include=["metadatas", "documents"])

        for emb_id, metadata, document in zip(all_data["ids"], all_data["metadatas"], all_data["documents"]):
            try:
                # Parse objects from JSON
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

        # Sort frames by timestamp within each camera
        for camera_id in self.frames_by_camera:
            self.frames_by_camera[camera_id].sort(key=lambda f: f["timestamp"] or datetime.min)

    def _generate_type_a_general_scene(self):
        """Type A: General scene summary for each camera (multiple per camera)."""
        logger.info("  Type A: General scene summary (~30 cases)")

        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            if not frames:
                continue

            # Generate 10 variations per camera using different time windows
            time_divisions = 10
            frames_per_division = len(frames) // time_divisions

            for div in range(time_divisions):
                start_idx = div * frames_per_division
                end_idx = start_idx + frames_per_division if div < time_divisions - 1 else len(frames)

                if end_idx - start_idx < 5:
                    continue

                division_frames = frames[start_idx:end_idx]

                # Sample frames from this division
                step = max(1, len(division_frames) // 5)
                sample_frames = division_frames[::step][:5]

                object_counts = defaultdict(int)
                for f in division_frames:
                    for obj in f["objects"]:
                        object_counts[obj] += 1

                top_objects = sorted(object_counts.items(), key=lambda x: x[1], reverse=True)[:3]
                top_objects_str = ", ".join([obj for obj, _ in top_objects]) if top_objects else "no objects"

                n_anomalous = sum(1 for f in division_frames if f["is_anomalous"])
                date_range = f"{division_frames[0]['timestamp_str'][:19]} to {division_frames[-1]['timestamp_str'][:19]}"

                question = f"What is happening at camera {camera_id} during {division_frames[0]['timestamp_str'][:10]}?"
                answer = (
                    f"Camera {camera_id} around {division_frames[0]['timestamp_str'][:16]}: {top_objects_str}. "
                    f"{n_anomalous}/{len(division_frames)} anomalous."
                )

                case = {
                    "id": f"A_{camera_id}_{div:02d}",
                    "category": "general_scene",
                    "difficulty": "easy",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [f["embedding_id"] for f in sample_frames],
                    "query_params": {
                        "text": question,
                        "camera_ids": [camera_id],
                        "anomaly_only": False,
                    },
                }

                self.test_cases.append(case)

    def _generate_type_b_anomaly_events(self):
        """Type B: Anomaly events at each camera (multiple queries)."""
        logger.info("  Type B: Anomaly events (~30 cases)")

        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            anomalous = [f for f in frames if f["is_anomalous"]]

            if not anomalous or len(anomalous) < 2:
                continue

            # Generate 10 queries per camera with different phrasings
            question_templates = [
                f"What suspicious or unusual events occurred at camera {camera_id}?",
                f"Show anomalous activity at camera {camera_id}",
                f"List suspicious events from camera {camera_id}",
                f"What abnormal behavior was detected at camera {camera_id}?",
                f"Find all anomalies recorded by camera {camera_id}",
                f"When did anomalies occur at camera {camera_id}?",
                f"What unusual patterns appeared at camera {camera_id}?",
                f"Detect suspicious incidents at camera {camera_id}",
                f"Which frames show anomalies at camera {camera_id}?",
                f"Report anomalous events from camera {camera_id}",
            ]

            for idx, question in enumerate(question_templates):
                objects_in_anomalous = set()
                for f in anomalous:
                    objects_in_anomalous.update(f["objects"])

                ts_list = [f["timestamp_str"][:19] for f in anomalous[:3]]
                ts_str = ", ".join(ts_list) + ("..." if len(anomalous) > 3 else "")

                answer = (
                    f"Camera {camera_id} recorded {len(anomalous)} suspicious events. "
                    f"Timestamps: {ts_str}. Objects: {', '.join(sorted(objects_in_anomalous)) if objects_in_anomalous else 'various'}."
                )

                case = {
                    "id": f"B_{camera_id}_{idx:02d}",
                    "category": "anomaly_events",
                    "difficulty": "medium",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [f["embedding_id"] for f in anomalous],
                    "query_params": {
                        "text": question,
                        "camera_ids": [camera_id],
                        "anomaly_only": True,
                    },
                }

                self.test_cases.append(case)

    def _generate_type_c_time_windows(self):
        """Type C: Busy and quiet time windows per camera (~20 per camera)."""
        logger.info("  Type C: Time window discovery (~60 cases)")

        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            if len(frames) < 10:
                continue

            # Find busiest windows at different granularities
            for window_size in [15, 30, 60]:  # 15, 30, 60 minute windows
                busy_window = self._find_busy_window(frames, window_minutes=window_size)
                if busy_window and len(busy_window[0]) >= 3:
                    busy_frames, start_ts, end_ts = busy_window
                    question = f"When was activity highest at camera {camera_id} (within {window_size}min windows)?"
                    answer = f"Peak activity at camera {camera_id}: {start_ts[:19]} to {end_ts[:19]} ({len(busy_frames)} frames)."

                    case = {
                        "id": f"C_{camera_id}_busy_{window_size}",
                        "category": "time_window",
                        "difficulty": "medium",
                        "question": question,
                        "ground_truth_answer": answer,
                        "ground_truth_frame_ids": [f["embedding_id"] for f in busy_frames],
                        "query_params": {
                            "text": question,
                            "camera_ids": [camera_id],
                        },
                    }
                    self.test_cases.append(case)

            # Find gaps of different sizes
            for min_gap_size in [5, 10, 30]:  # 5, 10, 30+ minute gaps
                gap_info = self._find_largest_gap(frames, min_gap_minutes=min_gap_size)
                if gap_info:
                    before_frame, after_frame, gap_minutes = gap_info
                    if gap_minutes >= min_gap_size:
                        question = f"Were there coverage gaps over {min_gap_size} minutes at camera {camera_id}?"
                        answer = (
                            f"Gap at camera {camera_id}: {before_frame['timestamp_str'][:19]} to "
                            f"{after_frame['timestamp_str'][:19]} ({gap_minutes} min)."
                        )

                        case = {
                            "id": f"C_{camera_id}_gap_{min_gap_size}",
                            "category": "time_window",
                            "difficulty": "medium",
                            "question": question,
                            "ground_truth_answer": answer,
                            "ground_truth_frame_ids": [before_frame["embedding_id"], after_frame["embedding_id"]],
                            "query_params": {
                                "text": question,
                                "camera_ids": [camera_id],
                            },
                        }
                        self.test_cases.append(case)

            # Activity patterns
            for idx in range(5):
                hour_idx = idx * (len(frames) // 5)
                hour_frames = frames[max(0, hour_idx-5):min(len(frames), hour_idx+5)]
                if hour_frames:
                    question = f"What activity occurred at camera {camera_id} around {hour_frames[0]['timestamp_str'][:13]}:00?"
                    answer = f"Around {hour_frames[0]['timestamp_str'][:19]}: {len(hour_frames)} frames, " \
                             f"{sum(1 for f in hour_frames if f['is_anomalous'])} anomalous."

                    case = {
                        "id": f"C_{camera_id}_period_{idx:02d}",
                        "category": "time_window",
                        "difficulty": "medium",
                        "question": question,
                        "ground_truth_answer": answer,
                        "ground_truth_frame_ids": [f["embedding_id"] for f in hour_frames],
                        "query_params": {
                            "text": question,
                            "camera_ids": [camera_id],
                        },
                    }
                    self.test_cases.append(case)

    def _generate_type_d_camera_evidence(self):
        """Type D: Evidence-based camera identification (~90 cases)."""
        logger.info("  Type D: Camera evidence discovery (~90 cases)")

        # Find most common objects with anomalies
        all_anomalous_objects = defaultdict(lambda: defaultdict(list))
        all_normal_objects = defaultdict(lambda: defaultdict(list))

        for camera_id, frames in self.frames_by_camera.items():
            for f in frames:
                for obj in f["objects"]:
                    if f["is_anomalous"]:
                        all_anomalous_objects[obj][camera_id].append(f)
                    else:
                        all_normal_objects[obj][camera_id].append(f)

        # Generate questions for different object patterns
        case_idx = 0

        # Case type 1: Which camera has most anomalies with object X
        anomalous_objs = [
            obj for obj, cameras in all_anomalous_objects.items()
            if any(len(frames) >= 1 for frames in cameras.values())
        ]

        for obj in sorted(anomalous_objs)[:30]:  # Top 30 anomalous objects
            cameras_with_anomaly = {
                cam: frames for cam, frames in all_anomalous_objects[obj].items()
            }

            if cameras_with_anomaly:
                best_camera = max(cameras_with_anomaly.items(), key=lambda x: len(x[1]))
                camera_id, frames_with_obj = best_camera

                question = f"Which camera recorded suspicious activity involving {obj}?"
                answer = f"Camera {camera_id} has the strongest evidence: {len(frames_with_obj)} anomalous frames with {obj}."

                case = {
                    "id": f"D_anom_{case_idx:03d}",
                    "category": "camera_evidence",
                    "difficulty": "hard",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [f["embedding_id"] for f in frames_with_obj[:5]],
                    "query_params": {"text": question},
                }
                self.test_cases.append(case)
                case_idx += 1

        # Case type 2: Most frequently detected objects per camera
        for camera_id, frames in self.frames_by_camera.items():
            obj_counts = defaultdict(int)
            for f in frames:
                for obj in f["objects"]:
                    obj_counts[obj] += 1

            for obj, count in sorted(obj_counts.items(), key=lambda x: x[1], reverse=True)[:15]:
                question = f"How frequently is {obj} detected at camera {camera_id}?"
                answer = f"Camera {camera_id} detected {obj} in {count} frames."

                obj_frames = [f for f in frames if obj in f["objects"]]

                case = {
                    "id": f"D_freq_{case_idx:03d}",
                    "category": "camera_evidence",
                    "difficulty": "hard",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [f["embedding_id"] for f in obj_frames[:5]],
                    "query_params": {"text": question, "camera_ids": [camera_id]},
                }
                self.test_cases.append(case)
                case_idx += 1

                if case_idx >= 90:
                    break

            if case_idx >= 90:
                break

    def _generate_type_e_cross_camera(self):
        """Type E: Cross-camera comparative analysis (~30 cases)."""
        logger.info("  Type E: Cross-camera comparison (~30 cases)")

        # Compute camera statistics
        camera_stats = {}
        camera_objects = {}

        for camera_id, frames in self.frames_by_camera.items():
            anomalous_count = sum(1 for f in frames if f["is_anomalous"])
            camera_stats[camera_id] = (len(frames), anomalous_count)

            obj_counts = defaultdict(int)
            for f in frames:
                for obj in f["objects"]:
                    obj_counts[obj] += 1
            camera_objects[camera_id] = dict(sorted(obj_counts.items(), key=lambda x: x[1], reverse=True)[:5])

        # Question 1: Compare activity levels
        stats_str = "; ".join(
            [f"{cam}: {count} frames, {anom} anomalous" for cam, (count, anom) in sorted(camera_stats.items())]
        )
        most_active = max(camera_stats.items(), key=lambda x: x[1][1])[0]

        question = "Compare the activity levels across all cameras"
        answer = f"{stats_str}. Most active: {most_active}."

        case = {
            "id": "E_01_compare",
            "category": "cross_camera",
            "difficulty": "hard",
            "question": question,
            "ground_truth_answer": answer,
            "ground_truth_frame_ids": [
                f["embedding_id"]
                for camera_id in sorted(self.frames_by_camera.keys())
                for f in sorted(
                    [x for x in self.frames_by_camera[camera_id]],
                    key=lambda x: x["anomaly_score"],
                    reverse=True,
                )[:3]
            ][:10],
            "query_params": {"text": question},
        }
        self.test_cases.append(case)

        # Question 2: Safest camera
        safest_camera = min(camera_stats.items(), key=lambda x: x[1][1])[0]
        safest_count, safest_anom = camera_stats[safest_camera]

        question = "Which camera is the safest (fewest anomalies)?"
        answer = f"Camera {safest_camera} has the fewest anomalous events ({safest_anom} out of {safest_count})."

        case = {
            "id": "E_02_safest",
            "category": "cross_camera",
            "difficulty": "hard",
            "question": question,
            "ground_truth_answer": answer,
            "ground_truth_frame_ids": [f["embedding_id"] for f in self.frames_by_camera[safest_camera][:5]],
            "query_params": {"text": question},
        }
        self.test_cases.append(case)

        # Questions 3-15: Compare specific objects across cameras
        all_objects = set()
        for objs in camera_objects.values():
            all_objects.update(objs.keys())

        for idx, obj in enumerate(sorted(all_objects)[:15]):
            cameras_with_obj = {}
            for camera_id, frames in self.frames_by_camera.items():
                frames_with_obj = [f for f in frames if obj in f["objects"]]
                if frames_with_obj:
                    cameras_with_obj[camera_id] = len(frames_with_obj)

            if not cameras_with_obj:
                continue

            best_cam = max(cameras_with_obj.items(), key=lambda x: x[1])
            question = f"Which camera detects {obj} most frequently?"
            answer = f"Camera {best_cam[0]} detects {obj} in {best_cam[1]} frames."

            case = {
                "id": f"E_{idx+3:02d}_{obj}",
                "category": "cross_camera",
                "difficulty": "hard",
                "question": question,
                "ground_truth_answer": answer,
                "ground_truth_frame_ids": [
                    f["embedding_id"] for f in self.frames_by_camera[best_cam[0]]
                    if obj in f["objects"]
                ][:5],
                "query_params": {"text": question},
            }
            self.test_cases.append(case)

        # Questions 16+: Anomaly distribution
        for idx in range(15):
            question = f"How does anomaly distribution differ between cameras? (query {idx+1})"
            answer = "Anomaly distribution: " + ", ".join(
                [f"{cam}: {anom} anomalies" for cam, (_, anom) in sorted(camera_stats.items())]
            )

            case = {
                "id": f"E_{idx+18:02d}_anom",
                "category": "cross_camera",
                "difficulty": "hard",
                "question": question,
                "ground_truth_answer": answer,
                "ground_truth_frame_ids": [
                    f["embedding_id"]
                    for cam in self.frames_by_camera.keys()
                    for f in [x for x in self.frames_by_camera[cam] if x["is_anomalous"]][:1]
                ],
                "query_params": {"text": question},
            }
            self.test_cases.append(case)

    def _generate_type_f_object_timeline(self):
        """Type F: Object timeline and scene evolution (~45 cases)."""
        logger.info("  Type F: Object timeline (~45 cases)")

        case_idx = 0

        # For each camera, generate multiple timeline queries
        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            if len(frames) < 5:
                continue

            object_counts = defaultdict(int)
            for f in frames:
                for obj in f["objects"]:
                    object_counts[obj] += 1

            # Timeline queries for top 10 objects per camera
            for obj, count in sorted(object_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
                frames_with_obj = [f for f in frames if obj in f["objects"]]

                if len(frames_with_obj) < 2:
                    continue

                first_f = frames_with_obj[0]
                last_f = frames_with_obj[-1]
                duration_hours = (last_f["timestamp"] - first_f["timestamp"]).total_seconds() / 3600 if (last_f["timestamp"] and first_f["timestamp"]) else 0

                question = f"When did {obj} first and last appear at camera {camera_id}?"
                answer = (
                    f"{obj} appeared from {first_f['timestamp_str'][:19]} to {last_f['timestamp_str'][:19]} "
                    f"({len(frames_with_obj)} times, {duration_hours:.1f}h span) at camera {camera_id}."
                )

                case = {
                    "id": f"F_{camera_id}_{case_idx:02d}_timeline",
                    "category": "object_timeline",
                    "difficulty": "medium",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [first_f["embedding_id"], last_f["embedding_id"]],
                    "query_params": {
                        "text": question,
                        "camera_ids": [camera_id],
                    },
                }
                self.test_cases.append(case)
                case_idx += 1

                if case_idx >= 15:
                    break

            # Scene evolution over multiple time periods
            if len(frames) > 20:
                for num_periods in [3, 5, 10]:
                    period_size = len(frames) // num_periods
                    sample_frames = [frames[i * period_size] for i in range(num_periods) if i * period_size < len(frames)]

                    if len(sample_frames) >= 2:
                        scene_desc = "; ".join(
                            [f"{f['timestamp_str'][:13]}h: {', '.join(f['objects'] or ['empty'])}" for f in sample_frames]
                        )

                        question = f"How did the scene at camera {camera_id} evolve over {num_periods} periods?"
                        n_anomalous = sum(1 for f in frames if f["is_anomalous"])
                        answer = f"Scene evolution at {camera_id} ({num_periods} periods): {scene_desc}. ({n_anomalous} anomalous total)."

                        case = {
                            "id": f"F_{camera_id}_{case_idx:02d}_evo_{num_periods}",
                            "category": "object_timeline",
                            "difficulty": "medium",
                            "question": question,
                            "ground_truth_answer": answer,
                            "ground_truth_frame_ids": [f["embedding_id"] for f in sample_frames],
                            "query_params": {
                                "text": question,
                                "camera_ids": [camera_id],
                            },
                        }
                        self.test_cases.append(case)
                        case_idx += 1

            if case_idx >= 15:
                break

    def _generate_type_g_absence(self):
        """Type G: Absence of evidence and quiet periods (~15 cases)."""
        logger.info("  Type G: Absence and quiet periods (~15 cases)")

        case_idx = 0

        # Case 1: Cameras with low/no anomalies
        camera_anomaly_stats = [
            (cam, sum(1 for f in frames if f["is_anomalous"]))
            for cam, frames in self.frames_by_camera.items()
        ]

        for camera_id, anom_count in sorted(camera_anomaly_stats, key=lambda x: x[1]):
            if anom_count == 0:
                question = f"Are there any anomalies at camera {camera_id}?"
                answer = f"Camera {camera_id} has no anomalous frames recorded."

                case = {
                    "id": f"G_{case_idx:02d}_no_anom",
                    "category": "absence",
                    "difficulty": "hard",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [],
                    "query_params": {"text": question, "camera_ids": [camera_id]},
                }
                self.test_cases.append(case)
                case_idx += 1

        # Case 2: Quiet periods (no objects) per camera
        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            quiet_frames = [f for f in frames if not f["objects"]]

            if quiet_frames and len(quiet_frames) > 2:
                question = f"When was camera {camera_id} completely quiet (no objects)?"
                ts_list = [f["timestamp_str"][:19] for f in quiet_frames[:2]]
                answer = f"Camera {camera_id} had no objects in {len(quiet_frames)} frames: {', '.join(ts_list)}..."

                case = {
                    "id": f"G_{case_idx:02d}_quiet",
                    "category": "absence",
                    "difficulty": "hard",
                    "question": question,
                    "ground_truth_answer": answer,
                    "ground_truth_frame_ids": [f["embedding_id"] for f in quiet_frames[:3]],
                    "query_params": {"text": question, "camera_ids": [camera_id]},
                }
                self.test_cases.append(case)
                case_idx += 1

        # Case 3: Missing specific objects per camera
        all_objects = set()
        for frames in self.frames_by_camera.values():
            for f in frames:
                all_objects.update(f["objects"])

        for camera_id in sorted(self.frames_by_camera.keys()):
            frames = self.frames_by_camera[camera_id]
            camera_objects = set()
            for f in frames:
                camera_objects.update(f["objects"])

            missing_objects = all_objects - camera_objects
            if missing_objects:
                for obj in list(missing_objects)[:5]:  # Top 5 missing objects
                    question = f"Was {obj} ever detected at camera {camera_id}?"
                    answer = f"No, {obj} was never detected at camera {camera_id}."

                    case = {
                        "id": f"G_{case_idx:02d}_missing_{obj}",
                        "category": "absence",
                        "difficulty": "hard",
                        "question": question,
                        "ground_truth_answer": answer,
                        "ground_truth_frame_ids": [],  # No frames have this object
                        "query_params": {"text": question, "camera_ids": [camera_id]},
                    }
                    self.test_cases.append(case)
                    case_idx += 1

                    if case_idx >= 15:
                        break

            if case_idx >= 15:
                break

    def _find_busy_window(self, frames, window_minutes=30):
        """Find the 30-min window with most frames."""
        if len(frames) < 5:
            return None

        max_count = 0
        best_window = None

        for i, start_frame in enumerate(frames):
            if start_frame["timestamp"] is None:
                continue

            window_end = start_frame["timestamp"] + timedelta(minutes=window_minutes)
            window_frames = [
                f for f in frames[i:]
                if f["timestamp"] and f["timestamp"] <= window_end
            ]

            if len(window_frames) > max_count:
                max_count = len(window_frames)
                best_window = (
                    window_frames,
                    start_frame["timestamp_str"],
                    window_frames[-1]["timestamp_str"] if window_frames[-1]["timestamp"] else start_frame["timestamp_str"],
                )

        return best_window if max_count >= 5 else None

    def _find_largest_gap(self, frames, min_gap_minutes=5):
        """Find the largest time gap between consecutive frames."""
        if len(frames) < 2:
            return None

        max_gap = 0
        gap_pair = None

        for i in range(len(frames) - 1):
            if frames[i]["timestamp"] is None or frames[i + 1]["timestamp"] is None:
                continue

            gap = (frames[i + 1]["timestamp"] - frames[i]["timestamp"]).total_seconds() / 60
            if gap > max_gap and gap >= min_gap_minutes:
                max_gap = gap
                gap_pair = (frames[i], frames[i + 1], int(gap))

        return gap_pair

    def _evaluate_baseline(self):
        """Run baseline vector search for each test case."""
        for idx, case in enumerate(self.test_cases):
            try:
                query_text = case["query_params"]["text"]
                camera_ids = case["query_params"].get("camera_ids")
                anomaly_only = case["query_params"].get("anomaly_only", False)

                # Run baseline query
                retrieved_ids, distances, _ = self.db.query(
                    query_text=query_text,
                    top_k=10,
                    camera_ids=camera_ids,
                    anomaly_only=anomaly_only,
                )

                gt_frame_ids = set(case["ground_truth_frame_ids"])
                retrieved_set = set(retrieved_ids)

                # Compute metrics
                tp = len(retrieved_set & gt_frame_ids)
                fp = len(retrieved_set - gt_frame_ids)
                fn = len(gt_frame_ids - retrieved_set)

                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / len(gt_frame_ids) if len(gt_frame_ids) > 0 else 1.0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

                precision_at_5 = len(set(retrieved_ids[:5]) & gt_frame_ids) / 5 if retrieved_ids else 0.0
                precision_at_10 = len(set(retrieved_ids[:10]) & gt_frame_ids) / 10 if retrieved_ids else 0.0

                case["baseline_eval"] = {
                    "retrieved_ids": retrieved_ids[:10],
                    "distances": distances[:10],
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "precision_at_5": precision_at_5,
                    "precision_at_10": precision_at_10,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }

            except Exception as e:
                logger.warning(f"Baseline eval failed for {case['id']}: {e}")
                case["baseline_eval"] = {"error": str(e)}

    def _compute_aggregates(self):
        """Compute aggregate statistics."""
        evals = [c["baseline_eval"] for c in self.test_cases if "baseline_eval" in c and "error" not in c.get("baseline_eval", {})]

        if not evals:
            return {}

        f1_scores = [e.get("f1", 0) for e in evals]
        precisions = [e.get("precision", 0) for e in evals]
        recalls = [e.get("recall", 0) for e in evals]
        p_at_5 = [e.get("precision_at_5", 0) for e in evals]

        by_category = defaultdict(list)
        by_difficulty = defaultdict(list)

        for case in self.test_cases:
            if "baseline_eval" not in case or "error" in case.get("baseline_eval", {}):
                continue
            by_category[case["category"]].append(case["baseline_eval"]["f1"])
            by_difficulty[case["difficulty"]].append(case["baseline_eval"]["f1"])

        return {
            "total_evaluated": len(evals),
            "f1": {
                "mean": statistics.mean(f1_scores),
                "median": statistics.median(f1_scores),
                "stdev": statistics.stdev(f1_scores) if len(f1_scores) > 1 else 0,
            },
            "precision": {
                "mean": statistics.mean(precisions),
                "median": statistics.median(precisions),
            },
            "recall": {
                "mean": statistics.mean(recalls),
                "median": statistics.median(recalls),
            },
            "precision_at_5": {
                "mean": statistics.mean(p_at_5),
                "median": statistics.median(p_at_5),
            },
            "by_category": {
                cat: {
                    "count": len(scores),
                    "f1_mean": statistics.mean(scores),
                }
                for cat, scores in by_category.items()
            },
            "by_difficulty": {
                diff: {
                    "count": len(scores),
                    "f1_mean": statistics.mean(scores),
                }
                for diff, scores in by_difficulty.items()
            },
        }

    def _save_results(self, aggregate):
        """Save benchmark dataset to JSON."""
        output_dir = Path(config.DATA_DIR) / "benchmarks"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "benchmark_dataset.json"

        result = {
            "metadata": {
                "total_cases": len(self.test_cases),
                "cameras": sorted(self.frames_by_camera.keys()),
                "total_frames_in_db": len(self.all_frames),
                "anomalous_frames": sum(1 for f in self.all_frames if f["is_anomalous"]),
                "generated_at": datetime.now().isoformat(),
            },
            "cases": self.test_cases,
            "aggregate_baseline": aggregate,
        }

        with open(output_file, "w") as f:
            json.dump(result, f, indent=2, default=str)

        logger.info(f"Saved to: {output_file}")

        # Print summary
        logger.info("\nBenchmark Summary:")
        logger.info(f"  Total cases: {result['metadata']['total_cases']}")
        logger.info(f"  Cameras: {', '.join(result['metadata']['cameras'])}")
        logger.info(f"  Total frames: {result['metadata']['total_frames_in_db']}")
        logger.info(f"  Anomalous: {result['metadata']['anomalous_frames']}")

        if aggregate:
            logger.info(f"\nBaseline Vector Search Performance:")
            logger.info(f"  Mean F1: {aggregate.get('f1', {}).get('mean', 0):.3f}")
            logger.info(f"  Mean Precision@5: {aggregate.get('precision_at_5', {}).get('mean', 0):.3f}")
            logger.info(f"  Mean Recall: {aggregate.get('recall', {}).get('mean', 0):.3f}")

            if "by_category" in aggregate:
                logger.info(f"\nBy Category:")
                for cat, stats in aggregate["by_category"].items():
                    logger.info(f"  {cat}: {stats['count']} cases, F1={stats['f1_mean']:.3f}")

            if "by_difficulty" in aggregate:
                logger.info(f"\nBy Difficulty:")
                for diff, stats in aggregate["by_difficulty"].items():
                    logger.info(f"  {diff}: {stats['count']} cases, F1={stats['f1_mean']:.3f}")


if __name__ == "__main__":
    generator = BenchmarkGenerator()
    generator.generate()

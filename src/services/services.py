"""Core services for the RAG pipeline."""
import json
import logging
import subprocess
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from ..core import config
from ..core.models import AnnotatedFrame, SampledFrame

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────────────
# Frame Sampling Service
# ────────────────────────────────────────────────────────────────────────────


class FrameSamplingService:
    """Extract frames from video files using OpenCV VideoCapture."""

    def __init__(self, fps: float = config.SAMPLING_FPS):
        self.fps = max(fps, 0.01)

    def extract_frames(
        self, video_path: str, max_frames: int = None
    ) -> Iterator[SampledFrame]:
        """Extract frames from a video file."""
        video_path = str(video_path)
        fname = Path(video_path).name

        # Parse filename: 2018-03-10.10-25-00.10-30-00.school.G330.r13.avi
        parts = fname.replace(".avi", "").split(".")
        date_str = parts[0] if len(parts) > 0 else "2018-03-10"
        time_str = parts[1] if len(parts) > 1 else "10-25-00"
        camera_id = parts[3] if len(parts) > 3 else "unknown"

        try:
            start_ts = datetime.strptime(
                f"{date_str} {time_str.replace('-', ':')}", "%Y-%m-%d %H:%M:%S"
            )
        except Exception:
            start_ts = datetime.now()

        logger.info(f"Extracting frames from {fname} (camera: {camera_id}, fps: {self.fps})")

        # Use OpenCV VideoCapture for more reliable frame extraction
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return

        try:
            # Get video properties
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Calculate frame step for desired FPS
            frame_step = max(1, int(video_fps / self.fps)) if video_fps > 0 else 1
            logger.info(f"Video FPS: {video_fps}, frame step: {frame_step}")

            frame_idx = 0
            frame_count_read = 0

            while True:
                if max_frames and frame_idx >= max_frames:
                    break

                ret, bgr = cap.read()
                frame_count_read += 1

                if not ret or bgr is None:
                    break

                # Sample frames at desired FPS
                if frame_count_read % frame_step != 0:
                    continue

                # Encode frame as JPEG bytes
                success, jpeg_bytes = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not success:
                    logger.warning(f"Failed to encode frame {frame_idx}")
                    continue

                # Calculate timestamp
                if video_fps > 0:
                    frame_time = frame_count_read / video_fps
                    ts = start_ts + timedelta(seconds=frame_time)
                else:
                    ts = start_ts + timedelta(seconds=frame_idx / self.fps)

                yield SampledFrame(
                    frame_id=str(uuid.uuid4()),
                    camera_id=camera_id,
                    timestamp=ts,
                    image_path=f"file://{video_path}",
                    raw_bytes=jpeg_bytes.tobytes(),
                )
                frame_idx += 1

            logger.info(f"Extracted {frame_idx} frames total (read {frame_count_read} raw frames)")

        finally:
            cap.release()


# ────────────────────────────────────────────────────────────────────────────
# Object Detection Service
# ────────────────────────────────────────────────────────────────────────────


class ObjectDetectionService:
    """Detect objects using Grounding DINO + CLIP + BLIP-2."""

    def __init__(self):
        self._device_det = torch.device("cpu")
        self._device_cls = "mps" if torch.backends.mps.is_available() else "cpu"
        self._device_cls = torch.device(self._device_cls)

        self._dino_processor = None
        self._dino_model = None
        self._clip_processor = None
        self._clip_model = None
        self._blip_processor = None
        self._blip_model = None

        logger.info(
            f"ObjectDetectionService initialized: "
            f"Detector={self._device_det} | Classifier={self._device_cls}"
        )

    def detect(self, image: Image.Image | np.ndarray, text_prompt: str = None) -> dict:
        """Detect and classify objects in an image."""
        # Ensure PIL Image
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)

        width, height = image.size

        if text_prompt is None:
            text_prompt = "person . laptop . chair . table . cup . bottle . backpack . phone . knife . weapon ."

        # Stage 1: Grounding DINO detection
        dino_processor = self._get_dino_processor()
        dino_model = self._get_dino_model()

        inputs = dino_processor(
            images=image, text=text_prompt, return_tensors="pt"
        ).to(self._device_det)

        with torch.no_grad():
            outputs = dino_model(**inputs)

        results = dino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.25,
            text_threshold=0.20,
            target_sizes=[(height, width)],
        )[0]

        boxes = results["boxes"]
        labels = results["labels"]
        scores = results["scores"]

        # Stage 2: Classify with CLIP and caption with BLIP-2
        clip_processor = self._get_clip_processor()
        clip_model = self._get_clip_model()
        blip_processor = self._get_blip_processor()
        blip_model = self._get_blip_model()

        final_labels = []
        final_confidences = []
        final_captions = []

        for box, label, detection_conf in zip(boxes, labels, scores):
            x1, y1, x2, y2 = box.numpy()
            x1, y1, x2, y2 = (
                max(0, int(x1)),
                max(0, int(y1)),
                min(width, int(x2)),
                min(height, int(y2)),
            )

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image.crop((x1, y1, x2, y2))

            with torch.no_grad():
                # CLIP classification
                candidates = [label, label.lower(), label.capitalize()]
                clip_inputs = clip_processor(
                    text=candidates, images=[crop], return_tensors="pt"
                ).to(self._device_cls)
                clip_outputs = clip_model(**clip_inputs)
                clip_probs = torch.nn.functional.softmax(
                    clip_outputs.logits_per_image[0], dim=0
                )
                clip_conf, clip_idx = torch.max(clip_probs, dim=0)
                final_label = candidates[clip_idx.item()]
                final_confidences.append(float(clip_conf))

                # BLIP-2 captioning
                blip_inputs = blip_processor(images=crop, return_tensors="pt").to(
                    self._device_cls
                )
                caption_ids = blip_model.generate(
                    **blip_inputs,
                    max_length=40,
                    num_beams=1,
                    do_sample=False,
                )
                caption = blip_processor.decode(
                    caption_ids[0], skip_special_tokens=True
                )
                final_captions.append(caption)

            final_labels.append(final_label)

        return {
            "labels": final_labels,
            "confidences": final_confidences,
            "captions": final_captions,
        }

    def _get_dino_processor(self):
        if self._dino_processor is None:
            from transformers import AutoProcessor
            logger.info("Loading Grounding DINO processor...")
            self._dino_processor = AutoProcessor.from_pretrained(
                config.GROUNDING_DINO_MODEL
            )
        return self._dino_processor

    def _get_dino_model(self):
        if self._dino_model is None:
            from transformers import GroundingDinoForObjectDetection
            logger.info("Loading Grounding DINO model...")
            self._dino_model = GroundingDinoForObjectDetection.from_pretrained(
                config.GROUNDING_DINO_MODEL
            ).to(self._device_det)
            self._dino_model.eval()
        return self._dino_model

    def _get_clip_processor(self):
        if self._clip_processor is None:
            from transformers import CLIPProcessor
            logger.info("Loading CLIP processor...")
            self._clip_processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL)
        return self._clip_processor

    def _get_clip_model(self):
        if self._clip_model is None:
            from transformers import CLIPModel
            logger.info("Loading CLIP model...")
            self._clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL).to(
                self._device_cls
            )
            self._clip_model.eval()
        return self._clip_model

    def _get_blip_processor(self):
        if self._blip_processor is None:
            from transformers import AutoProcessor
            logger.info("Loading BLIP-2 processor...")
            self._blip_processor = AutoProcessor.from_pretrained(config.BLIP2_MODEL)
        return self._blip_processor

    def _get_blip_model(self):
        if self._blip_model is None:
            from transformers import Blip2ForConditionalGeneration
            logger.info("Loading BLIP-2 model...")
            # Load without device_map to avoid accelerate issues
            self._blip_model = Blip2ForConditionalGeneration.from_pretrained(
                config.BLIP2_MODEL,
                torch_dtype=torch.float16,
            )
            # Move to device after loading (avoid accelerate device_map conflicts)
            if str(self._device_cls) != "cpu":
                try:
                    self._blip_model = self._blip_model.to(self._device_cls)
                except Exception as e:
                    logger.warning(f"Failed to move BLIP-2 to {self._device_cls}, using CPU: {e}")
                    self._blip_model = self._blip_model.to("cpu")
            self._blip_model.eval()
        return self._blip_model


# ────────────────────────────────────────────────────────────────────────────
# Anomaly Detection Service (placeholder)
# ────────────────────────────────────────────────────────────────────────────


class AnomalyDetectionService:
    """Detect anomalies in video using MIST_VAD."""

    def __init__(self):
        logger.info(
            f"AnomalyDetectionService initialized: method={config.ANOMALY_METHOD}"
        )
        if config.ANOMALY_METHOD == "mist_vad":
            self._use_mist = True
            logger.warning(
                "MIST_VAD requires checkpoint download. Falling back to simple scoring."
            )
            self._use_mist = False
        else:
            self._use_mist = False

    def detect(self, frames: list[np.ndarray]) -> list[float]:
        """Detect anomalies on a full video sequence.

        Analyzes the entire sequence to identify unusual motion patterns.
        Returns anomaly scores (0-1) for each frame based on motion magnitude.
        """
        if not frames:
            return []

        scores = []

        # Convert to grayscale
        gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

        # For each frame, compute motion magnitude relative to temporal context
        for i in range(len(gray_frames)):
            if i == 0:
                # First frame: use Laplacian variance as baseline sharpness
                lap_var = float(cv2.Laplacian(gray_frames[0], cv2.CV_64F).var())
                score = min(lap_var / 1000.0, 1.0)
            else:
                # Compare to previous frame - compute motion
                prev_gray = gray_frames[i - 1]
                curr_gray = gray_frames[i]

                # Compute optical flow (motion detection)
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, curr_gray, None,
                    0.5, 3, 15, 3, 5, 1.1, 0
                )

                # Motion magnitude
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                motion = float(np.mean(mag))

                # Temporal diff
                diff = cv2.absdiff(prev_gray, curr_gray)
                change = float(np.mean(diff)) / 255.0

                # Combined score
                score = min((motion / 10.0 + change) / 2.0, 1.0)

            scores.append(score)

        return scores


# ────────────────────────────────────────────────────────────────────────────
# Vector Database Service
# ────────────────────────────────────────────────────────────────────────────


class VectorDBService:
    """Store and retrieve annotated frames using ChromaDB."""

    def __init__(self):
        if not CHROMADB_AVAILABLE:
            logger.warning("ChromaDB not available. Vector storage disabled.")
            self._client = None
            self._collection = None
            return

        try:
            # Initialize ChromaDB with PersistentClient (new API)
            config.VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(
                path=str(config.VECTOR_DB_PATH)
            )
            logger.info(f"ChromaDB initialized at {config.VECTOR_DB_PATH}")

            # Get or create collection
            try:
                self._collection = self._client.get_collection(
                    name=config.VECTOR_DB_COLLECTION
                )
                logger.info(f"Using existing collection: {config.VECTOR_DB_COLLECTION}")
            except Exception:
                self._collection = self._client.create_collection(
                    name=config.VECTOR_DB_COLLECTION,
                    metadata={"hnsw:space": "cosine"},
                )
                logger.info(f"Created new collection: {config.VECTOR_DB_COLLECTION}")

        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            logger.info("Vector storage disabled. Install latest ChromaDB: pip install --upgrade chromadb")
            self._client = None
            self._collection = None

    def upsert(self, frames: list[AnnotatedFrame]) -> list[AnnotatedFrame]:
        """Store annotated frames in vector DB.

        Args:
            frames: List of AnnotatedFrame objects

        Returns:
            List of frames with embedding_ids populated
        """
        if not self._collection:
            logger.warning("Vector DB not available. Frames not stored.")
            return frames

        if not frames:
            return frames

        # Generate embeddings
        embeddings_service = EmbeddingService()

        # Prepare data for storage
        ids = []
        embeddings = []
        documents = []
        metadatas = []

        for frame in frames:
            # Generate frame ID
            frame_id = f"{frame.camera_id}_{frame.timestamp.isoformat()}_{uuid.uuid4().hex[:8]}"
            ids.append(frame_id)

            # Generate embedding from description
            embedding = embeddings_service.embed(frame.description)
            embeddings.append(embedding)

            # Store description as document
            documents.append(frame.description)

            # Store metadata
            metadata = {
                "frame_id": frame.frame_id,
                "camera_id": frame.camera_id,
                "timestamp": frame.timestamp.isoformat(),
                "anomaly_score": float(frame.anomaly_score),
                "is_anomalous": float(frame.is_anomalous),
                "objects": json.dumps(frame.detected_objects),
                "tags": json.dumps(frame.anomaly_tags),
                "image_path": frame.image_path,
            }
            metadatas.append(metadata)

            # Update frame with embedding ID
            frame.embedding_id = frame_id

        # Upsert to ChromaDB
        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info(f"Upserted {len(frames)} frames to vector DB")
        except Exception as e:
            logger.error(f"Failed to upsert frames: {e}")

        return frames

    def query(
        self,
        query_text: str,
        top_k: int = 10,
        camera_ids: Optional[list[str]] = None,
        anomaly_only: bool = False,
    ) -> tuple[list[str], list[float], list[dict]]:
        """Query the vector database.

        Args:
            query_text: Natural language query
            top_k: Number of results to return
            camera_ids: Filter by camera IDs
            anomaly_only: Only return anomalous frames

        Returns:
            Tuple of (frame_ids, distances, metadata_dicts)
        """
        if not self._collection:
            logger.warning("Vector DB not available. No results returned.")
            return [], [], []

        try:
            embeddings_service = EmbeddingService()
            query_embedding = embeddings_service.embed(query_text)

            # Build where filter
            where_filter = None
            if camera_ids or anomaly_only:
                conditions = []
                if camera_ids:
                    conditions.append({"camera_id": {"$in": camera_ids}})
                if anomaly_only:
                    conditions.append({"is_anomalous": {"$gte": 0.5}})

                if len(conditions) == 1:
                    where_filter = conditions[0]
                elif len(conditions) > 1:
                    where_filter = {"$and": conditions}

            # Query
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["embeddings", "documents", "metadatas", "distances"],
            )

            # Parse results
            ids = results["ids"][0] if results["ids"] else []
            distances = results["distances"][0] if results["distances"] else []
            metadatas = results["metadatas"][0] if results["metadatas"] else []

            logger.info(f"Query returned {len(ids)} results")
            return ids, distances, metadatas

        except Exception as e:
            logger.error(f"Query failed: {e}")
            return [], [], []

    def get_frame(self, embedding_id: str) -> Optional[dict]:
        """Get a frame by its embedding ID."""
        if not self._collection:
            return None

        try:
            results = self._collection.get(ids=[embedding_id])
            if results["ids"]:
                return {
                    "id": results["ids"][0],
                    "document": results["documents"][0],
                    "metadata": results["metadatas"][0],
                }
        except Exception as e:
            logger.error(f"Failed to get frame: {e}")

        return None

    def delete_old_frames(self, days: int = 30) -> int:
        """Delete frames older than N days."""
        if not self._collection:
            return 0

        try:
            from datetime import datetime, timedelta

            cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()

            # Note: ChromaDB doesn't support direct deletion by date range
            # This is a placeholder - in production, implement proper cleanup
            logger.warning("Deletion by date not yet implemented in ChromaDB service")
            return 0

        except Exception as e:
            logger.error(f"Failed to delete frames: {e}")
            return 0


# ────────────────────────────────────────────────────────────────────────────
# Embedding Service
# ────────────────────────────────────────────────────────────────────────────


class EmbeddingService:
    """Generate embeddings for text using SentenceTransformer."""

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(config.EMBEDDING_MODEL)
            logger.info(f"Embedding model loaded: {config.EMBEDDING_MODEL}")
        except ImportError:
            logger.error(
                "sentence-transformers not installed. Install with: pip install sentence-transformers"
            )
            self._model = None

    def embed(self, text: str) -> list[float]:
        """Generate embedding for text."""
        if self._model is None:
            logger.warning("Embedding model not available. Returning zero vector.")
            return [0.0] * 384  # Default size for all-MiniLM-L6-v2

        try:
            embedding = self._model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return [0.0] * 384

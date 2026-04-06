"""Configuration for the RAG Pipeline."""
import os
from pathlib import Path

# ────────────────────────────────────────────────────────────────────────────
# Paths
# ────────────────────────────────────────────────────────────────────────────

# Standalone folder structure
# Go up 3 levels: src/core/config.py -> src/core -> src -> full_from_scratch
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_PATH = DATA_DIR / "vector_db"
FRAMES_DIR = DATA_DIR / "frames"
RAW_DATA_DIR = PROJECT_ROOT / "raw_data"
DEPENDENCIES_DIR = PROJECT_ROOT / "dependencies"

# ────────────────────────────────────────────────────────────────────────────
# Detection & Anomaly Detection
# ────────────────────────────────────────────────────────────────────────────

# Object detection method: "grounding_dino" (improved) or "yolo" (legacy)
DETECTION_METHOD = "grounding_dino"

# Grounding DINO config
GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-tiny"
CLIP_MODEL = "openai/clip-vit-base-patch32"
BLIP2_MODEL = "Salesforce/blip2-opt-2.7b"

# YOLOv8 config (legacy)
YOLO_DETECTION_MODEL = "yolov8n.pt"
YOLO_POSE_MODEL = "yolov8n-pose.pt"
YOLO_IMGSZ = 320

# Anomaly detection method: "mist_vad" (improved) or "rule_based" (legacy)
ANOMALY_METHOD = "mist_vad"

# MIST_VAD config
MIST_VAD_MODEL = "SHT_I3D"  # or SHT_C3D, UCF_C3D, UCF_I3D
MIST_VAD_CHECKPOINT_PATH = DEPENDENCIES_DIR / "MIST_VAD" / "train_ckpts"
MIST_VAD_SEGMENT_LEN = 16
MIST_VAD_STRIDE = 4
MIST_VAD_BATCH_SIZE = 8

# Anomaly threshold (0-1)
ANOMALY_THRESHOLD = 0.5

# ────────────────────────────────────────────────────────────────────────────
# Frame Sampling
# ────────────────────────────────────────────────────────────────────────────

SAMPLING_FPS = 1.0  # Extract 1 frame per second

# ────────────────────────────────────────────────────────────────────────────
# Vector Database
# ────────────────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384-dim, ~22MB, fast on CPU
VECTOR_DB_COLLECTION = "cctv_frames"

# ────────────────────────────────────────────────────────────────────────────
# LLM Configuration
# ────────────────────────────────────────────────────────────────────────────

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-4o"
OPENAI_TEMPERATURE = 0.2
OPENAI_MAX_TOKENS = 1024

# ────────────────────────────────────────────────────────────────────────────
# Logging
# ────────────────────────────────────────────────────────────────────────────

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ────────────────────────────────────────────────────────────────────────────
# Device Configuration
# ────────────────────────────────────────────────────────────────────────────

DEVICE = "auto"  # auto-detect (cuda > mps > cpu)

# ────────────────────────────────────────────────────────────────────────────
# SSL/Network Configuration
# ────────────────────────────────────────────────────────────────────────────

# Disable SSL verification for model downloads (macOS compatibility)
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# PyTorch environment
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Project Structure

## Overview

```
full_from_scratch/
├── src/                          # Main application code
│   ├── core/                     # Core models and config
│   │   ├── __init__.py
│   │   ├── models.py             # Data models (SampledFrame, AnnotatedFrame)
│   │   └── config.py             # Configuration management
│   │
│   ├── services/                 # Business logic and integrations
│   │   ├── __init__.py
│   │   ├── blip_captioning.py    # BLIP image captioning service ⭐ NEW
│   │   ├── frame_sampling.py     # Frame extraction from videos
│   │   ├── vector_db.py          # ChromaDB integration
│   │   ├── detection.py          # Object detection
│   │   ├── anomaly.py            # Anomaly detection
│   │   └── embedding.py          # Text embedding
│   │
│   ├── pipelines/                # High-level workflows
│   │   ├── __init__.py
│   │   ├── ingest.py             # Data ingestion pipeline
│   │   ├── query.py              # Query pipeline
│   │   └── rag.py                # RAG orchestration
│   │
│   └── utils/                    # Utility functions
│       ├── __init__.py
│       ├── logging.py
│       └── helpers.py
│
├── benchmarks/                   # Benchmark evaluation framework
│   ├── __init__.py
│   ├── generator_blip.py         # BLIP-based benchmark generation ⭐ NEW
│   ├── generator.py              # Original benchmark generator
│   ├── evaluator.py              # Benchmark evaluation
│   └── inspector.py              # Database inspection
│
├── scripts/                      # Standalone scripts
│   ├── ingest_all.py
│   ├── ingest_all_fast.py
│   ├── test_pipeline.py
│   └── run_benchmarks.sh
│
├── tests/                        # Test suite
│   ├── __init__.py
│   ├── test_services.py
│   ├── test_pipelines.py
│   └── fixtures/
│
├── data/                         # Data (git-ignored)
│   ├── raw/                      # Raw video data
│   ├── processed/                # Processed frames
│   ├── vector_db/                # ChromaDB storage
│   └── benchmarks/               # Benchmark results
│       ├── frame_captions.json              # All frame captions ⭐ NEW
│       ├── camera_profiles_blip.json        # Camera analysis ⭐ NEW
│       ├── test_queries_blip.json           # BLIP-based queries ⭐ NEW
│       ├── test_queries.json                # Original queries
│       ├── test_queries_enhanced.json       # Enhanced queries
│       └── evaluation_results.json
│
├── docs/                         # Documentation
│   ├── ARCHITECTURE.md
│   ├── BENCHMARK_GUIDE.md
│   └── API.md
│
├── config/                       # Configuration files
│   ├── default.yaml
│   └── dev.yaml
│
├── REFACTORING_PLAN.md          # This refactoring plan
├── PROJECT_STRUCTURE.md         # This file
├── BLIP_USAGE_GUIDE.md          # BLIP captioning guide
│
└── README.md
```

## Key Components

### BLIP Captioning Service (`src/services/blip_captioning.py`)

**Purpose**: Generate natural language descriptions of video frames

**Capabilities**:
- Caption generation using Salesforce/BLIP model
- Keyword extraction
- People detection from captions
- Anomaly indicator detection

**Example Usage**:
```python
from src.services.blip_captioning import BLIPCaptioningService

captioner = BLIPCaptioningService()
caption = captioner.caption_image(pil_image)
characteristics = captioner.extract_characteristics(caption)
```

### BLIP Benchmark Generator (`benchmarks/generator_blip.py`)

**Two-phase generation**:

1. **BLIPFrameCaptioner**
   - Loads all frames from ChromaDB
   - Generates BLIP captions for each frame
   - Analyzes captions to build camera profiles
   - Outputs: `frame_captions.json`, `camera_profiles_blip.json`

2. **BLIPBenchmarkGenerator**
   - Uses frame captions to generate queries
   - Creates characteristic-aware test cases
   - Outputs: `test_queries_blip.json`

**Usage**:
```bash
python benchmarks/generator_blip.py
```

**Output Files**:
- `data/benchmarks/frame_captions.json` - Caption for each frame ID
- `data/benchmarks/camera_profiles_blip.json` - Camera analysis from captions
- `data/benchmarks/test_queries_blip.json` - Generated test queries

### Camera Profile Structure

From BLIP analysis:
```json
{
  "hospital": {
    "location_type": "hospital",
    "frame_count": 1000,
    "captioned_frames": 987,
    "people_ratio": 0.65,
    "anomaly_ratio": 0.02,
    "top_keywords": [
      ["patient", 150],
      ["bed", 120],
      ["medical", 95],
      ["doctor", 80],
      ["staff", 60]
    ],
    "sample_captions": [
      "A medical professional in a white coat examining a patient in a hospital bed",
      "Multiple staff members in scrubs working in a hospital room",
      "A patient lying on a hospital bed with medical equipment nearby"
    ]
  }
}
```

## Workflow

### 1. Data Ingestion
```
Video Files (raw_data/)
    ↓
FrameSamplingService (extract frames @ 1 FPS)
    ↓
ObjectDetection (Grounding DINO)
AnomalyDetection (MIST_VAD)
Embedding (sentence-transformers)
    ↓
ChromaDB (vector_db/)
```

### 2. Benchmark Generation (NEW with BLIP)
```
ChromaDB
    ↓
BLIPFrameCaptioner
    ├─ Generate captions for all frames
    ├─ Extract keywords and characteristics
    └─ Build camera profiles
    ↓
frame_captions.json
camera_profiles_blip.json
    ↓
BLIPBenchmarkGenerator
    └─ Generate test queries using captions
    ↓
test_queries_blip.json
```

### 3. Evaluation
```
test_queries_blip.json
    ↓
QueryPipeline (RAG inference)
    ├─ Vector search for supporting frames
    ├─ LLM answer generation
    └─ Frame retrieval
    ↓
benchmark_evaluate.py
    └─ Compute accuracy metrics (F1, Precision, Recall)
    ↓
evaluation_results.json
```

## New Features

### ✨ BLIP-Based Frame Characteristics

Instead of relying on detected object names alone, BLIP generates rich semantic descriptions:

**Before** (object-based):
- Objects: ['chair', 'person', 'table']
- Query: "Describe the scene from camera school"

**After** (BLIP caption-based):
- Caption: "Students sitting at desks in a classroom with a teacher standing at the front"
- Query: "What classroom activities are happening at school? Describe based on: Students sitting at desks..."
- Keywords: ['students', 'desks', 'classroom', 'teacher', 'standing']
- People ratio: 0.85
- Anomaly indicators: Present/Absent

### 📊 Better Camera Profiles

BLIP analysis provides:
- Semantic location type (hospital, school, bus, parking, public_space)
- People presence ratio
- Anomaly indicators in captions
- Top descriptive keywords
- Sample captions showing typical activities

### 🎯 More Diverse Queries

BLIP captions enable:
- Activity-based questions (what actions are happening)
- Role-based questions (who is present and what are they doing)
- Scene description queries (more natural language)
- Anomaly-specific queries (based on anomaly indicators in captions)

## File Migration

### Existing Files (Keep in root for now)
- `config.py` → Later: `src/core/config.py`
- `models.py` → Later: `src/core/models.py`
- `services.py` → Later: split and move to `src/services/`
- `pipelines.py` → Later: `src/pipelines/`
- Benchmark scripts → Later: move to `benchmarks/`

### New Files
- ✨ `src/services/blip_captioning.py` - BLIP service
- ✨ `benchmarks/generator_blip.py` - BLIP benchmark generation
- ✨ `BLIP_USAGE_GUIDE.md` - User guide

## Next Steps

1. **Test BLIP Installation**
   ```bash
   python -c "from transformers import BlipProcessor, BlipForConditionalGeneration; print('✓ BLIP available')"
   ```

2. **Run BLIP Frame Captioning**
   ```bash
   python benchmarks/generator_blip.py
   ```

3. **Inspect Results**
   ```bash
   python -c "import json; print(json.dumps(json.load(open('data/benchmarks/camera_profiles_blip.json')), indent=2))"
   ```

4. **Evaluate with BLIP Queries**
   ```bash
   python benchmark_evaluate.py --queries data/benchmarks/test_queries_blip.json
   ```

5. **Gradual Migration** (when ready)
   - Move services to `src/services/`
   - Update imports to use new module paths
   - Run tests to verify functionality
   - Update scripts to use new paths


# Project Restructuring Plan

## Current State
```
full_from_scratch/
├── __init__.py
├── *.py (scripts mixed with core modules)
├── data/
├── dependencies/
├── raw_data/
└── (no clear organization)
```

## Proposed Structure
```
full_from_scratch/
├── README.md
├── pyproject.toml
├── requirements.txt
│
├── src/                          # Main application code
│   ├── __init__.py
│   ├── core/                     # Core functionality
│   │   ├── __init__.py
│   │   ├── models.py             # Data models
│   │   ├── config.py             # Configuration
│   │   └── constants.py          # Constants
│   │
│   ├── services/                 # Business logic
│   │   ├── __init__.py
│   │   ├── frame_sampling.py     # Frame extraction
│   │   ├── vector_db.py          # Vector database
│   │   ├── detection.py          # Object detection
│   │   ├── anomaly.py            # Anomaly detection
│   │   ├── blip_captioning.py    # BLIP captioning (NEW)
│   │   └── embedding.py          # Text embedding
│   │
│   ├── pipelines/                # High-level workflows
│   │   ├── __init__.py
│   │   ├── ingest.py             # Data ingestion
│   │   ├── query.py              # Query pipeline
│   │   └── rag.py                # RAG orchestration
│   │
│   └── utils/                    # Utilities
│       ├── __init__.py
│       ├── logging.py
│       └── helpers.py
│
├── benchmarks/                   # Benchmark code
│   ├── __init__.py
│   ├── generator.py              # Benchmark generation
│   ├── evaluator.py              # Benchmark evaluation
│   ├── inspector.py              # Database inspection
│   └── generator_blip.py         # BLIP-based benchmark (NEW)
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
│       └── sample_frames.json
│
├── data/                         # Data directory (git-ignored)
│   ├── raw/                      # Raw video data
│   ├── processed/                # Processed frames
│   ├── vector_db/                # ChromaDB
│   └── benchmarks/               # Benchmark results
│
├── config/                       # Configuration files
│   ├── default.yaml
│   └── dev.yaml
│
├── dependencies/                 # External dependencies
│   ├── MIST_VAD/
│   └── object_classification/
│
├── docs/                         # Documentation
│   ├── ARCHITECTURE.md
│   ├── BENCHMARK_GUIDE.md
│   ├── API.md
│   └── SETUP.md
│
└── notebooks/                    # Jupyter notebooks (optional)
    └── analysis.ipynb
```

## Key Improvements

1. **Separation of Concerns**
   - Core functionality in `src/core/`
   - Business logic in `src/services/`
   - Workflows in `src/pipelines/`
   - Benchmarks in dedicated `benchmarks/` package

2. **Cleaner Imports**
   - Before: `from services import VectorDBService`
   - After: `from src.services.vector_db import VectorDBService`

3. **Benchmarking with BLIP** (NEW)
   - `benchmarks/generator_blip.py` - Generate captions for all frames
   - `src/services/blip_captioning.py` - Captioning service

4. **Better Organization**
   - Scripts in dedicated `scripts/` directory
   - Tests in dedicated `tests/` directory
   - Configuration in `config/` directory
   - Documentation in `docs/` directory

## Migration Steps

1. Create new directory structure
2. Move files to appropriate locations
3. Update all imports
4. Create `__init__.py` files
5. Implement BLIP captioning service
6. Create BLIP-based benchmark generator

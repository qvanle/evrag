# BLIP Usage Guide

## Overview

BLIP (Bootstrapping Language-Image Pre-training) is a vision-language model that generates natural language captions for images. In our RAG system, we use it to understand video frame characteristics for better benchmark generation.

## Installation

All dependencies are already installed:
```bash
✓ transformers (HuggingFace)
✓ torch (PyTorch)
✓ PIL (Python Imaging Library)
```

Verify:
```bash
python -c "from transformers import BlipProcessor, BlipForConditionalGeneration; print('✓ BLIP installed')"
```

## Quick Start

### 1. Generating Frame Captions (Full Dataset)

```bash
cd /Users/qvanle/projects/personal/rag/full_from_scratch
python benchmarks/generator_blip.py
```

**What it does**:
- Loads all 2,690 frames from ChromaDB
- Generates BLIP captions for each frame (~2-3 minutes per batch)
- Analyzes captions to build camera profiles
- Generates benchmark queries based on captions

**Outputs**:
```
data/benchmarks/
├── frame_captions.json              # {frame_id: "caption text"}
├── camera_profiles_blip.json        # {camera: profile_data}
└── test_queries_blip.json           # Generated test queries
```

### 2. Using BLIP Service Directly

```python
from src.services.blip_captioning import BLIPCaptioningService
from PIL import Image

# Initialize
captioner = BLIPCaptioningService()

# Caption an image file
caption = captioner.caption_file("path/to/frame.jpg")
print(f"Caption: {caption}")

# Extract characteristics
chars = captioner.extract_characteristics(caption)
print(f"Keywords: {chars['keywords']}")
print(f"Has people: {chars['has_people']}")
print(f"Anomaly indicators: {chars['has_anomaly_indicators']}")
```

## Output Examples

### Frame Captions
```json
{
  "hospital_2018-03-08T10:09:42_d055613d": "A patient lying on a hospital bed with medical equipment nearby",
  "school_2018-03-10T11:56:05_834c2e2a": "Students sitting at desks in a classroom with a teacher standing at the front",
  "bus_2018-03-10T11:55:30_abc123de": "Passengers sitting in bus seats during a journey"
}
```

### Camera Profiles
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
      "A medical professional in white coat examining patient",
      "Hospital room with medical equipment and staff",
      "Patient in hospital bed with IV stand"
    ]
  },
  "school": {
    "location_type": "school",
    "frame_count": 800,
    "captioned_frames": 750,
    "people_ratio": 0.85,
    "anomaly_ratio": 0.01,
    "top_keywords": [
      ["students", 200],
      ["classroom", 180],
      ["desk", 150],
      ["teacher", 120],
      ["board", 80]
    ],
    "sample_captions": [
      "Students sitting at desks in classroom",
      "Teacher standing at front of classroom",
      "Classroom with rows of student desks"
    ]
  }
}
```

### Generated Queries

**Query Example**:
```json
{
  "id": "q_blip_school_01",
  "category": "blip_caption",
  "difficulty": "medium",
  "question": "What's happening at school? Describe based on: Students sitting at desks in a classroom with a teacher standing at the front...",
  "ground_truth_answer": "At school around 2018-03-08T11:10: Students sitting at desks in a classroom with a teacher standing at the front.",
  "ground_truth_frame_ids": ["school_2018-03-10T11:56:05_834c2e2a", "school_2018-03-10T11:56:10_abc456ef"],
  "captions": [
    "Students sitting at desks in a classroom with a teacher standing at the front",
    "Multiple students working at their desks during class",
    "Classroom scene with teacher and students"
  ],
  "ground_truth": {
    "supporting_frame_ids": ["school_2018-03-10T11:56:05_834c2e2a", "school_2018-03-10T11:56:10_abc456ef"],
    "expected_answer_keywords": ["students", "classroom", "sitting", "desks", "teacher"]
  }
}
```

## Characteristics Extraction

BLIP's `extract_characteristics()` method analyzes captions for:

### 1. Keywords
Extracts important nouns and verbs, filters stop words
```python
caption = "Students sitting at desks in a classroom with a teacher"
keywords = captioner.extract_characteristics(caption)['keywords']
# → ['students', 'sitting', 'desks', 'classroom', 'teacher']
```

### 2. People Detection
Checks for person-related keywords
```python
people_keywords = {
    "person", "people", "man", "woman", "child", "student",
    "doctor", "nurse", "teacher", "patient", "staff", "worker"
}
has_people = any(kw in caption.lower() for kw in people_keywords)
```

### 3. Anomaly Indicators
Detects unusual activities from captions
```python
anomaly_keywords = {
    "falling", "lying", "injured", "attack", "fight",
    "accident", "unusual", "strange", "fire", "smoke",
    "crowd", "rushing", "collision"
}
has_anomalies = any(kw in caption.lower() for kw in anomaly_keywords)
```

## Camera Profile Structure

BLIP analysis builds profiles with:
- **location_type**: Inferred from keywords (hospital, school, bus, etc.)
- **frame_count**: Total frames from this camera
- **captioned_frames**: Frames successfully captioned
- **people_ratio**: Percentage of frames with people
- **anomaly_ratio**: Percentage of frames with anomaly indicators
- **top_keywords**: Most frequent keywords across captions
- **sample_captions**: Example captions from this camera

## Performance Considerations

### Speed
- Per-frame captioning: ~100-200ms on GPU, ~500ms on CPU
- Full dataset (2,690 frames): ~30-50 minutes on GPU, 2-3 hours on CPU

### Memory
- BLIP model: ~1.5GB GPU memory
- Batch processing: Recommended for large datasets

### Quality
- Model: `Salesforce/blip-image-captioning-base` (8M parameters)
- Alternative: `Salesforce/blip-image-captioning-large` (14M parameters, slower but more accurate)

## Troubleshooting

### Issue: Out of Memory
```python
# Use smaller model
captioner = BLIPCaptioningService(
    model_name="Salesforce/blip-image-captioning-base"
)

# Or process in smaller batches
for frame in frames:
    captioner.caption_file(frame_path)
    # Process each one individually
```

### Issue: Slow Captioning
```python
# Check device
captioner.device  # Should be 'cuda' if GPU available

# Use batch processing for better throughput
# Current implementation processes one at a time
# Can be optimized with batching
```

### Issue: Poor Caption Quality
Try longer captions:
```python
caption = captioner.caption_image(image, max_length=100)
```

## Integration with Benchmark Pipeline

The BLIP-based benchmark generation is a 3-step process:

```
┌─────────────────────────────────┐
│   ChromaDB (all frames)         │
└──────────────────┬──────────────┘
                   │
                   ▼
┌─────────────────────────────────┐
│  BLIPFrameCaptioner             │
│  - Generate captions            │
│  - Extract keywords             │
│  - Build profiles               │
└──────────────────┬──────────────┘
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
  ┌──────────────┐    ┌──────────────┐
  │ frame_       │    │ camera_      │
  │ captions.json│    │ profiles...  │
  └──────────────┘    │ blip.json    │
                      └──────────────┘
                           │
                           ▼
              ┌─────────────────────────────┐
              │  BLIPBenchmarkGenerator     │
              │  - Create test queries      │
              │  - Use captions for Q&A     │
              └──────────────┬──────────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ test_queries_    │
                    │ blip.json        │
                    └──────────────────┘
```

## Next Steps

1. **Run captioning**:
   ```bash
   python benchmarks/generator_blip.py
   ```

2. **Inspect results**:
   ```bash
   python -c "import json; d=json.load(open('data/benchmarks/camera_profiles_blip.json')); print(json.dumps(d, indent=2))"
   ```

3. **Evaluate queries**:
   ```bash
   python benchmark_evaluate.py --queries data/benchmarks/test_queries_blip.json
   ```

4. **Compare results**:
   - Original queries vs BLIP queries
   - Object-based vs Caption-based profiles
   - Metric improvements

## References

- **BLIP Paper**: [BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation](https://arxiv.org/abs/2201.12086)
- **Model Card**: [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)
- **Documentation**: [HuggingFace Transformers](https://huggingface.co/docs/transformers/tasks/image_captioning)

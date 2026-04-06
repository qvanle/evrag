# Quick Start Guide - BLIP Benchmark Generation

## TL;DR

```bash
# 1. Generate captions for all frames (30-50 min on GPU)
python benchmarks/generator_blip.py

# 2. Inspect results
python -c "import json; print(json.dumps(json.load(open('data/benchmarks/camera_profiles_blip.json')), indent=2))"

# 3. Evaluate with new queries
python benchmark_evaluate.py --queries data/benchmarks/test_queries_blip.json
```

## What You Get

After running `generator_blip.py`:

```
✓ frame_captions.json (2,690 captions)
  └─ "hospital_2018-03-08T10:05:30": "A patient lying on hospital bed with medical equipment"

✓ camera_profiles_blip.json (camera analysis)
  └─ hospital: {
       "location_type": "hospital",
       "people_ratio": 0.65,
       "top_keywords": ["patient", "bed", "medical", "doctor", "staff"],
       "sample_captions": [...]
     }

✓ test_queries_blip.json (45 diverse queries)
  └─ "What's happening at hospital? Describe based on: A patient lying..."
```

## Files Created

| File | Size | Contents |
|------|------|----------|
| `src/services/blip_captioning.py` | ~5KB | BLIP service |
| `benchmarks/generator_blip.py` | ~15KB | Caption + query generator |
| `BLIP_USAGE_GUIDE.md` | ~20KB | Full documentation |
| `PROJECT_STRUCTURE.md` | ~15KB | Architecture guide |
| `REFACTORING_PLAN.md` | ~5KB | Why we restructured |

## Directories Created

```
src/
├── core/              (__init__.py)
├── services/          (__init__.py, blip_captioning.py)
├── pipelines/         (__init__.py)
└── utils/             (__init__.py)

benchmarks/            (__init__.py, generator_blip.py)
scripts/               (prepared, __init__.py not created)
tests/                 (__init__.py)
config/                (prepared)
docs/                  (prepared)
```

## Key Features

### ✨ BLIP Captioning Service
```python
from src.services.blip_captioning import BLIPCaptioningService

captioner = BLIPCaptioningService()

# Generate caption
caption = captioner.caption_image(pil_image)

# Extract characteristics
chars = captioner.extract_characteristics(caption)
# → has_people, has_anomaly_indicators, keywords
```

### 📊 Camera Profiles from Captions

Instead of generic "chair, person, table" - get semantic understanding:
- What type of location is it? (hospital, school, bus, etc.)
- What percentage of frames have people?
- What activities are happening?
- What are anomaly indicators?

### 🎯 Natural Benchmark Queries

Old: "Describe the scene from camera school"
New: "What classroom activities are happening at school? Describe based on: Students sitting at desks in a classroom with a teacher at the front..."

## Performance

| Hardware | Time | Notes |
|----------|------|-------|
| GPU (CUDA) | 30-50 min | ~2-3 frames/sec |
| GPU (MPS/Apple) | 1-2 hours | Variable performance |
| CPU | 2-3 hours | Not recommended |

## Space Requirements

- BLIP model: ~1.5GB RAM during execution
- Output files: ~10-50MB for all captions + profiles
- Vector DB: Already exists

## Troubleshooting

### "ModuleNotFoundError: No module named 'src'"

Solution: Run from project root
```bash
cd /Users/qvanle/projects/personal/rag/full_from_scratch
python benchmarks/generator_blip.py
```

### "CUDA out of memory"

Solution: Use CPU
```bash
# Edit src/services/blip_captioning.py
# Change: torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# To: 'cpu'
```

### "Model download failed"

Solution: Pre-download model
```bash
python << 'EOF'
from transformers import BlipProcessor, BlipForConditionalGeneration
BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
EOF
```

## What's New vs Old

### Problem: Repetitive Queries
**Before**: 
- 20 identical "Describe the scene" queries per camera
- Generic keywords: "scene", "camera", "objects"

**After**:
- 5 unique queries per camera
- Semantic keywords from captions
- Activity-aware questions

### Example Comparison

**Old Query**:
```json
{
  "question": "Describe the scene from camera school",
  "keywords": ["scene", "camera", "objects"]
}
```

**New Query (BLIP)**:
```json
{
  "question": "What classroom activities are happening at school?",
  "keywords": ["students", "classroom", "sitting", "desks", "teacher"],
  "caption": "Students sitting at desks in a classroom with a teacher standing at the front"
}
```

## Usage Tips

### 1. Monitor Progress
```bash
# In another terminal, watch the logs
tail -f /var/log/generator_blip.log
```

### 2. Partial Generation
If interrupted, restart from where it left off:
```python
# Only captions missing frames
existing_captions = json.load(open('data/benchmarks/frame_captions.json'))
remaining_frames = [f for f in all_frames if f['id'] not in existing_captions]
```

### 3. Compare Results
```bash
# Compare old vs new metrics
python << 'EOF'
import json

old = json.load(open('data/benchmarks/test_queries.json'))
new = json.load(open('data/benchmarks/test_queries_blip.json'))

print(f"Old: {len(old)} queries, mostly repetitive")
print(f"New: {len(new)} queries, diverse & characteristic-aware")

# Check keyword diversity
old_keywords = set()
for q in old:
    old_keywords.update(q.get('ground_truth', {}).get('expected_answer_keywords', []))

new_keywords = set()
for q in new:
    new_keywords.update(q.get('ground_truth', {}).get('expected_answer_keywords', []))

print(f"\nKeyword diversity:")
print(f"Old: {len(old_keywords)} unique keywords")
print(f"New: {len(new_keywords)} unique keywords")
print(f"Improvement: +{len(new_keywords) - len(old_keywords)} new keywords")
EOF
```

## Next: Evaluation

Once captions are generated:

```bash
# Evaluate with BLIP queries
python benchmark_evaluate.py --queries data/benchmarks/test_queries_blip.json

# Compare with original
python benchmark_evaluate.py --queries data/benchmarks/test_queries.json

# See the difference in metrics!
```

## Documentation

- **Full Details**: `BLIP_USAGE_GUIDE.md`
- **Architecture**: `PROJECT_STRUCTURE.md`
- **Design**: `REFACTORING_PLAN.md`
- **This**: `QUICK_START.md`

---

**Ready?** Run: `python benchmarks/generator_blip.py`

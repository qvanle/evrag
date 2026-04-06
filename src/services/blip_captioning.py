"""BLIP-based image captioning service for frame understanding."""
import logging
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

logger = logging.getLogger(__name__)


class BLIPCaptioningService:
    """Generate captions for images using BLIP model.

    BLIP (Bootstrapping Language-Image Pre-training) is a vision-language model
    that generates descriptive captions for images, capturing:
    - Objects and their attributes
    - Actions and interactions
    - Scene context and setting
    - Spatial relationships
    """

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base"):
        """Initialize BLIP captioning service.

        Args:
            model_name: HuggingFace model identifier
        """
        self.model_name = model_name
        self.device = self._get_device()
        self.processor = None
        self.model = None
        self._load_model()

    def _get_device(self) -> str:
        """Detect available device."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _load_model(self):
        """Load BLIP model and processor."""
        try:
            logger.info(f"Loading BLIP model: {self.model_name}")
            self.processor = BlipProcessor.from_pretrained(self.model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(
                self.model_name, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"✓ BLIP model loaded on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load BLIP model: {e}")
            raise

    def caption_image(self, image: Image.Image, max_length: int = 50) -> str:
        """Generate caption for an image.

        Args:
            image: PIL Image object
            max_length: Maximum caption length

        Returns:
            Caption string
        """
        try:
            inputs = self.processor(image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=3,  # Beam search for better quality
                    top_p=0.9,
                    temperature=0.7,
                )

            caption = self.processor.decode(out[0], skip_special_tokens=True)
            return caption
        except Exception as e:
            logger.error(f"Failed to generate caption: {e}")
            return ""

    def caption_file(self, image_path: str) -> str:
        """Generate caption for an image file.

        Args:
            image_path: Path to image file

        Returns:
            Caption string
        """
        try:
            image = Image.open(image_path).convert("RGB")
            return self.caption_image(image)
        except Exception as e:
            logger.error(f"Failed to open image {image_path}: {e}")
            return ""

    def extract_characteristics(self, caption: str) -> dict:
        """Extract semantic characteristics from caption.

        Parses caption to identify:
        - Objects present
        - Actions/events
        - Attributes
        - Scene description

        Args:
            caption: Generated caption text

        Returns:
            Dict with extracted characteristics
        """
        return {
            "full_caption": caption,
            "keywords": self._extract_keywords(caption),
            "has_people": self._contains_people(caption),
            "has_anomaly_indicators": self._contains_anomaly_indicators(caption),
        }

    def _extract_keywords(self, caption: str, top_n: int = 5) -> list:
        """Extract important keywords from caption."""
        # Common words to exclude
        stop_words = {
            "a", "an", "the", "is", "are", "in", "on", "at", "to", "of", "and", "or",
            "with", "by", "for", "as", "from", "that", "this", "it", "be", "have"
        }

        words = caption.lower().split()
        keywords = [w for w in words if len(w) > 3 and w not in stop_words]
        return list(dict.fromkeys(keywords))[:top_n]  # Remove duplicates, limit to top_n

    def _contains_people(self, caption: str) -> bool:
        """Check if caption mentions people."""
        people_keywords = {"person", "people", "man", "woman", "child", "student", "doctor",
                          "nurse", "teacher", "patient", "staff", "worker", "employee"}
        caption_lower = caption.lower()
        return any(keyword in caption_lower for keyword in people_keywords)

    def _contains_anomaly_indicators(self, caption: str) -> bool:
        """Check if caption contains anomaly indicators."""
        anomaly_keywords = {
            "falling", "lying", "injured", "attack", "fight", "accident",
            "unusual", "strange", "odd", "broken", "fire", "smoke", "damage",
            "crowd", "gathering", "rushing", "fleeing", "collision"
        }
        caption_lower = caption.lower()
        return any(keyword in caption_lower for keyword in anomaly_keywords)

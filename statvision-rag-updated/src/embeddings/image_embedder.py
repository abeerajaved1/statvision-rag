"""Image embedding using CLIP (HuggingFace Transformers)."""
import logging
from pathlib import Path
from typing import List, Union, Optional

from src.config import Config

logger = logging.getLogger(__name__)


class ImageEmbedder:
    """Embed images into vector space using CLIP."""

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or Config.IMAGE_EMBED_MODEL
        self.device = device or Config.IMAGE_EMBED_DEVICE
        self._model = None
        self._processor = None

    def _load(self):
        """Lazy load CLIP model and processor."""
        if self._model is None:
            from transformers import CLIPModel, CLIPProcessor
            logger.info("Loading image embedder: %s", self.model_name)
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name).to(self.device)
            self._model.eval()
        return self._model, self._processor

    def embed(self, image_path: Union[str, Path]) -> List[float]:
        """Embed a single image and return vector as list."""
        import torch
        from PIL import Image

        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        model, processor = self._load()

        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(self.device)

        # Get image features - CORRECT WAY for transformers CLIP
        with torch.no_grad():
            # Method 1: Use vision_model directly
            vision_outputs = model.vision_model(**inputs)
            # vision_outputs.last_hidden_state is the full sequence
            # vision_outputs.pooler_output is the pooled [CLS] token
            image_features = vision_outputs.pooler_output

            # Project to shared embedding space
            image_features = model.visual_projection(image_features)

        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Convert to list
        return image_features.squeeze().cpu().tolist()

    def embed_batch(self, image_paths: List[Union[str, Path]]) -> List[List[float]]:
        """Embed multiple images."""
        return [self.embed(p) for p in image_paths]
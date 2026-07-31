"""Vision LLM-based graph analysis and description."""
import logging
import base64
from pathlib import Path
from typing import Optional

import ollama

from src.config import Config

logger = logging.getLogger(__name__)


class GraphAnalyzer:
    """Analyzes statistical graphs using a local vision model."""

    SYSTEM_PROMPT = """You are a statistical graph analysis expert. Describe the given image concisely.
Focus on:
1. Graph type (bar chart, line graph, scatter plot, histogram, etc.)
2. Axes labels and units
3. Overall trend or pattern
4. Key data points, peaks, outliers
5. Statistical conclusion if apparent
Be precise. Do not hallucinate data not visible in the image."""

    def __init__(
        self,
        model: str = None,
        base_url: str = None,
        timeout: int = None
    ):
        self.model = model or Config.OLLAMA_VISION_MODEL
        self.base_url = base_url or Config.OLLAMA_BASE_URL
        self.timeout = timeout or Config.OLLAMA_TIMEOUT
        self.client = ollama.Client(host=self.base_url)

    def describe(self, image_path: Path) -> Optional[str]:
        """Generate a textual description of a graph image."""
        image_path = Path(image_path)
        if not image_path.exists():
            logger.error("Image not found: %s", image_path)
            return None

        try:
            with open(image_path, "rb") as f:
                image_b64 = base64.b64encode(f.read()).decode("utf-8")

            logger.info("Analyzing graph: %s", image_path.name)
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": "Describe this statistical graph in detail.",
                        "images": [image_b64]
                    }
                ],
                options={"temperature": 0.2, "num_predict": 512}
            )
            description = response["message"]["content"].strip()
            logger.debug("Graph description: %s...", description[:100])
            return description
        except Exception as e:
            logger.error("Graph analysis failed for %s: %s", image_path.name, e)
            return None

    def batch_describe(self, image_paths: list) -> dict:
        """Describe multiple images. Returns {path: description}."""
        results = {}
        for path in image_paths:
            results[str(path)] = self.describe(path)
        return results

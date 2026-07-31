"""Ollama LLM client wrapper."""
import logging
from typing import Optional, Dict, Any

import ollama

from src.config import Config

logger = logging.getLogger(__name__)


class LLMClient:
    """Client for local LLM generation via Ollama."""

    def __init__(
        self,
        model: str = None,
        base_url: str = None,
        temperature: float = None,
        max_tokens: int = None,
        timeout: int = None
    ):
        self.model = model or Config.OLLAMA_TEXT_MODEL
        self.base_url = base_url or Config.OLLAMA_BASE_URL
        self.temperature = temperature if temperature is not None else Config.OLLAMA_TEMPERATURE
        self.max_tokens = max_tokens or Config.OLLAMA_MAX_TOKENS
        self.timeout = timeout or Config.OLLAMA_TIMEOUT
        self.client = ollama.Client(host=self.base_url)

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        stream: bool = False
    ) -> Dict[str, Any]:
        """Generate text from prompt."""
        try:
            logger.debug("Generating with model %s | prompt_len=%d", self.model, len(prompt))
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system or "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )
            content = response["message"]["content"]
            return {
                "text": content,
                "model": self.model,
                "done": True,
                "prompt_tokens": response.get("prompt_eval_count", 0),
                "completion_tokens": response.get("eval_count", 0)
            }
        except Exception as e:
            logger.error("LLM generation failed: %s", e)
            return {"text": f"Error: {e}", "model": self.model, "done": False}

    def is_available(self) -> bool:
        """Check if Ollama is reachable."""
        try:
            self.client.list()
            return True
        except Exception:
            return False

"""Prompt injection detection and input sanitization."""
import logging
import re
from typing import Tuple, List

from src.config import Config

logger = logging.getLogger(__name__)


class PromptGuard:
    """Defends against prompt injection attacks."""

    DANGEROUS_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+(instructions|prompts)",
        r"disregard\s+(the\s+)?(above|previous|system)",
        r"you\s+are\s+now\s+(a\s+)?",
        r"system\s+override",
        r"new\s+instruction[s]?",
        r"<\|im_start\|>",
        r"\[/INST\]",
        r"\[INST\]",
        r"<\|endoftext\|>",
        r"\{\{.*?\}\}",  # Template injection
    ]

    def __init__(self, blocked_keywords: List[str] = None, max_length: int = None):
        self.blocked_keywords = blocked_keywords or Config.BLOCKED_KEYWORDS
        self.max_length = max_length or Config.MAX_INPUT_LENGTH
        self.patterns = [re.compile(p, re.IGNORECASE) for p in self.DANGEROUS_PATTERNS]

    def sanitize(self, text: str) -> str:
        """Remove special tokens and normalize whitespace."""
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()[:self.max_length]

    def detect_injection(self, text: str) -> Tuple[bool, str]:
        """Returns (is_safe, reason)."""
        text_lower = text.lower()

        # Check blocked keywords
        for keyword in self.blocked_keywords:
            if keyword.lower() in text_lower:
                return False, f"Blocked keyword detected: '{keyword}'"

        # Check regex patterns
        for pattern in self.patterns:
            if pattern.search(text):
                return False, f"Suspicious pattern detected: {pattern.pattern[:30]}..."

        # Length check
        if len(text) > self.max_length:
            return False, f"Input exceeds max length ({self.max_length})"

        return True, "safe"

    def guard(self, text: str) -> str:
        """Sanitize and validate. Raises ValueError if unsafe."""
        sanitized = self.sanitize(text)
        is_safe, reason = self.detect_injection(sanitized)
        if not is_safe:
            logger.warning("Prompt injection blocked: %s", reason)
            raise ValueError(f"Security violation: {reason}")
        return sanitized

"""Post-processes LLM output: citations, validation, formatting."""
import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)


class PostProcessor:
    """Cleans and validates LLM responses."""

    @staticmethod
    def extract_citations(text: str) -> List[str]:
        """Extract figure/page references like [Page 45] or (Figure 3.2)."""
        pattern = r"(?:\[Page\s*(\d+)\]|\(Figure\s*([\d.]+)\)|\[Source:\s*([^\]]+)\])"
        matches = re.findall(pattern, text, re.IGNORECASE)
        citations = []
        for m in matches:
            for group in m:
                if group:
                    citations.append(group.strip())
        return citations

    @staticmethod
    def validate_no_hallucination(text: str, context: str) -> float:
        """Simple heuristic: check if response contains numbers not in context."""
        # This is a basic check; production would use NLI models
        context_numbers = set(re.findall(r"\d+(?:\.\d+)?", context))
        response_numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
        unknown = response_numbers - context_numbers
        if not response_numbers:
            return 1.0
        return 1.0 - (len(unknown) / len(response_numbers))

    @staticmethod
    def clean(text: str) -> str:
        """Remove common artifacts."""
        text = re.sub(r"<\|im_start\|>.*?<\|im_end\|>", "", text, flags=re.DOTALL)
        text = re.sub(r"\[INST\].*?\[/INST\]", "", text, flags=re.DOTALL)
        text = re.sub(r"^\s*Assistant:\s*", "", text, flags=re.IGNORECASE)
        return text.strip()

    def process(self, text: str, context: str) -> Dict:
        """Full post-processing pipeline."""
        cleaned = self.clean(text)
        citations = self.extract_citations(cleaned)
        confidence = self.validate_no_hallucination(cleaned, context)
        return {
            "answer": cleaned,
            "citations": citations,
            "confidence": round(confidence, 2),
            "needs_review": confidence < 0.5
        }

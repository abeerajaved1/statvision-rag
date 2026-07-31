"""Unit tests for generation pipeline."""
import pytest
from src.generation.post_processor import PostProcessor
from src.generation.prompt_builder import PromptBuilder


class TestPostProcessor:
    def test_extract_citations(self):
        pp = PostProcessor()
        text = "According to [Page 45] and (Figure 3.2), the data shows growth."
        citations = pp.extract_citations(text)
        assert "45" in citations or "3.2" in citations

    def test_clean_removes_artifacts(self):
        pp = PostProcessor()
        dirty = "<|im_start|>system\nYou are helpful<|im_end|>\nHello"
        clean = pp.clean(dirty)
        assert "<|im_start|>" not in clean

    def test_process_returns_dict(self):
        pp = PostProcessor()
        result = pp.process("Answer is 42", "Context with 42")
        assert "answer" in result
        assert "citations" in result
        assert "confidence" in result
        assert 0 <= result["confidence"] <= 1

"""Builds prompts from skills.md, templates, and retrieved context."""
import logging
from pathlib import Path
from typing import List, Dict, Optional

from src.config import Config

logger = logging.getLogger(__name__)


class PromptBuilder:
    """Assembles RAG prompts with context window management."""

    def __init__(
        self,
        skills_path: Path = None,
        system_prompt_path: Path = None,
        rag_template_path: Path = None
    ):
        self.skills_path = skills_path or (Config.PROJECT_ROOT / "config" / "skills.md")
        self.system_prompt_path = system_prompt_path or (Config.PROJECT_ROOT / "config" / "prompts" / "system_prompt.txt")
        self.rag_template_path = rag_template_path or (Config.PROJECT_ROOT / "config" / "prompts" / "rag_template.txt")
        self.skills = self._load_file(self.skills_path)
        self.system_prompt = self._load_file(self.system_prompt_path)
        self.rag_template = self._load_file(self.rag_template_path)

    def _load_file(self, path: Path) -> str:
        if path.exists():
            return path.read_text(encoding="utf-8")
        logger.warning("Prompt file not found: %s", path)
        return ""

    def build(
        self,
        query: str,
        context_docs: List[Dict],
        max_context_chars: int = 6000
    ) -> str:
        """Build a RAG prompt with retrieved context."""
        # Assemble context blocks
        context_blocks = []
        total_chars = 0

        for doc in context_docs:
            text = doc.get("text", "")
            meta = doc.get("metadata", {})
            source = meta.get("source", "unknown")
            page = meta.get("page_num", "?")
            modality = meta.get("modality", "text")

            block = f"[Source: {source} | Page: {page} | Modality: {modality}]\n{text}\n"
            if total_chars + len(block) > max_context_chars:
                break
            context_blocks.append(block)
            total_chars += len(block)

        context_str = "\n---\n".join(context_blocks)

        # Fill template
        prompt = self.rag_template.format(
            system_prompt=self.system_prompt,
            skills=self.skills,
            context=context_str,
            query=query
        )
        return prompt

    def build_vision_prompt(self, query: str, image_descriptions: List[str]) -> str:
        """Build prompt when images are part of context."""
        desc_str = "\n".join([f"- {d}" for d in image_descriptions])
        return f"""{self.system_prompt}

Relevant graph descriptions:
{desc_str}

User Question: {query}

Answer based on the graphs described above. Cite figure/page numbers if available."""

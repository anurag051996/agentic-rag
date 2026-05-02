"""
src/evaluation/golden_dataset.py
──────────────────────────────────
Manages the golden Q&A dataset used for RAGAS evaluation.

A golden dataset is a list of records, each containing:
  - question        : the user question
  - ground_truth    : the reference answer (written by a human or expert LLM)
  - ground_truth_context : (optional) list of passages the answer should be based on

The dataset can be hand-crafted, or auto-generated from your documents
using the `generate()` method (LLM-assisted).
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class GoldenSample:
    """One Q&A pair for evaluation."""
    question: str
    ground_truth: str
    ground_truth_contexts: List[str] = field(default_factory=list)  # optional reference passages
    metadata: dict = field(default_factory=dict)


class GoldenDataset:
    """
    Load, save, and optionally auto-generate a golden Q&A evaluation set.

    Usage:
        # Load existing
        ds = GoldenDataset.load("data/golden/golden_dataset.json")

        # Auto-generate from chunks (requires LLM)
        ds = GoldenDataset.generate(chunks, llm_client, n=20)
        ds.save("data/golden/golden_dataset.json")
    """

    def __init__(self, samples: List[GoldenSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(s) for s in self.samples], f, indent=2, ensure_ascii=False)
        logger.info("Saved %d golden samples to %s", len(self.samples), path)

    @classmethod
    def load(cls, path: str) -> "GoldenDataset":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = [GoldenSample(**r) for r in raw]
        logger.info("Loaded %d golden samples from %s", len(samples), path)
        return cls(samples)

    # ── Auto-generation ───────────────────────────────────────────────────

    @classmethod
    def generate(
        cls,
        chunks,
        llm_client,
        n: int = 20,
        seed: int = 42,
    ) -> "GoldenDataset":
        """
        Auto-generate Q&A pairs from document chunks using the LLM.

        Steps:
          1. Sample n chunks randomly.
          2. Ask the LLM to generate a question + answer from each chunk.
          3. Return as a GoldenDataset.

        Args:
            chunks     : List[Chunk] from the ingestion pipeline
            llm_client : LLMClient instance
            n          : number of samples to generate
            seed       : random seed for reproducibility
        """
        import random
        random.seed(seed)

        selected = random.sample(chunks, min(n, len(chunks)))
        samples = []

        logger.info("Generating %d golden Q&A pairs from chunks…", len(selected))

        for i, chunk in enumerate(selected):
            logger.info("Generating sample %d/%d…", i + 1, len(selected))
            try:
                qa = cls._generate_qa(chunk.text, llm_client)
                if qa:
                    samples.append(GoldenSample(
                        question=qa["question"],
                        ground_truth=qa["answer"],
                        ground_truth_contexts=[chunk.text],
                        metadata={"source": chunk.metadata.get("source", ""), "auto_generated": True},
                    ))
            except Exception as e:
                logger.warning("Failed to generate Q&A for chunk %d: %s", i, e)

        logger.info("Generated %d golden samples", len(samples))
        return cls(samples)

    @staticmethod
    def _generate_qa(context: str, llm_client) -> Optional[dict]:
        """Ask the LLM to produce one Q&A pair from a passage. Returns dict or None."""
        system = """You are a dataset creation expert.
Given a passage, generate ONE factual question that can be answered using ONLY that passage,
along with a concise, accurate answer.

Output format (JSON only, no markdown):
{"question": "...", "answer": "..."}"""

        user = f"Passage:\n{context[:1500]}\n\nGenerate question and answer JSON:"

        try:
            raw = llm_client.chat(system=system, user=user, temperature=0.3, max_tokens=256)
            # Strip possible ```json fences
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError as e:
            logger.warning("JSON parse failed for QA generation: %s | raw=%r", e, raw[:100])
            return None

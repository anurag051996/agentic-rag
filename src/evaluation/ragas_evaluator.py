"""
src/evaluation/ragas_evaluator.py
───────────────────────────────────
RAGAS-style evaluation using LLM-as-judge.

Implements four metrics:
  1. Faithfulness      — Is the answer grounded in the retrieved context?
  2. Answer Relevancy  — Does the answer address the question?
  3. Context Recall    — Does the retrieved context cover the ground truth?
  4. Context Precision — Are retrieved chunks actually useful (low noise)?

All metrics return scores in [0, 1]. Higher is better.

Reference:
    Es et al. "RAGAS: Automated Evaluation of Retrieval Augmented Generation." 2023.
    https://arxiv.org/abs/2309.15217
"""

import json
import logging
from dataclasses import dataclass
from typing import List, Optional

from src.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class MetricResult:
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float

    @property
    def mean(self) -> float:
        return (
            self.faithfulness
            + self.answer_relevancy
            + self.context_recall
            + self.context_precision
        ) / 4.0

    def as_dict(self) -> dict:
        return {
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevancy": round(self.answer_relevancy, 4),
            "context_recall": round(self.context_recall, 4),
            "context_precision": round(self.context_precision, 4),
            "mean": round(self.mean, 4),
        }


# ── Prompts ───────────────────────────────────────────────────────────────────

_FAITHFULNESS_PROMPT = """
You are evaluating whether an AI answer is faithful to its source context.
Faithfulness means every factual claim in the answer can be directly traced to the context.

Context:
{context}

Answer:
{answer}

Rate faithfulness from 0.0 (completely unfaithful / hallucinated) to 1.0 (fully grounded).
Return ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}
"""

_RELEVANCY_PROMPT = """
You are evaluating whether an AI answer is relevant to the question asked.

Question: {question}
Answer: {answer}

Rate answer relevancy from 0.0 (completely off-topic) to 1.0 (fully addresses the question).
Return ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}
"""

_CONTEXT_RECALL_PROMPT = """
You are evaluating whether the retrieved context contains the information needed to produce the ground truth answer.

Ground Truth Answer: {ground_truth}
Retrieved Context:
{context}

Rate context recall from 0.0 (context contains nothing useful) to 1.0 (context fully covers the ground truth).
Return ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}
"""

_CONTEXT_PRECISION_PROMPT = """
You are evaluating whether the retrieved context is precise (useful and non-noisy).

Question: {question}
Ground Truth Answer: {ground_truth}
Retrieved Context:
{context}

Rate context precision from 0.0 (all context is irrelevant) to 1.0 (all context is directly useful).
Return ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}
"""


# ── Evaluator ─────────────────────────────────────────────────────────────────

class RAGASEvaluator:
    """
    Evaluates a RAG pipeline response on four RAGAS metrics.

    Usage:
        evaluator = RAGASEvaluator(llm_client)
        result = evaluator.evaluate(
            question="What is BM25?",
            answer="BM25 is a probabilistic ranking function...",
            contexts=["BM25 stands for Best Match 25..."],
            ground_truth="BM25 is a ranking function based on TF-IDF...",
        )
        print(result.as_dict())
    """

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: str = "",
    ) -> MetricResult:
        """
        Compute all four RAGAS metrics for a single Q&A instance.

        Args:
            question     : The user's question
            answer       : The RAG system's generated answer
            contexts     : List of retrieved text passages
            ground_truth : Reference answer (used for recall + precision)
        """
        combined_context = "\n\n---\n\n".join(contexts) if contexts else "(no context retrieved)"

        faithfulness = self._score(_FAITHFULNESS_PROMPT.format(
            context=combined_context[:3000],
            answer=answer,
        ))

        relevancy = self._score(_RELEVANCY_PROMPT.format(
            question=question,
            answer=answer,
        ))

        if ground_truth:
            recall = self._score(_CONTEXT_RECALL_PROMPT.format(
                ground_truth=ground_truth,
                context=combined_context[:3000],
            ))
            precision = self._score(_CONTEXT_PRECISION_PROMPT.format(
                question=question,
                ground_truth=ground_truth,
                context=combined_context[:3000],
            ))
        else:
            logger.warning("No ground truth provided — recall/precision set to 0.")
            recall = precision = 0.0

        return MetricResult(
            faithfulness=faithfulness,
            answer_relevancy=relevancy,
            context_recall=recall,
            context_precision=precision,
        )

    def _score(self, prompt: str) -> float:
        """Call LLM and parse a score from the JSON response."""
        try:
            raw = self.llm.chat(
                system="You are an evaluation judge. Follow the format exactly.",
                user=prompt,
                temperature=0.0,
                max_tokens=128,
            )
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            data = json.loads(raw)
            score = float(data.get("score", 0.0))
            return max(0.0, min(1.0, score))   # clamp to [0, 1]
        except Exception as e:
            logger.error("Scoring failed: %s | raw=%r", e, locals().get("raw", "")[:100])
            return 0.0

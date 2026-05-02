"""
src/agent/query_rewriter.py
────────────────────────────
Rewrites a user question into a more precise retrieval query.

Why: Users ask conversational questions ("tell me about BM25")
but retrievers perform better with keyword-dense queries
("BM25 Okapi probabilistic ranking TF-IDF term frequency").
"""

import logging

from src.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

_SYSTEM = """You are an expert information retrieval specialist.
Your job is to rewrite user questions into precise, keyword-rich search queries
that will retrieve the most relevant documents from a vector + BM25 search engine.

Rules:
- Output ONLY the rewritten query — no explanation, no preamble, no quotes.
- Keep it to 1-2 sentences maximum.
- Include domain-specific terminology and synonyms.
- Remove conversational filler ("tell me about", "what is", "explain").
- Preserve all key concepts from the original question."""

_USER_TEMPLATE = """Original question: {question}

Rewritten retrieval query:"""


class QueryRewriter:
    """
    Rewrites a natural language question into a retrieval-optimised query.

    Usage:
        rewriter = QueryRewriter(llm_client)
        query = rewriter.rewrite("What is BM25 and how does it work?")
        # → "BM25 Okapi probabilistic ranking function term frequency inverse document frequency"
    """

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def rewrite(self, question: str) -> str:
        """Return a retrieval-optimised version of the question."""
        try:
            rewritten = self.llm.chat(
                system=_SYSTEM,
                user=_USER_TEMPLATE.format(question=question),
                temperature=0.0,
                max_tokens=128,
            )
            rewritten = rewritten.strip().strip('"').strip("'")
            logger.debug("Rewrite: %r → %r", question, rewritten)
            return rewritten or question   # fallback: return original if empty
        except Exception as e:
            logger.error("Query rewrite failed: %s — returning original", e)
            return question

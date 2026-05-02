"""
src/retrieval/hybrid_retriever.py
───────────────────────────────────
Combines VectorStore + BM25 via Reciprocal Rank Fusion.
"""

import logging
from typing import List, Dict

from config.settings import settings
from src.retrieval.vector_store import VectorStore, SearchResult
from src.retrieval.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25: BM25Retriever, rrf_k: int | None = None):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.rrf_k = rrf_k or settings.rrf_k

    def retrieve(
        self,
        query: str,
        top_k_vector: int | None = None,
        top_k_bm25: int | None = None,
        top_k_final: int | None = None,
    ) -> List[SearchResult]:
        top_k_final = top_k_final or settings.top_k_final

        vec = self.vector_store.search(query, top_k=top_k_vector or settings.top_k_vector)

        if not self.bm25.is_ready:
            logger.warning("BM25 not ready — using vector results only.")
            return vec[:top_k_final]

        bm = self.bm25.search(query, top_k=top_k_bm25 or settings.top_k_bm25)
        return self._rrf([vec, bm], top_k=top_k_final)

    def _rrf(self, lists: List[List[SearchResult]], top_k: int) -> List[SearchResult]:
        scores: Dict[str, float] = {}
        lookup: Dict[str, SearchResult] = {}
        for ranked in lists:
            for rank, r in enumerate(ranked, start=1):
                key = r.text[:200]
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
                lookup.setdefault(key, r)

        for key, r in lookup.items():
            r.score = scores[key]
            r.metadata["rrf_score"] = round(scores[key], 6)

        return [lookup[k] for k in sorted(scores, key=scores.__getitem__, reverse=True)][:top_k]

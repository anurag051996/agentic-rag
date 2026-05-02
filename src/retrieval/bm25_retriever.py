"""
src/retrieval/bm25_retriever.py
────────────────────────────────
rank-bm25 sparse retriever with pickle persistence.
"""

import logging
import pickle
import string
from pathlib import Path
from typing import List

from rank_bm25 import BM25Okapi

from config.settings import settings
from src.ingestion.chunker import Chunk
from src.retrieval.vector_store import SearchResult

logger = logging.getLogger(__name__)
_CACHE = Path(".bm25_index.pkl")


class BM25Retriever:
    def __init__(self):
        self._chunks: List[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: List[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build BM25 index from empty chunk list.")
        self._chunks = chunks
        self._bm25 = BM25Okapi([self._tokenize(c.text) for c in chunks])
        logger.info("BM25 index built: %d chunks", len(chunks))
        self._save()

    def search(self, query: str, top_k: int | None = None) -> List[SearchResult]:
        if not self._bm25:
            raise RuntimeError("BM25 index not built. Call build() first.")
        top_k = top_k or settings.top_k_bm25
        scores = self._bm25.get_scores(self._tokenize(query))
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            SearchResult(
                chunk_id=self._chunks[idx].chunk_id,
                text=self._chunks[idx].text,
                score=float(scores[idx]),
                metadata={**self._chunks[idx].metadata, "bm25_rank": rank + 1},
            )
            for rank, idx in enumerate(indices)
        ]

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().translate(str.maketrans("", "", string.punctuation)).split()

    def _save(self, path: Path = _CACHE) -> None:
        with open(path, "wb") as f:
            pickle.dump({"chunks": self._chunks, "bm25": self._bm25}, f)

    def load(self, path: Path = _CACHE) -> bool:
        if not path.exists():
            return False
        try:
            data = pickle.load(open(path, "rb"))
            self._chunks, self._bm25 = data["chunks"], data["bm25"]
            logger.info("BM25 loaded: %d chunks", len(self._chunks))
            return True
        except Exception as e:
            logger.error("BM25 load failed: %s", e)
            return False

    @property
    def is_ready(self) -> bool:
        return self._bm25 is not None

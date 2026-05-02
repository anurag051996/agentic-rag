"""
src/retrieval/vector_store.py
──────────────────────────────
ChromaDB-backed persistent vector store.
"""

import logging
from dataclasses import dataclass, field
from typing import List

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings
from src.ingestion.chunker import Chunk
from src.ingestion.embedder import Embedder

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    chunk_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


class VectorStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB '%s': %d docs", settings.chroma_collection, self.collection.count())

    def add_chunks(self, chunks: List[Chunk], batch_size: int = 100) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self.embedder.embed([c.text for c in batch], show_progress=True),
                metadatas=[c.metadata for c in batch],
            )
        logger.info("VectorStore: %d total docs", self.collection.count())

    def search(self, query: str, top_k: int | None = None) -> List[SearchResult]:
        top_k = top_k or settings.top_k_vector
        n = min(top_k, self.collection.count() or 1)
        results = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(
                chunk_id=str(meta.get("chunk_index", i)),
                text=doc,
                score=1.0 - dist,
                metadata=meta,
            )
            for i, (doc, meta, dist) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ))
        ]

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(settings.chroma_collection)
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

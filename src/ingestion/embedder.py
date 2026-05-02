"""
src/ingestion/embedder.py
──────────────────────────
HuggingFace sentence-transformers wrapper with L2 normalisation.
"""

import logging
from typing import List

from sentence_transformers import SentenceTransformer
from config.settings import settings

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str | None = None):
        model_name = model_name or settings.embedding_model
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str], show_progress: bool = False) -> List[List[float]]:
        if not texts:
            return []
        return self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

    def embed_query(self, query: str) -> List[float]:
        return self.embed([query])[0]

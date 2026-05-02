"""
src/ingestion/chunker.py
─────────────────────────
Recursive character splitter with configurable size + overlap.
"""

import logging
from dataclasses import dataclass, field
from typing import List

from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)


class RecursiveChunker:
    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, documents: List[Document]) -> List[Chunk]:
        all_chunks = []
        for doc in documents:
            for i, text in enumerate(self._split_text(doc.page_content)):
                all_chunks.append(Chunk(
                    chunk_id=f"{doc.metadata.get('source', 'doc')}::chunk_{i}",
                    text=text,
                    metadata={**doc.metadata, "chunk_index": i},
                ))
        logger.info("Created %d chunks from %d documents", len(all_chunks), len(documents))
        return all_chunks

    def _split_text(self, text: str) -> List[str]:
        return self._recursive_split(text, self.SEPARATORS)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        sep = separators[0] if separators else ""
        remaining = separators[1:]
        if not sep or sep not in text:
            return self._hard_split(text)
        parts = text.split(sep)
        chunks, current = [], ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                if len(part) > self.chunk_size and remaining:
                    chunks.extend(self._recursive_split(part, remaining))
                    current = ""
                else:
                    current = part
        if current.strip():
            chunks.append(current.strip())
        return self._add_overlap(chunks)

    def _hard_split(self, text: str) -> List[str]:
        chunks, start = [], 0
        while start < len(text):
            chunks.append(text[start:start + self.chunk_size].strip())
            start += self.chunk_size - self.overlap
        return [c for c in chunks if c]

    def _add_overlap(self, chunks: List[str]) -> List[str]:
        if len(chunks) <= 1:
            return chunks
        result = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-self.overlap:] if self.overlap else ""
            result.append((tail + " " + chunks[i]).strip())
        return result

"""
src/ingestion/document_loader.py
─────────────────────────────────
Loads .txt, .md, .pdf, .docx from a directory (recursive).
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


class DocumentLoader:
    SUPPORTED = {".txt", ".md", ".pdf", ".docx"}

    def __init__(self, docs_dir: str):
        self.docs_dir = Path(docs_dir)
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Not found: {docs_dir}")

    def load(self) -> List[Document]:
        docs = []
        for path in self.docs_dir.rglob("*"):
            if path.suffix.lower() not in self.SUPPORTED:
                continue
            try:
                loaded = self._load_file(path)
                docs.extend(loaded)
                logger.info("Loaded %d page(s) from %s", len(loaded), path.name)
            except Exception as e:
                logger.error("Skipping %s: %s", path, e)
        logger.info("Total documents loaded: %d", len(docs))
        return docs

    def _load_file(self, path: Path) -> List[Document]:
        ext = path.suffix.lower()
        if ext in {".txt", ".md"}:
            return [Document(
                page_content=path.read_text(encoding="utf-8", errors="ignore"),
                metadata={"source": str(path), "file_type": ext},
            )]
        elif ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            return [
                Document(
                    page_content=page.extract_text() or "",
                    metadata={"source": str(path), "page": i + 1, "file_type": ".pdf"},
                )
                for i, page in enumerate(reader.pages)
                if (page.extract_text() or "").strip()
            ]
        elif ext == ".docx":
            import docx
            doc = docx.Document(str(path))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            return [Document(page_content=text, metadata={"source": str(path), "file_type": ".docx"})]
        return []

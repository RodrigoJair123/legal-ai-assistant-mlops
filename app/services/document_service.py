from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from pypdf import PdfReader

from app.config import Settings, get_settings
from app.models.domain import DocumentChunk, ProcessedDocument
from app.utils.text import chunk_text, clean_text

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def extract_text_from_pdf(self, file_path: Path) -> str:
        file_path = Path(file_path)
        if file_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported.")
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        reader = PdfReader(str(file_path))
        pages: list[str] = []
        for index, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(f"[Página {index}]\n{page_text.strip()}")

        text = clean_text("\n\n".join(pages))
        if not text:
            raise ValueError("The PDF does not contain extractable text.")
        logger.info("Extracted %s characters from %s", len(text), file_path.name)
        return text

    def process_pdf(self, file_path: Path, filename: str | None = None) -> ProcessedDocument:
        text = self.extract_text_from_pdf(file_path)
        document_id = self._build_document_id(filename or file_path.name, text)
        raw_chunks = chunk_text(text, self.settings.chunk_size, self.settings.chunk_overlap)
        chunks = [
            DocumentChunk(
                document_id=document_id,
                chunk_id=f"{document_id}-{index:04d}",
                text=chunk,
                metadata={
                    "filename": filename or file_path.name,
                    "chunk_index": index,
                    "source": str(file_path),
                },
            )
            for index, chunk in enumerate(raw_chunks, start=1)
        ]

        processed_path = self.settings.processed_data_dir / f"{document_id}.txt"
        processed_path.write_text(text, encoding="utf-8")
        logger.info(
            "Processed document %s with %s chunks", document_id, len(chunks)
        )
        return ProcessedDocument(
            document_id=document_id,
            filename=filename or file_path.name,
            text=text,
            chunks=chunks,
        )

    def save_upload(self, filename: str, content: bytes) -> Path:
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF uploads are accepted.")
        safe_name = Path(filename).name.replace(" ", "_")
        digest = hashlib.sha256(content).hexdigest()[:12]
        target = self.settings.raw_data_dir / f"{digest}_{safe_name}"
        target.write_bytes(content)
        logger.info("Saved uploaded document to %s", target)
        return target

    @staticmethod
    def _build_document_id(filename: str, text: str) -> str:
        digest = hashlib.sha256(f"{filename}\n{text}".encode("utf-8")).hexdigest()
        return digest[:16]


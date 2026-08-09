from __future__ import annotations

from pathlib import Path

import pytest

from app.services.document_service import DocumentService
from app.utils.text import chunk_text


def test_pdf_text_extraction(sample_pdf: Path, test_settings) -> None:
    service = DocumentService(test_settings)
    text = service.extract_text_from_pdf(sample_pdf)

    assert "CONTRATO DE PRUEBA" in text
    assert "S/ 12,000" in text


def test_chunking_uses_overlap() -> None:
    text = " ".join(f"clausula {index}" for index in range(120))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(len(chunk) <= 130 for chunk in chunks)


def test_invalid_file_is_rejected(tmp_path: Path, test_settings) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_text("not a pdf", encoding="utf-8")

    service = DocumentService(test_settings)
    with pytest.raises(ValueError, match="Only PDF"):
        service.extract_text_from_pdf(file_path)


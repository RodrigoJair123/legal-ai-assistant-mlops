from __future__ import annotations

from pathlib import Path

from app.services.rag_service import RAGService


def test_rag_retrieval_and_answer(sample_pdf: Path, test_settings) -> None:
    service = RAGService(test_settings)
    document = service.ingest_pdf(sample_pdf)

    answer, sources, latency = service.ask(
        document.document_id,
        "¿Cuál es el monto total pactado?",
    )

    assert "S/ 12,000" in answer
    assert sources
    assert latency >= 0


def test_summary_returns_sources(sample_pdf: Path, test_settings) -> None:
    service = RAGService(test_settings)
    document = service.ingest_pdf(sample_pdf)

    summary, sources = service.summarize(document.document_id)

    assert "contrato" in summary.lower()
    assert sources


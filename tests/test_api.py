from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services.rag_service import get_rag_service


def test_health_endpoint() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_rejects_invalid_file() -> None:
    client = TestClient(app)

    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400


def test_upload_and_ask_endpoint(sample_pdf: Path) -> None:
    get_rag_service().reset()
    client = TestClient(app)

    with sample_pdf.open("rb") as file:
        upload = client.post(
            "/documents/upload",
            files={"file": ("sample_contract.pdf", file, "application/pdf")},
        )

    assert upload.status_code == 200
    document_id = upload.json()["document_id"]

    response = client.post(
        "/ask",
        json={"document_id": document_id, "question": "¿Cuál es el monto total pactado?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert "S/ 12,000" in payload["answer"]
    assert payload["sources"]


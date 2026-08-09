from __future__ import annotations

from pathlib import Path
from textwrap import wrap

import pytest
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from app.config import Settings


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "sample_contract.pdf"
    text = """
    CONTRATO DE PRUEBA
    La empresa Alfa S.A.C. contrata a Beta Servicios para soporte documental.
    El monto total pactado es S/ 12,000 y será pagado en cuotas mensuales.
    La vigencia inicia el 1 de enero de 2026 y culmina el 31 de diciembre de 2026.
    Cualquiera de las partes puede terminar el contrato con 15 días de anticipación.
    Toda controversia será resuelta en Lima, Perú.
    """
    pdf = canvas.Canvas(str(path), pagesize=LETTER)
    y = LETTER[1] - 72
    pdf.setFont("Helvetica", 10)
    for paragraph in text.strip().splitlines():
        for line in wrap(paragraph.strip(), width=90):
            pdf.drawString(72, y, line)
            y -= 14
    pdf.save()
    return path


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_data_dir=tmp_path / "data" / "raw",
        processed_data_dir=tmp_path / "data" / "processed",
        vector_store_dir=tmp_path / "data" / "vector_store",
        chunk_size=450,
        chunk_overlap=80,
        embedding_backend="hashing",
        generation_backend="heuristic",
        enable_mlflow=False,
    )
    settings.validate()
    settings.ensure_directories()
    return settings


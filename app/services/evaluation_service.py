from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT, Settings, get_settings
from app.services.mlflow_service import MlflowTracker
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationCase:
    document_path: Path
    question: str
    expected_terms: list[str]


class EvaluationService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def default_cases(self) -> list[EvaluationCase]:
        return [
            EvaluationCase(
                document_path=self.settings.raw_data_dir / "contrato_servicios_profesionales.pdf",
                question="¿Cuál es el monto total de honorarios?",
                expected_terms=["s/ 12,000"],
            ),
            EvaluationCase(
                document_path=self.settings.raw_data_dir / "contrato_servicios_profesionales.pdf",
                question="¿Cuál es el plazo de vigencia del contrato?",
                expected_terms=["1 de enero de 2026", "31 de diciembre de 2026"],
            ),
            EvaluationCase(
                document_path=self.settings.raw_data_dir / "contrato_servicios_profesionales.pdf",
                question="¿Con cuántos días de anticipación se puede terminar el contrato?",
                expected_terms=["15 días"],
            ),
            EvaluationCase(
                document_path=self.settings.raw_data_dir / "politica_proteccion_datos.pdf",
                question="¿Para qué se usan los datos personales?",
                expected_terms=["evaluar solicitudes", "gestionar servicios", "cumplir obligaciones legales"],
            ),
            EvaluationCase(
                document_path=self.settings.raw_data_dir / "politica_proteccion_datos.pdf",
                question="¿Dónde se resolverán las controversias?",
                expected_terms=["lima"],
            ),
        ]

    def run(self, output_dir: Path | None = None) -> dict[str, Any]:
        output_dir = output_dir or PROJECT_ROOT / "docs"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        service = RAGService(self.settings)
        document_ids: dict[Path, str] = {}
        rows: list[dict[str, Any]] = []
        started_all = time.perf_counter()

        for case in self.default_cases():
            if not case.document_path.exists():
                raise FileNotFoundError(
                    f"Evaluation document missing: {case.document_path}. Run scripts/create_sample_documents.py first."
                )
            if case.document_path not in document_ids:
                document = service.ingest_pdf(case.document_path, filename=case.document_path.name)
                document_ids[case.document_path] = document.document_id

            document_id = document_ids[case.document_path]
            answer, sources, latency = service.ask(document_id, case.question)
            answer_lower = answer.lower()
            context_lower = " ".join(source.text.lower() for source in sources)
            covered_terms = [
                term for term in case.expected_terms if term.lower() in answer_lower
            ]
            retrieval_terms = [
                term for term in case.expected_terms if term.lower() in context_lower
            ]
            correctness = len(covered_terms) / len(case.expected_terms)
            retrieval_hit = 1.0 if retrieval_terms else 0.0
            groundedness = self._groundedness(answer, context_lower)

            rows.append(
                {
                    "document": case.document_path.name,
                    "question": case.question,
                    "expected_terms": "; ".join(case.expected_terms),
                    "answer": answer,
                    "latency_seconds": round(latency, 6),
                    "term_coverage": round(correctness, 4),
                    "retrieval_hit": retrieval_hit,
                    "groundedness": groundedness,
                    "sources": " | ".join(source.chunk_id for source in sources),
                }
            )

        elapsed = time.perf_counter() - started_all
        metrics = {
            "questions_evaluated": len(rows),
            "retrieval_precision": round(sum(row["retrieval_hit"] for row in rows) / len(rows), 4),
            "answer_relevance": round(sum(row["term_coverage"] for row in rows) / len(rows), 4),
            "groundedness": round(sum(row["groundedness"] for row in rows) / len(rows), 4),
            "correct_answer_rate": round(
                sum(1 for row in rows if row["term_coverage"] >= 0.8) / len(rows), 4
            ),
            "average_latency_seconds": round(
                sum(row["latency_seconds"] for row in rows) / len(rows), 6
            ),
            "total_evaluation_seconds": round(elapsed, 6),
        }
        payload = {
            "description": "Evaluación académica local de recuperación y respuestas RAG.",
            "metrics": metrics,
            "cases": rows,
        }

        json_path = output_dir / "evaluation_results.json"
        csv_path = output_dir / "evaluation_results.csv"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        MlflowTracker(self.settings).log_evaluation(
            params={
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "top_k": self.settings.top_k,
                "embedding_backend": service.embedding_service.backend,
                "generation_backend": service.generation_service.backend,
            },
            metrics={key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))},
            artifacts=[json_path, csv_path],
        )
        logger.info("Evaluation completed: %s", metrics)
        return payload

    @staticmethod
    def _groundedness(answer: str, context: str) -> float:
        if "no aparece" in answer.lower():
            return 1.0
        sentences = [part.strip().lower() for part in answer.split(".") if part.strip()]
        if not sentences:
            return 0.0
        supported = sum(1 for sentence in sentences if any(token in context for token in sentence.split()[:8]))
        return round(supported / len(sentences), 4)

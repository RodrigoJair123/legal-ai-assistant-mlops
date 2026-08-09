from __future__ import annotations

import logging
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.models.domain import RetrievedChunk
from app.utils.text import normalize_for_search, split_into_sentences, tokenize

logger = logging.getLogger(__name__)


SUMMARY_PROMPT = """Resume el documento legal de forma clara y concisa.
Prioriza partes, objeto, obligaciones, plazos, montos, confidencialidad,
jurisdicción y riesgos relevantes. No inventes información."""

QA_PROMPT = """Responde la pregunta usando solamente el contexto proporcionado.
Si la información no aparece en el documento, indícalo explícitamente.
No inventes datos y muestra una respuesta clara y breve."""

KEY_INFO_PROMPT = """Extrae información relevante del documento legal:
partes, fechas, montos, obligaciones, cláusulas de confidencialidad,
causales de terminación, jurisdicción y riesgos."""


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    used_sentences: list[str]


class GenerationService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.backend = "heuristic"
        self._summarizer = None
        self._qa = None

        requested = self.settings.generation_backend.lower()
        if requested in {"auto", "transformers", "huggingface"}:
            try:
                from transformers import pipeline

                self._summarizer = pipeline(
                    "summarization", model=self.settings.summarization_model_name
                )
                self._qa = pipeline("question-answering", model=self.settings.qa_model_name)
                self.backend = "transformers"
                logger.info("Loaded Hugging Face generation pipelines.")
            except Exception as exc:
                if requested in {"transformers", "huggingface"}:
                    raise
                logger.warning(
                    "Hugging Face transformers unavailable; using heuristic generation. Reason: %s",
                    exc,
                )

    def summarize(self, chunks: list[RetrievedChunk]) -> str:
        context = "\n".join(chunk.chunk.text for chunk in chunks[: self.settings.summary_max_chunks])
        if not context.strip():
            return "No se encontró contenido suficiente para resumir el documento."

        if self.backend == "transformers" and self._summarizer is not None:
            output = self._summarizer(context[:3500], max_length=180, min_length=60)
            return output[0]["summary_text"].strip()

        sentences = split_into_sentences(context)
        selected = self._rank_sentences(sentences, query="resumen legal obligaciones plazo monto jurisdiccion confidencialidad", limit=6)
        if not selected:
            return "No se encontró contenido suficiente para resumir el documento."
        return " ".join(selected)

    def answer(self, question: str, retrieved_chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        context = "\n".join(item.chunk.text for item in retrieved_chunks)
        if not context.strip():
            return GeneratedAnswer(
                text="La información solicitada no aparece en el documento cargado.",
                used_sentences=[],
            )

        if self.backend == "transformers" and self._qa is not None:
            output = self._qa(question=question, context=context[:4500])
            answer = output.get("answer", "").strip()
            if not answer:
                answer = "La información solicitada no aparece en el documento cargado."
            return GeneratedAnswer(text=answer, used_sentences=[answer])

        sentences = split_into_sentences(context)
        selected = self._rank_sentences(sentences, query=question, limit=1)
        if not selected:
            return GeneratedAnswer(
                text="La información solicitada no aparece en el documento cargado.",
                used_sentences=[],
            )

        answer = "Según el documento, " + " ".join(selected)
        return GeneratedAnswer(text=answer, used_sentences=selected)

    def extract_key_information(self, chunks: list[RetrievedChunk]) -> str:
        context = "\n".join(chunk.chunk.text for chunk in chunks[: self.settings.summary_max_chunks])
        sentences = split_into_sentences(context)
        selected = self._rank_sentences(
            sentences,
            query="partes fecha monto obligaciones confidencialidad terminacion jurisdiccion datos personales",
            limit=8,
        )
        return "\n".join(f"- {sentence}" for sentence in selected)

    def _rank_sentences(self, sentences: list[str], query: str, limit: int) -> list[str]:
        query_tokens = set(tokenize(query))
        intent_terms = self._intent_terms(query)
        scored: list[tuple[float, int, str]] = []

        for index, sentence in enumerate(sentences):
            normalized_sentence = normalize_for_search(sentence)
            sentence_tokens = set(tokenize(sentence))
            overlap = len(query_tokens & sentence_tokens)
            intent_hits = sum(1 for term in intent_terms if term in normalized_sentence)
            legal_bonus = sum(
                0.25
                for term in [
                    "contratante",
                    "proveedor",
                    "obligacion",
                    "obligaciones",
                    "vigencia",
                    "monto",
                    "honorarios",
                    "confidencialidad",
                    "jurisdiccion",
                    "terminacion",
                    "datos personales",
                ]
                if term in normalized_sentence
            )
            position_bonus = max(0.0, 0.5 - (index * 0.03))
            score = overlap + (intent_hits * 2.0) + legal_bonus + position_bonus
            if score >= 1.0:
                scored.append((score, index, sentence))

        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = []
        seen = set()
        for _, _, sentence in scored:
            normalized = normalize_for_search(sentence)
            if normalized in seen or any(normalized in item or item in normalized for item in seen):
                continue
            selected.append(sentence)
            seen.add(normalized)
            if len(selected) == limit:
                break
        selected.sort(key=lambda sentence: sentences.index(sentence))
        return selected

    @staticmethod
    def _intent_terms(question: str) -> list[str]:
        normalized = normalize_for_search(question)
        buckets = {
            ("monto", "honorario", "precio", "pago", "cuanto"): [
                "s/",
                "monto",
                "honorarios",
                "pago",
                "importe",
            ],
            ("plazo", "vigencia", "duracion", "fecha"): [
                "vigencia",
                "plazo",
                "inicia",
                "culmina",
                "termina",
                "fecha",
            ],
            ("terminacion", "terminar", "resolver", "rescision", "anticipacion", "dias"): [
                "terminacion",
                "terminar",
                "resolver",
                "rescision",
                "preaviso",
                "anticipacion",
                "dias",
            ],
            ("jurisdiccion", "controversia", "lima"): [
                "jurisdiccion",
                "controversias",
                "juzgados",
                "lima",
            ],
            ("confidencial", "confidencialidad"): [
                "confidencial",
                "confidencialidad",
                "reservada",
            ],
            ("datos", "personales", "titular", "privacidad", "usan", "uso", "finalidad"): [
                "datos personales",
                "titulares",
                "privacidad",
                "consentimiento",
                "usan",
                "uso",
                "finalidad",
                "evaluar",
                "gestionar",
                "cumplir",
            ],
            ("partes", "contratante", "proveedor"): [
                "contratante",
                "proveedor",
                "partes",
            ],
        }
        terms: list[str] = []
        for triggers, values in buckets.items():
            if any(trigger in normalized for trigger in triggers):
                terms.extend(values)
        return terms

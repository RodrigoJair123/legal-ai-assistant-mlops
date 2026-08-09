from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _load_env_file(path: Path) -> None:
    """Small .env loader to avoid making python-dotenv mandatory at import time."""
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass
class Settings:
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "Legal AI Assistant"))
    app_version: str = field(default_factory=lambda: os.getenv("APP_VERSION", "0.1.0"))
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "local"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data")))
    raw_data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
    )
    processed_data_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("PROCESSED_DATA_DIR", PROJECT_ROOT / "data" / "processed")
        )
    )
    vector_store_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("VECTOR_STORE_DIR", PROJECT_ROOT / "data" / "vector_store")
        )
    )

    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "900")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "160")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))

    embedding_backend: str = field(default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "auto"))
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    hashing_embedding_dimensions: int = field(
        default_factory=lambda: int(os.getenv("HASHING_EMBEDDING_DIMENSIONS", "384"))
    )

    generation_backend: str = field(
        default_factory=lambda: os.getenv("GENERATION_BACKEND", "heuristic")
    )
    summarization_model_name: str = field(
        default_factory=lambda: os.getenv(
            "SUMMARIZATION_MODEL_NAME", "sshleifer/distilbart-cnn-12-6"
        )
    )
    qa_model_name: str = field(
        default_factory=lambda: os.getenv(
            "QA_MODEL_NAME", "distilbert-base-cased-distilled-squad"
        )
    )
    summary_max_chunks: int = field(default_factory=lambda: int(os.getenv("SUMMARY_MAX_CHUNKS", "8")))

    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_TRACKING_URI",
            f"sqlite:///{(PROJECT_ROOT / 'monitoring' / 'mlflow.db').as_posix()}",
        )
    )
    mlflow_experiment_name: str = field(
        default_factory=lambda: os.getenv("MLFLOW_EXPERIMENT_NAME", "legal-ai-assistant")
    )
    enable_mlflow: bool = field(
        default_factory=lambda: _read_bool(os.getenv("ENABLE_MLFLOW"), True)
    )

    def ensure_directories(self) -> None:
        for directory in [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.vector_store_dir,
            PROJECT_ROOT / "monitoring",
            PROJECT_ROOT / "docs",
            PROJECT_ROOT / "docs" / "evidencias",
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    def validate(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be lower than CHUNK_SIZE.")
        if self.top_k < 1:
            raise ValueError("TOP_K must be greater than zero.")


@lru_cache
def get_settings(env_file: Path | None = None) -> Settings:
    _load_env_file(env_file or PROJECT_ROOT / ".env")
    settings = Settings()
    settings.validate()
    settings.ensure_directories()
    return settings

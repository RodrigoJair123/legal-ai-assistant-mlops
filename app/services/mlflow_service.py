from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class MlflowTracker:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.available = False
        self._mlflow = None
        if not self.settings.enable_mlflow:
            return
        try:
            import mlflow

            self._mlflow = mlflow
            mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
            mlflow.set_experiment(self.settings.mlflow_experiment_name)
            self.available = True
        except Exception as exc:
            logger.warning("MLflow is unavailable; metrics will be saved as files only. Reason: %s", exc)

    def log_evaluation(self, params: dict[str, Any], metrics: dict[str, float], artifacts: list[Path]) -> None:
        if not self.available or self._mlflow is None:
            fallback = Path("monitoring") / "last_metrics.json"
            fallback.parent.mkdir(parents=True, exist_ok=True)
            fallback.write_text(
                json.dumps({"params": params, "metrics": metrics}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return

        with self._mlflow.start_run(run_name="rag-evaluation"):
            self._mlflow.log_params(params)
            self._mlflow.log_metrics(metrics)
            for artifact in artifacts:
                if artifact.exists():
                    self._mlflow.log_artifact(str(artifact))


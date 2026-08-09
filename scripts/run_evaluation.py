from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.evaluation_service import EvaluationService
from app.utils.logging_config import configure_logging
from scripts.create_sample_documents import main as create_sample_documents


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    create_sample_documents()
    results = EvaluationService(settings).run(PROJECT_ROOT / "docs")
    print(json.dumps(results["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


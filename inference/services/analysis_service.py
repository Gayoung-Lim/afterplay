
import logging
import time

from datetime import datetime, timezone

from config import (
    PROJECT_ID,
    MODEL_VERSION,
    PIPELINE_VERSION,
    GENERATION_MODEL,
    SENTIMENT_MODEL,
    ENABLE_SIMILARITY_SEARCH,
)

from schemas import AnalysisRequest

from core.preprocessor import preprocess
from core.llm_engine import llm_engine
from core.sentiment_engine import sentiment_engine
from core.output_validator import validate_output
from core.similarity import find_similar

from repositories.feedback_repository import (
    feedback_repository,
)


logger = logging.getLogger(__name__)


class RequestConflictError(Exception):
    pass


class AnalysisService:
    def __init__(self):
        self.repository = feedback_repository

    def check_existing(
        self,
        request_id: str,
        input_hash: str,
    ) -> dict | None:

        existing = self.repository.get(request_id)

        if existing is None:
            return None

        if (
            existing.get("project_id") != PROJECT_ID
            or existing.get("input_hash") != input_hash
        ):
            raise RequestConflictError(
                "request_id already exists"
            )

        return existing

    def analyze(
        self,
        request: AnalysisRequest,
    ) -> dict:

        start = time.perf_counter()

        request_id = str(request.request_id)

        masked_text, input_hash = preprocess(
            request.input
        )

        existing = self.check_existing(
            request_id,
            input_hash,
        )

        if existing is not None:
            return existing

        # Qwen generation
        generation_start = time.perf_counter()

        llm_output = llm_engine.analyze(masked_text)

        generation_ms = round(
            (time.perf_counter() - generation_start)
            * 1000
        )

        # Sentiment classification
        sentiment_start = time.perf_counter()

        sentiment_output = sentiment_engine.predict(
            masked_text
        )

        sentiment_ms = round(
            (time.perf_counter() - sentiment_start)
            * 1000
        )

        # Output validation
        output = validate_output(
            llm_output,
            sentiment_output,
            masked_text,
        )

        created_at = datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")

        record = {
            "request_id": request_id,
            "project_id": PROJECT_ID,
            "input": masked_text,
            "input_hash": input_hash,
            "status": "completed",

            **output,

            "original_prediction": {
                "category": output["category"],
                "category_confidence": None,
                "sentiment": output["sentiment"],
                "sentiment_confidence": (
                    output["sentiment_confidence"]
                ),
            },

            "manually_modified": False,
            "revision": 1,

            "model_version": MODEL_VERSION,
            "generation_model": GENERATION_MODEL,
            "sentiment_model": SENTIMENT_MODEL,
            "pipeline_version": PIPELINE_VERSION,

            "created_at": created_at,
            "updated_at": created_at,
            "created_sort_key": (
                f"{created_at}#{request_id}"
            ),

            "similar_feedback": [],
        }

        if ENABLE_SIMILARITY_SEARCH:
            candidates = (
                self.repository.get_recent_feedback()
            )

            record["similar_feedback"] = find_similar(
                record,
                candidates,
            )

        record["latency_ms"] = round(
            (time.perf_counter() - start) * 1000
        )

        # Conditional PutItem
        saved = self.repository.save(record)

        if not saved:
            existing = self.check_existing(
                request_id,
                input_hash,
            )

            if existing is None:
                raise RuntimeError(
                    "Conditional write failed"
                )

            return existing

        logger.info(
            "inference_completed "
            "request_id=%s "
            "generation_ms=%s "
            "sentiment_ms=%s "
            "total_ms=%s "
            "needs_review=%s",
            request_id,
            generation_ms,
            sentiment_ms,
            record["latency_ms"],
            record["needs_review"],
        )

        return record


analysis_service = AnalysisService()


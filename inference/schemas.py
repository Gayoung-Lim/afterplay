
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from config import MAX_INPUT_LENGTH, MAX_KEYWORDS


Category = Literal[
    "bug_report",
    "feature_request",
    "praise",
    "other",
]

Sentiment = Literal[
    "negative",
    "neutral",
    "positive",
]


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID

    input: str = Field(
        min_length=1,
        max_length=MAX_INPUT_LENGTH,
    )

    @field_validator("request_id")
    @classmethod
    def validate_uuid(cls, value):
        if value.version != 4:
            raise ValueError("request_id must be UUID v4")
        return value

    @field_validator("input")
    @classmethod
    def validate_input(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Input must not be empty")

        return value


class LLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Category

    summary: str = Field(
        min_length=1,
        max_length=500,
    )

    keywords: list[str] = Field(
        max_length=MAX_KEYWORDS,
    )

    evidence: str = Field(max_length=2000)


class SentimentOutput(BaseModel):
    sentiment: Sentiment

    sentiment_confidence: float = Field(
        ge=0.0,
        le=1.0,
    )


class SimilarFeedback(BaseModel):
    request_id: str
    similarity: float
    category: Category
    summary: str


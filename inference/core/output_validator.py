
from config import (
    MAX_KEYWORDS,
    SENTIMENT_THRESHOLD,
)

from schemas import (
    LLMOutput,
    SentimentOutput,
)


def validate_evidence(
    evidence: str,
    original_text: str,
) -> tuple[str, bool]:

    evidence = evidence.strip()

    if evidence and evidence in original_text:
        return evidence, True

    return "", False


def normalize_keywords(
    keywords: list[str],
) -> list[str]:

    result = []
    seen = set()

    for keyword in keywords:
        keyword = keyword.strip()[:100]
        normalized = keyword.casefold()

        if not keyword:
            continue

        if normalized in seen:
            continue

        seen.add(normalized)
        result.append(keyword)

        if len(result) >= MAX_KEYWORDS:
            break

    return result


def validate_output(
    llm_output: LLMOutput,
    sentiment_output: SentimentOutput,
    original_text: str,
) -> dict:

    evidence, evidence_valid = validate_evidence(
        llm_output.evidence,
        original_text,
    )

    keywords = normalize_keywords(
        llm_output.keywords
    )

    summary = llm_output.summary.strip()

    needs_review = (
        not evidence_valid
        or not summary
        or not keywords
        or sentiment_output.sentiment_confidence
        < SENTIMENT_THRESHOLD
    )

    if not summary:
        summary = original_text[:300]

    return {
        "category": llm_output.category,
        "category_confidence": None,
        "sentiment": sentiment_output.sentiment,
        "sentiment_confidence": (
            sentiment_output.sentiment_confidence
        ),
        "summary": summary,
        "keywords": keywords,
        "evidence": evidence,
        "needs_review": needs_review,
    }



import re

from config import (
    SIMILARITY_TOP_K,
    SIMILARITY_THRESHOLD,
)


def normalize(text: str) -> str:
    return re.sub(
        r"[\W_]+",
        "",
        text.casefold(),
        flags=re.UNICODE,
    )


def character_ngrams(
    text: str,
    n: int = 3,
) -> set[str]:

    text = normalize(text)

    if not text:
        return set()

    if len(text) < n:
        return {text}

    return {
        text[i:i + n]
        for i in range(len(text) - n + 1)
    }


def jaccard(
    left: set[str],
    right: set[str],
) -> float:

    union = left | right

    if not union:
        return 0.0

    return len(left & right) / len(union)


def keyword_set(
    keywords: list[str],
) -> set[str]:

    return {
        normalize(keyword)
        for keyword in keywords
        if keyword.strip()
    } - {""}


def calculate_similarity(
    source: dict,
    candidate: dict,
) -> float:

    source_text = source.get("input", "")
    candidate_text = candidate.get("input", "")

    text_score = jaccard(
        character_ngrams(source_text),
        character_ngrams(candidate_text),
    )

    keyword_score = jaccard(
        keyword_set(source.get("keywords", [])),
        keyword_set(candidate.get("keywords", [])),
    )

    return round(
        0.6 * text_score + 0.4 * keyword_score,
        4,
    )


def find_similar(
    source: dict,
    candidates: list[dict],
) -> list[dict]:

    results = []

    for candidate in candidates:
        if (
            candidate.get("request_id")
            == source.get("request_id")
        ):
            continue

        if candidate.get("status") != "completed":
            continue

        score = calculate_similarity(
            source,
            candidate,
        )

        if score < SIMILARITY_THRESHOLD:
            continue

        results.append({
            "request_id": candidate["request_id"],
            "category": candidate.get(
                "category",
                "other",
            ),
            "summary": candidate.get("summary", ""),
            "similarity": score,
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return results[:SIMILARITY_TOP_K]


from __future__ import annotations

from .candidate import MemoryCandidate
from .memory import ConceptCollection, Memory, MemoryStatus

DEFAULT_SENTIMENT = "unspecified"


def validate_confidence_threshold(confidence_threshold: float) -> float:
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            "confidence_threshold must be between 0.0 and 1.0, "
            f"got {confidence_threshold}."
        )
    return confidence_threshold


def candidate_to_memory(
    candidate: MemoryCandidate,
    *,
    confidence_threshold: float = 0.0,
    concepts: ConceptCollection | None = None,
    relationships: list[str] | None = None,
    status: MemoryStatus = MemoryStatus.TEMPORARY,
) -> Memory | None:
    validate_confidence_threshold(confidence_threshold)

    if candidate.confidence < confidence_threshold:
        return None

    return Memory(
        id=candidate.id,
        content=candidate.content,
        concepts=(
            concepts.model_copy(deep=True)
            if concepts is not None
            else ConceptCollection()
        ),
        relationships=relationships if relationships is not None else [],
        importance=candidate.importance,
        context=candidate.context,
        sentiment=candidate.sentiment or DEFAULT_SENTIMENT,
        interpretation=candidate.interpretation,
        created_at=candidate.created_at,
        reviewed_at=None,
        status=status,
    )

from datetime import datetime, timedelta, timezone

import pytest

from src.memory.candidate import MemoryCandidate
from src.memory.factory import candidate_to_memory
from src.memory.memory import ConceptCollection, MemoryStatus


def make_candidate(**overrides):
    fields = {
        "content": "Eu comecei a estudar Rust.",
        "importance": 7,
        "context": "experience",
        "sentiment": None,
        "interpretation": "User reported a personal experience.",
        "confidence": 0.9,
    }
    fields.update(overrides)
    return MemoryCandidate(**fields)


def test_maps_the_candidate_fields():
    candidate = make_candidate(
        content="Decidi aprender Rust.",
        importance=9,
        context="decision",
        interpretation="Novo objetivo de aprendizado.",
    )

    memory = candidate_to_memory(candidate)

    assert memory.content == "Decidi aprender Rust."
    assert memory.importance == 9
    assert memory.context == "decision"
    assert memory.interpretation == "Novo objetivo de aprendizado."


def test_preserves_the_candidate_id():
    candidate = make_candidate()

    memory = candidate_to_memory(candidate)

    assert memory.id == candidate.id


def test_preserves_the_timestamp_and_its_timezone():
    created_at = datetime(
        2026,
        9,
        10,
        15,
        0,
        tzinfo=timezone(timedelta(hours=-3)),
    )
    candidate = make_candidate(created_at=created_at)

    memory = candidate_to_memory(candidate)

    assert memory.created_at == created_at
    assert memory.created_at.utcoffset() == timedelta(hours=-3)


def test_absent_sentiment_becomes_unspecified():
    memory = candidate_to_memory(make_candidate(sentiment=None))

    assert memory.sentiment == "unspecified"


def test_existing_sentiment_is_preserved():
    memory = candidate_to_memory(make_candidate(sentiment="motivated"))

    assert memory.sentiment == "motivated"


def test_candidate_below_the_threshold_is_rejected():
    candidate = make_candidate(confidence=0.4)

    memory = candidate_to_memory(candidate, confidence_threshold=0.5)

    assert memory is None


def test_candidate_above_the_threshold_is_accepted():
    candidate = make_candidate(confidence=0.6)

    memory = candidate_to_memory(candidate, confidence_threshold=0.5)

    assert memory is not None


def test_candidate_at_the_threshold_is_accepted():
    candidate = make_candidate(confidence=0.5)

    memory = candidate_to_memory(candidate, confidence_threshold=0.5)

    assert memory is not None


def test_default_threshold_accepts_every_candidate():
    memory = candidate_to_memory(make_candidate(confidence=0.0))

    assert memory is not None


@pytest.mark.parametrize("threshold", [-0.1, 1.1, 2.0, -1.0])
def test_invalid_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        candidate_to_memory(make_candidate(), confidence_threshold=threshold)


def test_concepts_and_relationships_are_empty_by_default():
    memory = candidate_to_memory(make_candidate())

    assert memory.concepts.entities == []
    assert memory.concepts.topics == []
    assert memory.relationships == []


def test_concepts_and_relationships_are_preserved_when_provided():
    concepts = ConceptCollection(entities=["Rust"], topics=["sistemas"])

    memory = candidate_to_memory(
        make_candidate(),
        concepts=concepts,
        relationships=["outra-memoria"],
    )

    assert memory.concepts == concepts
    assert memory.relationships == ["outra-memoria"]


def test_concepts_are_not_shared_with_the_caller():
    concepts = ConceptCollection(entities=["Rust"], topics=["sistemas"])

    memory = candidate_to_memory(make_candidate(), concepts=concepts)

    assert memory.concepts is not concepts
    assert memory.concepts.entities == ["Rust"]
    assert memory.concepts.topics == ["sistemas"]


def test_mutating_the_caller_concepts_does_not_change_the_memory():
    concepts = ConceptCollection(entities=["Rust"])

    memory = candidate_to_memory(make_candidate(), concepts=concepts)

    concepts.entities.append("Go")
    concepts.topics.append("novo")

    assert memory.concepts.entities == ["Rust"]
    assert memory.concepts.topics == []


def test_mutating_the_memory_concepts_does_not_change_the_caller_collection():
    concepts = ConceptCollection(entities=["Rust"])

    memory = candidate_to_memory(make_candidate(), concepts=concepts)

    memory.concepts.entities.append("Go")

    assert concepts.entities == ["Rust"]


def test_status_is_temporary_and_reviewed_at_is_none():
    memory = candidate_to_memory(make_candidate())

    assert memory.status == MemoryStatus.TEMPORARY
    assert memory.reviewed_at is None


def test_status_can_be_overridden():
    memory = candidate_to_memory(
        make_candidate(),
        status=MemoryStatus.REVIEW_PENDING,
    )

    assert memory.status == MemoryStatus.REVIEW_PENDING


def test_result_satisfies_the_memory_invariants():
    memory = candidate_to_memory(make_candidate())

    assert memory.content
    assert memory.context
    assert memory.sentiment
    assert memory.interpretation
    assert 1 <= memory.importance <= 10
    assert memory.created_at.tzinfo is not None


def test_does_not_mutate_the_candidate():
    candidate = make_candidate()
    before = candidate.model_dump()

    candidate_to_memory(candidate, concepts=ConceptCollection(entities=["Rust"]))

    assert candidate.model_dump() == before


def test_does_not_mutate_the_candidate_when_rejected():
    candidate = make_candidate(confidence=0.1)
    before = candidate.model_dump()

    memory = candidate_to_memory(candidate, confidence_threshold=0.9)

    assert memory is None
    assert candidate.model_dump() == before

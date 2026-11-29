from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.memory.memory import ConceptCollection, Memory, MemoryStatus


def make_memory(**overrides):
    fields = {
        "content": "Aprendi a linguagem Rust.",
        "importance": 7,
        "context": "experiencia",
        "sentiment": "positivo",
        "interpretation": "Valoriza linguagens de sistemas.",
    }
    fields.update(overrides)
    return Memory(**fields)


def test_created_at_defaults_to_timezone_aware_utc():
    memory = make_memory()

    assert memory.created_at.tzinfo is not None
    assert memory.created_at.utcoffset() == timedelta(0)


def test_naive_created_at_is_rejected():
    with pytest.raises(ValidationError, match="timezone-aware"):
        make_memory(created_at=datetime(2026, 3, 15, 10, 30, 0))


def test_naive_reviewed_at_is_rejected():
    with pytest.raises(ValidationError, match="timezone-aware"):
        make_memory(
            created_at=datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone.utc),
            reviewed_at=datetime(2026, 3, 16, 10, 30, 0),
        )


def test_aware_created_at_with_a_non_utc_offset_is_accepted():
    memory = make_memory(
        created_at=datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone(timedelta(hours=-3)))
    )

    assert memory.created_at.utcoffset() == timedelta(hours=-3)


def test_reviewed_at_cannot_be_earlier_than_created_at():
    created_at = datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone.utc)

    with pytest.raises(ValidationError, match="earlier than created_at"):
        make_memory(created_at=created_at, reviewed_at=created_at - timedelta(days=1))


def test_reviewed_at_equal_to_created_at_is_allowed():
    created_at = datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone.utc)

    memory = make_memory(created_at=created_at, reviewed_at=created_at)

    assert memory.reviewed_at == created_at


@pytest.mark.parametrize("importance", [0, 11, -1, 100])
def test_importance_must_stay_between_one_and_ten(importance):
    with pytest.raises(ValidationError):
        make_memory(importance=importance)


def test_empty_content_is_rejected():
    with pytest.raises(ValidationError):
        make_memory(content="")


def test_whitespace_only_content_is_rejected():
    with pytest.raises(ValidationError):
        make_memory(content="   ")


def test_concepts_default_to_empty_collections():
    memory = make_memory()

    assert memory.concepts.entities == []
    assert memory.concepts.topics == []


def test_status_defaults_to_temporary():
    memory = make_memory()

    assert memory.status == MemoryStatus.TEMPORARY


def test_reviewed_at_defaults_to_none():
    memory = make_memory()

    assert memory.reviewed_at is None


def test_assignment_is_validated():
    memory = make_memory()

    with pytest.raises(ValidationError):
        memory.importance = 99


def test_assignment_revalidates_the_reviewed_at_ordering():
    memory = make_memory(
        created_at=datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone.utc)
    )

    with pytest.raises(ValidationError, match="earlier than created_at"):
        memory.reviewed_at = datetime(2026, 3, 14, 10, 30, 0, tzinfo=timezone.utc)


def test_concepts_collection_accepts_entities_and_topics():
    concepts = ConceptCollection(entities=["Rust"], topics=["sistemas"])

    memory = make_memory(concepts=concepts)

    assert memory.concepts.entities == ["Rust"]
    assert memory.concepts.topics == ["sistemas"]

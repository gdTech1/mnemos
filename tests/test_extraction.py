import pytest
from pydantic import ValidationError
from src.intelligence.extraction import MemoryExtraction

def test_valid_memory_extraction():
    extraction = MemoryExtraction(
        is_memory=True,
        content="O usuário começou a estudar Java.",
        importance=8,
        context="learning",
        sentiment="motivated",
        interpretation="O usuário iniciou um novo objetivo de aprendizado.",
        confidence=0.95,
    )

    assert extraction.is_memory is True
    assert extraction.content == "O usuário começou a estudar Java."
    assert extraction.importance == 8
    assert extraction.context == "learning"
    assert extraction.sentiment == "motivated"
    assert extraction.interpretation == (
        "O usuário iniciou um novo objetivo de aprendizado."
    )
    assert extraction.confidence == 0.95


def test_sentiment_can_be_none():
    extraction = MemoryExtraction(
        is_memory=True,
        content="O usuário estudou Java.",
        importance=6,
        context="learning",
        sentiment=None,
        interpretation="O usuário relatou uma experiência de aprendizado.",
        confidence=0.8,
    )

    assert extraction.sentiment is None


@pytest.mark.parametrize("importance", [0, 11])
def test_importance_must_be_between_one_and_ten(importance):
    with pytest.raises(ValidationError):
        MemoryExtraction(
            is_memory=True,
            content="Test memory",
            importance=importance,
            context="test",
            interpretation="Test interpretation",
            confidence=0.8,
        )


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_must_be_between_zero_and_one(confidence):
    with pytest.raises(ValidationError):
        MemoryExtraction(
            is_memory=True,
            content="Test memory",
            importance=5,
            context="test",
            interpretation="Test interpretation",
            confidence=confidence,
        )


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        MemoryExtraction(
            is_memory=True,
            content="Test memory",
            importance=5,
            context="test",
            interpretation="Test interpretation",
            confidence=0.8,
            unexpected_field="invalid",
        )


def test_not_a_memory_extraction_ignores_out_of_range_values():
    extraction = MemoryExtraction(is_memory=False, importance=15, confidence=1.5)

    assert extraction.is_memory is False
    assert extraction.importance == 15
    assert extraction.confidence == 1.5


def test_not_a_memory_extraction_still_rejects_invalid_types():
    with pytest.raises(ValidationError):
        MemoryExtraction(is_memory=False, importance="not a number")


def test_required_fields_cannot_be_empty():
    with pytest.raises(ValidationError):
        MemoryExtraction(
            is_memory=True,
            content="",
            importance=5,
            context="test",
            interpretation="Test interpretation",
            confidence=0.8,
        )
import pytest
from src.intelligence.extraction import MemoryExtraction
from src.intelligence.extraction_parser import (
    ExtractionParseError,
    parse_extraction,
)

def test_parse_valid_extraction():
    response = """
    {
        "is_memory": true,
        "content": "O usuário começou a estudar Java.",
        "importance": 8,
        "context": "learning",
        "sentiment": "motivated",
        "interpretation": "O usuário iniciou um novo objetivo de aprendizado.",
        "confidence": 0.95
    }
    """

    extraction = parse_extraction(response)

    assert isinstance(extraction, MemoryExtraction)
    assert extraction.is_memory is True
    assert extraction.importance == 8
    assert extraction.confidence == 0.95


def test_invalid_json_raises_error():
    response = """
    {
        "is_memory": true,
        "content": "invalid"
    """

    with pytest.raises(
        ExtractionParseError,
        match="not valid JSON",
    ):
        parse_extraction(response)


def test_invalid_schema_raises_error():
    response = """
    {
        "is_memory": true,
        "content": "Test",
        "importance": 15,
        "context": "learning",
        "interpretation": "Test interpretation",
        "confidence": 0.9
    }
    """

    with pytest.raises(
        ExtractionParseError,
        match="does not match",
    ):
        parse_extraction(response)


def test_missing_field_raises_error():
    response = """
    {
        "is_memory": true,
        "content": "Test",
        "importance": 5,
        "context": "learning",
        "confidence": 0.9
    }
    """

    with pytest.raises(
        ExtractionParseError,
        match="does not match",
    ):
        parse_extraction(response)


def test_extra_field_is_ignored():
    response = """
    {
        "is_memory": true,
        "content": "Test",
        "importance": 5,
        "context": "learning",
        "interpretation": "Test interpretation",
        "confidence": 0.9,
        "unexpected": "value"
    }
    """

    extraction = parse_extraction(response)

    assert extraction.is_memory is True
    assert extraction.content == "Test"


def test_not_a_json_object_raises_error():
    with pytest.raises(
        ExtractionParseError,
        match="not a JSON object",
    ):
        parse_extraction("[1, 2, 3]")


def test_invalid_type_in_a_known_field_raises_error():
    response = """
    {
        "is_memory": true,
        "content": "Test",
        "importance": "not a number",
        "context": "learning",
        "interpretation": "Test interpretation",
        "confidence": 0.9
    }
    """

    with pytest.raises(
        ExtractionParseError,
        match="does not match",
    ):
        parse_extraction(response)


def test_minimal_not_a_memory_payload_is_accepted():
    extraction = parse_extraction('{"is_memory": false}')

    assert extraction.is_memory is False
    assert extraction.content is None
    assert extraction.confidence is None


def test_not_a_memory_payload_ignores_out_of_range_values():
    extraction = parse_extraction('{"is_memory": false, "importance": 15}')

    assert extraction.is_memory is False
    assert extraction.importance == 15


def test_not_a_memory_payload_still_rejects_invalid_types():
    with pytest.raises(
        ExtractionParseError,
        match="does not match",
    ):
        parse_extraction('{"is_memory": false, "importance": "not a number"}')


def test_parse_error_does_not_expose_private_input_values():
    sentinel = "VALOR_PRIVADO_DE_UM_USUARIO"
    response = (
        '{"content": "' + sentinel + '", "importance": 5, '
        '"context": "learning", "interpretation": "Test", "confidence": 0.9}'
    )

    with pytest.raises(ExtractionParseError) as exc_info:
        parse_extraction(response)

    error = exc_info.value

    assert sentinel not in str(error)
    assert sentinel not in repr(error)
    assert sentinel not in str(error.args)

    cause = error.__cause__
    while cause is not None:
        assert sentinel not in str(cause)
        assert sentinel not in repr(cause)
        cause = cause.__cause__

    assert error.__cause__ is None
    assert error.__context__ is None


def test_parse_error_keeps_the_failing_field_in_the_message():
    with pytest.raises(ExtractionParseError) as exc_info:
        parse_extraction('{"importance": 5, "context": "learning"}')

    assert "is_memory" in str(exc_info.value)


def test_invalid_json_error_does_not_expose_the_response():
    sentinel = "VALOR_PRIVADO_DE_UM_USUARIO"

    with pytest.raises(ExtractionParseError) as exc_info:
        parse_extraction("{" + sentinel)

    error = exc_info.value

    assert sentinel not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None
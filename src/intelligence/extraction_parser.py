from __future__ import annotations
import json
from pydantic import ValidationError
from .extraction import MemoryExtraction

class ExtractionParseError(ValueError):
    pass

def parse_extraction(response: str):
    data = _decode_response(response)

    known_fields = {
        key: value
        for key, value in data.items()
        if key in MemoryExtraction.model_fields
    }

    try:
        return MemoryExtraction.model_validate(known_fields)
    except ValidationError as exc:
        error_message = _describe_validation_error(exc)

    raise ExtractionParseError(error_message) from None

def _decode_response(response: str):
    try:
        data = json.loads(response)
    except json.JSONDecodeError as exc:
        error_message = (
            "LLM response is not valid JSON "
            f"(line {exc.lineno}, column {exc.colno})."
        )
    else:
        error_message = None

    if error_message is not None:
        raise ExtractionParseError(error_message) from None

    if not isinstance(data, dict):
        raise ExtractionParseError("LLM response is not a JSON object.")

    return data

def _describe_validation_error(exc: ValidationError):
    details = []

    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        details.append(f"{location}: {error['type']}" if location else error["type"])

    return (
        "LLM response does not match the memory extraction schema "
        f"({', '.join(details)})."
    )

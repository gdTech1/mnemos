from pydantic import BaseModel, ConfigDict, model_validator

class MemoryExtraction(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    is_memory: bool
    content: str | None = None
    importance: int | None = None
    context: str | None = None
    sentiment: str | None = None
    interpretation: str | None = None
    confidence: float | None = None

    @model_validator(mode="after")
    def _validate_payload_when_is_memory(self):
        if not self.is_memory:
            return self
        if not self.content:
            raise ValueError("content is required when is_memory is True.")
        if not self.context:
            raise ValueError("context is required when is_memory is True.")
        if not self.interpretation:
            raise ValueError("interpretation is required when is_memory is True.")
        if self.importance is None:
            raise ValueError("importance is required when is_memory is True.")
        if not 1 <= self.importance <= 10:
            raise ValueError(
                "importance must be between 1 and 10 when is_memory is True."
            )
        if self.confidence is None:
            raise ValueError("confidence is required when is_memory is True.")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "confidence must be between 0.0 and 1.0 when is_memory is True."
            )
        return self

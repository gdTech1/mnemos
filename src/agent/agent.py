from __future__ import annotations

from dataclasses import dataclass

from ..memory.errors import MemoryAlreadyExistsError
from ..memory.factory import candidate_to_memory, validate_confidence_threshold
from ..memory.memory import Memory
from ..storage.sqlite.memory_repository import MemoryRepository
from .conversation import Conversation
from .experience_extractor import (
    ExperienceExtractor,
    ExtractionFailure,
    ProviderExtractionError,
)


@dataclass(frozen=True)
class MemoryProcessingResult:
    created_memories: list[Memory]
    discarded_candidates: int
    duplicate_memories: int
    extraction_failures: list[ExtractionFailure]


class MemoryAgent:

    def __init__(
        self,
        repository: MemoryRepository,
        extractor: ExperienceExtractor | None = None,
        confidence_threshold: float = 0.0,
    ):
        self.repository = repository
        self.extractor = (
            extractor if extractor is not None else ExperienceExtractor()
        )
        self.confidence_threshold = validate_confidence_threshold(
            confidence_threshold
        )

    def process_conversation(self, conversation: Conversation):
        provider_error = None

        try:
            outcome = self.extractor.extract_outcome(conversation)
        except ProviderExtractionError as exc:
            self._process_candidates(exc.candidates)
            provider_error = exc.original_error

        if provider_error is not None:
            raise provider_error

        created_memories, discarded_candidates, duplicate_memories = (
            self._process_candidates(outcome.candidates)
        )

        return MemoryProcessingResult(
            created_memories=created_memories,
            discarded_candidates=discarded_candidates,
            duplicate_memories=duplicate_memories,
            extraction_failures=outcome.failures,
        )

    def _process_candidates(self, candidates):
        created_memories = []
        discarded_candidates = 0
        duplicate_memories = 0

        for candidate in candidates:
            memory = candidate_to_memory(
                candidate,
                confidence_threshold=self.confidence_threshold,
            )

            if memory is None:
                discarded_candidates += 1
                continue

            try:
                self.repository.save_memory(memory)
            except MemoryAlreadyExistsError:
                duplicate_memories += 1
                continue

            created_memories.append(memory)

        return created_memories, discarded_candidates, duplicate_memories

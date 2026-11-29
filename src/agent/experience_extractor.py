from __future__ import annotations
import logging
import re
from dataclasses import dataclass
from ..intelligence.extraction import MemoryExtraction
from ..intelligence.extraction_parser import ExtractionParseError, parse_extraction
from ..intelligence.provider import LLMProvider
from ..memory.candidate import MemoryCandidate
from .conversation import Conversation, Message, MessageRole

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ExtractionFailure:
    message_id: str
    error: ExtractionParseError

@dataclass(frozen=True)
class ExtractionOutcome:
    candidates: list[MemoryCandidate]
    failures: list[ExtractionFailure]

class ProviderExtractionError(RuntimeError):
    """Raised when the LLM provider fails while extracting a message.

    It carries the candidates extracted from the previous messages so partial
    results are not lost, and keeps the original provider error as its cause
    and as ``original_error``. It is deliberately not an ExtractionParseError:
    an infrastructure failure is not a malformed response.
    """

    def __init__(
        self,
        candidates: list[MemoryCandidate],
        original_error: Exception,
    ):
        super().__init__("The LLM provider failed during extraction.")
        self.candidates = candidates
        self.original_error = original_error

class ExperienceExtractor:

    EXPERIENCE_PATTERNS = (
        r"\beu\s+(fiz|comecei|terminei|consegui|aprendi|estudei|descobri)\b",
        r"\bhoje\s+eu\b",
        r"\bontem\s+eu\b",
        r"\bestou\s+(estudando|aprendendo|tentando|trabalhando)\b",
    )

    DECISION_PATTERNS = (
        r"\bdecidi\b",
        r"\bvou\s+(começar|estudar|fazer|aprender|trabalhar)\b",
        r"\bpretendo\b",
        r"\bquero\s+(aprender|estudar|começar|trabalhar)\b",
    )

    PREFERENCE_PATTERNS = (
        r"\b(eu\s+)?(gosto|prefiro|adoro|odeio|detesto)\b",
    )

    CATEGORY_PATTERNS = {
        "experience": EXPERIENCE_PATTERNS,
        "decision": DECISION_PATTERNS,
        "preference": PREFERENCE_PATTERNS,
    }

    CATEGORY_IMPORTANCE = {
        "experience": 6,
        "decision": 8,
        "preference": 7,
    }

    CATEGORY_INTERPRETATION = {
        "experience": "User reported a personal experience.",
        "decision": "User reported a personal decision or intention.",
        "preference": "User expressed a personal preference.",
    }

    def __init__(self, provider: LLMProvider | None = None):
        self.provider = provider

    def extract(self, conversation: Conversation):
        provider_error = None

        try:
            outcome = self.extract_outcome(conversation)
        except ProviderExtractionError as exc:
            provider_error = exc.original_error

        if provider_error is not None:
            raise provider_error

        return outcome.candidates

    def extract_outcome(self, conversation: Conversation):
        candidates = []
        failures = []

        for message in conversation.get_messages():
            if message.role != MessageRole.USER:
                continue

            try:
                candidate = self._extract_from_message(message, candidates)
            except ExtractionParseError as exc:
                logger.warning(
                    "Extraction failed for message %s: %s",
                    message.id,
                    exc,
                )
                failures.append(
                    ExtractionFailure(message_id=message.id, error=exc)
                )
                continue

            if candidate is not None:
                candidates.append(candidate)

        return ExtractionOutcome(candidates=candidates, failures=failures)

    def _extract_from_message(
        self,
        message: Message,
        candidates: list[MemoryCandidate],
    ):
        if self.provider is not None:
            return self._extract_with_llm(message, candidates)

        category = self._classify(message.content)

        if category is None:
            return None

        return MemoryCandidate(
            content=message.content,
            importance=self.CATEGORY_IMPORTANCE[category],
            context=category,
            sentiment=None,
            interpretation=self.CATEGORY_INTERPRETATION[category],
            confidence=self._estimate_confidence(
                message.content,
                category,
            ),
            created_at=message.created_at,
        )

    def _extract_with_llm(
        self,
        message: Message,
        candidates: list[MemoryCandidate],
    ) :
        prompt = self._build_prompt(message.content)

        try:
            response = self.provider.generate(prompt)
        except Exception as exc:
            raise ProviderExtractionError(list(candidates), exc) from exc

        extraction = parse_extraction(response)

        if not extraction.is_memory:
            return None

        return self._to_memory_candidate(
            extraction,
            message,
        )

    def _to_memory_candidate(
        self,
        extraction: MemoryExtraction,
        message: Message,
    ):
        return MemoryCandidate(
            content=extraction.content,
            importance=extraction.importance,
            context=extraction.context,
            sentiment=extraction.sentiment,
            interpretation=extraction.interpretation,
            confidence=extraction.confidence,
            created_at=message.created_at,
        )

    @staticmethod
    def _build_prompt(content: str):
        return f"""
You are the memory extraction module of MNEMOS.

Determine whether the user message contains personal information
that is relevant enough to be remembered.

Return ONLY valid JSON.
Do not use markdown.
Do not add explanations.
Do not add fields outside the specified schema.

Required fields:

is_memory: boolean
content: concise factual summary of what should be remembered
importance: integer from 1 to 10
context: context or category of the memory
sentiment: explicitly expressed sentiment, or null
interpretation: why this information may be relevant as a memory
confidence: number from 0.0 to 1.0

User message:
{content}
""".strip()

    def _classify(self, content: str):
        normalized = self._normalize(content)

        for category, patterns in self.CATEGORY_PATTERNS.items():
            if any(
                re.search(pattern, normalized)
                for pattern in patterns
            ):
                return category

        return None

    def _estimate_confidence(
        self,
        content: str,
        category: str,
    ):
        normalized = self._normalize(content)
        patterns = self.CATEGORY_PATTERNS[category]

        matches = sum(
            bool(re.search(pattern, normalized))
            for pattern in patterns
        )

        return min(0.5 + matches * 0.15, 1.0)

    @staticmethod
    def _normalize(content: str):
        return " ".join(content.lower().split())
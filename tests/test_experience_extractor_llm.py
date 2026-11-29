import json

import pytest
import requests

from src.agent.conversation import Conversation, MessageRole
from src.agent.experience_extractor import (
    ExperienceExtractor,
    ExtractionParseError,
    ProviderExtractionError,
)
from src.intelligence.provider import LLMProvider

class FakeLLMProvider(LLMProvider):

    def __init__(self, response: str):
        self.response = response
        self.last_prompt = None

    def generate(self, prompt: str):
        self.last_prompt = prompt
        return self.response

class SequenceLLMProvider(LLMProvider):

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, prompt: str):
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        response = self.responses[index]
        if isinstance(response, Exception):
            raise response
        return response

class UnavailableLLMProvider(LLMProvider):

    def generate(self, prompt: str):
        raise requests.ConnectionError("ollama is unreachable")

def llm_response(**overrides):
    payload = {
        "is_memory": True,
        "content": "O usuário começou a estudar Java.",
        "importance": 8,
        "context": "learning",
        "sentiment": "motivated",
        "interpretation": "Novo objetivo de aprendizado.",
        "confidence": 0.95,
    }
    payload.update(overrides)
    return json.dumps(payload)

def test_extractor_uses_llm_provider():
    provider = FakeLLMProvider(
        """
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
    )

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Comecei a estudar Java hoje.",
    )

    extractor = ExperienceExtractor(provider)
    candidates = extractor.extract(conversation)

    assert len(candidates) == 1
    assert candidates[0].content == (
        "O usuário começou a estudar Java."
    )
    assert candidates[0].importance == 8
    assert candidates[0].context == "learning"
    assert candidates[0].sentiment == "motivated"
    assert candidates[0].confidence == 0.95


def test_extractor_discards_non_memory_messages():
    provider = FakeLLMProvider(
        """
        {
            "is_memory": false,
            "content": "Não há uma memória relevante nesta mensagem.",
            "importance": 1,
            "context": "none",
            "sentiment": null,
            "interpretation": "A mensagem não contém informação pessoal relevante.",
            "confidence": 0.97
        }
        """
    )

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Qual é a diferença entre Java e Python?",
    )

    extractor = ExperienceExtractor(provider)
    candidates = extractor.extract(conversation)

    assert candidates == []


def test_extractor_sends_message_to_provider():
    provider = FakeLLMProvider(
        """
        {
            "is_memory": true,
            "content": "O usuário começou a estudar Java.",
            "importance": 8,
            "context": "learning",
            "sentiment": null,
            "interpretation": "Novo objetivo de aprendizado.",
            "confidence": 0.9
        }
        """
    )

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Comecei a estudar Java.",
    )

    extractor = ExperienceExtractor(provider)
    extractor.extract(conversation)

    assert provider.last_prompt is not None
    assert "Comecei a estudar Java." in provider.last_prompt
    assert "Return ONLY valid JSON." in provider.last_prompt


def test_extractor_discards_minimal_not_a_memory_payload():
    provider = FakeLLMProvider('{"is_memory": false}')

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Qual é a diferença entre Java e Python?",
    )

    extractor = ExperienceExtractor(provider)
    outcome = extractor.extract_outcome(conversation)

    assert outcome.candidates == []
    assert outcome.failures == []


def test_extractor_discards_not_a_memory_payload_with_full_fields():
    provider = FakeLLMProvider(
        """
        {
            "is_memory": false,
            "content": "Não há uma memória relevante nesta mensagem.",
            "importance": 1,
            "context": "none",
            "sentiment": null,
            "interpretation": "A mensagem não contém informação pessoal relevante.",
            "confidence": 0.97
        }
        """
    )

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Qual é a diferença entre Java e Python?",
    )

    extractor = ExperienceExtractor(provider)
    outcome = extractor.extract_outcome(conversation)

    assert outcome.candidates == []
    assert outcome.failures == []


def test_extractor_ignores_extra_fields():
    provider = FakeLLMProvider(
        """
        {
            "is_memory": true,
            "content": "O usuário começou a estudar Java.",
            "importance": 8,
            "context": "learning",
            "sentiment": "motivated",
            "interpretation": "Novo objetivo de aprendizado.",
            "confidence": 0.95,
            "unexpected": "value"
        }
        """
    )

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Comecei a estudar Java.",
    )

    extractor = ExperienceExtractor(provider)
    candidates = extractor.extract(conversation)

    assert len(candidates) == 1
    assert candidates[0].content == "O usuário começou a estudar Java."


def test_extractor_keeps_valid_messages_when_one_fails_to_parse():
    provider = SequenceLLMProvider(
        """
        {
            "is_memory": true,
            "content": "O usuário começou a estudar Java.",
            "importance": 8,
            "context": "learning",
            "sentiment": "motivated",
            "interpretation": "Novo objetivo de aprendizado.",
            "confidence": 0.95
        }
        """,
        "{not valid json",
    )

    conversation = Conversation()
    conversation.add_message(MessageRole.USER, "Comecei a estudar Java.")
    conversation.add_message(MessageRole.USER, "Mensagem quebrada.")

    extractor = ExperienceExtractor(provider)
    outcome = extractor.extract_outcome(conversation)

    assert len(outcome.candidates) == 1
    assert outcome.candidates[0].content == "O usuário começou a estudar Java."
    assert len(outcome.failures) == 1
    assert outcome.failures[0].message_id == (
        conversation.get_messages()[1].id
    )


def test_extractor_reports_invalid_values_in_known_fields():
    provider = FakeLLMProvider(
        """
        {
            "is_memory": true,
            "content": "O usuário começou a estudar Java.",
            "importance": 15,
            "context": "learning",
            "sentiment": "motivated",
            "interpretation": "Novo objetivo de aprendizado.",
            "confidence": 0.95
        }
        """
    )

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Comecei a estudar Java.",
    )

    extractor = ExperienceExtractor(provider)
    outcome = extractor.extract_outcome(conversation)

    assert outcome.candidates == []
    assert len(outcome.failures) == 1


def test_extractor_propagates_provider_failures():
    provider = UnavailableLLMProvider()

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Comecei a estudar Java.",
    )

    extractor = ExperienceExtractor(provider)

    with pytest.raises(requests.ConnectionError):
        extractor.extract(conversation)


def test_extractor_propagates_the_original_provider_error_object():
    error = requests.ConnectionError("ollama is unreachable")
    provider = SequenceLLMProvider(error)

    conversation = Conversation()
    conversation.add_message(MessageRole.USER, "Comecei a estudar Java.")

    extractor = ExperienceExtractor(provider)

    with pytest.raises(requests.ConnectionError) as exc_info:
        extractor.extract(conversation)

    assert exc_info.value is error


def test_provider_failure_carries_the_candidates_extracted_so_far():
    provider = SequenceLLMProvider(
        llm_response(content="Memória válida."),
        requests.ConnectionError("ollama is unreachable"),
    )

    conversation = Conversation()
    conversation.add_message(MessageRole.USER, "Mensagem válida.")
    conversation.add_message(MessageRole.USER, "Mensagem que falha.")

    extractor = ExperienceExtractor(provider)

    with pytest.raises(ProviderExtractionError) as exc_info:
        extractor.extract_outcome(conversation)

    error = exc_info.value

    assert len(error.candidates) == 1
    assert error.candidates[0].content == "Memória válida."
    assert error.original_error is provider.responses[1]
    assert error.__cause__ is provider.responses[1]


def test_provider_failure_is_not_a_parse_failure():
    provider = SequenceLLMProvider(requests.ConnectionError("ollama is unreachable"))

    conversation = Conversation()
    conversation.add_message(MessageRole.USER, "Mensagem.")

    extractor = ExperienceExtractor(provider)

    with pytest.raises(ProviderExtractionError) as exc_info:
        extractor.extract_outcome(conversation)

    assert not isinstance(exc_info.value, ExtractionParseError)
    assert isinstance(exc_info.value.original_error, requests.ConnectionError)


def test_provider_failure_message_does_not_expose_the_response():
    provider = SequenceLLMProvider(requests.ConnectionError("ollama is unreachable"))

    conversation = Conversation()
    conversation.add_message(MessageRole.USER, "Mensagem privada.")

    extractor = ExperienceExtractor(provider)

    with pytest.raises(ProviderExtractionError) as exc_info:
        extractor.extract_outcome(conversation)

    assert "Mensagem privada." not in str(exc_info.value)


def test_extractor_discards_not_a_memory_payload_with_out_of_range_values():
    provider = FakeLLMProvider('{"is_memory": false, "importance": 15}')

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Qual é a diferença entre Java e Python?",
    )

    extractor = ExperienceExtractor(provider)
    outcome = extractor.extract_outcome(conversation)

    assert outcome.candidates == []
    assert outcome.failures == []


def test_extractor_still_reports_invalid_types_for_a_not_a_memory_payload():
    provider = FakeLLMProvider('{"is_memory": false, "importance": "not a number"}')

    conversation = Conversation()
    conversation.add_message(
        MessageRole.USER,
        "Qual é a diferença entre Java e Python?",
    )

    extractor = ExperienceExtractor(provider)
    outcome = extractor.extract_outcome(conversation)

    assert outcome.candidates == []
    assert len(outcome.failures) == 1
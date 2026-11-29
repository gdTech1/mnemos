import json
import sqlite3

import pytest
import requests

from src.agent.agent import MemoryAgent
from src.agent.conversation import Conversation, MessageRole
from src.agent.experience_extractor import (
    ExperienceExtractor,
    ExtractionOutcome,
)
from src.intelligence.provider import LLMProvider
from src.memory.candidate import MemoryCandidate
from src.memory.memory import MemoryStatus
from src.memory.memory_manager import MemoryManager


class SequenceProvider(LLMProvider):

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


class FalsyExtractor(ExperienceExtractor):

    def __bool__(self):
        return False

    def extract_outcome(self, conversation):
        return ExtractionOutcome(
            candidates=[
                MemoryCandidate(
                    content="Memória do extrator fornecido.",
                    importance=5,
                    context="test",
                    interpretation="Test interpretation.",
                    confidence=0.9,
                )
            ],
            failures=[],
        )


class FailingRepository:

    def __init__(self, error):
        self.error = error
        self.saved = []

    def save_memory(self, memory):
        self.saved.append(memory)
        raise self.error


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


def build_conversation(*contents):
    conversation = Conversation()
    for content in contents:
        conversation.add_message(MessageRole.USER, content)
    return conversation


def test_flow_persists_the_memory_in_the_database(repository):
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(SequenceProvider(llm_response())),
    )

    result = agent.process_conversation(
        build_conversation("Comecei a estudar Java.")
    )

    assert len(result.created_memories) == 1
    assert len(repository.get_all_memories()) == 1


def test_flow_reads_back_the_created_memory(repository):
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(SequenceProvider(llm_response())),
    )

    result = agent.process_conversation(
        build_conversation("Comecei a estudar Java.")
    )

    created = result.created_memories[0]
    stored = repository.get_memory(created.id)

    assert stored is not None
    assert stored.content == created.content
    assert stored.importance == created.importance
    assert stored.context == created.context
    assert stored.sentiment == created.sentiment
    assert stored.interpretation == created.interpretation
    assert stored.created_at == created.created_at
    assert stored.status == MemoryStatus.TEMPORARY
    assert stored.reviewed_at is None


def test_flow_creates_nothing_when_there_is_no_memory(repository):
    provider = SequenceProvider(llm_response(is_memory=False))
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    result = agent.process_conversation(
        build_conversation("Qual a diferença entre Java e Python?")
    )

    assert result.created_memories == []
    assert result.extraction_failures == []
    assert repository.get_all_memories() == []


def test_flow_processes_every_valid_message(repository):
    provider = SequenceProvider(
        llm_response(content="Primeira memória."),
        llm_response(content="Segunda memória."),
    )
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    result = agent.process_conversation(
        build_conversation("Primeira mensagem.", "Segunda mensagem.")
    )

    assert len(result.created_memories) == 2
    assert len(repository.get_all_memories()) == 2


def test_flow_keeps_valid_results_when_one_message_fails_to_parse(repository):
    provider = SequenceProvider(
        llm_response(content="Memória válida."),
        "{not valid json",
    )
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    result = agent.process_conversation(
        build_conversation("Mensagem válida.", "Mensagem quebrada.")
    )

    assert len(result.created_memories) == 1
    assert result.created_memories[0].content == "Memória válida."
    assert len(result.extraction_failures) == 1
    assert len(repository.get_all_memories()) == 1


def test_flow_reports_the_failed_message_id(repository):
    provider = SequenceProvider("{not valid json")
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )
    conversation = build_conversation("Mensagem quebrada.")

    result = agent.process_conversation(conversation)

    failure = result.extraction_failures[0]
    assert failure.message_id == conversation.get_messages()[0].id
    assert failure.error is not None


def test_flow_counts_the_candidates_discarded_by_the_threshold(repository):
    provider = SequenceProvider(llm_response(confidence=0.2))
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
        confidence_threshold=0.5,
    )

    result = agent.process_conversation(
        build_conversation("Mensagem de baixa confiança.")
    )

    assert result.created_memories == []
    assert result.discarded_candidates == 1
    assert repository.get_all_memories() == []


def test_flow_propagates_provider_failures(repository):
    provider = SequenceProvider(requests.ConnectionError("ollama is unreachable"))
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    with pytest.raises(requests.ConnectionError):
        agent.process_conversation(build_conversation("Mensagem qualquer."))

    assert repository.get_all_memories() == []


def test_flow_propagates_persistence_failures():
    repository = FailingRepository(sqlite3.OperationalError("database is locked"))
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(SequenceProvider(llm_response())),
    )

    with pytest.raises(sqlite3.OperationalError):
        agent.process_conversation(build_conversation("Mensagem qualquer."))

    assert len(repository.saved) == 1


def test_flow_does_not_write_through_the_memory_manager(repository):
    manager = MemoryManager()
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(SequenceProvider(llm_response())),
    )

    result = agent.process_conversation(
        build_conversation("Comecei a estudar Java.")
    )

    assert len(result.created_memories) == 1
    assert len(manager) == 0
    assert len(repository.get_all_memories()) == 1


def test_flow_preserves_the_candidate_identity(repository):
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(SequenceProvider(llm_response())),
    )

    result = agent.process_conversation(
        build_conversation("Comecei a estudar Java.")
    )

    created = result.created_memories[0]
    stored = repository.get_memory(created.id)

    assert stored.id == created.id
    assert stored.concepts.entities == []
    assert stored.concepts.topics == []
    assert stored.relationships == []


def test_flow_works_without_an_llm_provider(repository):
    agent = MemoryAgent(repository=repository)

    result = agent.process_conversation(
        build_conversation("Hoje eu comecei a estudar Rust.")
    )

    assert len(result.created_memories) == 1
    assert result.created_memories[0].content == "Hoje eu comecei a estudar Rust."
    assert result.created_memories[0].sentiment == "unspecified"
    assert result.created_memories[0].context == "experience"
    assert result.created_memories[0].status == MemoryStatus.TEMPORARY
    assert len(repository.get_all_memories()) == 1


def test_flow_persists_partial_candidates_before_the_provider_failure(repository):
    provider = SequenceProvider(
        llm_response(content="Memória válida."),
        requests.ConnectionError("ollama is unreachable"),
    )
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    conversation = build_conversation("Mensagem válida.", "Mensagem que falha.")

    with pytest.raises(requests.ConnectionError):
        agent.process_conversation(conversation)

    memories = repository.get_all_memories()

    assert len(memories) == 1
    assert memories[0].content == "Memória válida."


def test_flow_propagates_the_original_provider_error(repository):
    error = requests.ConnectionError("ollama is unreachable")
    provider = SequenceProvider(llm_response(), error)
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    with pytest.raises(requests.ConnectionError) as exc_info:
        agent.process_conversation(
            build_conversation("Mensagem válida.", "Mensagem que falha.")
        )

    assert exc_info.value is error


def test_flow_propagates_the_first_message_failure_without_partial_persistence(
    repository,
):
    error = requests.ConnectionError("ollama is unreachable")
    provider = SequenceProvider(error)
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    with pytest.raises(requests.ConnectionError) as exc_info:
        agent.process_conversation(build_conversation("Mensagem."))

    assert exc_info.value is error
    assert repository.get_all_memories() == []


def test_flow_reports_a_persistence_failure_during_partial_persistence():
    repository = FailingRepository(sqlite3.OperationalError("database is locked"))
    provider = SequenceProvider(
        llm_response(content="Memória válida."),
        requests.ConnectionError("ollama is unreachable"),
    )
    agent = MemoryAgent(
        repository=repository,
        extractor=ExperienceExtractor(provider),
    )

    with pytest.raises(sqlite3.OperationalError) as exc_info:
        agent.process_conversation(
            build_conversation("Mensagem válida.", "Mensagem que falha.")
        )

    chain = []
    seen = set()
    error = exc_info.value
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(error)
        error = error.__cause__ or error.__context__

    assert any("ollama is unreachable" in str(item) for item in chain)


def test_agent_keeps_an_explicitly_provided_extractor(repository):
    extractor = FalsyExtractor()
    agent = MemoryAgent(repository=repository, extractor=extractor)

    assert agent.extractor is extractor

    result = agent.process_conversation(build_conversation("Mensagem."))

    assert len(result.created_memories) == 1
    assert result.created_memories[0].content == "Memória do extrator fornecido."

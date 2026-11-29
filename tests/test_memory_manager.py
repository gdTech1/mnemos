from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from src.memory.errors import MemoryNotFoundError
from src.memory.memory import MemoryStatus
from src.memory.memory_manager import MemoryManager


@pytest.fixture
def manager():
    return MemoryManager()


@pytest.fixture
def memory(manager):
    return manager.create_memory(
        content="Aprendi a linguagem Rust.",
        importance=7,
        context="experiencia",
        sentiment="positivo",
        interpretation="Valoriza linguagens de sistemas.",
    )


def test_create_memory_stores_the_memory(manager, memory):
    assert manager.get_memory(memory.id) is memory
    assert len(manager) == 1


def test_get_memory_returns_none_for_an_unknown_id(manager):
    assert manager.get_memory("inexistente") is None


def test_update_memory_changes_the_fields(manager, memory):
    updated = manager.update_memory(memory.id, content="Novo conteudo", importance=9)

    assert updated.content == "Novo conteudo"
    assert updated.importance == 9
    assert manager.get_memory(memory.id).content == "Novo conteudo"


def test_update_memory_rejects_the_id(manager, memory):
    with pytest.raises(ValueError, match="'id' cannot be modified"):
        manager.update_memory(memory.id, id="outro-id")


def test_update_memory_rejects_created_at(manager, memory):
    with pytest.raises(ValueError, match="'created_at' cannot be modified"):
        manager.update_memory(memory.id, created_at=datetime.now(timezone.utc))


def test_update_memory_rejects_unknown_fields(manager, memory):
    with pytest.raises(ValueError, match="not a valid Memory field"):
        manager.update_memory(memory.id, inexistente="valor")


def test_update_memory_with_an_invalid_value_leaves_the_memory_unchanged(
    manager, memory
):
    with pytest.raises(ValidationError):
        manager.update_memory(memory.id, content="ALTERADO", importance=99)

    assert manager.get_memory(memory.id).content == "Aprendi a linguagem Rust."
    assert manager.get_memory(memory.id).importance == 7


def test_review_memory_sets_the_review_timestamp_and_the_status(manager, memory):
    reviewed = manager.review_memory(memory.id)

    assert reviewed.reviewed_at is not None
    assert reviewed.status == MemoryStatus.CONSOLIDATED


def test_review_memory_accepts_an_explicit_status(manager, memory):
    reviewed = manager.review_memory(memory.id, new_status=MemoryStatus.REVIEW_PENDING)

    assert reviewed.status == MemoryStatus.REVIEW_PENDING


def test_review_memory_never_reviews_before_the_creation_time(manager, memory):
    reviewed = manager.review_memory(memory.id)

    assert reviewed.reviewed_at >= reviewed.created_at


def test_archive_memory_sets_the_archived_status(manager, memory):
    archived = manager.archive_memory(memory.id)

    assert archived.status == MemoryStatus.ARCHIVED


def test_list_memories_returns_everything(manager, memory):
    manager.create_memory(
        content="Outra memoria",
        importance=3,
        context="fato",
        sentiment="neutro",
        interpretation="Registro adicional.",
    )

    assert len(manager.list_memories()) == 2


def test_list_memories_filters_by_status(manager, memory):
    manager.archive_memory(memory.id)

    assert manager.list_memories(status=MemoryStatus.ARCHIVED) == [memory]
    assert manager.list_memories(status=MemoryStatus.TEMPORARY) == []


def test_update_memory_raises_for_an_unknown_id(manager):
    with pytest.raises(MemoryNotFoundError):
        manager.update_memory("inexistente", content="qualquer")


def test_review_memory_raises_for_an_unknown_id(manager):
    with pytest.raises(MemoryNotFoundError):
        manager.review_memory("inexistente")


def test_archive_memory_raises_for_an_unknown_id(manager):
    with pytest.raises(MemoryNotFoundError):
        manager.archive_memory("inexistente")


def test_memory_not_found_error_is_a_lookup_error():
    error = MemoryNotFoundError("abc")

    assert isinstance(error, LookupError)
    assert error.memory_id == "abc"
    assert str(error) == "Memory with ID 'abc' not found."


def test_the_error_message_is_not_double_quoted():
    assert '"' not in str(MemoryNotFoundError("abc"))

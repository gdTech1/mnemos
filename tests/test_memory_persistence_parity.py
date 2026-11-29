from datetime import datetime, timezone

import pytest

from src.memory.errors import MemoryNotFoundError
from src.memory.memory import MemoryStatus
from src.memory.memory_manager import MemoryManager


@pytest.fixture
def manager():
    return MemoryManager()


def create_memory(manager, **overrides):
    fields = {
        "content": "Aprendi a linguagem Rust.",
        "importance": 7,
        "context": "experiencia",
        "sentiment": "positivo",
        "interpretation": "Valoriza linguagens de sistemas.",
    }
    fields.update(overrides)
    return manager.create_memory(**fields)


def test_both_layers_raise_the_same_not_found_error(manager, repository):
    with pytest.raises(MemoryNotFoundError) as manager_error:
        manager.update_memory("inexistente", content="qualquer")

    with pytest.raises(MemoryNotFoundError) as repository_error:
        repository.update_memory(
            manager.create_memory(
                content="tmp",
                importance=1,
                context="c",
                sentiment="s",
                interpretation="i",
            )
        )

    assert type(manager_error.value) is type(repository_error.value)
    assert MemoryNotFoundError is manager_error.value.__class__


def test_a_memory_created_in_the_manager_survives_the_repository_round_trip(
    manager, repository
):
    memory = create_memory(manager, relationships=["outra"])

    repository.save_memory(memory)
    loaded = repository.get_memory(memory.id)

    assert loaded == memory
    assert loaded.relationships == ["outra"]


def test_created_at_is_immutable_in_both_layers(manager, repository):
    memory = create_memory(manager)
    repository.save_memory(memory)

    with pytest.raises(ValueError, match="'created_at' cannot be modified"):
        manager.update_memory(
            memory.id, created_at=datetime(2020, 1, 1, tzinfo=timezone.utc)
        )

    tampered = memory.model_copy(
        update={"created_at": datetime(2020, 1, 1, tzinfo=timezone.utc)}
    )
    with pytest.raises(ValueError, match="'created_at' cannot be modified"):
        repository.update_memory(tampered)


def test_a_review_in_the_manager_is_visible_in_the_repository(manager, repository):
    memory = create_memory(manager)
    repository.save_memory(memory)

    reviewed = manager.review_memory(memory.id, new_status=MemoryStatus.CONSOLIDATED)
    repository.update_memory(reviewed)

    stored = repository.get_memory(memory.id)

    assert stored.status == MemoryStatus.CONSOLIDATED
    assert stored.reviewed_at is not None
    assert stored.reviewed_at == reviewed.reviewed_at


def test_status_filters_agree_between_the_two_layers(manager, repository):
    temporary = create_memory(manager, content="Temporaria")
    archived = create_memory(manager, content="Arquivada")
    manager.archive_memory(archived.id)
    repository.save_memory(temporary)
    repository.save_memory(archived)

    manager_archived = manager.list_memories(status=MemoryStatus.ARCHIVED)
    repository_archived = repository.list_memories(status=MemoryStatus.ARCHIVED)

    assert [memory.content for memory in manager_archived] == ["Arquivada"]
    assert [memory.content for memory in repository_archived] == ["Arquivada"]

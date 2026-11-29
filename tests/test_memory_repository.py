import json
from datetime import datetime, timedelta, timezone

import pytest

from src.memory.errors import (
    MemoryAlreadyExistsError,
    MemoryDeserializationError,
    MemoryNotFoundError,
)
from src.memory.memory import ConceptCollection, Memory, MemoryStatus


def make_memory(**overrides):
    fields = {
        "content": "Aprendi a linguagem Rust.",
        "importance": 7,
        "context": "experiencia",
        "sentiment": "positivo",
        "interpretation": "Valoriza linguagens de sistemas.",
    }
    fields.update(overrides)
    return Memory(**fields)


def insert_raw_row(database, **overrides):
    row = {
        "id": "linha-bruta",
        "content": "conteudo",
        "concepts": json.dumps({"entities": [], "topics": []}),
        "relationships": json.dumps([]),
        "importance": 5,
        "context": "contexto",
        "sentiment": "neutro",
        "interpretation": "interpretacao",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reviewed_at": None,
        "status": MemoryStatus.TEMPORARY.value,
    }
    row.update(overrides)

    conn = database.connect()
    conn.execute(
        """
        INSERT INTO memories
            (id, content, concepts, relationships, importance, context,
             sentiment, interpretation, created_at, reviewed_at, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["id"],
            row["content"],
            row["concepts"],
            row["relationships"],
            row["importance"],
            row["context"],
            row["sentiment"],
            row["interpretation"],
            row["created_at"],
            row["reviewed_at"],
            row["status"],
        ),
    )
    conn.commit()


def test_save_and_get_preserves_every_field(repository):
    memory = make_memory(
        concepts=ConceptCollection(entities=["Rust"], topics=["sistemas"]),
        relationships=["outra-memoria"],
    )

    repository.save_memory(memory)

    assert repository.get_memory(memory.id) == memory


def test_round_trip_preserves_a_non_utc_offset(repository):
    memory = make_memory(
        created_at=datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone(timedelta(hours=-3)))
    )

    repository.save_memory(memory)
    loaded = repository.get_memory(memory.id)

    assert loaded.created_at.utcoffset() == timedelta(hours=-3)
    assert loaded.created_at == memory.created_at


def test_round_trip_preserves_the_review_timestamp(repository):
    created_at = datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone.utc)
    memory = make_memory(created_at=created_at, reviewed_at=created_at + timedelta(days=2))

    repository.save_memory(memory)
    loaded = repository.get_memory(memory.id)

    assert loaded.reviewed_at == memory.reviewed_at
    assert loaded.reviewed_at.utcoffset() == timedelta(0)


@pytest.mark.parametrize("status", list(MemoryStatus))
def test_round_trip_preserves_every_status(repository, status):
    memory = make_memory(status=status)

    repository.save_memory(memory)

    assert repository.get_memory(memory.id).status == status


def test_get_memory_returns_none_for_an_unknown_id(repository):
    assert repository.get_memory("inexistente") is None


def test_saving_the_same_id_twice_raises_a_domain_error(repository):
    memory = make_memory()

    repository.save_memory(memory)

    with pytest.raises(MemoryAlreadyExistsError) as exc_info:
        repository.save_memory(memory)

    assert exc_info.value.memory_id == memory.id
    assert len(repository.get_all_memories()) == 1


def test_the_duplicate_error_is_not_a_raw_sqlite_error(repository):
    memory = make_memory()
    repository.save_memory(memory)

    with pytest.raises(MemoryAlreadyExistsError):
        repository.save_memory(memory)


def test_update_memory_changes_the_stored_values(repository):
    memory = make_memory()
    repository.save_memory(memory)

    updated = make_memory(
        id=memory.id,
        content="Conteudo revisado",
        importance=9,
        created_at=memory.created_at,
    )
    repository.update_memory(updated)

    assert repository.get_memory(memory.id).content == "Conteudo revisado"
    assert repository.get_memory(memory.id).importance == 9


def test_update_memory_cannot_change_the_creation_timestamp(repository):
    memory = make_memory()
    repository.save_memory(memory)

    tampered = make_memory(
        id=memory.id,
        created_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )

    with pytest.raises(ValueError, match="'created_at' cannot be modified"):
        repository.update_memory(tampered)

    assert repository.get_memory(memory.id).created_at == memory.created_at


def test_update_memory_reports_a_naive_stored_timestamp_as_a_domain_error(
    repository, database
):
    memory = make_memory()
    repository.save_memory(memory)

    conn = database.connect()
    conn.execute(
        "UPDATE memories SET created_at = ? WHERE id = ?",
        ("2026-03-15T10:30:00", memory.id),
    )
    conn.commit()

    with pytest.raises(MemoryDeserializationError) as exc_info:
        repository.update_memory(memory)

    assert exc_info.value.memory_id == memory.id
    assert "cannot be modified" not in str(exc_info.value)
    assert "timezone-aware" in str(exc_info.value)


def test_update_memory_raises_for_an_unknown_id(repository):
    with pytest.raises(MemoryNotFoundError):
        repository.update_memory(make_memory())


def test_delete_memory_removes_the_row(repository):
    memory = make_memory()
    repository.save_memory(memory)

    repository.delete_memory(memory.id)

    assert repository.get_memory(memory.id) is None
    assert repository.get_all_memories() == []


def test_delete_memory_raises_for_an_unknown_id(repository):
    with pytest.raises(MemoryNotFoundError):
        repository.delete_memory("inexistente")


def test_get_all_memories_returns_every_stored_memory(repository):
    first = make_memory(content="Primeira")
    second = make_memory(content="Segunda")
    repository.save_memory(first)
    repository.save_memory(second)

    assert {memory.content for memory in repository.get_all_memories()} == {
        "Primeira",
        "Segunda",
    }


def test_list_memories_filters_by_status(repository):
    temporary = make_memory(content="Temporaria")
    archived = make_memory(content="Arquivada", status=MemoryStatus.ARCHIVED)
    repository.save_memory(temporary)
    repository.save_memory(archived)

    listed = repository.list_memories(status=MemoryStatus.ARCHIVED)

    assert [memory.content for memory in listed] == ["Arquivada"]


def test_list_memories_without_a_filter_returns_everything(repository):
    repository.save_memory(make_memory(content="Primeira"))
    repository.save_memory(make_memory(content="Segunda"))

    assert len(repository.list_memories()) == 2


@pytest.mark.parametrize(
    "corruption",
    [
        {"concepts": "{NAO_E_JSON"},
        {"relationships": "{NAO_E_JSON"},
        {"status": "status_inventado"},
        {"created_at": "NAO_E_DATA"},
        {"reviewed_at": "NAO_E_DATA"},
        {"importance": 99},
        {"content": ""},
    ],
)
def test_get_memory_reports_a_corrupted_row_as_a_domain_error(
    repository, database, corruption
):
    insert_raw_row(database, **corruption)

    with pytest.raises(MemoryDeserializationError) as exc_info:
        repository.get_memory("linha-bruta")

    assert exc_info.value.memory_id == "linha-bruta"


def test_get_all_memories_skips_corrupted_rows(repository, database):
    repository.save_memory(make_memory(content="Integra"))
    insert_raw_row(database, concepts="{NAO_E_JSON")

    memories = repository.get_all_memories()

    assert [memory.content for memory in memories] == ["Integra"]


def test_the_repository_uses_the_shared_not_found_error(repository):
    from src.memory.memory_manager import MemoryNotFoundError as ManagerError

    assert MemoryNotFoundError is ManagerError


def test_data_survives_a_new_connection(tmp_path):
    from src.storage.sqlite.database import Database
    from src.storage.sqlite.memory_repository import MemoryRepository

    db_path = tmp_path / "persistente.db"

    first = Database(db_path)
    MemoryRepository(first).save_memory(make_memory(content="Persistente"))
    first.close()

    second = Database(db_path)
    memories = MemoryRepository(second).get_all_memories()

    assert [memory.content for memory in memories] == ["Persistente"]
    second.close()

from pathlib import Path

import pytest

from src.storage.sqlite.database import DEFAULT_DB_PATH, Database


def test_connect_returns_the_same_connection(database):
    assert database.connect() is database.connect()


def test_initialize_is_idempotent(database):
    database.initialize()
    database.initialize()

    table_count = database.connect().execute(
        "SELECT COUNT(*) FROM sqlite_master "
        "WHERE type = 'table' AND name = 'memories'"
    ).fetchone()[0]

    assert table_count == 1


def test_initialize_creates_the_memories_table(database):
    columns = [
        row[1] for row in database.connect().execute("PRAGMA table_info(memories)")
    ]

    assert columns == [
        "id",
        "content",
        "concepts",
        "relationships",
        "importance",
        "context",
        "sentiment",
        "interpretation",
        "created_at",
        "reviewed_at",
        "status",
    ]


def test_context_manager_closes_the_connection(tmp_path):
    with Database(tmp_path / "ctx.db") as db:
        assert db.connect() is not None

    assert db._connection is None


def test_context_manager_propagates_exceptions(tmp_path):
    with pytest.raises(RuntimeError, match="boom"):
        with Database(tmp_path / "boom.db"):
            raise RuntimeError("boom")


def test_close_then_connect_reopens_the_connection(database):
    first = database.connect()
    database.close()

    assert database._connection is None

    second = database.connect()

    assert second is not first
    assert second.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_close_is_safe_when_never_connected(tmp_path):
    db = Database(tmp_path / "unused.db")

    db.close()


def test_memory_database_does_not_create_anything_on_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    db = Database(":memory:")

    assert db.db_path == Path(":memory:")
    assert list(tmp_path.iterdir()) == []


def test_absolute_path_is_independent_of_the_working_directory(tmp_path, monkeypatch):
    db_path = tmp_path / "absolute.db"
    db = Database(db_path)
    db.initialize()

    monkeypatch.chdir(tmp_path)

    assert db.db_path == db_path
    assert db.db_path.is_absolute()
    db.close()


def test_relative_path_is_resolved_against_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    db = Database(Path("relative.db"))

    assert db.db_path == Path("relative.db")
    assert db.db_path.is_absolute() is False
    db.close()


def test_default_db_path_is_relative_to_the_working_directory():
    assert DEFAULT_DB_PATH == Path("data/mnemos.db")
    assert DEFAULT_DB_PATH.is_absolute() is False

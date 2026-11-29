import pytest

from src.storage.sqlite.database import Database
from src.storage.sqlite.memory_repository import MemoryRepository


@pytest.fixture
def database(tmp_path):
    """A Database backed by a file inside pytest's temporary directory.

    A file is used on purpose instead of ':memory:': reopening a ':memory:'
    database silently discards every row, so file-backed databases are the only
    way to exercise persistence the way the application does.
    """
    db = Database(tmp_path / "mnemos.db")
    db.initialize()
    yield db
    db.close()


@pytest.fixture
def repository(database):
    return MemoryRepository(database)

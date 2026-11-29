from __future__ import annotations
import json
import logging
import sqlite3
from datetime import datetime
from .database import Database
from ...memory.errors import (
    MemoryAlreadyExistsError,
    MemoryDeserializationError,
    MemoryNotFoundError,
)
from ...memory.memory import ConceptCollection, Memory, MemoryStatus

logger = logging.getLogger(__name__)


class MemoryRepository:
    def __init__(self, database: Database):
        self._database = database
        self._database.initialize()

    def save_memory(self, memory: Memory):
        conn = self._database.connect()
        try:
            conn.execute(
                """
                INSERT INTO memories
                    (id, content, concepts, relationships, importance, context,
                     sentiment, interpretation, created_at, reviewed_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._to_row(memory),
            )
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            if "memories.id" in str(exc):
                raise MemoryAlreadyExistsError(memory.id) from exc
            raise
        conn.commit()

    def get_memory(self, memory_id: str):
        conn = self._database.connect()
        row = conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return self._from_row(row)

    def get_all_memories(self):
        conn = self._database.connect()
        rows = conn.execute("SELECT * FROM memories").fetchall()
        return self._rows_to_memories(rows)

    def list_memories(self, status: MemoryStatus | None = None):
        conn = self._database.connect()
        if status is None:
            rows = conn.execute("SELECT * FROM memories").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM memories WHERE status = ?", (status.value,)
            ).fetchall()
        return self._rows_to_memories(rows)

    def update_memory(self, memory: Memory):
        conn = self._database.connect()
        existing = conn.execute(
            "SELECT created_at FROM memories WHERE id = ?", (memory.id,)
        ).fetchone()
        if existing is None:
            raise MemoryNotFoundError(memory.id)

        try:
            stored_created_at = datetime.fromisoformat(existing["created_at"])
        except (TypeError, ValueError) as exc:
            raise MemoryDeserializationError(
                memory.id, f"invalid created_at: {exc}"
            ) from exc

        if (
            stored_created_at.tzinfo is None
            or stored_created_at.utcoffset() is None
        ):
            raise MemoryDeserializationError(
                memory.id, "stored created_at is not timezone-aware."
            )

        if stored_created_at != memory.created_at:
            raise ValueError("Field 'created_at' cannot be modified.")

        cursor = conn.execute(
            """
            UPDATE memories
            SET content = ?, concepts = ?, relationships = ?, importance = ?,
                context = ?, sentiment = ?, interpretation = ?,
                reviewed_at = ?, status = ?
            WHERE id = ?
            """,
            (
                memory.content,
                json.dumps(memory.concepts.model_dump()),
                json.dumps(memory.relationships),
                memory.importance,
                memory.context,
                memory.sentiment,
                memory.interpretation,
                memory.reviewed_at.isoformat() if memory.reviewed_at else None,
                memory.status.value,
                memory.id,
            ),
        )
        conn.commit()
        if cursor.rowcount == 0:
            raise MemoryNotFoundError(memory.id)

    def delete_memory(self, memory_id: str):
        conn = self._database.connect()
        cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        conn.commit()
        if cursor.rowcount == 0:
            raise MemoryNotFoundError(memory_id)

    def _rows_to_memories(self, rows) -> list[Memory]:
        memories: list[Memory] = []
        for row in rows:
            try:
                memories.append(self._from_row(row))
            except MemoryDeserializationError as exc:
                logger.warning("Skipping corrupted memory row: %s", exc)
        return memories

    @staticmethod
    def _to_row(memory: Memory):
        return (
            memory.id,
            memory.content,
            json.dumps(memory.concepts.model_dump()),
            json.dumps(memory.relationships),
            memory.importance,
            memory.context,
            memory.sentiment,
            memory.interpretation,
            memory.created_at.isoformat(),
            memory.reviewed_at.isoformat() if memory.reviewed_at else None,
            memory.status.value,
        )

    @classmethod
    def _from_row(cls, row: sqlite3.Row) -> Memory:
        memory_id = row["id"]
        try:
            return Memory(
                id=memory_id,
                content=row["content"],
                concepts=ConceptCollection(**json.loads(row["concepts"])),
                relationships=json.loads(row["relationships"]),
                importance=row["importance"],
                context=row["context"],
                sentiment=row["sentiment"],
                interpretation=row["interpretation"],
                created_at=datetime.fromisoformat(row["created_at"]),
                reviewed_at=(
                    datetime.fromisoformat(row["reviewed_at"])
                    if row["reviewed_at"] is not None
                    else None
                ),
                status=MemoryStatus(row["status"]),
            )
        except (ValueError, TypeError) as exc:
            raise MemoryDeserializationError(memory_id, str(exc)) from exc

from __future__ import annotations


class MemoryNotFoundError(LookupError):
    """Raised when a memory with the specified ID does not exist."""

    def __init__(self, memory_id: str):
        super().__init__(f"Memory with ID '{memory_id}' not found.")
        self.memory_id = memory_id


class MemoryAlreadyExistsError(ValueError):
    """Raised when saving a memory whose ID is already stored."""

    def __init__(self, memory_id: str):
        super().__init__(f"Memory with ID '{memory_id}' already exists.")
        self.memory_id = memory_id


class MemoryDeserializationError(ValueError):
    """Raised when a stored row cannot be deserialized into a Memory."""

    def __init__(self, memory_id: str, reason: str):
        super().__init__(f"Memory with ID '{memory_id}' is corrupted: {reason}")
        self.memory_id = memory_id
        self.reason = reason

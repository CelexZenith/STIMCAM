"""Thread-safe latest-frame-wins queue (capacity=1)."""

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestFrameQueue(Generic[T]):
    """Single-slot queue that drops stale items when a newer frame arrives."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._item: T | None = None
        self.dropped_count: int = 0

    def push(self, item: T) -> None:
        """Store item, overwriting any unconsumed item and counting the drop."""
        with self._lock:
            if self._item is not None:
                self.dropped_count += 1
            self._item = item
            self._event.set()

    def pop(self, timeout: float = 0.01) -> T | None:
        """Wait up to timeout seconds for an item and remove it, or return None."""
        if not self._event.wait(timeout):
            return None
        with self._lock:
            item = self._item
            self._item = None
            self._event.clear()
            return item

    def clear(self) -> None:
        """Discard any pending item."""
        with self._lock:
            self._item = None
            self._event.clear()

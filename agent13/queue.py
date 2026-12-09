"""Agent queue - priority queue for processing items."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ItemStatus(Enum):
    """Status of a queue item."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"


@dataclass
class QueueItem:
    """An item in the agent queue."""

    id: int
    text: str
    priority: bool = False
    interrupt: bool = False  # Interrupt level - triggers agent loop break
    kind: str = (
        "prompt"  # "prompt", "journal_last", "journal_all", "clear", "load", "retry"
    )
    status: ItemStatus = ItemStatus.PENDING
    data: dict = None  # Optional metadata (e.g. {"mode": "all", "keep_turns": 3})
    # One-shot reasoning_effort for THIS item's turn only (the `?` prefix).
    # None = use the session level. Travels with the item so a queued `?`
    # message keeps its override no matter what else lands in the queue.
    reasoning_once: str | None = None


class AgentQueue:
    """Manages the queue of pending items for the agent to process.

    Items can be added with three priority levels:
    - Normal: appended to end of queue
    - High priority (!): inserted after interrupt items, before normal items
    - Interrupt (!!) inserted at front, triggers agent loop break

    Only one item is processed at a time.
    """

    def __init__(self):
        self.items: list[QueueItem] = []
        self.counter = 0
        self.current: Optional[QueueItem] = None

    def add(
        self,
        text: str,
        priority: bool = False,
        interrupt: bool = False,
        kind: str = "prompt",
        data: dict = None,
        reasoning_once: str | None = None,
    ) -> int:
        """Add item to queue. Returns item ID.

        Args:
            text: The message text
            priority: If True, insert after interrupt items, before normal items
            interrupt: If True, insert at front and trigger agent loop break
            data: Optional metadata dict carried with the item
            reasoning_once: One-shot reasoning_effort for this item's turn
                (the `?` prefix); None = use the session level

        Order (front to back): interrupt items -> priority items -> normal items
        """
        self.counter += 1
        item = QueueItem(
            id=self.counter,
            text=text,
            priority=priority or interrupt,
            interrupt=interrupt,
            kind=kind,
            data=data,
            reasoning_once=reasoning_once,
        )

        if interrupt:
            # Insert at front, after other interrupt items
            insert_at = 0
            for i, existing in enumerate(self.items):
                if existing.interrupt:
                    insert_at = i + 1
                else:
                    break
            self.items.insert(insert_at, item)
        elif priority:
            # Insert after all interrupt items, after existing priority items, before normal items
            insert_at = 0
            for i, existing in enumerate(self.items):
                if existing.interrupt or existing.priority:
                    insert_at = i + 1
                else:
                    break
            self.items.insert(insert_at, item)
        else:
            self.items.append(item)

        return item.id

    def peek_next(self) -> Optional[QueueItem]:
        """Return the next item that would be processed, without removing it.

        Returns None if queue is empty or an item is already running.
        Useful for pre-checks (e.g. polite lock acquisition) before
        committing to process an item via get_next().
        """
        if self.current is None and self.items:
            return self.items[0]
        return None

    def get_next(self) -> Optional[QueueItem]:
        """Get next item to process. Returns None if queue is empty or item is running."""
        if self.current is None and self.items:
            self.current = self.items.pop(0)
            self.current.status = ItemStatus.RUNNING
        return self.current

    def complete_current(self):
        """Mark current item as complete and clear it."""
        if self.current:
            self.current.status = ItemStatus.COMPLETE
            self.current = None

    def remove(self, item_id: int) -> bool:
        """Remove item from queue by ID. Returns True if found and removed."""
        for i, item in enumerate(self.items):
            if item.id == item_id:
                del self.items[i]
                return True
        return False

    def remove_at(self, index: int) -> Optional[QueueItem]:
        """Remove item at index (1-based). Returns the removed item or None."""
        if 1 <= index <= len(self.items):
            return self.items.pop(index - 1)
        return None

    def _insert_at_position(self, item: QueueItem) -> None:
        """Insert item at correct position based on its priority/interrupt flags.
        Preserves existing item (no new ID)."""
        if item.interrupt:
            # Insert at front, after other interrupt items
            insert_at = 0
            for i, existing in enumerate(self.items):
                if existing.interrupt:
                    insert_at = i + 1
                else:
                    break
            self.items.insert(insert_at, item)
        elif item.priority:
            # Insert after all interrupt items, after existing priority items
            insert_at = 0
            for i, existing in enumerate(self.items):
                if existing.interrupt or existing.priority:
                    insert_at = i + 1
                else:
                    break
            self.items.insert(insert_at, item)
        else:
            self.items.append(item)

    def set_priority(self, item_id: int, priority: bool) -> bool:
        """Change item priority. Returns True if item was found."""
        for i, item in enumerate(self.items):
            if item.id == item_id:
                if item.priority != priority:
                    # Remove from current position
                    del self.items[i]
                    # Update priority flag
                    item.priority = priority
                    # Re-insert at correct position (preserves item ID)
                    self._insert_at_position(item)
                return True
        return False

    def set_priority_at(self, index: int, priority: bool) -> bool:
        """Change priority of item at index (1-based). Returns True if successful."""
        if 1 <= index <= len(self.items):
            item = self.items[index - 1]
            if item.priority != priority:
                # Remove from current position
                del self.items[index - 1]
                # Update priority flag
                item.priority = priority
                # Re-insert at correct position (preserves item ID)
                self._insert_at_position(item)
            return True
        return False

    def set_interrupt(self, item_id: int, interrupt: bool) -> bool:
        """Change an item's interrupt (steering) level. Returns True if found.

        Promoting implies priority, matching ``add()``: an interrupt item is
        always also a priority item. Demoting leaves priority set, so the
        item drops back to the priority group rather than all the way to
        normal.
        """
        for i, item in enumerate(self.items):
            if item.id == item_id:
                if item.interrupt != interrupt:
                    # Remove from current position
                    del self.items[i]
                    # Update flags, then re-insert at the correct position
                    item.interrupt = interrupt
                    item.priority = item.priority or interrupt
                    self._insert_at_position(item)
                return True
        return False

    @property
    def pending_count(self) -> int:
        """Number of pending items in queue."""
        return len(self.items)

    @property
    def has_priority(self) -> bool:
        """Whether there are any priority items pending."""
        return any(item.priority for item in self.items)

    @property
    def has_interrupt(self) -> bool:
        """Whether there are any interrupt-level items pending."""
        return any(item.interrupt for item in self.items)

    def pop_interrupt_items(self) -> list[QueueItem]:
        """Remove and return all interrupt items from front of queue."""
        interrupt_items = []
        while self.items and self.items[0].interrupt:
            interrupt_items.append(self.items.pop(0))
        return interrupt_items

    def pop_priority_items(self) -> list[QueueItem]:
        """Remove and return all priority items from front of queue."""
        priority_items = []
        while self.items and self.items[0].priority:
            priority_items.append(self.items.pop(0))
        return priority_items

    def list_items(self) -> list[QueueItem]:
        """Return list of pending items (not including currently running)."""
        return list(self.items)

    def latest_pending(self) -> Optional[QueueItem]:
        """The most recently added pending item, or None.

        Keyed on ``id``, NOT list position: the queue reorders on insert
        (interrupt -> priority -> normal), so ``items[-1]`` is the last
        NORMAL item, which is not the one the user just typed.
        """
        return max(self.items, key=lambda item: item.id) if self.items else None

    def clear(self) -> int:
        """Clear all pending items. Returns count of cleared items."""
        count = len(self.items)
        self.items.clear()
        return count

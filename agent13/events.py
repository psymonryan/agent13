"""Agent event system for event-driven architecture."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Union

from typing import TypeAlias


class AgentEvent(Enum):
    """Event types emitted by the Agent during processing."""

    # Lifecycle
    STARTED = "started"
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"  # User cancelled the current operation
    PAUSED = "paused"  # Agent paused at a safe point
    RESUMED = "resumed"  # Agent resumed from pause

    # Queue
    QUEUE_UPDATE = "queue_update"
    ITEM_STARTED = "item_started"  # A queued item is now being processed

    # Messages
    USER_MESSAGE = "user_message"
    ASSISTANT_TOKEN = "assistant_token"
    ASSISTANT_REASONING = "assistant_reasoning"
    ASSISTANT_COMPLETE = "assistant_complete"

    # Tools
    TOOL_CALL = "tool_call"
    TOOL_CALL_STARTED = (
        "tool_call_started"  # Tool name known, arguments still streaming
    )
    TOOL_CALL_PENDING = (
        "tool_call_pending"  # Provider buffering a tool call: alive, no name yet
    )
    TOOL_RESULT = "tool_result"

    # Status
    STATUS_CHANGE = "status_change"
    ERROR = "error"
    NOTIFICATION = "notification"  # User notification with optional duration

    # Model
    MODEL_CHANGE = "model_change"

    # Token usage
    TOKEN_USAGE = "token_usage"
    CONTEXT_ESTIMATE = (
        "context_estimate"  # Estimated current context size at a safe point
    )

    # Journal
    JOURNAL_COMPACT = "journal_compact"  # History compacted via journal mode
    JOURNAL_RESULT = "journal_result"  # Journal command completed (success/failure)

    # Interrupt injection
    INTERRUPT_INJECTED = "interrupt_injected"  # Interrupt message injected mid-turn
    DEGENERATE_NUDGE = "degenerate_nudge"  # Degeneration guard nudged or gave up

    # Display
    CHAT_CLEAR = "chat_clear"  # Chat display cleared at a chain restart (display only, never history)
    CHAT_REBUILD = (
        "chat_rebuild"  # Rebuild chat display from current history (post chain-restart injection)
    )

    # Streaming
    STREAM_START = "stream_start"  # Emitted at start of each LLM stream

    # MCP events
    MCP_CONNECTING = "mcp_connecting"  # A connect/reload cycle has started
    MCP_SERVER_STARTED = "mcp_server_started"  # Server is being connected
    MCP_SERVER_READY = "mcp_server_ready"  # Server connected, tools available
    MCP_SERVER_ERROR = "mcp_server_error"  # Server connection failed
    MCP_SERVER_STDERR = "mcp_server_stderr"  # Server stderr output
    MCP_SERVER_WARNING = "mcp_server_warning"  # Non-fatal warning (e.g. MCP SDK fallback)

    # Deferred commands (processed at safe boundary between items)
    MESSAGES_CLEARED = "messages_cleared"  # /clear completed at safe boundary
    CONTEXT_LOADED = "context_loaded"  # /load completed at safe boundary

    # Polite mode (multi-agent lock coordination)
    POLITE_WAITING = (
        "polite_waiting"  # Waiting for shared provider lock (elapsed seconds)
    )
    POLITE_ACQUIRED = "polite_acquired"  # Lock won, turn proceeding
    # The wait ended WITHOUT the lock: cancelled (/polite off, re-key),
    # paused, or the item it was waiting FOR was deleted from the queue.
    # Without it a UI that shows "wait: Ns" has no event to clear on
    # and keeps the overlay up while the turn runs unlocked.
    POLITE_WAIT_ENDED = "polite_wait_ended"  # reason: "cancelled" | "paused" | "queue"


# ── The payload contract ─────────────────────────────────────────────────────
#
# What each event carries, declared ONCE.  ``emit()`` builds an
# AgentEventData, which validates against this table - so a payload that gains
# a typo'd key or loses a required one fails AT THE EMIT SITE, rather than
# rendering as an empty string or a zero three layers away in a front-end.
#
# Value = required (True) or optional (False).  An event absent from the table
# carries no payload; an event missing from it entirely is a bug, and raises.
#
# Derived from all 84 emit sites (core.py, journal.py, polite.py, mcp.py) on
# 2026-12-13.  The `field()` reader below is the other half of the same
# contract: asking for a key the event does not carry raises, instead of
# quietly returning a default.
EVENT_FIELDS: dict[AgentEvent, dict[str, bool]] = {
    AgentEvent.ASSISTANT_COMPLETE: {"reasoning": False, "text": False},
    AgentEvent.ASSISTANT_REASONING: {"source": False, "text": True},
    AgentEvent.ASSISTANT_TOKEN: {"text": True},
    AgentEvent.CHAT_CLEAR: {},
    AgentEvent.CHAT_REBUILD: {"system_line": False},
    AgentEvent.CONTEXT_ESTIMATE: {"estimated_tokens": True},
    AgentEvent.CONTEXT_LOADED: {
        "incomplete": True,
        "message": True,
        "success": True,
    },
    AgentEvent.DEGENERATE_NUDGE: {"action": True, "level": True, "message": True},
    AgentEvent.ERROR: {"error_type": True, "exception": True, "message": True},
    AgentEvent.INTERRUPTED: {},
    AgentEvent.INTERRUPT_INJECTED: {"item_id": True, "text": True},
    AgentEvent.ITEM_STARTED: {"item_id": True, "priority": True, "text": True},
    AgentEvent.JOURNAL_COMPACT: {
        # The /journal all sweep passes these three through
        # **event_extras (journal.py:_journal_all); a single-turn journal
        # passes none of them.
        "iteration": False,
        "mode": False,
        "retrospective": False,
        "summary": True,
        "tokens_after": True,
        "tokens_before": True,
        "total_turns": False,
    },
    AgentEvent.JOURNAL_RESULT: {"message": True, "success": True},
    AgentEvent.MCP_CONNECTING: {},
    AgentEvent.MCP_SERVER_ERROR: {"error": True, "server_name": True},
    AgentEvent.MCP_SERVER_READY: {"server_name": True, "tool_count": True},
    AgentEvent.MCP_SERVER_STARTED: {"server_name": True, "transport": True},
    AgentEvent.MCP_SERVER_STDERR: {"line": True, "server_name": True},
    # The only emit site is the SDK-2.0 fallback (mcp.py:_mcp_fallback_warning):
    # the server name plus the warning text the TUI renders.  It does NOT
    # carry tool_count - that key belongs to MCP_SERVER_READY.
    AgentEvent.MCP_SERVER_WARNING: {"server_name": True, "warning": True},
    AgentEvent.MESSAGES_CLEARED: {"count": True, "mode": True},
    # No emit site yet: declared so the table is TOTAL over the enum (an
    # event that raises "no declared payload" the first time anyone emits it
    # is a worse welcome than a schema that already exists).
    AgentEvent.MODEL_CHANGE: {"model": False},
    AgentEvent.NOTIFICATION: {"duration": False, "level": True, "message": True},
    AgentEvent.PAUSED: {},
    AgentEvent.POLITE_ACQUIRED: {},
    AgentEvent.POLITE_WAITING: {"elapsed": True},
    AgentEvent.POLITE_WAIT_ENDED: {"reason": True},
    AgentEvent.QUEUE_UPDATE: {"count": True, "current": True},
    AgentEvent.RESUMED: {},
    AgentEvent.STARTED: {},
    AgentEvent.STATUS_CHANGE: {"status": True},
    AgentEvent.STOPPED: {},
    AgentEvent.STREAM_START: {"source": True},
    AgentEvent.TOKEN_USAGE: {
        "cached_tokens": False,
        "completion_tokens": True,
        "content_chars": False,
        "effort_sent": False,
        "prompt_tokens": True,
        "reasoning_chars": False,
        "source": False,
        "total_tokens": True,
    },
    AgentEvent.TOOL_CALL: {"arguments": True, "name": True, "seq": False},
    AgentEvent.TOOL_CALL_PENDING: {},
    AgentEvent.TOOL_CALL_STARTED: {"id": True, "name": True},
    AgentEvent.TOOL_RESULT: {"name": True, "result": True, "seq": False},
    AgentEvent.USER_MESSAGE: {
        "interrupt": True,
        "item_id": True,
        "priority": True,
        "text": True,
    },
}


@dataclass
class AgentEventData:
    """Data payload for agent events, checked against EVENT_FIELDS.

    Construction validates both directions: an undeclared key raises, and so
    does a missing required one.  ``field()`` is the read side of the same
    contract.
    """

    event: AgentEvent
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        fields = EVENT_FIELDS.get(self.event)
        if fields is None:
            raise ValueError(
                f"{self.event.value}: no declared payload - add it to "
                f"EVENT_FIELDS in agent13/events.py"
            )
        unknown = sorted(set(self.data) - set(fields))
        if unknown:
            raise ValueError(
                f"{self.event.value}: undeclared key(s) {', '.join(unknown)}; "
                f"declared: {', '.join(sorted(fields)) or '(none)'}"
            )
        missing = sorted(
            k for k, required in fields.items() if required and k not in self.data
        )
        if missing:
            raise ValueError(
                f"{self.event.value}: missing required key(s) "
                f"{', '.join(missing)}; got: "
                f"{', '.join(sorted(self.data)) or '(none)'}"
            )

    def field(self, key: str, default: Any = None) -> Any:
        """Read a declared key of this event's payload.

        A key the event does not carry raises KeyError naming what it does
        carry - a typo must not look like "the event had nothing to say".
        ``default`` covers a declared-but-optional key that is absent.
        """
        fields = EVENT_FIELDS.get(self.event, {})
        if key not in fields:
            raise KeyError(
                f"{self.event.value} carries no {key!r}; declared: "
                f"{', '.join(sorted(fields)) or '(none)'}"
            )
        return self.data.get(key, default)

    # Convenience properties for common event data.  LENIENT by design - they
    # are sugar for the handful of keys read across several event types, so
    # they return None rather than raising; use field() for a checked read.
    @property
    def text(self) -> str | None:
        """Get text field from data."""
        return self.data.get("text")

    @property
    def name(self) -> str | None:
        """Get name field from data (for tool events)."""
        return self.data.get("name")

    @property
    def status(self) -> str | None:
        """Get status field from data."""
        return self.data.get("status")

    @property
    def model(self) -> str | None:
        """Get model field from data."""
        return self.data.get("model")

    @property
    def count(self) -> int | None:
        """Get count field from data."""
        return self.data.get("count")

    @property
    def message(self) -> str | None:
        """Get message field from data (for errors)."""
        return self.data.get("message")

    @property
    def exception(self) -> Exception | None:
        """Get exception field from data (for errors)."""
        return self.data.get("exception")

    @property
    def server_name(self) -> str | None:
        """Get server_name field from data (for MCP events)."""
        return self.data.get("server_name")

    @property
    def transport(self) -> str | None:
        """Get transport field from data (for MCP events)."""
        return self.data.get("transport")

    @property
    def tool_count(self) -> int | None:
        """Get tool_count field from data (for MCP events)."""
        return self.data.get("tool_count")

    @property
    def error(self) -> str | None:
        """Get error field from data (for MCP events)."""
        return self.data.get("error")

    @property
    def line(self) -> str | None:
        """Get line field from data (for MCP stderr events)."""
        return self.data.get("line")

    @property
    def warning(self) -> str | None:
        """Get warning field from data (for MCP warning events)."""
        return self.data.get("warning")

    @property
    def summary(self) -> str | None:
        """Get summary field from data (for journal compact events)."""
        return self.data.get("summary")


# Type alias for event handler functions
# Handlers can be sync or async, receive AgentEventData, return None or awaitable
EventHandler: TypeAlias = Callable[
    [AgentEventData], Union[None, Coroutine[Any, Any, None]]
]

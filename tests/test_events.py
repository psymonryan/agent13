"""Tests for agent.events module."""

import ast
from pathlib import Path

import pytest

from agent13 import AgentEvent, AgentEventData
from agent13.events import EVENT_FIELDS

REPO_ROOT = Path(__file__).resolve().parent.parent

# Modules whose emit call sites are checked statically against EVENT_FIELDS.
# A front-end never emits, so there is nothing to scan outside the package.
# The method name differs per module: Agent.emit, Turn/Journal/PoliteLock
# _emit, MCPServer._emit_event.  The turn's sites moved to turn.py on
# 2026-12-13 - a module added here is one the scan must not silently skip.
EMIT_MODULES = [
    "agent13/core.py",
    "agent13/journal.py",
    "agent13/mcp.py",
    "agent13/polite.py",
    "agent13/turn.py",
]

EMIT_METHODS = ("emit", "_emit", "_emit_event")

# Files that read an event payload.  Migrated from .data.get() to .field() on
# 2026-12-13; .data is still a plain dict, so only a source check keeps the
# unchecked read from creeping back.
READER_MODULES = [
    "ui/tui.py",
    "agent13/repl.py",
    "agent13/batch.py",
    "agent13/pipemode.py",
]


class TestAgentEvent:
    """Tests for AgentEvent enum."""

    def test_event_types_exist(self):
        """All expected event types should exist."""
        assert hasattr(AgentEvent, "STARTED")
        assert hasattr(AgentEvent, "STOPPED")
        assert hasattr(AgentEvent, "QUEUE_UPDATE")
        assert hasattr(AgentEvent, "USER_MESSAGE")
        assert hasattr(AgentEvent, "ASSISTANT_TOKEN")
        assert hasattr(AgentEvent, "ASSISTANT_REASONING")
        assert hasattr(AgentEvent, "ASSISTANT_COMPLETE")
        assert hasattr(AgentEvent, "TOOL_CALL")
        assert hasattr(AgentEvent, "TOOL_RESULT")
        assert hasattr(AgentEvent, "STATUS_CHANGE")
        assert hasattr(AgentEvent, "ERROR")
        assert hasattr(AgentEvent, "MODEL_CHANGE")

    def test_event_values(self):
        """Event values should match their names."""
        assert AgentEvent.STARTED.value == "started"
        assert AgentEvent.STOPPED.value == "stopped"
        assert AgentEvent.QUEUE_UPDATE.value == "queue_update"
        assert AgentEvent.ASSISTANT_TOKEN.value == "assistant_token"


class TestAgentEventData:
    """Tests for AgentEventData dataclass."""

    def test_create_event_data(self):
        """Should create event data with event and optional data dict."""
        # STARTED carries no payload, so the data dict really is optional.
        event_data = AgentEventData(event=AgentEvent.STARTED)
        assert event_data.event == AgentEvent.STARTED
        assert event_data.data == {}

    def test_create_event_data_with_data(self):
        """Should create event data with data dict."""
        event_data = AgentEventData(
            event=AgentEvent.ASSISTANT_TOKEN, data={"text": "hello"}
        )
        assert event_data.event == AgentEvent.ASSISTANT_TOKEN
        assert event_data.data == {"text": "hello"}

    def test_text_property(self):
        """text property should return data['text']."""
        event_data = AgentEventData(
            event=AgentEvent.ASSISTANT_TOKEN, data={"text": "hello"}
        )
        assert event_data.text == "hello"

    def test_text_property_missing(self):
        """text property should return None if not in data."""
        event_data = AgentEventData(event=AgentEvent.STARTED)
        assert event_data.text is None

    def test_name_property(self):
        """name property should return data['name'] (for tool events)."""
        event_data = AgentEventData(
            event=AgentEvent.TOOL_CALL,
            data={"name": "square_number", "arguments": "{}"},
        )
        assert event_data.name == "square_number"

    def test_status_property(self):
        """status property should return data['status']."""
        event_data = AgentEventData(
            event=AgentEvent.STATUS_CHANGE, data={"status": "processing"}
        )
        assert event_data.status == "processing"

    def test_model_property(self):
        """model property should return data['model']."""
        event_data = AgentEventData(
            event=AgentEvent.MODEL_CHANGE, data={"model": "devstral"}
        )
        assert event_data.model == "devstral"

    def test_count_property(self):
        """count property should return data['count']."""
        event_data = AgentEventData(
            event=AgentEvent.QUEUE_UPDATE, data={"count": 5, "current": 0}
        )
        assert event_data.count == 5

    def test_message_property(self):
        """message property should return data['message'] (for errors)."""
        event_data = AgentEventData(
            event=AgentEvent.ERROR,
            data={
                "message": "Something went wrong",
                "error_type": "network",
                "exception": None,
            },
        )
        assert event_data.message == "Something went wrong"

    def test_exception_property(self):
        """exception property should return data['exception']."""
        exc = ValueError("test error")
        event_data = AgentEventData(
            event=AgentEvent.ERROR,
            data={
                "message": "Error",
                "error_type": "network",
                "exception": exc,
            },
        )
        assert event_data.exception is exc


class TestPayloadContract:
    """The declared payload of every event, enforced at construction."""

    def test_every_event_is_declared(self):
        """An enum member with no table entry raises at its emit site."""
        undeclared = sorted(e.value for e in set(AgentEvent) - set(EVENT_FIELDS))
        assert undeclared == [], (
            "event(s) missing from EVENT_FIELDS: " + ", ".join(undeclared)
        )

    def test_the_table_declares_nothing_that_is_not_an_event(self):
        assert set(EVENT_FIELDS) <= set(AgentEvent)

    def test_every_entry_says_required_or_optional(self):
        for event, fields in EVENT_FIELDS.items():
            for key, required in fields.items():
                assert isinstance(required, bool), f"{event.value}.{key}"

    def test_undeclared_key_raises(self):
        """A typo'd key must fail at the emit site, not render as a blank."""
        with pytest.raises(ValueError) as excinfo:
            AgentEventData(
                event=AgentEvent.ASSISTANT_TOKEN, data={"txt": "hello"}
            )
        assert "undeclared key(s) txt" in str(excinfo.value)
        assert "declared: text" in str(excinfo.value)

    def test_missing_required_key_raises(self):
        with pytest.raises(ValueError) as excinfo:
            AgentEventData(
                event=AgentEvent.TOOL_RESULT, data={"name": "read_file"}
            )
        assert "missing required key(s) result" in str(excinfo.value)
        assert "got: name" in str(excinfo.value)

    def test_optional_key_may_be_absent(self):
        data = AgentEventData(
            event=AgentEvent.NOTIFICATION,
            data={"level": "info", "message": "hi"},
        )
        assert data.field("duration") is None

    def test_a_payload_free_event_carries_nothing(self):
        with pytest.raises(ValueError) as excinfo:
            AgentEventData(
                event=AgentEvent.STARTED, data={"status": "processing"}
            )
        assert "undeclared key(s) status" in str(excinfo.value)
        assert "declared: (none)" in str(excinfo.value)

    def test_an_event_missing_from_the_table_raises(self, monkeypatch):
        """The error a future event hits before anyone declares it."""
        monkeypatch.delitem(EVENT_FIELDS, AgentEvent.STARTED)
        with pytest.raises(ValueError) as excinfo:
            AgentEventData(event=AgentEvent.STARTED)
        assert "no declared payload" in str(excinfo.value)
        assert "EVENT_FIELDS" in str(excinfo.value)


class TestFieldRead:
    """field() is the checked read; the legacy properties stay lenient."""

    def test_field_returns_the_value(self):
        data = AgentEventData(
            event=AgentEvent.TOOL_RESULT,
            data={"name": "read_file", "result": "ok"},
        )
        assert data.field("result") == "ok"

    def test_field_returns_none_for_an_absent_optional_key(self):
        data = AgentEventData(
            event=AgentEvent.TOOL_RESULT,
            data={"name": "read_file", "result": "ok"},
        )
        assert data.field("seq") is None

    def test_field_returns_the_given_default(self):
        data = AgentEventData(
            event=AgentEvent.TOOL_RESULT,
            data={"name": "read_file", "result": "ok"},
        )
        assert data.field("seq", 0) == 0

    def test_field_raises_on_an_undeclared_key(self):
        data = AgentEventData(
            event=AgentEvent.STATUS_CHANGE, data={"status": "idle"}
        )
        with pytest.raises(KeyError) as excinfo:
            data.field("stat")
        assert "status_change carries no 'stat'" in str(excinfo.value)
        assert "declared: status" in str(excinfo.value)

    def test_a_default_does_not_mask_a_typo(self):
        """The whole point: a typo must not look like 'nothing to say'."""
        data = AgentEventData(
            event=AgentEvent.STATUS_CHANGE, data={"status": "idle"}
        )
        with pytest.raises(KeyError):
            data.field("stat", "unknown")

    def test_field_on_a_payload_free_event_raises(self):
        data = AgentEventData(event=AgentEvent.PAUSED)
        with pytest.raises(KeyError) as excinfo:
            data.field("text")
        assert "declared: (none)" in str(excinfo.value)

    def test_the_legacy_properties_stay_lenient(self):
        """Handlers fire on several event types at once - see events.py."""
        data = AgentEventData(event=AgentEvent.PAUSED)
        assert data.text is None
        assert data.name is None
        assert data.status is None


def _emit_sites(path: str):
    """Every emit(AgentEvent.X, {...}) call in a module.

    Yields (file, lineno, event_name, keys), where keys is the list of
    literal payload keys - [] for an emit with no payload at all, and None
    when the payload is a variable or a call and so cannot be read
    statically.
    """
    source = (REPO_ROOT / path).read_text(encoding="utf-8")
    sites = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute) and func.attr in EMIT_METHODS
        ):
            continue
        if not node.args:
            continue
        target = node.args[0]
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "AgentEvent"
        ):
            continue
        if len(node.args) < 2:
            keys: list | None = []
        else:
            payload = node.args[1]
            if isinstance(payload, ast.Dict) and all(
                isinstance(k, ast.Constant) for k in payload.keys
            ):
                keys = [k.value for k in payload.keys]
            else:
                keys = None
        sites.append((path, node.lineno, target.attr, keys))
    return sites


def _all_emit_sites():
    sites = []
    for module in EMIT_MODULES:
        sites.extend(_emit_sites(module))
    return sites


class TestEmitSitesMatchTheTable:
    """Every emit site, checked against the table WITHOUT running it.

    The runtime validator only fires on a path a test happens to exercise,
    and the rarest paths (MCP SDK fallback, polite wait cancelled) are
    exactly the ones nothing runs.
    """

    def test_the_scan_finds_the_emit_sites(self):
        """A vacuity guard: a refactor that hides them must not pass.

        Measured 85 sites (82 with a literal payload) on 2026-12-13.
        """
        assert len(_all_emit_sites()) >= 75

    def test_every_payload_key_is_declared(self):
        violations = []
        for path, lineno, name, keys in _all_emit_sites():
            if keys is None:
                continue
            declared = EVENT_FIELDS[AgentEvent[name]]
            for key in keys:
                if key not in declared:
                    violations.append(
                        f"{path}:{lineno} {name} emits undeclared {key!r}; "
                        f"declared: {', '.join(sorted(declared)) or '(none)'}"
                    )
        assert violations == []

    def test_every_required_key_is_passed(self):
        violations = []
        for path, lineno, name, keys in _all_emit_sites():
            if keys is None:
                continue
            required = {
                k
                for k, is_required in EVENT_FIELDS[AgentEvent[name]].items()
                if is_required
            }
            missing = sorted(required - set(keys))
            if missing:
                violations.append(
                    f"{path}:{lineno} {name} omits required "
                    f"{', '.join(missing)}"
                )
        assert violations == []


class TestFrontEndPayloadReadsAreChecked:
    """`.data.get()` still works - it is a plain dict - so only a source
    check keeps the migrated reads from creeping back."""

    def test_no_front_end_reads_an_event_payload_unchecked(self):
        offenders = []
        for rel in READER_MODULES:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if "event.data.get(" in line or "event.data[" in line:
                    offenders.append(f"{rel}:{lineno}: {line.strip()}")
        assert offenders == [], (
            "use event.field(key, default) instead:\n" + "\n".join(offenders)
        )

    def test_the_checked_read_is_in_use(self):
        total = sum(
            (REPO_ROOT / rel)
            .read_text(encoding="utf-8")
            .count("event.field(")
            for rel in READER_MODULES
        )
        assert total >= 55

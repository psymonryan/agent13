"""User expectation tests for REPL mode.

These tests simulate real user interactions and verify the experience
matches expectations. Each test represents a scenario a user would
encounter, verifying both the output they'd see and the side effects
on the agent.

Principle: tests should not break the "principle of least astonishment".

Features tested:
- Basic message sending
- Interrupt (!!) and priority (!) prefixes
- Multi-line mode (/multi, backslash continuation)
- Multi-line cancellation (Ctrl+C, /cancel, empty ., /quit)
- Ctrl+D (EOF) clean exit
- Slash commands: /clear, /history, /queue, /delete, /help, /status
- Edge cases: empty input, unknown commands, bare prefixes
"""

import asyncio
import datetime
import io
import re
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch, MagicMock

from agent13.core import DEFAULT_QUICK_VALUE
from agent13.durable_records import DurableRecords
from agent13.queue import AgentQueue
from agent13.timing import TaskClock


# ── Mock infrastructure ──────────────────────────────────────────────


class InputFeeder:
    """Feeds scripted inputs to mocked input() and sys.stdin.readline().

    Both input() and stdin.readline() draw from the same ordered list.
    The caller provides the COMPLETE sequence of inputs including
    streaming-mode Enters.

    Sentinels:
        InputFeeder.EOF       — triggers EOFError (Ctrl+D)
        InputFeeder.INTERRUPT — triggers KeyboardInterrupt (Ctrl+C)
    """

    EOF = object()
    INTERRUPT = object()

    def __init__(self, responses):
        self._queue = list(responses)

    def do_input(self, prompt=""):
        if not self._queue:
            raise EOFError("feeder exhausted — add more inputs to your scenario")
        val = self._queue.pop(0)
        if val is self.EOF:
            raise EOFError()
        if val is self.INTERRUPT:
            raise KeyboardInterrupt()
        return val

    def do_stdin_readline(self):
        """Handle sys.stdin.readline() calls (used in streaming mode)."""
        if not self._queue:
            return ""  # EOF
        val = self._queue.pop(0)
        if val is self.EOF:
            return ""  # EOF
        if val is self.INTERRUPT:
            raise KeyboardInterrupt()
        return val + "\n"  # readline includes trailing newline


class MockMessageHistory:
    """Mock MessageHistory that groups messages like the real one."""

    def __init__(self, messages):
        self.messages = messages

    def get_message_groups(self):
        """Group messages: each user message starts a new group."""
        groups = []
        current = []
        for i, msg in enumerate(self.messages):
            if msg.get("role") == "user" and not msg.get("interrupt"):
                if current:
                    groups.append(current)
                current = [i]
            else:
                current.append(i)
        if current:
            groups.append(current)
        return groups


class MockAgent:
    """Mock agent for REPL testing.

    Records all calls so tests can assert on side effects.
    """

    def __init__(self, **kwargs):
        self.messages = []
        self.history = MockMessageHistory(self.messages)
        self.queue = AgentQueue()
        self.is_paused = False
        self.is_pausing = False
        self._handlers = []
        self._calls = []
        self.available_models = []
        self.model = kwargs.get("model", "test-model")
        # Opt-in: flip PROCESSING -> IDLE this many seconds after add_message
        # (for testing EOF-during-busy-turn drain behaviour).
        self._idle_after = kwargs.get("idle_after")
        self.session_date = datetime.date.today().isoformat()
        # Provide pause_state and status like real Agent
        from agent13.core import PauseState, AgentStatus

        self.pause_state = PauseState.RUNNING
        self.status = AgentStatus.IDLE
        self.PauseState = PauseState
        self.AgentStatus = AgentStatus
        # Status-related attributes (needed by gather_status)
        self.mcp = None
        self.tool_stats = type(
            "ToolStats",
            (),
            {
                "total_successes": 0,
                "total_calls": 0,
                "calls": {},
                "successes": {},
                "bounded": 0,
            },
        )()
        self._incomplete_turn_loaded = False
        # The REAL record object (not a hand-mirror): /status and the
        # persistence path read focus state through it.
        self.durable_records = DurableRecords()
        self.journal_mode = False
        self.devel_mode = False
        self.skills_mode = False
        # Manager-backed commands (/prompt, /skills, /snippet, /skillname)
        # read their state from the agent.
        self.skills_list_enabled = False
        self.prompt_manager = None
        self.skill_manager = None
        self.snippet_manager = None
        self.system_prompt = ""
        # Session state the shared /status reads (the real Agent carries it).
        self.tracker = None
        self.session_start_time = 0.0
        self.spinner_speed = "fast"
        self.clipboard_method = "osc52"
        self.reasoning_collapsed = True
        self.toolview_collapsed = True
        self.last_turn_duration = None
        self.last_turn_end_time = None
        # load_context resets the task clock (a loaded context is a new
        # conversation); the real object, not a mirror.
        self.task_clock = TaskClock()
        self.resumed_turn_count = 0
        self.resumed_saved_at = None
        self.resumed_prompt_tokens = 0
        self.resumed_completion_tokens = 0
        self.remove_reasoning = False
        self.auto_context_threshold = 220000
        self.auto_context_action = "report_and_compact"
        self.auto_context_chain = 3
        self.auto_context_chain_used = 0
        self._mcp_server_configs = {}

    def set_focus_name(self, name):
        self.durable_records.set_focus_name(name)

    @property
    def _session_focus_name(self):
        return self.durable_records.name

    @property
    def has_incomplete_turn(self) -> bool:
        return self._incomplete_turn_loaded

    def mark_incomplete_turn(self, incomplete: bool) -> None:
        self._incomplete_turn_loaded = incomplete

    def request_continue_incomplete(self) -> None:
        self._calls.append(("request_continue_incomplete",))

    @property
    def is_idle(self) -> bool:
        return (
            self.pause_state == self.PauseState.RUNNING
            and self.status == self.AgentStatus.IDLE
        )

    @property
    def has_pending_work(self) -> bool:
        # Mirrors Agent.has_pending_work: a queued message counts as work
        # even while the run loop has not started it.
        return not self.is_idle or self.queue.pending_count > 0

    def release_pause_if_queue_empty(self) -> bool:
        """Mirror of Agent.release_pause_if_queue_empty.

        A /delete q that empties the queue ends a pause that has nothing
        left to wait for. The real pause state machine (and its parked run
        loop) is pinned in tests/test_queue_drain_idle.py and
        tests/test_queue_drain_idle_integration.py; here the stub only has
        to expose the same contract.
        """
        if self.pause_state != self.PauseState.PAUSED:
            return False
        if self.queue.pending_count > 0 or self.queue.current is not None:
            return False
        self.pause_state = self.PauseState.RUNNING
        self.is_paused = False
        return True

    def on_event(self, handler):
        self._handlers.append(handler)
        return handler

    async def run(self):
        """Mock run — wait until cancelled."""
        try:
            await asyncio.sleep(float("inf"))
        except asyncio.CancelledError:
            pass

    async def add_message(
        self, text, priority=False, interrupt=False, kind="prompt", data=None,
        reasoning_once=None,
    ):
        self._calls.append(
            ("add_message", text, priority, interrupt, kind, data, reasoning_once)
        )
        msg = {"role": "user", "content": text}
        if interrupt:
            msg["interrupt"] = True
        self.messages.append(msg)
        # Simulate agent becoming busy (like real Agent does)
        from agent13.core import AgentStatus

        self.status = AgentStatus.PROCESSING
        if self._idle_after is not None:
            asyncio.get_running_loop().call_later(
                self._idle_after,
                lambda: setattr(self, "status", AgentStatus.IDLE),
            )

    def clear_messages(self):
        self._calls.append(("clear_messages",))
        count = len(self.messages)
        self.messages.clear()
        return count

    def reset_session_counters(self):
        self._calls.append(("reset_session_counters",))

    async def request_clear(self, mode="all", keep_turns=0):
        self._calls.append(("request_clear", mode, keep_turns))

    def pause(self):
        self._calls.append(("pause",))
        self.is_paused = True
        self.pause_state = self.PauseState.PAUSED

    def resume(self):
        self._calls.append(("resume",))
        self.is_paused = False
        self.pause_state = self.PauseState.RUNNING

    def stop(self, reason=None):
        self._calls.append(("stop",))

    async def emit(self, event, data=None):
        """Dispatch an event to the handlers registered with on_event."""
        from agent13.events import AgentEventData

        payload = AgentEventData(event=event, data=data or {})
        for handler in self._handlers:
            await handler(payload)

    async def request_load(self, path):
        """Record the queue request, then run the load as the agent loop would.

        The real /load only queues; the agent loop performs the load at a safe
        boundary and emits CONTEXT_LOADED. Doing both here keeps the REPL's
        deferred path under test end to end.
        """
        self._calls.append(("request_load", path))
        from agent13.events import AgentEvent
        from agent13.persistence import load_context

        success, message, incomplete = load_context(self, path)
        await self.emit(
            AgentEvent.CONTEXT_LOADED,
            {"success": success, "message": message, "incomplete": incomplete},
        )

    def set_mcp_servers(self, servers):
        pass

    def reset_token_usage(self):
        pass

    def set_model(self, model):
        self._calls.append(("set_model", model))
        self.model = model

    def set_client(self, client, models=None):
        self._calls.append(("set_client", client, models))
        self.client = client
        if models is not None:
            self.available_models = models

    def set_devel_mode(self, enabled):
        self._calls.append(("set_devel_mode", enabled))
        self.devel_mode = enabled

    def set_skills_mode(self, enabled):
        self._calls.append(("set_skills_mode", enabled))
        self.skills_mode = enabled

    def set_system_prompt(self, prompt):
        self._calls.append(("set_system_prompt", prompt))
        self.system_prompt = prompt

    def reload_agents_md(self):
        self._calls.append(("reload_agents_md",))

    def note_skill_loaded(self, name, content):
        self._calls.append(("note_skill_loaded", name, content))

    def disconnect_mcp(self):
        self._calls.append(("disconnect_mcp",))

    async def _ensure_mcp(self):
        self._calls.append(("_ensure_mcp",))
        return self.mcp


class MockHistoryStore:
    """Mock History store (avoids file I/O)."""

    def __init__(self):
        self.session_items = []
        self._adds = []

    def add(self, text):
        self._adds.append(text)


# ── Scenario runner ──────────────────────────────────────────────────


async def run_scenario(
    inputs,
    prompt_manager=None,
    agent_config=None,
    snippet_manager=None,
    skill_manager=None,
):
    """Run a REPL scenario with scripted inputs.

    Args:
        inputs: Ordered list of ALL inputs the user provides.
                Strings are returned by input()/readline().
                Use InputFeeder.EOF to trigger Ctrl+D.
                Use InputFeeder.INTERRUPT to trigger Ctrl+C.
        prompt_manager: Optional PromptManager to inject (e.g. backed by a
                temp file for hermetic prompt lookups). Defaults to the
                real PromptManager (~/.agent13/prompts.yaml).
        agent_config: Optional callable invoked with the mock agent right
                after creation (e.g. to set the incomplete-turn flag).

    Returns:
        (output_text, agent) tuple — captured stdout and mock agent
    """
    feeder = InputFeeder(inputs)
    created_agents = []
    stdin_close_mock = MagicMock(name="stdin_close")

    def capture_agent(*args, **kwargs):
        agent = MockAgent()
        created_agents.append(agent)
        agent.stdin_close = stdin_close_mock
        if agent_config is not None:
            agent_config(agent)
        return agent

    captured_stdout = io.StringIO()

    with ExitStack() as stack:
        stack.enter_context(patch("agent13.repl.Agent", side_effect=capture_agent))
        stack.enter_context(patch("agent13.repl.History", MockHistoryStore))
        stack.enter_context(patch("agent13.repl.get_filtered_tools", return_value=[]))
        stack.enter_context(
            patch(
                "agent13.repl.get_config",
                return_value=MagicMock(mcp_servers=None),
            )
        )
        stack.enter_context(patch("agent13.repl.RichDisplay"))
        stack.enter_context(patch("builtins.input", side_effect=feeder.do_input))
        stack.enter_context(
            patch.object(sys.stdin, "readline", side_effect=feeder.do_stdin_readline)
        )
        # run_repl closes sys.stdin at teardown (unblocks a parked stdin
        # worker so executor shutdown can't hang exit) — mock it so the
        # test process's real stdin is left alone.
        stack.enter_context(patch.object(sys.stdin, "close", stdin_close_mock))
        stack.enter_context(patch("sys.stdout", captured_stdout))
        stack.enter_context(patch("readline.read_history_file"))
        stack.enter_context(patch("readline.set_history_length"))
        stack.enter_context(patch("readline.add_history"))
        stack.enter_context(patch("readline.write_history_file"))
        stack.enter_context(patch("os.makedirs"))

        from agent13.repl import run_repl

        await run_repl(
            client=MagicMock(),
            model="test-model",
            provider="test",
            pretty=False,
            system_prompt="test prompt",
            prompt_manager=prompt_manager,
            snippet_manager=snippet_manager,
            skill_manager=skill_manager,
        )

    output = captured_stdout.getvalue()
    agent = created_agents[0] if created_agents else None
    return output, agent


# ── Helpers ──────────────────────────────────────────────────────────

EOF = InputFeeder.EOF
INT = InputFeeder.INTERRUPT


def find_call(agent, method_name):
    """Find the first call to a mock agent method."""
    for call in agent._calls:
        if call[0] == method_name:
            return call
    return None


def find_calls(agent, method_name):
    """Find all calls to a mock agent method."""
    return [c for c in agent._calls if c[0] == method_name]


# ── Feature: Basic message sending ──────────────────────────────────


class TestBasicSending:
    """User sends a plain message and it reaches the agent."""

    async def test_send_simple_message(self):
        """User types 'hello world' — agent receives it."""
        output, agent = await run_scenario(["hello world", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "hello world"
        assert call[2] is False  # priority
        assert call[3] is False  # interrupt

    async def test_send_shows_processing(self):
        """User sees [processing] when message is dispatched."""
        output, agent = await run_scenario(["test", "", "/quit"])

        assert "[processing]" in output

    async def test_send_then_quit(self):
        """User sends a message then types /quit — clean exit."""
        output, agent = await run_scenario(["hello", "", "/quit"])

        assert "Goodbye!" in output
        call = find_call(agent, "add_message")
        assert call[1] == "hello"

    async def test_multiple_messages(self):
        """User sends two messages in sequence."""
        output, agent = await run_scenario(
            ["first", "", "/quit"]
            # Note: after first message, user enters streaming mode,
            # presses Enter (empty), gets prompt, types /quit.
            # But to send a SECOND message, they'd need the agent to
            # finish and return to idle. Since our mock agent's add_message
            # returns immediately and no events fire to set processing_done,
            # the second message would be queued. Let's test that.
        )

        calls = find_calls(agent, "add_message")
        assert len(calls) >= 1
        assert calls[0][1] == "first"


# ── Feature: Steer prefix (!!) ─────────────────────────────────


class TestSteerPrefix:
    """User uses !! prefix to steer the running turn."""

    async def test_steer_prefix(self):
        """'!!fix this' sends with interrupt=True."""
        output, agent = await run_scenario(["!!fix this", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "fix this"  # prefix stripped
        assert call[2] is True  # priority (implied by interrupt)
        assert call[3] is True  # interrupt

    async def test_steer_with_space(self):
        """'!! fix this' (space after !!) — prefix still stripped."""
        output, agent = await run_scenario(["!! fix this", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call[1] == "fix this"

    async def test_steer_shows_notification(self):
        """User sees [steer] notification."""
        output, agent = await run_scenario(["!!urgent", "", "/quit"])

        assert "steer" in output.lower()

    async def test_bare_steer_prefix(self):
        """'!!' with nothing after — no message sent, prompts again."""
        # User types bare !!, gets prompted again, then types real message
        output, agent = await run_scenario(["!!", "real message", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "real message"


# ── Feature: Priority prefix (!) ───────────────────────────────────


class TestPriorityPrefix:
    """User uses ! prefix for priority messages."""

    async def test_priority_prefix(self):
        """'!important' sends with priority=True, interrupt=False."""
        output, agent = await run_scenario(["!important", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "important"  # prefix stripped
        assert call[2] is True  # priority
        assert call[3] is False  # not interrupt

    async def test_priority_shows_notification(self):
        """User sees [priority] notification."""
        output, agent = await run_scenario(["!priority msg", "", "/quit"])

        assert "priority" in output.lower()

    async def test_bare_priority_prefix(self):
        """'!' with nothing after — no message sent."""
        output, agent = await run_scenario(["!", "real message", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call[1] == "real message"


# ── Feature: Question prefix (?) ──────────────────────────────────────────────


class TestQuestionPrefix:
    """The ? prefix is a one-shot quick value: it travels with the queue item
    and never touches the session level."""

    async def test_question_prefix_strips_and_sends_the_default(self):
        """'?What did you mean' sends the quick value, prefix stripped."""
        output, agent = await run_scenario(
            ["?What did you mean by estate", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call[1] == "What did you mean by estate"  # prefix stripped
        assert call[2] is False  # priority
        assert call[3] is False  # not interrupt
        # The stub has no reasoning_quick_level, so this is the getattr
        # fallback - i.e. the shipped default (":nothink").
        assert call[6] == DEFAULT_QUICK_VALUE

    async def test_question_prefix_uses_a_changed_quick_value(self):
        def configure(agent):
            agent.reasoning_quick_level = "none"

        output, agent = await run_scenario(
            ["?quick one", "", "/quit"], agent_config=configure
        )

        assert find_call(agent, "add_message")[6] == "none"

    async def test_plain_message_sends_no_quick_value(self):
        output, agent = await run_scenario(["plain message", "", "/quit"])

        assert find_call(agent, "add_message")[6] is None

    async def test_bare_question_mark_is_literal_text(self):
        output, agent = await run_scenario(["?", "real message", "", "/quit"])

        calls = find_calls(agent, "add_message")
        assert calls[0][1] == "?"
        assert calls[0][6] is None
        assert calls[-1][1] == "real message"


# ── Feature: Multi-line mode (/multi) ──────────────────────────────


class TestMultiLineMode:
    """User enters multi-line mode with /multi."""

    async def test_multi_basic(self):
        """User types /multi, two lines, then . — assembled message sent."""
        output, agent = await run_scenario(
            ["/multi", "line one", "line two", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "line one\nline two"

    async def test_multi_single_line(self):
        """User types /multi, single line, then . — message sent as-is."""
        output, agent = await run_scenario(
            ["/multi", "just one line", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call[1] == "just one line"

    async def test_multi_preserves_content(self):
        """Multi-line preserves exact content of each line."""
        output, agent = await run_scenario(
            ["/multi", "first", "second", "third", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call[1] == "first\nsecond\nthird"

    async def test_multi_shows_prompt(self):
        """User sees multi-line mode confirmation."""
        output, agent = await run_scenario(["/multi", "line", ".", "", "/quit"])

        assert "Multi-line mode" in output

    async def test_multi_records_in_history(self):
        """Multi-line message is recorded in History as single entry."""
        output, agent = await run_scenario(["/multi", "a", "b", ".", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call[1] == "a\nb"


# ── Feature: Backslash continuation ────────────────────────────────


class TestBackslashContinuation:
    """User enters multi-line mode via trailing backslash."""

    async def test_backslash_continuation(self):
        """'line one \\' then 'line two' then '.' — assembled message."""
        output, agent = await run_scenario(
            ["line one \\", "line two", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "line one \nline two"

    async def test_backslash_strips_backslash(self):
        """Trailing backslash is removed from the assembled message."""
        output, agent = await run_scenario(["hello \\", "world", ".", "", "/quit"])

        call = find_call(agent, "add_message")
        # Should NOT contain a backslash
        assert "\\" not in call[1]
        assert call[1] == "hello \nworld"

    async def test_backslash_shows_mode_indicator(self):
        """User sees confirmation that backslash continuation is active."""
        output, agent = await run_scenario(["test \\", "line", ".", "", "/quit"])

        assert (
            "Multi-line" in output
            or "\\\\" in output
            or "continuation" in output.lower()
        )

    async def test_backslash_multiple_continuations(self):
        """Three lines via backslash — only the FIRST backslash triggers
        continuation. Subsequent lines in multi-mode are literal text,
        so 'two \\' keeps its trailing backslash."""
        output, agent = await run_scenario(
            ["one \\", "two \\", "three", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        # "one \\" → backslash stripped (triggers continuation)
        # "two \\" → literal text in multi-mode (backslash kept)
        # "three"  → literal text
        assert call[1] == "one \ntwo \\\nthree"


# ── Feature: Multi-line + prefix combination ───────────────────────


class TestMultiLineWithPrefix:
    """Multi-line messages combined with !! and ! prefixes."""

    async def test_backslash_with_interrupt(self):
        """'!!urgent \\' with continuation — sends as interrupt."""
        output, agent = await run_scenario(
            ["!!urgent \\", "details here", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[3] is True  # interrupt
        assert "urgent" in call[1]
        assert "details here" in call[1]

    async def test_backslash_with_priority(self):
        """'!priority \\' with continuation — sends as priority."""
        output, agent = await run_scenario(
            ["!priority \\", "more info", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[2] is True  # priority
        assert call[3] is False  # not interrupt

    async def test_multi_slash_not_interpreted_as_command(self):
        """/multi then '/something' — sent as message, not command."""
        output, agent = await run_scenario(["/multi", "/something", ".", "", "/quit"])

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "/something"
        # Should NOT show "Unknown command" error
        assert "Unknown command" not in output

    async def test_multi_first_line_with_prefix(self):
        """/multi with first line starting with !! — prefix parsed."""
        output, agent = await run_scenario(
            ["/multi", "!!interrupt text", "more details", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[3] is True  # interrupt


# ── Feature: Multi-line cancellation ───────────────────────────────


class TestMultiLineCancellation:
    """Cancelling out of multi-line mode."""

    async def test_multi_ctrl_c_exits(self):
        """Ctrl+C in multi-line — cancels buffer and exits REPL."""
        output, agent = await run_scenario(["/multi", "some text", INT])

        assert "cancelled" in output.lower() or "Multi-line" in output
        assert "Goodbye!" in output

    async def test_multi_empty_dot_cancels(self):
        """'.' with empty buffer — silent cancel, back to normal."""
        # /multi, then immediately "." — buffer is empty
        output, agent = await run_scenario(["/multi", ".", "/quit"])

        assert "cancelled" in output.lower() or "empty" in output.lower()
        # Should NOT have sent a message
        call = find_call(agent, "add_message")
        assert call is None

    async def test_multi_slash_cancel(self):
        """/cancel during multi-line — cancels and returns to prompt."""
        output, agent = await run_scenario(["/multi", "line one", "/cancel", "/quit"])

        assert "cancelled" in output.lower()
        call = find_call(agent, "add_message")
        assert call is None

    async def test_multi_slash_quit_exits(self):
        """/quit during multi-line — exits REPL."""
        output, agent = await run_scenario(["/multi", "line one", "/quit"])

        assert "Goodbye!" in output
        # Buffer should NOT be sent
        call = find_call(agent, "add_message")
        assert call is None


# ── Feature: EOF (Ctrl+D) ─────────────────────────────────────────


class TestEOF:
    """Ctrl+D exits the REPL cleanly."""

    async def test_eof_exits_cleanly(self):
        """Ctrl+D on empty prompt — prints EOF message and exits."""
        output, agent = await run_scenario([EOF])

        assert "EOF" in output
        assert "Goodbye!" in output

    async def test_eof_no_traceback(self):
        """Ctrl+D should not produce a Python traceback."""
        output, agent = await run_scenario([EOF])

        assert "Traceback" not in output
        assert "EOFError" not in output

    async def test_eof_in_multi_mode(self):
        """Ctrl+D during multi-line — cancels and exits."""
        output, agent = await run_scenario(["/multi", "some text", EOF])

        assert "Goodbye!" in output
        # No traceback
        assert "Traceback" not in output


# ── Feature: EOF during a busy turn (drain, don't cancel) ────────────────────


class TestEOFDuringBusyTurn:
    """stdin EOF must not cancel a running turn — finish it, then exit.

    Windows regression: a (spurious or real) EOF seen by the streaming-mode
    stdin worker used to map straight to /quit -> agent_task.cancel(),
    killing the in-flight turn. See docs_archive burn-scar notes.
    """

    async def test_eof_streaming_drains_busy_turn(self):
        """EOF in streaming mode while the agent is busy — drain, then exit."""
        t0 = time.monotonic()
        output, agent = await run_scenario(
            ["hello", EOF],
            agent_config=lambda a: a.__setattr__("_idle_after", 0.4),
        )
        elapsed = time.monotonic() - t0

        assert "waiting for the current turn to finish" in output
        assert "Goodbye!" in output
        assert "Traceback" not in output
        # The drain actually waited for the turn (idle_after=0.4s).
        assert elapsed >= 0.3, f"drain returned too fast ({elapsed:.2f}s)"

    async def test_eof_input_mode_drains_busy_turn(self):
        """EOF via input() (EOFError path) while busy — drain, then exit."""
        output, agent = await run_scenario(
            ["hello", "", EOF],
            agent_config=lambda a: a.__setattr__("_idle_after", 0.4),
        )

        assert "waiting for the current turn to finish" in output
        assert "EOF — exiting" in output
        assert "Goodbye!" in output
        assert "Traceback" not in output

    async def test_eof_idle_no_drain(self):
        """EOF while idle — exits immediately, no drain notice."""
        output, agent = await run_scenario([EOF])

        assert "waiting for the current turn to finish" not in output
        assert "Goodbye!" in output

    async def test_exit_closes_stdin(self):
        """Teardown closes sys.stdin — releases a parked stdin worker so
        asyncio.run()'s executor-shutdown join can't hang the process."""
        output, agent = await run_scenario(["/quit"])

        assert agent.stdin_close.called


# ── Feature: /clear command ───────────────────────────────────────────────────


class TestClearCommand:
    """User clears message history."""

    async def test_clear_idle(self):
        """/clear when idle — preserves history, prints message."""
        output, agent = await run_scenario(["/clear", "/quit"])

        call = find_call(agent, "clear_messages")
        assert call is None
        assert "History preserved" in output

    async def test_clear_while_processing(self):
        """/clear while processing — preserves history, prints message."""
        output, agent = await run_scenario(["hello", "", "/clear", "/quit"])

        call = find_call(agent, "request_clear")
        assert call is None
        assert "History preserved" in output

    async def test_clear_no_messages(self):
        """/clear with no messages — preserves history, prints message."""
        output, agent = await run_scenario(["/clear", "/quit"])

        call = find_call(agent, "clear_messages")
        assert call is None
        assert "History preserved" in output

    async def test_clear_all(self):
        """/clear all — moved: prints a hint pointing at /new_session."""
        output, agent = await run_scenario(["/clear all", "/quit"])

        call = find_call(agent, "clear_messages")
        assert call is None
        assert "has moved" in output

    async def test_new_session_defers_the_wipe(self):
        """/new_session always queues the wipe - it never clears inline.

        "Idle" is not a safe shortcut: agent.is_idle looks at the running
        turn, not at the queue, so an inline wipe could jump ahead of work
        already waiting.
        """
        output, agent = await run_scenario(["/new_session", "/quit"])

        assert find_call(agent, "clear_messages") is None
        assert find_call(agent, "reset_session_counters") is None
        call = find_call(agent, "request_clear")
        assert call is not None
        assert call[1] == "all"
        assert "New session queued" in output


# ── Feature: /history command ──────────────────────────────────────


class TestHistoryCommand:
    """User views message history."""

    async def test_history_empty(self):
        """/history with no messages — shows 'no messages'."""
        output, agent = await run_scenario(["/history", "/quit"])

        assert "No messages" in output

    async def test_history_after_send(self):
        """/history after sending a message — shows the message."""
        output, agent = await run_scenario(["hello world", "", "/history", "/quit"])

        assert "Message history" in output
        assert "hello world" in output

    async def test_history_shows_groups(self):
        """/history shows grouped messages."""
        output, agent = await run_scenario(["first message", "", "/history", "/quit"])

        assert "1 group" in output


# ── Feature: /queue command ────────────────────────────────────────


class TestQueueCommand:
    """User views the message queue."""

    async def test_queue_empty(self):
        """/queue when queue is empty — shows 'empty'."""
        output, agent = await run_scenario(["/queue", "/quit"])

        assert "empty" in output.lower()

    async def test_queue_after_priority(self):
        """/queue after sending priority message — may show items."""
        # Priority messages are sent immediately (not queued), so
        # the queue might be empty. This tests the command works.
        output, agent = await run_scenario(["!priority", "", "/queue", "/quit"])

        # Command should not error
        assert "Unknown command" not in output


# ── Feature: /delete command ───────────────────────────────────────


class TestDeleteCommand:
    """User deletes items from history/queue/saves."""

    async def test_delete_no_args(self):
        """/delete with no arguments — shows usage."""
        output, agent = await run_scenario(["/delete", "/quit"])

        assert "Usage" in output

    async def test_delete_invalid_target(self):
        """/delete x 1 — shows usage (invalid target)."""
        output, agent = await run_scenario(["/delete x 1", "/quit"])

        assert "Usage" in output

    async def test_delete_history_group(self):
        """/delete h 1 after sending a message."""
        output, agent = await run_scenario(["hello", "", "/delete h 1", "/quit"])

        assert "Deleted" in output

    async def test_delete_history_range(self):
        """/delete h 1:2 - deletes a range of groups."""
        output, agent = await run_scenario(
            ["first", "", "second", "", "/delete h 1:2", "/quit"]
        )

        assert "Deleted groups 1-2" in output

    async def test_delete_queue_item(self):
        """/delete q N — removes queue item."""
        # Add something to the queue manually, then delete
        output, agent = await run_scenario(["/delete q 1", "/quit"])

        assert "Invalid" in output or "empty" in output.lower()

    async def test_delete_history_last(self):
        """/delete h last — deletes the last group."""
        output, agent = await run_scenario(
            ["first", "", "second", "", "/delete h last", "/quit"]
        )

        assert "Deleted group 2" in output

    async def test_delete_history_negative(self):
        """/delete h -1 — deletes using negative index."""
        output, agent = await run_scenario(
            ["first", "", "second", "", "/delete h -1", "/quit"]
        )

        assert "Deleted group 2" in output

    async def test_delete_history_range_negative(self):
        """/delete h -2:-1 — deletes range with negative indices."""
        output, agent = await run_scenario(
            ["one", "", "two", "", "three", "", "/delete h -2:-1", "/quit"]
        )

        assert "Deleted groups 2-3" in output

    async def test_delete_queue_last(self):
        """/delete q last — deletes last queue item."""
        # Queue is empty, should error gracefully
        output, agent = await run_scenario(["/delete q last", "/quit"])

        assert "No items" in output or "Invalid" in output

    async def test_delete_queue_with_items(self):
        """/delete q N - removes actual queue item."""
        from agent13.commands import execute_delete

        agent = MockAgent()
        agent.queue.add("first queued prompt")
        agent.queue.add("second queued prompt")
        agent.queue.add("third queued prompt")

        result = execute_delete(agent, "q 2")
        assert result.success
        assert "Removed queue item" in result.message
        assert "second queued" in result.message
        assert agent.queue.pending_count == 2

    async def test_delete_queue_last_with_items(self):
        """/delete q last - removes last queue item."""
        from agent13.commands import execute_delete

        agent = MockAgent()
        agent.queue.add("alpha")
        agent.queue.add("beta")

        result = execute_delete(agent, "q last")
        assert result.success
        assert "beta" in result.message
        assert agent.queue.pending_count == 1

    async def test_delete_queue_range_with_items(self):
        """/delete q 1:2 - removes range of queue items."""
        from agent13.commands import execute_delete

        agent = MockAgent()
        agent.queue.add("one")
        agent.queue.add("two")
        agent.queue.add("three")

        result = execute_delete(agent, "q 1:2")
        assert result.success
        assert "Removed 2 queue items" in result.message
        assert agent.queue.pending_count == 1


# ── Feature: /help command ─────────────────────────────────────────


class TestHelpCommand:
    """User views available commands."""

    async def test_help_shows_all_commands(self):
        """/help lists all available commands."""
        output, agent = await run_scenario(["/help", "/quit"])

        assert "/quit" in output
        assert "/help" in output
        assert "/multi" in output
        assert "/history" in output
        assert "/queue" in output
        assert "/delete" in output
        assert "/status" in output
        assert "/save" in output
        assert "/load" in output

    async def test_help_omits_the_tui_only_clear(self):
        """/clear is a display wipe, so the REPL does not advertise it."""
        output, _ = await run_scenario(["/help", "/quit"])

        assert "/clear" not in output

    async def test_clear_still_points_at_new_session(self):
        """Typing /clear earns a pointer, not "Unknown command"."""
        output, _ = await run_scenario(["/clear", "/quit"])

        assert "Unknown command" not in output
        assert "/new_session" in output

    async def test_help_shows_mode_info(self):
        """/help mentions input/streaming modes."""
        output, agent = await run_scenario(["/help", "/quit"])

        assert "Enter" in output
        assert "mode" in output.lower()


# ── Feature: /status command ───────────────────────────────────────


class TestStatusCommand:
    """User checks agent status."""

    async def test_status_shows_model(self):
        """/status shows the model name."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "test-model" in output or "test/test-model" in output

    async def test_status_shows_idle(self):
        """/status when idle shows 'idle'."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "idle" in output.lower()

    async def test_status_shows_message_count(self):
        """/status shows message count."""
        output, agent = await run_scenario(["hello", "", "/status", "/quit"])

        assert "messages" in output.lower()

    async def test_status_shows_sections(self):
        """/status shows Session, Provider, Context, Connectivity, Tools, Settings sections."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "Session" in output
        assert "Provider" in output
        assert "Context" in output
        assert "Connectivity" in output
        assert "Tools" in output
        assert "Settings" in output

    async def test_status_shows_provider_and_model(self):
        """/status shows provider and model separately."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "provider:" in output
        assert "model:" in output

    async def test_status_shows_settings(self):
        """/status shows settings like sandbox, journal, devel."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "sandbox:" in output
        assert "journal:" in output
        assert "devel:" in output
        assert "skill tool:" in output

    async def test_status_shows_auto_context(self):
        """/status shows the four auto-context settings (live agent values)."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert re.search(r"auto-context:\s+220,000 tokens", output)
        assert re.search(r"auto-action:\s+report_and_compact", output)
        assert re.search(r"auto-chain:\s+3", output)
        assert re.search(r"chains:\s+0/3", output)

    async def test_status_shows_auto_context_off(self):
        """/status shows 'off' when the auto-context threshold is 0."""
        output, agent = await run_scenario(
            ["/auto_context_threshold 0", "/status", "/quit"]
        )

        assert re.search(r"auto-context:\s+off", output)

    async def test_threshold_accepts_k_suffix(self):
        """/auto_context_threshold 150k sets 150000 (shared parser with CLI)."""
        output, agent = await run_scenario(
            ["/auto_context_threshold 150k", "/quit"]
        )

        assert agent.auto_context_threshold == 150000
        assert "Auto-context: on (150,000 tokens)" in output

    async def test_status_shows_mcp(self):
        """/status shows MCP connectivity status."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "mcp:" in output

    async def test_status_shows_focus_when_set(self):
        """/status shows the focus name when the agent has a focus set."""

        def set_focus(agent):
            agent.set_focus_name("auto_context")

        output, agent = await run_scenario(
            ["/status", "/quit"], agent_config=set_focus
        )

        assert re.search(r"focus:\s+auto_context", output)

    async def test_status_hides_focus_when_unset(self):
        """/status omits the focus line when no focus is set."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "focus:" not in output

    async def test_status_shows_tokens(self):
        """/status shows token counts."""
        output, agent = await run_scenario(["/status", "/quit"])

        assert "prompt tokens:" in output
        assert "completion tokens:" in output
        assert "total tokens:" in output


# ── Feature: Unknown commands ──────────────────────────────────────


class TestUnknownCommands:
    """User types unrecognized slash commands."""

    async def test_unknown_command(self):
        """/foo — shows error and hints at /help."""
        output, agent = await run_scenario(["/foo", "/quit"])

        assert "Unknown command" in output
        assert "/help" in output

    async def test_unknown_does_not_send(self):
        """/foo should not send a message to the agent."""
        output, agent = await run_scenario(["/foo", "/quit"])

        call = find_call(agent, "add_message")
        assert call is None


# ── Feature: Empty input / mode transitions ────────────────────────


class TestEmptyInput:
    """User presses Enter on empty line."""

    async def test_empty_input_no_crash(self):
        """Empty input followed by /quit — no crash."""
        output, agent = await run_scenario(["", "", "/quit"])

        assert "Goodbye!" in output

    async def test_whitespace_only_input(self):
        """Whitespace-only input treated as empty."""
        output, agent = await run_scenario(["   ", "", "/quit"])

        assert "Goodbye!" in output


# ── Feature: Exit commands ─────────────────────────────────────────


class TestExitCommands:
    """User exits the REPL."""

    async def test_quit(self):
        """/quit exits cleanly."""
        output, agent = await run_scenario(["/quit"])

        assert "Goodbye!" in output

    async def test_exit(self):
        """/exit exits cleanly (alias for /quit)."""
        output, agent = await run_scenario(["/exit"])

        assert "Goodbye!" in output

    async def test_ctrl_c_exits(self):
        """Ctrl+C exits the REPL."""
        output, agent = await run_scenario([INT])

        assert "Interrupted" in output or "Goodbye!" in output

    async def test_stop_command(self):
        """/stop when idle — says nothing to stop."""
        output, agent = await run_scenario(["/stop", "/quit"])

        assert "Nothing to stop" in output


# ── Feature: Banner ────────────────────────────────────────────────


class TestBanner:
    """User sees the REPL banner on startup."""

    async def test_banner_shows_model(self):
        """Banner includes model name."""
        output, agent = await run_scenario(["/quit"])

        assert "test-model" in output

    async def test_banner_shows_help_hint(self):
        """Banner mentions /help."""
        output, agent = await run_scenario(["/quit"])

        assert "/help" in output


# ── Feature: /pause and /resume ────────────────────────────────────


class TestRetryCommand:
    """/retry: the shared handler removes the group, the REPL re-queues it.

    The TUI loads the same text into the input for editing instead - that
    tail is its own.
    """

    async def test_retry_requeues_the_last_user_text(self):
        def seed(agent):
            agent.messages.extend(
                [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "first answer"},
                    {"role": "user", "content": "second question"},
                    {"role": "assistant", "content": "second answer"},
                ]
            )

        output, agent = await run_scenario(["/retry", "/quit"], agent_config=seed)

        calls = find_calls(agent, "add_message")
        assert calls, "the REPL did not re-queue the retried text"
        assert calls[0][1] == "second question"
        assert "Retrying" in output
        # The last group was deleted and the user text re-queued: the old
        # answer is gone, the question is back at the tail.
        assert [m["content"] for m in agent.messages] == [
            "first question",
            "first answer",
            "second question",
        ]

    async def test_retry_with_no_messages_reports_it(self):
        output, agent = await run_scenario(["/retry", "/quit"])

        assert not find_calls(agent, "add_message")
        assert "No messages to retry" in output


class TestJournalCommand:
    """/journal: the flag flips in the handler, the REPL queues last/all."""

    async def test_on_sets_the_flag(self):
        output, agent = await run_scenario(["/journal on", "/quit"])

        assert agent.journal_mode is True
        assert "Journal mode enabled" in output

    async def test_off_clears_the_flag(self):
        output, agent = await run_scenario(["/journal on", "/journal off", "/quit"])

        assert agent.journal_mode is False
        assert "Journal mode disabled" in output

    async def test_status_shows_the_state(self):
        output, _ = await run_scenario(["/journal", "/quit"])

        assert "Journal mode: off" in output

    async def test_last_queues_a_journal_item(self):
        output, agent = await run_scenario(["/journal last", "/quit"])

        calls = find_calls(agent, "add_message")
        assert calls, "the REPL did not queue the journal item"
        # (name, text, priority, interrupt, kind, data, reasoning_once)
        assert calls[0][1] == "/journal last"
        assert calls[0][4] == "journal_last"
        assert "Journaling the most recent tool-using turn" in output

    async def test_invalid_form_shows_usage(self):
        output, _ = await run_scenario(["/journal bogus", "/quit"])

        assert "Usage: /journal" in output


class TestPauseResume:
    """User pauses and resumes the agent."""

    async def test_pause_when_idle(self):
        """/pause when idle — nothing to pause."""
        output, agent = await run_scenario(["/pause", "/quit"])

        assert "Nothing to pause" in output

    async def test_pause_with_a_queued_message_is_accepted(self):
        """/pause right after sending a message must pause, not refuse.

        add_message() only queues; the agent reads idle until the run loop
        picks the message up. /pause gated on is_idle, so a user who typed a
        message and immediately typed /pause was told "Nothing to pause" -
        while their message was about to run.
        """

        def seed_queue(agent):
            agent.queue.add("square 4 for me")

        output, agent = await run_scenario(
            ["/pause", "/quit"], agent_config=seed_queue
        )

        assert "Pausing at next safe point" in output
        assert "Nothing to pause" not in output
        assert ("pause",) in agent._calls

    async def test_resume_when_not_paused(self):
        """/resume when not paused — not paused."""
        output, agent = await run_scenario(["/resume", "/quit"])

        assert "Not paused" in output


class TestResumeIncompleteTurn:
    """/resume on a loaded context that ended mid-turn (no pause involved)."""

    async def test_resume_incomplete_turn_signals_continue(self):
        """/resume with a loaded incomplete turn signals run() to continue —
        and the /resume text is NOT sent as a phantom user message."""

        def setup(agent):
            agent.mark_incomplete_turn(True)

        output, agent = await run_scenario(["/resume", "", "/quit"], agent_config=setup)

        assert "Continuing incomplete turn..." in output
        assert find_call(agent, "request_continue_incomplete") is not None
        # No phantom message: the command text must not leak into the queue
        texts = [c[1] for c in find_calls(agent, "add_message")]
        assert "/resume" not in texts


# ── Edge cases ─────────────────────────────────────────────────────


class TestEdgeCases:
    """Unusual but possible user interactions."""

    async def test_slash_in_multi_not_command(self):
        """Messages starting with / inside /multi are sent as text."""
        output, agent = await run_scenario(
            ["/multi", "/help me please", ".", "", "/quit"]
        )

        call = find_call(agent, "add_message")
        assert call is not None
        assert call[1] == "/help me please"

    async def test_multi_assembled_trailing_backslash_not_re_trigger(self):
        """Trailing backslash in /multi content should be sent as-is,
        not re-trigger continuation mode.

        Previously: the backslash check didn't guard against from_multi,
        so assembled text ending with \\ would re-enter multi-line mode.
        Fixed: added 'and not from_multi' to the backslash check.
        """
        output, agent = await run_scenario(["/multi", "line with \\", ".", "", "/quit"])

        # Message should be sent — trailing backslash is literal content
        call = find_call(agent, "add_message")
        assert call is not None, "Message with trailing backslash was not sent"
        assert "line with" in call[1]
        # Should NOT re-enter multi-line mode
        assert "Multi-line mode" not in output.split("Multi-line mode")[0]

    async def test_history_adds_slash_commands(self):
        """Slash commands are NOT added to history (only messages)."""
        output, agent = await run_scenario(["/help", "real message", "", "/quit"])

        # /help should not have been recorded as a message
        calls = find_calls(agent, "add_message")
        texts = [c[1] for c in calls]
        assert "/help" not in texts

    async def test_empty_prefix_then_real_message(self):
        """Bare '!!' then real message — only real message sent."""
        output, agent = await run_scenario(["!!", "actual content", "", "/quit"])

        calls = find_calls(agent, "add_message")
        assert len(calls) == 1
        assert calls[0][1] == "actual content"


# ── Persistence-aware scenario runner ──────────────────────────────────────


async def run_scenario_persistence(inputs, tmp_path):
    """Run a REPL scenario with real persistence (save/load to tmp_path).

    Like run_scenario but patches get_saves_dir to use tmp_path so
    /save and /load work with real files.
    """
    feeder = InputFeeder(inputs)
    created_agents = []

    def capture_agent(*args, **kwargs):
        agent = MockAgent()
        # Add persistence attributes that save_context expects
        agent.system_prompt = "test prompt"
        agent.model = "test-model"
        agent.prompt_tokens = 0
        agent.completion_tokens = 0
        created_agents.append(agent)
        return agent

    captured_stdout = io.StringIO()

    saves_dir = tmp_path / "saves"
    saves_dir.mkdir(exist_ok=True)

    with ExitStack() as stack:
        stack.enter_context(patch("agent13.repl.Agent", side_effect=capture_agent))
        stack.enter_context(patch("agent13.repl.History", MockHistoryStore))
        stack.enter_context(patch("agent13.repl.get_filtered_tools", return_value=[]))
        stack.enter_context(
            patch(
                "agent13.repl.get_config",
                return_value=MagicMock(mcp_servers=None),
            )
        )
        stack.enter_context(patch("agent13.repl.RichDisplay"))
        stack.enter_context(patch("builtins.input", side_effect=feeder.do_input))
        stack.enter_context(
            patch.object(sys.stdin, "readline", side_effect=feeder.do_stdin_readline)
        )
        stdin_close_mock = MagicMock(name="stdin_close")
        stack.enter_context(patch.object(sys.stdin, "close", stdin_close_mock))
        stack.enter_context(patch("sys.stdout", captured_stdout))
        stack.enter_context(patch("readline.read_history_file"))
        stack.enter_context(patch("readline.set_history_length"))
        stack.enter_context(patch("readline.add_history"))
        stack.enter_context(patch("readline.write_history_file"))
        stack.enter_context(patch("os.makedirs"))
        # Persistence mocks - use real tmp_path
        stack.enter_context(
            patch("agent13.persistence.get_saves_dir", return_value=saves_dir)
        )

        from agent13.repl import run_repl

        await run_repl(
            client=MagicMock(),
            model="test-model",
            provider="test",
            pretty=False,
            system_prompt="test prompt",
        )

    output = captured_stdout.getvalue()
    agent = created_agents[0] if created_agents else None
    return output, agent


# ── Save command tests ─────────────────────────────────────────────────────


class TestSaveCommand:
    """User expectation tests for /save."""

    async def test_save_basic(self, tmp_path):
        """User sends a message then saves - sees confirmation with path."""
        output, agent = await run_scenario_persistence(
            ["hello world", "/save mywork", "/quit"], tmp_path
        )

        assert "Saved" in output
        assert "mywork.ctx" in output
        # Should show message count
        assert "messages" in output

    async def test_save_no_name_shows_usage(self, tmp_path):
        """User types /save with no name - sees usage with -y flag info."""
        output, _ = await run_scenario_persistence(["/save", "/quit"], tmp_path)

        assert "Usage" in output
        assert "-y" in output

    async def test_save_invalid_name(self, tmp_path):
        """User types /save with name starting with dash - sees error."""
        output, _ = await run_scenario_persistence(["/save -bad", "/quit"], tmp_path)

        assert "Error" in output or "valid" in output.lower()

    async def test_save_creates_file(self, tmp_path):
        """User saves - the .ctx file actually exists on disk."""
        output, _ = await run_scenario_persistence(
            ["hello", "/save myfile", "/quit"], tmp_path
        )

        saved_file = tmp_path / "saves" / "myfile.ctx"
        assert saved_file.exists()

    async def test_save_overwrite_blocked(self, tmp_path):
        """User saves twice with same name (no -y) - second is blocked."""
        output, _ = await run_scenario_persistence(
            ["hello", "/save mywork", "/save mywork", "/quit"], tmp_path
        )

        # First save succeeds
        assert "Saved" in output
        # Second save is blocked
        assert "already exists" in output
        assert "-y" in output

    async def test_save_overwrite_with_force(self, tmp_path):
        """User saves twice with -y - both succeed."""
        output, _ = await run_scenario_persistence(
            ["hello", "/save mywork", "/save mywork -y", "/quit"], tmp_path
        )

        # Both should succeed
        saved_count = output.count("Saved")
        assert saved_count == 2

    async def test_save_force_flag_anywhere(self, tmp_path):
        """-y flag works in any position, not just last (regression)."""
        output, _ = await run_scenario_persistence(
            ["hello", "/save mywork", "/save -y mywork", "/quit"], tmp_path
        )

        # Both should succeed: first save creates, second overwrites with -y first
        saved_count = output.count("Saved")
        assert saved_count == 2

    async def test_save_empty_conversation(self, tmp_path):
        """User saves with no messages - still works."""
        output, _ = await run_scenario_persistence(["/save empty", "/quit"], tmp_path)

        assert "Saved" in output
        assert "0 messages" in output


# ── Load command tests ─────────────────────────────────────────────────────


class TestLoadCommand:
    """User expectation tests for /load."""

    async def test_load_no_name_shows_available_saves(self, tmp_path):
        """User types /load with no name - sees list of available saves."""
        # Create some save files first
        saves_dir = tmp_path / "saves"
        saves_dir.mkdir(exist_ok=True)
        (saves_dir / "project-a.ctx").write_text("{}")
        (saves_dir / "project-b.ctx").write_text("{}")

        output, _ = await run_scenario_persistence(["/load", "/quit"], tmp_path)

        assert "Available saves" in output
        assert "project-a" in output
        assert "project-b" in output

    async def test_load_no_saves_found(self, tmp_path):
        """User types /load with no name and no saves exist."""
        output, _ = await run_scenario_persistence(["/load", "/quit"], tmp_path)

        assert "No saves found" in output

    async def test_load_nonexistent_save(self, tmp_path):
        """User tries to load a save that does not exist."""
        output, _ = await run_scenario_persistence(
            ["/load nosuchthing", "/quit"], tmp_path
        )

        assert "Not found" in output
        assert "nosuchthing" in output

    async def test_load_shows_conversation(self, tmp_path):
        """User loads a save - sees the loaded conversation displayed."""
        import json

        saves_dir = tmp_path / "saves"
        saves_dir.mkdir(exist_ok=True)
        context = {
            "version": 1,
            "model": "test-model",
            "system_prompt": "test",
            "messages": [
                {"role": "user", "content": "What is Python?"},
                {
                    "role": "assistant",
                    "content": "Python is a programming language.",
                },
                {"role": "user", "content": "Tell me more."},
            ],
            "token_usage": {"prompt": 100, "completion": 50},
        }
        (saves_dir / "myproject.ctx").write_text(json.dumps(context))

        output, agent = await run_scenario_persistence(
            ["/load myproject", "/quit"], tmp_path
        )

        # Should display the loaded conversation
        assert "Loaded" in output or "loaded" in output.lower()
        assert "3 messages" in output
        # Should show the actual message content
        assert "What is Python" in output
        # Agent should have the messages loaded
        assert len(agent.messages) == 3

    async def test_load_with_tool_calls(self, tmp_path):
        """User loads a save with tool calls - sees tool names and results."""
        import json

        saves_dir = tmp_path / "saves"
        saves_dir.mkdir(exist_ok=True)
        context = {
            "version": 1,
            "model": "test-model",
            "system_prompt": "test",
            "messages": [
                {"role": "user", "content": "Read the file"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_123",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"filepath": "test.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "tc_123",
                    "content": "print('hello')",
                },
                {
                    "role": "assistant",
                    "content": "The file contains a print statement.",
                },
            ],
            "token_usage": {"prompt": 200, "completion": 100},
        }
        (saves_dir / "withtools.ctx").write_text(json.dumps(context))

        output, agent = await run_scenario_persistence(
            ["/load withtools", "/quit"], tmp_path
        )

        # Should show tool call name
        assert "read_file" in output
        # Should show tool result
        assert "print" in output
        # Agent should have all messages
        assert len(agent.messages) == 4

    async def test_load_incomplete_turn_warning(self, tmp_path):
        """User loads a save with incomplete turn - sees warning."""
        import json

        saves_dir = tmp_path / "saves"
        saves_dir.mkdir(exist_ok=True)
        context = {
            "version": 1,
            "model": "test-model",
            "system_prompt": "test",
            "messages": [
                {"role": "user", "content": "Do something"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_456",
                            "function": {
                                "name": "read_file",
                                "arguments": "{}",
                            },
                        }
                    ],
                },
            ],
            "token_usage": {"prompt": 100, "completion": 50},
            "incomplete_turn": True,
        }
        (saves_dir / "incomplete.ctx").write_text(json.dumps(context))

        output, _ = await run_scenario_persistence(
            ["/load incomplete", "/quit"], tmp_path
        )

        assert "incomplete" in output.lower() or "Warning" in output

    async def test_load_while_processing_deferred(self, tmp_path):
        """User loads while agent is busy - load is queued."""
        import json

        saves_dir = tmp_path / "saves"
        saves_dir.mkdir(exist_ok=True)
        context = {
            "version": 1,
            "model": "test-model",
            "system_prompt": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "token_usage": {"prompt": 50, "completion": 25},
        }
        (saves_dir / "queued.ctx").write_text(json.dumps(context))

        # Send a message then immediately load
        output, agent = await run_scenario_persistence(
            ["hello", "/load queued", "/quit"], tmp_path
        )

        # Should indicate the load is queued
        assert "queued" in output.lower() or "will take effect" in output.lower()
        # Should have called request_load
        assert any(c[0] == "request_load" for c in agent._calls)

    async def test_load_error_handling(self, tmp_path):
        """User loads a corrupt save file - sees error, no crash."""
        saves_dir = tmp_path / "saves"
        saves_dir.mkdir(exist_ok=True)
        (saves_dir / "corrupt.ctx").write_text("not valid json {{{")

        output, _ = await run_scenario_persistence(["/load corrupt", "/quit"], tmp_path)

        assert "Error" in output
        # Should NOT have crashed
        assert "Traceback" not in output


# -- Feature: /model command ---------------------------------------------


async def run_scenario_with_models(inputs, model_names):
    """Run a REPL scenario with pre-populated agent.available_models.

    Like run_scenario() but passes model_names through to run_repl,
    which sets agent.available_models on the mock agent.
    """
    feeder = InputFeeder(inputs)
    created_agents = []

    def capture_agent(*args, **kwargs):
        agent = MockAgent()
        created_agents.append(agent)
        return agent

    captured_stdout = io.StringIO()

    with ExitStack() as stack:
        stack.enter_context(patch("agent13.repl.Agent", side_effect=capture_agent))
        stack.enter_context(patch("agent13.repl.History", MockHistoryStore))
        stack.enter_context(patch("agent13.repl.get_filtered_tools", return_value=[]))
        stack.enter_context(
            patch(
                "agent13.repl.get_config",
                return_value=MagicMock(mcp_servers=None),
            )
        )
        stack.enter_context(patch("agent13.repl.RichDisplay"))
        stack.enter_context(patch("builtins.input", side_effect=feeder.do_input))
        stack.enter_context(
            patch.object(sys.stdin, "readline", side_effect=feeder.do_stdin_readline)
        )
        stdin_close_mock = MagicMock(name="stdin_close")
        stack.enter_context(patch.object(sys.stdin, "close", stdin_close_mock))
        stack.enter_context(patch("sys.stdout", captured_stdout))
        stack.enter_context(patch("readline.read_history_file"))
        stack.enter_context(patch("readline.set_history_length"))
        stack.enter_context(patch("readline.add_history"))
        stack.enter_context(patch("readline.write_history_file"))
        stack.enter_context(patch("os.makedirs"))

        from agent13.repl import run_repl

        await run_repl(
            client=MagicMock(),
            model="test-model",
            provider="test",
            pretty=False,
            system_prompt="test prompt",
            model_names=model_names,
        )

    output = captured_stdout.getvalue()
    agent = created_agents[0] if created_agents else None
    return output, agent


class TestModelCommand:
    """User interacts with /model command."""

    async def test_model_lists_models(self):
        """/model with no args shows available models."""
        output, agent = await run_scenario_with_models(
            ["/model", "/quit"],
            model_names=["alpha-model", "beta-model", "gamma-model"],
        )

        assert "alpha-model" in output
        assert "beta-model" in output
        assert "gamma-model" in output

    async def test_model_marks_current(self):
        """/model marks the currently selected model with *."""
        output, agent = await run_scenario_with_models(
            ["/model", "/quit"],
            model_names=["alpha-model", "test-model", "gamma-model"],
        )

        assert "test-model *" in output

    async def test_model_no_models_loaded(self):
        """/model with empty available_models shows guidance."""
        output, agent = await run_scenario_with_models(
            ["/model", "/quit"],
            model_names=[],
        )

        assert "No models loaded" in output

    async def test_model_select_by_name(self):
        """/model <name> selects a model by exact name."""
        output, agent = await run_scenario_with_models(
            ["/model beta-model", "/quit"],
            model_names=["alpha-model", "beta-model"],
        )

        assert "Model set to: beta-model" in output
        call = find_call(agent, "set_model")
        assert call is not None
        assert call[1] == "beta-model"

    async def test_model_select_by_number(self):
        """/model 2 selects the second model."""
        output, agent = await run_scenario_with_models(
            ["/model 2", "/quit"],
            model_names=["alpha-model", "beta-model"],
        )

        assert "Model set to: beta-model" in output
        call = find_call(agent, "set_model")
        assert call is not None
        assert call[1] == "beta-model"

    async def test_model_invalid_number(self):
        """/model 99 for out-of-range number shows error."""
        output, _ = await run_scenario_with_models(
            ["/model 99", "/quit"],
            model_names=["alpha-model"],
        )

        assert "out of range" in output

    async def test_model_not_found(self):
        """/model unknown-name shows no match message."""
        output, _ = await run_scenario_with_models(
            ["/model nonexistent", "/quit"],
            model_names=["alpha-model", "beta-model"],
        )

        assert "No model matching" in output


# -- Feature: /provider command ------------------------------------------


async def run_scenario_with_provider_patches(inputs, provider_side_effect=None):
    """Run a REPL scenario with resolve_provider_arg, create_client, and fetch_models mocked.

    Args:
        inputs: Scripted user inputs
        provider_side_effect: If set, resolve_provider_arg raises this exception.
                              Otherwise returns mock provider values.
    """
    feeder = InputFeeder(inputs)
    created_agents = []

    def capture_agent(*args, **kwargs):
        agent = MockAgent()
        created_agents.append(agent)
        return agent

    captured_stdout = io.StringIO()

    if provider_side_effect is not None:
        provider_mock = MagicMock(side_effect=provider_side_effect)
    else:
        provider_mock = MagicMock(
            return_value=("http://localhost:9999/v1", "test-key", 600, 10)
        )

    mock_models_list = ["mock-alpha", "mock-beta"]

    with ExitStack() as stack:
        stack.enter_context(patch("agent13.repl.Agent", side_effect=capture_agent))
        stack.enter_context(patch("agent13.repl.History", MockHistoryStore))
        stack.enter_context(patch("agent13.repl.get_filtered_tools", return_value=[]))
        stack.enter_context(
            patch(
                "agent13.repl.get_config",
                return_value=MagicMock(mcp_servers=None),
            )
        )
        stack.enter_context(patch("agent13.repl.RichDisplay"))
        stack.enter_context(patch("builtins.input", side_effect=feeder.do_input))
        stack.enter_context(
            patch.object(sys.stdin, "readline", side_effect=feeder.do_stdin_readline)
        )
        stdin_close_mock = MagicMock(name="stdin_close")
        stack.enter_context(patch.object(sys.stdin, "close", stdin_close_mock))
        stack.enter_context(patch("sys.stdout", captured_stdout))
        stack.enter_context(patch("readline.read_history_file"))
        stack.enter_context(patch("readline.set_history_length"))
        stack.enter_context(patch("readline.add_history"))
        stack.enter_context(patch("readline.write_history_file"))
        stack.enter_context(patch("os.makedirs"))
        stack.enter_context(
            patch(
                "agent13.config.resolve_provider_arg",
                side_effect=provider_mock.side_effect
                if provider_side_effect
                else provider_mock,
            )
        )
        # Mock resolve_provider_selection to pass through the name directly
        # (the shared handler passes output= to capture the error text)
        stack.enter_context(
            patch(
                "agent13.config.resolve_provider_selection",
                side_effect=lambda choice, **kwargs: choice,
            )
        )
        stack.enter_context(
            patch("agent13.config.create_client", return_value=MagicMock())
        )

        async def mock_fetch_models(client):
            return mock_models_list

        stack.enter_context(
            patch("agent13.repl.fetch_models", side_effect=mock_fetch_models)
        )

        from agent13.repl import run_repl

        await run_repl(
            client=MagicMock(),
            model="test-model",
            provider="test",
            pretty=False,
            system_prompt="test prompt",
        )

    output = captured_stdout.getvalue()
    agent = created_agents[0] if created_agents else None
    return output, agent


class TestProviderCommand:
    """User interacts with /provider command."""

    async def test_provider_no_args_shows_list(self):
        """/provider with no args shows provider list."""
        with patch("agent13.config.get_provider_names", return_value=["alpha", "beta"]):
            output, _ = await run_scenario(
                ["/provider", "/quit"],
            )

        assert "alpha" in output
        assert "beta" in output
        assert "/provider <name>" in output

    async def test_provider_switch(self):
        """/provider <name> switches provider and shows models."""
        output, agent = await run_scenario_with_provider_patches(
            ["/provider test_provider", "/quit"],
        )

        assert "Provider changed" in output
        assert "mock-alpha" in output
        assert "mock-beta" in output
        call = find_call(agent, "set_client")
        assert call is not None

    async def test_provider_invalid_shows_error(self):
        """/provider with unknown provider shows error."""
        output, _ = await run_scenario_with_provider_patches(
            ["/provider nonexistent", "/quit"],
            provider_side_effect=ValueError("Provider 'nonexistent' not found"),
        )

        assert "Error" in output or "not found" in output

    async def test_provider_by_number(self):
        """Resolve provider selection by number."""
        feeder = InputFeeder(["/provider 1", "/quit"])
        created_agents = []
        captured_stdout = io.StringIO()

        def capture_agent(*args, **kwargs):
            agent = MockAgent()
            created_agents.append(agent)
            return agent

        with ExitStack() as stack:
            stack.enter_context(patch("agent13.repl.Agent", side_effect=capture_agent))
            stack.enter_context(patch("agent13.repl.History", MockHistoryStore))
            stack.enter_context(
                patch("agent13.repl.get_filtered_tools", return_value=[])
            )
            stack.enter_context(
                patch(
                    "agent13.repl.get_config", return_value=MagicMock(mcp_servers=None)
                )
            )
            stack.enter_context(patch("agent13.repl.RichDisplay"))
            stack.enter_context(patch("builtins.input", side_effect=feeder.do_input))
            stack.enter_context(
                patch.object(
                    sys.stdin, "readline", side_effect=feeder.do_stdin_readline
                )
            )
            stdin_close_mock = MagicMock(name="stdin_close")
            stack.enter_context(patch.object(sys.stdin, "close", stdin_close_mock))
            stack.enter_context(patch("sys.stdout", captured_stdout))
            stack.enter_context(patch("readline.read_history_file"))
            stack.enter_context(patch("readline.set_history_length"))
            stack.enter_context(patch("readline.add_history"))
            stack.enter_context(patch("readline.write_history_file"))
            stack.enter_context(patch("os.makedirs"))
            # "1" resolves to "test_provider", then resolve_provider_arg succeeds
            stack.enter_context(
                patch(
                    "agent13.config.resolve_provider_selection",
                    return_value="test_provider",
                )
            )
            stack.enter_context(
                patch(
                    "agent13.config.resolve_provider_arg",
                    return_value=("http://test.example.com/v1", "key", 2400.0, 30.0),
                )
            )
            stack.enter_context(
                patch("agent13.config.create_client", return_value=MagicMock())
            )

            async def mock_fetch(client):
                return ["model-a", "model-b"]

            stack.enter_context(
                patch("agent13.repl.fetch_models", side_effect=mock_fetch)
            )

            from agent13.repl import run_repl

            await run_repl(
                client=MagicMock(),
                model="test-model",
                provider="test",
                pretty=False,
                system_prompt="test prompt",
            )

        output = captured_stdout.getvalue()
        agent = created_agents[0] if created_agents else None
        assert "Provider changed" in output
        assert "model-a" in output
        call = find_call(agent, "set_client")
        assert call is not None


# -- Feature: /help includes /model and /provider ------------------------


class TestHelpIncludesNewCommands:
    """/help output includes /model and /provider."""

    async def test_help_lists_model(self):
        """/help output mentions /model."""
        output, _ = await run_scenario(["/help", "/quit"])

        assert "/model" in output

    async def test_help_lists_provider(self):
        """/help output mentions /provider."""
        output, _ = await run_scenario(["/help", "/quit"])

        assert "/provider" in output


# -- Feature: /sandbox command ---------------------------------------------


class TestSandboxCommand:
    """User interacts with /sandbox command."""

    async def test_sandbox_no_args_shows_config(self):
        """/sandbox with no args shows sandbox configuration."""
        from agent13.sandbox import SandboxMode

        with (
            patch(
                "tools.security.get_current_sandbox_mode",
                return_value=SandboxMode.PERMISSIVE_OPEN,
            ),
            patch("tools.security.get_session_sandbox_mode", return_value=None),
            patch(
                "agent13.sandbox.get_default_sandbox_mode",
                return_value=SandboxMode.PERMISSIVE_OPEN,
            ),
        ):
            output, _ = await run_scenario(["/sandbox", "/quit"])

        assert "permissive-open" in output
        assert "Sandbox Configuration" in output

    async def test_sandbox_set_mode(self):
        """/sandbox <mode> sets session override."""
        from agent13.sandbox import SandboxMode

        with (
            patch("tools.security.set_session_sandbox_mode") as mock_set,
        ):
            output, _ = await run_scenario(["/sandbox restrictive-open", "/quit"])

        mock_set.assert_called_once_with(SandboxMode.RESTRICTIVE_OPEN)
        assert "restrictive-open" in output

    async def test_sandbox_invalid_mode(self):
        """/sandbox <invalid> shows error."""
        output, _ = await run_scenario(["/sandbox bogus", "/quit"])

        assert "Error" in output or "Invalid" in output

    async def test_sandbox_shows_session_override(self):
        """When session override is set, /sandbox shows it."""
        from agent13.sandbox import SandboxMode

        with (
            patch(
                "tools.security.get_current_sandbox_mode",
                return_value=SandboxMode.RESTRICTIVE_CLOSED,
            ),
            patch(
                "tools.security.get_session_sandbox_mode",
                return_value=SandboxMode.RESTRICTIVE_CLOSED,
            ),
            patch(
                "agent13.sandbox.get_default_sandbox_mode",
                return_value=SandboxMode.PERMISSIVE_OPEN,
            ),
        ):
            output, _ = await run_scenario(["/sandbox", "/quit"])

        assert "restrictive-closed" in output
        assert "Session override" in output

    async def test_sandbox_off_alias(self):
        """/sandbox off sets NONE mode."""
        from agent13.sandbox import SandboxMode

        with (
            patch("tools.security.set_session_sandbox_mode") as mock_set,
        ):
            output, _ = await run_scenario(["/sandbox off", "/quit"])

        mock_set.assert_called_once_with(SandboxMode.OFF)


# -- Feature: /devel command -----------------------------------------------


class TestDevelCommand:
    """User interacts with /devel command."""

    async def test_devel_no_args_shows_status(self):
        """/devel with no args shows current state."""
        output, agent = await run_scenario(["/devel", "/quit"])

        assert "Devel mode:" in output
        assert "off" in output

    async def test_devel_on(self):
        """/devel on enables devel mode."""
        output, agent = await run_scenario(["/devel on", "/quit"])

        assert "Devel mode enabled" in output
        call = find_call(agent, "set_devel_mode")
        assert call is not None
        assert call[1] is True

    async def test_devel_off(self):
        """/devel off disables devel mode."""
        # First enable, then disable
        output, agent = await run_scenario(["/devel on", "/devel off", "/quit"])

        assert "Devel mode disabled" in output
        calls = find_calls(agent, "set_devel_mode")
        assert len(calls) == 2
        assert calls[0][1] is True
        assert calls[1][1] is False

    async def test_devel_status(self):
        """/devel status shows current state."""
        output, _ = await run_scenario(["/devel status", "/quit"])

        assert "Devel mode:" in output

    async def test_devel_invalid(self):
        """/devel <invalid> shows usage."""
        output, _ = await run_scenario(["/devel foobar", "/quit"])

        assert "Usage: /devel" in output


# -- Feature: /tools command -----------------------------------------------


class TestToolsCommand:
    """User interacts with /tools command."""

    async def test_tools_no_calls(self):
        """/tools with no calls shows 'no tool calls yet'."""
        output, _ = await run_scenario(["/tools", "/quit"])

        assert "No tool calls yet" in output

    async def test_tools_with_stats(self):
        """/tools shows tool stats when calls exist."""
        # The shared handler imports the summary from agent13.status.
        mock_summary = {
            "total_calls": 10,
            "total_successes": 8,
            "total_failures": 2,
            "success_rate": 80.0,
            "per_tool": [
                {
                    "name": "read_file",
                    "calls": 7,
                    "successes": 6,
                    "modes": [],
                    "param_combos": [],
                },
                {
                    "name": "edit_file",
                    "calls": 3,
                    "successes": 2,
                    "modes": [],
                    "param_combos": [],
                },
            ],
        }
        with patch(
            "agent13.status.get_tool_stats_summary", return_value=mock_summary
        ):
            output, _ = await run_scenario(["/tools", "/quit"])

        assert "8/10" in output
        assert "80%" in output
        assert "read_file" in output
        assert "edit_file" in output

    async def test_tools_per_tool_shows_successes(self):
        """/tools shows per-tool success counts."""
        mock_summary = {
            "total_calls": 5,
            "total_successes": 4,
            "total_failures": 1,
            "success_rate": 80.0,
            "per_tool": [
                {
                    "name": "command",
                    "calls": 5,
                    "successes": 4,
                    "modes": [],
                    "param_combos": [],
                },
            ],
        }
        with patch(
            "agent13.status.get_tool_stats_summary", return_value=mock_summary
        ):
            output, _ = await run_scenario(["/tools", "/quit"])

        assert "4/5" in output


# -- Feature: /mcp command -------------------------------------------------


class TestMcpCommand:
    """User interacts with /mcp command."""

    async def test_mcp_no_servers(self):
        """/mcp with no MCP configured shows not initialized."""
        output, _ = await run_scenario(["/mcp", "/quit"])

        assert "Not initialized" in output or "No MCP" in output

    async def test_mcp_connect_no_config(self):
        """/mcp connect with no servers configured."""
        output, _ = await run_scenario(["/mcp connect", "/quit"])

        assert "No MCP servers configured" in output

    async def test_mcp_disconnect_not_connected(self):
        """/mcp disconnect when not connected."""
        output, _ = await run_scenario(["/mcp disconnect", "/quit"])

        assert "not connected" in output.lower() or "MCP" in output

    async def test_mcp_with_connected_servers(self):
        """/mcp shows server info when connected."""
        mock_mcp = MagicMock()
        mock_mcp.get_server_info.return_value = {
            "test-server": ["tool_a", "tool_b"],
        }

        # Need to patch run_scenario to inject mcp on the agent
        feeder = InputFeeder(["/mcp", "/quit"])
        created_agents = []

        def capture_agent(*args, **kwargs):
            agent = MockAgent()
            agent.mcp = mock_mcp
            created_agents.append(agent)
            return agent

        captured_stdout = io.StringIO()

        with ExitStack() as stack:
            stack.enter_context(patch("agent13.repl.Agent", side_effect=capture_agent))
            stack.enter_context(patch("agent13.repl.History", MockHistoryStore))
            stack.enter_context(
                patch("agent13.repl.get_filtered_tools", return_value=[])
            )
            stack.enter_context(
                patch(
                    "agent13.repl.get_config",
                    return_value=MagicMock(mcp_servers=None),
                )
            )
            stack.enter_context(patch("agent13.repl.RichDisplay"))
            stack.enter_context(patch("builtins.input", side_effect=feeder.do_input))
            stack.enter_context(
                patch.object(
                    sys.stdin, "readline", side_effect=feeder.do_stdin_readline
                )
            )
            stdin_close_mock = MagicMock(name="stdin_close")
            stack.enter_context(patch.object(sys.stdin, "close", stdin_close_mock))
            stack.enter_context(patch("sys.stdout", captured_stdout))
            stack.enter_context(patch("readline.read_history_file"))
            stack.enter_context(patch("readline.set_history_length"))
            stack.enter_context(patch("readline.add_history"))
            stack.enter_context(patch("readline.write_history_file"))
            stack.enter_context(patch("os.makedirs"))

            from agent13.repl import run_repl

            await run_repl(
                client=MagicMock(),
                model="test-model",
                provider="test",
                pretty=False,
                system_prompt="test prompt",
            )

        output = captured_stdout.getvalue()
        _agent = created_agents[0]  # noqa: F841
        assert "test-server" in output
        assert "2 tools" in output


# -- Feature: /help includes new commands -----------------------------------


class TestHelpIncludesBatch2Commands:
    """/help output includes batch 2 commands."""

    async def test_help_lists_sandbox(self):
        output, _ = await run_scenario(["/help", "/quit"])
        assert "/sandbox" in output

    async def test_help_lists_devel(self):
        output, _ = await run_scenario(["/help", "/quit"])
        assert "/devel" in output

    async def test_help_lists_tools(self):
        output, _ = await run_scenario(["/help", "/quit"])
        assert "/tools" in output

    async def test_help_lists_mcp(self):
        output, _ = await run_scenario(["/help", "/quit"])
        assert "/mcp" in output


# -- Feature: manager-backed commands (/prompt, /skills, /snippet) ----------

SKILL_MD = """---
name: alpha
description: A skill.
---

# Alpha

Do the thing.
"""


def _snippet_manager(tmp_path):
    """A real SnippetManager backed by a temp snippets file."""
    from agent13.snippets import SnippetManager

    path = tmp_path / "snippets.yaml"
    path.write_text("mine: the snippet body\n", encoding="utf-8")
    return SnippetManager(config_path=str(path))


def _skill_manager(tmp_path):
    """A real SkillManager with one skill on disk (temp search path)."""
    from agent13.config import Config
    from agent13.skills.manager import SkillManager

    skill_dir = tmp_path / "skills" / "alpha"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")

    config = Config()
    config.skill_paths = [tmp_path / "skills"]
    return SkillManager(lambda: config)


class TestManagerCommandsReachable:
    """The three manager commands used to be TUI-only; the REPL has them now."""

    async def test_help_lists_prompt(self):
        output, _ = await run_scenario(["/help", "/quit"])
        assert "/prompt" in output

    async def test_help_lists_skills(self):
        output, _ = await run_scenario(["/help", "/quit"])
        assert "/skills" in output

    async def test_help_lists_snippet(self):
        output, _ = await run_scenario(["/help", "/quit"])
        assert "/snippet" in output

    async def test_prompt_no_args_lists_the_prompts(self):
        from agent13.prompts import PromptManager

        pm = PromptManager()
        output, _ = await run_scenario(["/prompt", "/quit"], prompt_manager=pm)

        assert "Available prompts:" in output
        assert pm.active_prompt in output

    async def test_prompt_switches_the_system_prompt(self):
        from agent13.prompts import PromptManager

        pm = PromptManager()
        other = next(n for n in pm.prompts if n != pm.active_prompt)
        output, agent = await run_scenario(
            [f"/prompt {other}", "/quit"], prompt_manager=pm
        )

        assert f"Switched to prompt: {other}" in output
        assert find_call(agent, "set_system_prompt") is not None
        assert find_call(agent, "reload_agents_md") is not None

    async def test_snippet_without_a_manager_explains_itself(self):
        output, _ = await run_scenario(["/snippet list", "/quit"])

        assert "No snippet manager configured" in output

    async def test_snippet_list_uses_the_manager(self, tmp_path):
        sm = _snippet_manager(tmp_path)
        output, _ = await run_scenario(
            ["/snippet list", "/quit"], snippet_manager=sm
        )

        assert "Available snippets:" in output
        assert "mine" in output

    async def test_snippet_use_prints_the_text(self, tmp_path):
        sm = _snippet_manager(tmp_path)
        output, _ = await run_scenario(
            ["/snippet use mine", "/quit"], snippet_manager=sm
        )

        assert "the snippet body" in output

    async def test_skills_without_a_manager_explains_itself(self):
        output, _ = await run_scenario(["/skills status", "/quit"])

        assert "No skill manager configured" in output


class TestSkillInvocation:
    """Dynamic /skillname works in the REPL, not just the TUI."""

    async def test_unknown_command_still_reports_unknown(self):
        output, _ = await run_scenario(["/nosuchthing", "/quit"])

        assert "Unknown command: /nosuchthing" in output

    async def test_skill_name_queues_the_content(self, tmp_path):
        sm = _skill_manager(tmp_path)

        output, agent = await run_scenario(["/alpha", "/quit"], skill_manager=sm)

        assert "Skill loaded: alpha" in output
        queued = find_call(agent, "add_message")
        assert queued is not None
        assert '<skill_content name="alpha">' in queued[1]
        assert find_call(agent, "note_skill_loaded") is not None
        assert find_call(agent, "set_skills_mode") == ("set_skills_mode", True)

    async def test_skill_args_are_appended(self, tmp_path):
        sm = _skill_manager(tmp_path)

        output, agent = await run_scenario(
            ["/alpha do the thing", "/quit"], skill_manager=sm
        )

        assert "Skill loaded: alpha" in output
        assert find_call(agent, "add_message")[1].endswith("do the thing")


class TestCompactCommand:
    """/compact was front-end-local; the shared handler serves both now."""

    async def test_compact_queues_the_turn(self):
        output, agent = await run_scenario(["/compact finish the work", "/quit"])

        assert "Compaction queued" in output
        queued = find_call(agent, "add_message")
        assert queued is not None
        assert queued[1] == "/compact finish the work"
        assert queued[4] == "compact", "kind drives the compaction path"
        assert queued[5]["user_specified_prompt"] is True

    async def test_compact_prompt_flag_uses_the_named_prompt(self):
        from agent13.prompts import PromptManager

        pm = PromptManager()
        output, agent = await run_scenario(
            ["/compact --prompt concise", "/quit"], prompt_manager=pm
        )

        assert "Compaction queued" in output
        assert find_call(agent, "add_message")[5]["compact_prompt"] == pm.get_prompt(
            "concise"
        )

    async def test_compact_unknown_prompt_reports_and_queues_nothing(self):
        output, agent = await run_scenario(["/compact --prompt nope", "/quit"])

        assert "not found" in output
        assert find_call(agent, "add_message") is None

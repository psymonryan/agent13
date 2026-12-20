#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""The reasoning-tool-call switch: off / notify (default) / execute.

The heuristic reads tool calls out of a model's reasoning TEXT. It fired for
real on 2026-12-07: the model reasoned about the `command` tool, finished with
finish_reason "stop" and NO tool call, and the heuristic executed `command`
with no arguments at all. So it is gated, and it reports rather than acts.

Two properties matter more than the rest, and each has its own class below:

  * EXECUTING is strictly opt-in - an unrecognised value must never fall
    through to the dangerous end of the switch;
  * the three layers resolve flag > per-project pin > config, through the one
    function that owns that rule.

The loop tests drive the REAL agent loop with a scripted stream (the harness
pattern from tests/test_transient_backend_retry.py) and gate on the queue's
own terminus, never on a sleep.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent13 import core as core_mod
from agent13 import turn as turn_mod
from agent13.commands import (
    COMMANDS,
    _complete_tool_calls_in_reasoning,
    execute_tool_calls_in_reasoning,
)
from agent13.config import TOOL_CALLS_IN_REASONING_MODES, Config
from agent13.core import Agent
from agent13.events import AgentEvent
from agent13.fileio import ConfigFileError
from agent13.pins import (
    get_pinned_tool_calls_in_reasoning,
    pin_tool_calls_in_reasoning,
    unpin_tool_calls_in_reasoning,
)


@pytest.fixture
def pins_env(tmp_path, monkeypatch):
    """Isolated config dir + temp project dir for pin operations."""
    config_dir = tmp_path / "agent13-config"
    config_dir.mkdir()
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(config_dir))
    monkeypatch.chdir(project_dir)
    return project_dir


# --------------------------------------------------------------------------
# Scripted transport
# --------------------------------------------------------------------------

# Matches detect_tool_calls_in_reasoning's XML pattern. Deliberately contains
# no "{" - a brace would send it down the JSON path instead.
REASONING = (
    "The user wants a command run. I should use "
    '<function=command><parameter name="command">echo hello</parameter>'
)


def _chunk(content=None, reasoning=None, tool_calls=None, finish_reason=None):
    delta = SimpleNamespace(
        content=content, reasoning_content=reasoning, tool_calls=tool_calls
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=None)


class _FakeStream:
    def __init__(self, chunks=()):
        self._chunks = list(chunks)

    async def close(self):
        pass

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk


class _FakeClient:
    """Replays a script; the LAST entry repeats."""

    def __init__(self, script):
        self.script = list(script)
        self.attempts = 0
        self.chat = MagicMock()
        self.chat.completions = MagicMock()
        self.chat.completions.create = self._create

    async def _create(self, **kwargs):
        outcome = self.script[min(self.attempts, len(self.script) - 1)]
        self.attempts += 1
        return outcome


def _reasoning_then_answer():
    """Turn 1 reasons a tool call into existence; turn 2 answers plainly.

    Two entries so the "execute" path (which continues the loop) terminates
    instead of re-detecting the same reasoning forever.
    """
    return [
        _FakeStream([_chunk(reasoning=REASONING), _chunk(finish_reason="stop")]),
        _FakeStream([_chunk(content="done"), _chunk(finish_reason="stop")]),
    ]


def _fabricated_tool_calls(messages):
    """Tool names the heuristic put into the history as real tool calls.

    This is the harm: the model only DISCUSSED the tool, but the conversation
    now contains an assistant message asserting it was called - which is what
    the model reads back on the next turn.
    """
    return [
        tc["function"]["name"]
        for m in messages
        if m.get("role") == "assistant" and m.get("tool_calls")
        for tc in m["tool_calls"]
    ]


async def _run(monkeypatch, mode, timeout=10.0):
    """Run one turn and report what was executed, reported and fabricated."""
    queue_log = []
    monkeypatch.setattr(
        core_mod,
        "log_queue_complete",
        lambda item_id, status: queue_log.append(status),
    )

    executed = []

    def _execute_tool(name, arguments):
        executed.append((name, arguments))
        return "ran"

    client = _FakeClient(_reasoning_then_answer())
    agent = Agent(
        client=client,
        model="test-model",
        execute_tool=_execute_tool,
        tool_calls_in_reasoning=mode,
    )

    events = []
    agent.on_event(events.append)

    await agent.add_message("Hello")
    task = asyncio.create_task(agent.run())
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline and not queue_log:
            await asyncio.sleep(0.01)
    finally:
        agent.stop()
        await task

    assert queue_log, f"the turn never reached its terminus (mode={mode})"
    notifications = [
        e.data.get("message", "") for e in events if e.event == AgentEvent.NOTIFICATION
    ]
    return SimpleNamespace(
        executed=executed,
        notifications=notifications,
        events=events,
        messages=agent.messages,
        fabricated=_fabricated_tool_calls(agent.messages),
    )


# --------------------------------------------------------------------------
# The three behaviours
# --------------------------------------------------------------------------


class TestOff:
    """Do not even scan."""

    async def test_nothing_is_executed_and_nothing_is_notified(self, monkeypatch):
        run = await _run(monkeypatch, "off")
        assert run.executed == []
        assert not [m for m in run.notifications if "reasoning field" in m]
        assert run.fabricated == [], "no phantom tool call may reach the history"


class TestReport:
    """The default: say so, never act on it."""

    async def test_it_notifies_but_does_not_execute(self, monkeypatch):
        run = await _run(monkeypatch, "notify")
        assert run.executed == [], "notify must never execute"
        notices = [m for m in run.notifications if "NOT executing" in m]
        assert notices, f"expected a notification, got {run.notifications}"
        assert "command" in notices[0]

    async def test_it_does_not_fabricate_a_tool_call_in_the_history(self, monkeypatch):
        """The harm being fixed: the model only DISCUSSED the tool.

        The execute path appends an assistant message asserting the call and
        continues the loop, so the next turn reads back a tool call that never
        happened. notify must leave no trace of one.
        """
        run = await _run(monkeypatch, "notify")
        assert run.fabricated == []
        assert not [e for e in run.events if e.event == AgentEvent.TOOL_CALL]


class TestExecute:
    """The old unconditional behaviour, still available."""

    async def test_it_executes_the_detected_call(self, monkeypatch):
        run = await _run(monkeypatch, "execute")
        assert run.executed == [("command", {"command": "echo hello"})]

    async def test_it_still_fabricates_the_tool_call(self, monkeypatch):
        """Pins the OLD behaviour, so execute is a real rollback target."""
        run = await _run(monkeypatch, "execute")
        assert run.fabricated == ["command"]


class TestAnUnknownValueIsSafe:
    """Executing is strictly opt-in.

    A value that is not one of the three modes - a hand-edited pins file, a
    future config typo - must behave like the SAFEST end, never like execute.
    """

    async def test_it_neither_scans_nor_executes(self, monkeypatch):
        run = await _run(monkeypatch, "bogus")
        assert run.executed == []
        assert run.fabricated == []
        assert not [m for m in run.notifications if "reasoning field" in m]

    def test_the_gate_does_not_compare_against_a_negative(self):
        """Reads the source: `mode != "off"` would send an unknown value to
        execute, so the gate must ask for "execute" positively."""
        import inspect

        src = inspect.getsource(turn_mod.Turn._run_reasoning_tool_calls)
        assert 'executing = mode == "execute"' in src
        assert 'scanning = mode in ("notify", "execute")' in src


# --------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------


class TestTheDefault:
    def test_the_agent_defaults_to_notify(self):
        agent = Agent(client=_FakeClient(_reasoning_then_answer()), model="test-model")
        assert agent.tool_calls_in_reasoning == "notify"

    def test_the_config_defaults_to_notify(self):
        assert Config().tool_calls_in_reasoning == "notify"

    def test_the_shipped_default_config_says_notify(self):
        from pathlib import Path

        shipped = Path(core_mod.__file__).parent / "default_config.toml"
        assert 'tool_calls_in_reasoning = "notify"' in shipped.read_text(
            encoding="utf-8"
        )


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------


class TestTheCommand:
    def _agent(self, mode="notify"):
        return SimpleNamespace(tool_calls_in_reasoning=mode)

    def test_it_is_registered_and_completes_its_arguments(self):
        command = COMMANDS["tool-calls-in-reasoning"]
        assert command.handler is execute_tool_calls_in_reasoning
        assert _complete_tool_calls_in_reasoning(None, "") == [
            "off",
            "notify",
            "execute",
            "pin",
            "unpin",
        ]
        assert _complete_tool_calls_in_reasoning(None, "e") == ["execute"]
        assert _complete_tool_calls_in_reasoning(None, "p") == ["pin"]

    @pytest.mark.parametrize("mode", TOOL_CALLS_IN_REASONING_MODES)
    def test_each_mode_is_accepted_and_stored(self, mode):
        agent = self._agent()
        result = execute_tool_calls_in_reasoning(agent, mode)
        assert result.success
        assert agent.tool_calls_in_reasoning == mode

    def test_bare_shows_value_pin_and_config_default(self, pins_env):
        result = execute_tool_calls_in_reasoning(self._agent(), "")
        assert result.success
        assert "Tool calls in reasoning: notify" in result.message
        assert "Pinned for this project: no" in result.message
        assert "Config default: notify" in result.message

    def test_an_unknown_mode_is_refused_and_changes_nothing(self):
        agent = self._agent()
        result = execute_tool_calls_in_reasoning(agent, "bogus")
        assert not result.success
        assert agent.tool_calls_in_reasoning == "notify"
        assert "Usage:" in result.message

    def test_it_is_case_insensitive(self):
        agent = self._agent("off")
        assert execute_tool_calls_in_reasoning(agent, "NOTIFY").success
        assert agent.tool_calls_in_reasoning == "notify"


class TestTheCommandPins:
    def _agent(self, mode):
        return SimpleNamespace(tool_calls_in_reasoning=mode)

    def test_pin_keeps_the_current_setting_for_the_project(self, pins_env):
        result = execute_tool_calls_in_reasoning(self._agent("execute"), "pin")
        assert result.success
        assert get_pinned_tool_calls_in_reasoning() == "execute"

    def test_unpin_removes_it(self, pins_env):
        pin_tool_calls_in_reasoning("off")
        assert get_pinned_tool_calls_in_reasoning() == "off"
        result = execute_tool_calls_in_reasoning(self._agent("off"), "unpin")
        assert result.success
        assert get_pinned_tool_calls_in_reasoning() is None

    def test_unpin_without_a_pin_says_so(self, pins_env):
        result = execute_tool_calls_in_reasoning(self._agent("notify"), "unpin")
        assert not result.success
        assert "No tool-calls-in-reasoning pin" in result.message

    def test_the_raw_unpin_helper_reports_whether_a_pin_existed(self, pins_env):
        pin_tool_calls_in_reasoning("off")
        assert unpin_tool_calls_in_reasoning() is True
        assert unpin_tool_calls_in_reasoning() is False

    def test_a_pin_survives_and_is_visible_in_the_status(self, pins_env):
        pin_tool_calls_in_reasoning("off")
        result = execute_tool_calls_in_reasoning(self._agent("off"), "")
        assert "Pinned for this project: off" in result.message

    def test_the_pin_is_written_to_its_own_section(self, pins_env):
        import tomllib

        from agent13.pins import local_pins_file

        pin_tool_calls_in_reasoning("execute")
        data = tomllib.loads(
            local_pins_file(pins_env).read_text(encoding="utf-8")
        )
        # The project's own file has no path key: the value sits under the
        # section's semantic key.
        assert data["tool_calls_in_reasoning"]["mode"] == "execute"


# --------------------------------------------------------------------------
# Config and the precedence rule
# --------------------------------------------------------------------------


class TestConfig:
    @pytest.mark.parametrize("mode", TOOL_CALLS_IN_REASONING_MODES)
    def test_a_valid_mode_is_parsed(self, tmp_path, mode):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            f'[context]\ntool_calls_in_reasoning = "{mode}"\n', encoding="utf-8"
        )
        assert Config.from_file(config_file).tool_calls_in_reasoning == mode

    # "report" is the OLD name for the default: it must be rejected now.
    @pytest.mark.parametrize("bad", ["report", "on", "true", "EXECUTE", ""])
    def test_a_bad_value_fails_loudly(self, tmp_path, bad):
        """A typo must surface at startup, never be silently dropped - and it
        must name the values it will accept."""
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            f'[context]\ntool_calls_in_reasoning = "{bad}"\n', encoding="utf-8"
        )
        with pytest.raises(ConfigFileError, match="tool_calls_in_reasoning"):
            Config.from_file(config_file)

    def test_the_error_names_every_allowed_value(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            '[context]\ntool_calls_in_reasoning = "nope"\n', encoding="utf-8"
        )
        with pytest.raises(ConfigFileError) as exc:
            Config.from_file(config_file)
        for mode in TOOL_CALLS_IN_REASONING_MODES:
            assert mode in str(exc.value)


class TestThePrecedenceRule:
    """flag > per-project pin > config, in the one function that owns it."""

    def _resolve(self, flag, pinned, config_default):
        from agent13.cli import _resolve_setting

        return _resolve_setting(flag, pinned, config_default)

    def test_the_flag_wins(self):
        assert self._resolve("off", "execute", "notify") == "off"

    def test_the_pin_wins_over_config(self):
        assert self._resolve(None, "execute", "off") == "execute"

    def test_config_is_the_fallback(self):
        assert self._resolve(None, None, "off") == "off"

    def test_an_omitted_flag_is_not_a_value(self):
        """argparse must give None for 'omitted' or the flag cannot be told
        apart from an explicit choice - checked on the real parser."""
        import inspect

        from agent13 import cli

        src = inspect.getsource(cli.async_main)
        assert '"--tool-calls-in-reasoning"' in src
        assert "choices=TOOL_CALLS_IN_REASONING_MODES" in src
        assert "default=None" in src

    def test_the_flag_choices_come_from_the_one_home(self):
        """The tuple lives in agent13.config, so a fourth state cannot be
        added in one place and forgotten in another."""
        from agent13 import config

        assert config.TOOL_CALLS_IN_REASONING_MODES == ("off", "notify", "execute")

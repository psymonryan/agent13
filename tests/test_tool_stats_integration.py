"""Integration: an empty-argument tool call shows up in /tools.

The Qwen4 shape - a provider drops a tool call's parameters and the model
asks for `command` with no arguments.  Only the LLM is mocked: the real
turn runs, the real dispatcher resolves the real tool, and the number the
user reads in /tools is the number the stats recorded.
"""

from unittest.mock import MagicMock, patch

import pytest

from agent13.commands import execute_tools
from agent13.core import Agent
from agent13.status import get_tool_stats_summary
from tools import execute_tool


def _agent():
    agent = Agent(
        client=MagicMock(),
        model="test-model",
        execute_tool=execute_tool,
    )
    agent._running = True
    agent.messages = [{"role": "user", "content": "do the thing"}]
    agent._save_auto_context_snapshot = MagicMock()
    return agent


def _tool_call(arguments: str, name: str = "run_command"):
    """A stream that asks for one tool call, then a stream that answers."""

    async def first(*args, **kwargs):
        yield (
            "tool_calls_complete",
            {
                "tool_calls": [
                    {"name": name, "arguments": arguments, "id": "tc_1"}
                ]
            },
        )

    async def second(*args, **kwargs):
        yield ("content", "done")
        yield ("finish", {"finish_reason": "stop"})

    rounds = iter([first, second])

    def stream(*args, **kwargs):
        return next(rounds)()

    return stream


async def _run(agent, stream):
    with patch("agent13.llm.stream_response_with_tools", side_effect=stream):
        await agent._llm_turn()


class TestAnEmptyArgumentCallIsAVisibleFailure:
    """`command` asked for with no arguments at all."""

    @pytest.mark.asyncio
    async def test_the_stats_count_it_as_a_failure(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        agent = _agent()

        await _run(agent, _tool_call("{}"))

        assert agent.tool_stats.calls["run_command"] == 1
        assert "run_command" not in agent.tool_stats.successes
        summary = get_tool_stats_summary(agent)
        assert summary["total_calls"] == 1
        assert summary["total_failures"] == 1
        assert summary["success_rate"] == 0.0

    @pytest.mark.asyncio
    async def test_tools_shows_it_as_a_failure_with_no_arguments(
        self, tmp_path, monkeypatch
    ):
        """The line the user reads: 0/1, and the combo that says WHY."""
        monkeypatch.chdir(tmp_path)
        agent = _agent()

        await _run(agent, _tool_call("{}"))
        out = execute_tools(agent).message

        assert "Tool Usage  0/1 successful (0%)" in out
        assert "  run_command  0/1" in out
        # The empty combo is the signature of the provider dropping the
        # parameters - it must be named, not printed as a blank.
        assert "(no arguments)=0/1" in out

    @pytest.mark.asyncio
    async def test_the_tool_actually_ran_and_taught_the_model(
        self, tmp_path, monkeypatch
    ):
        """A failure in the stats is still a real result in the history."""
        monkeypatch.chdir(tmp_path)
        agent = _agent()

        await _run(agent, _tool_call("{}"))

        results = [
            m
            for m in agent.messages
            if m.get("role") == "tool"
        ]
        assert len(results) == 1
        assert "Missing required argument: command" in results[0]["content"]


class TestAnArgumentTheToolRejects:
    """A call that carries arguments, but arguments the tool refuses."""

    @pytest.mark.asyncio
    async def test_a_bad_mode_is_a_failure_too(self, tmp_path, monkeypatch):
        """`command` with an argument the tool rejects - no shell involved."""
        monkeypatch.chdir(tmp_path)
        agent = _agent()

        await _run(agent, _tool_call('{"mode": "bogus"}'))

        assert agent.tool_stats.calls["run_command"] == 1
        assert "run_command" not in agent.tool_stats.successes
        out = execute_tools(agent).message
        assert "modes: bogus=0/1" in out

"""The turn's phases, driven directly.

Turn.run() is a 39-line dispatcher over named phases, so each phase can be
called on its own with a stub agent - which is what these tests do.  The
whole-loop behaviour is still pinned by the integration tests
(test_transient_backend_retry drives agent.run() through the real loop, and
test_degenerate_nudge / test_polite_integration do the same for their paths);
these are the unit seams underneath them.
"""

import json
from unittest.mock import AsyncMock, MagicMock, call

from agent13 import turn as turn_mod
from agent13.events import AgentEvent
from agent13.turn import Turn


def _request():
    import httpx

    return httpx.Request("POST", "http://localhost:8111/v1/chat/completions")


def _transient(status_code=507):
    """A 5xx the classifier calls transient - a real openai error, not a mock."""
    import httpx
    from openai import InternalServerError

    response = httpx.Response(status_code, request=_request())
    return InternalServerError(
        "memory ceiling", response=response, body={"error": "memory ceiling"}
    )


def _agent():
    """A stub agent carrying only what the phases touch."""
    agent = MagicMock()
    agent.emit = AsyncMock()
    agent._running = True
    agent.mark_incomplete_turn = MagicMock()
    return agent


def _turn(agent=None, **kwargs):
    return Turn(agent or _agent(), **kwargs)


def _emitted(agent, event):
    """The payloads of every emitted event of one type, in order."""
    return [c.args[1] for c in agent.emit.await_args_list if c.args[0] == event]


def _messages(agent, event):
    return [e["message"] for e in _emitted(agent, event)]


class TestRetryOrPark:
    """_handle_stream_error: the one decision that ends or re-issues a turn."""

    async def test_a_transient_refusal_with_nothing_emitted_is_retried(
        self, monkeypatch
    ):
        monkeypatch.setattr(turn_mod, "_API_RETRY_BACKOFF", (0, 0, 0))
        agent = _agent()
        turn = _turn(agent)

        assert await turn._handle_stream_error(_transient()) is True
        assert turn.api_retries == 1
        assert _messages(agent, AgentEvent.NOTIFICATION) == [
            "Backend error (api) - retrying in 0s (attempt 1/3)"
        ]
        assert agent.mark_incomplete_turn.call_args_list == []
        assert _emitted(agent, AgentEvent.ERROR) == []

    async def test_content_already_shown_is_never_retried(self, monkeypatch):
        """Re-issuing would append a second answer under a partial one."""
        monkeypatch.setattr(turn_mod, "_API_RETRY_BACKOFF", (0, 0, 0))
        agent = _agent()
        turn = _turn(agent)
        turn.content = "half an answer"

        assert await turn._handle_stream_error(_transient()) is False
        assert turn.api_retries == 0
        assert agent.mark_incomplete_turn.call_args_list == [call(True)]
        assert _messages(agent, AgentEvent.NOTIFICATION) == [
            "Backend error (api) - turn paused, use /resume to retry"
        ]
        assert _emitted(agent, AgentEvent.ERROR)[0]["error_type"] == "api"

    async def test_a_started_tool_call_blocks_the_retry(self, monkeypatch):
        """Its widget is already in the chat - the attempt emitted something."""
        monkeypatch.setattr(turn_mod, "_API_RETRY_BACKOFF", (0, 0, 0))
        turn = _turn()
        turn.started_tool_ids = {"tc_1"}

        assert await turn._handle_stream_error(_transient()) is False

    async def test_parsed_tool_calls_block_the_retry(self, monkeypatch):
        monkeypatch.setattr(turn_mod, "_API_RETRY_BACKOFF", (0, 0, 0))
        turn = _turn()
        turn.tool_calls = [{"name": "read_file", "arguments": "{}"}]

        assert await turn._handle_stream_error(_transient()) is False

    async def test_the_budget_is_finite(self, monkeypatch):
        monkeypatch.setattr(turn_mod, "_API_RETRY_BACKOFF", (0, 0, 0))
        turn = _turn()
        turn.api_retries = turn_mod._MAX_API_RETRIES

        assert await turn._handle_stream_error(_transient()) is False
        assert turn.api_retries == turn_mod._MAX_API_RETRIES

    async def test_a_stopped_agent_is_not_retried(self, monkeypatch):
        monkeypatch.setattr(turn_mod, "_API_RETRY_BACKOFF", (0, 0, 0))
        agent = _agent()
        agent._running = False
        turn = _turn(agent)

        assert await turn._handle_stream_error(_transient()) is False

    async def test_a_permanent_error_is_reported_not_parked(self):
        """A 400 is nobody's transient: report it, and do not offer /resume."""
        agent = _agent()
        turn = _turn(agent)

        assert await turn._handle_stream_error(ValueError("boom")) is False
        assert _emitted(agent, AgentEvent.ERROR)[0]["error_type"] == "unknown"
        assert agent.mark_incomplete_turn.call_args_list == []
        assert _messages(agent, AgentEvent.NOTIFICATION) == []

    async def test_the_delay_is_indexed_by_attempt(self, monkeypatch):
        """The 5/15/45 tuple is the policy: attempt N waits its own delay."""
        slept = []

        async def _record(seconds):
            slept.append(seconds)

        monkeypatch.setattr(turn_mod.asyncio, "sleep", _record)
        turn = _turn()
        turn.api_retries = 2

        assert await turn._handle_stream_error(_transient()) is True
        assert turn.api_retries == 3
        assert slept == [45]


class TestDegenerateGuard:
    """_degenerate_guard: nudge and keep going, give up, or fall through."""

    async def test_none_falls_through_to_the_final_answer(self):
        agent = _agent()
        agent._classify_degenerate_end = MagicMock(return_value="none")
        agent._apply_degenerate_outcome = AsyncMock()
        turn = _turn(agent)
        turn.content = "an answer"

        assert await turn._degenerate_guard() == "none"
        agent._apply_degenerate_outcome.assert_not_awaited()

    async def test_a_nudge_continues_the_turn(self):
        agent = _agent()
        agent._classify_degenerate_end = MagicMock(return_value="nudge")
        agent._apply_degenerate_outcome = AsyncMock(return_value=True)
        turn = _turn(agent)
        turn.content = "a whitespace wall"
        turn.finish_reason = "length"

        assert await turn._degenerate_guard() == "continue"
        agent._apply_degenerate_outcome.assert_awaited_once_with(
            "nudge", "a whitespace wall", "", "length"
        )

    async def test_a_stop_ends_the_turn_here(self):
        agent = _agent()
        agent._classify_degenerate_end = MagicMock(return_value="stop")
        agent._apply_degenerate_outcome = AsyncMock(return_value=False)
        turn = _turn(agent)

        assert await turn._degenerate_guard() == "break"

    async def test_the_guard_sees_this_attempts_state(self):
        """finish_reason is per attempt - a stale one would misclassify."""
        agent = _agent()
        agent._classify_degenerate_end = MagicMock(return_value="none")
        turn = _turn(agent)
        turn.content = "text"
        turn.reasoning = "thought"
        turn.finish_reason = "stop"

        await turn._degenerate_guard()
        agent._classify_degenerate_end.assert_called_once_with(
            "text", "thought", "stop"
        )


class TestPoliteBlocks:
    """The lock is taken and given back around each stream, in polite mode."""

    async def test_nothing_is_acquired_when_polite_is_off(self):
        agent = _agent()
        agent._acquire_polite = AsyncMock()
        turn = _turn(agent, _polite_acquired=False)

        await turn._acquire_polite_if_needed()
        agent._acquire_polite.assert_not_awaited()

    async def test_a_free_lock_is_acquired(self):
        agent = _agent()
        agent._acquire_polite = AsyncMock()
        agent.polite_lock.is_held = MagicMock(return_value=False)
        turn = _turn(agent, _polite_acquired=True)

        await turn._acquire_polite_if_needed()
        agent._acquire_polite.assert_awaited_once()

    async def test_a_held_lock_is_not_re_acquired(self):
        """run() acquired it for the first stream; later rounds must not re-wait."""
        agent = _agent()
        agent._acquire_polite = AsyncMock()
        agent.polite_lock.is_held = MagicMock(return_value=True)
        turn = _turn(agent, _polite_acquired=True)

        await turn._acquire_polite_if_needed()
        agent._acquire_polite.assert_not_awaited()

    def test_a_held_lock_is_released(self):
        agent = _agent()
        agent.polite_lock.is_held = MagicMock(return_value=True)
        turn = _turn(agent, _polite_acquired=True)

        turn._release_polite_if_held()
        agent.polite_lock.release.assert_called_once()

    def test_release_is_skipped_when_polite_is_off(self):
        agent = _agent()
        agent.polite_lock.is_held = MagicMock(return_value=True)
        turn = _turn(agent, _polite_acquired=False)

        turn._release_polite_if_held()
        agent.polite_lock.release.assert_not_called()


class TestEndTurnOnCancel:
    """ask_user's CANCEL ends the turn: the result is RECORDED (history
    stays valid - every tool_call answered) and "break" stops the round
    loop, so no second LLM round spends tokens on an ack (2026-12-23:
    cancel should go back to idle)."""

    CANCEL = json.dumps({"cancelled": True, "note": "the user cancelled",
                         "end_turn": True})
    ORDINARY = json.dumps({"selected": "beta", "followed": "equal"})

    def _stub_agent(self, results):
        """results: one display_text per executed call, in order."""
        agent = _agent()
        agent.messages = []
        agent._turn_tool_seq = 0
        agent._execute_tool_async = AsyncMock(side_effect=list(results))
        agent._build_tool_result_content = AsyncMock(
            side_effect=lambda result, name, tc_id: (
                {"role": "tool", "content": result}, []
            )
        )
        # Everything AFTER the tool loop, stubbed inert so a "continue"
        # test reaches the end of the method.
        agent._wait_if_paused = AsyncMock()
        agent._set_status = AsyncMock()
        agent.queue.has_interrupt = False
        agent._datetime_nudge_due = MagicMock(return_value=False)
        agent._should_check_threshold = MagicMock(return_value=False)
        return agent

    def _turn_with(self, agent, calls):
        turn = _turn(agent)
        turn.tool_calls = [
            {"id": f"tc_{i}", "name": name, "arguments": "{}"}
            for i, name in enumerate(calls)
        ]
        return turn

    async def test_the_cancel_marker_breaks_the_round(self):
        agent = self._stub_agent([self.CANCEL])
        turn = self._turn_with(agent, ["ask_user"])

        assert await turn._run_tool_calls() == "break"
        # The result was recorded - history stays API-valid: the
        # assistant tool-call message PLUS the answered tool result.
        assert len(agent.messages) == 2
        assert agent.messages[0]["role"] == "assistant"
        assert agent.messages[1]["content"] == self.CANCEL

    async def test_an_ordinary_answer_continues(self):
        agent = self._stub_agent([self.ORDINARY])
        turn = self._turn_with(agent, ["ask_user"])

        assert await turn._run_tool_calls() == "continue"

    async def test_the_marker_ends_only_an_ask_user_round(self):
        """A stray end_turn in another tool's JSON is not a stop signal."""
        agent = self._stub_agent([self.CANCEL])
        turn = self._turn_with(agent, ["command"])

        assert await turn._run_tool_calls() == "continue"

    async def test_a_malformed_result_never_breaks(self):
        agent = self._stub_agent(["not json {"])
        turn = self._turn_with(agent, ["ask_user"])

        assert await turn._run_tool_calls() == "continue"

    async def test_a_batch_still_completes_before_the_break(self):
        """ask_user cancels mid-batch: the remaining calls must still RUN
        and be recorded (all tool_calls answered) before the round ends."""
        agent = self._stub_agent([self.CANCEL, self.ORDINARY])
        turn = self._turn_with(agent, ["ask_user", "read_file"])

        assert await turn._run_tool_calls() == "break"
        assert agent._execute_tool_async.await_count == 2
        assert len(agent.messages) == 3  # assistant + two tool results

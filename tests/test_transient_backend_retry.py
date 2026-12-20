"""A refused or aborted backend request RETRIES, then PARKS - never "complete".

The bug this pins (observed 2026-12-01): ``_llm_turn``'s ``except Exception``
logged the failure, emitted ERROR and then ``break`` - so the turn ended as if
the model had finished. A 507 memory-ceiling refusal (twice, 2026-11-02) and a
mid-stream SSE ``{"error": ...}`` (2026-11-29) each stopped a live user
instruction mid-task, with no way to continue it.

The agreed design (see records/agent13_current_truth.md 3.16):

* retry ONLY when the attempt emitted nothing - content already on screen
  cannot be un-shown, so a re-issue would append a second answer under a
  partial one;
* notify on EVERY retry (a silent 45 s wait is indistinguishable from a hang);
* PARK when the retries are exhausted or the output cannot be un-shown: the
  dangling user message stays in history and ``/resume`` re-runs the turn;
* a permanent error (400/401/403) keeps today's behaviour exactly.

These drive the REAL agent loop with a scripted stream, so they cover the retry
loop, the park, and the history state ``/resume`` reads - not just the
classifiers in isolation.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent13 import core as core_mod
from agent13 import turn as turn_mod
from agent13.core import Agent
from agent13.events import AgentEvent
from agent13.llm import (
    NetworkError,
    categorize_error,
    is_transient_backend_error,
    is_unrecoverable_stream_error,
)


# --------------------------------------------------------------------------
# Scripted transport: chunks, streams, and a client that replays a script
# --------------------------------------------------------------------------


def _chunk(content=None, reasoning=None, tool_calls=None, finish_reason=None):
    """One streamed chunk, shaped like the SDK's ChatCompletionChunk.

    ``reasoning_content`` and ``tool_calls`` are ALWAYS present (as None when
    unused), because the SDK's model sets them as attributes and the product
    reads them with ``hasattr``.
    """
    delta = SimpleNamespace(
        content=content, reasoning_content=reasoning, tool_calls=tool_calls
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=None)


def _tool_call_chunk(name="read_file", tc_id="tc_1", arguments='{"path"'):
    """A chunk that names a tool call - the UI shows a widget for it at once."""
    return _chunk(
        tool_calls=[
            SimpleNamespace(
                index=0,
                id=tc_id,
                function=SimpleNamespace(name=name, arguments=arguments),
            )
        ]
    )


class _FakeStream:
    """An async-iterable of chunks, with the SDK's async ``close()``.

    ``error`` is raised AFTER the chunks are consumed - the real shape of a
    connection that dies mid-generation. An ``error`` with no chunks models a
    drop before any output; with chunks, a drop after output was delivered.
    """

    def __init__(self, chunks=(), error=None):
        self._chunks = list(chunks)
        self._error = error
        self.closed = False

    async def close(self):
        self.closed = True

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk
        if self._error is not None:
            raise self._error


class _FakeClient:
    """A stand-in for ``AsyncOpenAI`` whose stream call replays a script.

    Each script entry is either an exception INSTANCE (raised, exactly as the
    SDK raises it) or a ``_FakeStream`` (returned). The LAST entry repeats, so
    "always fails" is a one-element script. ``attempts`` counts the HTTP
    requests the agent actually issued - the number that proves a retry
    happened (or did not).
    """

    def __init__(self, script):
        self.script = list(script)
        assert self.script, "a script needs at least one outcome"
        self.attempts = 0
        self.chat = MagicMock()
        self.chat.completions = MagicMock()
        self.chat.completions.create = self._create

    async def _create(self, **kwargs):
        outcome = self.script[min(self.attempts, len(self.script) - 1)]
        self.attempts += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _answer(text):
    """A stream that completes normally with ``text``."""
    return _FakeStream([_chunk(content=text), _chunk(finish_reason="stop")])


# --------------------------------------------------------------------------
# Real exceptions, built the way the SDK builds them
# --------------------------------------------------------------------------


def _request():
    import httpx

    return httpx.Request("POST", "http://localhost:8111/v1/chat/completions")


def _status_error(cls, status_code, message="backend refused"):
    """A real ``openai`` status error - NOT a mock, so isinstance is honest."""
    import httpx

    response = httpx.Response(status_code, request=_request())
    return cls(message, response=response, body={"error": message})


def _internal_server_error(status_code=507):
    from openai import InternalServerError

    return _status_error(InternalServerError, status_code, "memory ceiling")


def _connection_error():
    from openai import APIConnectionError

    return APIConnectionError(request=_request())


def _transport_error(message="peer closed connection"):
    """The RAW transport error a body that dies mid-iteration raises.

    No ``openai`` class covers it, so it must come from the SDK's own HTTP
    module - which is ``httpx2`` on openai 3.x (see llm._TRANSPORT_ERRORS).
    """
    from agent13.llm import _TRANSPORT_ERRORS

    assert _TRANSPORT_ERRORS, "the SDK's transport error classes did not resolve"
    return _TRANSPORT_ERRORS[0](message)


def _mid_stream_api_error():
    """The SDK's mid-stream raise: a PLAIN APIError (openai/_streaming.py).

    This is the 2026-11-29 shape - the backend reporting a failure inside the
    response body, with nothing to classify by HTTP status. The SDK sets
    ``body`` to the server's ``error`` object, so the machine code sits at
    ``body["code"]``.
    """
    from openai import APIError

    message = (
        "Model output contains an unrecoverable tool call. "
        "Previously delivered tool calls must not be executed again on retry."
    )
    return APIError(
        message,
        request=_request(),
        body={"message": message, "code": "incomplete_tool_call"},
    )


# --------------------------------------------------------------------------
# Driving one turn through the real agent loop
# --------------------------------------------------------------------------


class _Turn:
    """What one turn did: the events it emitted and how the queue called it."""

    def __init__(self, agent, client, events, queue_log):
        self.agent = agent
        self.client = client
        self.events = events
        self.queue_log = queue_log

    def of(self, event):
        return [e for e in self.events if e.event == event]

    @property
    def errors(self):
        return self.of(AgentEvent.ERROR)

    @property
    def notifications(self):
        """Every NOTIFICATION's message, in order."""
        return [e.data.get("message", "") for e in self.of(AgentEvent.NOTIFICATION)]

    @property
    def retry_notices(self):
        return [m for m in self.notifications if "retrying in" in m]

    @property
    def park_notices(self):
        return [m for m in self.notifications if "turn paused" in m]

    @property
    def assistant_texts(self):
        return [
            m.get("content", "")
            for m in self.agent.messages
            if m.get("role") == "assistant"
        ]


async def _run_turn(monkeypatch, script, backoff=(0, 0, 0), timeout=10.0):
    """Run ONE user turn to its terminus and report what happened.

    The terminus is the queue's own verdict for the item - ``log_queue_complete``
    is called at the end of ``_process_item`` on every path, so polling for it
    is deterministic (no sleep-and-hope; see the burn scars in AGENTS.md).

    ``backoff`` defaults to zeros: the real tuple totals 65 s and is read at
    call time, and these tests assert the retry POLICY, not the waiting.
    """
    monkeypatch.setattr(turn_mod, "_API_RETRY_BACKOFF", backoff)

    queue_log = []
    monkeypatch.setattr(
        core_mod, "log_queue_complete", lambda item_id, status: queue_log.append(status)
    )

    client = _FakeClient(script)
    agent = Agent(client=client, model="test-model")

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

    assert queue_log, (
        "the turn never reached its terminus - events seen: "
        f"{[e.event.value for e in events]}"
    )
    return _Turn(agent, client, events, queue_log)


# --------------------------------------------------------------------------
# The classifiers
# --------------------------------------------------------------------------


class TestTransientClassification:
    """Which failures are worth re-issuing the SAME request for."""

    @pytest.mark.parametrize("status_code", [500, 502, 503, 507])
    def test_a_5xx_is_transient(self, status_code):
        assert is_transient_backend_error(_internal_server_error(status_code))

    def test_a_rate_limit_is_transient(self):
        from openai import RateLimitError

        assert is_transient_backend_error(_status_error(RateLimitError, 429))

    def test_a_connection_error_and_a_timeout_are_transient(self):
        from openai import APITimeoutError

        assert is_transient_backend_error(_connection_error())
        assert is_transient_backend_error(APITimeoutError(request=_request()))

    def test_a_dropped_transport_error_is_transient(self):
        """The RAW transport error no openai class covers (openai 3.x httpx2)."""
        error = _transport_error()
        assert not isinstance(error, __import__("openai").APIError)
        assert is_transient_backend_error(error)

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_a_4xx_is_NOT_transient(self, status_code):
        from openai import APIStatusError

        assert not is_transient_backend_error(_status_error(APIStatusError, status_code))

    def test_a_mid_stream_api_error_is_NOT_transient(self):
        """It must never be replayed - the server's own text forbids it."""
        assert not is_transient_backend_error(_mid_stream_api_error())

    def test_an_arbitrary_exception_is_not_transient(self):
        assert not is_transient_backend_error(ValueError("boom"))

    def test_the_mid_stream_api_error_is_the_unrecoverable_one(self):
        assert is_unrecoverable_stream_error(_mid_stream_api_error())

    def test_a_transport_or_status_error_is_NOT_unrecoverable(self):
        """Only the base APIError is the SDK's mid-stream raise.

        A transport error is handled by the RETRY path; a status error by
        neither (it is permanent). Classifying either as unrecoverable would
        park a turn that could simply have been retried.
        """
        assert not is_unrecoverable_stream_error(_connection_error())
        assert not is_unrecoverable_stream_error(_transport_error())
        assert not is_unrecoverable_stream_error(_internal_server_error(507))
        assert not is_unrecoverable_stream_error(ValueError("boom"))

    @pytest.mark.parametrize("code", ["incomplete_tool_call", "invalid_tool_call"])
    def test_a_tool_call_code_in_the_body_is_unrecoverable(self, code):
        """The primary path: the SDK's body carries the server's machine code.

        The message here does NOT identify a tool-call failure, so this pins
        the ``body["code"]`` branch on its own.
        """
        from openai import APIError

        error = APIError("mid-stream failure", request=_request(), body={"code": code})
        assert is_unrecoverable_stream_error(error)

    def test_a_codeless_body_falls_back_to_the_message(self):
        """The 2026-11-29 shape: ``body=None``, only the message identifies it."""
        from openai import APIError

        error = APIError(
            "Model output contains an unrecoverable tool call.",
            request=_request(),
            body=None,
        )
        assert is_unrecoverable_stream_error(error)

    def test_an_unrelated_bare_api_error_is_NOT_unrecoverable(self):
        """Only the tool-call failure is named.

        A bare APIError for some other reason may be given the one-shot retry
        (see TestUnrecoverableOneShotRetry) instead of parking a resumable turn.
        """
        from openai import APIError

        error = APIError(
            "Something else went wrong mid-stream.",
            request=_request(),
            body={"message": "Something else went wrong mid-stream."},
        )
        assert not is_unrecoverable_stream_error(error)

    def test_categorize_error_names_a_transport_error(self):
        """It used to be "Unexpected error: " with an EMPTY message.

        The transport exception often carries no text at all, so the
        user-facing notification read "Backend error (unknown)".
        """
        result = categorize_error(_transport_error("peer closed connection"))
        assert isinstance(result, NetworkError)
        assert result.error_type == "network"
        assert type(_transport_error()).__name__ in str(result)


# --------------------------------------------------------------------------
# Retry, then recover
# --------------------------------------------------------------------------


class TestRetryThenRecover:
    """A refusal that clears is retried, and the turn finishes normally."""

    @pytest.mark.asyncio
    async def test_a_connection_error_is_retried_and_the_turn_completes(
        self, monkeypatch
    ):
        turn = await _run_turn(
            monkeypatch, [_connection_error(), _answer("Recovered")]
        )

        assert turn.client.attempts == 2, "one retry = two requests"
        assert turn.retry_notices == [
            "Backend error (network) - retrying in 0s (attempt 1/3)"
        ]
        assert turn.assistant_texts == ["Recovered"]
        assert turn.errors == [], "a retried attempt is not a user-facing error"
        assert turn.park_notices == []
        assert not turn.agent.has_incomplete_turn
        assert turn.queue_log == ["complete"]

    @pytest.mark.asyncio
    async def test_a_507_that_clears_is_retried_and_the_turn_completes(
        self, monkeypatch
    ):
        """The 2026-11-02 shape: a memory ceiling that clears when a model unloads."""
        turn = await _run_turn(monkeypatch, [_internal_server_error(507), _answer("OK")])

        assert turn.client.attempts == 2
        assert len(turn.retry_notices) == 1
        assert turn.assistant_texts == ["OK"]
        assert not turn.agent.has_incomplete_turn

    @pytest.mark.asyncio
    async def test_a_drop_before_any_output_is_retried(self, monkeypatch):
        """A connection that dies before emitting anything is replayable."""
        turn = await _run_turn(
            monkeypatch,
            [_FakeStream(error=_transport_error()), _answer("Recovered")],
        )

        assert turn.client.attempts == 2
        assert len(turn.retry_notices) == 1
        assert turn.assistant_texts == ["Recovered"]
        assert not turn.agent.has_incomplete_turn


# --------------------------------------------------------------------------
# Retry, then park
# --------------------------------------------------------------------------


class TestRetryThenPark:
    """When it cannot be replayed, the turn PARKS - it does not "complete"."""

    @pytest.mark.asyncio
    async def test_a_persistent_refusal_parks_after_the_retry_budget(
        self, monkeypatch
    ):
        turn = await _run_turn(monkeypatch, [_internal_server_error(507)])

        assert turn.client.attempts == 4, "the first attempt plus three retries"
        assert len(turn.retry_notices) == 3
        assert [m.split("(attempt ")[1][0] for m in turn.retry_notices] == ["1", "2", "3"]
        assert len(turn.errors) == 1, "ERROR once, when the turn gives up"
        assert turn.park_notices == [
            "Backend error (api) - turn paused, use /resume to retry"
        ]
        assert turn.agent.has_incomplete_turn

    @pytest.mark.asyncio
    async def test_the_parked_turn_is_RESUMABLE_with_no_new_machinery(
        self, monkeypatch
    ):
        """The park's whole point: /resume can re-run it.

        The chain is ``mark_incomplete_turn(True)`` -> ``Agent.has_incomplete_turn``
        (the /resume gate in both front-ends) -> ``continue_incomplete_turn`` ->
        ``history.has_incomplete_turn()`` Case 3 ("user message with no
        assistant reply"). This asserts the HISTORY half, which is the part the
        park itself does not set.
        """
        turn = await _run_turn(monkeypatch, [_internal_server_error(507)])

        # Both halves of the chain, asserted together: the gate the front-ends
        # read, and the history state the resume itself reads. Without the park
        # the first is False and /resume refuses.
        assert turn.agent.has_incomplete_turn
        assert turn.agent.history.has_incomplete_turn()
        assert turn.agent.messages[-1]["role"] == "user"
        assert turn.assistant_texts == [], "nothing was appended for the failed turn"

    @pytest.mark.asyncio
    async def test_output_already_delivered_is_never_retried(self, monkeypatch):
        """Content cannot be un-shown: a re-issue would double-answer."""
        turn = await _run_turn(
            monkeypatch,
            [
                _FakeStream(
                    [_chunk(content="Here is the first half")],
                    error=_connection_error(),
                ),
                _answer("Recovered"),
            ],
        )

        assert turn.client.attempts == 1, "a retry would append a second answer"
        assert turn.retry_notices == []
        assert turn.park_notices != []
        assert turn.agent.has_incomplete_turn

    @pytest.mark.asyncio
    async def test_a_started_tool_call_blocks_the_retry(self, monkeypatch):
        """A TOOL_CALL_STARTED widget is already in the chat, so it counts.

        This is the only case pinned by ``_started_tool_ids``: the stream never
        reached ``tool_calls_complete``, so ``tool_calls`` is still None and
        the tool list alone would call this attempt empty.
        """
        turn = await _run_turn(
            monkeypatch,
            [
                _FakeStream([_tool_call_chunk()], error=_connection_error()),
                _answer("Recovered"),
            ],
        )

        assert turn.client.attempts == 1
        assert turn.retry_notices == []
        assert turn.park_notices != []
        assert len(turn.of(AgentEvent.TOOL_CALL_STARTED)) == 1

    @pytest.mark.asyncio
    async def test_the_mid_stream_api_error_parks_without_retrying(self, monkeypatch):
        """The 2026-11-29 shape: the backend forbids replaying the request."""
        turn = await _run_turn(
            monkeypatch,
            [_FakeStream([_chunk(content="partial")], error=_mid_stream_api_error())],
        )

        assert turn.client.attempts == 1
        assert turn.retry_notices == []
        assert turn.park_notices == [
            "Backend error (api) - turn paused, use /resume to retry"
        ]
        assert turn.agent.has_incomplete_turn


# --------------------------------------------------------------------------
# The one-shot retry: a tool-call failure with nothing delivered
# --------------------------------------------------------------------------


class TestUnrecoverableOneShotRetry:
    """A mid-stream tool-call failure re-issues ONCE, then parks.

    The server forbids re-running calls it already DELIVERED. With nothing out,
    a re-issue is a fresh generation - and the tool-call corruption clears on a
    clean one - so the turn retries once. A second failure parks; it never
    loops.
    """

    @pytest.mark.asyncio
    async def test_a_tool_call_failure_with_nothing_delivered_retries_once(
        self, monkeypatch
    ):
        turn = await _run_turn(
            monkeypatch,
            [_FakeStream(error=_mid_stream_api_error()), _answer("Recovered")],
        )

        assert turn.client.attempts == 2, "one retry = two requests"
        assert turn.retry_notices == []
        assert turn.assistant_texts == ["Recovered"]
        assert turn.errors == [], "a retried attempt is not a user-facing error"
        assert turn.park_notices == []
        assert not turn.agent.has_incomplete_turn
        assert turn.queue_log == ["complete"]

    @pytest.mark.asyncio
    async def test_a_persistent_tool_call_failure_retries_once_then_parks(
        self, monkeypatch
    ):
        """The one-shot latch: a second identical failure parks, it does not loop."""
        turn = await _run_turn(
            monkeypatch, [_FakeStream(error=_mid_stream_api_error())]
        )

        assert turn.client.attempts == 2, "the first attempt plus the one retry"
        assert len(turn.errors) == 1, "ERROR once, when the turn gives up"
        assert turn.park_notices == [
            "Backend error (api) - turn paused, use /resume to retry"
        ]
        assert turn.agent.has_incomplete_turn


# --------------------------------------------------------------------------
# Permanent errors are deliberately unchanged
# --------------------------------------------------------------------------


class TestPermanentErrorsUnchanged:
    """400/401/403 keep today's behaviour: reported, turn over, no park."""

    @pytest.mark.asyncio
    async def test_a_400_is_not_retried_and_does_not_park(self, monkeypatch):
        from openai import BadRequestError

        turn = await _run_turn(
            monkeypatch, [_status_error(BadRequestError, 400, "bad model")]
        )

        assert turn.client.attempts == 1
        assert turn.retry_notices == []
        assert turn.park_notices == [], "a permanent error is not resumable"
        assert not turn.agent.has_incomplete_turn
        assert len(turn.errors) == 1
        assert turn.queue_log == ["complete"]

    @pytest.mark.asyncio
    async def test_an_arbitrary_exception_is_still_reported(self, monkeypatch):
        """Not every failure is a backend error - a bug must still surface."""
        turn = await _run_turn(monkeypatch, [ValueError("boom")])

        assert turn.client.attempts == 1
        assert turn.park_notices == []
        assert len(turn.errors) == 1
        assert turn.errors[0].data.get("error_type") == "unknown"


# --------------------------------------------------------------------------
# The policy itself
# --------------------------------------------------------------------------


class TestRetryPolicy:
    """The numbers, pinned so a change to them is a deliberate act."""

    def test_three_attempts_over_about_a_minute(self):
        assert turn_mod._MAX_API_RETRIES == 3
        assert turn_mod._API_RETRY_BACKOFF == (5, 15, 45)
        assert len(turn_mod._API_RETRY_BACKOFF) == turn_mod._MAX_API_RETRIES

    @pytest.mark.asyncio
    async def test_the_delays_are_the_ones_announced(self, monkeypatch):
        """The notification's number is the sleep the user actually waits.

        The backoff is read at CALL time (a test that patches the constant must
        change the behaviour), and the index is clamped, so a backoff tuple
        shorter than the attempt cap cannot IndexError.
        """
        sleeps = []
        real_sleep = asyncio.sleep

        async def _record_sleep(delay, *args, **kwargs):
            sleeps.append(delay)
            await real_sleep(0)

        monkeypatch.setattr(core_mod.asyncio, "sleep", _record_sleep)

        turn = await _run_turn(
            monkeypatch, [_internal_server_error(507)], backoff=(7, 11, 13)
        )

        assert turn.client.attempts == 4
        # `asyncio.sleep` is patched on the module itself, so the harness's own
        # 0.01 s polling ticks land in the list too - the backoff values are the
        # only sleeps of a second or more.
        assert [d for d in sleeps if d >= 1] == [7, 11, 13]
        assert turn.retry_notices == [
            "Backend error (api) - retrying in 7s (attempt 1/3)",
            "Backend error (api) - retrying in 11s (attempt 2/3)",
            "Backend error (api) - retrying in 13s (attempt 3/3)",
        ]

    @pytest.mark.asyncio
    async def test_a_short_backoff_tuple_cannot_IndexError(self, monkeypatch):
        """Defensive: the clamp, not the length of the tuple, bounds the index."""
        turn = await _run_turn(monkeypatch, [_connection_error()], backoff=(3,))

        assert turn.client.attempts == 4
        assert len(turn.retry_notices) == 3

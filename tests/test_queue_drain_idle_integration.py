"""Integration: ESC out of a polite lock wait, then /delete q 1, ends the pause.

Only the LLM client is faked - and it is never called: the agent is blocked
on the polite lock the whole time, which is exactly the state the user was in
when he hit this (see the ticket text quoted in test_queue_drain_idle.py).

The run loop parks on `_pause_event.wait()`, so emptying the queue has to
release the pause itself; nothing else would ever wake it. This drives the
REAL loop, the REAL lock and the REAL `/delete q` command, and asserts the
agent comes back to idle on its own - no `/resume`.
"""

import asyncio
import time

import pytest
from filelock import FileLock

from agent13.commands import run_command
from agent13.core import Agent, AgentStatus, PauseState


class _FakeClient:
    """Just enough client for the polite key and (never) an LLM call."""

    def __init__(self, base_url="http://polite-test:8111/v1/"):
        self.base_url = base_url


async def _wait_until(predicate, timeout=10.0, what="condition"):
    """Poll until *predicate* holds. No sleep-and-hope: a failure names it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.asyncio
async def test_delete_after_esc_returns_the_agent_to_idle(tmp_path, monkeypatch):
    # Hermetic: the polite lock file lands in the temp config dir, not the
    # real ~/.agent13/locks.
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(tmp_path))

    agent = Agent(client=_FakeClient(), model="test-model")
    # An explicit provider key keeps the lock file out of the real backends'
    # namespaces (set_polite accepts one for exactly this).
    agent.set_polite(0.05, provider="fake_drain_test")
    lock_path = agent.polite_lock.path

    # Somebody else holds the lock: the agent's turn can only wait for it.
    holder = FileLock(str(lock_path))
    holder.acquire(timeout=0)

    task = None
    try:
        await agent.add_message("hello")
        task = asyncio.create_task(agent.run())
        await _wait_until(
            lambda: agent.status == AgentStatus.WAITING,
            what="the polite lock wait",
        )

        # ESC during a polite wait: the front-end cancels the task, restarts
        # the loop in a pausing state, and the item stays in the queue.
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        agent._pause_on_start = True
        task = asyncio.create_task(agent.run())

        await _wait_until(lambda: agent.is_paused, what="the agent to pause")

        # The reported state: paused, one item queued, nothing in flight.
        assert agent.queue.pending_count == 1
        assert agent.queue.current is None

        result = run_command("delete", agent, "q 1")

        assert result.success
        assert result.refresh_status is True
        assert agent.queue.pending_count == 0

        # The whole point: no /resume - the agent ends the task itself.
        await _wait_until(
            lambda: agent.is_idle,
            what="the agent to return to idle after the queue drained",
        )
        assert agent.pause_state.value == "running"
    finally:
        if task is not None:
            agent.stop()
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                task.cancel()
        if holder.is_locked:
            holder.release()


# --------------------------------------------------------------------------
# The TUI half: the status bar is what the user was actually looking at
# --------------------------------------------------------------------------


class _FakeMCP:
    """Stands in for MCPManager - just the attributes the TUI reads."""

    def __init__(self):
        from unittest.mock import AsyncMock

        self.connecting = False
        self.connect_all = AsyncMock(return_value={})
        self.servers = {}
        self._shutting_down = False

    def is_connected(self):
        return True


def _make_app(agent):
    """An AgentTUI whose agent is REAL (the loop is the only stub).

    Same shape as tests/test_queue_promote_integration.py: the app is built
    with a stub client, then given the agent the test controls.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from ui.tui import AgentTUI as ChatApp

    with patch("ui.tui.get_config", return_value=MagicMock()):
        app = ChatApp(
            client=MagicMock(),
            model="test-model",
            model_names=["test-model"],
            provider="test",
        )

    agent.provider_name = "test"
    mcp = _FakeMCP()
    agent._mcp = mcp
    agent._mcp_server_configs = []
    agent._ensure_mcp = AsyncMock(return_value=mcp)

    async def _run_forever():
        await asyncio.Event().wait()

    agent.run = _run_forever
    app.agent = agent
    return app


def _status_text(app) -> str:
    """The status bar's text, left and right halves joined."""
    from textual.widgets import Static

    parts = []
    for widget_id in ("#status-left", "#status-right"):
        parts.append(str(app.query_one(widget_id, Static).render()))
    return " ".join(parts)


def _submit(pilot, app, text):
    field = app.query_one("#input-field")
    field.focus()
    field.load_text(text)
    return pilot.press("enter")


@pytest.mark.asyncio
async def test_the_status_bar_drops_the_queue_when_the_last_item_goes(
    tmp_path, monkeypatch
):
    """The bar reads the live count, but only repaints when asked."""
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(tmp_path))

    agent = Agent(client=_FakeClient(), model="test-model")
    agent._pause_state = PauseState.PAUSED
    agent._pause_event.clear()
    agent.queue.add("queued work")

    app = _make_app(agent)
    async with app.run_test() as pilot:
        app.update_status()
        assert "Queue: 1" in _status_text(app)  # the stale count, on screen

        await _submit(pilot, app, "/delete q 1")
        await pilot.pause(0.2)

        assert agent.queue.pending_count == 0
        assert agent._pause_state == PauseState.RUNNING
        assert "Queue:" not in _status_text(app)

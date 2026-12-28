#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "textual>=0.85.0",
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Integration: /model refreshes the provider's model list first.

The cache (``agent.available_models``) is otherwise filled only at
startup and on /provider switch. A backend whose list changed since then
(oMLX restart, a model added/removed) would hand ``/model <number>`` the
wrong model - and ``set_model`` then stores that wrong name for every
later turn. The TUI refreshes before dispatching /model; a failed fetch
keeps the cache.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent13.queue import AgentQueue
from agent13.durable_records import DurableRecords


def _make_app(client):
    """Build an AgentTUI with a stub agent wired to *client*."""
    from ui.tui import AgentTUI as ChatApp

    with patch("ui.tui.get_config", return_value=MagicMock()):
        app = ChatApp(
            client=MagicMock(),
            model="test-model",
            model_names=["test-model"],
            provider="test",
        )

    agent = MagicMock()
    agent.durable_records = DurableRecords()
    agent.model = "stale-a"
    agent.provider_name = "test"
    agent.client = client
    agent.available_models = ["stale-a", "stale-b"]
    agent.add_message = AsyncMock()
    agent.queue = AgentQueue()
    agent.is_pausing = False
    agent.is_paused = False
    agent.status = MagicMock()
    agent.status.value = "idle"
    agent.tool_stats = MagicMock()
    agent.tool_stats.total_calls = 0
    agent.auto_context_chain_used = 0

    async def _run_forever():
        await asyncio.Event().wait()

    agent.run = _run_forever
    app.agent = agent
    app.update_status = MagicMock()
    return app


def _client_returning(ids):
    """A fake AsyncOpenAI client whose models.list() yields *ids*."""
    mock_models = MagicMock()
    mock_models.data = [MagicMock(id=i) for i in ids]
    client = AsyncMock()
    client.models.list.return_value = mock_models
    return client


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """Keep test history/saves out of the real ~/.agent13."""
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(tmp_path))


async def _wait_for(predicate, timeout=3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


@pytest.mark.asyncio
async def test_model_number_resolves_against_fresh_list(isolated_config):
    """A numbered /model pick uses the live list, not the stale cache.

    The cache says "1. stale-a"; the backend now serves fresh-a/fresh-b.
    Without the refresh, /model 1 would store "stale-a".
    """
    app = _make_app(_client_returning(["fresh-b", "fresh-a"]))

    async with app.run_test():
        app._handle_command("/model 1")
        assert await _wait_for(lambda: app.agent.set_model.called), (
            "/model did not dispatch after the refresh"
        )

    app.agent.set_model.assert_called_once_with("fresh-a")
    assert app.agent.available_models == ["fresh-a", "fresh-b"]


@pytest.mark.asyncio
async def test_model_fetch_failure_falls_back_to_cache(isolated_config):
    """When the fetch fails, /model still works against the cached list."""
    client = _client_returning([])
    client.models.list.side_effect = Exception("Connection refused")
    app = _make_app(client)

    async with app.run_test():
        app._handle_command("/model 2")
        assert await _wait_for(lambda: app.agent.set_model.called), (
            "/model did not dispatch after the failed refresh"
        )

    app.agent.set_model.assert_called_once_with("stale-b")
    assert app.agent.available_models == ["stale-a", "stale-b"]

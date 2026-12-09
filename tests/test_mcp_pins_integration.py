#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "textual>=0.85.0",
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Per-project MCP pins - integration tests, in the REAL TUI.

Only the LLM is absent (the stub-agent harness the other test_tui_* files
use); everything else is the real thing: the real command registry, the real
`/mcp configure` dispatch, the real selection panel in the real layout, and
the real pins file on disk.

What these pin, in the user's terms:

  * `/mcp configure` OPENS THE PANEL - and does not also dump the
    non-interactive text a panel-less front-end would print;
  * ticking a server writes the project pin and asks for the change to be
    applied at the next turn;
  * Cancel writes NOTHING (the panel's Cancel row, not ESC).
"""

import asyncio
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent13 import pins

CONFIG = """
    [[mcp_servers]]
    name = "windows"
    transport = "stdio"
    command = "npx"

    [[mcp_servers]]
    name = "legacy"
    transport = "stdio"
    command = "npx"
    enabled = false
"""


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Temp config dir (config + pins) and a temp project dir as cwd."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(cfg_dir))
    (cfg_dir / "config.toml").write_text(textwrap.dedent(CONFIG))
    proj = tmp_path / "project"
    proj.mkdir()
    monkeypatch.chdir(proj)

    from agent13.config import Config

    cfg = Config.from_file_or_empty()
    monkeypatch.setattr("agent13.config.get_config", lambda: cfg)
    return cfg


def _make_app(cfg):
    """An AgentTUI with a stub agent (the test_tui_* pattern)."""
    from agent13.durable_records import DurableRecords
    from agent13.queue import AgentQueue
    from ui.tui import AgentTUI

    with patch("ui.tui.get_config", return_value=MagicMock()):
        app = AgentTUI(
            client=MagicMock(),
            model="test-model",
            model_names=["test-model"],
            provider="test",
        )

    agent = MagicMock()
    agent.durable_records = DurableRecords()
    agent.model = "test-model"
    agent.provider_name = "test"
    agent.mcp = None
    agent._mcp = None
    agent._mcp_server_configs = list(cfg.mcp_servers)
    agent.queue = AgentQueue()
    agent.is_pausing = False
    agent.is_paused = False
    agent.status = MagicMock()
    agent.status.value = "idle"
    agent.tool_stats = MagicMock()
    agent.tool_stats.total_calls = 0
    agent.auto_context_chain_used = 0
    agent.reasoning_collapsed = True
    agent.toolview_collapsed = True
    agent.messages = []

    async def _run_forever():
        await asyncio.Event().wait()

    agent.run = _run_forever
    app.agent = agent
    return app, agent


async def _wait_for(pilot, predicate, timeout=5.0):
    """Poll until the app reaches the state the next keystroke needs."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        await pilot.pause()
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the app never reached the expected state")


async def _settle(pilot):
    await pilot.pause()
    await pilot.pause()


def _chat_texts(app):
    out = []
    for child in app.query_one("#chat").children:
        render = getattr(child, "render", None)
        out.append(str(render()) if callable(render) else str(child))
    return out


@pytest.mark.asyncio
async def test_configure_opens_the_panel_instead_of_printing(isolated):
    """/mcp configure is the panel; the fallback text is for other front-ends."""
    app, _agent = _make_app(isolated)
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        app._handle_command("/mcp configure")
        await _wait_for(pilot, lambda: app._select_panel is not None)
        await _settle(pilot)

        assert app.focused is app._select_panel, "the panel must take the keys"
        rows = app._select_panel.render()
        assert "windows" in rows and "legacy" in rows
        assert "on (default)" in rows, "a row carries its state and its source"
        assert "off (global)" in rows
        assert "Other:" not in rows, (
            "a server name cannot be invented - there is no free-text row"
        )
        assert "Cancel" in rows, "the Cancel row is never optional"

        assert not any("MCP servers for this project" in t for t in _chat_texts(app)), (
            "the panel-less fallback text must NOT also be printed in the TUI"
        )

        await pilot.press("up", "enter")  # Cancel
        await _settle(pilot)


@pytest.mark.asyncio
async def test_ticking_a_server_writes_the_pin_and_asks_for_the_apply(isolated):
    app, agent = _make_app(isolated)
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        app._handle_command("/mcp configure")
        await _wait_for(pilot, lambda: app._select_panel is not None)

        # Row 0 (windows) starts TICKED because it is on - untick it.
        await pilot.press("space")
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_mcp_pins() == {"windows": "off"}
        agent.mark_tool_config_dirty.assert_called_once()
        assert any("windows: off" in t for t in _chat_texts(app)), (
            "the chat must say what changed"
        )


@pytest.mark.asyncio
async def test_cancel_writes_nothing(isolated):
    """Cancelling is the panel's own row - and it leaves the pins alone."""
    app, agent = _make_app(isolated)
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        app._handle_command("/mcp configure")
        await _wait_for(pilot, lambda: app._select_panel is not None)

        await pilot.press("space")  # a real edit...
        await pilot.press("up")  # ...then walk to Cancel
        assert app._select_panel.on_cancel
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_mcp_pins() == {}, "cancel must not write a pin"
        agent.mark_tool_config_dirty.assert_not_called()
        assert any("cancelled" in t for t in _chat_texts(app))


@pytest.mark.asyncio
async def test_the_listing_shows_what_the_pin_did(isolated):
    """`/mcp` reports the source, so 'off' is never ambiguous."""
    app, _agent = _make_app(isolated)
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        pins.set_mcp_pin("windows", "off", Path.cwd())
        app._handle_command("/mcp")
        await _settle(pilot)

        # The listing is an INFO-PANE result (pane="mcp"), not a chat message.
        info = app._last_info_content or ""
        assert "windows: off (pinned)" in info
        assert "legacy: off (global)" in info

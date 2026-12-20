#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "textual>=0.85.0",
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""The reasoning-tool-call switch in the REAL TUI.

Only the LLM is absent (the stub-agent harness the other test_tui_* files
use); everything else is the real thing: the real command registry, the real
`/tool-calls-in-reasoning` dispatch, the real chat rendering, and the real
pins file on disk.

What these pin, in the user's terms:

  * bare `/tool-calls-in-reasoning` shows the value, the pin and the config
    default - the three layers, so the user can tell WHY it is what it is;
  * a mode change lands on the agent and says what it will do;
  * `pin` writes the project pin to the real pins file and the status then
    reports it (the pin is what makes it survive a restart);
  * an unknown value prints the usage instead of changing anything.
"""

import asyncio
import textwrap
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Temp config dir and a temp PROJECT dir as cwd (the pin file's home).

    Returns the project dir: the pins live in the project's own
    ``.agent13/pins.toml``, not in the config dir.
    """
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(cfg_dir))
    proj = tmp_path / "project"
    proj.mkdir()
    monkeypatch.chdir(proj)

    (cfg_dir / "config.toml").write_text(textwrap.dedent(""))
    from agent13.config import Config

    cfg = Config.from_file_or_empty()
    monkeypatch.setattr("agent13.config.get_config", lambda: cfg)
    return proj


def _make_app():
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
    agent._mcp_server_configs = []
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
    agent.tools = []
    # A real string, not a MagicMock attribute: the command reads it.
    agent.tool_calls_in_reasoning = "notify"

    async def _run_forever():
        await asyncio.Event().wait()

    agent.run = _run_forever
    app.agent = agent
    return app, agent


async def _settle(pilot):
    await pilot.pause()
    await pilot.pause()


async def _run_command(app, pilot, text):
    """Run a slash command and return what the TUI showed.

    Command results land in the INFO PANE (the TUI's convention for a
    non-chat result), not the chat - so that is what these assert on.
    """
    app._handle_command(text)
    await _settle(pilot)
    return app._last_info_content or ""


@pytest.mark.asyncio
async def test_bare_shows_the_three_layers(isolated):
    """The user must be able to tell why the setting is what it is."""
    app, _agent = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        text = await _run_command(app, pilot, "/tool-calls-in-reasoning")

        assert "Tool calls in reasoning: notify" in text
        assert "Pinned for this project: no" in text
        assert "Config default: notify" in text


@pytest.mark.asyncio
async def test_a_mode_change_lands_on_the_agent(isolated):
    app, agent = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        text = await _run_command(app, pilot, "/tool-calls-in-reasoning off")

        assert agent.tool_calls_in_reasoning == "off"
        assert "Tool calls in reasoning: off" in text
        assert "not scanned" in text


@pytest.mark.asyncio
async def test_pin_writes_the_real_pins_file_and_the_status_reports_it(isolated):
    """A pin is what makes the choice survive a restart, so it must be on disk."""
    import tomllib

    app, _agent = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _run_command(app, pilot, "/tool-calls-in-reasoning execute")
        text = await _run_command(app, pilot, "/tool-calls-in-reasoning pin")
        assert "Pinned 'execute'" in text

        pins_file = isolated / ".agent13" / "pins.toml"
        assert pins_file.exists(), "the pin must be written to disk"
        data = tomllib.loads(pins_file.read_text(encoding="utf-8"))
        # No path key in the project's own file: the semantic key holds it.
        assert data["tool_calls_in_reasoning"]["mode"] == "execute"

        # And the status now shows it as pinned.
        text = await _run_command(app, pilot, "/tool-calls-in-reasoning")
        assert "Pinned for this project: execute" in text

        # unpin clears it again.
        text = await _run_command(app, pilot, "/tool-calls-in-reasoning unpin")
        assert "Removed the tool-calls-in-reasoning pin" in text
        assert "tool_calls_in_reasoning" not in tomllib.loads(
            pins_file.read_text(encoding="utf-8")
        )


@pytest.mark.asyncio
async def test_an_unknown_value_prints_the_usage_and_changes_nothing(isolated):
    app, agent = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        text = await _run_command(app, pilot, "/tool-calls-in-reasoning report")

        assert agent.tool_calls_in_reasoning == "notify"
        assert "Usage: /tool-calls-in-reasoning" in text

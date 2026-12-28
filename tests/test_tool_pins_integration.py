#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "textual>=0.85.0",
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Per-project TOOL pins - integration tests, in the REAL TUI.

Only the LLM is absent (the stub-agent harness the other test_tui_* files
use); everything else is the real thing: the real command registry, the real
`/tools configure` dispatch, the real selection panel in the real layout, and
the real pins file on disk.

What these pin, in the user's terms:

  * `/tools configure` OPENS THE PANEL - and does not also dump the
    non-interactive text a panel-less front-end would print;
  * ticking a row writes the project pin and asks for the change to be
    applied at the next turn;
  * a tick that AGREES with the config filter CLEARS the pin instead of
    writing one, so "back to the global filter" stays reachable;
  * Cancel writes NOTHING (the panel's Cancel row, not ESC);
  * a tool that is out of mode is still a row, marked so the label cannot lie.
"""

import asyncio
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent13 import pins

# What the agent is offered with devel off: the 11 default tools. The devel
# (tui_*) and skills (skill) tools are registered but NOT offered, which is
# what the "(not available)" marker is about.
OFFERED = [
    "check_map",
    "run_command",
    "create_map",
    "edit_file",
    "edit_map",
    "read_file",
    "read_map",
    "remote_get",
    "remote_put",
    "square_number",
    "write_file",
]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Temp config dir (config + pins) and a temp project dir as cwd.

    Returns a callable that (re)writes config.toml and makes ``get_config()``
    return it: ``get_config()`` memoises, so a test that writes a config FILE
    must also patch the reader.
    """
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(cfg_dir))
    proj = tmp_path / "project"
    proj.mkdir()
    monkeypatch.chdir(proj)

    def _config(body: str = ""):
        (cfg_dir / "config.toml").write_text(textwrap.dedent(body))
        from agent13.config import Config

        cfg = Config.from_file_or_empty()
        monkeypatch.setattr("agent13.config.get_config", lambda: cfg)
        return cfg

    _config()
    return _config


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
    agent.tools = [{"function": {"name": n}} for n in OFFERED]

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


async def _open_panel(app, pilot):
    app._handle_command("/tools configure")
    await _wait_for(pilot, lambda: app._select_panel is not None)
    await _settle(pilot)
    return app._select_panel


async def _walk_to(app, pilot, name):
    """Walk the cursor to a named row - the panel's own navigation."""
    panel = app._select_panel
    index = [c.label for c in panel.options].index(name)
    for _ in range(index):
        await pilot.press("down")
    assert panel.options[index].label == name
    return panel


async def _toggle(app, pilot, name):
    """Walk to a named row and toggle it."""
    await _walk_to(app, pilot, name)
    await pilot.press("space")


@pytest.mark.asyncio
async def test_configure_opens_the_panel_instead_of_printing(isolated):
    """/tools configure is the panel; the fallback text is for other front-ends."""
    app, _agent = _make_app()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        panel = await _open_panel(app, pilot)

        assert app.focused is panel, "the panel must take the keys"
        await _walk_to(app, pilot, "run_command")
        rows = panel.render()
        assert "run_command" in rows
        assert "on (default)" in rows, "a row carries its state and its source"
        assert f"of {panel.row_count})" in rows, (
            "the tools do not fit: the panel windows (count derived, not "
            "hardcoded - the built-in roster grows)"
        )
        assert "↓ for Cancel" in rows, "the hint is how the user knows"
        assert "Other:" not in rows, (
            "a tool name cannot be invented - there is no free-text row"
        )

        # The tail is REACHABLE, not merely drawn: walk to the end.
        for _ in range(panel.row_count):
            if panel.on_cancel:
                break
            await pilot.press("down")
        assert panel.on_cancel, "Cancel must be reachable in a windowed list"
        assert "Cancel" in panel.render(), "and drawn while it is highlighted"

        assert not any("Tools for this project" in t for t in _chat_texts(app)), (
            "the panel-less fallback text must NOT also be printed in the TUI"
        )

        await pilot.press("enter")  # the Cancel row
        await _settle(pilot)


@pytest.mark.asyncio
async def test_a_tool_out_of_mode_is_marked_in_the_panel(isolated):
    """A row must not claim a tool is on while the model cannot call it."""
    app, _agent = _make_app()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        panel = await _open_panel(app, pilot)
        await _walk_to(app, pilot, "skill")  # skills mode is off here
        await _settle(pilot)

        marked = [r for r in panel.render().splitlines() if "▸" in r][0]
        assert "on (default)" in marked and "not available" in marked, marked

        await pilot.press("enter")
        await _settle(pilot)


@pytest.mark.asyncio
async def test_unticking_a_tool_writes_the_pin_and_asks_for_the_apply(isolated):
    app, agent = _make_app()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        await _open_panel(app, pilot)
        await _toggle(app, pilot, "run_command")  # starts ticked
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_tool_pins() == {"run_command": "off"}
        agent.mark_tool_config_dirty.assert_called_once()
        assert any("command: off" in t for t in _chat_texts(app)), (
            "the chat must say what changed"
        )


@pytest.mark.asyncio
async def test_ticking_a_globally_disabled_tool_writes_a_pin(isolated):
    """The override works BOTH ways: on is a pin too."""
    isolated('disabled_tools = ["run_command"]')
    app, agent = _make_app()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        panel = await _open_panel(app, pilot)
        await _walk_to(app, pilot, "run_command")
        rows = panel.render()
        assert "off (global)" in rows, "the config filter's verdict is named"

        await pilot.press("space")  # starts unticked
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_tool_pins() == {"run_command": "on"}
        agent.mark_tool_config_dirty.assert_called_once()


@pytest.mark.asyncio
async def test_ticking_a_default_tool_back_clears_the_pin(isolated):
    """A tick that AGREES with the filter needs no pin - it clears it."""
    app, _agent = _make_app()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        await _open_panel(app, pilot)
        await _toggle(app, pilot, "run_command")
        await pilot.press("enter")
        await _settle(pilot)
        assert pins.get_tool_pins() == {"run_command": "off"}

        # Re-open: the row now reads off (pinned). Ticking it back agrees with
        # the filter again, so the pin goes away rather than flipping to "on".
        await _open_panel(app, pilot)
        await _toggle(app, pilot, "run_command")
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_tool_pins() == {}, "back to the filter means no pin"


@pytest.mark.asyncio
async def test_cancel_writes_nothing(isolated):
    """Cancelling is the panel's own row - and it leaves the pins alone."""
    app, agent = _make_app()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        await _open_panel(app, pilot)
        await _toggle(app, pilot, "run_command")  # a real edit...
        # ...then walk to Cancel the way the user would (the cursor wraps).
        for _ in range(app._select_panel.row_count):
            if app._select_panel.on_cancel:
                break
            await pilot.press("down")
        assert app._select_panel.on_cancel
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_tool_pins() == {}, "cancel must not write a pin"
        agent.mark_tool_config_dirty.assert_not_called()
        assert any("cancelled" in t for t in _chat_texts(app))


@pytest.mark.asyncio
async def test_a_stale_pinned_name_is_a_row_that_can_be_cleared(isolated):
    """A pin on a tool that no longer exists must be reachable and removable."""
    pins.set_tool_pin("no_such_tool", "off", Path.cwd())
    app, _agent = _make_app()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        panel = await _open_panel(app, pilot)
        assert "no_such_tool" in panel.render()

        await _toggle(app, pilot, "no_such_tool")  # starts unticked -> tick it
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_tool_pins() == {}


class _ConnectedMCP:
    """A manager with one connected server, which is all /tools reads.

    The other members are for the APP, not the feature: ``on_unmount`` walks
    ``mcp.servers`` to cancel the session tasks, and the status bar asks
    ``is_connected()`` / ``connecting`` on every refresh. A fake missing them
    does not fail the assertion - it raises inside a message handler, and the
    test then dies 30 s later as a ``WaitForScreenTimeout``.
    """

    connecting = False

    def __init__(self, connected=None):
        self._connected = connected or {}
        self.servers = {}

    def is_connected(self):
        return False

    def get_connected_tool_names(self):
        return {k: list(v) for k, v in self._connected.items()}


@pytest.mark.asyncio
async def test_the_panel_lists_a_connected_servers_tools(isolated):
    """A connected server's tools are rows, named by their URI, and pinnable.

    The URI is the tool's real name (what the model is offered, and what the
    filter is handed), so ticking the row writes exactly that string.
    """
    app, agent = _make_app()
    agent.mcp = _ConnectedMCP({"windows": ["mcp://windows/read_file"]})
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        panel = await _open_panel(app, pilot)
        drawn = panel.render()
        assert "mcp://windows/read_file" in drawn, "the row must carry the server"
        mcp_rows = [line for line in drawn.splitlines() if "mcp://" in line]
        assert len(mcp_rows) == 1, mcp_rows
        assert "not available" not in mcp_rows[0], (
            "the server IS connected - the row must not claim otherwise"
        )

        await _toggle(app, pilot, "mcp://windows/read_file")  # ticked -> untick
        await pilot.press("enter")
        await _settle(pilot)

        assert pins.get_tool_pins() == {"mcp://windows/read_file": "off"}
        agent.mark_tool_config_dirty.assert_called_once()


@pytest.mark.asyncio
async def test_the_panel_says_when_a_change_is_still_pending(isolated):
    """Between the pin and the apply, the tool list on screen is stale.

    The panel cannot show a server's tools before its change is applied, so it
    says so instead. The note is conditional: with nothing pending it would be
    a lie, and the key hints must survive it either way.
    """
    app, agent = _make_app()
    agent.tool_config_dirty = False
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()

        panel = await _open_panel(app, pilot)
        assert "pending change" not in panel.hint
        assert "↓ for Cancel" in panel.render()

        await pilot.press("enter")  # Cancel
        await _settle(pilot)

        agent.tool_config_dirty = True
        panel = await _open_panel(app, pilot)
        assert "pending change applies next message" in panel.hint
        assert "pending change applies next message" in panel.render()
        assert "↓ for Cancel" in panel.render(), "the keys must survive the note"

        await pilot.press("enter")  # Cancel
        await _settle(pilot)
